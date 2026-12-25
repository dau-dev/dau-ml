import itertools

import numpy as np
import pytest
from sklearn.base import is_classifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from dau_ml.row_tree_ensemble import row_tree_ensemble_rows
from dau_ml.scorer import from_lightgbm, from_sklearn, row_scorer_from_lightgbm, row_scorer_from_sklearn
from dau_ml.tree_ensemble import tree_ensemble_margins

lgb = pytest.importorskip("lightgbm")
pl = pytest.importorskip("polars")

MODELS = {
    "lightgbm-classifier": lambda seed: lgb.LGBMClassifier(
        n_estimators=40, num_leaves=12, max_depth=5, subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1
    ),
    "lightgbm-regressor": lambda seed: lgb.LGBMRegressor(
        n_estimators=40, num_leaves=12, max_depth=5, subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1
    ),
    "gradient-boosting-classifier": lambda seed: GradientBoostingClassifier(n_estimators=30, max_depth=4, subsample=0.8, random_state=seed),
    "gradient-boosting-regressor": lambda seed: GradientBoostingRegressor(n_estimators=30, max_depth=4, subsample=0.8, random_state=seed),
    "hist-gradient-boosting-classifier": lambda seed: HistGradientBoostingClassifier(max_iter=30, max_depth=5, random_state=seed),
    "hist-gradient-boosting-regressor": lambda seed: HistGradientBoostingRegressor(max_iter=30, max_depth=5, random_state=seed),
}


def _scorer(model, **kwargs):
    return (from_lightgbm if isinstance(model, lgb.LGBMModel) else from_sklearn)(model, **kwargs)


def _raw(model, rows):
    """The source library's own margin, in floating point."""
    if isinstance(model, lgb.LGBMModel):
        return model.predict(rows, raw_score=True)
    return model.decision_function(rows) if is_classifier(model) else model.predict(rows)


def _output(model, rows):
    """The source library's probability of the positive class, or its prediction."""
    return model.predict_proba(rows)[:, 1] if is_classifier(model) else model.predict(rows)


def _target(data, classifier):
    """The labels, or a regression target of a few units built from the same features."""
    X, y = data
    return y if classifier else 2.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3]


@pytest.fixture(scope="module", params=[(name, seed) for name in MODELS for seed in (0, 1)], ids=lambda param: f"{param[0]}-{param[1]}")
def trained(request, data, encoded):
    """A model trained on a random half of the encoded training rows."""
    name, seed = request.param
    _, Q, _, (tr, _, te), _ = encoded
    model = MODELS[name](seed)
    fit = np.random.default_rng(seed).choice(tr, size=len(tr) // 2, replace=False)
    model.fit(Q[fit], _target(data, is_classifier(model))[fit])
    return model, Q[te]


def _edges(features: int, bits: int) -> np.ndarray:
    top = 2**bits - 1
    return np.array([[0] * features, [top] * features, [top if f % 2 else 0 for f in range(features)]], np.int32)


def test_the_card_model_scores_the_golden_margins(trained):
    model, rows = trained
    scorer = _scorer(model, feature_bits=12)
    rows = np.vstack([rows, _edges(rows.shape[1], 12)])
    assert tree_ensemble_margins(scorer.tree_ensemble, rows.tolist()) == scorer.ensemble.margin(rows).tolist()
    assert scorer.tree_ensemble.shape.depth == scorer.ensemble.depth <= 5


def test_the_margin_is_within_the_quantization_bound(trained):
    model, rows = trained
    ensemble = _scorer(model, feature_bits=12).ensemble
    error = np.abs(ensemble.margin(rows) / 2**ensemble.frac_bits - _raw(model, rows))
    assert np.max(error) <= ensemble.margin_error_bound() + 1e-9


def test_a_decision_at_a_threshold_agrees_with_the_source_except_within_the_bound(trained):
    model, rows = trained
    scorer = _scorer(model, feature_bits=12)
    ensemble = scorer.ensemble
    output = _output(model, rows)
    p = float(np.median(output))
    ours = scorer.probability(ensemble.margin(rows)) > p
    disagree = ours != (output > p)
    # only a row whose source margin is within the bound of the threshold's margin can move
    cut = np.log(p / (1 - p)) if is_classifier(model) else p
    assert np.all(np.abs(_raw(model, rows)[disagree] - cut) <= ensemble.margin_error_bound() + 1e-9)
    assert disagree.mean() <= 0.01


def test_a_filter_on_the_output_keeps_the_rows_at_or_above_its_margin_threshold(trained):
    model, rows = trained
    scorer = _scorer(model, feature_bits=12)
    columns = [f"f{index}" for index in range(rows.shape[1])]
    frame = pl.DataFrame(rows, schema=columns).cast(pl.UInt16)
    p = float(np.median(_output(model, rows)))
    kept = frame.with_row_index().filter(scorer.predict(*columns) > p)["index"].to_numpy()
    assert np.array_equal(kept, np.flatnonzero(scorer.ensemble.margin(rows) >= scorer.margin_threshold(p, strict=True)))


def _lightgbm_leaf_nodes(node, ids, out):
    """Map each LightGBM leaf index to its node id in preorder, the order the conversion numbers nodes."""
    n = next(ids)
    if "leaf_value" in node:
        out[node.get("leaf_index", 0)] = n
        return
    _lightgbm_leaf_nodes(node["left_child"], ids, out)
    _lightgbm_leaf_nodes(node["right_child"], ids, out)


@pytest.mark.parametrize("name", ["lightgbm-classifier", "gradient-boosting-classifier"])
def test_the_integer_model_picks_the_sources_leaves(data, encoded, name):
    _, Q, y, (tr, _, te), _ = encoded
    model = MODELS[name](0).fit(Q[tr], y[tr])
    leaves = _scorer(model).ensemble.leaves(Q[te])
    if isinstance(model, lgb.LGBMModel):
        trees = []
        for info in model.booster_.dump_model()["tree_info"]:
            out: dict[int, int] = {}
            _lightgbm_leaf_nodes(info["tree_structure"], itertools.count(), out)
            trees.append(out)
        expected = np.array([[trees[t][leaf] for t, leaf in enumerate(row)] for row in np.asarray(model.predict(Q[te], pred_leaf=True))])
    else:
        expected = model.apply(Q[te])[:, :, 0]
    assert np.array_equal(leaves, expected)


@pytest.mark.parametrize(
    "model",
    [
        lgb.LGBMClassifier(n_estimators=20, num_leaves=8, max_depth=3, verbose=-1),
        GradientBoostingClassifier(n_estimators=20, max_depth=3),
        HistGradientBoostingClassifier(max_iter=20, max_depth=3),
    ],
    ids=["lightgbm", "gradient-boosting", "hist-gradient-boosting"],
)
def test_a_row_scorer_writes_the_margin_the_source_computes(data, model):
    X, y = data
    signed = np.rint(X[:, :3] * 1000).astype(np.int32)
    model.fit(signed[:3000], y[:3000])
    scorer = (row_scorer_from_lightgbm if isinstance(model, lgb.LGBMModel) else row_scorer_from_sklearn)(model)
    test = signed[4500:]
    written = row_tree_ensemble_rows(scorer.row_tree_ensemble, [(*row, 0) for row in test.tolist()], cfg_dst_field=3)
    assert [row[3] for row in written] == scorer.margin(test).tolist()
    error = np.abs(scorer.margin(test) / 2**scorer.ensemble.frac_bits - _raw(model, test))
    assert np.max(error) <= scorer.ensemble.margin_error_bound() + 1e-9


def test_lightgbm_models_the_cores_cannot_score_raise(data, encoded):
    X, y = data
    _, Q, _, (tr, _, _), _ = encoded
    Q, y = Q[tr], y[tr]
    three = np.arange(len(y)) % 3
    with pytest.raises(ValueError, match="objectives are supported, got multiclass"):
        from_lightgbm(lgb.LGBMClassifier(n_estimators=2, verbose=-1).fit(Q, three))
    with pytest.raises(ValueError, match="objectives are supported, got poisson"):
        from_lightgbm(lgb.LGBMRegressor(n_estimators=2, objective="poisson", verbose=-1).fit(Q, y + 1.0))
    with pytest.raises(ValueError, match="boosting='rf'"):
        from_lightgbm(lgb.LGBMClassifier(boosting_type="rf", n_estimators=2, subsample=0.5, subsample_freq=1, verbose=-1).fit(Q, y))
    with pytest.raises(ValueError, match="linear trees"):
        from_lightgbm(lgb.LGBMRegressor(n_estimators=2, linear_tree=True, verbose=-1).fit(Q.astype(np.float64), y))
    with pytest.raises(ValueError, match="categorical"):
        from_lightgbm(lgb.LGBMClassifier(n_estimators=2, verbose=-1).fit(Q % 8, y, categorical_feature=list(range(Q.shape[1]))))
    zeros = Q.copy()
    zeros[zeros < 1000] = 0
    with pytest.raises(ValueError, match="zero_as_missing"):
        from_lightgbm(lgb.LGBMClassifier(n_estimators=5, zero_as_missing=True, verbose=-1).fit(zeros, y))
    with pytest.raises(ValueError, match=r"deep.*smaller max_depth \(or num_leaves\)"):
        from_lightgbm(lgb.LGBMClassifier(n_estimators=2, num_leaves=64, max_depth=12, min_child_samples=2, verbose=-1).fit(X[tr], y))
    with pytest.raises(ValueError, match="trees must be in"):
        from_lightgbm(lgb.LGBMClassifier(n_estimators=1100, num_leaves=2, verbose=-1).fit(Q, y))


def test_scikit_learn_models_the_cores_cannot_score_raise(data, encoded):
    _, Q, _, (tr, _, _), _ = encoded
    Q, y = Q[tr], data[1][tr]
    with pytest.raises(ValueError, match="only binary classifiers"):
        from_sklearn(HistGradientBoostingClassifier(max_iter=2).fit(Q, np.arange(len(y)) % 3))
    with pytest.raises(ValueError, match="got exponential"):
        from_sklearn(GradientBoostingClassifier(n_estimators=2, loss="exponential").fit(Q, y))
    with pytest.raises(ValueError, match="got poisson"):
        from_sklearn(HistGradientBoostingRegressor(max_iter=2, loss="poisson").fit(Q, y + 1.0))
    with pytest.raises(ValueError, match="constant init estimator"):
        from_sklearn(GradientBoostingRegressor(n_estimators=2, init=DecisionTreeRegressor(max_depth=1)).fit(Q, y))
    with pytest.raises(ValueError, match="categorical"):
        from_sklearn(HistGradientBoostingClassifier(max_iter=2, categorical_features=list(range(Q.shape[1]))).fit(Q % 8, y))
    with pytest.raises(ValueError, match="deep.*smaller max_depth"):
        from_sklearn(GradientBoostingClassifier(n_estimators=2, max_depth=12).fit(Q, y))
    with pytest.raises(TypeError, match="LogisticRegression is not a supported model"):
        from_sklearn(LogisticRegression().fit(Q, y))


def test_a_regressor_whose_margin_needs_more_than_32_bits_scores_at_fewer_frac_bits(encoded):
    _, Q, _, (tr, _, te), _ = encoded
    model = GradientBoostingRegressor(n_estimators=20, max_depth=3).fit(Q[tr], Q[tr, 0] * 4.0)
    with pytest.raises(ValueError, match="the margin needs"):
        from_sklearn(model, feature_bits=12)
    scorer = from_sklearn(model, feature_bits=12, frac_bits=4)
    assert tree_ensemble_margins(scorer.tree_ensemble, Q[te].tolist()) == scorer.ensemble.margin(Q[te]).tolist()
