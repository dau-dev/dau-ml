import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier

from dau_ml.row_tree_ensemble import row_tree_ensemble_rows
from dau_ml.scorer import from_sklearn, row_scorer_from_sklearn
from dau_ml.tree_ensemble import tree_ensemble_margins

pl = pytest.importorskip("polars")

MODELS = {
    "random-forest": lambda seed: RandomForestClassifier(n_estimators=40, max_depth=6, random_state=seed),
    "extra-trees": lambda seed: ExtraTreesClassifier(n_estimators=40, max_depth=6, random_state=seed),
    "isolation-forest": lambda seed: IsolationForest(n_estimators=40, max_samples=64, random_state=seed),
    "isolation-forest-subsampled": lambda seed: IsolationForest(
        n_estimators=40, max_samples=48, max_features=0.5, contamination=0.05, random_state=seed
    ),
}
# an isolation forest's path lengths need fewer fractional bits than a probability for its leaves to fit 18 bits
FRAC_BITS = {"random-forest": 16, "extra-trees": 16, "isolation-forest": 12, "isolation-forest-subsampled": 12}


def _isolation(model) -> bool:
    return isinstance(model, IsolationForest)


def _x(model, rows):
    """The source library's output before its link: the probability, or the
    mean path length over its normalization, ``x`` in the anomaly score ``-2**-x``."""
    return -np.log2(-model.score_samples(rows)) if _isolation(model) else model.predict_proba(rows)[:, 1]


def _cut(model, rows):
    """The source library's decision threshold and decisions: the outliers
    ``predict`` reports, or the rows whose probability is above the median."""
    if _isolation(model):
        return model.offset_, model.predict(rows) == -1
    p = float(np.median(model.predict_proba(rows)[:, 1]))
    return p, model.predict_proba(rows)[:, 1] > p


@pytest.fixture(scope="module", params=[(name, seed) for name in MODELS for seed in (0, 1)], ids=lambda param: f"{param[0]}-{param[1]}")
def trained(request, encoded):
    name, seed = request.param
    _, Q, y, (tr, _, te), _ = encoded
    model = MODELS[name](seed)
    fit = np.random.default_rng(seed).choice(tr, size=len(tr) // 2, replace=False)
    model.fit(Q[fit], y[fit])
    return model, from_sklearn(model, feature_bits=12, frac_bits=FRAC_BITS[name]), Q[te]


def _edges(features: int, bits: int) -> np.ndarray:
    top = 2**bits - 1
    return np.array([[0] * features, [top] * features, [top if f % 2 else 0 for f in range(features)]], np.int32)


def test_the_card_model_scores_the_golden_margins(trained):
    _, scorer, rows = trained
    rows = np.vstack([rows, _edges(rows.shape[1], 12)])
    assert tree_ensemble_margins(scorer.tree_ensemble, rows.tolist()) == scorer.ensemble.margin(rows).tolist()
    assert scorer.tree_ensemble.shape.leaf_bits <= 18 and scorer.tree_ensemble.shape.depth <= 6


def test_the_integer_model_picks_the_sources_leaves(trained):
    model, scorer, rows = trained
    if _isolation(model):
        subsampled = model.max_features != 1.0
        expected = np.column_stack(
            [tree.apply(rows[:, f] if subsampled else rows) for tree, f in zip(model.estimators_, model.estimators_features_, strict=True)]
        )
    else:
        expected = model.apply(rows)
    assert np.array_equal(scorer.ensemble.leaves(rows), expected)


def test_the_output_is_within_the_quantization_bound(trained):
    model, scorer, rows = trained
    ensemble = scorer.ensemble
    x = ensemble.margin(rows) / 2**ensemble.frac_bits / ensemble.divisor
    assert np.max(np.abs(x - _x(model, rows))) <= ensemble.margin_error_bound() / ensemble.divisor + 1e-9


def test_a_decision_agrees_with_the_source_except_within_the_bound(trained):
    model, scorer, rows = trained
    ensemble = scorer.ensemble
    cut, theirs = _cut(model, rows)
    output = scorer.probability(ensemble.margin(rows))
    ours = output < cut if _isolation(model) else output > cut
    disagree = ours != theirs
    # only a row whose source output is within the bound of the threshold can move
    at = -np.log2(-cut) if _isolation(model) else cut
    assert np.all(np.abs(_x(model, rows)[disagree] - at) <= ensemble.margin_error_bound() / ensemble.divisor + 1e-9)
    assert disagree.mean() <= 0.01
    assert 0 < ours.sum() < len(rows)


def test_a_filter_keeps_the_rows_on_one_side_of_its_margin_threshold(trained):
    model, scorer, rows = trained
    columns = [f"f{index}" for index in range(rows.shape[1])]
    frame = pl.DataFrame(rows, schema=columns).cast(pl.UInt16).with_row_index()
    cut, _ = _cut(model, rows)
    margin = scorer.ensemble.margin(rows)
    if _isolation(model):
        kept = frame.filter(scorer.predict(*columns) < cut)["index"].to_numpy()
        expected = margin < scorer.margin_threshold(cut, strict=False)
    else:
        kept = frame.filter(scorer.predict(*columns) > cut)["index"].to_numpy()
        expected = margin >= scorer.margin_threshold(cut, strict=True)
    assert np.array_equal(kept, np.flatnonzero(expected))


@pytest.mark.parametrize("name", ["random-forest", "isolation-forest"])
def test_a_row_scorer_writes_the_margin_the_cpu_scorer_computes(data, name):
    X, y = data
    signed = np.rint(X[:, :3] * 1000).astype(np.int32)
    model = MODELS[name](0).fit(signed[:3000], y[:3000])
    scorer = row_scorer_from_sklearn(model, frac_bits=FRAC_BITS[name])
    test = signed[4500:]
    written = row_tree_ensemble_rows(scorer.row_tree_ensemble, [(*row, 0) for row in test.tolist()], cfg_dst_field=3)
    assert [row[3] for row in written] == scorer.margin(test).tolist()
    x = scorer.margin(test) / 2**scorer.ensemble.frac_bits / scorer.ensemble.divisor
    assert np.max(np.abs(x - _x(model, test))) <= scorer.ensemble.margin_error_bound() / scorer.ensemble.divisor + 1e-9


def test_forests_the_cores_cannot_score_raise(encoded):
    _, Q, y, (tr, _, _), _ = encoded
    Q, y = Q[tr], y[tr]
    with pytest.raises(ValueError, match="deep.*smaller max_depth"):
        from_sklearn(RandomForestClassifier(n_estimators=2, random_state=0).fit(Q, y))
    with pytest.raises(ValueError, match=r"10 deep.*smaller max_samples"):
        from_sklearn(IsolationForest(n_estimators=2, max_samples=1024, random_state=0).fit(Q))
    with pytest.raises(ValueError, match="only binary"):
        from_sklearn(ExtraTreesClassifier(n_estimators=2, max_depth=3).fit(Q, np.arange(len(y)) % 3))
    with pytest.raises(ValueError, match="only binary"):
        from_sklearn(RandomForestClassifier(n_estimators=2, max_depth=3).fit(Q, np.column_stack([y, 1 - y])))
