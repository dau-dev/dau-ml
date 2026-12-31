import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier

from dau_ml.calibration import Calibrator
from dau_ml.scorer import from_lightgbm, from_sklearn, from_xgboost, row_scorer_from_sklearn

pl = pytest.importorskip("polars")
capture = pytest.importorskip("dau_polars.capture", reason="dau-polars not installed")


def test_dau_polars_captures_the_scorer_as_a_model_and_a_margin_compare(encoded):
    _, Q, y, (_, ca, te), model = encoded
    plain = from_xgboost(model, feature_bits=12)
    calibrator = Calibrator.fit(plain.ensemble.margin(Q[ca]), y[ca], plain.ensemble.frac_bits)
    scorer = from_xgboost(model, calibrator=calibrator, feature_bits=12)
    columns = [f"f{index}" for index in range(Q.shape[1])]
    frame = pl.DataFrame(Q[te], schema=columns).cast(pl.UInt16)
    plan = capture.capture_plan(frame.lazy().filter(scorer.predict(*columns) > 0.7).select(pl.len()))
    (score,) = plan.scores
    (comparison,) = plan.filters
    assert score.model == scorer.tree_ensemble and score.columns == tuple(columns)
    assert isinstance(comparison, capture.Comparison)
    assert (comparison.column, comparison.value) == (score.name, scorer.margin_threshold(0.7, strict=True))


@pytest.mark.parametrize("source", ["lightgbm", "sklearn"])
def test_dau_polars_captures_a_lightgbm_or_scikit_learn_scorer(encoded, source):
    _, Q, y, (tr, _, te), _ = encoded
    if source == "lightgbm":
        lgb = pytest.importorskip("lightgbm")
        scorer = from_lightgbm(lgb.LGBMClassifier(n_estimators=20, num_leaves=8, max_depth=4, verbose=-1).fit(Q[tr], y[tr]), feature_bits=12)
    else:
        scorer = from_sklearn(HistGradientBoostingClassifier(max_iter=20, max_depth=4).fit(Q[tr], y[tr]), feature_bits=12)
    columns = [f"f{index}" for index in range(Q.shape[1])]
    frame = pl.DataFrame(Q[te], schema=columns).cast(pl.UInt16)
    plan = capture.capture_plan(frame.lazy().filter(scorer.predict(*columns) > 0.7).select(pl.len()))
    (score,) = plan.scores
    assert score.model == scorer.tree_ensemble and score.columns == tuple(columns)


def test_dau_polars_captures_a_scikit_learn_row_scorer(data):
    X, y = data
    signed = np.rint(X[:, :3] * 1000).astype(np.int32)
    scorer = row_scorer_from_sklearn(GradientBoostingClassifier(n_estimators=20, max_depth=3).fit(signed[:3000], y[:3000]))
    frame = pl.DataFrame(signed[4500:], schema=["a", "b", "c"])
    plan = capture.capture_plan(frame.lazy().filter(scorer.predict("a", "b", "c") > 0.7).select(pl.len()))
    (score,) = plan.scores
    assert score.model == scorer.row_tree_ensemble and score.columns == ("a", "b", "c")


@pytest.mark.parametrize("forest", ["random-forest", "isolation-forest"])
def test_dau_polars_captures_a_forest_scorer(encoded, forest):
    _, Q, y, (tr, _, te), _ = encoded
    if forest == "random-forest":
        model = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=0).fit(Q[tr], y[tr])
        scorer, compare = from_sklearn(model, feature_bits=12), lambda score: score > 0.6
    else:
        model = IsolationForest(n_estimators=20, max_samples=64, random_state=0).fit(Q[tr])
        scorer, compare = from_sklearn(model, feature_bits=12, frac_bits=12), lambda score: score < model.offset_
    columns = [f"f{index}" for index in range(Q.shape[1])]
    frame = pl.DataFrame(Q[te], schema=columns).cast(pl.UInt16)
    plan = capture.capture_plan(frame.lazy().filter(compare(scorer.predict(*columns))).select(pl.len()))
    (score,) = plan.scores
    assert score.model == scorer.tree_ensemble and score.columns == tuple(columns)
