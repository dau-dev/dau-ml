import pytest

from dau_ml.calibration import Calibrator
from dau_ml.scorer import from_xgboost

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
    assert (comparison.column, comparison.value) == (score.name, scorer.margin_threshold(0.7, strict=True))
