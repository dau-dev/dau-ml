import operator
import pickle

import numpy as np
import pytest

from dau_ml import Calibrator
from dau_ml.scorer import from_xgboost

pl = pytest.importorskip("polars")
tree_ensemble = pytest.importorskip("dau_core.tree_ensemble", reason="the installed dau-core has no tree-ensemble golden")


@pytest.fixture(scope="module")
def scored(encoded):
    _, Q, y, (_, ca, te), model = encoded
    scorer = from_xgboost(model, feature_bits=12)
    calibrator = Calibrator.fit(scorer.ensemble.margin(Q[ca]), y[ca], scorer.ensemble.frac_bits)
    columns = [f"f{index}" for index in range(Q.shape[1])]
    frame = pl.DataFrame(Q[te], schema=columns).cast(pl.UInt16)
    return model, calibrator, columns, frame


def test_the_card_model_scores_the_same_margins_as_the_cpu_scorer(scored):
    model, _, columns, frame = scored
    scorer = from_xgboost(model, feature_bits=12)
    rows = frame.select(columns).to_numpy()
    assert tree_ensemble.tree_ensemble_margins(scorer.tree_ensemble, rows.tolist()) == scorer.ensemble.margin(rows).tolist()
    assert scorer.tree_ensemble.shape.features == len(columns)


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize(
    ("compare", "strict", "keeps_above"),
    [(operator.gt, True, True), (operator.ge, False, True), (operator.lt, False, False), (operator.le, True, False)],
)
def test_a_probability_filter_keeps_the_rows_on_one_side_of_its_margin_threshold(scored, calibrated, compare, strict, keeps_above):
    model, calibrator, columns, frame = scored
    scorer = from_xgboost(model, calibrator=calibrator if calibrated else None, feature_bits=12)
    margin = scorer.ensemble.margin(frame.select(columns).to_numpy())
    # a calibrated level, so a probability equal to the bound is common
    p = float(np.median(scorer.probability(margin)))
    kept = frame.with_row_index().filter(compare(scorer.predict(*columns), p))["index"].to_numpy()
    above = margin >= scorer.margin_threshold(p, strict)
    assert np.array_equal(kept, np.flatnonzero(above if keeps_above else ~above))
    assert 0 < len(kept) < frame.height


def test_a_bound_beyond_every_reachable_probability_keeps_all_or_none(scored):
    model, _, columns, frame = scored
    scorer = from_xgboost(model, feature_bits=12)
    lowest = sum(min(tree) for tree in scorer.tree_ensemble.leaf)
    assert scorer.margin_threshold(0.0, strict=True) == lowest
    assert frame.filter(scorer.predict(*columns) > 1.0).height == 0


def test_a_scorer_survives_pickling(scored):
    model, calibrator, _, _ = scored
    scorer = from_xgboost(model, calibrator=calibrator, feature_bits=12)
    loaded = pickle.loads(pickle.dumps(scorer))
    assert loaded.tree_ensemble == scorer.tree_ensemble
    assert loaded.margin_threshold(0.5, strict=True) == scorer.margin_threshold(0.5, strict=True)


def test_dau_polars_captures_the_scorer_as_a_model_and_a_margin_compare(scored):
    capture = pytest.importorskip("dau_polars.capture", reason="dau-polars not installed")
    model, calibrator, columns, frame = scored
    scorer = from_xgboost(model, calibrator=calibrator, feature_bits=12)
    plan = capture.capture_plan(frame.lazy().filter(scorer.predict(*columns) > 0.7).select(pl.len()))
    (score,) = plan.scores
    (comparison,) = plan.filters
    assert score.model == scorer.tree_ensemble and score.columns == tuple(columns)
    assert (comparison.column, comparison.value) == (score.name, scorer.margin_threshold(0.7, strict=True))
