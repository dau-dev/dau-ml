import operator
import pickle

import numpy as np
import pytest
import xgboost as xgb

from dau_ml.calibration import Calibrator
from dau_ml.data import train
from dau_ml.row_tree_ensemble import INT32_MAX, INT32_MIN, row_tree_ensemble_rows
from dau_ml.scorer import row_scorer_from_xgboost

pl = pytest.importorskip("polars")

COLUMNS = ["a", "b", "c"]


@pytest.fixture(scope="module")
def signed(data):
    """Three of the synthetic features as signed integers, split for
    training, calibration and testing."""
    X, y = data
    Q = np.rint(X[:, :3] * 1000).astype(np.int32)
    return Q[:3000], y[:3000], Q[3000:4500], y[3000:4500], Q[4500:]


@pytest.fixture(scope="module")
def booster(signed):
    Q, y, *_ = signed
    return train(Q, y, trees=20, depth=3)


def test_the_card_model_writes_the_margin_the_cpu_scorer_computes(signed, booster):
    *_, test = signed
    scorer = row_scorer_from_xgboost(booster)
    assert (scorer.row_tree_ensemble.shape.trees, scorer.row_tree_ensemble.shape.depth) == (20, 3)
    rows = [(*row, 0) for row in test.tolist()]
    written = row_tree_ensemble_rows(scorer.row_tree_ensemble, rows, cfg_dst_field=3)
    assert [row[3] for row in written] == scorer.margin(test).tolist()
    assert (np.asarray(written)[:, :3] == test).all()


def test_the_integer_model_takes_the_boosters_splits(signed, booster):
    *_, test = signed
    leaves = row_scorer_from_xgboost(booster).ensemble.leaves(test)
    assert np.array_equal(leaves, booster.predict(xgb.DMatrix(test.astype(np.float32)), pred_leaf=True))


def test_rows_at_the_int32_extremes_score_as_the_ensemble_does(signed, booster):
    scorer = row_scorer_from_xgboost(booster)
    extremes = np.array([[INT32_MIN, INT32_MAX, 0], [INT32_MAX, INT32_MIN, -1], [0, 0, INT32_MAX]], dtype=np.int64)
    written = row_tree_ensemble_rows(scorer.row_tree_ensemble, [(*row, 0) for row in extremes.tolist()], cfg_dst_field=3)
    assert [row[3] for row in written] == scorer.margin(extremes).tolist()


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize(
    ("compare", "strict", "keeps_above"),
    [(operator.gt, True, True), (operator.ge, False, True), (operator.lt, False, False), (operator.le, True, False)],
)
def test_a_probability_filter_keeps_the_rows_on_one_side_of_its_margin_threshold(signed, booster, calibrated, compare, strict, keeps_above):
    _, _, held, held_y, test = signed
    scorer = row_scorer_from_xgboost(booster)
    if calibrated:
        scorer = row_scorer_from_xgboost(booster, calibrator=Calibrator.fit(scorer.margin(held), held_y, scorer.ensemble.frac_bits))
    frame = pl.DataFrame(test, schema=COLUMNS)
    margin = scorer.margin(test)
    p = float(np.median(scorer.probability(margin)))
    kept = frame.with_row_index().filter(compare(scorer.predict(*COLUMNS), p))["index"].to_numpy()
    above = margin >= scorer.margin_threshold(p, strict)
    assert np.array_equal(kept, np.flatnonzero(above if keeps_above else ~above))
    assert 0 < len(kept) < frame.height


def test_a_booster_over_more_than_a_quad_row_or_a_margin_outside_int32_is_refused(data, signed, booster):
    X, y = data
    with pytest.raises(ValueError, match="holds 4 fields"):
        row_scorer_from_xgboost(train(np.rint(X[:, :5] * 1000), y, trees=2, depth=2))
    with pytest.raises(ValueError, match="outside int32"):
        row_scorer_from_xgboost(booster, frac_bits=30)


def test_a_row_scorer_survives_pickling(booster):
    scorer = row_scorer_from_xgboost(booster)
    loaded = pickle.loads(pickle.dumps(scorer))
    assert loaded.row_tree_ensemble == scorer.row_tree_ensemble
    assert loaded.margin_threshold(0.5, strict=True) == scorer.margin_threshold(0.5, strict=True)
