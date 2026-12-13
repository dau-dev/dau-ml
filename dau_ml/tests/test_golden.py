import numpy as np
import pytest
import xgboost as xgb

from dau_ml.data import train
from dau_ml.golden import IntegerEnsemble


def test_leaves_match_xgboost_exactly(encoded, rows):
    model = encoded[-1]
    ensemble = IntegerEnsemble.from_xgboost(model)
    assert np.array_equal(ensemble.leaves(rows.astype(np.int32)), model.predict(xgb.DMatrix(rows), pred_leaf=True))


@pytest.mark.parametrize("frac_bits", [8, 12, 16])
def test_probability_error_is_bounded(encoded, rows, frac_bits):
    model = encoded[-1]
    ensemble = IntegerEnsemble.from_xgboost(model, frac_bits=frac_bits)
    margin = ensemble.margin(rows.astype(np.int32))
    assert margin.dtype == np.int64
    reference = model.predict(xgb.DMatrix(rows), output_margin=True)
    assert np.max(np.abs(margin / 2**frac_bits - reference)) <= ensemble.margin_error_bound() + 1e-5
    error = np.abs(ensemble.probability(margin) - model.predict(xgb.DMatrix(rows)))
    assert np.max(error) <= ensemble.margin_error_bound() / 4 + 1e-6


def test_float_model_maps_through_the_encoding(data, encoded):
    X, y = data
    encoding, Q, _, (tr, _, te), _ = encoded
    model = train(X[tr], y[tr], trees=30, depth=4)
    ensemble = IntegerEnsemble.from_xgboost(model, encoding)
    agree = ensemble.leaves(Q[te]) == model.predict(xgb.DMatrix(X[te].astype(np.float32)), pred_leaf=True)
    assert agree.mean() > 0.99


def test_depth_is_the_deepest_leaf(encoded):
    assert IntegerEnsemble.from_xgboost(encoded[-1]).depth == 4


def test_rejects_other_objectives(encoded):
    _, Q, y, (tr, _, _), _ = encoded
    model = xgb.train({"objective": "reg:squarederror", "max_depth": 2}, xgb.DMatrix(Q[tr].astype(np.float32), label=y[tr]), num_boost_round=2)
    with pytest.raises(ValueError, match="binary:logistic"):
        IntegerEnsemble.from_xgboost(model)
