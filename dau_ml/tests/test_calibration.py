import numpy as np

from dau_ml.calibration import Calibrator, brier, reliability
from dau_ml.golden import IntegerEnsemble


def test_probability_filter_is_one_margin_compare(encoded):
    _, Q, y, (_, ca, te), model = encoded
    ensemble = IntegerEnsemble.from_xgboost(model)
    calibrator = Calibrator.fit(ensemble.margin(Q[ca]), y[ca], ensemble.frac_bits)
    margin = ensemble.margin(Q[te])
    for p in (0.1, 0.5, 0.9, 0.99):
        assert np.array_equal(calibrator(margin) > p, margin >= calibrator.margin_threshold(p))
    assert calibrator.margin_threshold(1.0) == np.iinfo(np.int64).max
    assert calibrator.margin_threshold(-1.0) == np.iinfo(np.int64).min


def test_reliability_and_brier():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.15, 0.85, 0.95])
    count, predicted, observed, ece = reliability(y, p, bins=10)
    assert count.sum() == 4
    assert np.isclose(predicted[0], 0.05) and observed[0] == 0
    assert np.isclose(ece, 0.1)
    assert np.isclose(brier(y, p), np.mean([0.05**2, 0.15**2, 0.15**2, 0.05**2]))
