from dau_ml.bench import golden_report


def test_golden_report(data):
    X, y = data
    report, _, ensemble, Q, X_test = golden_report(X[:3000], y[:3000], trees=10, depth=3, bits=12)
    assert report["leaf_agreement"] == 1.0
    assert report["calibration"]["filter_is_one_compare"]
    assert report["frac_bits_16"]["max_prob_error"] <= report["frac_bits_16"]["prob_error_bound"] + 1e-6
    assert Q.shape[0] == X_test.shape[0] == report["rows_test"]
    assert ensemble.trees == 10
