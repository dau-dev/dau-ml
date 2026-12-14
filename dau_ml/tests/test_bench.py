import numpy as np
import pytest

from dau_ml.bench import golden_report, timing_report


def test_golden_report(data):
    X, y = data
    report, _, ensemble, Q, X_test = golden_report(X[:3000], y[:3000], trees=10, depth=3, bits=12)
    assert report["leaf_agreement"] == 1.0
    assert report["calibration"]["filter_is_one_compare"]
    assert report["frac_bits_16"]["max_prob_error"] <= report["frac_bits_16"]["prob_error_bound"] + 1e-6
    assert Q.shape[0] == X_test.shape[0] == report["rows_test"]
    assert ensemble.trees == 10


def test_timing_report(encoded, rows):
    pytest.importorskip("tl2cgen")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("polars")
    value = rows[:, 0].astype(np.float64)
    key = np.arange(rows.shape[0]) % 7
    out = timing_report(encoded[-1], rows, key, value, 0.7, groups=7, threads=[1], repeat=1)
    assert {r["library"] for r in out} == {"xgboost", "onnxruntime", "tl2cgen", "tl2cgen-quantize", "polars-array", "polars-columns"}
    counts = [r["fused_result"][0] for r in out]
    assert max(counts) - min(counts) <= 2
    assert all(r["fused_rows_per_s"] > 0 for r in out)
