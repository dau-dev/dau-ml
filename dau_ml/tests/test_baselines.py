import numpy as np
import pytest
import xgboost as xgb

from dau_ml.baselines import fused, xgboost_scorer


def test_xgboost_scorer(encoded, rows):
    model = encoded[-1]
    assert np.allclose(xgboost_scorer(model, 1)(rows), model.predict(xgb.DMatrix(rows)))


def test_tl2cgen_scorer(encoded, rows, tmp_path):
    pytest.importorskip("tl2cgen")
    from dau_ml.baselines import compile_tl2cgen, tl2cgen_scorer

    model = encoded[-1]
    reference = model.predict(xgb.DMatrix(rows))
    for quantize in (False, True):
        lib = compile_tl2cgen(model, str(tmp_path / f"m{int(quantize)}.so"), quantize)
        assert np.allclose(tl2cgen_scorer(lib, 2)(rows), reference, atol=1e-6)


def test_onnxruntime_scorer(encoded, rows):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxmltools")
    from dau_ml.baselines import onnx_model, onnxruntime_scorer

    model = encoded[-1]
    scorer = onnxruntime_scorer(onnx_model(model, rows.shape[1]), 1)
    assert np.allclose(scorer(rows), model.predict(xgb.DMatrix(rows)), atol=1e-5)


def test_fused_matches_unfused(encoded, rows):
    scorer = xgboost_scorer(encoded[-1], 1)
    value = rows[:, 0].astype(np.float64)
    keep = scorer(rows) > 0.7
    count, total = fused(scorer, rows, value, 0.7, chunk=257)
    assert count == keep.sum()
    assert np.isclose(total, value[keep].sum())
