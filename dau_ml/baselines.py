"""CPU scorers for the same rows, each returning the positive-class probability.

The compiled and ONNX forms need the ``bench`` extra (treelite, tl2cgen, onnxmltools,
onnxruntime) and a C compiler for tl2cgen.
"""

from collections.abc import Callable

import numpy as np
import xgboost as xgb

__all__ = ("Scorer", "compile_tl2cgen", "fused", "onnx_model", "onnxruntime_scorer", "tl2cgen_scorer", "xgboost_scorer")

Scorer = Callable[[np.ndarray], np.ndarray]


def xgboost_scorer(booster: xgb.Booster, nthread: int) -> Scorer:
    booster = booster.copy()
    booster.set_param({"nthread": nthread})
    return lambda X: booster.inplace_predict(X)


def compile_tl2cgen(booster: xgb.Booster, libpath: str, quantize: bool = False) -> str:
    """Generate C for the ensemble with TL2cgen and compile it into a shared library."""
    import tl2cgen
    import treelite

    params = {"parallel_comp": 8, "quantize": int(quantize)}
    model = treelite.frontend.from_xgboost(booster)
    tl2cgen.export_lib(model, toolchain="gcc", libpath=libpath, params=params, nthread=2, options=["-O3", "-march=native"])
    return libpath


def tl2cgen_scorer(libpath: str, nthread: int) -> Scorer:
    import tl2cgen

    predictor = tl2cgen.Predictor(libpath, nthread=nthread)
    return lambda X: predictor.predict(tl2cgen.DMatrix(X)).reshape(-1)


def onnx_model(booster: xgb.Booster, n_features: int) -> bytes:
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType

    return convert_xgboost(booster, initial_types=[("x", FloatTensorType([None, n_features]))]).SerializeToString()


def onnxruntime_scorer(model: bytes, nthread: int) -> Scorer:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = nthread
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    return lambda X: np.asarray(session.run(["probabilities"], {"x": X})[0])[:, 1]


def fused(scorer: Scorer, X: np.ndarray, value: np.ndarray, threshold: float, chunk: int = 1 << 16) -> tuple[int, float]:
    """Score, filter by ``probability > threshold`` and aggregate (count, sum of ``value``),
    one cache-sized chunk at a time so scores never leave the chunk."""
    count = 0
    total = 0.0
    for i in range(0, X.shape[0], chunk):
        keep = scorer(X[i : i + chunk]) > threshold
        count += int(keep.sum())
        total += float(value[i : i + chunk][keep].sum())
    return count, total
