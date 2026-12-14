"""CPU scorers for the same rows, each returning the positive-class probability.

The compiled, ONNX and polars forms need the ``bench`` extra (treelite, tl2cgen, onnxmltools,
onnxruntime, polars) and a C compiler for tl2cgen. lleaves is absent on purpose: it compiles
LightGBM models only and cannot read an XGBoost booster.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import xgboost as xgb

if TYPE_CHECKING:
    import polars as pl

__all__ = (
    "Scorer",
    "compile_tl2cgen",
    "fused",
    "onnx_model",
    "onnxruntime_scorer",
    "polars_query",
    "tl2cgen_scorer",
    "xgboost_scorer",
)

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


def fused(
    scorer: Scorer, X: np.ndarray, key: np.ndarray, value: np.ndarray, threshold: float, groups: int, chunk: int = 1 << 16
) -> tuple[np.ndarray, np.ndarray]:
    """Score, filter by ``probability > threshold``, group by ``key`` (``0 <= key < groups``) and
    aggregate a count and a sum of ``value`` per group, one cache-sized chunk at a time so scores
    never leave the chunk."""
    count = np.zeros(groups, dtype=np.int64)
    total = np.zeros(groups)
    for i in range(0, X.shape[0], chunk):
        keep = scorer(X[i : i + chunk]) > threshold
        k = key[i : i + chunk][keep]
        count += np.bincount(k, minlength=groups)
        total += np.bincount(k, weights=value[i : i + chunk][keep], minlength=groups)
    return count, total


def polars_query(scorer: Scorer, frame: "pl.DataFrame", features: str | list[str], threshold: float) -> "pl.DataFrame":
    """The same query in polars: a score column, ``score > threshold``, then ``group_by("key")``
    with ``pl.len()`` and ``pl.col("value").sum()``. ``features`` names one fixed-size Array
    column (handed to the scorer without a copy) or a list of float columns (copied into a
    row-major array first)."""
    import polars as pl

    def score(s: pl.Series) -> pl.Series:
        X = s.to_numpy() if isinstance(features, str) else s.struct.unnest().to_numpy(order="c")
        return pl.Series(np.asarray(scorer(X), dtype=np.float32))

    column = pl.col(features) if isinstance(features, str) else pl.struct(features)
    return (
        frame.lazy()
        .with_columns(score=column.map_batches(score, return_dtype=pl.Float32))
        .filter(pl.col("score") > threshold)
        .group_by("key")
        .agg(pl.len(), pl.col("value").sum())
        .collect()
    )
