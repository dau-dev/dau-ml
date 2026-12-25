"""The compiled library built from ``rust/``: the scorers' polars expression
plugins, and the probabilities they compute, for Python to call.

A plugin expression runs on the host, with no card and no other dau package.
In a query plan it is a plugin node that names its function (``symbol``) and
holds its keyword arguments (``kwargs``) as plain data, so a compiler that
reads the plan can find the model there.

``import dau_ml`` works without the compiled library. Only the functions here
need it, and they raise ``ImportError`` when it is not built.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

__all__ = ("library", "linear_probability", "predict", "tree_probability")

_PACKAGE = Path(__file__).parent


def library() -> Path:
    """The compiled library, built into the package directory."""
    for path in sorted(_PACKAGE.iterdir()):
        if path.suffix in (".so", ".pyd", ".dll"):
            return path
    raise ImportError(f"the dau_ml native library is not built: no compiled library in {_PACKAGE}")


def predict(function: str, columns: tuple[str, ...], kwargs: Mapping[str, Any]) -> pl.Expr:
    """The plugin ``function`` over ``columns`` with ``kwargs``, elementwise."""
    from polars.plugins import register_plugin_function

    return register_plugin_function(plugin_path=library(), function_name=function, args=list(columns), kwargs=dict(kwargs), is_elementwise=True)


def _probabilities(function: str, values: Any, *args: Any) -> np.ndarray:
    import polars as pl

    library()
    native = import_module("dau_ml.dau_ml")
    return getattr(native, function)(pl.Series(np.atleast_1d(np.asarray(values, dtype=np.int64))), *args).to_numpy()


def tree_probability(margin: Any, output: Mapping[str, Any]) -> np.ndarray:
    """What ``predict_trees`` gives each integer ``margin``, for the tree
    ensemble's ``output`` keyword argument."""
    return _probabilities("tree_probability", margin, dict(output))


def linear_probability(score: Any, frac_bits: int) -> np.ndarray:
    """What ``predict_linear`` gives each logistic integer ``score``."""
    return _probabilities("linear_probability", score, frac_bits)
