"""The compiled library built from ``rust/``: the polars expression
functions :func:`predict_trees` and :func:`predict_linear`, and the
probabilities they compute, for Python to call.

A plugin expression runs on the host, with no card and no other dau package.
In a query plan it is a plugin node that names its function (``symbol``) and
gives its one keyword argument, ``model``, as plain data (``kwargs``), so a
compiler that reads the plan can find the model there.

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

__all__ = ("library", "linear_probability", "predict_linear", "predict_trees", "tree_probability")

_PACKAGE = Path(__file__).parent


def library() -> Path:
    """The compiled library, built into the package directory."""
    for path in sorted(_PACKAGE.iterdir()):
        if path.suffix in (".so", ".pyd", ".dll"):
            return path
    raise ImportError(f"the dau_ml native library is not built: no compiled library in {_PACKAGE}")


def _plugin(function: str, columns: tuple[str | pl.Expr, ...], model: Any) -> pl.Expr:
    from polars.plugins import register_plugin_function

    return register_plugin_function(plugin_path=library(), function_name=function, args=list(columns), kwargs={"model": model}, is_elementwise=True)


def predict_trees(*columns: str | pl.Expr, model: Any) -> pl.Expr:
    """A tree ensemble's output (``Float64``) for each row of the integer
    ``columns``, in the model's feature order, with a null wherever a feature
    is null. ``model`` is the plain-data model :mod:`dau_ml.scorer`
    describes; it is checked when the expression runs."""
    return _plugin("predict_trees", columns, model)


def predict_linear(*columns: str | pl.Expr, model: Any) -> pl.Expr:
    """A linear model's value for each row of the integer ``columns``: the
    probability of a logistic score (``Float64``), else the integer score or
    class (``Int64``), with a null wherever a feature is null. ``model`` is
    the plain-data model :mod:`dau_ml.linear_model` describes; it is checked
    when the expression runs."""
    return _plugin("predict_linear", columns, model)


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
