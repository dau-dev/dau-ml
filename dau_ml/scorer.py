"""Tree ensembles as polars expressions: :class:`Scorer` and :class:`RowScorer`.

``scorer.predict("f0", "f1", ...)`` is the native plugin function
``predict_trees`` of the compiled library (:mod:`dau_ml.native`) over the
feature columns: elementwise, ``Float64``, a null wherever a feature is
null. Its keyword arguments, as a serialized plan holds them, are plain data:

- ``feature``, ``threshold``, ``left``, ``right`` and ``leaf``: the
  :class:`~dau_ml.golden.IntegerEnsemble` node arrays, one list per tree;
- ``base`` and ``depth``: the ensemble's base margin and the steps from a
  root to every leaf;
- ``output``: what the margin maps to, ``{"link", "frac_bits", "divisor",
  "calibrator"}``, with ``calibrator`` null or the isotonic knots
  ``{"x", "y", "frac_bits"}`` of a :class:`~dau_ml.calibration.Calibrator`;
- ``features``, ``feature_bits`` and ``signed``: the columns, unsigned
  ``feature_bits``-bit integers for a :class:`Scorer`, signed 32-bit
  integers for a :class:`RowScorer`.

:func:`scorer_from_kwargs` builds the scorer back from them.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import xgboost as xgb

from dau_ml import native
from dau_ml.calibration import Calibrator
from dau_ml.golden import IntegerEnsemble

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import lightgbm as lgb
    import polars as pl

    from dau_ml.row_tree_ensemble import RowTreeEnsembleModel
    from dau_ml.tree_ensemble import TreeEnsembleModel

__all__ = (
    "RowScorer",
    "Scorer",
    "from_lightgbm",
    "from_sklearn",
    "from_xgboost",
    "row_scorer_from_lightgbm",
    "row_scorer_from_sklearn",
    "row_scorer_from_xgboost",
    "scorer_from_kwargs",
)

#: Signed 32-bit integers, the columns of a :class:`RowScorer`.
_ROW_FEATURE_BITS = 32


def _output(ensemble: IntegerEnsemble, calibrator: Calibrator | None) -> dict[str, Any]:
    """The ``output`` keyword argument: what a margin maps to."""
    knots = None if calibrator is None else {"x": list(calibrator.x), "y": list(calibrator.y), "frac_bits": calibrator.frac_bits}
    return {"link": ensemble.link, "frac_bits": ensemble.frac_bits, "divisor": float(ensemble.divisor), "calibrator": knots}


def _predict(ensemble: IntegerEnsemble, calibrator: Calibrator | None, columns: tuple[str, ...], **features: Any) -> "pl.Expr":
    kwargs = {
        "feature": ensemble.feature.tolist(),
        "threshold": ensemble.threshold.tolist(),
        "left": ensemble.left.tolist(),
        "right": ensemble.right.tolist(),
        "leaf": ensemble.leaf.tolist(),
        "base": int(ensemble.base),
        "depth": int(ensemble.depth),
        "output": _output(ensemble, calibrator),
        **features,
    }
    return native.predict("predict_trees", columns, kwargs)


def _margin_threshold(probability: "Callable[[np.ndarray], np.ndarray]", leaves: "Sequence[Sequence[int]]", p: float, strict: bool) -> int:
    """Smallest margin whose probability is above ``p`` (``strict``) or at
    least ``p``, searched over the margins the sums of ``leaves`` reach."""
    lo = sum(min(tree) for tree in leaves)
    hi = sum(max(tree) for tree in leaves) + 1
    while lo < hi:
        mid = (lo + hi) // 2
        value = probability(np.array([mid]))[0]
        if value > p or (not strict and value == p):
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass(frozen=True)
class Scorer:
    """A booster's probability as a polars expression.

    ``scorer.predict("f0", "f1", ...) > 0.9`` inside ``filter`` scores the rows on
    the CPU through the ``predict_trees`` plugin, and dau-polars reads the model
    back from the plugin's keyword arguments (:func:`scorer_from_kwargs`) to put
    it on the card: ``tree_ensemble`` is the model the card loads and
    ``margin_threshold`` turns the probability bound into one integer compare on
    the margin. The columns are the encoded unsigned integers the booster was
    trained on, in the booster's feature order.
    """

    ensemble: IntegerEnsemble
    tree_ensemble: "TreeEnsembleModel"
    calibrator: Calibrator | None = None

    def probability(self, margin: np.ndarray) -> np.ndarray:
        """The output ``predict`` gives each integer margin, computed by the
        same compiled code."""
        return native.tree_probability(margin, _output(self.ensemble, self.calibrator))

    def margin_threshold(self, p: float, strict: bool) -> int:
        """Smallest margin whose probability is above ``p`` (``strict``) or at
        least ``p``. The probability never falls as the margin rises, so a
        filter on it keeps exactly the rows at or above this margin; past the
        reachable margins it is one beyond them on either side."""
        return _margin_threshold(self.probability, self.tree_ensemble.leaf, p, strict)

    def predict(self, *columns: str) -> "pl.Expr":
        shape = self.tree_ensemble.shape
        return _predict(self.ensemble, self.calibrator, columns, features=shape.features, feature_bits=shape.feature_bits, signed=False)


@dataclass(frozen=True)
class RowScorer:
    """A booster over at most four integer columns as a polars expression, in
    the form a row-tree-ensemble core scores: the columns are the fields of a
    quad row.

    ``scorer.predict("a", "b", "c") > 0.9`` inside ``filter`` scores the rows
    on the CPU through the ``predict_trees`` plugin, and dau-polars reads the
    model back from the plugin's keyword arguments (:func:`scorer_from_kwargs`)
    to put it on the card as a row stage: ``row_tree_ensemble`` is the model
    the card loads, its node features indexing the predicted columns in order,
    and ``margin_threshold`` turns the probability bound into one integer
    compare on the margin. The columns are signed 32-bit integers and every
    split compares them as integers; the booster's own float32 splits agree
    wherever float32 holds the values exactly (below ``2**24`` in
    magnitude)."""

    ensemble: IntegerEnsemble
    row_tree_ensemble: "RowTreeEnsembleModel"
    calibrator: Calibrator | None = None

    def probability(self, margin: np.ndarray) -> np.ndarray:
        """The output ``predict`` gives each integer margin, computed by the
        same compiled code."""
        return native.tree_probability(margin, _output(self.ensemble, self.calibrator))

    def margin_threshold(self, p: float, strict: bool) -> int:
        """Smallest margin whose probability is above ``p`` (``strict``) or at
        least ``p``: a filter on the probability keeps exactly the rows at or
        above it."""
        return _margin_threshold(self.probability, self.row_tree_ensemble.leaf, p, strict)

    def margin(self, columns: np.ndarray) -> np.ndarray:
        """Each row's margin over ``columns``, ``(n, k)`` integers in the
        predicted order: what
        :func:`~dau_ml.row_tree_ensemble.row_tree_ensemble_rows` writes for
        the row with the columns in fields 0 to ``k - 1``."""
        return self.ensemble.margin(np.asarray(columns, dtype=np.int64))

    def predict(self, *columns: str) -> "pl.Expr":
        return _predict(self.ensemble, self.calibrator, columns, features=len(columns), feature_bits=_ROW_FEATURE_BITS, signed=True)


def scorer_from_kwargs(kwargs: "Mapping[str, Any]") -> Scorer | RowScorer:
    """The scorer whose ``predict`` made a ``predict_trees`` plugin call with
    ``kwargs``, as read from a query plan: a :class:`RowScorer` for signed
    columns, else a :class:`Scorer`."""
    output = kwargs["output"]
    ensemble = IntegerEnsemble(
        feature=np.asarray(kwargs["feature"], dtype=np.int32),
        threshold=np.asarray(kwargs["threshold"], dtype=np.int64),
        left=np.asarray(kwargs["left"], dtype=np.int32),
        right=np.asarray(kwargs["right"], dtype=np.int32),
        leaf=np.asarray(kwargs["leaf"], dtype=np.int64),
        base=int(kwargs["base"]),
        frac_bits=int(output["frac_bits"]),
        depth=int(kwargs["depth"]),
        link=output["link"],
        divisor=float(output["divisor"]),
    )
    knots = output["calibrator"]
    calibrator = None if knots is None else Calibrator(tuple(knots["x"]), tuple(knots["y"]), int(knots["frac_bits"]))
    if kwargs["signed"]:
        return RowScorer(ensemble, ensemble.row_tree_ensemble(int(kwargs["features"])), calibrator)
    return Scorer(ensemble, ensemble.tree_ensemble(int(kwargs["features"]), int(kwargs["feature_bits"])), calibrator)


def from_xgboost(booster: xgb.Booster, calibrator: Calibrator | None = None, feature_bits: int = 16, frac_bits: int = 16) -> Scorer:
    """A scorer for a binary-logistic booster trained on ``feature_bits``-bit
    encoded integers, with leaves at ``frac_bits`` fractional bits. Without a
    calibrator the probability is the booster's sigmoid of the margin."""
    ensemble = IntegerEnsemble.from_xgboost(booster, frac_bits=frac_bits)
    return Scorer(ensemble, ensemble.tree_ensemble(booster.num_features(), feature_bits), calibrator)


def row_scorer_from_xgboost(booster: xgb.Booster, calibrator: Calibrator | None = None, frac_bits: int = 16) -> RowScorer:
    """A row scorer for a binary-logistic booster trained on at most four
    integer columns, with leaves at ``frac_bits`` fractional bits. Without a
    calibrator the probability is the booster's sigmoid of the margin."""
    ensemble = IntegerEnsemble.from_xgboost(booster, frac_bits=frac_bits)
    return RowScorer(ensemble, ensemble.row_tree_ensemble(booster.num_features()), calibrator)


def from_lightgbm(model: "lgb.Booster | Any", calibrator: Calibrator | None = None, feature_bits: int = 16, frac_bits: int = 16) -> Scorer:
    """A scorer for a LightGBM booster, or a fitted ``LGBMClassifier`` or
    ``LGBMRegressor``, trained on ``feature_bits``-bit encoded integers, with
    leaves at ``frac_bits`` fractional bits (see
    :meth:`IntegerEnsemble.from_lightgbm` for what it takes). Without a
    calibrator a classifier's probability is the booster's sigmoid of the
    margin, and a regressor's prediction is the margin."""
    ensemble = IntegerEnsemble.from_lightgbm(model, frac_bits=frac_bits)
    return Scorer(ensemble, ensemble.tree_ensemble(getattr(model, "booster_", model).num_feature(), feature_bits), calibrator)


def row_scorer_from_lightgbm(model: "lgb.Booster | Any", calibrator: Calibrator | None = None, frac_bits: int = 16) -> RowScorer:
    """A row scorer for a LightGBM model trained on at most four integer
    columns, with leaves at ``frac_bits`` fractional bits."""
    ensemble = IntegerEnsemble.from_lightgbm(model, frac_bits=frac_bits)
    return RowScorer(ensemble, ensemble.row_tree_ensemble(getattr(model, "booster_", model).num_feature()), calibrator)


def from_sklearn(estimator: Any, calibrator: Calibrator | None = None, feature_bits: int = 16, frac_bits: int = 16) -> Scorer:
    """A scorer for a fitted scikit-learn tree ensemble trained on
    ``feature_bits``-bit encoded integers, with leaves at ``frac_bits``
    fractional bits (see :meth:`IntegerEnsemble.from_sklearn` for what it
    takes). Without a calibrator a boosted classifier's probability is the
    sigmoid of the margin, a regressor's prediction is the margin, a random
    forest's probability is the mean of its leaves and an isolation forest's
    output is its anomaly score, ``score_samples``. An isolation forest's
    leaves need ``frac_bits`` of 12 or less to fit a core's 18 bits."""
    ensemble = IntegerEnsemble.from_sklearn(estimator, frac_bits=frac_bits)
    return Scorer(ensemble, ensemble.tree_ensemble(estimator.n_features_in_, feature_bits), calibrator)


def row_scorer_from_sklearn(estimator: Any, calibrator: Calibrator | None = None, frac_bits: int = 16) -> RowScorer:
    """A row scorer for a fitted scikit-learn tree ensemble trained on at
    most four integer columns, with leaves at ``frac_bits`` fractional bits."""
    ensemble = IntegerEnsemble.from_sklearn(estimator, frac_bits=frac_bits)
    return RowScorer(ensemble, ensemble.row_tree_ensemble(estimator.n_features_in_), calibrator)
