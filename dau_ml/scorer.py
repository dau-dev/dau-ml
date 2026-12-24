from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import xgboost as xgb

from dau_ml.calibration import Calibrator
from dau_ml.golden import IntegerEnsemble

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import polars as pl

    from dau_ml.row_tree_ensemble import RowTreeEnsembleModel
    from dau_ml.tree_ensemble import TreeEnsembleModel

__all__ = ("RowScorer", "Scorer", "from_xgboost", "row_scorer_from_xgboost")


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
    the CPU through :class:`IntegerEnsemble`, and dau-polars reads the same object
    to put the model on the card: ``tree_ensemble`` is the model the card loads and
    ``margin_threshold`` turns the probability bound into one integer compare on
    the margin. The columns are the encoded unsigned integers the booster was
    trained on, in the booster's feature order.
    """

    ensemble: IntegerEnsemble
    tree_ensemble: "TreeEnsembleModel"
    calibrator: Calibrator | None = None

    def probability(self, margin: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return self.ensemble.probability(margin)
        return self.calibrator(margin)

    def margin_threshold(self, p: float, strict: bool) -> int:
        """Smallest margin whose probability is above ``p`` (``strict``) or at
        least ``p``. The probability never falls as the margin rises, so a
        filter on it keeps exactly the rows at or above this margin; past the
        reachable margins it is one beyond them on either side."""
        return _margin_threshold(self.probability, self.tree_ensemble.leaf, p, strict)

    def __call__(self, struct: "pl.Series") -> "pl.Series":
        import polars as pl

        margin = self.ensemble.margin(struct.struct.unnest().to_numpy())
        return pl.Series(self.probability(margin), dtype=pl.Float64)

    def predict(self, *columns: str) -> "pl.Expr":
        import polars as pl

        return pl.struct(*columns).map_batches(self, return_dtype=pl.Float64)


@dataclass(frozen=True)
class RowScorer:
    """A booster over at most four integer columns as a polars expression, in
    the form a row-tree-ensemble core scores: the columns are the fields of a
    quad row.

    ``scorer.predict("a", "b", "c") > 0.9`` inside ``filter`` scores the rows
    on the CPU through :class:`IntegerEnsemble`, and dau-polars reads the same
    object to put the model on the card as a row stage: ``row_tree_ensemble``
    is the model the card loads, its node features indexing the predicted
    columns in order, and ``margin_threshold`` turns the probability bound
    into one integer compare on the margin. The columns are signed 32-bit
    integers and every split compares them as integers; the booster's own
    float32 splits agree wherever float32 holds the values exactly (below
    ``2**24`` in magnitude)."""

    ensemble: IntegerEnsemble
    row_tree_ensemble: "RowTreeEnsembleModel"
    calibrator: Calibrator | None = None

    def probability(self, margin: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return self.ensemble.probability(margin)
        return self.calibrator(margin)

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

    def __call__(self, struct: "pl.Series") -> "pl.Series":
        import polars as pl

        return pl.Series(self.probability(self.margin(struct.struct.unnest().to_numpy())), dtype=pl.Float64)

    def predict(self, *columns: str) -> "pl.Expr":
        import polars as pl

        return pl.struct(*columns).map_batches(self, return_dtype=pl.Float64)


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
