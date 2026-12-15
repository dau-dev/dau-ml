from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import xgboost as xgb

from dau_ml.calibration import Calibrator
from dau_ml.golden import IntegerEnsemble

if TYPE_CHECKING:
    import polars as pl
    from dau_core.tree_ensemble import TreeEnsembleModel

__all__ = ("Scorer", "from_xgboost")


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
        lo = sum(min(tree) for tree in self.tree_ensemble.leaf)
        hi = sum(max(tree) for tree in self.tree_ensemble.leaf) + 1
        while lo < hi:
            mid = (lo + hi) // 2
            probability = self.probability(np.array([mid]))[0]
            if probability > p or (not strict and probability == p):
                hi = mid
            else:
                lo = mid + 1
        return lo

    def __call__(self, struct: "pl.Series") -> "pl.Series":
        import polars as pl

        margin = self.ensemble.margin(struct.struct.unnest().to_numpy())
        return pl.Series(self.probability(margin), dtype=pl.Float64)

    def predict(self, *columns: str) -> "pl.Expr":
        import polars as pl

        return pl.struct(*columns).map_batches(self, return_dtype=pl.Float64)


def from_xgboost(booster: xgb.Booster, calibrator: Calibrator | None = None, feature_bits: int = 16, frac_bits: int = 16) -> Scorer:
    """A scorer for a binary-logistic booster trained on ``feature_bits``-bit
    encoded integers, with leaves at ``frac_bits`` fractional bits. Without a
    calibrator the probability is the booster's sigmoid of the margin."""
    ensemble = IntegerEnsemble.from_xgboost(booster, frac_bits=frac_bits)
    return Scorer(ensemble, ensemble.tree_ensemble(booster.num_features(), feature_bits), calibrator)
