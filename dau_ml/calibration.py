from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

__all__ = ("Calibrator", "brier", "reliability")


@dataclass(frozen=True)
class Calibrator:
    """Isotonic map from a margin to a calibrated probability: linear between
    the knots ``(x, y)``, ``x`` increasing and in the margin's units over
    ``2**frac_bits``, and the end knot's value past either end.

    The map is non-decreasing, so a filter ``probability > p`` is one comparison on the
    integer margin: ``margin >= margin_threshold(p)``.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    frac_bits: int

    @classmethod
    def fit(cls, margin: np.ndarray, y: np.ndarray, frac_bits: int) -> "Calibrator":
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(np.asarray(margin, dtype=np.float64) / 2**frac_bits, y)
        return cls(tuple(isotonic.X_thresholds_.tolist()), tuple(isotonic.y_thresholds_.tolist()), frac_bits)

    def __call__(self, margin: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(margin, dtype=np.float64) / 2**self.frac_bits, self.x, self.y)

    def margin_threshold(self, p: float) -> int:
        """Smallest integer margin whose calibrated probability exceeds ``p``; the int64
        minimum when every margin does and the int64 maximum when none does."""
        scale = 2**self.frac_bits
        lo = int(np.floor(self.x[0] * scale)) - 1
        hi = int(np.ceil(self.x[-1] * scale)) + 1
        if self(np.array([lo]))[0] > p:
            return int(np.iinfo(np.int64).min)
        if self(np.array([hi]))[0] <= p:
            return int(np.iinfo(np.int64).max)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self(np.array([mid]))[0] > p:
                hi = mid
            else:
                lo = mid
        return hi


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Per-bin row count, mean predicted probability and observed positive rate over
    equal-width bins of ``p``, and the expected calibration error (count-weighted mean gap)."""
    index = np.minimum((np.asarray(p) * bins).astype(np.int64), bins - 1)
    count = np.bincount(index, minlength=bins)
    safe = np.maximum(count, 1)
    predicted = np.bincount(index, weights=p, minlength=bins) / safe
    observed = np.bincount(index, weights=y, minlength=bins) / safe
    ece = float(np.sum(count * np.abs(predicted - observed)) / count.sum())
    return count, predicted, observed, ece
