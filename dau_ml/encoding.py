from dataclasses import dataclass

import numpy as np

__all__ = ("FeatureEncoding",)


@dataclass(frozen=True)
class FeatureEncoding:
    """Per-feature affine encoding of float columns into unsigned integers.

    A value encodes as ``floor((x - offset) / scale)`` clipped to ``[0, 2**bits - 1]``, and a
    split threshold ``t`` encodes the same way (clipped to ``2**bits``), so ``x < t`` on floats
    becomes ``encode(x) < encode_threshold(t)`` on integers. A value equal to its threshold
    goes right on both sides, which matters because histogram split points are data values;
    the two disagree only when ``x < t`` and both fall in the same quantum.
    """

    offset: np.ndarray
    scale: np.ndarray
    bits: int

    @classmethod
    def fit(cls, X: np.ndarray, bits: int = 16) -> "FeatureEncoding":
        lo = X.min(axis=0).astype(np.float64)
        hi = X.max(axis=0).astype(np.float64)
        scale = (hi - lo) / (2**bits - 1)
        scale[scale == 0] = 1.0
        return cls(offset=lo, scale=scale, bits=bits)

    def encode(self, X: np.ndarray) -> np.ndarray:
        q = np.floor((np.asarray(X, dtype=np.float64) - self.offset) / self.scale)
        return np.clip(q, 0, 2**self.bits - 1).astype(np.int32)

    def encode_threshold(self, feature: int, threshold: float) -> int:
        b = np.floor((float(threshold) - self.offset[feature]) / self.scale[feature])
        return int(np.clip(b, 0, 2**self.bits))
