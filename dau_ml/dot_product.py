"""Integer dot products: the model a dot-product core evaluates, its golden and its LOAD image.

A model is one to :data:`MAX_LANES` weight vectors over up to
:data:`FEATURES` features. Features are unsigned :data:`FEATURE_BITS`-bit
integers (encoded on the host, as a tree ensemble's are), weights signed
:data:`WEIGHT_BITS`-bit integers and each vector's bias a signed
:data:`BIAS_BITS`-bit integer, so a vector's score, ``bias + w . x``, is
exact in :data:`SCORE_BITS` bits whatever the row.

The core writes one value per row (:class:`DotOp`): vector 0's score, or the
index of the vector with the largest score, the lowest on ties. It keeps a
row whose score (or best score) is at least a signed :data:`SCORE_BITS`-bit
threshold and drops the rest; :data:`NO_THRESHOLD` keeps every row. A
written score must fit int32: one that does not raises ``ValueError``, where
the core closes the batch out with ERR_RANGE. The threshold is the query's,
not the model's, so it travels in the LOAD image beside the model and a new
bound is a reload.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from enum import IntEnum

from dau_core.models import CheckedModel

__all__ = (
    "BIAS_BITS",
    "FEATURES",
    "FEATURE_BITS",
    "MAX_LANES",
    "NO_THRESHOLD",
    "SCORE_BITS",
    "WEIGHT_BITS",
    "DotOp",
    "DotProductModel",
    "dot_product_outputs",
)

FEATURES = 28
FEATURE_BITS = 16
WEIGHT_BITS = 18
BIAS_BITS = 46
SCORE_BITS = 48
MAX_LANES = 16
#: The smallest score: no score reaches below it, so a core loaded with it
#: keeps every row, and a lane the model does not use holds it as its bias.
NO_THRESHOLD = -(1 << (SCORE_BITS - 1))
_MASK32 = (1 << 32) - 1


class DotOp(IntEnum):
    """What the core writes into the row; the values are its ``cfg_op``
    encoding."""

    SCORE = 0  # vector 0's score
    ARGMAX = 1  # the index of the vector with the largest score, the lowest on ties


def _signed_fits(value: int, bits: int) -> bool:
    return -(1 << (bits - 1)) <= value < 1 << (bits - 1)


class DotProductModel(CheckedModel):
    """Weight vectors and their biases: ``weights[k][f]`` multiplies feature
    ``f`` in vector ``k``."""

    weights: tuple[tuple[int, ...], ...]
    bias: tuple[int, ...]

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        if not 1 <= len(self.weights) <= MAX_LANES:
            raise ValueError(f"a model has 1 to {MAX_LANES} weight vectors, got {len(self.weights)}")
        if not 1 <= self.features <= FEATURES or any(len(vector) != self.features for vector in self.weights):
            raise ValueError(f"every weight vector has the same number of features, 1 to {FEATURES}")
        if len(self.bias) != len(self.weights):
            raise ValueError(f"a model has one bias per weight vector: {len(self.weights)} vectors, {len(self.bias)} biases")
        if not all(_signed_fits(w, WEIGHT_BITS) for vector in self.weights for w in vector):
            raise ValueError(f"a weight does not fit {WEIGHT_BITS} signed bits")
        if not all(_signed_fits(b, BIAS_BITS) for b in self.bias):
            raise ValueError(f"a bias does not fit {BIAS_BITS} signed bits")

    @property
    def vectors(self) -> int:
        return len(self.weights)

    @property
    def features(self) -> int:
        return len(self.weights[0])

    @classmethod
    def random(cls, vectors: int, features: int = FEATURES, seed: int = 0) -> DotProductModel:
        """Uniform random weights and biases: a stand-in model for benches."""
        rng = random.Random(seed)
        top = 1 << (WEIGHT_BITS - 1)
        return cls(
            weights=tuple(tuple(rng.randrange(-top, top) for _ in range(features)) for _ in range(vectors)),
            bias=tuple(rng.randrange(-(1 << (BIAS_BITS - 1)), 1 << (BIAS_BITS - 1)) for _ in range(vectors)),
        )

    def scores(self, row: Sequence[int]) -> tuple[int, ...]:
        """Each vector's exact score on ``row``."""
        if len(row) != self.features:
            raise ValueError(f"a row has {self.features} features, got {len(row)}")
        if any(not 0 <= value < 1 << FEATURE_BITS for value in row):
            raise ValueError(f"a feature does not fit {FEATURE_BITS} unsigned bits")
        return tuple(b + sum(w * x for w, x in zip(vector, row, strict=True)) for vector, b in zip(self.weights, self.bias, strict=True))

    def output(self, row: Sequence[int], op: DotOp, threshold: int = NO_THRESHOLD) -> int | None:
        """What the core writes for ``row``, or None when the row's score
        (or best score) is below ``threshold`` and the row is dropped."""
        scores = self.scores(row)
        best = max(range(self.vectors), key=lambda k: (scores[k], -k))
        if DotOp(op) is DotOp.ARGMAX:
            return best if scores[best] >= threshold else None
        if scores[0] < threshold:
            return None
        if not _signed_fits(scores[0], 32):
            raise ValueError(f"the score {scores[0]} is outside int32")
        return scores[0]

    def image(self, lanes: int, threshold: int = NO_THRESHOLD) -> tuple[int, ...]:
        """The LOAD image for a core of ``lanes`` vectors: the ``threshold``
        (low word, then high), then per lane its bias (low, high) and its
        :data:`FEATURES` weights, each an unsigned 32-bit entry in two's
        complement. Features past the model's and lanes past its vectors
        hold zero weights; an unused lane's bias is :data:`NO_THRESHOLD`."""
        if not self.vectors <= lanes <= MAX_LANES:
            raise ValueError(f"a model of {self.vectors} vectors loads into a core of {self.vectors} to {MAX_LANES} lanes, not {lanes}")
        if not _signed_fits(threshold, SCORE_BITS):
            raise ValueError(f"a threshold is a signed {SCORE_BITS}-bit integer, got {threshold}")

        def wide(value: int) -> tuple[int, int]:
            return value & _MASK32, (value >> 32) & _MASK32

        entries = [*wide(threshold)]
        for lane in range(lanes):
            used = lane < self.vectors
            entries.extend(wide(self.bias[lane] if used else NO_THRESHOLD))
            weights = self.weights[lane] if used else ()
            entries.extend(w & _MASK32 for w in (*weights, *(0,) * (FEATURES - len(weights))))
        return tuple(entries)


def dot_product_outputs(model: DotProductModel, rows: Sequence[Sequence[int]], *, op: DotOp, threshold: int = NO_THRESHOLD) -> list[int | None]:
    """The golden: per row, the value the core writes, or None for a row it
    drops."""
    return [model.output(row, op, threshold) for row in rows]
