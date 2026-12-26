"""Linear models scored exactly on integers: the host form of a dot-product core.

A :class:`LinearScorer` holds the :class:`~dau_ml.dot_product.DotProductModel`
a dot-product core loads (``dot_product``) and what the core writes with it, so the host's
score and the card's are the same integers. Columns are integers; ``offset``
is added to each to stage it as an unsigned feature (0 for columns encoded
with :class:`~dau_ml.encoding.FeatureEncoding`, as a tree ensemble's are).

- :meth:`LinearScorer.from_sklearn` and :meth:`LinearScorer.from_coefficients`
  quantize a linear model, trained on the integer columns or on the float
  columns an encoding maps to them: each weight and the intercept become
  integers in fixed point with ``frac_bits`` fractional bits. One vector is a score (with a
  logistic link, a probability); several are a multiclass model, and the class
  is the vector with the largest score. The quantized model is the reference:
  near a class boundary it may disagree with the float model it came from.
- :meth:`LinearScorer.nearest_centroid` assigns a row to the nearest of up to
  16 integer centroids (k-means), exactly: ``argmin |x - c|^2`` is
  ``argmax 2 c.x - |c|^2``.
- :meth:`LinearScorer.similarity` is the dot product with a query vector, for
  a top-k over embeddings.

Every score is exact: features are 16 bits, weights 18 and there are at most
28 terms, so each sum stays far below 2**53 and float64 matrix products, the
host's fastest form, are exact.

:meth:`LinearScorer.predict` is :func:`dau_ml.predict_linear`, the native
plugin function of the compiled library (:mod:`dau_ml.native`), over the
integer columns, elementwise, a null wherever a column is null. Its one
keyword argument, ``model``, is a dict of plain data, and a serialized plan
gives it as the plugin node's ``kwargs["model"]``: ``weights`` (one list per
vector), ``bias``, ``op`` (``"score"`` or ``"argmax"``), ``frac_bits``,
``offset``, ``feature_bits`` (the unsigned width a staged column must fit)
and ``logistic``. ``scorer.model`` is that dict, and
:func:`linear_scorer_from_model` builds the scorer back from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dau_ml import native
from dau_ml.dot_product import BIAS_BITS, FEATURE_BITS, WEIGHT_BITS, DotOp, DotProductModel
from dau_ml.encoding import FeatureEncoding

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

__all__ = ("LinearScorer", "linear_scorer_from_model")

_FEATURE_MAX = (1 << FEATURE_BITS) - 1
_INT32_MAX = (1 << 31) - 1


def _fits(values: np.ndarray, bits: int) -> bool:
    return bool(np.all((values >= -(2.0 ** (bits - 1))) & (values < 2.0 ** (bits - 1))))


@dataclass(frozen=True)
class LinearScorer:
    """A dot-product model and what is read from it: vector 0's score
    (``DotOp.SCORE``) or the index of the best vector (``DotOp.ARGMAX``).
    ``logistic`` maps a score in fixed point with ``frac_bits`` fractional
    bits to a probability."""

    dot_product: DotProductModel
    op: DotOp
    frac_bits: int = 0
    offset: int = 0
    logistic: bool = False

    @classmethod
    def from_coefficients(cls, coef: Any, intercept: Any, *, logistic: bool = False, frac_bits: int | None = None) -> LinearScorer:
        """A linear model over unsigned 16-bit integer columns, ``coef`` one
        row per class (or one for a score) and ``intercept`` one per row.

        ``frac_bits`` defaults to the most that fit: every weight in 18
        signed bits, every intercept in 46 and, for a score, the largest
        score any row can reach in int32, so the core can always write it."""
        coef = np.atleast_2d(np.asarray(coef, dtype=np.float64))
        intercept = np.atleast_1d(np.asarray(intercept, dtype=np.float64))
        op = DotOp.SCORE if coef.shape[0] == 1 else DotOp.ARGMAX

        def quantized(bits: int) -> tuple[np.ndarray, np.ndarray] | None:
            weights, bias = np.round(coef * 2.0**bits), np.round(intercept * 2.0**bits)
            if not (_fits(weights, WEIGHT_BITS) and _fits(bias, BIAS_BITS)):
                return None
            weights, bias = weights.astype(np.int64), bias.astype(np.int64)
            if op is DotOp.SCORE and int(np.abs(bias).max() + np.abs(weights).sum() * _FEATURE_MAX) > _INT32_MAX:
                return None
            return weights, bias

        candidates = range(40, -1, -1) if frac_bits is None else (frac_bits,)
        for bits in candidates:
            found = quantized(bits)
            if found is not None:
                weights, bias = found
                model = DotProductModel(weights=tuple(map(tuple, weights.tolist())), bias=tuple(bias.tolist()))
                return cls(dot_product=model, op=op, frac_bits=bits, logistic=logistic)
        raise ValueError(f"the coefficients do not fit {WEIGHT_BITS}-bit weights at {'any' if frac_bits is None else frac_bits} fractional bits")

    @classmethod
    def from_sklearn(cls, estimator: Any, encoding: FeatureEncoding | None = None, frac_bits: int | None = None) -> LinearScorer:
        """A fitted scikit-learn linear model (``coef_`` and
        ``intercept_``). A binary classifier with ``predict_proba`` is a
        logistic score.

        With ``encoding=None`` the model was trained on the integer columns
        themselves. Otherwise it was trained on the float columns
        ``encoding`` encodes, and a column's integer ``q`` stands for the
        middle of its quantum, ``offset + scale * (q + 1/2)``."""
        coef = np.atleast_2d(np.asarray(estimator.coef_, dtype=np.float64))
        intercept = np.atleast_1d(np.asarray(estimator.intercept_, dtype=np.float64))
        if encoding is not None:
            intercept = intercept + coef @ (encoding.offset + encoding.scale / 2)
            coef = coef * encoding.scale
        logistic = coef.shape[0] == 1 and hasattr(estimator, "predict_proba")
        return cls.from_coefficients(coef, intercept, logistic=logistic, frac_bits=frac_bits)

    @classmethod
    def nearest_centroid(cls, centers: Any) -> LinearScorer:
        """Assignment to the nearest of ``centers`` (one row each, in the
        columns' units, rounded to integers), the lowest index on ties."""
        c = np.clip(np.round(np.atleast_2d(np.asarray(centers, dtype=np.float64))), 0, _FEATURE_MAX).astype(np.int64)
        model = DotProductModel(weights=tuple(map(tuple, (2 * c).tolist())), bias=tuple((-(c * c).sum(axis=1)).tolist()))
        return cls(dot_product=model, op=DotOp.ARGMAX)

    @classmethod
    def similarity(cls, query: Any, offset: int = 1 << (FEATURE_BITS - 1)) -> LinearScorer:
        """The dot product with an integer ``query`` over signed columns,
        each staged ``offset`` higher; the bias takes the offset back out."""
        q = np.asarray(query, dtype=np.int64)
        model = DotProductModel(weights=(tuple(q.tolist()),), bias=(-offset * int(q.sum()),))
        return cls(dot_product=model, op=DotOp.SCORE, offset=offset)

    def scores(self, columns: Any) -> np.ndarray:
        """Every vector's exact score, one row of ``columns`` (rows by
        features) at a time."""
        staged = np.asarray(columns, dtype=np.int64) + self.offset
        if staged.ndim != 2 or staged.shape[1] != self.dot_product.features:
            raise ValueError(f"columns are rows of {self.dot_product.features} features, got shape {staged.shape}")
        if staged.size and (staged.min() < 0 or staged.max() > _FEATURE_MAX):
            raise ValueError(f"a column staged {self.offset} higher does not fit {FEATURE_BITS} unsigned bits")
        weights = np.asarray(self.dot_product.weights, dtype=np.float64)
        return (staged.astype(np.float64) @ weights.T).astype(np.int64) + np.asarray(self.dot_product.bias, dtype=np.int64)

    def values(self, columns: Any) -> np.ndarray:
        """What the core writes per row: vector 0's score, or the index of
        the best vector."""
        scores = self.scores(columns)
        return scores[:, 0] if self.op is DotOp.SCORE else np.argmax(scores, axis=1)

    def probability(self, score: Any) -> np.ndarray:
        """The probability ``predict`` gives each integer score, computed by
        the same compiled code."""
        if not self.logistic:
            raise ValueError("only a logistic score has a probability")
        return native.linear_probability(score, self.frac_bits)

    def score_threshold(self, p: float, strict: bool) -> int:
        """Smallest score whose probability is above ``p`` (``strict``) or at
        least ``p``: a filter on the probability keeps exactly the rows at or
        above it, so it is the threshold the core loads. Past the reachable
        scores it is one beyond them on either side."""
        weights, bias = np.asarray(self.dot_product.weights[0]), self.dot_product.bias[0]
        lo = bias + int(np.minimum(weights, 0).sum()) * _FEATURE_MAX
        hi = bias + int(np.maximum(weights, 0).sum()) * _FEATURE_MAX + 1
        while lo < hi:
            mid = (lo + hi) // 2
            probability = self.probability(mid)[0]
            if probability > p or (not strict and probability == p):
                hi = mid
            else:
                lo = mid + 1
        return lo

    @property
    def model(self) -> dict[str, Any]:
        """The plain-data model :func:`dau_ml.predict_linear` takes, and a
        plan gives as its plugin node's ``kwargs["model"]``."""
        return {
            "weights": [list(vector) for vector in self.dot_product.weights],
            "bias": list(self.dot_product.bias),
            "op": self.op.name.lower(),
            "frac_bits": self.frac_bits,
            "offset": self.offset,
            "feature_bits": FEATURE_BITS,
            "logistic": self.logistic,
        }

    def predict(self, *columns: str) -> pl.Expr:
        """The model over ``columns`` as a polars expression: a probability
        (``Float64``) for a logistic score, else the score or the class
        (``Int64``)."""
        return native.predict_linear(*columns, model=self.model)


def linear_scorer_from_model(model: Mapping[str, Any]) -> LinearScorer:
    """The scorer whose ``predict`` made a ``predict_linear`` plugin call
    with ``model``, the keyword argument as read from a query plan."""
    vectors = DotProductModel(weights=tuple(map(tuple, model["weights"])), bias=tuple(model["bias"]))
    return LinearScorer(
        dot_product=vectors, op=DotOp[model["op"].upper()], frac_bits=model["frac_bits"], offset=model["offset"], logistic=model["logistic"]
    )
