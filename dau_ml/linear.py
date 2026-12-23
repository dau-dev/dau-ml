"""The linear-score row stage: an exact integer weighted sum of up to four
fields of a quad row, plus a bias, written into a field of the row.

``linear_score`` is the core's golden, called once per row with the tile's
placeholders by name: the columns ``x0`` to ``x3``, their weights ``w0`` to
``w3`` and ``bias``. A term the tile does not use is left out and counts
zero. Every operand is an int32, as the fields and the value ports are; the
sum is exact, and one outside int32 raises ``ValueError``, where the core
closes the batch out with :attr:`RowStageErrorCode.RANGE`.
"""

from __future__ import annotations

from enum import IntEnum

__all__ = ("INT32_MAX", "INT32_MIN", "RowStageErrorCode", "linear_score")

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


class RowStageErrorCode(IntEnum):
    """Status codes of the linear-score core; the values are its
    ``status_error_code`` wire encoding, the same as dau-timeseries' row
    stages."""

    OK = 0
    STREAM = 2  # hardware only: a row torn by input_last on its first word
    RANGE = 4  # a score outside int32; the golden raises ValueError


def linear_score(x0: int, w0: int, bias: int, x1: int = 0, w1: int = 0, x2: int = 0, w2: int = 0, x3: int = 0, w3: int = 0) -> int:
    """``bias + w0*x0 + w1*x1 + w2*x2 + w3*x3``, exact."""
    operands = {"x0": x0, "w0": w0, "bias": bias, "x1": x1, "w1": w1, "x2": x2, "w2": w2, "x3": x3, "w3": w3}
    for name, value in operands.items():
        if not INT32_MIN <= value <= INT32_MAX:
            raise ValueError(f"{name} {value} is not an int32")
    score = bias + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
    if not INT32_MIN <= score <= INT32_MAX:
        raise ValueError(f"the score {score} is outside int32")
    return score
