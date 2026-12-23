"""The linear-score golden against polars itself: every row's score is the
one polars computes, exact over int32 extremes, and a score outside int32 is
refused rather than wrapped."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dau_ml.linear import INT32_MAX, INT32_MIN, linear_score


@pytest.mark.parametrize("terms", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", range(3))
def test_linear_score_is_polars(terms: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    columns = {f"x{i}": rng.integers(-30_000, 30_000, 300) for i in range(terms)}
    weights = [int(w) for w in rng.integers(-10_000, 10_000, terms)]
    bias = int(rng.integers(-(1 << 29), 1 << 29))
    frame = pl.DataFrame(columns, schema=dict.fromkeys(columns, pl.Int64))
    expression = pl.lit(bias, pl.Int64)
    for i, weight in enumerate(weights):
        expression = pl.col(f"x{i}") * weight + expression
    expected = frame.select(expression.alias("score"))["score"].to_list()
    rows = frame.iter_rows(named=True)
    scores = [
        linear_score(bias=bias, **{name: value for i in range(terms) for name, value in ((f"x{i}", row[f"x{i}"]), (f"w{i}", weights[i]))})
        for row in rows
    ]
    assert scores == expected


def test_linear_score_is_exact_far_outside_int32_and_writes_its_bounds() -> None:
    # 2**62 - 2**62 + 2**31 - 1
    assert linear_score(x0=INT32_MIN, w0=INT32_MIN, x1=INT32_MAX, w1=INT32_MIN, bias=-1) == INT32_MAX
    assert linear_score(x0=INT32_MIN, w0=1, bias=0) == INT32_MIN
    assert linear_score(x0=7, w0=3, bias=-1, x3=5, w3=0) == 20


@pytest.mark.parametrize(
    ("operands", "match"),
    [
        ({"x0": INT32_MAX, "w0": 1, "bias": 1}, "outside int32"),
        ({"x0": INT32_MIN, "w0": -1, "bias": 0}, "outside int32"),
        ({"x0": 1, "w0": 1, "bias": INT32_MAX + 1}, "bias .* is not an int32"),
        ({"x0": 1, "w0": 1, "bias": 0, "x2": INT32_MIN - 1}, "x2 .* is not an int32"),
    ],
)
def test_linear_score_refuses_what_int32_cannot_hold(operands, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        linear_score(**operands)
