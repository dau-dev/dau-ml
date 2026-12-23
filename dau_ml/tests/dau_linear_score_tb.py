"""The cocotb bench for ``linear-score``: every row against the golden over
field bindings, int32 extremes and random batches under backpressure on both
sides, scores on the int32 bounds, unused terms, a range error and a torn
row, each closing out once the rows before it have left, config latching per
batch and the declared rate."""

from __future__ import annotations

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_ml.linear import INT32_MAX, INT32_MIN, RowStageErrorCode, linear_score
from dau_ml.tests.row_stage_tb import Row, assert_quiet, collect, drive_config, expect_error, pack_rows, run, send_words, start, unpack_rows

# the rate probe reads the core's declared ingest from the registry
load_config(["+dau-ml=cores"])

_RNG = random.Random(0x11EA)


def _row(field) -> Row:
    return (field(), field(), field(), field())


_ROWS = [_row(lambda: _RNG.randint(-30_000, 30_000)) for _ in range(23)]


def _config(fields=(0, 1, 2, 3), weights=(0, 0, 0, 0), bias: int = 0, dst: int = 0) -> dict[str, int]:
    config = {"cfg_dst_field": dst, "cfg_bias": bias}
    config.update({f"cfg_field_{i}": field for i, field in enumerate(fields)})
    config.update({f"cfg_weight_{i}": weight for i, weight in enumerate(weights)})
    return config


def _golden(rows, fields=(0, 1, 2, 3), weights=(0, 0, 0, 0), bias: int = 0, dst: int = 0):
    out = []
    for row in rows:
        terms = {}
        for i, (field, weight) in enumerate(zip(fields, weights, strict=True)):
            terms[f"x{i}"], terms[f"w{i}"] = row[field], weight
        fields_out = list(row)
        fields_out[dst] = linear_score(bias=bias, **terms)
        out.append(tuple(fields_out))
    return out


async def _run_case(dut, rows, fields, weights, bias, dst, **patterns):
    out = await run(dut, rows, _config(fields, weights, bias, dst), **patterns)
    assert out == _golden(rows, fields, weights, bias, dst), (fields, weights, bias, dst)


@cocotb.test()
async def every_binding_matches_golden(dut):
    await start(dut, _config())
    weights = (3, -7, 11, 5)
    for fields in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 1, 1, 1), (2, 0, 3, 2)):
        for dst in range(4):
            await _run_case(dut, _ROWS, fields, weights, -1234, dst)


@cocotb.test()
async def unused_terms_count_zero_whatever_they_select(dut):
    """A tile with fewer terms fixes the rest at weight 0: they add nothing,
    even over a field of int32 extremes."""
    await start(dut, _config())
    rows = [(INT32_MIN, 5, INT32_MAX, -3), (INT32_MAX, -9, INT32_MIN, 8)]
    for used in range(1, 5):
        weights = tuple((4, -6, 9, 2)[i] if i < used else 0 for i in range(4))
        await _run_case(dut, rows, (1, 3, 1, 3)[:used] + (0, 2, 0, 2)[used:], weights, 77, 1)


@cocotb.test()
async def scores_on_the_int32_bounds_are_written(dut):
    await start(dut, _config())
    rows = [(INT32_MAX, 0, 0, 0), (INT32_MIN, 0, 0, 0), (1, INT32_MAX, -1, 0), (-1, INT32_MIN, 0, 1)]
    await _run_case(dut, rows[:2], (0, 1, 2, 3), (1, 0, 0, 0), 0, 2)
    await _run_case(dut, rows[2:], (0, 1, 2, 3), (0, 1, 0, 0), 0, 3)
    # INT32_MIN * -1 leaves int32 on its own, and the bias brings it back
    await _run_case(dut, [(INT32_MIN, 0, 0, 0)], (0, 1, 2, 3), (-1, 0, 0, 0), -1, 1)
    # products far outside int32 that cancel exactly
    big = [(INT32_MIN, INT32_MIN, INT32_MAX, INT32_MAX)]
    await _run_case(dut, big, (0, 1, 2, 3), (INT32_MAX, -INT32_MAX, INT32_MAX, -INT32_MAX), 5, 0)
    # 2**62 - 2**62 + 2**31 - 1: the bound, from products near 2**62
    await _run_case(dut, big, (0, 1, 2, 3), (INT32_MIN, 0, INT32_MIN, 0), -1, 0)


async def _collect_until_status(dut, ready_pattern=(1,)) -> tuple[list[int], tuple[int, int]]:
    """The words forwarded ahead of a close-out, and its status; none of
    them may carry output_last."""
    words: list[int] = []
    dut.status_ready.value = 1
    for index in range(100_000):
        ready = ready_pattern[index % len(ready_pattern)]
        dut.output_ready.value = ready
        await ReadOnly()
        fired = ready == 1 and int(dut.output_valid.value) == 1
        if fired:
            assert int(dut.output_last.value) == 0, "output_last ahead of an error close-out"
            words.append(int(dut.output_data.value))
        status = int(dut.status_valid.value) == 1
        observed = (int(dut.status_error.value), int(dut.status_error_code.value))
        await RisingEdge(dut.clk)
        if status:
            dut.status_ready.value = 0
            dut.output_ready.value = 0
            return words, observed
    raise AssertionError("timed out waiting for a close-out")


@cocotb.test()
async def a_score_outside_int32_forwards_the_rows_before_it_then_reports_range(dut):
    await start(dut, _config())
    weights = (2, 0, 0, 0)
    for bad in (0, 5, 22):
        rows = [(index, 0, 0, 0) for index in range(23)]
        rows[bad] = (INT32_MAX // 2 + 1, 0, 0, 0)
        try:
            _golden(rows, weights=weights)
            raise AssertionError("the golden must refuse a score outside int32")
        except ValueError:
            pass
        for ready in ((1,), (0, 1, 1)):
            drive_config(dut, _config(weights=weights, dst=1))
            send = cocotb.start_soon(send_words(dut, pack_rows(rows)))
            words, status = await _collect_until_status(dut, ready)
            await send
            assert status == (1, RowStageErrorCode.RANGE), status
            assert unpack_rows(words) == _golden(rows[:bad], weights=weights, dst=1), bad
            await assert_quiet(dut)
            await _run_case(dut, rows[:bad] + rows[bad + 1 :], (0, 1, 2, 3), weights, 0, 1)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, _config())
    drive_config(dut, _config(weights=(1, 2, 3, 4)))
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)[:-1]))
    await expect_error(dut, RowStageErrorCode.STREAM)
    await send
    await assert_quiet(dut)
    await _run_case(dut, _ROWS, (0, 1, 2, 3), (1, 2, 3, 4), 9, 2)


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, _config())
    config = _config((1, 2, 3, 0), (5, -5, 7, 1), 3, 2)
    drive_config(dut, config)
    send = cocotb.start_soon(send_words(dut, pack_rows(_ROWS)))
    for _ in range(6):
        await RisingEdge(dut.clk)
    drive_config(dut, _config((0, 0, 0, 0), (9, 9, 9, 9), -8, 1))
    words = await collect(dut)
    await send
    assert unpack_rows(words) == _golden(_ROWS, (1, 2, 3, 0), (5, -5, 7, 1), 3, 2)


@cocotb.test()
async def backpressure_on_both_sides(dut):
    await start(dut, _config())
    for ready, valid in (((1, 0, 0, 1, 0), (1,)), ((1,), (1, 0, 1, 1, 0)), ((0, 1), (0, 0, 1)), ((0, 0, 0, 1), (1,))):
        await _run_case(dut, _ROWS, (3, 1, 0, 2), (-2, 13, 6, -9), 100, 3, ready_pattern=ready, valid_pattern=valid)


@cocotb.test()
async def constrained_random_batches_match_golden(dut):
    await start(dut, _config())
    rng = random.Random(0x5C0E)
    for _ in range(60):
        rows = [
            _row(lambda: rng.choice((INT32_MIN, INT32_MAX, 0, -1)) if rng.random() < 0.05 else rng.randint(-40_000, 40_000))
            for _ in range(rng.randint(1, 12))
        ]
        fields = tuple(rng.randrange(4) for _ in range(4))
        weights = tuple(rng.randint(-120, 120) for _ in range(4))
        bias, dst = rng.randint(-1000, 1000), rng.randrange(4)
        try:
            expected = _golden(rows, fields, weights, bias, dst)
        except ValueError:
            # a score past int32 over the extremes has its own test
            continue
        ready = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        valid = tuple(rng.choice((0, 1)) for _ in range(rng.randint(1, 5))) + (1,)
        out = await run(dut, rows, _config(fields, weights, bias, dst), ready_pattern=ready, valid_pattern=valid)
        assert out == expected


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, _config())
    drive_config(dut, _config((1, 2, 3, 0), (3, 1, 4, 1), 5, 2))
    words = pack_rows([(index, -index, 2 * index, 7) for index in range(256)])
    await assert_sustained_ingest(dut, "linear-score", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2)
