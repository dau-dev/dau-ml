"""The cocotb bench for ``row-tree-ensemble``: every row against the golden
under backpressure on both sides, fields on their thresholds and at the int32
extremes, across batches and reloads; an image of the wrong length, a margin
outside int32 and a torn row each close out with their error; config latches
per batch; the declared rate holds.

The core's shape arrives in ``DAU_ROW_TREE_TREES`` and ``DAU_ROW_TREE_DEPTH``,
the parameters the bench's build was elaborated with."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_ml.linear import INT32_MAX, INT32_MIN
from dau_ml.row_tree_ensemble import RowTreeEnsembleModel, RowTreeEnsembleShape, row_tree_ensemble_rows
from dau_ml.tests.row_stage_tb import Row, assert_quiet, collect, drive_config, expect_error, pack_rows, run, send_words, start, unpack_rows

# the rate probe reads the core's declared ingest from the registry
load_config(["+dau-ml=cores"])

ERR_STREAM = 2
ERR_LOAD = 3
ERR_RANGE = 4


def _shape() -> RowTreeEnsembleShape:
    return RowTreeEnsembleShape(trees=int(os.environ["DAU_ROW_TREE_TREES"]), depth=int(os.environ["DAU_ROW_TREE_DEPTH"]))


def _image_words(model: RowTreeEnsembleModel) -> list[int]:
    entries = model.image()
    return [entries[i] | (entries[i + 1] << 32) for i in range(0, len(entries), 2)]


async def _load(dut, model: RowTreeEnsembleModel) -> None:
    """Stream the image and take the clean close-out; nothing is forwarded."""
    drive_config(dut, {"cfg_load": 1, "cfg_dst_field": 0})
    dut.output_ready.value = 1
    await send_words(dut, _image_words(model))
    for _ in range(64):
        await ReadOnly()
        assert int(dut.output_valid.value) == 0, "a load forwarded a word"
        if int(dut.status_valid.value) == 1:
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError("the load never closed out")
    assert (int(dut.status_error.value), int(dut.status_error_code.value)) == (0, 0)
    await RisingEdge(dut.clk)
    dut.status_ready.value = 1
    await RisingEdge(dut.clk)
    dut.status_ready.value = 0
    dut.output_ready.value = 0
    drive_config(dut, {"cfg_load": 0})


def _rows(model: RowTreeEnsembleModel, rng: random.Random, count: int) -> list[Row]:
    """Random fields, some on a threshold of the model (equal goes right)
    and some at the int32 extremes."""
    thresholds = [t for tree in model.threshold for t in tree]

    def field() -> int:
        pick = rng.random()
        if pick < 0.3:
            return rng.choice(thresholds)
        if pick < 0.35:
            return rng.choice((INT32_MIN, INT32_MAX, 0, -1))
        return rng.randint(INT32_MIN, INT32_MAX)

    return [(field(), field(), field(), field()) for _ in range(count)]


async def _score(dut, model, rows, dst: int, **patterns) -> list[Row]:
    out = await run(dut, rows, {"cfg_load": 0, "cfg_dst_field": dst}, **patterns)
    assert out == row_tree_ensemble_rows(model, rows, cfg_dst_field=dst), dst
    return out


@cocotb.test()
async def random_ensembles_match_golden_under_backpressure(dut):
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        model = RowTreeEnsembleModel.random(_shape(), seed)
        await _load(dut, model)
        rows = _rows(model, rng, 41)
        for dst, ready, valid in ((0, (1,), (1,)), (1, (1, 0, 0), (1,)), (2, (1,), (1, 0, 1, 1, 0)), (3, (0, 1), (0, 0, 1))):
            await _score(dut, model, rows, dst, ready_pattern=ready, valid_pattern=valid)


@cocotb.test()
async def a_reload_replaces_the_model_and_batches_reuse_it(dut):
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    rng = random.Random(11)
    rows = _rows(RowTreeEnsembleModel.random(_shape(), 11), rng, 30)
    first = RowTreeEnsembleModel.random(_shape(), 11)
    await _load(dut, first)
    before = await _score(dut, first, rows, 2)
    second = RowTreeEnsembleModel.random(_shape(), 12)
    await _load(dut, second)
    after = await _score(dut, second, rows, 2)
    assert before != after
    for count in (1, 2, 17):
        await _score(dut, second, rows[:count], count % 4)


@cocotb.test()
async def an_image_of_the_wrong_length_reports_a_load_error(dut):
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    model = RowTreeEnsembleModel.random(_shape(), 5)
    image = _image_words(model)
    for words in (image[:-1], [*image, 0, 0], image[:1]):
        drive_config(dut, {"cfg_load": 1})
        send = cocotb.start_soon(send_words(dut, words))
        await expect_error(dut, ERR_LOAD)
        await send
        assert int(dut.output_valid.value) == 0
    await _load(dut, model)
    await _score(dut, model, _rows(model, random.Random(5), 9), 1)


async def _collect_until_status(dut) -> tuple[list[int], tuple[int, int]]:
    words: list[int] = []
    dut.output_ready.value = 1
    dut.status_ready.value = 1
    for _ in range(10_000):
        await ReadOnly()
        if int(dut.output_valid.value) == 1:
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
async def a_margin_outside_int32_forwards_the_rows_before_it_then_reports_range(dut):
    """Every tree's root splits field 0 at 0: a row with field 0 below it
    reaches the leaf of INT32_MAX in every tree, so with two trees or more
    its margin leaves int32; the other rows reach zeros."""
    shape = _shape()
    if shape.trees == 1:
        return
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    model = RowTreeEnsembleModel(
        shape=shape,
        feature=((0,) * shape.nodes,) * shape.trees,
        threshold=((0,) * shape.nodes,) * shape.trees,
        leaf=((INT32_MAX,) + (0,) * (shape.leaves - 1),) * shape.trees,
    )
    await _load(dut, model)
    for bad in (0, 6, 12):
        rows: list[Row] = [(index, index, -index, 7) for index in range(13)]
        rows[bad] = (-1, 3, 4, 5)
        drive_config(dut, {"cfg_load": 0, "cfg_dst_field": 3})
        send = cocotb.start_soon(send_words(dut, pack_rows(rows)))
        words, status = await _collect_until_status(dut)
        await send
        assert status == (1, ERR_RANGE), status
        assert unpack_rows(words) == row_tree_ensemble_rows(model, rows[:bad], cfg_dst_field=3), bad
        await assert_quiet(dut)
        await _score(dut, model, rows[:bad] + rows[bad + 1 :], 3)


@cocotb.test()
async def a_torn_row_reports_stream_and_recovers(dut):
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    model = RowTreeEnsembleModel.random(_shape(), 7)
    await _load(dut, model)
    rows = _rows(model, random.Random(7), 8)
    drive_config(dut, {"cfg_load": 0, "cfg_dst_field": 1})
    send = cocotb.start_soon(send_words(dut, pack_rows(rows)[:-1]))
    await expect_error(dut, ERR_STREAM)
    await send
    await assert_quiet(dut)
    await _score(dut, model, rows, 1)


@cocotb.test()
async def configuration_latches_per_batch(dut):
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    model = RowTreeEnsembleModel.random(_shape(), 9)
    await _load(dut, model)
    rows = _rows(model, random.Random(9), 20)
    drive_config(dut, {"cfg_load": 0, "cfg_dst_field": 2})
    send = cocotb.start_soon(send_words(dut, pack_rows(rows)))
    for _ in range(5):
        await RisingEdge(dut.clk)
    drive_config(dut, {"cfg_dst_field": 0})
    words = await collect(dut)
    await send
    assert unpack_rows(words) == row_tree_ensemble_rows(model, rows, cfg_dst_field=2)


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await start(dut, {"cfg_load": 0, "cfg_dst_field": 0})
    model = RowTreeEnsembleModel.random(_shape(), 13)
    await _load(dut, model)
    drive_config(dut, {"cfg_load": 0, "cfg_dst_field": 1})
    words = pack_rows(_rows(model, random.Random(13), 256))
    shape = _shape()
    params = {"TREES": shape.trees, "DEPTH": shape.depth}
    await assert_sustained_ingest(
        dut, "row-tree-ensemble", send=lambda: send_words(dut, words), input_beats=len(words), beats_per_row=2, params=params
    )
