"""Dot-product core: every output beat equals the golden's for both
operations, under backpressure, across batches, thresholds and reloads; ties
go to the lowest lane; a written score outside int32 and an image of the
wrong length close out with their errors; the declared rate holds.

The core's lane count arrives in ``DAU_DOT_PRODUCT_LANES``, the LANES the
bench's build was elaborated with."""

from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.dau_wide_field_sum_aggregation_tb import _send_beats
from dau_core.tests.cocotb_benches.dau_wide_row_predicate_filter_tb import _collect_output, _expect_error
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_ml.dot_product import FEATURE_BITS, FEATURES, NO_THRESHOLD, DotOp, DotProductModel, dot_product_outputs

ERR_LOAD = 3
ERR_RANGE = 4
SLOTS = 4
PAD = (1 << (SLOTS * 128)) - 1
MASK32 = (1 << 32) - 1
BEAT_ENTRIES = SLOTS * 4


def _lanes() -> int:
    return int(os.environ["DAU_DOT_PRODUCT_LANES"])


def _small(vectors: int, seed: int, features: int = FEATURES) -> DotProductModel:
    """Weights and biases small enough that every score fits int32, so a
    SCORE is always written."""
    rng = random.Random(seed)
    return DotProductModel(
        weights=tuple(tuple(rng.randint(-40, 40) for _ in range(features)) for _ in range(vectors)),
        bias=tuple(rng.randint(-(1 << 24), 1 << 24) for _ in range(vectors)),
    )


def _features(beat: int, model: DotProductModel) -> list[int]:
    return [(beat >> (64 + FEATURE_BITS * f)) & ((1 << FEATURE_BITS) - 1) for f in range(model.features)]


def _expected(model: DotProductModel, beats, *, op: DotOp, dst: int, threshold: int) -> list[int]:
    rows = [beat for beat in beats if beat != PAD]
    values = iter(dot_product_outputs(model, [_features(beat, model) for beat in rows], op=op, threshold=threshold))
    out = []
    for beat in beats:
        value = None if beat == PAD else next(values)
        if value is None:
            out.append(PAD)
            continue
        row = beat & ((1 << 128) - 1) & ~(MASK32 << (32 * dst))
        out.append((PAD & ~((1 << 128) - 1)) | row | ((value & MASK32) << (32 * dst)))
    return out


async def _start(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start(start_high=False))
    dut.rst.value = 1
    dut.cfg_load.value = 0
    dut.cfg_op.value = 0
    dut.cfg_dst_field.value = 0
    dut.input_valid.value = 0
    dut.input_data.value = 0
    dut.input_last.value = 0
    dut.output_ready.value = 0
    dut.status_ready.value = 0
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


def _image_beats(model: DotProductModel, threshold: int) -> list[int]:
    entries = list(model.image(_lanes(), threshold))
    entries += [0] * (-len(entries) % BEAT_ENTRIES)
    return [sum(entry << (32 * i) for i, entry in enumerate(entries[start : start + BEAT_ENTRIES])) for start in range(0, len(entries), BEAT_ENTRIES)]


async def _load(dut, model: DotProductModel, threshold: int = NO_THRESHOLD) -> None:
    """Stream the image and take the success close-out; nothing is forwarded."""
    dut.cfg_load.value = 1
    dut.output_ready.value = 1
    await _send_beats(dut, _image_beats(model, threshold))
    for _ in range(BEAT_ENTRIES + 64):
        await ReadOnly()
        assert int(dut.output_valid.value) == 0, "a load forwarded a beat"
        if int(dut.status_valid.value) == 1:
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError("the load never closed out")
    assert int(dut.status_error.value) == 0
    await RisingEdge(dut.clk)
    dut.status_ready.value = 1
    await RisingEdge(dut.clk)
    dut.status_ready.value = 0
    dut.output_ready.value = 0
    dut.cfg_load.value = 0


async def _score(dut, model, beats, *, op: DotOp, dst: int, threshold: int = NO_THRESHOLD, ready_pattern=(1,)) -> list[int]:
    dut.cfg_op.value = int(op)
    dut.cfg_dst_field.value = dst
    sender = cocotb.start_soon(_send_beats(dut, beats))
    output = await _collect_output(dut, ready_pattern, expect_beats=len(beats))
    await sender
    assert output == _expected(model, beats, op=op, dst=dst, threshold=threshold), (op, dst, threshold)
    return output


def _median(model: DotProductModel, beats, op: DotOp) -> int:
    scores = sorted((max if op is DotOp.ARGMAX else lambda s: s[0])(model.scores(_features(b, model))) for b in beats if b != PAD)
    return scores[len(scores) // 2]


@cocotb.test()
async def both_operations_match_golden_under_backpressure(dut):
    """SCORE with weights small enough to write every score, ARGMAX with
    weights and biases over their full range, each with no threshold and
    with one that drops about half the rows."""
    await _start(dut)
    lanes = _lanes()
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        beats = [rng.getrandbits(SLOTS * 128) for _ in range(61)]
        beats[4] = beats[33] = PAD
        for op, model in ((DotOp.SCORE, _small(lanes, seed)), (DotOp.ARGMAX, DotProductModel.random(lanes, seed=seed))):
            await _load(dut, model)
            await _score(dut, model, beats, op=op, dst=seed % 4, ready_pattern=(1, 0, 0))
            threshold = _median(model, beats, op)
            await _load(dut, model, threshold)
            output = await _score(dut, model, beats, op=op, dst=3, threshold=threshold, ready_pattern=(1, 1, 0))
            dropped = sum(beat == PAD for beat in output) - 2
            assert 0 < dropped < len(beats) - 2, "the threshold keeps some rows and drops others"


@cocotb.test()
async def a_model_with_fewer_vectors_and_features_pads_its_lanes(dut):
    """Unused lanes never win an ARGMAX, even against scores near the
    bottom of the range, and unused features weigh nothing."""
    await _start(dut)
    lanes = _lanes()
    rng = random.Random(21)
    beats = [rng.getrandbits(SLOTS * 128) for _ in range(40)]
    used = max(1, lanes // 2)
    model = DotProductModel(weights=((-(1 << 17),) * 5,) * used, bias=tuple(-(1 << 45) + k for k in range(used)))
    await _load(dut, model)
    await _score(dut, model, beats, op=DotOp.ARGMAX, dst=2)
    narrow = _small(1, 22, features=3)
    await _load(dut, narrow)
    await _score(dut, narrow, beats, op=DotOp.SCORE, dst=0)


@cocotb.test()
async def ties_go_to_the_lowest_lane(dut):
    lanes = _lanes()
    if lanes == 1:
        return
    await _start(dut)
    rng = random.Random(5)
    beats = [rng.getrandbits(SLOTS * 128) for _ in range(24)]
    vector = tuple(rng.randint(-100, 100) for _ in range(FEATURES))
    # every lane the same but the first, which is worse: lane 1 wins every row
    worse = tuple(w - 1 for w in vector)
    model = DotProductModel(weights=(worse,) + (vector,) * (lanes - 1), bias=(0,) * lanes)
    await _load(dut, model)
    output = await _score(dut, model, beats, op=DotOp.ARGMAX, dst=1)
    assert {(beat >> 32) & MASK32 for beat in output} == {1}


@cocotb.test()
async def batches_reuse_the_core_with_their_own_config(dut):
    await _start(dut)
    rng = random.Random(7)
    model = DotProductModel.random(_lanes(), seed=7)
    small = _small(_lanes(), 7)
    batches = [
        [rng.getrandbits(SLOTS * 128)],
        [PAD] * 3,
        [rng.getrandbits(SLOTS * 128) for _ in range(40)],
        [rng.getrandbits(SLOTS * 128) for _ in range(5)],
    ]
    for loaded, op in ((model, DotOp.ARGMAX), (small, DotOp.SCORE)):
        await _load(dut, loaded)
        for index, beats in enumerate(batches):
            await _score(dut, loaded, beats, op=op, dst=index % 4, ready_pattern=(1, 0))


@cocotb.test()
async def a_reload_between_batches_replaces_the_model(dut):
    await _start(dut)
    rng = random.Random(11)
    beats = [rng.getrandbits(SLOTS * 128) for _ in range(33)]
    first = _small(_lanes(), 11)
    await _load(dut, first)
    before = await _score(dut, first, beats, op=DotOp.SCORE, dst=0)
    second = _small(_lanes(), 12)
    await _load(dut, second)
    after = await _score(dut, second, beats, op=DotOp.SCORE, dst=0)
    assert before != after
    assert await _score(dut, second, beats, op=DotOp.SCORE, dst=0) == after


async def _collect_until_status(dut) -> tuple[list[int], tuple[int, int]]:
    beats: list[int] = []
    dut.output_ready.value = 1
    dut.status_ready.value = 1
    for _ in range(10_000):
        await ReadOnly()
        if int(dut.output_valid.value) == 1:
            assert int(dut.output_last.value) == 0, "output_last ahead of an error close-out"
            beats.append(int(dut.output_data.value))
        status = int(dut.status_valid.value) == 1
        observed = (int(dut.status_error.value), int(dut.status_error_code.value))
        await RisingEdge(dut.clk)
        if status:
            dut.status_ready.value = 0
            dut.output_ready.value = 0
            return beats, observed
    raise AssertionError("timed out waiting for a close-out")


@cocotb.test()
async def a_score_outside_int32_drops_the_rest_of_the_batch_and_reports_range(dut):
    """Only a row that is kept writes its score: below the threshold, a
    score outside int32 is no error. The rows ahead of the bad one leave,
    then the batch closes out, and the core scores the next batch."""
    await _start(dut)
    lanes = _lanes()
    model = DotProductModel(weights=((1 << 16,) + (0,) * (FEATURES - 1),) * lanes, bias=(0,) * lanes)

    def beat(feature0: int) -> int:
        return (rng.getrandbits(SLOTS * 128) & ~(((1 << FEATURE_BITS) - 1) << 64)) | (feature0 << 64)

    rng = random.Random(13)
    for bad in (0, 9, 19):
        beats = [beat(rng.randrange(1 << 14)) for _ in range(20)]
        beats[bad] = beat(1 << 15)  # 2**31: one past int32
        await _load(dut, model)
        dut.cfg_op.value = int(DotOp.SCORE)
        dut.cfg_dst_field.value = 2
        sender = cocotb.start_soon(_send_beats(dut, beats))
        forwarded, status = await _collect_until_status(dut)
        await sender
        assert status == (1, ERR_RANGE), status
        assert forwarded == _expected(model, beats[:bad], op=DotOp.SCORE, dst=2, threshold=NO_THRESHOLD)
        # above the bad score the threshold drops it: no error
        await _load(dut, model, (1 << 31) + 1)
        await _score(dut, model, beats, op=DotOp.SCORE, dst=2, threshold=(1 << 31) + 1)
        # and ARGMAX writes a lane, never the score
        await _load(dut, model)
        await _score(dut, model, beats, op=DotOp.ARGMAX, dst=2)


@cocotb.test()
async def an_image_of_the_wrong_length_reports_a_load_error(dut):
    await _start(dut)
    model = _small(_lanes(), 5)
    image = _image_beats(model, NO_THRESHOLD)
    for beats in (image[:-1], [*image, 0]):
        if not beats:
            continue
        dut.cfg_load.value = 1
        dut.output_ready.value = 1
        await _send_beats(dut, beats)
        await _expect_error(dut, ERR_LOAD)
        assert int(dut.output_valid.value) == 0
    await _load(dut, model)
    rng = random.Random(5)
    await _score(dut, model, [rng.getrandbits(SLOTS * 128) for _ in range(9)], op=DotOp.SCORE, dst=1)


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await _start(dut)
    rng = random.Random(17)
    await _load(dut, DotProductModel.random(_lanes(), seed=17))
    dut.cfg_op.value = int(DotOp.ARGMAX)
    beats = [rng.getrandbits(SLOTS * 128) for _ in range(300)]
    # the simulator runs in a process of its own, where the registry floor is
    # read from this package's group only once it is composed
    load_config(["+dau-ml=cores"])
    await assert_sustained_ingest(dut, "dot-product", send=lambda: _send_beats(dut, beats), input_beats=len(beats), params={"LANES": _lanes()})
