"""Tree-ensemble cores: every output beat equals the golden's, under backpressure,
across batches and, for the memory-backed core, across reloads, including a
model smaller than the core in every dimension. A memory-backed core takes
its margin threshold from the LOAD image, a baked one from ``cfg_threshold``.

The memory-backed core's shape arrives as JSON in ``DAU_TREE_ENSEMBLE_SHAPE``,
the parameters its build was elaborated with; it reads its features from
field 2 of a four-slot beat. A baked core's generator arrives as JSON in
``DAU_TREE_ENSEMBLE_GENERATOR``, so the bench scores with the exact shape,
beat and model the source was rendered from."""

from __future__ import annotations

import os
import random
from typing import NamedTuple

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge
from dau_core.config import load_config
from dau_core.tests.cocotb_benches.dau_wide_field_sum_aggregation_tb import _send_beats
from dau_core.tests.cocotb_benches.dau_wide_row_predicate_filter_tb import _collect_output, _expect_error
from dau_core.tests.cocotb_benches.rate_probe import assert_sustained_ingest

from dau_ml.tree_ensemble import NO_THRESHOLD, TreeEnsembleModel, TreeEnsembleShape, tree_ensemble_margins
from dau_ml.tree_ensemble_generator import TreeEnsembleCoreGenerator

ERR_LOAD = 3
MASK32 = (1 << 32) - 1


class Core(NamedTuple):
    """What the bench needs to know of the core under test."""

    shape: TreeEnsembleShape
    slots: int
    feature_field: int
    baked: TreeEnsembleModel | None  # the rendered model; None for the memory-backed core

    @property
    def memory_backed(self) -> bool:
        return self.baked is None


def _core() -> Core:
    if "DAU_TREE_ENSEMBLE_GENERATOR" in os.environ:
        generator = TreeEnsembleCoreGenerator.model_validate_json(os.environ["DAU_TREE_ENSEMBLE_GENERATOR"])
        return Core(generator.shape, generator.slots, generator.feature_field, generator.baked_model())
    return Core(TreeEnsembleShape.model_validate_json(os.environ["DAU_TREE_ENSEMBLE_SHAPE"]), 4, 2, None)


def _pad(core: Core) -> int:
    return (1 << (core.slots * 128)) - 1


def _random_beat(core: Core, rng: random.Random) -> int:
    """Random bits everywhere: the row's own fields, the features and any payload."""
    return rng.getrandbits(core.slots * 128)


def _features(core: Core, beat: int, count: int) -> list[int]:
    """The first ``count`` features of ``beat``, each as wide as the core's."""
    offset = 32 * core.feature_field
    bits = core.shape.feature_bits
    return [(beat >> (offset + bits * f)) & ((1 << bits) - 1) for f in range(count)]


def _expected(core: Core, model: TreeEnsembleModel, beats, *, dst: int, threshold: int) -> list[int]:
    pad = _pad(core)
    rows = [beat for beat in beats if beat != pad]
    margins = iter(tree_ensemble_margins(model, [_features(core, beat, model.shape.features) for beat in rows]))
    out = []
    for beat in beats:
        if beat == pad:
            out.append(pad)
            continue
        margin = next(margins)
        if margin < threshold:
            out.append(pad)
        else:
            row = beat & ((1 << 128) - 1) & ~(MASK32 << (32 * dst))
            out.append((pad & ~((1 << 128) - 1)) | row | ((margin & MASK32) << (32 * dst)))
    return out


def _drive_config(dut, *, load: bool = False, dst: int = 0, threshold: int = NO_THRESHOLD) -> None:
    """The config ports; ``threshold`` reaches only a baked core, which has
    no LOAD image to carry it."""
    if _core().memory_backed:
        dut.cfg_load.value = int(load)
    else:
        dut.cfg_threshold.value = threshold & MASK32
    dut.cfg_dst_field.value = dst


async def _start(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start(start_high=False))
    dut.rst.value = 1
    _drive_config(dut)
    dut.input_valid.value = 0
    dut.input_data.value = 0
    dut.input_last.value = 0
    dut.output_ready.value = 0
    dut.status_ready.value = 0
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


def _image_beats(core: Core, model: TreeEnsembleModel, threshold: int) -> list[int]:
    per_beat = core.slots * 4
    entries = list(model.image(threshold))
    entries += [0] * (-len(entries) % per_beat)
    return [sum(entry << (32 * i) for i, entry in enumerate(entries[start : start + per_beat])) for start in range(0, len(entries), per_beat)]


async def _load(dut, model: TreeEnsembleModel, threshold: int) -> None:
    """Stream the image and take the success close-out; nothing is forwarded."""
    core = _core()
    _drive_config(dut, load=True)
    dut.output_ready.value = 1
    await _send_beats(dut, _image_beats(core, model, threshold))
    for _ in range(core.slots * 4 + 64):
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


async def _model(dut, seed: int, threshold: int = NO_THRESHOLD) -> TreeEnsembleModel:
    """The model the core scores with: loaded with ``threshold`` when
    memory-backed, rendered otherwise."""
    core = _core()
    if core.baked is not None:
        return core.baked
    model = TreeEnsembleModel.random(core.shape, seed)
    await _load(dut, model, threshold)
    return model


async def _threshold(dut, model: TreeEnsembleModel, threshold: int) -> None:
    """Set the margin threshold: a reload of the same model when
    memory-backed; a baked core takes it with each batch's config."""
    if _core().memory_backed:
        await _load(dut, model, threshold)


async def _score(dut, model, beats, *, dst: int, threshold: int = NO_THRESHOLD, ready_pattern=(1,)) -> list[int]:
    """Score ``beats``; ``threshold`` is the one the core holds (loaded, or
    driven here on a baked core)."""
    core = _core()
    _drive_config(dut, dst=dst, threshold=threshold)
    sender = cocotb.start_soon(_send_beats(dut, beats))
    output = await _collect_output(dut, ready_pattern, expect_beats=len(beats))
    await sender
    assert output == _expected(core, model, beats, dst=dst, threshold=threshold)
    return output


def _median_margin(core: Core, model: TreeEnsembleModel, beats) -> int:
    pad = _pad(core)
    margins = sorted(tree_ensemble_margins(model, [_features(core, b, model.shape.features) for b in beats if b != pad]))
    return margins[len(margins) // 2]


@cocotb.test()
async def random_ensembles_match_golden_under_backpressure(dut):
    await _start(dut)
    core = _core()
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        model = await _model(dut, seed)
        beats = [_random_beat(core, rng) for _ in range(97)]
        beats[5] = beats[40] = _pad(core)
        await _score(dut, model, beats, dst=3, ready_pattern=(1, 0, 0))
        threshold = _median_margin(core, model, beats)
        await _threshold(dut, model, threshold)
        output = await _score(dut, model, beats, dst=2, threshold=threshold, ready_pattern=(1, 1, 0))
        dropped = sum(beat == _pad(core) for beat in output) - 2
        assert 0 < dropped < len(beats) - 2, "the threshold keeps some rows and drops others"


@cocotb.test()
async def two_thresholds_on_one_model_drop_the_rows_below_each(dut):
    """The same model at two thresholds, the second reached by a reload on a
    memory-backed core: each keeps exactly the rows at or above it, and a
    threshold holds across batches until the next load."""
    await _start(dut)
    core = _core()
    rng = random.Random(17)
    beats = [_random_beat(core, rng) for _ in range(64)]
    model = await _model(dut, 17)
    margins = sorted(tree_ensemble_margins(model, [_features(core, b, model.shape.features) for b in beats]))
    low, high = margins[len(margins) // 4], margins[3 * len(margins) // 4]
    kept = []
    for threshold in (low, high):
        await _threshold(dut, model, threshold)
        for _ in range(2):
            output = await _score(dut, model, beats, dst=1, threshold=threshold)
        kept.append(sum(beat != _pad(core) for beat in output))
    assert 0 < kept[1] < kept[0] < len(beats)


@cocotb.test()
async def batches_reuse_the_core_with_their_own_config(dut):
    await _start(dut)
    core = _core()
    rng = random.Random(7)
    model = await _model(dut, 7)
    batches = [
        [_random_beat(core, rng)],
        [_pad(core)] * 3,
        [_random_beat(core, rng) for _ in range(40)],
        [_random_beat(core, rng) for _ in range(5)],
    ]
    for index, beats in enumerate(batches):
        threshold = _median_margin(core, model, beats) if index % 2 and any(b != _pad(core) for b in beats) else NO_THRESHOLD
        await _threshold(dut, model, threshold)
        await _score(dut, model, beats, dst=index % 4, threshold=threshold, ready_pattern=(1, 0))


@cocotb.test()
async def a_reload_between_batches_replaces_the_model(dut):
    core = _core()
    if not core.memory_backed:
        return
    await _start(dut)
    rng = random.Random(11)
    beats = [_random_beat(core, rng) for _ in range(33)]
    first = await _model(dut, 11)
    before = await _score(dut, first, beats, dst=0)
    second = await _model(dut, 12)
    after = await _score(dut, second, beats, dst=0)
    assert before != after
    assert await _score(dut, second, beats, dst=0) == after


@cocotb.test()
async def a_model_smaller_than_the_core_scores_as_itself(dut):
    """Fewer trees, less depth, fewer and narrower features and narrower
    leaves than the core, padded to its shape on the host: each row scores
    as the smaller model scores the features it was encoded with."""
    core = _core()
    if not core.memory_backed:
        return
    await _start(dut)
    s = core.shape
    small = TreeEnsembleShape(
        trees=max(1, s.trees // 3),
        depth=max(1, s.depth - 2),
        features=max(1, s.features // 2),
        feature_bits=max(1, s.feature_bits - 4),
        leaf_bits=max(2, s.leaf_bits - 6),
    )
    model = TreeEnsembleModel.random(small, 19)
    await _load(dut, model.padded(s), NO_THRESHOLD)
    rng = random.Random(19)
    # the smaller model's features are encoded in its narrower width
    narrow = sum(((1 << s.feature_bits) - (1 << small.feature_bits)) << (32 * core.feature_field + s.feature_bits * f) for f in range(small.features))
    beats = [_random_beat(core, rng) & ~narrow for _ in range(48)]
    await _score(dut, model, beats, dst=2, ready_pattern=(1, 0))


@cocotb.test()
async def an_image_of_the_wrong_length_reports_a_load_error(dut):
    core = _core()
    if not core.memory_backed:
        return
    await _start(dut)
    model = TreeEnsembleModel.random(core.shape, 5)
    image = _image_beats(core, model, NO_THRESHOLD)
    for beats in (image[:-1], [*image, 0]):
        if not beats:
            continue
        _drive_config(dut, load=True)
        dut.output_ready.value = 1
        await _send_beats(dut, beats)
        await _expect_error(dut, ERR_LOAD)
        assert int(dut.output_valid.value) == 0
    await _load(dut, model, NO_THRESHOLD)
    rng = random.Random(5)
    await _score(dut, model, [_random_beat(core, rng) for _ in range(9)], dst=1)


@cocotb.test()
async def sustained_ingest_meets_registry_floor(dut):
    await _start(dut)
    core = _core()
    rng = random.Random(13)
    await _model(dut, 13)
    _drive_config(dut, dst=0)
    beats = [_random_beat(core, rng) for _ in range(300)]
    # the simulator runs in a process of its own, where the registry floor is
    # read from this package's group only once it is composed
    load_config(["+dau-ml=cores"])
    await assert_sustained_ingest(
        dut,
        "tree-ensemble" if core.memory_backed else "tree-ensemble-baked",
        send=lambda: _send_beats(dut, beats),
        input_beats=len(beats),
    )
