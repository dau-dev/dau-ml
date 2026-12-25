"""The tree-ensemble model, its golden, its LOAD image, the baked generator's
refusals, the registered cores and the baked HDL against the golden. The
memory-backed core's bench runs at several shapes in test_benches."""

from __future__ import annotations

from pathlib import Path
from shutil import which

import pytest
from dau_core.cores import LoadImageKind
from dau_core.registry import core, core_group, tile

from dau_ml.tree_ensemble import FEATURE_FIELD, NO_THRESHOLD, TreeEnsembleModel, TreeEnsembleShape, tree_ensemble_margins
from dau_ml.tree_ensemble_generator import TreeEnsembleCoreGenerator

HDL = Path(__file__).parent.parent / "hdl"

SMALL = TreeEnsembleShape(trees=2, depth=2, features=3, feature_bits=4, leaf_bits=8)


def _small_model() -> TreeEnsembleModel:
    # tree 0: root on feature 0 < 5, then feature 1 < 3 (left) or feature 2 < 9 (right)
    # tree 1: every node on feature 2 < 8
    return TreeEnsembleModel(
        shape=SMALL,
        feature=((0, 1, 2), (2, 2, 2)),
        threshold=((5, 3, 9), (8, 8, 8)),
        leaf=((10, 20, 30, 40), (-1, -2, -3, -4)),
    )


def test_a_row_goes_left_below_its_threshold_and_sums_the_leaves() -> None:
    model = _small_model()
    # tree 0: 4 < 5 left, 2 < 3 left -> leaf 0; tree 1: 8 < 8 is false twice -> leaf 3
    assert model.margin((4, 2, 8)) == 10 - 4
    # tree 0: 5 < 5 is false -> right, then 0 < 9 -> leaf 2; tree 1: 0 < 8 twice -> leaf 0
    assert model.margin((5, 0, 0)) == 30 - 1
    assert tree_ensemble_margins(model, [(4, 2, 8), (5, 0, 0)]) == [6, 29]


def test_the_image_is_the_threshold_then_each_tree_nodes_then_leaves() -> None:
    image = _small_model().image(-7)
    assert len(image) == SMALL.image_entries == 1 + 2 * (3 + 4)
    assert image[0] == -7 & 0xFFFF_FFFF
    assert image[1:4] == ((0 << 16) | 5, (1 << 16) | 3, (2 << 16) | 9)
    assert image[4:8] == (10, 20, 30, 40)
    assert image[11:] == tuple(v & 0xFFFF_FFFF for v in (-1, -2, -3, -4))
    # a new threshold changes the first entry and nothing else
    assert _small_model().image(NO_THRESHOLD)[1:] == image[1:]
    with pytest.raises(ValueError, match="signed 32-bit"):
        _small_model().image(1 << 31)


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"feature": ((0, 1, 3), (2, 2, 2))}, "outside"),
        ({"threshold": ((16, 3, 9), (8, 8, 8))}, "threshold"),
        ({"leaf": ((128, 20, 30, 40), (-1, -2, -3, -4))}, "leaf"),
        ({"leaf": ((10, 20, 30), (-1, -2, -3, -4))}, "entries"),
    ],
)
def test_a_model_refuses_values_its_shape_cannot_hold(update, match) -> None:
    with pytest.raises(ValueError, match=match):
        _small_model().replace(**update)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("trees", 0, "trees"), ("depth", 9, "depth"), ("features", 0, "features"), ("feature_bits", 17, "feature_bits"), ("leaf_bits", 1, "leaf_bits")],
)
def test_a_shape_refuses_sizes_its_image_cannot_hold(field: str, value: int, match: str) -> None:
    sizes = {"trees": 2, "depth": 2, "features": 3, "feature_bits": 4, "leaf_bits": 8, field: value}
    with pytest.raises(ValueError, match=match):
        TreeEnsembleShape(**sizes)


def test_a_row_must_fit_the_shape() -> None:
    model = _small_model()
    with pytest.raises(ValueError, match="has 3 features, got 2"):
        model.margin((1, 2))
    with pytest.raises(ValueError, match="4 unsigned bits"):
        model.margin((16, 0, 0))


def test_a_shape_refuses_a_margin_wider_than_its_field() -> None:
    with pytest.raises(ValueError, match="margin"):
        TreeEnsembleShape(trees=1024, leaf_bits=24)


def test_a_random_model_is_a_function_of_its_seed() -> None:
    assert TreeEnsembleModel.random(SMALL, 3) == TreeEnsembleModel.random(SMALL, 3)
    assert TreeEnsembleModel.random(SMALL, 3) != TreeEnsembleModel.random(SMALL, 4)


def test_a_padded_model_scores_every_row_the_same() -> None:
    model = TreeEnsembleModel.random(SMALL, 9)
    larger = TreeEnsembleShape(trees=5, depth=4, features=6, feature_bits=8, leaf_bits=12)
    padded = model.padded(larger)
    assert padded.shape == larger
    rows = [[(17 * r + 5 * f) % 16 for f in range(SMALL.features)] for r in range(64)]
    assert tree_ensemble_margins(padded, [[*row, 255, 0, 7] for row in rows]) == tree_ensemble_margins(model, rows)
    with pytest.raises(ValueError, match="depth would shrink"):
        model.padded(SMALL.replace(depth=1))


def test_the_generator_refuses_rows_wider_than_a_beat_and_misplaced_models() -> None:
    with pytest.raises(ValueError, match="slots must be 1, 2, 4 or 8"):
        TreeEnsembleCoreGenerator(shape=SMALL, slots=3)
    with pytest.raises(ValueError, match="do not fit"):
        TreeEnsembleCoreGenerator(shape=TreeEnsembleShape(features=28, feature_bits=16), slots=2)
    with pytest.raises(ValueError, match="from field 3 do not fit"):
        TreeEnsembleCoreGenerator(shape=TreeEnsembleShape(features=28, feature_bits=16), slots=4, feature_field=3)
    with pytest.raises(ValueError, match="core of its own shape"):
        TreeEnsembleCoreGenerator(shape=SMALL.replace(trees=3), slots=1, model=_small_model())


def test_a_baked_core_renders_its_model_and_takes_its_threshold_on_a_port() -> None:
    baked = TreeEnsembleCoreGenerator(shape=SMALL, slots=1, model=_small_model()).render().text
    assert "cfg_load" not in baked and "cfg_threshold" in baked
    assert "THR_1 [TREES][2] = '{'{3, 9}, '{8, 8}}" in baked.replace("4'h", "")


def test_a_baked_level_is_one_stage() -> None:
    # the leaves, then one stage per adder level (two trees: one)
    assert TreeEnsembleCoreGenerator(shape=SMALL, slots=1).latency == SMALL.depth + 2


def test_the_memory_backed_core_is_one_module_sized_by_its_parameters() -> None:
    """Checked in, not generated; its parameters are the shape, defaulting to
    100 trees of depth 6 over 28 16-bit features with 18-bit leaves, and the
    declared bounds are the module's own."""
    definition = core("tree-ensemble")
    assert definition.generator is None
    assert definition.source_path() == HDL / "dau_tree_ensemble.sv"
    assert definition.load_image is LoadImageKind.TREE_ENSEMBLE
    assert definition.record_words == 8 and definition.output_record_words == 2
    declared = definition.parameters
    assert {name: spec.default for name, spec in declared.items()} == {
        "TREES": 100,
        "DEPTH": 6,
        "FEATURES": 28,
        "FEATURE_BITS": 16,
        "LEAF_BITS": 18,
        "SLOTS": 4,
    }
    assert (
        TreeEnsembleShape(**{name.lower(): declared[name].default for name in ("TREES", "DEPTH", "FEATURES", "FEATURE_BITS", "LEAF_BITS")})
        == TreeEnsembleShape()
    )
    bounds = {name: (spec.minimum, spec.maximum) for name, spec in declared.items() if name != "SLOTS"}
    assert bounds == {"TREES": (1, 1024), "DEPTH": (1, 8), "FEATURES": (1, 448), "FEATURE_BITS": (1, 16), "LEAF_BITS": (2, 32)}
    assert declared["SLOTS"].choices == (4,)
    # each measured point gives all six parameters
    assert definition.resources is not None
    assert {(p.params["TREES"], p.params["DEPTH"]) for p in definition.resources} == {(100, 6), (100, 4), (512, 6)}
    # the module reads its features from the field hosts pack them at
    assert f"localparam int FOFF = {32 * FEATURE_FIELD};" in definition.source_path().read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "depth"), [("tree-ensemble-baked", 6), ("tree-ensemble-baked-d4", 4)])
def test_the_registered_baked_points(name: str, depth: int) -> None:
    definition = core(name)
    generator = definition.generator
    assert isinstance(generator, TreeEnsembleCoreGenerator)
    assert generator.shape == TreeEnsembleShape(trees=100, depth=depth, features=28, feature_bits=16, leaf_bits=18)
    assert generator.feature_field == 2
    assert generator.module == definition.module
    assert definition.load_image is None
    assert definition.record_words == 2 * generator.slots
    assert definition.output_record_words == 2


@pytest.mark.parametrize("name", ["tree-ensemble-baked", "tree-ensemble-baked-d4"])
def test_a_registered_core_renders_into_this_package(name: str) -> None:
    definition = core(name)
    assert core_group(name) == "dau-ml"
    assert definition.source_package == "dau_ml.hdl"
    assert definition.generator is not None
    assert definition.source_path() == HDL / "generated" / definition.source
    assert definition.source_path().read_text(encoding="utf-8") == definition.generator.render().text


def test_the_score_tile_runs_on_the_memory_backed_core_sized_to_the_model() -> None:
    declared = tile("score")
    assert [used.core for used in declared.cores] == ["tree-ensemble"]
    (used,) = declared.cores
    assert set(used.parameters()) == set(core("tree-ensemble").parameters) - {"SLOTS"}


@pytest.mark.skipif(which("verilator") is None, reason="verilator not found")
@pytest.mark.parametrize(
    ("trees", "depth", "features", "feature_bits", "slots", "feature_field"),
    [(5, 3, 6, 8, 1, 1), (4, 2, 28, 16, 4, 2)],
)
def test_baked_tree_ensemble_runs_real_cocotb_against_systemverilog(
    tmp_path: Path, monkeypatch, trees: int, depth: int, features: int, feature_bits: int, slots: int, feature_field: int
) -> None:
    """Small baked shapes against the golden: an odd tree count
    (the adder tree's carried operand) on a 128-bit beat, its features inside
    the quad row, and the 28 16-bit features behind a key and a value that
    fill a 512-bit row."""
    cocotb = pytest.importorskip("dau_sim.integrations.cocotb", reason="dau-sim cocotb integration not installed")
    from dau_core.tests.test_hdl_cocotb import VERILATOR_BUILD_ARGS

    shape = TreeEnsembleShape(trees=trees, depth=depth, features=features, feature_bits=feature_bits, leaf_bits=10)
    generator = TreeEnsembleCoreGenerator(shape=shape, slots=slots, feature_field=feature_field, seed=depth)
    monkeypatch.setenv("DAU_TREE_ENSEMBLE_GENERATOR", generator.model_dump_json())
    source = generator.render().write(tmp_path / "rendered")
    cocotb.run_cocotb_testbench(
        sources=(source,),
        hdl_toplevel=generator.module,
        test_module="dau_ml.tests.dau_tree_ensemble_tb",
        build_dir=tmp_path / generator.module,
        results_xml=tmp_path / f"{generator.module}-cocotb-results.xml",
        build_args=VERILATOR_BUILD_ARGS,
    )
