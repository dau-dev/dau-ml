"""The cocotb benches of the multiply-accumulate cores and the tree
ensembles against their goldens, on Verilator."""

from __future__ import annotations

from pathlib import Path

import pytest
from dau_core.registry import core
from dau_sim.integrations.verilator import find_verilator

from dau_ml.tree_ensemble import TreeEnsembleShape

pytestmark = pytest.mark.skipif(find_verilator() is None, reason="verilator not found")


def _core(tmp_path: Path, name: str, parameters=None) -> None:
    from dau_core.tests.test_hdl_cocotb import VERILATOR_BUILD_ARGS

    cocotb = pytest.importorskip("dau_sim.integrations.cocotb", reason="dau-sim cocotb integration not installed")
    definition = core(name)
    assert definition.bench is not None, name
    cocotb.run_cocotb_testbench(
        sources=(definition.source_path(),),
        hdl_toplevel=definition.module,
        test_module=definition.bench,
        build_dir=tmp_path / definition.module,
        results_xml=tmp_path / f"{definition.module}-cocotb-results.xml",
        build_args=VERILATOR_BUILD_ARGS,
        parameters=parameters,
    )


def test_linear_score(tmp_path: Path) -> None:
    _core(tmp_path, "linear-score")


@pytest.mark.parametrize("lanes", [1, 3, 8])
def test_dot_product(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lanes: int) -> None:
    """No lane tree, an odd tree with a padded slot, and the default."""
    monkeypatch.setenv("DAU_DOT_PRODUCT_LANES", str(lanes))
    _core(tmp_path, "dot-product", {"LANES": lanes})


@pytest.mark.parametrize(("trees", "depth"), [(1, 1), (5, 3), (8, 2)])
def test_row_tree_ensemble(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trees: int, depth: int) -> None:
    """One root and no adder tree, an odd tree count with a padded adder
    slot, and a power of two."""
    monkeypatch.setenv("DAU_ROW_TREE_TREES", str(trees))
    monkeypatch.setenv("DAU_ROW_TREE_DEPTH", str(depth))
    _core(tmp_path, "row-tree-ensemble", {"TREES": trees, "DEPTH": depth})


@pytest.mark.parametrize(
    ("trees", "depth", "features", "feature_bits", "leaf_bits"),
    [(100, 6, 28, 16, 18), (100, 4, 28, 16, 18), (512, 6, 28, 16, 18), (16, 3, 8, 16, 18), (200, 5, 28, 16, 18), (3, 2, 5, 7, 10)],
)
def test_tree_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trees: int, depth: int, features: int, feature_bits: int, leaf_bits: int
) -> None:
    """The three shapes with measured resources, two without (16 trees of
    depth 3 over 8 features, 200 of depth 5) and an odd tree count over
    narrow features and leaves. Each run also loads a model smaller than the
    core in every dimension."""
    shape = TreeEnsembleShape(trees=trees, depth=depth, features=features, feature_bits=feature_bits, leaf_bits=leaf_bits)
    monkeypatch.setenv("DAU_TREE_ENSEMBLE_SHAPE", shape.model_dump_json())
    _core(tmp_path, "tree-ensemble", {"TREES": trees, "DEPTH": depth, "FEATURES": features, "FEATURE_BITS": feature_bits, "LEAF_BITS": leaf_bits})
