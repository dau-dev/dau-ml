"""The multiply-accumulate and row tree-ensemble cores and the tiles on them
compose into dau-core's registry as the ``dau-ml`` group, and every port,
parameter and operator a tile sets is one its core declares."""

from __future__ import annotations

import re
from importlib.util import find_spec

import pytest
from dau_core.composition import LOAD_PHASE_BINDING

from dau_ml import dot_product, linear, row_tree_ensemble

CORES = {"linear-score": linear, "dot-product": dot_product, "row-tree-ensemble": row_tree_ensemble}
# cores with no synthesis point yet: they price no design until measured, and
# this set only shrinks
UNMEASURED = frozenset(CORES)
TILES = ("linear-1", "linear-2", "linear-3", "linear-4", "linear-model", "row-score")


@pytest.mark.parametrize("name", sorted(CORES))
def test_the_cores_compose_under_this_packages_group(name: str) -> None:
    from dau_core.registry import core_group, loaded_cores

    definition = loaded_cores()[name]
    assert core_group(name) == "dau-ml"
    assert definition.source_package == "dau_ml.hdl"
    assert definition.source_path().is_file()
    golden = definition.golden_callable()
    assert golden is getattr(CORES[name], golden.__name__)
    assert definition.bench is not None and find_spec(definition.bench) is not None
    if name in UNMEASURED:
        assert definition.resources is None and definition.measured_from is None


def _input_ports(name: str) -> set[str]:
    from dau_core.registry import core

    return set(re.findall(r"input\s+wire\s+logic\s*(?:\[[^\]]*\])?\s*(\w+)", core(name).source_path().read_text()))


def test_the_cores_declare_the_parameters_and_operators_of_their_hdl() -> None:
    from dau_core.registry import core

    for name in ("dot-product", "row-tree-ensemble"):
        source = core(name).source_path().read_text()
        assert set(re.findall(r"parameter\s+int\s+(\w+)", source)) == set(core(name).parameters)
    assert core("dot-product").config_operator("cfg_op") is dot_product.DotOp
    assert "cfg_op" in _input_ports("dot-product")


@pytest.mark.parametrize("name", TILES)
def test_the_tiles_set_ports_parameters_and_operators_their_cores_declare(name: str) -> None:
    """Every config port a tile wires or fixes is an input of the core's
    HDL, every parameter it sets is declared, and every operator it names is
    one of the port's operators."""
    from dau_core.registry import contributed_tiles, core

    declared = contributed_tiles()[name]
    for used in declared.cores:
        definition = core(used.core)
        ports = {port for expression in declared.expressions for port in declared.config_for(expression)[used.label]} | set(used.wired_ports())
        assert ports <= _input_ports(used.core), sorted(ports - _input_ports(used.core))
        assert set(used.parameters()) <= set(definition.parameters)
        for expression in declared.expressions:
            for port, value in declared.config_for(expression)[used.label].items():
                if value == LOAD_PHASE_BINDING:
                    assert port == "cfg_load" and definition.config_operator(port) is None
                    continue
                operator = definition.config_operator(port)
                # a list is the values the staging chooses between
                for choice in value if isinstance(value, tuple) else (value,):
                    if isinstance(choice, str):
                        assert operator is not None and choice in operator.__members__, (port, choice)
                    else:
                        assert operator is None, (port, choice)


@pytest.mark.parametrize("terms", [1, 2, 3, 4])
def test_a_linear_tile_sets_every_port_of_the_core(terms: int) -> None:
    """A linear tile wires its terms and fixes the rest at weight 0, so no
    port is left to a default, and the fixed values tell the tiles' stages
    apart."""
    from dau_core.registry import contributed_tiles

    declared = contributed_tiles()[f"linear-{terms}"]
    (used,) = declared.cores
    (expression,) = declared.expressions
    fixed = declared.config_for(expression)[used.label]
    stream = {"clk", "rst", "input_valid", "input_data", "input_last", "output_ready", "status_ready"}
    assert set(used.wired_ports()) | set(fixed) == _input_ports("linear-score") - stream
    assert fixed == {port: 0 for i in range(terms, 4) for port in (f"cfg_field_{i}", f"cfg_weight_{i}")}


def test_the_linear_model_tile_loads_its_model_and_lets_it_choose_the_operation() -> None:
    from dau_core.registry import contributed_tiles
    from dau_core.tiles import InputSource

    declared = contributed_tiles()["linear-model"]
    (used,) = declared.cores
    assert used.taken("model").source is InputSource.LOAD_IMAGE and used.taken("features").source is InputSource.ROW_FEATURES
    assert declared.config_for(declared.expressions[0])[used.label]["cfg_op"] == tuple(op.name for op in dot_product.DotOp)


def test_the_row_score_tile_loads_its_model_and_sizes_the_core_to_it() -> None:
    """The model arrives in the LOAD image with the field each node reads,
    the tile sets every config port of the core, and the core's shape is
    the model's."""
    from dau_core.registry import contributed_tiles
    from dau_core.tiles import InputSource

    declared = contributed_tiles()["row-score"]
    (used,) = declared.cores
    assert used.taken("model").source is used.taken("features").source is InputSource.LOAD_IMAGE
    (expression,) = declared.expressions
    fixed = declared.config_for(expression)[used.label]
    stream = {"clk", "rst", "input_valid", "input_data", "input_last", "output_ready", "status_ready"}
    assert set(used.wired_ports()) | set(fixed) == _input_ports("row-tree-ensemble") - stream
    assert fixed == {"cfg_load": LOAD_PHASE_BINDING}
    assert set(used.parameters()) == {"TREES", "DEPTH"}
