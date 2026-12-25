# How to add a core

This guide adds a new core to the `dau-ml` group. The first part covers a
core whose SystemVerilog is checked in, such as `linear-score`: a golden, the
HDL, a cocotb bench, a registry entry and optionally a tile. The second part
covers the tree-ensemble core at a new shape, which needs only its
parameters, and a baked tree-ensemble core at a new shape, whose HDL is
generated.

dau-core's
[guide to adding an operator core](https://github.com/dau-dev/dau-core/blob/main/docs/src/how-to/add-an-operator-core.md)
covers the conventions shared by every core (stream ports, close-out,
naming). This page covers where each piece goes in this repository.

You need a clone with the develop extras installed and `verilator` on `PATH`.

## Add a checked-in core

### 1. Write the golden

Add a module under `dau_ml/` with a pure function that computes what the core
computes, over the integers the hardware sees. `dau_ml/linear.py` is the
smallest example. A core that takes a model, as `dot-product` and
`row-tree-ensemble` do, also gets a `CheckedModel` that validates the model
against the core's limits and builds its LOAD image.

- If a config port selects an operation, add an `IntEnum` whose values are
  the port's encoding (`DotOp`).
- If the core reports errors, give their `status_error_code` values in an
  `IntEnum`, as `dau_ml.linear.RowStageErrorCode` does.
- Raise `ValueError` where the core reports a range error. Never wrap.

### 2. Test the golden

Add `dau_ml/tests/test_<module>.py` with property tests. If the core answers a
polars expression, compare the golden with polars on generated rows, as
`test_linear.py` does:

```bash
python -m pytest dau_ml/tests/test_linear.py -q
```

### 3. Write the HDL

Put `dau_<name>.sv` in `dau_ml/hdl/`. Mirror the golden's operation and error
codes as localparams, and guard each module parameter's bounds with an
elaboration-time `$error`. Lint it before simulating:

```bash
verilator --lint-only -Wall --timing dau_ml/hdl/dau_<name>.sv
```

### 4. Write the bench

Add `dau_ml/tests/dau_<name>_tb.py`. It drives the HDL and compares its output
with the golden's over the same inputs, using no hand-written expected
values. A row stage can use the helpers in `row_stage_tb.py`. To check the
declared ingest rate, call dau-core's rate probe, which reads the rate from
the registry. A bench that does so selects the group before calling it:

```python
from dau_core.config import load_config

load_config(["+dau-ml=cores"])
```

Then add a runner to `dau_ml/tests/test_benches.py`, one per parameter value
worth covering:

<!-- excerpt -->

```python
@pytest.mark.parametrize("lanes", [1, 3, 8])
def test_dot_product(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lanes: int) -> None:
    monkeypatch.setenv("DAU_DOT_PRODUCT_LANES", str(lanes))
    _core(tmp_path, "dot-product", {"LANES": lanes})
```

The parameter reaches Verilator through the last argument and the bench
through the environment variable. Set both, or the bench will drive the
default shape against a differently elaborated DUT.

### 5. Add the registry entry

Append a `CoreDefinition` to `dau_ml/config/dau-ml/cores.yaml`:

```yaml
<name>:
  _target_: dau_core.cores.CoreDefinition
  name: <name>
  kind: operator
  module: dau_<name>
  source: dau_<name>.sv
  source_package: dau_ml.hdl
  description: What the core does, its record layout and its errors.
  golden: dau_ml.<module>:<golden>
  bench: dau_ml.tests.dau_<name>_tb
  contract_kind: row-stream
  record_words: 2
  ingest:
    rows: 1
    per_cycles: 2
  success_close_out: false
```

`source_package` must be `dau_ml.hdl`, or the registry looks for the source
in dau-core. Add `config_operators` for a port that takes an `IntEnum`,
`parameters` mirroring the HDL's guards, and `load_image` for a core loaded
with a model. dau-core's
[`CoreDefinition` reference](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/core-definition.md)
lists every field.

Add the core and its golden's module to `CORES` in
`dau_ml/tests/test_registry.py`. Check that it composes:

```bash
python -c "from dau_core.config import load_config; load_config(['+dau-ml=cores']); from dau_core.registry import core; print(core('<name>').module)"
```

### 6. Add a tile

If a polars expression maps to the new core, declare a `TileDefinition` in the
same yaml file. Give its polars shapes, the core chain, and the config port
each placeholder sets. dau-core's
[tile catalog reference](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/tile-catalog.md)
describes each field. `linear-1` is a short example:

```yaml
linear-1:
  _target_: dau_core.tiles.TileDefinition
  name: linear-1
  kind: map
  description: Writes into each row an integer column times an integer weight plus a constant. The result is exact;
    one that does not fit int32 is computed on the host.
  literals: [w0, bias]
  expressions:
    - expression: pl.col("x0") * pl.col("w0") + pl.col("bias")
  cores:
    - core: linear-score
      inputs: {x0: cfg_field_0, w0: cfg_weight_0, bias: cfg_bias}
      output: {name: score, ports: [cfg_dst_field]}
      config: {cfg_field_1: 0, cfg_weight_1: 0, cfg_field_2: 0, cfg_weight_2: 0, cfg_field_3: 0, cfg_weight_3: 0}
```

Add the tile's name to `TILES` in `test_registry.py`. The parametrized
`test_the_tiles_set_ports_parameters_and_operators_their_cores_declare` then
checks that every port the tile sets is an input of the HDL and every
operator it names is a member of the port's `IntEnum`.

## Build the tree-ensemble core at another shape

`tree-ensemble` is one module, `dau_ml/hdl/dau_tree_ensemble.sv`, sized by
its parameters. A new shape needs no new HDL and no new entry: a design sets
`TREES`, `DEPTH`, `FEATURES`, `FEATURE_BITS` and `LEAF_BITS`.

### 1. Check the shape

`TreeEnsembleShape` rejects a shape whose margin does not fit 32 bits and
gives the length of its LOAD image:

```python
from dau_ml.tree_ensemble import TreeEnsembleShape

shape = TreeEnsembleShape(trees=50, depth=5, features=28, feature_bits=16, leaf_bits=18)
print(shape.margin_bits, shape.image_entries, 3 * shape.depth + 1 + (shape.trees - 1).bit_length())
```

```
24 3151 22
```

That is a 24-bit margin, a LOAD image of 3151 entries, and a margin complete
22 stages after a row enters. The module also rejects features that do not
fit the row after its key and value: `FEATURES * FEATURE_BITS` must be at
most 448.

### 2. Run the bench at that shape

Add the shape to the parametrized list of `test_tree_ensemble` in
`dau_ml/tests/test_benches.py` and run it:

```bash
python -m pytest dau_ml/tests/test_benches.py -q -k "tree_ensemble and not row"
```

### 3. Measure it

A shape with no resource point cannot be priced. Measure it as described
below and add the point to the core's `resources`, with all six parameters
in its `params`.

## Add a baked tree-ensemble core at another shape

The baked cores are rendered by
`dau_ml.tree_ensemble_generator.TreeEnsembleCoreGenerator` from a
`TreeEnsembleShape` and a model. A new shape needs no new HDL, only a new
entry.

### 1. Add the entry

Copy the `tree-ensemble-baked-d4` entry in `dau_ml/config/dau-ml/cores.yaml`,
give it a new `name`, `module` and `source`, and set the generator's
`module` and `shape`. The generator rejects a shape whose features do not fit
the beat. Remove the copied `measured_from` and `resources`, which describe
the other shape.

### 2. Render and test it

The generated source is written to `dau_ml/hdl/generated/`, which git
ignores. The test session renders every generated core of the group at
start, in `dau_ml/tests/conftest.py`. To render one by hand:

```bash
python -c "from dau_core.config import load_config; load_config(['+dau-ml=cores']); from dau_core.registry import core; print(core('tree-ensemble-baked-d4').render())"
```

Add the new name to the parametrized lists of
`test_the_registered_baked_points` and
`test_a_registered_core_renders_into_this_package` in
`dau_ml/tests/test_tree_ensemble_core.py`, then run that file:

```bash
python -m pytest dau_ml/tests/test_tree_ensemble_core.py -q
```

Its cocotb test renders small baked shapes and checks them against the
golden. The generator does not change with a new shape, so that test covers
it.

## Measure the resources

Resource points come from dau-build's `synthesize-cores` task on a host with
Vivado, as described in dau-core's
[guide to measuring a resource envelope](https://github.com/dau-dev/dau-core/blob/main/docs/src/how-to/measure-a-resource-envelope.md).
Until a checked-in core has them, it remains in `UNMEASURED` in
`test_registry.py`, which asserts that it declares no `resources` and no
`measured_from`.
