# How to test a core in simulation

This guide shows you how to check that a core in this package does what its
golden says, from the golden's own tests to the cocotb bench on Verilator.

The benches run through [dau-sim](https://github.com/dau-dev/dau-sim), which
the develop extras install along with cocotb:

```bash
pip install -e ".[develop]"
```

The checked-in cores' benches find a `verilator` or a `verilator-cli`
executable through dau-sim. The baked tree-ensemble bench looks for
`verilator` by name. When the simulator is missing, the bench tests skip
instead of failing.

## Run the golden tests

These need no simulator and run in seconds:

```bash
python -m pytest dau_ml/tests/test_linear.py dau_ml/tests/test_dot_product.py dau_ml/tests/test_row_tree_ensemble.py -q
```

`test_linear.py` compares `linear_score` with polars. The other two test the
dot-product and row tree-ensemble goldens, their models' limits and their
LOAD images.

## Run one core's bench

The checked-in cores, `tree-ensemble`, `linear-score`, `dot-product` and
`row-tree-ensemble`, each have a runner in `dau_ml/tests/test_benches.py`, named after the core
with underscores. Select it with `-k`:

```bash
python -m pytest dau_ml/tests/test_benches.py -q -k dot_product
```

A runner looks the core up in the registry, compiles its `source_path()` with
Verilator, and runs the cocotb module named by its `bench` field. A runner
parametrized over a module parameter runs once per value, so `dot_product`
runs at 1, 3 and 8 lanes and `tree_ensemble` at five shapes, among them 200
trees of depth 5 and 16 trees of depth 3 over 8 features.

To see why a test skipped, add `-rs`:

```bash
python -m pytest dau_ml/tests/test_benches.py -q -rs -k linear_score
```

## Run the baked tree-ensemble bench

The baked tree-ensemble cores are generated, so their bench renders its own
small shapes and checks each against `tree_ensemble_margins`:

```bash
python -m pytest dau_ml/tests/test_tree_ensemble_core.py -q -k cocotb
```

Without `-k cocotb`, the same file also tests the model, its LOAD image, the
baked generator's refusals, the registered cores and the parameters of
`tree-ensemble`.

## Run every bench

```bash
python -m pytest -v -rs dau_ml/tests/test_tree_ensemble_core.py dau_ml/tests/test_benches.py -k "cocotb or test_benches"
```

This is the command CI runs after installing Verilator.

## Run the registry checks

`dau_ml/tests/test_registry.py` checks that each checked-in core composes
under `dau-ml` with its source, golden and bench in this package, that the
parameters of `dot-product` and `row-tree-ensemble` match their HDL, and that
each tile's ports and operators are ones its core declares:

```bash
python -m pytest dau_ml/tests/test_registry.py -q
```

## Run the whole suite

```bash
python -m pytest dau_ml/tests -q
```

The test session selects the `dau-ml` group once and renders the generated
cores, in `dau_ml/tests/conftest.py`, so the tests can look up this package's
cores by name and read their sources.
