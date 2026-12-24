# Tutorial: follow a core end to end

In this tutorial we will take one core from this package, `linear-score`,
and follow it from its registry entry to the simulation that proves its
hardware agrees with its golden. Along the way we will score a few rows with
the golden, check the result against the polars expression a tile answers
with it, and find the SystemVerilog and the cocotb bench.

`linear-score` writes `bias + w0*x0 + w1*x1 + w2*x2 + w3*x3` into one field
of every row, where the `x` are other fields of the same row.

You need `dau-ml` installed. The last step needs a clone of the repository
with the develop extras, and `verilator` on `PATH`.

## Step 1: select the group and look the core up

This package's cores are not in dau-core's registry until something selects
the `dau-ml` config group. Select it, then ask the registry for the core:

```python
from dau_core.config import load_config
from dau_core.registry import core, core_group

load_config(["+dau-ml=cores"], overwrite=True)

score = core("linear-score")
print(core_group("linear-score"))
print(score.module)
print(score.source_package)
```

You should see:

```
dau-ml
dau_linear_score
dau_ml.hdl
```

The core is registered by the `dau-ml` group, its SystemVerilog module is
`dau_linear_score`, and its source is read from this package.

## Step 2: run its golden

The `golden` field gives the function that defines what the core computes:

```python
print(score.golden)
```

```
dau_ml.linear:linear_score
```

The core works on quad rows of four int32 fields. Take three rows and score
each one as `3 * field0 - 2 * field1 + 10`:

```python
from dau_ml.linear import linear_score

rows = [(2, 7, -3, 0), (5, 1, 4, 0), (-6, 2, 0, 0)]
print([linear_score(x0=row[0], w0=3, x1=row[1], w1=-2, bias=10) for row in rows])
```

```
[2, 23, -12]
```

The golden scores one row at a time. Terms you leave out count zero.

## Step 3: find the polars shape it answers

A tile is what a polars user sees: an expression, and the cores that compute
it. Ask for the `linear-2` tile, the two-term form:

```python
from dau_core.registry import tile

linear_2 = tile("linear-2")
print(linear_2.expressions[0].expression)
print(linear_2.literals)
```

```
pl.col("x0") * pl.col("w0") + pl.col("x1") * pl.col("w1") + pl.col("bias")
('w0', 'w1', 'bias')
```

`x0` and `x1` match columns of the query, and the literals `w0`, `w1` and
`bias` match numbers in it. Write the same score in polars over the same
rows:

```python
import polars as pl

frame = pl.DataFrame(rows, schema=["a", "b", "c", "d"], orient="row")
print(frame.select(pl.col("a") * 3 + pl.col("b") * -2 + 10)["a"].to_list())
```

```
[2, 23, -12]
```

Polars and the golden agree.

## Step 4: see what it refuses

The fields hold the user's columns, so a score that does not fit int32 is
refused instead of wrapped. Ask for one that is too large:

```python
try:
    linear_score(x0=2**30, w0=4, bias=0)
except ValueError as error:
    print(error)
```

```
the score 4294967296 is outside int32
```

The golden raises where the hardware closes the batch out with a range error.

## Step 5: find the HDL

The registry resolves the sources the core needs, in compile order:

```python
from dau_core.registry import sources_for

for path in sources_for("linear-score"):
    print(path.name)
```

```
dau_linear_score.sv
```

Open that file in `dau_ml/hdl/` and read its header comment. It describes
the same sum, computed exactly in 66 bits, and the same range error.

## Step 6: run the bench

The `bench` field names the cocotb bench that drives the HDL and compares
every row it emits with `linear_score`:

```python
print(score.bench)
```

```
dau_ml.tests.dau_linear_score_tb
```

From a clone of the repository, run it:

```bash
python -m pytest dau_ml/tests/test_benches.py -q -k linear_score
```

Verilator compiles the core, and after a few seconds pytest reports one test
passed. If it reports one skipped instead, Verilator is not on `PATH`.

## What you have done

You followed one core through each place it is defined:

| Fact                                   | Where it is                           |
| -------------------------------------- | ------------------------------------- |
| That it exists, and its ports' meaning | `dau_ml/config/dau-ml/cores.yaml`     |
| What it computes                       | `dau_ml.linear.linear_score`          |
| Which polars shapes it answers         | the tiles in the same yaml file       |
| How it computes it                     | `dau_ml/hdl/dau_linear_score.sv`      |
| That the hardware agrees               | `dau_ml/tests/dau_linear_score_tb.py` |

Adding a core means writing each of these. That is the subject of
[how to add a core](../how-to/add-a-core.md).
