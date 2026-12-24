# Cores and tiles

The `dau-ml` config group declares eight cores and seven tiles in
`dau_ml/config/dau-ml/cores.yaml`. The package's `hydra.lernaplugins` entry
point puts the group on the Hydra search path. Selecting it, with the
override `+dau-ml=cores` or from a defaults list, composes each core into the
ccflow `ModelRegistry` at `/dau-ml/<core-name>` and each tile at
`/dau-ml/<tile-name>`, beside dau-core's palette. Until the group is
selected, none of them is in the registry.

Every core here is a `CoreDefinition` of kind `operator` with
`source_package: dau_ml.hdl`, and every bench is in `dau_ml.tests`. Field
names follow dau-core's
[`CoreDefinition` reference](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/core-definition.md)
and [tile catalog](https://github.com/dau-dev/dau-core/blob/main/docs/src/reference/tile-catalog.md).

## Cores

| Core                     | What it computes                                                                  |
| ------------------------ | --------------------------------------------------------------------------------- |
| `tree-ensemble`          | Margin of a loaded tree ensemble, 100 trees of depth 6, one wide row a cycle      |
| `tree-ensemble-d4`       | The same, depth 4                                                                 |
| `tree-ensemble-t512`     | The same, 512 trees of depth 6                                                    |
| `tree-ensemble-baked`    | Margin of a tree ensemble rendered into the HDL, 100 trees of depth 6             |
| `tree-ensemble-baked-d4` | The same, depth 4                                                                 |
| `linear-score`           | Writes an exact weighted sum of up to four fields, plus a bias, into a field      |
| `dot-product`            | Scores a wide row against up to 16 loaded weight vectors                          |
| `row-tree-ensemble`      | Writes the margin of a loaded tree ensemble over a quad row's fields into a field |

The five tree-ensemble cores are generated: their HDL is rendered by
`dau_ml.tree_ensemble_generator.TreeEnsembleCoreGenerator` into
`dau_ml/hdl/generated/` and is not checked in. Their `source_path()` raises
`UnrenderedCoreError` until `render()` has written it. They share the golden
`tree_ensemble_margins` and the bench `dau_tree_ensemble_tb`.

The row stages, `linear-score` and `row-tree-ensemble`, work on quad rows:
four int32 fields in two 64-bit words, `w0 = {field1, field0}` and
`w1 = {field3, field2}`. Every row in is a row out, with one field
written. The wide cores, the tree ensembles and `dot-product`, take one
512-bit row a beat, a key and a value followed by 28 unsigned 16-bit
features in fields 2 to 15, and hand on a quad row in slot 0. Config ports
latch on a batch's first row. A memory-backed core, `tree-ensemble`,
`tree-ensemble-d4`, `tree-ensemble-t512`, `dot-product` or
`row-tree-ensemble`, takes its model in
a batch with `cfg_load` set.

### `tree-ensemble`

Memory-backed tree-ensemble scorer over one 512-bit row a beat, one row a cycle: 100 full trees of depth 6 over 28 unsigned 16-bit features in fields 2 to 15, behind the row's key and value, with 18-bit signed leaves. It writes the margin, the exact sum of the leaves reached, into field `cfg_dst_field` of slot 0 and pads the other slots. A row whose margin is below the loaded threshold becomes a pad beat. The node and leaf memories and the threshold are written by a LOAD batch, so a retrained model of this shape or smaller, or a new threshold, is a reload.

| Field                   | Value                                                                           |
| ----------------------- | ------------------------------------------------------------------------------- |
| Module                  | `dau_tree_ensemble`                                                             |
| Golden                  | `dau_ml.tree_ensemble:tree_ensemble_margins`                                    |
| Bench                   | `dau_ml.tests.dau_tree_ensemble_tb`                                             |
| Contract                | `wide-row-stream`                                                               |
| Words per input record  | 8                                                                               |
| Words per output record | 2                                                                               |
| Declared ingest         | 1 row per cycle                                                                 |
| Closes out on success   | no                                                                              |
| LOAD image              | `tree-ensemble`                                                                 |
| Generated               | yes, memory-backed: 100 trees of depth 6, 28 features of 16 bits, 18-bit leaves |
| Resource points         | `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i`                                       |

| Parameter | Default | Allowed |
| --------- | ------- | ------- |
| `SLOTS`   | 4       | 4       |

### `tree-ensemble-d4`

The same as `tree-ensemble`, with trees of depth 4.

| Field                   | Value                                                                           |
| ----------------------- | ------------------------------------------------------------------------------- |
| Module                  | `dau_tree_ensemble_d4`                                                          |
| Golden                  | `dau_ml.tree_ensemble:tree_ensemble_margins`                                    |
| Bench                   | `dau_ml.tests.dau_tree_ensemble_tb`                                             |
| Contract                | `wide-row-stream`                                                               |
| Words per input record  | 8                                                                               |
| Words per output record | 2                                                                               |
| Declared ingest         | 1 row per cycle                                                                 |
| Closes out on success   | no                                                                              |
| LOAD image              | `tree-ensemble`                                                                 |
| Generated               | yes, memory-backed: 100 trees of depth 4, 28 features of 16 bits, 18-bit leaves |
| Resource points         | `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i`                                       |

| Parameter | Default | Allowed |
| --------- | ------- | ------- |
| `SLOTS`   | 4       | 4       |

### `tree-ensemble-t512`

The same as `tree-ensemble`, with 512 trees, for a model of more than 100 trees.

| Field                   | Value                                                                           |
| ----------------------- | ------------------------------------------------------------------------------- |
| Module                  | `dau_tree_ensemble_t512`                                                        |
| Golden                  | `dau_ml.tree_ensemble:tree_ensemble_margins`                                    |
| Bench                   | `dau_ml.tests.dau_tree_ensemble_tb`                                             |
| Contract                | `wide-row-stream`                                                               |
| Words per input record  | 8                                                                               |
| Words per output record | 2                                                                               |
| Declared ingest         | 1 row per cycle                                                                 |
| Closes out on success   | no                                                                              |
| LOAD image              | `tree-ensemble`                                                                 |
| Generated               | yes, memory-backed: 512 trees of depth 6, 28 features of 16 bits, 18-bit leaves |
| Resource points         | `xcvu9p-flgb2104-2-i`                                                           |

| Parameter | Default | Allowed |
| --------- | ------- | ------- |
| `SLOTS`   | 4       | 4       |

### `tree-ensemble-baked`

The same pipeline as `tree-ensemble`, with the model's features, thresholds and leaves rendered into the HDL as constants, so a new model is a rebuild. The margin threshold is the `cfg_threshold` port instead of part of a LOAD image. The registered resource points render the random model of seed 0 as a stand-in for a trained model of the same shape.

| Field                   | Value                                                                   |
| ----------------------- | ----------------------------------------------------------------------- |
| Module                  | `dau_tree_ensemble_baked`                                               |
| Golden                  | `dau_ml.tree_ensemble:tree_ensemble_margins`                            |
| Bench                   | `dau_ml.tests.dau_tree_ensemble_tb`                                     |
| Contract                | `wide-row-stream`                                                       |
| Words per input record  | 8                                                                       |
| Words per output record | 2                                                                       |
| Declared ingest         | 1 row per cycle                                                         |
| Closes out on success   | no                                                                      |
| Generated               | yes, baked: 100 trees of depth 6, 28 features of 16 bits, 18-bit leaves |
| Resource points         | `xc7k325tffg900-2`                                                      |

| Parameter | Default | Allowed |
| --------- | ------- | ------- |
| `SLOTS`   | 4       | 4       |

### `tree-ensemble-baked-d4`

The same as `tree-ensemble-baked`, with trees of depth 4.

| Field                   | Value                                                                   |
| ----------------------- | ----------------------------------------------------------------------- |
| Module                  | `dau_tree_ensemble_baked_d4`                                            |
| Golden                  | `dau_ml.tree_ensemble:tree_ensemble_margins`                            |
| Bench                   | `dau_ml.tests.dau_tree_ensemble_tb`                                     |
| Contract                | `wide-row-stream`                                                       |
| Words per input record  | 8                                                                       |
| Words per output record | 2                                                                       |
| Declared ingest         | 1 row per cycle                                                         |
| Closes out on success   | no                                                                      |
| Generated               | yes, baked: 100 trees of depth 4, 28 features of 16 bits, 18-bit leaves |
| Resource points         | `xc7k325tffg900-2`                                                      |

| Parameter | Default | Allowed |
| --------- | ------- | ------- |
| `SLOTS`   | 4       | 4       |

### `linear-score`

Row stage. Writes `bias + w0*x0 + w1*x1 + w2*x2 + w3*x3` into field `cfg_dst_field`, where `x_i` is the int32 field selected by `cfg_field_i`, and `w_i` (`cfg_weight_i`) and the bias (`cfg_bias`) are int32 config values. The sum is exact. A score outside int32 is `ERR_RANGE`, and a row torn by `input_last` is `ERR_STREAM`.

| Field                   | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Module                  | `dau_linear_score`                                            |
| Golden                  | `dau_ml.linear:linear_score`                                  |
| Bench                   | `dau_ml.tests.dau_linear_score_tb`                            |
| Contract                | `row-stream`                                                  |
| Words per input record  | 2                                                             |
| Words per output record | same as input                                                 |
| Declared ingest         | 1 row per 2 cycles                                            |
| Closes out on success   | no                                                            |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

### `dot-product`

Scores one 512-bit row a cycle against up to `LANES` loaded weight vectors of 28 signed 18-bit weights and a signed 46-bit bias, over the row's 28 unsigned 16-bit features in fields 2 to 15. `cfg_op` selects whether vector 0's score or the index of the best vector, the lowest on ties, is written into field `cfg_dst_field` of slot 0. A row whose score is below the loaded threshold becomes a pad beat. A written score outside int32 is `ERR_RANGE`, and an image of the wrong length is `ERR_LOAD`.

| Field                   | Value                                     |
| ----------------------- | ----------------------------------------- |
| Module                  | `dau_dot_product`                         |
| Golden                  | `dau_ml.dot_product:dot_product_outputs`  |
| Bench                   | `dau_ml.tests.dau_dot_product_tb`         |
| Contract                | `wide-row-stream`                         |
| Words per input record  | 8                                         |
| Words per output record | 2                                         |
| Declared ingest         | 1 row per cycle                           |
| Closes out on success   | no                                        |
| Config operators        | `cfg_op`: `dau_ml.dot_product:DotOp`      |
| Resource points         | `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

| Parameter | Default | Allowed |
| --------- | ------- | ------- |
| `LANES`   | 8       | 1 to 16 |
| `SLOTS`   | 4       | 4       |

### `row-tree-ensemble`

Row stage. Scores each quad row with a loaded ensemble of `TREES` full trees of depth `DEPTH` over its four int32 fields, and writes the margin into field `cfg_dst_field`. Nodes compare a signed field with a signed 32-bit threshold, and leaves are signed 32-bit. A margin outside int32 is `ERR_RANGE`, an image of the wrong length is `ERR_LOAD`, and a row torn by `input_last` is `ERR_STREAM`.

| Field                   | Value                                                         |
| ----------------------- | ------------------------------------------------------------- |
| Module                  | `dau_row_tree_ensemble`                                       |
| Golden                  | `dau_ml.row_tree_ensemble:row_tree_ensemble_rows`             |
| Bench                   | `dau_ml.tests.dau_row_tree_ensemble_tb`                       |
| Contract                | `row-stream`                                                  |
| Words per input record  | 2                                                             |
| Words per output record | same as input                                                 |
| Declared ingest         | 1 row per 2 cycles                                            |
| Closes out on success   | no                                                            |
| LOAD image              | `tree-ensemble`                                               |
| Resource points         | `xc7a200tfbg484-2`, `xc7k325tffg900-2`, `xcvu9p-flgb2104-2-i` |

| Parameter | Default | Allowed  |
| --------- | ------- | -------- |
| `TREES`   | 32      | 1 to 256 |
| `DEPTH`   | 4       | 1 to 8   |

## Operation and error codes

The values of each enum are the wire encoding of the port it describes.

| Enum                              | Port                               | Members                       |
| --------------------------------- | ---------------------------------- | ----------------------------- |
| `dau_ml.dot_product.DotOp`        | `dot-product` `cfg_op`             | `SCORE` 0, `ARGMAX` 1         |
| `dau_ml.linear.RowStageErrorCode` | `linear-score` `status_error_code` | `OK` 0, `STREAM` 2, `RANGE` 4 |

`dot-product` and `row-tree-ensemble` report a LOAD image of the wrong length
as error code 3, and a result outside int32 as 4. `row-tree-ensemble` reports
a torn row as 2.

## Tiles

Each tile lists the polars shapes it answers. A shape's placeholder columns
match the query's columns. An argument is a value the shape reads where
polars takes one, and a literal is a placeholder column that matches a
literal in the query.

### `score`

Scores each row with a tree ensemble trained on encoded columns, and keeps the rows whose margin reaches a threshold loaded with the model. The result is the integer margin, so a calibrated probability threshold is one compare on it.

| Field     | Value           |
| --------- | --------------- |
| Kind      | `map`           |
| Cores     | `tree-ensemble` |
| Arguments | `model`         |

- `pl.struct(pl.col("features")).map_batches(model)`

### `row-score`

Scores each row with a tree ensemble over up to four of its integer columns, exactly on integers (`dau_ml.scorer.RowScorer`), and writes the margin, the exact sum of the leaves the row reaches, into one field. A probability threshold is one compare on that field by a filter behind the core. The core is built with the model's depth and the fewest trees at or past the model's whose LOAD image is a whole number of DMA transfers.

| Field     | Value               |
| --------- | ------------------- |
| Kind      | `map`               |
| Cores     | `row-tree-ensemble` |
| Arguments | `model`             |

- `pl.struct(pl.col("features")).map_batches(model)`

### `linear-1`

Writes `x0 * w0 + bias` into each row, for an integer column and integer literals. A result that does not fit int32 is computed on the host.

| Field    | Value          |
| -------- | -------------- |
| Kind     | `map`          |
| Cores    | `linear-score` |
| Literals | `w0`, `bias`   |

- `pl.col("x0") * pl.col("w0") + pl.col("bias")`

### `linear-2`

The same as `linear-1`, with two weighted columns.

| Field    | Value              |
| -------- | ------------------ |
| Kind     | `map`              |
| Cores    | `linear-score`     |
| Literals | `w0`, `w1`, `bias` |

- `pl.col("x0") * pl.col("w0") + pl.col("x1") * pl.col("w1") + pl.col("bias")`

### `linear-3`

The same as `linear-1`, with three weighted columns.

| Field    | Value                    |
| -------- | ------------------------ |
| Kind     | `map`                    |
| Cores    | `linear-score`           |
| Literals | `w0`, `w1`, `w2`, `bias` |

- `pl.col("x0") * pl.col("w0") + pl.col("x1") * pl.col("w1") + pl.col("x2") * pl.col("w2") + pl.col("bias")`

### `linear-4`

The same as `linear-1`, with four weighted columns.

| Field    | Value                          |
| -------- | ------------------------------ |
| Kind     | `map`                          |
| Cores    | `linear-score`                 |
| Literals | `w0`, `w1`, `w2`, `w3`, `bias` |

- `pl.col("x0") * pl.col("w0") + pl.col("x1") * pl.col("w1") + pl.col("x2") * pl.col("w2") + pl.col("x3") * pl.col("w3") + pl.col("bias")`

### `linear-model`

Scores each row with a linear model over encoded columns, exactly on integers (`dau_ml.linear_model.LinearScorer`). A one-vector model writes its score, so a logistic model's probability threshold is one compare on it, and a similarity feeds a top-k. A model of several vectors writes the index of the best one: a multiclass model's class, or the nearest of up to 16 centroids. The core compares against a threshold loaded with the model. The model picks `cfg_op`: `SCORE` for one vector, `ARGMAX` for several.

| Field     | Value         |
| --------- | ------------- |
| Kind      | `map`         |
| Cores     | `dot-product` |
| Arguments | `model`       |

- `pl.struct(pl.col("features")).map_batches(model)`
