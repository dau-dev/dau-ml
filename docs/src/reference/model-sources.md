# Model sources

A `Scorer` (for the `score` tile and the wide tree-ensemble cores) or a
`RowScorer` (for the `row-score` tile and the `row-tree-ensemble` core) is
built from a trained model by one of the functions in `dau_ml.scorer`. Each
converts the model to an `IntegerEnsemble`, the exact integer definition in
`dau_ml.golden`: a split compares an encoded integer feature with an integer
threshold, each leaf is an integer in fixed point with `frac_bits`
fractional bits (16 by default), and the margin is the exact sum of the base
and the leaves reached.

| Function                                    | Model                                                                                                                                                                                                          | Output (`scorer.probability`) |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| `from_xgboost`, `row_scorer_from_xgboost`   | XGBoost `Booster`, `binary:logistic`                                                                                                                                                                           | sigmoid of the margin         |
| `from_lightgbm`, `row_scorer_from_lightgbm` | LightGBM `Booster`, `LGBMClassifier` or `LGBMRegressor`                                                                                                                                                        | see below                     |
| `from_sklearn`, `row_scorer_from_sklearn`   | scikit-learn `GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `RandomForestClassifier`, `ExtraTreesClassifier`, `IsolationForest` | see below                     |

The model must be trained on the encoded integer columns themselves
(`FeatureEncoding.encode` for a `Scorer`, signed 32-bit integers for a
`RowScorer`). LightGBM and scikit-learn split on `x <= t`, which becomes
`q < floor(t) + 1`, so the integer model takes the same branch as the
library on any integer row. The exception is `GradientBoosting*`, whose
trees compare in float32: for a `RowScorer` column with values beyond
`2**24` in magnitude, the library rounds the value before comparing and the
integer model does not.

## LightGBM

`from_lightgbm` needs the `lightgbm` extra (`pip install "dau-ml[lightgbm]"`).

| Objective                                                  | Output                                                                                |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `binary`                                                   | probability, the sigmoid of the margin (the sigmoid factor is folded into the leaves) |
| `cross_entropy`                                            | probability, the sigmoid of the margin                                                |
| `regression`, `regression_l1`, `huber`, `fair`, `quantile` | prediction, the margin                                                                |

`from_lightgbm` raises `ValueError` for any other objective (multiclass,
`poisson`, `gamma`, `tweedie` and the rest), for `boosting="rf"`, for linear
trees (`linear_tree=True`), for categorical splits, and for a split trained
with `zero_as_missing=True` that sends a zero to the side its threshold does
not.

## scikit-learn

| Model                                                                                                 | Output                                 |
| ----------------------------------------------------------------------------------------------------- | -------------------------------------- |
| `GradientBoostingClassifier`, `HistGradientBoostingClassifier` with two classes and `loss="log_loss"` | probability, the sigmoid of the margin |
| `GradientBoostingRegressor` with `loss` `squared_error`, `absolute_error`, `huber` or `quantile`      | prediction, the margin                 |
| `HistGradientBoostingRegressor` with `loss` `squared_error`, `absolute_error` or `quantile`           | prediction, the margin                 |

| `RandomForestClassifier`, `ExtraTreesClassifier` with two classes and one output | probability, the margin over `2**frac_bits` times the tree count |
| `IsolationForest` | anomaly score `score_samples`, `-2**(-x)` with `x` the margin over `2**frac_bits` times the tree count times the average path length of `max_samples_` |

A random forest's leaf is its fraction of the positive class, so the margin
is the sum of those fractions and `predict_proba` is their mean. An
isolation forest's leaf is its path length, the leaf's depth plus the
average path length of the training samples in it, so the margin is the
summed path length. The anomaly score rises with it, and a filter such as
`scorer.predict(...) < model.offset_`, which keeps the rows `predict` calls
outliers, is one compare on the margin.

`from_sklearn` raises `ValueError` for a multiclass classifier, for
`loss="exponential"`, for the `poisson` and `gamma` losses, for categorical
splits, and for a `GradientBoosting*` model whose `init` estimator is not a
constant. Any other estimator raises `TypeError`.

`HistGradientBoosting*` models are read through scikit-learn's private
`_predictors` and `_baseline_prediction` attributes, because scikit-learn has
no public view of their trees.

## Shapes

A tree that is not full, or shallower than a core, is padded to a full tree
by repeating its leaves, which leaves the margin unchanged. The converters
raise `ValueError` for a model no tree-ensemble core can be built for: trees
deeper than 8 levels (the message names `max_depth`, `num_leaves` for
LightGBM, or `max_samples` for an isolation forest), more than 1024 trees,
or a margin of more than 32 bits. A random forest's trees have no depth
limit unless `max_depth` is set. An isolation forest's trees are
`ceil(log2(max_samples))` deep, so the default `max_samples` of 256 gives
trees of depth 8.

The `tree-ensemble` core is built at a model's shape within the same limits:
its `TREES`, `DEPTH`, `FEATURES`, `FEATURE_BITS` and `LEAF_BITS` parameters
take 1 to 1024 trees of depth 1 to 8 over features that fit the row after
its key and value (`FEATURES * FEATURE_BITS` at most 448), with leaves of
`LEAF_BITS` bits and the margin in 32. Its defaults are 100 trees of depth 6
over 28 16-bit features with 18-bit leaves. Whether a core of a given shape
fits a device is a question for its resource points. A regressor with a
target of large magnitude needs a smaller `frac_bits` for its leaves to fit
the default 18 bits, and so does an isolation forest, whose path lengths fit
at `frac_bits=12`. A random forest's leaves are at
most 1 and fit at the default of 16.

## In a query plan

`scorer.predict(*columns)` on a `Scorer` or a `RowScorer` is
`dau_ml.predict_trees(*columns, model=scorer.model)`, a call of the plugin
function `predict_trees` from the library compiled out of `rust/`
(`dau_ml/dau_ml.abi3.so` once built). It is elementwise and returns `Float64`.
The columns, names or expressions, are its arguments, in the model's feature
order, of any integer dtype, and a null in any of them gives a null. Its one
keyword argument, `model`, is a dict of plain data, which `scorer.model`
returns. In a serialized plan the call is an `FfiPlugin` node with `symbol`
`predict_trees` and `kwargs` `{"model": {...}}`. The keys of `model`:

| Key                                             | Value                                                                                                                                                                                         |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `feature`, `threshold`, `left`, `right`, `leaf` | the `IntegerEnsemble` node arrays, one list of integers per tree                                                                                                                              |
| `base`                                          | the base margin, an integer                                                                                                                                                                   |
| `depth`                                         | the steps from a root to every leaf                                                                                                                                                           |
| `output`                                        | `{"link", "frac_bits", "divisor", "calibrator"}`: `link` is `logistic`, `identity` or `isolation`, and `calibrator` is null or the isotonic knots `{"x", "y", "frac_bits"}` of a `Calibrator` |
| `features`                                      | the number of columns the model reads: the booster's feature count for a `Scorer`, one past the highest column it splits on for a `RowScorer`                                                 |
| `feature_bits`, `signed`                        | the columns' integers: unsigned `feature_bits`-bit for a `Scorer`, signed 32-bit (`signed` true) for a `RowScorer`                                                                            |

`dau_ml.scorer.scorer_from_model(model)` returns the `Scorer` or `RowScorer`
that made the call. `LinearScorer.predict(*columns)` is
`dau_ml.predict_linear(*columns, model=scorer.model)`, which returns the
probability of a logistic score as `Float64` and otherwise the score or the
class as `Int64`. The keys of its `model` are `weights` (one list per vector),
`bias`, `op` (`score` or `argmax`), `frac_bits`, `offset`, `feature_bits` and
`logistic`, and `dau_ml.linear_model.linear_scorer_from_model(model)` returns
the scorer. `LinearScorer.dot_product` is the `DotProductModel` a dot-product
core loads.

Neither function checks `model` in Python: the plugin reads it when the
expression runs. The `score` and `row-score` tiles declare
`dau_ml.predict_trees(pl.col("features"), model=model)` and the
`linear-model` tile `dau_ml.predict_linear(pl.col("features"), model=model)`,
importing `dau_ml`.

`scorer.probability(margin)`, and so `scorer.margin_threshold(p, strict)`,
call the same compiled code as the plugin, so `predict(...) > p` on the host
keeps exactly the rows whose margin is at least `margin_threshold(p, True)`.
`import dau_ml` and the converters work without the compiled library. Only
`predict`, `probability` and `margin_threshold` need it, and they raise
`ImportError` saying that the native library is not built.

## Host throughput

Scoring 6,000,000 rows of 28 16-bit encoded features with an XGBoost model of
100 trees of depth 6 (`frame.lazy().select(scorer.predict(*columns))`, best of
three on an 18-core Apple silicon Mac, polars 2.2):

| Engine                    | ns per row |
| ------------------------- | ---------- |
| in-memory, one thread     | 492        |
| streaming, one thread     | 499        |
| streaming, all 18 threads | 42.5       |

## Quantization bound

Rounding each leaf and the base to `frac_bits` fractional bits moves the
margin by at most half a unit in the last place for each, so the integer
margin is within `ensemble.margin_error_bound()`, `(trees + 1) * 2**-(frac_bits + 1)`,
of the library's own margin. A probability or a prediction compared with a
threshold can therefore differ from the library's `predict_proba` or
`predict` only on a row whose library margin is within that bound of the
threshold's margin.

For a random forest and an isolation forest the bound applies to `x`, the
margin over its divisor: `x` is within `margin_error_bound() / divisor` of
the library's mean probability, or of its mean path length over the average
path length of `max_samples_`. Both forests have no base, so the bound is
looser than it needs to be by one half unit in the last place.

The tests in `dau_ml/tests/test_lightgbm_and_sklearn_scorers.py` and
`dau_ml/tests/test_forest_scorers.py` check the bound and the decisions on
randomized models from each source.
