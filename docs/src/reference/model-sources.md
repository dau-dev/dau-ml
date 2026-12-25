# Model sources

A `Scorer` (for the `score` tile and the wide tree-ensemble cores) or a
`RowScorer` (for the `row-score` tile and the `row-tree-ensemble` core) is
built from a trained model by one of the functions in `dau_ml.scorer`. Each
converts the model to an `IntegerEnsemble`, the exact integer definition in
`dau_ml.golden`: a split compares an encoded integer feature with an integer
threshold, each leaf is an integer in fixed point with `frac_bits`
fractional bits (16 by default), and the margin is the exact sum of the base
and the leaves reached.

| Function                                    | Model                                                                                                                                     | Output (`scorer.probability`) |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| `from_xgboost`, `row_scorer_from_xgboost`   | XGBoost `Booster`, `binary:logistic`                                                                                                      | sigmoid of the margin         |
| `from_lightgbm`, `row_scorer_from_lightgbm` | LightGBM `Booster`, `LGBMClassifier` or `LGBMRegressor`                                                                                   | see below                     |
| `from_sklearn`, `row_scorer_from_sklearn`   | scikit-learn `GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` | see below                     |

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
deeper than 8 levels (the message names `max_depth`, or `num_leaves` for
LightGBM), more than 1024 trees, or a margin of more than 32 bits.

The declared cores are smaller than that. `tree-ensemble` takes up to 100
trees of depth 6, `tree-ensemble-d4` up to 100 of depth 4 and
`tree-ensemble-t512` up to 512 of depth 6, all over 28 features with 18-bit
leaves. A model larger than all of them in any of those dimensions still
scores on the CPU, and dau-polars reports which dimension kept it off the
card. A regressor with a target of large magnitude needs a smaller
`frac_bits` for its leaves to fit 18 bits.

## Quantization bound

Rounding each leaf and the base to `frac_bits` fractional bits moves the
margin by at most half a unit in the last place for each, so the integer
margin is within `ensemble.margin_error_bound()`, `(trees + 1) * 2**-(frac_bits + 1)`,
of the library's own margin. A probability or a prediction compared with a
threshold can therefore differ from the library's `predict_proba` or
`predict` only on a row whose library margin is within that bound of the
threshold's margin. The tests in
`dau_ml/tests/test_lightgbm_and_sklearn_scorers.py` check the bound and the
decisions on randomized models from each source.
