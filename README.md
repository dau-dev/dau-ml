# dau ml

Machine learning inference for dau: model scoring and decision models inside queries

[![Build Status](https://github.com/dau-dev/dau-ml/actions/workflows/build.yaml/badge.svg?branch=main&event=push)](https://github.com/dau-dev/dau-ml/actions/workflows/build.yaml)
[![codecov](https://codecov.io/gh/dau-dev/dau-ml/branch/main/graph/badge.svg)](https://codecov.io/gh/dau-dev/dau-ml)
[![License](https://img.shields.io/github/license/dau-dev/dau-ml)](https://github.com/dau-dev/dau-ml)
[![PyPI](https://img.shields.io/pypi/v/dau-ml.svg)](https://pypi.python.org/pypi/dau-ml)

## Overview

dau-ml holds the integer reference for scoring rows with a gradient-boosted tree ensemble, and the CPU scorers a hardware scorer is measured against.

- `FeatureEncoding` maps float columns to unsigned integers and maps split thresholds through the same encoding.
- `IntegerEnsemble` evaluates a binary-logistic XGBoost model on the encoded integers: integer comparisons, leaf values in fixed point, an exact integer margin. A model trained on the encoded columns reaches the same leaf as XGBoost on every row; the margin differs from XGBoost's by at most half an LSB per tree.
- `Calibrator` maps the margin to a calibrated probability with isotonic regression, kept as the knots of a piecewise-linear map. The map is monotone, so the filter `probability > p` is one integer comparison on the margin.
- `from_xgboost(booster, calibrator)` returns a `Scorer`: `scorer.predict("f0", "f1", ...) > 0.9` inside a polars `filter` scores the rows on the CPU, and dau-polars reads the model back from the query plan to load it on the card and turn the bound into a compare on the margin. `predict` is a native polars expression, the `predict_trees` plugin compiled from `rust/`: `dau_ml.predict_trees(*columns, model=scorer.model)` is the same call. In a plan it is an `FfiPlugin` node whose one keyword argument, `model`, gives the model as plain data, and `dau_ml.scorer.scorer_from_model` rebuilds the scorer from it. It scores 100 trees of depth 6 over 28 features at about 490 ns per row on one thread.
- `from_lightgbm(model)` and `from_sklearn(model)` return a `Scorer` for a LightGBM model or a scikit-learn `GradientBoosting*` or `HistGradientBoosting*` model, binary classifier or regressor, trained on the encoded integers (`pip install dau-ml[lightgbm]` for LightGBM). `from_sklearn` also takes a `RandomForestClassifier` or `ExtraTreesClassifier` (the averaged probability) and an `IsolationForest` (the anomaly score). `row_scorer_from_lightgbm` and `row_scorer_from_sklearn` return a `RowScorer`. [Model sources](docs/src/reference/model-sources.md) lists what each accepts.
- The `tree-ensemble`, `tree-ensemble-baked` and `tree-ensemble-baked-d4` cores and the `score` tile are declared in `dau_ml/config/dau-ml/cores.yaml`. `tree-ensemble` is memory-backed and checked in as `dau_ml/hdl/dau_tree_ensemble.sv`. Its module parameters `TREES`, `DEPTH`, `FEATURES`, `FEATURE_BITS` and `LEAF_BITS` are the shape it scores, 100 trees of depth 6 over 28 16-bit features with 18-bit leaves by default and up to 1024 trees of depth 8, so a design builds it at its model's size. The baked cores hold a model as constants in their HDL, which `dau_ml.tree_ensemble_generator` renders into `dau_ml/hdl/generated`. `dau_ml.tree_ensemble` is the golden of all three and the LOAD image of `tree-ensemble`. Select the group with `+dau-ml=cores` to compose them next to dau-core's palette.
- `linear-score` is a row stage: it writes `bias + w0*x0 + ... + w3*x3` over up to four int32 fields of a quad row into a field, exactly, and forwards every row, so a score can follow other row stages and feed a filter, a top-k or a grouped aggregation in one lane. A score outside int32 is an error, never a wrapped value. `dau_ml.linear.linear_score` is its golden, and the `linear-1` to `linear-4` tiles put it behind `pl.col("a") * wa + bias` up to `pl.col("a") * wa + pl.col("b") * wb + pl.col("c") * wc + pl.col("d") * wd + bias` over integer columns.
- `dot-product` scores one wide row a cycle against up to 16 loaded weight vectors over 28 unsigned 16-bit features and writes vector 0's score or the index of the best vector, dropping rows below a loaded threshold. `dau_ml.dot_product` is its golden and LOAD image. `dau_ml.linear_model.LinearScorer` is the exact host form: a linear or logistic model quantized from scikit-learn (a probability bound becomes one integer threshold), a multiclass model, nearest-centroid assignment for k-means, and a similarity for a top-k over embeddings. `scorer.predict(...)` is the `predict_linear` plugin, and the `linear-model` tile puts the core behind it, as the `score` tile puts a tree ensemble.
- `row-tree-ensemble` is a row stage that scores each quad row with a loaded tree ensemble over its four int32 fields and writes the margin into a field, forwarding every row, so a tree score can follow row stages that derive its features. `dau_ml.row_tree_ensemble` is its model, golden and LOAD image. `row_scorer_from_xgboost(booster)` returns a `RowScorer` for a booster trained on up to four integer columns, exact on integers, and the `row-score` tile puts the core behind `scorer.predict("a", "b", "c") > p` as a row stage, so the bound is a filter on the margin field.
- `dau_ml.baselines` scores the same rows with XGBoost, a TL2cgen-compiled library and ONNX Runtime, alone or fused with a filter, a group-by and an aggregation, and runs the same query in polars (`pip install dau-ml[bench]`).
- `python -m dau_ml.bench` downloads OpenML's Higgs subset (dataset 23512), reports the golden's agreement and calibration, and measures rows per second per scorer and thread count.
- `dau_ml.higgs_selection` is a query over all of UCI HIGGS (`dau_ml.data.load_higgs_events`, 11 million events): a booster trained on the first million scores the other ten million in a polars `filter`, and the selected events' m_bb histogram with their signal count is the answer. `python -m dau_ml.higgs_selection --trees 512` times the host's forms of it (the query as written on polars' in-memory and streaming engines, the exact integer scorer of dau-polars, XGBoost, TL2cgen, and ONNX Runtime with `--onnx`) on all threads.
- `dau_ml.higgs_row_selection` is the same selection in a quad row: a 32-tree booster over the m_bb bin, m_wbb and m_wwbb counts the events in the m_bb window from 0.70 to 1.00 scored above a cut, and `python -m dau_ml.higgs_row_selection` times the host's forms of it.
- `dau_ml.machine_failures` flags failing machines from their sensor readings on the host: polars expressions compute up to four rolling features per machine, a `RowScorer` scores them, and the flagged readings are listed per machine. `python -m dau_ml.machine_failures` runs it on the 2013 hard drive readings of [Backblaze's Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) and compares the model with single-sensor thresholds on drives it was not trained on. A model trained on one year can lose to a single-sensor threshold later, so retrain it and repeat the comparison.
- `dau_ml.cloud_cover` is cloud cover per grid cell of a Sentinel-2 tile (`dau_ml.cloud_cover.load_scene`, 120.6 million pixels at 10 m): a booster trained on one tile to give the cloud classes of its Level-2A scene classification scores every pixel of another tile from the digital numbers of ten Level-1C bands, and the count of cloudy pixels in each of 64 cells is the answer. `python -m dau_ml.cloud_cover` times the host's forms of it (the query as written on polars' in-memory and streaming engines, the exact integer scorer of dau-polars, and XGBoost). It downloads the band files (Copernicus Sentinel data, about 1 GB) from the public Sentinel-2 bucket on Google Cloud and decodes them with Pillow, which this package does not install.
- `dau_ml.envelope` estimates LUTs for a baked and a memory-backed one-row-per-cycle engine from conifer's fit and TreeLUT's published points, the card's rows per second from clock, link and fixed cost, and whether any ensemble fits the card and beats the host's best form. The part and the card are a platform option's (`dau_ml.envelope.card_facts`), so no board is written into the model: `python -m dau_ml.envelope timing.json --platform platforms/example/probe` runs the screen on the output of `python -m dau_ml.bench --json timing.json` (it needs `dau-build`, which resolves the option; `--config-dir` adds options of your own, and `--budget NAME LUT` the LUT a design already uses).

```python
import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification

from dau_ml.calibration import Calibrator
from dau_ml.encoding import FeatureEncoding
from dau_ml.golden import IntegerEnsemble
from dau_ml.data import split, train

X, y = make_classification(n_samples=20_000, n_features=16, n_informative=10, random_state=0)
fit_rows, cal_rows, test_rows = split(len(y), seed=0)
encoding = FeatureEncoding.fit(X[fit_rows], bits=16)
Q = encoding.encode(X)
model = train(Q[fit_rows], y[fit_rows], trees=100, depth=4)

golden = IntegerEnsemble.from_xgboost(model, frac_bits=16)
rows = xgb.DMatrix(Q[test_rows].astype(np.float32))
assert np.array_equal(golden.leaves(Q[test_rows]), model.predict(rows, pred_leaf=True))
error = np.abs(golden.probability(golden.margin(Q[test_rows])) - model.predict(rows)).max()
assert error <= golden.margin_error_bound() / 4 + 1e-6

calibrator = Calibrator.fit(golden.margin(Q[cal_rows]), y[cal_rows], golden.frac_bits)
threshold = calibrator.margin_threshold(0.9)
margin = golden.margin(Q[test_rows])
assert np.array_equal(calibrator(margin) > 0.9, margin >= threshold)
print(f"max probability error {error:.1e}, rows above 0.9: {(margin >= threshold).sum()}")
```

## Documentation

The full documentation is at
[dau-dev.github.io/dau-ml](https://dau-dev.github.io/dau-ml/).

- **Tutorials**: [Flag failing machines](docs/src/tutorial/flag-failing-machines.md)
  trains a model on hard drive readings and lists the drives about to fail ·
  [Follow a core end to end](docs/src/tutorial/follow-a-core-end-to-end.md)
  takes `linear-score` from its registry entry through its golden and polars
  shape to its simulation.
- **How-to guides**: [Add a core](docs/src/how-to/add-a-core.md), checked in
  or generated · [Test a core in simulation](docs/src/how-to/test-a-core.md) ·
  [Score a LightGBM or scikit-learn model](docs/src/how-to/score-a-lightgbm-or-scikit-learn-model.md) ·
  [Develop and contribute](docs/src/how-to/develop.md).
- **Reference**: [Cores and tiles](docs/src/reference/cores-and-tiles.md) the
  group declares, with their parameters and polars shapes ·
  [Model sources](docs/src/reference/model-sources.md) a scorer is built from.
- **Explanation**: [Why the cores are an opt-in group](docs/src/explanation/why-the-cores-are-an-opt-in-group.md) ·
  [Why the tree ensembles come baked and memory-backed](docs/src/explanation/why-tree-ensembles-come-baked-and-memory-backed.md).

## Installation

Requires Python 3.12 or newer.

```bash
pip install dau-ml
```

For development, with a Rust toolchain on `PATH` to build the plugin library:

```bash
git clone https://github.com/dau-dev/dau-ml.git
cd dau-ml
pip install -e ".[develop]"
```

> [!NOTE]
> This library was generated using [copier](https://copier.readthedocs.io/en/stable/) from the [Base Python Project Template repository](https://github.com/python-project-templates/base).
