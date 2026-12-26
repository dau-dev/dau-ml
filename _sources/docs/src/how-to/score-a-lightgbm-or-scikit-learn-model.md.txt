# Score a LightGBM or scikit-learn model

A tree ensemble from LightGBM or scikit-learn becomes a `Scorer`
the same way an XGBoost booster does. Train it on the encoded integer
columns, convert it, and use `scorer.predict(...)` inside a polars `filter`.
`scorer.predict(...)` is a native polars expression, a plugin compiled from
this repository's `rust/` directory, so the host scores the rows with no card.
dau-polars reads the model back from the plugin call in the query plan to put
it on a tree-ensemble core.
[Model sources](../reference/model-sources.md) lists the models each
converter accepts, the shapes the cores take and what the plugin call holds.

LightGBM is an optional dependency:

```bash
pip install "dau-ml[lightgbm]"
```

## Train on encoded columns and convert

Encode the float columns with `FeatureEncoding`, train on the encoded
integers, and pass the fitted model to `from_lightgbm` or `from_sklearn`.
Keep the depth at 8 or less and the tree count at 1024 or less, the bounds
of the `tree-ensemble` core's parameters, if the model is to run on a card. `feature_bits` must match the encoding.

```python
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier

from dau_ml.encoding import FeatureEncoding
from dau_ml.scorer import from_lightgbm, from_sklearn

X, y = make_classification(n_samples=4000, n_features=8, n_informative=6, random_state=0)
encoding = FeatureEncoding.fit(X, bits=16)
Q = encoding.encode(X)

booster = lgb.LGBMClassifier(n_estimators=50, num_leaves=16, max_depth=4, verbose=-1).fit(Q[:3000], y[:3000])
histogram = HistGradientBoostingClassifier(max_iter=50, max_depth=4).fit(Q[:3000], y[:3000])

columns = [f"f{index}" for index in range(Q.shape[1])]
frame = pl.DataFrame(Q[3000:], schema=columns).cast(pl.UInt16)
for scorer, model in ((from_lightgbm(booster), booster), (from_sklearn(histogram), histogram)):
    kept = frame.filter(scorer.predict(*columns) > 0.9).height
    print(type(model).__name__, scorer.tree_ensemble.shape.trees, "trees of depth", scorer.tree_ensemble.shape.depth, kept, "rows above 0.9")
```

## Check the decision against the source library

The scorer's probability comes from an integer margin whose leaves are
rounded to `frac_bits` fractional bits. A row can only fall on the other
side of a threshold from the library's own `predict_proba` when its margin
is within `ensemble.margin_error_bound()` of the threshold's margin:

```python
scorer = from_lightgbm(booster)
rows = Q[3000:]
margin = scorer.ensemble.margin(rows)
ours = scorer.probability(margin) > 0.9
theirs = booster.predict_proba(rows)[:, 1] > 0.9
moved = np.abs(booster.predict(rows, raw_score=True) - np.log(0.9 / 0.1)) <= scorer.ensemble.margin_error_bound()
assert np.all(ours[~moved] == theirs[~moved])
print(f"{(ours != theirs).sum()} of {len(rows)} rows differ, {moved.sum()} within the bound")
```

## Score a regressor

A regressor converts the same way. `scorer.predict(...)` returns the
prediction, and a filter on it is one compare on the margin. A target of
large magnitude needs fewer `frac_bits` so the margin fits 32 bits and the
leaves fit the cores' 18:

```python
from sklearn.ensemble import GradientBoostingRegressor

target = X[:, 0] * 3.0 + X[:, 1]
regressor = GradientBoostingRegressor(n_estimators=40, max_depth=3).fit(Q[:3000], target[:3000])
scorer = from_sklearn(regressor, frac_bits=12)
print(scorer.tree_ensemble.shape.leaf_bits, "leaf bits;", frame.filter(scorer.predict(*columns) > 1.0).height, "rows above 1.0")
```

## Score a random forest or an isolation forest

`from_sklearn` takes a `RandomForestClassifier` or `ExtraTreesClassifier`,
whose output is the averaged probability, and an `IsolationForest`, whose
output is its anomaly score. Bound a forest's depth with `max_depth`, and an
isolation forest's with `max_samples` (64 gives trees of depth 6). An
isolation forest needs `frac_bits=12` for its leaves to fit the cores:

```python
from sklearn.ensemble import IsolationForest, RandomForestClassifier

forest = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=0).fit(Q[:3000], y[:3000])
scorer = from_sklearn(forest)
print(frame.filter(scorer.predict(*columns) > 0.9).height, "rows above 0.9")

isolation = IsolationForest(n_estimators=50, max_samples=64, random_state=0).fit(Q[:3000])
scorer = from_sklearn(isolation, frac_bits=12)
outliers = frame.filter(scorer.predict(*columns) < isolation.offset_)
assert outliers.height == (isolation.predict(Q[3000:]) == -1).sum()
print(outliers.height, "outliers")
```

## Score up to four integer columns as a row stage

`row_scorer_from_lightgbm` and `row_scorer_from_sklearn` return a
`RowScorer` for a model over at most four signed integer columns, scored by
the `row-tree-ensemble` core:

```python
from sklearn.ensemble import GradientBoostingClassifier

from dau_ml.scorer import row_scorer_from_sklearn

signed = np.rint(X[:, :3] * 1000).astype(np.int32)
model = GradientBoostingClassifier(n_estimators=30, max_depth=3).fit(signed[:3000], y[:3000])
scorer = row_scorer_from_sklearn(model)
quad = pl.DataFrame(signed[3000:], schema=["a", "b", "c"])
print(quad.filter(scorer.predict("a", "b", "c") > 0.5).height, "rows above 0.5")
```

## Read the model back from a query plan

In a serialized plan, `scorer.predict(...)` is an `FfiPlugin` node whose
`symbol` is `predict_trees`. Its `kwargs` are `{"model": scorer.model}`, the
model as plain data, which polars pickles. `dau_core.tiles.unpickled_plugins`
turns them back into a dict, and `scorer_from_model` rebuilds the scorer from
the `model` entry:

```python
import json

from dau_core.tiles import unpickled_plugins

from dau_ml.scorer import scorer_from_model

plan = unpickled_plugins(json.loads(scorer.predict("a", "b", "c").meta.serialize(format="json")))
call = plan["Function"]["function"]["FfiPlugin"]
rebuilt = scorer_from_model(call["kwargs"]["model"])
assert call["symbol"] == "predict_trees"
assert rebuilt.row_tree_ensemble == scorer.row_tree_ensemble
assert rebuilt.margin_threshold(0.5, strict=True) == scorer.margin_threshold(0.5, strict=True)
```

`dau_ml.predict_trees("a", "b", "c", model=scorer.model)` builds the same
expression as `scorer.predict("a", "b", "c")`.
