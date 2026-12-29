# Tutorial: flag failing machines

In this tutorial we will find the hard drives in a data center that are
about to fail. We will take a daily reading from each of 29,072 drives, turn
each drive's last eight readings into four integer features, train a small
tree model on them, and end with a list of the drives to look at first.

You need `dau-ml` installed and an internet connection. Everything runs on
your own computer.

The readings are the 2013 part of
[Backblaze's Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
Backblaze lets anyone use the data as long as they cite Backblaze as the
source, take responsibility for how they use it, and do not sell the data
itself.

## Step 1: load the readings

The first call downloads 81 MB from Backblaze into `~/dau_ml_data` and
converts it. Later calls read the converted file.

```python
from dau_ml.data import load_drive_readings

readings = load_drive_readings()
print(readings.shape, readings["machine"].n_unique(), "drives,", readings["failed"].sum(), "failures")
print(readings.filter(machine="W1F0A5KC").tail(3))
```

```
(5091501, 7) 29072 drives, 724 failures
shape: (3, 7)
┌──────────┬────────────┬────────┬─────────────┬────────────────┬─────────────┬─────────┐
│ machine  ┆ time       ┆ failed ┆ reallocated ┆ power_on_hours ┆ temperature ┆ pending │
│ ---      ┆ ---        ┆ ---    ┆ ---         ┆ ---            ┆ ---         ┆ ---     │
│ str      ┆ date       ┆ bool   ┆ i64         ┆ i64            ┆ i64         ┆ i64     │
╞══════════╪════════════╪════════╪═════════════╪════════════════╪═════════════╪═════════╡
│ W1F0A5KC ┆ 2013-12-29 ┆ false  ┆ 3720        ┆ 14342          ┆ 23          ┆ 0       │
│ W1F0A5KC ┆ 2013-12-30 ┆ false  ┆ 3776        ┆ 14366          ┆ 23          ┆ 0       │
│ W1F0A5KC ┆ 2013-12-31 ┆ false  ┆ 4480        ┆ 14390          ┆ 24          ┆ 0       │
└──────────┴────────────┴────────┴─────────────┴────────────────┴─────────────┴─────────┘
```

Each row is one drive on one day. Notice how the count of reallocated
sectors, the bad sectors the drive has replaced with spares, jumps on
the last day of the year.

## Step 2: compute the features

We label each reading with whether its drive fails within the next 14 days,
then compute the features over each drive's own readings:

```python
from dau_ml.machine_failures import DRIVE_FEATURES, HORIZON, label_failures, machine_features

rows = machine_features(label_failures(readings.lazy(), HORIZON), DRIVE_FEATURES).collect()
columns = list(DRIVE_FEATURES)
print(rows.filter(machine="W1F0A5KC").select("time", *columns, "failing").head(9))
print(rows["failing"].value_counts(sort=True))
```

```
shape: (9, 6)
┌────────────┬─────────────┬────────────────────┬─────────────────┬───────┬─────────┐
│ time       ┆ pending_max ┆ reallocated_growth ┆ reallocated_now ┆ hours ┆ failing │
│ ---        ┆ ---         ┆ ---                ┆ ---             ┆ ---   ┆ ---     │
│ date       ┆ i32         ┆ i32                ┆ i32             ┆ i32   ┆ bool    │
╞════════════╪═════════════╪════════════════════╪═════════════════╪═══════╪═════════╡
│ 2013-04-10 ┆ null        ┆ null               ┆ 0               ┆ 8034  ┆ false   │
│ 2013-04-11 ┆ null        ┆ null               ┆ 0               ┆ 8058  ┆ false   │
│ 2013-04-12 ┆ null        ┆ null               ┆ 0               ┆ 8082  ┆ false   │
│ 2013-04-13 ┆ null        ┆ null               ┆ 0               ┆ 8106  ┆ false   │
│ 2013-04-14 ┆ null        ┆ null               ┆ 0               ┆ 8130  ┆ false   │
│ 2013-04-15 ┆ null        ┆ null               ┆ 0               ┆ 8154  ┆ false   │
│ 2013-04-16 ┆ null        ┆ null               ┆ 0               ┆ 8178  ┆ false   │
│ 2013-04-17 ┆ 16          ┆ 0                  ┆ 0               ┆ 8202  ┆ false   │
│ 2013-04-18 ┆ 16          ┆ 0                  ┆ 0               ┆ 8226  ┆ false   │
└────────────┴─────────────┴────────────────────┴─────────────────┴───────┴─────────┘
shape: (3, 2)
┌─────────┬─────────┐
│ failing ┆ count   │
│ ---     ┆ ---     │
│ bool    ┆ u32     │
╞═════════╪═════════╡
│ false   ┆ 4687521 │
│ null    ┆ 394049  │
│ true    ┆ 9931    │
└─────────┴─────────┘
```

The first seven rows have no `pending_max` or `reallocated_growth`, because
the drive does not have eight readings yet. Such readings are never flagged.
`failing` is null where a drive's readings stop before we can tell.

`DRIVE_FEATURES` is a dictionary of ordinary polars expressions, for example
`pl.col("pending").rolling_max(8)`.

## Step 3: train the model

We split the drives, so that no drive is in more than one part. The model
trains on 60% of them. We keep 20% to pick a threshold and 20% to test on.

```python
from dau_ml.machine_failures import split_machines, train_failures
from dau_ml.scorer import row_scorer_from_xgboost

train, tune, test = split_machines(rows, seed=7)
scorer = row_scorer_from_xgboost(train_failures(train, columns))
print(scorer.row_tree_ensemble.shape.trees, "trees of depth", scorer.row_tree_ensemble.shape.depth)
```

```
64 trees of depth 4
```

## Step 4: check that the model is worth using

Only 2 readings in 1,000 come from a drive about to fail, so a rule that
calls every drive normal is right 99.8% of the time and finds nothing. We
compare the model with that rule, with a threshold on the best single sensor
and with a threshold on the best single feature, all on the test drives:

```python
from dau_ml.machine_failures import DRIVE_SENSORS, compare

table = compare(scorer, tune, test, columns, DRIVE_SENSORS)
print(table.select("rule", "threshold", "average_precision", "precision", "recall"))
print(table.select("rule", "failing_machines", "failing_flagged", "healthy_machines", "healthy_flagged"))
```

```
shape: (4, 5)
┌────────────────────┬───────────┬───────────────────┬───────────┬──────────┐
│ rule               ┆ threshold ┆ average_precision ┆ precision ┆ recall   │
│ ---                ┆ ---       ┆ ---               ┆ ---       ┆ ---      │
│ str                ┆ f64       ┆ f64               ┆ f64       ┆ f64      │
╞════════════════════╪═══════════╪═══════════════════╪═══════════╪══════════╡
│ always normal      ┆ null      ┆ 0.001954          ┆ null      ┆ 0.0      │
│ reallocated        ┆ 1890.0    ┆ 0.06539           ┆ 0.100625  ┆ 0.173371 │
│ reallocated_growth ┆ 89.0      ┆ 0.072285          ┆ 0.143756  ┆ 0.181303 │
│ model              ┆ 0.155489  ┆ 0.160262          ┆ 0.232681  ┆ 0.175071 │
└────────────────────┴───────────┴───────────────────┴───────────┴──────────┘
shape: (4, 5)
┌────────────────────┬──────────────────┬─────────────────┬──────────────────┬─────────────────┐
│ rule               ┆ failing_machines ┆ failing_flagged ┆ healthy_machines ┆ healthy_flagged │
│ ---                ┆ ---              ┆ ---             ┆ ---              ┆ ---             │
│ str                ┆ i64              ┆ i64             ┆ i64              ┆ i64             │
╞════════════════════╪══════════════════╪═════════════════╪══════════════════╪═════════════════╡
│ always normal      ┆ 127              ┆ 0               ┆ 5468             ┆ 0               │
│ reallocated        ┆ 127              ┆ 28              ┆ 5468             ┆ 18              │
│ reallocated_growth ┆ 127              ┆ 39              ┆ 5468             ┆ 54              │
│ model              ┆ 127              ┆ 38              ┆ 5468             ┆ 24              │
└────────────────────┴──────────────────┴─────────────────┴──────────────────┴─────────────────┘
```

Your last digits may differ slightly. The model's average precision is more
than twice that of either threshold. Of the 127 test drives that failed, it
flagged 38 in their last 14 days, and it flagged 24 of the 5,468 that did
not fail. The best single feature found one more failing drive, at the cost
of 54 false alarms.

Notice also what the model misses: 89 of the 127 failing drives were not
flagged in those 14 days. Many drives fail without a warning in these four sensors, so an
unflagged drive is not a safe one.

## Step 5: list the drives to look at

Now we use the threshold from the comparison to flag the test drives in the
last week of the year:

```python
from datetime import date

import polars as pl

from dau_ml.machine_failures import flagged, flagged_machines

p = table["threshold"][-1]
last_week = test.lazy().filter(pl.col("time") >= date(2013, 12, 25))
print(flagged_machines(scorer, last_week, columns, p).collect())
```

```
shape: (9, 5)
┌──────────┬──────────┬────────────┬────────────┬─────────────┐
│ machine  ┆ readings ┆ first      ┆ last       ┆ probability │
│ ---      ┆ ---      ┆ ---        ┆ ---        ┆ ---         │
│ str      ┆ u32      ┆ date       ┆ date       ┆ f64         │
╞══════════╪══════════╪════════════╪════════════╪═════════════╡
│ 6XW00DZB ┆ 6        ┆ 2013-12-25 ┆ 2013-12-31 ┆ 0.365085    │
│ 9VS2BYGM ┆ 7        ┆ 2013-12-25 ┆ 2013-12-31 ┆ 0.365085    │
│ S1F02HA8 ┆ 7        ┆ 2013-12-25 ┆ 2013-12-31 ┆ 0.30548     │
│ 9VS28B7T ┆ 3        ┆ 2013-12-25 ┆ 2013-12-27 ┆ 0.279724    │
│ S1F031EY ┆ 3        ┆ 2013-12-25 ┆ 2013-12-27 ┆ 0.276862    │
│ W1F0A5KC ┆ 7        ┆ 2013-12-25 ┆ 2013-12-31 ┆ 0.265318    │
│ W1F0A3SN ┆ 1        ┆ 2013-12-31 ┆ 2013-12-31 ┆ 0.213073    │
│ W1F0VKXL ┆ 7        ┆ 2013-12-25 ┆ 2013-12-31 ┆ 0.197502    │
│ S1F06K70 ┆ 1        ┆ 2013-12-31 ┆ 2013-12-31 ┆ 0.168186    │
└──────────┴──────────┴────────────┴────────────┴─────────────┘
```

These are the drives to look at, the most likely to fail first. `W1F0A5KC`,
the drive from step 1, was flagged on all seven days.

`flagged` gives the readings themselves, and we can count them:

```python
print(flagged(scorer, last_week, columns, p).select(pl.len()).collect().item())
```

```
42
```

This last query, a filter on the model and one count, is the form a
`row-tree-ensemble` core can score. The list per drive always runs on the
host, because the group table that counts per drive cannot follow that core
on a card. This tutorial has not been run on a card.

## Before you rely on a model like this

The test drives in this tutorial are from the same months as the training
drives. A model used in practice scores later readings, and by then the drives
and their failures may have changed. We trained the same four features on later
years of the Backblaze data and tested them on readings from after the training
year. These are the average precisions on drives that were not used to train the
model or to pick its threshold:

| Trained on | Tested on | Best single sensor | Model |
| ---------- | --------- | ------------------ | ----- |
| 2013       | 2014      | 0.052              | 0.108 |
| 2014       | Q1 2016   | 0.028              | 0.027 |
| 2015       | Q2 2016   | 0.052              | 0.044 |

The model was clearly better in 2014. In early 2016 it was no better than one
sensor, and after training on 2015 it was worse. Retrain as new failures arrive, and run `compare` on your latest
readings each time. If the model does not beat the best single sensor there,
use the single sensor.

## What you have done

You turned raw readings into a list of machines to inspect, and measured how
far to trust it. `python -m dau_ml.machine_failures` runs the same steps in
one command.

To do this with your own machines, replace two things. `readings` needs a
`machine` column, a `time` column (a date or a datetime), a boolean `failed`
that is true on the reading a machine failed at, and a column per sensor.
The features are a dictionary like `DRIVE_FEATURES`, with at most four
expressions over your sensor columns. Their values are cast to 32-bit
integers, which drops any fraction, so multiply a sensor such as 21.7 °C by
10 first. A window counts readings, so take them at a steady interval.
