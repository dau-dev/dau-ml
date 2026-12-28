"""Flag failing machines from their sensor readings: rolling features of each machine's readings,
computed with polars expressions, feed a small gradient-boosted classifier, and a filter keeps the
readings it scores above a threshold.

Readings are a frame with a ``machine`` column, a ``time`` column (a date or a datetime), one
column per sensor and, for training, a boolean ``failed`` that is true on the reading a machine
failed at. :func:`machine_features` adds the features, at most four signed 32-bit integers, which
is what a :class:`~dau_ml.scorer.RowScorer` scores. :func:`flagged` keeps the readings above the
threshold and :func:`flagged_machines` lists them per machine.

Everything here runs on the host. The scoring filter over the four feature columns is the one a
row-tree-ensemble core answers. The count per machine needs the group table, which reads whole
beats of rows and cannot follow that core, so on a card that query would give one total
(``flagged(...).select(pl.len())``) and no count per machine.

python -m dau_ml.machine_failures

runs it on the hard drives of Backblaze's Drive Stats for 2013
(:func:`dau_ml.data.load_drive_readings`): it trains on 60% of the drives, picks the threshold on
20%, compares the model with simpler rules on the other 20%, and lists the drives of those it
flags in their last week of readings.
"""

import argparse
from collections.abc import Mapping, Sequence
from datetime import timedelta

import numpy as np
import polars as pl
import xgboost as xgb

from dau_ml.data import load_drive_readings, split
from dau_ml.scorer import RowScorer, row_scorer_from_xgboost

__all__ = (
    "DRIVE_FEATURES",
    "DRIVE_SENSORS",
    "HORIZON",
    "best_threshold",
    "compare",
    "flagged",
    "flagged_machines",
    "label_failures",
    "machine_features",
    "main",
    "split_machines",
    "train_failures",
)

DRIVE_SENSORS = ["reallocated", "power_on_hours", "temperature", "pending"]
"""The sensors of :func:`~dau_ml.data.load_drive_readings`."""
DRIVE_FEATURES = {
    "pending_max": pl.col("pending").rolling_max(8),
    "reallocated_growth": pl.col("reallocated").diff(7),
    "reallocated_now": pl.col("reallocated"),
    "hours": pl.col("power_on_hours"),
}
"""A hard drive's features over its last eight readings: the most sectors pending reallocation, the
sectors reallocated since the first of the eight, the sectors reallocated so far and its age."""
HORIZON = timedelta(days=14)
TREES = 64
DEPTH = 4
SEED = 7


def machine_features(readings: pl.LazyFrame, features: Mapping[str, pl.Expr]) -> pl.LazyFrame:
    """``readings`` sorted by machine and time with each of ``features`` evaluated over its
    machine's readings, as ``Int32``. A value outside 32 bits raises when the frame is collected.
    Windows count readings, and a feature is null until its window is full."""
    columns = {name: feature.over("machine").cast(pl.Int32) for name, feature in features.items()}
    return readings.sort("machine", "time").with_columns(**columns)


def label_failures(readings: pl.LazyFrame, horizon: timedelta) -> pl.LazyFrame:
    """``readings`` with ``failing``: whether the machine fails within ``horizon`` of the reading.
    It is null after a failure, and where the machine's readings stop within ``horizon`` without
    one, since the outcome is unknown."""
    failure = pl.col("time").filter("failed").min().over("machine") - pl.col("time")
    remaining = pl.col("time").max().over("machine") - pl.col("time")
    failing = (
        pl.when(failure.is_between(timedelta(0), horizon)).then(True).when(failure < timedelta(0)).then(None).when(remaining >= horizon).then(False)
    )
    return readings.with_columns(failing=failing)


def split_machines(rows: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The rows of 60%, 20% and 20% of the machines, to train on, to pick a threshold on and to
    test on. A machine's readings are never divided between them."""
    machines = rows["machine"].unique().sort()
    train, tune, test = (rows.filter(pl.col("machine").is_in(machines[part].implode())) for part in split(len(machines), seed))
    return train, tune, test


def train_failures(rows: pl.DataFrame, columns: Sequence[str], nthread: int = 1) -> xgb.Booster:
    """A booster for ``failing`` over the integer ``columns``, on the rows where all are known. Few
    machines fail, so the trees are shallow, learn slowly and need many rows behind a leaf."""
    known = rows.drop_nulls([*columns, "failing"])
    params = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "max_depth": DEPTH,
        "learning_rate": 0.05,
        "min_child_weight": 50,
        "seed": SEED,
        "nthread": nthread,
    }
    matrix = xgb.DMatrix(known.select(columns).to_numpy().astype(np.float32), label=known["failing"].to_numpy())
    return xgb.train(params, matrix, num_boost_round=TREES)


def flagged(scorer: RowScorer, rows: pl.LazyFrame, columns: Sequence[str], p: float) -> pl.LazyFrame:
    """The readings the model gives a probability of failing above ``p``. A reading with a null
    feature has no probability and is not kept."""
    return rows.filter(scorer.predict(*columns) > p)


def flagged_machines(scorer: RowScorer, rows: pl.LazyFrame, columns: Sequence[str], p: float) -> pl.LazyFrame:
    """Each machine with flagged readings: how many, the first and last of them and the highest
    probability, the most likely to fail first."""
    return (
        rows.with_columns(probability=scorer.predict(*columns))
        .filter(pl.col("probability") > p)
        .group_by("machine")
        .agg(readings=pl.len(), first=pl.col("time").min(), last=pl.col("time").max(), probability=pl.col("probability").max())
        .sort("probability", "machine", descending=[True, False])
    )


def best_threshold(score: np.ndarray, failing: np.ndarray) -> float:
    """The ``t`` for which ``score > t`` has the highest F1 against ``failing``."""
    values, position = np.unique(score, return_inverse=True)
    caught = failing.sum() - np.cumsum(np.bincount(position, weights=failing))
    kept = len(score) - np.cumsum(np.bincount(position))
    return float(values[np.argmax(2 * caught / (kept + failing.sum()))])


def _measure(rule: str, score: np.ndarray, threshold: float | None, rows: pl.DataFrame) -> dict:
    from sklearn.metrics import average_precision_score

    failing = rows["failing"].to_numpy()
    keep = np.zeros(len(score), bool) if threshold is None else score > threshold
    machines = rows.select("machine", "failing", keep=pl.Series(keep)).group_by("machine")
    machines = machines.agg(pl.col("failing").any(), caught=(pl.col("keep") & pl.col("failing")).any(), keep=pl.col("keep").any())
    fail, healthy = machines.filter("failing"), machines.filter(~pl.col("failing"))
    return {
        "rule": rule,
        "threshold": threshold,
        "average_precision": float(average_precision_score(failing, score)),
        "precision": float(failing[keep].mean()) if keep.any() else None,
        "recall": float(keep[failing].mean()),
        "failing_machines": fail.height,
        "failing_flagged": int(fail["caught"].sum()),
        "healthy_machines": healthy.height,
        "healthy_flagged": int(healthy["keep"].sum()),
    }


def compare(scorer: RowScorer, tune: pl.DataFrame, test: pl.DataFrame, columns: Sequence[str], sensors: Sequence[str]) -> pl.DataFrame:
    """The model against simpler rules on the machines of ``test``: calling every reading normal, a
    threshold on the best single one of ``sensors`` and one on the best single one of ``columns``.
    The best sensor, the best feature and every threshold are picked on ``tune``.

    ``average_precision``, ``precision`` and ``recall`` count readings. ``failing_flagged`` counts
    the failing machines flagged within the horizon before they fail, and ``healthy_flagged`` the
    machines that do not fail and are flagged at least once."""
    from sklearn.metrics import average_precision_score

    needed = list(dict.fromkeys([*columns, *sensors, "failing"]))
    tune, test = tune.drop_nulls(needed), test.drop_nulls(needed)
    failing = tune["failing"].to_numpy()
    rules = [_measure("always normal", np.zeros(test.height), None, test)]
    for candidates in (sensors, columns):
        best = max(candidates, key=lambda name: average_precision_score(failing, tune[name].to_numpy()))
        rules.append(_measure(best, test[best].to_numpy(), best_threshold(tune[best].to_numpy(), failing), test))
    tuned, tested = (part.select(scorer.predict(*columns)).to_series().to_numpy() for part in (tune, test))
    rules.append(_measure("model", tested, best_threshold(tuned, failing), test))
    return pl.DataFrame(rules)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-home", default=None)
    args = parser.parse_args(argv)

    columns = list(DRIVE_FEATURES)
    readings = load_drive_readings(args.data_home)
    rows = machine_features(label_failures(readings.lazy(), HORIZON), DRIVE_FEATURES).collect()
    train, tune, test = split_machines(rows, SEED)
    scorer = row_scorer_from_xgboost(train_failures(train, columns, pl.thread_pool_size()))
    table = compare(scorer, tune, test, columns, DRIVE_SENSORS)
    p = table["threshold"][-1]
    recent = test.lazy().filter(pl.col("time") > pl.col("time").max() - timedelta(days=7))
    with pl.Config(tbl_cols=-1, tbl_rows=20, tbl_width_chars=200, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True, float_precision=4):
        print(table)
        print(f"{flagged(scorer, recent, columns, p).select(pl.len()).collect().item()} readings flagged in the last week, by drive:")
        print(flagged_machines(scorer, recent, columns, p).collect())


if __name__ == "__main__":
    main()
