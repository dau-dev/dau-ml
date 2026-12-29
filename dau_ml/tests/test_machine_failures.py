import random
from collections import Counter
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from dau_ml import machine_failures
from dau_ml.machine_failures import (
    DRIVE_FEATURES,
    best_threshold,
    compare,
    flagged,
    flagged_machines,
    label_failures,
    machine_features,
    main,
    split_machines,
    train_failures,
)
from dau_ml.scorer import row_scorer_from_xgboost

COLUMNS = list(DRIVE_FEATURES)
HORIZON = timedelta(days=14)
START = date(2013, 4, 10)


def _readings(machines: int, seed: int) -> pl.DataFrame:
    """Drive-shaped readings: 40 days per machine, a third of which fail with
    their sector counts climbing over the last ten days."""
    rng = random.Random(seed)
    rows = []
    for m in range(machines):
        days = rng.randint(25, 40)
        fails = m % 3 == 0
        pending, reallocated, hours = 0, rng.choice([0, 0, 8]), rng.randint(0, 20_000)
        for day in range(days):
            if fails and days - day <= 10:
                pending, reallocated = pending + rng.randint(0, 6), reallocated + rng.randint(0, 20)
            elif rng.random() < 0.02:
                pending = rng.randint(0, 3)
            rows.append(
                {
                    "machine": f"m{m:03d}",
                    "time": START + timedelta(days=day),
                    "failed": fails and day == days - 1,
                    "pending": pending,
                    "reallocated": reallocated,
                    "power_on_hours": hours + 24 * day,
                    "temperature": rng.randint(20, 35),
                }
            )
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def readings():
    return _readings(120, seed=3)


@pytest.fixture(scope="module")
def trained(readings):
    rows = machine_features(label_failures(readings.lazy(), HORIZON), DRIVE_FEATURES).collect()
    train, tune, test = split_machines(rows, seed=0)
    booster = train_failures(train, COLUMNS)
    return booster, row_scorer_from_xgboost(booster), train, tune, test


def _expected_features(readings: pl.DataFrame) -> dict:
    """The drive features one machine and one reading at a time, from lists."""
    expected = {}
    for machine in set(readings["machine"]):
        history = sorted((row for row in readings.iter_rows(named=True) if row["machine"] == machine), key=lambda row: row["time"])
        for n, row in enumerate(history):
            window = [earlier["pending"] for earlier in history[max(0, n - 7) : n + 1]]
            pending = max(window) if len(window) == 8 and None not in window else None
            now, before = row["reallocated"], history[n - 7]["reallocated"] if n >= 7 else None
            growth = None if now is None or before is None else now - before
            expected[machine, row["time"]] = (pending, growth, now, row["power_on_hours"])
    return expected


def _features(readings: pl.DataFrame) -> dict:
    rows = machine_features(readings.lazy(), DRIVE_FEATURES).collect()
    return {(row["machine"], row["time"]): tuple(row[column] for column in COLUMNS) for row in rows.iter_rows(named=True)}


def test_features_of_shuffled_readings_with_gaps_equal_a_loop_over_each_machine(readings):
    rng = random.Random(5)
    few = readings.filter(pl.col("machine") < "m020")
    holes = [None if rng.random() < 0.05 else value for value in few["pending"]]
    few = few.with_columns(pending=pl.Series(holes, dtype=pl.Int64)).sample(fraction=0.9, shuffle=True, seed=1)
    features = _features(few)
    assert features == _expected_features(few)
    assert any(values[0] is None for values in features.values()) and any(None not in values for values in features.values())


def test_features_are_int32_and_a_reading_outside_it_is_refused(readings):
    rows = machine_features(readings.lazy(), DRIVE_FEATURES)
    assert [rows.collect_schema()[column] for column in COLUMNS] == [pl.Int32] * 4
    with pytest.raises(pl.exceptions.InvalidOperationError):
        machine_features(readings.with_columns(power_on_hours=pl.lit(2**31)).lazy(), DRIVE_FEATURES).collect()


def test_features_do_not_read_later_readings_or_other_machines(readings):
    few = readings.filter(pl.col("machine") < "m004")
    cut = START + timedelta(days=15)
    changed = (pl.col("machine") != "m001") | (pl.col("time") > cut)
    sensors = pl.when(changed).then(pl.col("pending", "reallocated") + 1000).otherwise(pl.col("pending", "reallocated"))
    before, after = _features(few), _features(few.with_columns(sensors))
    kept = [key for key in before if key[0] == "m001" and key[1] <= cut]
    assert len(kept) == 16
    assert all(before[key] == after[key] for key in kept)
    assert before != after


def test_a_machine_with_fewer_readings_than_the_window_is_never_flagged(trained):
    _, scorer, *_ = trained
    short = pl.DataFrame({"machine": ["new"] * 7, "time": [START + timedelta(days=day) for day in range(7)], "failed": [False] * 7})
    short = short.with_columns(pending=pl.lit(500), reallocated=pl.Series([0, 90, 180, 270, 360, 450, 540]), power_on_hours=pl.lit(100))
    rows = machine_features(short.lazy(), DRIVE_FEATURES)
    assert flagged(scorer, rows, COLUMNS, -1.0).collect().height == 0


def test_a_reading_is_failing_within_the_horizon_and_unknown_where_the_readings_stop_first():
    days = [START + timedelta(days=day) for day in range(6)]
    frame = pl.DataFrame({"machine": ["a"] * 6 + ["b"] * 6, "time": days * 2, "failed": [False] * 4 + [True, False] + [False] * 6})
    labels = label_failures(frame.sample(fraction=1.0, shuffle=True, seed=2).lazy(), timedelta(days=2)).collect().sort("machine", "time")
    assert labels["failing"].to_list() == [False, False, True, True, True, None] + [False, False, False, False, None, None]


def test_the_split_shares_no_machine_and_keeps_every_reading(trained, readings):
    _, _, train, tune, test = trained
    machines = [set(part["machine"]) for part in (train, tune, test)]
    assert [len(part) for part in machines] == [72, 24, 24]
    assert len(set.union(*machines)) == 120
    assert train.height + tune.height + test.height == readings.height


def test_flagged_readings_are_the_ones_xgboost_scores_above_the_threshold(trained):
    booster, scorer, _, _, test = trained
    p = 0.25
    known = test.drop_nulls(COLUMNS)
    probability = booster.predict(xgb.DMatrix(known.select(COLUMNS).to_numpy().astype(np.float32)))
    # nothing sits so close to the threshold that rounding the leaves could move it
    clear = bool(np.abs(probability - p).min() > scorer.ensemble.margin_error_bound())
    assert clear
    expected = known.filter(pl.Series(probability > p))
    kept = flagged(scorer, test.lazy(), COLUMNS, p).collect()
    assert 0 < expected.height < known.height < test.height
    assert kept.select("machine", "time").equals(expected.select("machine", "time"))

    per_machine = flagged_machines(scorer, test.lazy(), COLUMNS, p).collect()
    assert dict(per_machine.select("machine", "readings").iter_rows()) == Counter(expected["machine"])
    highest: dict[str, float] = {}
    for machine, value in zip(known["machine"], probability, strict=True):
        highest[machine] = max(value, highest.get(machine, 0.0))
    assert per_machine["probability"].to_list() == pytest.approx([highest[machine] for machine in per_machine["machine"]], abs=1e-3)
    assert per_machine["probability"].is_sorted(descending=True)
    first = {machine: min(expected.filter(pl.col("machine") == machine)["time"]) for machine in per_machine["machine"]}
    assert dict(per_machine.select("machine", "first").iter_rows()) == first


def test_the_best_threshold_has_the_highest_f1_of_every_cut():
    rng = np.random.default_rng(4)
    score = rng.integers(0, 12, 300)
    failing = rng.random(300) < score / 20
    best = max(f1_score(failing, score > cut) for cut in range(12))
    assert f1_score(failing, score > best_threshold(score, failing)) == best


def test_the_comparison_measures_each_rule_on_the_test_machines(trained):
    _, scorer, _, tune, test = trained
    table = compare(scorer, tune, test, COLUMNS, ["pending", "reallocated", "power_on_hours"])
    assert table["rule"].to_list()[0] == "always normal" and table["rule"].to_list()[-1] == "model"
    known = test.drop_nulls([*COLUMNS, "failing"])
    failing = known["failing"].to_numpy()
    normal, model = table.row(0, named=True), table.row(-1, named=True)
    assert normal["average_precision"] == pytest.approx(failing.mean()) and normal["precision"] is None and normal["recall"] == 0

    probability = scorer.probability(scorer.margin(known.select(COLUMNS).to_numpy()))
    keep = probability > model["threshold"]
    assert model["average_precision"] == pytest.approx(average_precision_score(failing, probability))
    assert model["precision"] == pytest.approx(precision_score(failing, keep))
    assert model["recall"] == pytest.approx(recall_score(failing, keep))
    machines = known["machine"].to_numpy()
    fail = set(machines[failing])
    assert model["failing_flagged"] == len(set(machines[failing & keep])) and model["failing_machines"] == len(fail)
    assert model["healthy_flagged"] == len(set(machines[keep]) - fail) and model["healthy_machines"] == len(set(machines) - fail)
    assert model["average_precision"] > normal["average_precision"]


def test_the_command_prints_the_comparison_and_the_flagged_drives(readings, monkeypatch, capsys):
    monkeypatch.setattr(machine_failures, "load_drive_readings", lambda data_home: readings)
    main([])
    printed = capsys.readouterr().out
    assert "always normal" in printed and "model" in printed and "readings flagged" in printed
