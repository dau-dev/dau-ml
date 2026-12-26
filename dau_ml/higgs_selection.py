"""The Higgs selection: score every event of UCI HIGGS with a gradient-boosted classifier inside a
polars query, keep the events whose probability of being signal is above a cut, and histogram the
selected events' m_bb (the b-jet pair's invariant mass) with how many of them are signal. On a
simulated sample this is how an analysis reads a selection's efficiency and purity per mass bin.

The booster is trained on the first million events, encoded as 16-bit integers; the query runs
over the other ten million. The model is the query's only expensive part, and its cost on the host
grows with the tree count while a card that walks every tree in parallel scores a row a cycle at
any count it holds.

python -B -m dau_ml.higgs_selection --trees 512 --json higgs-host.json

times the host's forms of the query on all threads: the query as written in polars (its in-memory
and streaming engines), and the exact integer scorer of dau-polars (the engine's host arm),
XGBoost, a TL2cgen-compiled library and, with ``--onnx``, ONNX Runtime, each fused with the filter
and the histogram. The integer scorer's answer is the golden, checked against the query as written
on the first ``--check-events`` events.
"""

import argparse
import json
import os
import tempfile
import time
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xgboost as xgb

from dau_ml.data import load_higgs_events, train
from dau_ml.encoding import FeatureEncoding
from dau_ml.scorer import Scorer, from_xgboost

if TYPE_CHECKING:
    import polars as pl

    from dau_ml.tree_ensemble import TreeEnsembleModel

__all__ = ("FEATURES", "PROBABILITY", "TREES", "higgs_selection", "host_record", "integer_answer", "main", "selection_frame", "selection_query")

FEATURES = [f"f{index}" for index in range(28)]
TRAIN_EVENTS = 1_000_000
M_BB = 25
"""m_bb's column among HIGGS's 28 features: 21 kinematic, then m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb."""
MASS_BINS = 64
BIN_WIDTH = 0.05
"""m_bb bins of 0.05 from 0, the last also holding the events above it."""
PROBABILITY = 0.8
TREES = 512
DEPTH = 6
SEED = 7


def selection_frame(X: np.ndarray, y: np.ndarray, encoding: FeatureEncoding) -> "pl.DataFrame":
    """The events as the query reads them: the 28 features encoded (``f0`` to ``f27``, unsigned 16
    bits), the event's m_bb bin (``m_bb_bin``) and whether it is signal (``signal``)."""
    import polars as pl

    mass_bin = np.clip(np.floor(X[:, M_BB] / BIN_WIDTH), 0, MASS_BINS - 1)
    return (
        pl.DataFrame(encoding.encode(X), schema=FEATURES)
        .cast(pl.UInt16)
        .with_columns(pl.Series("m_bb_bin", mass_bin, dtype=pl.Int32), pl.Series("signal", y, dtype=pl.Int32))
    )


def selection_query(scorer: Scorer, lazy: "pl.LazyFrame", p: float = PROBABILITY) -> "pl.LazyFrame":
    """Per m_bb bin, the events the model scores above ``p`` and how many of them are signal."""
    import polars as pl

    return lazy.filter(scorer.predict(*FEATURES) > p).group_by("m_bb_bin").agg(pl.len(), pl.col("signal").sum())


def higgs_selection(
    trees: int, data_home: str | None = None, depth: int = DEPTH, seed: int = SEED, nthread: int | None = None
) -> tuple["pl.DataFrame", Scorer, xgb.Booster]:
    """The frame of the events after the first :data:`TRAIN_EVENTS`, the scorer of a booster of
    ``trees`` trees of depth ``depth`` trained on those, and the booster. The encoding is fitted
    on the training events, so the booster's splits are the integer model's."""
    X, y = load_higgs_events(data_home)
    encoding = FeatureEncoding.fit(X[:TRAIN_EVENTS], bits=16)
    booster = train(encoding.encode(X[:TRAIN_EVENTS]), y[:TRAIN_EVENTS], trees, depth, seed, nthread or os.cpu_count() or 1)
    return selection_frame(X[TRAIN_EVENTS:], y[TRAIN_EVENTS:], encoding), from_xgboost(booster), booster


def _answer(count: np.ndarray, total: np.ndarray) -> "pl.DataFrame":
    """Per-bin counts and signal sums as the query's answer."""
    import polars as pl

    bins = np.flatnonzero(count)
    return pl.DataFrame({"m_bb_bin": bins.astype(np.int32), "len": count[bins].astype(np.uint32), "signal": np.rint(total[bins]).astype(np.int32)})


def _histogram(keep: np.ndarray, mass_bin: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.bincount(mass_bin[keep], minlength=MASS_BINS), np.bincount(mass_bin[keep], weights=signal[keep], minlength=MASS_BINS)


def _integer_margins(model: "TreeEnsembleModel", features: np.ndarray) -> np.ndarray:
    # dau-polars depends on this package, so its compiled scorer is looked up when called
    return import_module("dau_polars.ensemble").ensemble_margins(model, features)


def integer_answer(scorer: Scorer, frame: "pl.DataFrame", p: float = PROBABILITY) -> "pl.DataFrame":
    """The query's answer, ordered by bin, through dau-polars' compiled integer scorer (the
    engine's host arm, equal to the golden's margins on every row)."""
    keep = _integer_margins(scorer.tree_ensemble, frame.select(FEATURES).to_numpy()) >= scorer.margin_threshold(p, strict=True)
    return _answer(*_histogram(keep, frame["m_bb_bin"].to_numpy(), frame["signal"].to_numpy()))


def _median_ms(run, repeats: int) -> float:
    run()
    seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - started)
    return float(np.median(seconds) * 1e3)


def host_record(
    frame: "pl.DataFrame",
    scorer: Scorer,
    booster: xgb.Booster,
    p: float = PROBABILITY,
    repeats: int = 3,
    onnx: bool = False,
    check_events: int = 200_000,
) -> dict:
    """The host's forms of the query on polars' thread count: the query as written on polars'
    in-memory and streaming engines, and, each fused with the filter and the histogram over the
    features as one row-major array, the integer scorer, XGBoost, TL2cgen when it is installed
    and ONNX Runtime with ``onnx``. Each records its median time and
    whether it gave the integer scorer's answer, which is checked against the query as written
    on the first ``check_events`` events and recorded as the golden."""
    import polars as pl
    from sklearn.metrics import roc_auc_score

    from dau_ml.baselines import compile_tl2cgen, fused, onnx_model, onnxruntime_scorer, tl2cgen_scorer, xgboost_scorer

    threads = pl.thread_pool_size()
    model, threshold = scorer.tree_ensemble, scorer.margin_threshold(p, strict=True)
    features = np.ascontiguousarray(frame.select(FEATURES).to_numpy())
    mass_bin, signal = frame["m_bb_bin"].to_numpy(), frame["signal"].to_numpy()
    floats = features.astype(np.float32)

    def integer() -> tuple[np.ndarray, np.ndarray]:
        return _histogram(_integer_margins(model, features) >= threshold, mass_bin, signal)

    def as_written(streaming: bool) -> tuple[np.ndarray, np.ndarray]:
        answer = selection_query(scorer, frame.lazy(), p).collect(engine="streaming" if streaming else "in-memory")
        bins = answer["m_bb_bin"].to_numpy()
        form_count, form_total = np.zeros(MASS_BINS, dtype=np.int64), np.zeros(MASS_BINS)
        form_count[bins], form_total[bins] = answer["len"].to_numpy(), answer["signal"].to_numpy()
        return form_count, form_total

    count, total = integer()
    head = frame.head(check_events)
    written = selection_query(scorer, head.lazy(), p).collect().sort("m_bb_bin")
    test = slice(-500_000, None)
    record: dict = {
        "events": frame.height,
        "trees": model.shape.trees,
        "card_shape": model.shape.model_dump(),
        "p": p,
        "margin_threshold": threshold,
        "threads": threads,
        "polars": pl.__version__,
        "xgboost": xgb.__version__,
        "auc_test": float(roc_auc_score(signal[test], scorer.probability(_integer_margins(model, features[test])))),
        "kept": int(count.sum()),
        "signal_kept": int(total.sum()),
        "golden": _answer(count, total).to_dict(as_series=False),
        "golden_checked_events": head.height,
        "golden_check": written.equals(integer_answer(scorer, head, p).cast(written.schema)),
        "forms": {},
    }
    scorers = {"xgboost": xgboost_scorer(booster, threads)}
    try:
        scorers["tl2cgen"] = tl2cgen_scorer(compile_tl2cgen(booster, str(Path(tempfile.mkdtemp()) / "higgs.so")), threads)
    except ImportError:
        pass
    if onnx:
        scorers["onnxruntime"] = onnxruntime_scorer(onnx_model(booster, len(FEATURES)), threads)
    forms = {"polars": partial(as_written, False), "polars-streaming": partial(as_written, True), "integer": integer} | {
        name: partial(fused, score, floats, mass_bin, signal, p, MASS_BINS) for name, score in scorers.items()
    }
    for name, form in forms.items():
        form_count, form_total = form()
        record["forms"][name] = {
            "exact": bool(np.array_equal(form_count, count) and np.array_equal(np.rint(form_total), total)),
            "kept": int(form_count.sum()),
            "ms_median": _median_ms(form, repeats),
        }
        print(f"{name:12s} {record['forms'][name]}", flush=True)
    exact = {name: form for name, form in record["forms"].items() if form["exact"]}
    record["host_best_exact_form"] = min(exact, key=lambda name: exact[name]["ms_median"])
    record["host_best_form"] = min(record["forms"], key=lambda name: record["forms"][name]["ms_median"])
    return record


def main(argv: list[str] | None = None) -> None:
    import polars as pl

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-home", default=None)
    parser.add_argument("--trees", type=int, default=TREES)
    parser.add_argument("--p", type=float, default=PROBABILITY)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-events", type=int, default=200_000)
    parser.add_argument("--onnx", action="store_true", help="also time ONNX Runtime (slow at hundreds of trees)")
    parser.add_argument("--json", default=None, help="write the record to this file")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    frame, scorer, booster = higgs_selection(args.trees, args.data_home, nthread=pl.thread_pool_size())
    setup_s = time.perf_counter() - started
    record = {"setup_s": round(setup_s, 1), **host_record(frame, scorer, booster, args.p, args.repeats, args.onnx, args.check_events)}
    print(json.dumps({key: value for key, value in record.items() if key != "golden"}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
