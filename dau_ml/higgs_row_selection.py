"""The Higgs selection in a quad row: score the events of UCI HIGGS with a gradient-boosted
classifier over three integer columns, keep the events in the m_bb window around the Higgs mass
whose probability of being signal is above a cut, and count them and how many are signal.

A quad row is four signed 32-bit fields, which is what a row-tree-ensemble core scores, so the
query reads four columns: the event's m_bb bin (``m_bb_bin``), m_wbb and m_wwbb encoded as 16-bit
integers, and whether it is signal (``signal``). The model reads the first three; the window is a
compare on ``m_bb_bin`` and the sum reads ``signal``. A per-bin histogram, as
:mod:`dau_ml.higgs_selection` answers, needs the group table, which reads whole beats of rows and
cannot follow a quad-row scoring core, so this query answers one window.

The booster is trained on the first million events; the query runs over the other ten million.

python -B -m dau_ml.higgs_row_selection --json higgs-row-host.json

times the host's forms of the query on all threads: the query as written in polars (its in-memory
and streaming engines), and the exact integer scorer of dau-polars (the engine's host arm),
XGBoost and, when it is installed, a TL2cgen-compiled library, each scoring only the events in
the window. The integer scorer's answer is the golden, checked against the query as written on
the first ``--check-events`` events.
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
from dau_ml.higgs_selection import BIN_WIDTH, M_BB, MASS_BINS, TRAIN_EVENTS
from dau_ml.scorer import RowScorer, row_scorer_from_xgboost

if TYPE_CHECKING:
    import polars as pl

__all__ = (
    "COLUMNS",
    "PROBABILITY",
    "TREES",
    "WINDOW",
    "higgs_row_selection",
    "host_record",
    "integer_answer",
    "main",
    "selection_frame",
    "selection_query",
)

M_WBB, M_WWBB = 26, 27
"""m_wbb's and m_wwbb's columns among HIGGS's 28 features."""
COLUMNS = ["m_bb_bin", "m_wbb", "m_wwbb"]
"""The columns the model reads, in its feature order."""
WINDOW = (14, 19)
"""The m_bb bins the query keeps, inclusive: m_bb from 0.70 to 1.00, where the signal peaks."""
PROBABILITY = 0.8
TREES = 32
DEPTH = 4
SEED = 7


def selection_frame(X: np.ndarray, y: np.ndarray, encoding: FeatureEncoding) -> "pl.DataFrame":
    """The events as the query reads them, four signed 32-bit columns: the m_bb bin
    (``m_bb_bin``, bins of 0.05 from 0, the last also holding the events above it), m_wbb and
    m_wwbb encoded by ``encoding`` (fitted on those two features) and the label (``signal``)."""
    import polars as pl

    mass_bin = np.clip(np.floor(X[:, M_BB] / BIN_WIDTH), 0, MASS_BINS - 1)
    masses = encoding.encode(X[:, [M_WBB, M_WWBB]])
    return pl.DataFrame(
        {"m_bb_bin": mass_bin, "m_wbb": masses[:, 0], "m_wwbb": masses[:, 1], "signal": y},
        schema={"m_bb_bin": pl.Int32, "m_wbb": pl.Int32, "m_wwbb": pl.Int32, "signal": pl.Int32},
    )


def selection_query(scorer: RowScorer, lazy: "pl.LazyFrame", p: float = PROBABILITY) -> "pl.LazyFrame":
    """The events in :data:`WINDOW` the model scores above ``p``, and how many of them are signal."""
    import polars as pl

    return lazy.filter(pl.col("m_bb_bin").is_between(*WINDOW)).filter(scorer.predict(*COLUMNS) > p).select(pl.len(), pl.col("signal").sum())


def higgs_row_selection(
    trees: int = TREES, data_home: str | None = None, depth: int = DEPTH, seed: int = SEED, nthread: int | None = None
) -> tuple["pl.DataFrame", RowScorer, xgb.Booster]:
    """The frame of the events after the first :data:`~dau_ml.higgs_selection.TRAIN_EVENTS`, the
    row scorer of a booster of ``trees`` trees of depth ``depth`` trained on those events'
    :data:`COLUMNS`, and the booster. The booster is trained on the integers the query reads, so
    its splits are the integer model's."""
    X, y = load_higgs_events(data_home)
    encoding = FeatureEncoding.fit(X[:TRAIN_EVENTS, [M_WBB, M_WWBB]], bits=16)
    frame = selection_frame(X, y, encoding)
    features = frame.select(COLUMNS).to_numpy()
    booster = train(features[:TRAIN_EVENTS], y[:TRAIN_EVENTS], trees, depth, seed, nthread or os.cpu_count() or 1)
    return frame.slice(TRAIN_EVENTS), row_scorer_from_xgboost(booster), booster


def _integer_margins(scorer: RowScorer, columns: np.ndarray) -> np.ndarray:
    # dau-polars depends on this package, so its compiled scorer is looked up when called
    return import_module("dau_polars.ensemble").ensemble_margins(scorer.row_tree_ensemble, columns)


def _inside(frame: "pl.DataFrame") -> np.ndarray:
    mass_bin = frame["m_bb_bin"].to_numpy()
    return (mass_bin >= WINDOW[0]) & (mass_bin <= WINDOW[1])


def integer_answer(scorer: RowScorer, frame: "pl.DataFrame", p: float = PROBABILITY) -> "pl.DataFrame":
    """The query's answer through dau-polars' compiled integer scorer (the engine's host arm,
    equal to the golden's margins on every row)."""
    import polars as pl

    inside = _inside(frame)
    keep = _integer_margins(scorer, frame.select(COLUMNS).to_numpy()[inside]) >= scorer.margin_threshold(p, strict=True)
    return pl.DataFrame({"len": [int(keep.sum())], "signal": [int(frame["signal"].to_numpy()[inside][keep].sum())]})


def _median_ms(run, repeats: int) -> float:
    run()
    seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - started)
    return float(np.median(seconds) * 1e3)


def host_record(
    frame: "pl.DataFrame", scorer: RowScorer, booster: xgb.Booster, p: float = PROBABILITY, repeats: int = 5, check_events: int = 200_000
) -> dict:
    """The host's forms of the query on polars' thread count: the query as written on polars'
    in-memory and streaming engines, and, each selecting the window and scoring only the events
    in it, the integer scorer, XGBoost and TL2cgen when it is installed.
    Each records its median time and whether it gave the integer scorer's answer, which is
    checked against the query as written on the first ``check_events`` events."""
    import polars as pl
    from sklearn.metrics import roc_auc_score

    from dau_ml.baselines import compile_tl2cgen, tl2cgen_scorer, xgboost_scorer

    threads = pl.thread_pool_size()
    threshold = scorer.margin_threshold(p, strict=True)
    columns = np.ascontiguousarray(frame.select(COLUMNS).to_numpy())
    floats = columns.astype(np.float32)
    mass_bin, signal = frame["m_bb_bin"].to_numpy(), frame["signal"].to_numpy()

    def selected(score) -> tuple[int, int]:
        inside = (mass_bin >= WINDOW[0]) & (mass_bin <= WINDOW[1])
        keep = score(inside)
        return int(keep.sum()), int(signal[inside][keep].sum())

    def integer() -> tuple[int, int]:
        return selected(lambda inside: _integer_margins(scorer, columns[inside]) >= threshold)

    def as_written(streaming: bool) -> tuple[int, int]:
        answer = selection_query(scorer, frame.lazy(), p).collect(engine="streaming" if streaming else "in-memory")
        return int(answer["len"][0]), int(answer["signal"][0] or 0)

    kept, signal_kept = integer()
    head = frame.head(check_events)
    written = selection_query(scorer, head.lazy(), p).collect()
    test = slice(-500_000, None)
    record: dict = {
        "events": frame.height,
        "columns": COLUMNS,
        "window_bins": list(WINDOW),
        "window_events": int(_inside(frame).sum()),
        "trees": scorer.row_tree_ensemble.shape.trees,
        "depth": scorer.row_tree_ensemble.shape.depth,
        "p": p,
        "margin_threshold": threshold,
        "threads": threads,
        "polars": pl.__version__,
        "xgboost": xgb.__version__,
        "auc_test": float(roc_auc_score(signal[test], scorer.probability(_integer_margins(scorer, columns[test])))),
        "kept": kept,
        "signal_kept": signal_kept,
        "golden_checked_events": head.height,
        "golden_check": written.equals(integer_answer(scorer, head, p).cast(written.schema)),
        "forms": {},
    }
    scorers = {"xgboost": xgboost_scorer(booster, threads)}
    try:
        scorers["tl2cgen"] = tl2cgen_scorer(compile_tl2cgen(booster, str(Path(tempfile.mkdtemp()) / "higgs-row.so")), threads)
    except ImportError:
        pass
    forms = {"polars": partial(as_written, False), "polars-streaming": partial(as_written, True), "integer": integer} | {
        name: (lambda score=score: selected(lambda inside: score(floats[inside]) > p)) for name, score in scorers.items()
    }
    for name, form in forms.items():
        form_kept, form_signal = form()
        record["forms"][name] = {
            "exact": (form_kept, form_signal) == (kept, signal_kept),
            "kept": form_kept,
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
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--check-events", type=int, default=200_000)
    parser.add_argument("--json", default=None, help="write the record to this file")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    frame, scorer, booster = higgs_row_selection(args.trees, args.data_home, nthread=pl.thread_pool_size())
    setup_s = time.perf_counter() - started
    record = {"setup_s": round(setup_s, 1), **host_record(frame, scorer, booster, args.p, args.repeats, args.check_events)}
    print(json.dumps(record, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
