"""Golden agreement, calibration and CPU scoring rates for XGBoost ensembles on Higgs.

python -m dau_ml.bench --data-home ~/work/data --depths 4 6 --threads 1 4

Timing scores encoded test rows drawn with replacement and runs the demo query on them: keep rows
whose probability exceeds the calibrated threshold, group by a uniform random key, count and sum
one raw feature. Every scorer runs alone and in the chunked fused form; the polars rows run the same
query in polars with the fastest fused scorer for that thread count. Polars' own operators use its
thread pool (``POLARS_MAX_THREADS``, all cores by default) whatever the scorer's thread count.
"""

import argparse
import json
import os
import tempfile
import time

import numpy as np
import xgboost as xgb

from dau_ml.baselines import Scorer, compile_tl2cgen, fused, onnx_model, onnxruntime_scorer, polars_query, tl2cgen_scorer, xgboost_scorer
from dau_ml.calibration import Calibrator, brier, reliability
from dau_ml.data import load_higgs, split, train
from dau_ml.encoding import FeatureEncoding
from dau_ml.golden import IntegerEnsemble

__all__ = ("golden_report", "main", "timing_report")


def golden_report(
    X: np.ndarray,
    y: np.ndarray,
    trees: int,
    depth: int,
    seed: int = 0,
    bits: int = 16,
    frac_bits: int = 16,
    p: float = 0.9,
    nthread: int = 1,
) -> tuple[dict, xgb.Booster, IntegerEnsemble, np.ndarray, np.ndarray]:
    """Train on encoded features, compare the integer golden with the float model and
    calibrate. Returns the report, the booster, its golden, and the encoded and raw test rows."""
    tr, ca, te = split(len(y), seed)
    encoding = FeatureEncoding.fit(X[tr], bits)
    Q = encoding.encode(X)
    model = train(Q[tr], y[tr], trees, depth, seed, nthread)
    dtest = xgb.DMatrix(Q[te].astype(np.float32))
    p_ref = model.predict(dtest)
    report: dict = {"trees": trees, "depth": depth, "bits": bits, "rows_test": len(te)}

    ensemble = IntegerEnsemble.from_xgboost(model, frac_bits=frac_bits)
    report["leaf_agreement"] = float(np.mean(ensemble.leaves(Q[te]) == model.predict(dtest, pred_leaf=True)))
    for f in sorted({8, 12, frac_bits}):
        e = IntegerEnsemble.from_xgboost(model, frac_bits=f)
        p_gold = e.probability(e.margin(Q[te]))
        report[f"frac_bits_{f}"] = {
            "max_prob_error": float(np.max(np.abs(p_gold - p_ref))),
            "prob_error_bound": e.margin_error_bound() / 4,
            "decision_agreement_0.5": float(np.mean((p_gold > 0.5) == (p_ref > 0.5))),
        }

    raw = train(X[tr], y[tr], trees, depth, seed, nthread)
    mapped = IntegerEnsemble.from_xgboost(raw, encoding, frac_bits)
    raw_leaves = raw.predict(xgb.DMatrix(X[te].astype(np.float32)), pred_leaf=True)
    raw_p = raw.predict(xgb.DMatrix(X[te].astype(np.float32)))
    report["float_trained_mapped"] = {
        "leaf_agreement": float(np.mean(mapped.leaves(Q[te]) == raw_leaves)),
        "rows_all_trees_agree": float(np.mean((mapped.leaves(Q[te]) == raw_leaves).all(axis=1))),
        "max_prob_error": float(np.max(np.abs(mapped.probability(mapped.margin(Q[te])) - raw_p))),
    }

    margin = ensemble.margin(Q[te])
    calibrator = Calibrator.fit(ensemble.margin(Q[ca]), y[ca], frac_bits)
    p_raw = ensemble.probability(margin)
    p_cal = calibrator(margin)
    threshold = calibrator.margin_threshold(p)
    raw_bins, cal_bins = reliability(y[te], p_raw), reliability(y[te], p_cal)
    report["calibration"] = {
        "brier_raw": brier(y[te], p_raw),
        "brier_calibrated": brier(y[te], p_cal),
        "ece_raw": raw_bins[3],
        "ece_calibrated": cal_bins[3],
        "reliability_calibrated": {
            "count": cal_bins[0].tolist(),
            "predicted": cal_bins[1].round(4).tolist(),
            "observed": cal_bins[2].round(4).tolist(),
        },
        "accuracy_0.5": float(np.mean((p_cal > 0.5) == y[te])),
        "p": p,
        "margin_threshold": threshold,
        "raw_probability_threshold": float(ensemble.probability(np.array([threshold]))[0]),
        "filter_is_one_compare": bool(np.array_equal(p_cal > p, margin >= threshold)),
        "rows_selected": int(np.sum(margin >= threshold)),
        "precision_selected": float(np.mean(y[te][margin >= threshold])),
    }
    return report, model, ensemble, Q[te], X[te]


def _rate(rows: int, repeat: int, fn, *args) -> float:
    fn(*args)
    best = min(_elapsed(fn, *args) for _ in range(repeat))
    return rows / best


def _elapsed(fn, *args) -> float:
    start = time.perf_counter()
    fn(*args)
    return time.perf_counter() - start


def timing_report(
    model: xgb.Booster,
    Xb: np.ndarray,
    kb: np.ndarray,
    vb: np.ndarray,
    threshold: float,
    groups: int,
    threads: list[int],
    repeat: int,
) -> list[dict]:
    """Rows/s for every scorer alone and fused with ``probability > threshold``, a group-by on
    ``kb`` and a count and sum of ``vb``, then the same query in polars with the fastest fused
    scorer, features as one Array column and as separate columns. Best of ``repeat`` warm runs."""
    import polars as pl

    rows = Xb.shape[0]
    workdir = tempfile.mkdtemp(prefix="dau-ml-")
    libs = {
        "tl2cgen": compile_tl2cgen(model, os.path.join(workdir, "plain.so")),
        "tl2cgen-quantize": compile_tl2cgen(model, os.path.join(workdir, "quantize.so"), True),
    }
    onnx = onnx_model(model, Xb.shape[1])
    names = [f"f{i}" for i in range(Xb.shape[1])]
    frame = pl.DataFrame({"features": Xb, "key": kb, "value": vb}).with_columns(pl.col("features").arr.to_struct(names).struct.unnest())
    out = []
    for n in threads:
        scorers: dict[str, Scorer] = {"xgboost": xgboost_scorer(model, n), "onnxruntime": onnxruntime_scorer(onnx, n)}
        scorers.update({name: tl2cgen_scorer(lib, n) for name, lib in libs.items()})
        timed = []
        for name, scorer in scorers.items():
            count, total = fused(scorer, Xb, kb, vb, threshold, groups)
            timed.append(
                {
                    "library": name,
                    "threads": n,
                    "rows_per_s": _rate(rows, repeat, scorer, Xb),
                    "fused_rows_per_s": _rate(rows, repeat, fused, scorer, Xb, kb, vb, threshold, groups),
                    "fused_result": (int(count.sum()), float(total.sum())),
                }
            )
        best = max(timed, key=lambda r: r["fused_rows_per_s"])["library"]
        for layout, features in (("array", "features"), ("columns", names)):
            result = polars_query(scorers[best], frame, features, threshold)
            timed.append(
                {
                    "library": f"polars-{layout}",
                    "scorer": best,
                    "threads": n,
                    "fused_rows_per_s": _rate(rows, repeat, polars_query, scorers[best], frame, features, threshold),
                    "fused_result": (int(result["len"].sum()), float(result["value"].sum())),
                }
            )
        out.extend(timed)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-home", default=None)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--threads", type=int, nargs="+", default=sorted({1, 4, os.cpu_count() or 1}))
    parser.add_argument("--train-threads", type=int, default=2)
    parser.add_argument("--rows", type=int, default=1 << 20)
    parser.add_argument("--groups", type=int, default=1024, help="distinct group keys in the timed query")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p", type=float, default=0.9)
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--json", default=None, help="write the reports to this file")
    args = parser.parse_args(argv)

    X, y = load_higgs(args.data_home)
    reports = []
    for depth in args.depths:
        report, model, ensemble, Q, X_test = golden_report(X, y, args.trees, depth, args.seed, p=args.p, nthread=args.train_threads)
        if not args.no_timing:
            rng = np.random.default_rng(args.seed)
            pick = rng.integers(0, Q.shape[0], args.rows)
            Qb, vb = Q[pick], np.ascontiguousarray(X_test[pick, 0])
            kb = rng.integers(0, args.groups, args.rows)
            keep = ensemble.margin(Qb) >= report["calibration"]["margin_threshold"]
            report["golden_fused_result"] = (int(keep.sum()), float(vb[keep].sum()))
            Xb = np.ascontiguousarray(Qb, dtype=np.float32)
            threshold = report["calibration"]["raw_probability_threshold"]
            report["timing"] = timing_report(model, Xb, kb, vb, threshold, args.groups, args.threads, args.repeat)
        print(json.dumps(report, indent=1))
        reports.append(report)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(reports, f, indent=1)


if __name__ == "__main__":
    main()
