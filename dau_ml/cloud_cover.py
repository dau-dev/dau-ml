"""Cloud cover per grid cell: score every 10 m pixel of a Sentinel-2 tile with a gradient-boosted
classifier inside a polars query, keep the pixels whose probability of being cloud is above a cut,
and count them per cell of a grid over the tile. A tile is 10,980 pixels a side, 120.6 million
rows, and the answer is one count for each of its 64 cells of 13.7 km.

The model reads the ten Level-1C bands s2cloudless reads, as the digital numbers the product
stores, which are 16-bit integers already. It is a student of the scene classification the
Level-2A product of the same acquisition carries: trained on two million pixels of one tile to
give that layer's cloud classes, and run over a tile of another place and season.

python -B -m dau_ml.cloud_cover --json cloud-cover-host.json

times the host's forms of the query on all threads: the query as written in polars (its in-memory
and streaming engines), the exact integer scorer of dau-polars (the engine's host arm) and
XGBoost, each followed by the count per cell. The integer scorer's answer is the golden, checked
against the query as written on the first ``--check-pixels`` pixels.

The band files come from the public Sentinel-2 bucket on Google Cloud (Copernicus Sentinel data,
free to use with attribution) and are decoded with Pillow, which this package does not install.
"""

import argparse
import json
import os
import time
import warnings
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.request import urlretrieve

import numpy as np
import xgboost as xgb

from dau_ml.data import train
from dau_ml.scorer import Scorer, from_xgboost

if TYPE_CHECKING:
    import polars as pl

    from dau_ml.tree_ensemble import TreeEnsembleModel

__all__ = (
    "BANDS",
    "CELL",
    "CLOUD_CLASSES",
    "FRAC_BITS",
    "PROBABILITY",
    "TEST",
    "TRAIN",
    "TREES",
    "Scene",
    "cloud_cover",
    "cover_frame",
    "cover_query",
    "host_record",
    "integer_answer",
    "load_scene",
    "main",
    "train_student",
)

BUCKET = "https://storage.googleapis.com/gcp-public-data-sentinel-2"
BANDS = ["B01", "B02", "B04", "B05", "B08", "B8A", "B09", "B10", "B11", "B12"]
"""The Level-1C bands the model reads, the ten of s2cloudless."""
CLOUD_CLASSES = (8, 9, 10)
"""The scene classification's cloud classes: medium probability, high probability and thin cirrus."""
TILE = 10980
"""Pixels a side of a tile at 10 m."""
CELL = 1373
"""Pixels a side of a grid cell: 8 cells a side of a tile, 64 a tile, the last of each row and
column 4 pixels short."""
TRAIN_PIXELS = 2_000_000
PROBABILITY = 0.5
TREES = 100
DEPTH = 6
FRAC_BITS = 14
"""Fractional bits of the integer leaves. The classes separate well enough for a leaf to pass two
in magnitude, and at 14 a leaf of up to eight fits the 18 bits a tree-ensemble core holds."""
SEED = 7
CHUNK = 1 << 16


class Scene(NamedTuple):
    """One acquisition of a tile, as paths in the bucket: what its Level-1C band files start with,
    and the scene classification of the Level-2A product processed from it."""

    bands: str
    classification: str


TRAIN = Scene(
    "tiles/33/U/UP/S2A_MSIL1C_20250723T100711_N0511_R022_T33UUP_20250723T142051.SAFE"
    "/GRANULE/L1C_T33UUP_A052672_20250723T101701/IMG_DATA/T33UUP_20250723T100711",
    "L2/tiles/33/U/UP/S2A_MSIL2A_20250723T100711_N0511_R022_T33UUP_20250723T155513.SAFE"
    "/GRANULE/L2A_T33UUP_A052672_20250723T101701/IMG_DATA/R20m/T33UUP_20250723T100711_SCL_20m.jp2",
)
"""Tile 33UUP (the Inn, where Bavaria meets Upper Austria) on 2025-07-23, 39% cloud."""
TEST = Scene(
    "tiles/30/S/TG/S2A_MSIL1C_20260107T110701_N0511_R137_T30STG_20260107T144627.SAFE"
    "/GRANULE/L1C_T30STG_A055075_20260107T112011/IMG_DATA/T30STG_20260107T110701",
    "L2/tiles/30/S/TG/S2A_MSIL2A_20260107T110701_N0511_R137_T30STG_20260107T162817.SAFE"
    "/GRANULE/L2A_T30STG_A055075_20260107T112011/IMG_DATA/R20m/T30STG_20260107T110701_SCL_20m.jp2",
)
"""Tile 30STG (Andalusia) on 2026-01-07, 32% cloud."""


def _samples(path: str, home: Path) -> np.ndarray:
    """A file of the bucket as its image's samples at 10 m, each coarser sample repeated over the
    pixels it covers. The file is downloaded once, to the same path under ``home``."""
    Image = import_module("PIL.Image")

    cached = home / path
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{BUCKET}/{path}", cached)
    with warnings.catch_warnings():
        # a tile is 120 megapixels, past the size Pillow warns at
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        samples = np.asarray(Image.open(cached))
    step = TILE // samples.shape[0]
    return samples.repeat(step, axis=0).repeat(step, axis=1)


def load_scene(scene: Scene, data_home: str | None = None, bands: list[str] = BANDS) -> tuple[np.ndarray, np.ndarray]:
    """``scene`` at 10 m as ``(pixels, classes)``: the digital numbers of ``bands``, a
    ``(10980, 10980, len(bands))`` unsigned 16-bit array, and each pixel's scene classification.
    The first call downloads the files (about 0.5 GB for the ten bands) into ``data_home``
    (``~/dau_ml_data`` by default), under ``sentinel2`` at their paths in the bucket."""
    home = Path(data_home or Path.home() / "dau_ml_data").expanduser() / "sentinel2"
    pixels = np.empty((TILE, TILE, len(bands)), dtype=np.uint16)
    for index, band in enumerate(bands):
        # a band's samples are 15 bits, which Pillow scales up to 16
        pixels[:, :, index] = _samples(f"{scene.bands}_{band}.jp2", home) >> 1
    return pixels, _samples(scene.classification, home)


def cover_frame(pixels: np.ndarray, cell: int = CELL) -> "pl.DataFrame":
    """The pixels as the query reads them, row by row of the image: the :data:`BANDS` (unsigned
    16 bits) and the grid cell the pixel is in (``cell``), cells of ``cell`` pixels a side numbered
    along each row of cells in turn."""
    import polars as pl

    height, width, _ = pixels.shape
    cells = (np.arange(height)[:, None] // cell) * -(-width // cell) + np.arange(width) // cell
    return pl.DataFrame(pixels.reshape(-1, len(BANDS)), schema=BANDS).with_columns(pl.Series("cell", cells.ravel(), dtype=pl.Int32))


def cover_query(scorer: Scorer, lazy: "pl.LazyFrame", p: float = PROBABILITY) -> "pl.LazyFrame":
    """Per grid cell, how many pixels the model scores above ``p``. A cell with none has no row."""
    import polars as pl

    return lazy.filter(scorer.predict(*BANDS) > p).group_by("cell").agg(pl.len())


def train_student(
    pixels: np.ndarray, classes: np.ndarray, trees: int = TREES, depth: int = DEPTH, seed: int = SEED, nthread: int | None = None
) -> xgb.Booster:
    """A booster of ``trees`` trees of depth ``depth`` that gives the cloud classes of ``classes``
    from the bands of ``pixels``, trained on :data:`TRAIN_PIXELS` pixels drawn with ``seed``. It
    is trained on the integers the query reads, so its splits are the integer model's."""
    bands = pixels.reshape(-1, pixels.shape[-1])
    rows = np.random.default_rng(seed).choice(len(bands), size=min(TRAIN_PIXELS, len(bands)), replace=False)
    return train(bands[rows], np.isin(classes.ravel()[rows], CLOUD_CLASSES), trees, depth, seed, nthread or os.cpu_count() or 1)


def cloud_cover(
    trees: int = TREES, data_home: str | None = None, depth: int = DEPTH, seed: int = SEED, nthread: int | None = None
) -> tuple["pl.DataFrame", Scorer, xgb.Booster]:
    """The frame of :data:`TEST`'s pixels with whether the scene classification calls each one
    cloud (``cloud``), the scorer of a student trained on :data:`TRAIN`, and the booster."""
    import polars as pl

    booster = train_student(*load_scene(TRAIN, data_home), trees, depth, seed, nthread)
    pixels, classes = load_scene(TEST, data_home)
    frame = cover_frame(pixels).with_columns(pl.Series("cloud", np.isin(classes, CLOUD_CLASSES).ravel(), dtype=pl.Int32))
    return frame, from_xgboost(booster, frac_bits=FRAC_BITS), booster


def _answer(count: np.ndarray) -> "pl.DataFrame":
    """Per-cell counts as the query's answer."""
    import polars as pl

    cells = np.flatnonzero(count)
    return pl.DataFrame({"cell": cells.astype(np.int32), "len": count[cells].astype(np.uint32)})


def _integer_margins(model: "TreeEnsembleModel", features: np.ndarray) -> np.ndarray:
    # dau-polars depends on this package, so its compiled scorer is looked up when called
    return import_module("dau_polars.ensemble").ensemble_margins(model, features)


def integer_answer(scorer: Scorer, frame: "pl.DataFrame", p: float = PROBABILITY) -> "pl.DataFrame":
    """The query's answer, ordered by cell, through dau-polars' compiled integer scorer (the
    engine's host arm, equal to the golden's margins on every row)."""
    keep = _integer_margins(scorer.tree_ensemble, frame.select(BANDS).to_numpy()) >= scorer.margin_threshold(p, strict=True)
    return _answer(np.bincount(frame["cell"].to_numpy()[keep]))


def _median_ms(run, repeats: int) -> float:
    run()
    seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - started)
    return float(np.median(seconds) * 1e3)


def host_record(
    frame: "pl.DataFrame", scorer: Scorer, booster: xgb.Booster, p: float = PROBABILITY, repeats: int = 3, check_pixels: int = 200_000
) -> dict:
    """The host's forms of the query on polars' thread count: the query as written on polars'
    in-memory and streaming engines, and, each followed by the count per cell over the bands as
    one row-major array, the integer scorer and XGBoost. Each records its median time and whether
    it gave the integer scorer's answer, which is checked against the query as written on the
    first ``check_pixels`` pixels and recorded as the golden."""
    import polars as pl

    from dau_ml.baselines import xgboost_scorer

    threads = pl.thread_pool_size()
    model, threshold = scorer.tree_ensemble, scorer.margin_threshold(p, strict=True)
    features = np.ascontiguousarray(frame.select(BANDS).to_numpy())
    cell = frame["cell"].to_numpy()
    cells = int(cell.max()) + 1
    score = xgboost_scorer(booster, threads)

    def integer() -> np.ndarray:
        return np.bincount(cell[_integer_margins(model, features) >= threshold], minlength=cells)

    def xgboost() -> np.ndarray:
        count = np.zeros(cells, dtype=np.int64)
        for start in range(0, len(cell), CHUNK):
            count += np.bincount(cell[start : start + CHUNK][score(features[start : start + CHUNK]) > p], minlength=cells)
        return count

    def as_written(streaming: bool) -> np.ndarray:
        answer = cover_query(scorer, frame.lazy(), p).collect(engine="streaming" if streaming else "in-memory")
        count = np.zeros(cells, dtype=np.int64)
        count[answer["cell"].to_numpy()] = answer["len"].to_numpy()
        return count

    keep = _integer_margins(model, features) >= threshold
    count = np.bincount(cell[keep], minlength=cells)
    head = frame.head(check_pixels)
    written = cover_query(scorer, head.lazy(), p).collect().sort("cell")
    record: dict = {
        "pixels": frame.height,
        "cells": cells,
        "trees": model.shape.trees,
        "card_shape": model.shape.model_dump(),
        "p": p,
        "margin_threshold": threshold,
        "threads": threads,
        "polars": pl.__version__,
        "xgboost": xgb.__version__,
        "agreement": float((keep == frame["cloud"].to_numpy().astype(bool)).mean()),
        "cloudy": int(count.sum()),
        "golden": _answer(count).to_dict(as_series=False),
        "golden_checked_pixels": head.height,
        "golden_check": written.equals(integer_answer(scorer, head, p).cast(written.schema)),
        "forms": {},
    }
    forms = {"polars": partial(as_written, False), "polars-streaming": partial(as_written, True), "integer": integer, "xgboost": xgboost}
    for name, form in forms.items():
        form_count = form()
        record["forms"][name] = {
            "exact": bool(np.array_equal(form_count, count)),
            "cloudy": int(form_count.sum()),
            "ms_median": _median_ms(form, repeats),
        }
        print(f"{name:16s} {record['forms'][name]}", flush=True)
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
    parser.add_argument("--check-pixels", type=int, default=200_000)
    parser.add_argument("--json", default=None, help="write the record to this file")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    frame, scorer, booster = cloud_cover(args.trees, args.data_home, nthread=pl.thread_pool_size())
    setup_s = time.perf_counter() - started
    record = {"setup_s": round(setup_s, 1), **host_record(frame, scorer, booster, args.p, args.repeats, args.check_pixels)}
    print(json.dumps({key: value for key, value in record.items() if key != "golden"}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
