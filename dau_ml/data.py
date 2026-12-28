import zipfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlretrieve

import numpy as np
import xgboost as xgb

if TYPE_CHECKING:
    import polars as pl

__all__ = ("DRIVE_STATS_URL", "HIGGS_OPENML_ID", "HIGGS_URL", "load_drive_readings", "load_higgs", "load_higgs_events", "split", "train")

HIGGS_OPENML_ID = 23512
"""OpenML's 98,050-row subset of the UCI HIGGS dataset: 28 float features, binary label."""
HIGGS_URL = "https://archive.ics.uci.edu/static/public/280/higgs.zip"
"""The full UCI HIGGS dataset: 11,000,000 simulated events, the label then 28 float features."""
DRIVE_STATS_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_2013.zip"
"""Backblaze's Drive Stats for 2013: a daily reading of each hard drive in its data center. Free to
use with Backblaze cited as the source; the data itself may not be sold
(https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)."""


def load_higgs(data_home: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Download (once, into ``data_home``) and return ``(X, y)``, dropping rows with missing values."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=HIGGS_OPENML_ID, data_home=data_home, as_frame=False, parser="liac-arff")
    X = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target).astype(np.int64)
    keep = ~np.isnan(X).any(axis=1)
    return X[keep], y[keep]


def load_higgs_events(data_home: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """All 11,000,000 events of UCI HIGGS as ``(X, y)`` in file order (the last 500,000 are the
    dataset's test set). The first call downloads the archive (2.8 GB) into ``data_home``
    (``~/dau_ml_data`` by default), or reads ``HIGGS.csv.gz`` placed there by hand, and keeps the
    events as ``HIGGS.parquet`` for the next."""
    import polars as pl

    home = Path(data_home or Path.home() / "dau_ml_data").expanduser()
    cached = home / "HIGGS.parquet"
    if not cached.exists():
        home.mkdir(parents=True, exist_ok=True)
        csv = home / "HIGGS.csv.gz"
        if not csv.exists():
            archive = home / "higgs.zip"
            urlretrieve(HIGGS_URL, archive)
            with zipfile.ZipFile(archive) as opened:
                opened.extract(csv.name, home)
            archive.unlink()
        # the file prints float32 values, so float32 holds them exactly
        schema = {"label": pl.Float32, **{f"x{index}": pl.Float32 for index in range(28)}}
        pl.read_csv(csv, has_header=False, schema=schema).write_parquet(cached)
    events = pl.read_parquet(cached).to_numpy()
    return np.ascontiguousarray(events[:, 1:]), events[:, 0].astype(np.int64)


def load_drive_readings(data_home: str | None = None) -> "pl.DataFrame":
    """The daily readings of Backblaze's hard drives from April to December 2013, sorted by drive
    and day: ``machine`` (the serial number), ``time``, ``failed`` (true on the drive's last day
    before it failed) and four SMART counters, ``reallocated`` sectors (5), ``power_on_hours`` (9),
    ``temperature`` in degrees Celsius (194) and sectors ``pending`` reallocation (197). The first
    call downloads the archive (81 MB) into ``data_home`` (``~/dau_ml_data`` by default), or reads
    ``data_2013.zip`` placed there by hand, and keeps the readings as ``drives_2013.parquet`` for
    the next."""
    import polars as pl

    home = Path(data_home or Path.home() / "dau_ml_data").expanduser()
    cached = home / "drives_2013.parquet"
    if not cached.exists():
        home.mkdir(parents=True, exist_ok=True)
        archive = home / "data_2013.zip"
        if not archive.exists():
            urlretrieve(DRIVE_STATS_URL, archive)
        smart = {"reallocated": 5, "power_on_hours": 9, "temperature": 194, "pending": 197}
        columns = [
            pl.col("serial_number").alias("machine"),
            pl.col("date").str.to_date().alias("time"),
            (pl.col("failure") == "1").alias("failed"),
            *(pl.col(f"smart_{number}_raw").cast(pl.Int64).alias(name) for name, number in smart.items()),
        ]
        with zipfile.ZipFile(archive) as opened:
            days = [name for name in opened.namelist() if name.startswith("2013/") and name.endswith(".csv")]
            readings = pl.concat([pl.read_csv(opened.read(day), infer_schema=False).select(columns) for day in days])
        readings.sort("machine", "time").write_parquet(cached)
    return pl.read_parquet(cached)


def split(n: int, seed: int, fractions: tuple[float, float] = (0.6, 0.2)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffled row indices for train, calibration and test."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(n * fractions[0])
    b = a + int(n * fractions[1])
    return order[:a], order[a:b], order[b:]


def train(X: np.ndarray, y: np.ndarray, trees: int, depth: int, seed: int = 0, nthread: int = 1) -> xgb.Booster:
    params = {"objective": "binary:logistic", "max_depth": depth, "tree_method": "hist", "seed": seed, "nthread": nthread}
    return xgb.train(params, xgb.DMatrix(X.astype(np.float32), label=y), num_boost_round=trees)
