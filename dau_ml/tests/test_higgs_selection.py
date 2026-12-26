import gzip

import numpy as np
import pytest

from dau_ml import higgs_selection
from dau_ml.data import load_higgs_events, train
from dau_ml.encoding import FeatureEncoding
from dau_ml.higgs_selection import BIN_WIDTH, FEATURES, M_BB, MASS_BINS, host_record, selection_frame, selection_query
from dau_ml.scorer import from_xgboost

pl = pytest.importorskip("polars")


@pytest.fixture(scope="module")
def events():
    """HIGGS-shaped events: 28 positive features, m_bb among them, and a label that leans on it."""
    rng = np.random.default_rng(1)
    X = rng.gamma(2.0, 0.6, size=(4000, 28))
    y = (X[:, M_BB] + X[:, 0] + rng.normal(scale=0.5, size=4000) > 2.6).astype(np.int64)
    return X, y


def test_the_frame_is_the_encoded_features_the_mass_bin_and_the_label(events):
    X, y = events
    frame = selection_frame(X, y, FeatureEncoding.fit(X, bits=16))
    assert frame.columns == [*FEATURES, "m_bb_bin", "signal"]
    assert set(frame.select(FEATURES).dtypes) == {pl.UInt16} and frame["m_bb_bin"].dtype == frame["signal"].dtype == pl.Int32
    bins = frame["m_bb_bin"].to_numpy()
    assert bins.min() >= 0 and bins.max() == MASS_BINS - 1
    inside = X[:, M_BB] < MASS_BINS * BIN_WIDTH
    assert np.array_equal(bins[inside], np.floor(X[inside, M_BB] / BIN_WIDTH))
    assert frame["signal"].to_list() == y.tolist()


def test_the_query_histograms_the_events_at_or_above_the_margin_threshold(events):
    X, y = events
    encoding = FeatureEncoding.fit(X[:3000], bits=16)
    scorer = from_xgboost(train(encoding.encode(X[:3000]), y[:3000], trees=20, depth=4))
    frame = selection_frame(X[3000:], y[3000:], encoding)
    answer = selection_query(scorer, frame.lazy(), 0.6).collect().sort("m_bb_bin")
    keep = scorer.ensemble.margin(frame.select(FEATURES).to_numpy()) >= scorer.margin_threshold(0.6, strict=True)
    bins = frame["m_bb_bin"].to_numpy()[keep]
    assert 0 < keep.sum() < frame.height
    assert answer["m_bb_bin"].to_list() == np.unique(bins).tolist()
    assert answer["len"].to_list() == np.bincount(bins)[np.unique(bins)].tolist()
    assert answer["signal"].to_list() == np.bincount(bins, weights=y[3000:][keep])[np.unique(bins)].astype(int).tolist()


def test_the_host_record_times_the_query_as_written_on_both_polars_engines(events, monkeypatch):
    X, y = events
    encoding = FeatureEncoding.fit(X[:3000], bits=16)
    booster = train(encoding.encode(X[:3000]), y[:3000], trees=20, depth=4)
    scorer = from_xgboost(booster)
    # the integer form is dau-polars' compiled scorer; this package's own exact margins stand in for it
    monkeypatch.setattr(higgs_selection, "_integer_margins", lambda model, features: scorer.ensemble.margin(features))
    record = host_record(selection_frame(X[3000:], y[3000:], encoding), scorer, booster, 0.6, repeats=1)
    assert record["golden_check"] and 0 < record["kept"] < record["events"]
    assert {"polars", "polars-streaming", "integer", "xgboost"} <= set(record["forms"])
    assert all(record["forms"][name]["exact"] for name in ("polars", "polars-streaming", "integer"))
    assert record["host_best_exact_form"] in record["forms"]


def test_the_events_load_from_the_archive_csv_and_then_from_parquet(tmp_path):
    rows = [[1.0, *np.arange(28) / 4], [0.0, *np.arange(28)[::-1] / 8]]
    with gzip.open(tmp_path / "HIGGS.csv.gz", "wt") as csv:
        csv.writelines(",".join(f"{value:.18e}" for value in row) + "\n" for row in rows)
    X, y = load_higgs_events(str(tmp_path))
    assert y.tolist() == [1, 0] and X.shape == (2, 28)
    assert np.array_equal(X, np.array([row[1:] for row in rows], dtype=np.float32))
    (tmp_path / "HIGGS.csv.gz").unlink()
    assert np.array_equal(load_higgs_events(str(tmp_path))[0], X)
