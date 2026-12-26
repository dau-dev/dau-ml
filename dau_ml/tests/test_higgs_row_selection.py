import numpy as np
import pytest

from dau_ml import higgs_row_selection
from dau_ml.data import train
from dau_ml.encoding import FeatureEncoding
from dau_ml.higgs_row_selection import COLUMNS, M_WBB, M_WWBB, WINDOW, host_record, selection_frame, selection_query
from dau_ml.higgs_selection import BIN_WIDTH, M_BB, MASS_BINS
from dau_ml.scorer import row_scorer_from_xgboost

pl = pytest.importorskip("polars")


@pytest.fixture(scope="module")
def events():
    """HIGGS-shaped events: 28 positive features and a label that leans on m_bb and m_wbb."""
    rng = np.random.default_rng(1)
    X = rng.gamma(2.0, 0.6, size=(4000, 28))
    y = (X[:, M_BB] + X[:, M_WBB] + rng.normal(scale=0.5, size=4000) > 2.6).astype(np.int64)
    return X, y


def test_the_frame_is_the_mass_bin_two_encoded_masses_and_the_label_as_int32(events):
    X, y = events
    encoding = FeatureEncoding.fit(X[:, [M_WBB, M_WWBB]], bits=16)
    frame = selection_frame(X, y, encoding)
    assert frame.columns == [*COLUMNS, "signal"] and set(frame.dtypes) == {pl.Int32}
    bins = frame["m_bb_bin"].to_numpy()
    assert bins.min() >= 0 and bins.max() == MASS_BINS - 1
    inside = X[:, M_BB] < MASS_BINS * BIN_WIDTH
    assert np.array_equal(bins[inside], np.floor(X[inside, M_BB] / BIN_WIDTH))
    assert np.array_equal(frame.select("m_wbb", "m_wwbb").to_numpy(), encoding.encode(X[:, [M_WBB, M_WWBB]]))
    assert frame["signal"].to_list() == y.tolist()


def test_the_query_counts_the_events_in_the_window_at_or_above_the_margin_threshold(events):
    X, y = events
    encoding = FeatureEncoding.fit(X[:3000, [M_WBB, M_WWBB]], bits=16)
    frame = selection_frame(X, y, encoding)
    scorer = row_scorer_from_xgboost(train(frame.head(3000).select(COLUMNS).to_numpy(), y[:3000], trees=32, depth=4))
    frame = frame.slice(3000)
    answer = selection_query(scorer, frame.lazy(), 0.6).collect()
    bins = frame["m_bb_bin"].to_numpy()
    keep = (bins >= WINDOW[0]) & (bins <= WINDOW[1]) & (scorer.margin(frame.select(COLUMNS).to_numpy()) >= scorer.margin_threshold(0.6, strict=True))
    assert 0 < keep.sum() < ((bins >= WINDOW[0]) & (bins <= WINDOW[1])).sum()
    assert answer.to_dicts() == [{"len": int(keep.sum()), "signal": int(frame["signal"].to_numpy()[keep].sum())}]
    assert scorer.row_tree_ensemble.shape.model_dump(exclude={"type_"}) == {"trees": 32, "depth": 4}


def test_the_host_record_times_the_query_as_written_on_both_polars_engines(events, monkeypatch):
    # the integer form is dau-polars' compiled scorer; this package's own exact margins stand in for it
    monkeypatch.setattr(higgs_row_selection, "_integer_margins", lambda scorer, columns: scorer.margin(columns))
    X, y = events
    frame = selection_frame(X, y, FeatureEncoding.fit(X[:, [M_WBB, M_WWBB]], bits=16))
    booster = train(frame.head(3000).select(COLUMNS).to_numpy(), y[:3000], trees=32, depth=4)
    record = host_record(frame.slice(3000), row_scorer_from_xgboost(booster), booster, 0.6, repeats=1)
    assert record["golden_check"] and 0 < record["kept"] < record["window_events"]
    assert {"polars", "polars-streaming", "integer", "xgboost"} <= set(record["forms"])
    assert all(record["forms"][name]["exact"] for name in ("polars", "polars-streaming", "integer"))
    assert record["host_best_exact_form"] in record["forms"]
