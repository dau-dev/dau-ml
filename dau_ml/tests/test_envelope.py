import json

import pytest

from dau_ml.envelope import (
    CONIFER,
    TREELUT,
    Card,
    Ensemble,
    baked,
    card_rows_per_s,
    conifer_lut,
    main,
    memory_backed,
    row_bytes,
    screen,
    split_rows_per_s,
)


def test_conifer_fit_reproduces_its_table():
    assert conifer_lut(CONIFER.trees, CONIFER.depth) == pytest.approx(CONIFER.lut, rel=0.1)
    assert conifer_lut(100, 4) == pytest.approx(CONIFER.lut / 5, rel=0.1)


def test_treelut_points_sit_below_conifer():
    for p in TREELUT:
        assert p.lut < conifer_lut(p.trees, p.depth, (p.feature_bits + p.leaf_bits) / 2)


def test_resources_grow_with_shape():
    small, deep, wide = Ensemble(depth=4), Ensemble(depth=6), Ensemble(depth=4, feature_bits=8)
    for engine in (baked, memory_backed):
        assert engine(small).lut < engine(deep).lut
        assert engine(wide).lut < engine(small).lut
        assert engine(small, rows_per_cycle=2).lut == pytest.approx(2 * engine(small).lut, abs=2)
    assert memory_backed(small).lutram > 0 and baked(small).lutram == 0


def test_rate_is_the_slower_of_engine_and_link():
    e = Ensemble(features=28, feature_bits=16)
    assert row_bytes(e) == 64
    card = Card(clock_mhz=150, streamed_gb_s=3.2, resident_gb_s=9.6)
    assert card_rows_per_s(e, card, resident=False) == pytest.approx(50e6)
    assert card_rows_per_s(e, card, resident=True) == pytest.approx(150e6)


def test_split_finishes_together():
    rows, card, host, fixed = 1_000_000, 40e6, 10e6, 1e-3
    rate = split_rows_per_s(rows, card, host, fixed)
    t = rows / rate
    assert (t - fixed) * card + t * host == pytest.approx(rows)
    assert split_rows_per_s(1000, card, host, fixed) == host


def test_screen_stops_when_nothing_fits():
    lines = screen({4: 1e6}, 1 << 20, {"full": 203_000}, [Ensemble()])
    assert lines and not any(x["passes"] for x in lines)
    lines = screen({4: 1e6}, 1 << 20, {"empty": 0}, [Ensemble()])
    assert all(x["passes"] for x in lines if x["engine"] == "baked")


def test_main_reads_bench_json(tmp_path, capsys):
    path = tmp_path / "timing.json"
    path.write_text(json.dumps([{"depth": 4, "timing": [{"fused_rows_per_s": 2e6}, {"fused_rows_per_s": 3e6}]}]))
    main([str(path), "--rows", "1000000"])
    out = capsys.readouterr().out
    assert "depth 4 3.00M" in out
    assert "verdict at 16 feature bits: GO" in out
