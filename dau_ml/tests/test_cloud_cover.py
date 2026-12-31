import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from dau_ml import cloud_cover
from dau_ml.cloud_cover import BANDS, CLOUD_CLASSES, Scene, cover_frame, cover_query, host_record, load_scene, train_student
from dau_ml.scorer import from_xgboost
from dau_ml.tree_ensemble import tree_ensemble_margins

pl = pytest.importorskip("polars")


@pytest.fixture(scope="module")
def scene():
    """A tile-shaped scene: ten bands of digital numbers, and a classification that calls the bright pixels cloud."""
    rng = np.random.default_rng(1)
    pixels = rng.integers(1000, 12000, size=(60, 50, len(BANDS)), dtype=np.uint16)
    bright = pixels[:, :, 1].astype(np.int64) + pixels[:, :, 2] + rng.integers(-2000, 2000, size=(60, 50)) > 13000
    return pixels, np.where(bright, 9, 4).astype(np.uint8)


def test_the_frame_is_the_bands_row_by_row_and_the_grid_cell(scene):
    pixels, _ = scene
    frame = cover_frame(pixels, cell=16)
    assert frame.columns == [*BANDS, "cell"]
    assert set(frame.select(BANDS).dtypes) == {pl.UInt16} and frame["cell"].dtype == pl.Int32
    assert np.array_equal(frame.select(BANDS).to_numpy(), pixels.reshape(-1, len(BANDS)))
    # 50 pixels across are four cells, the last two pixels wide
    cells = frame["cell"].to_numpy().reshape(60, 50)
    assert cells[0, 0] == 0 and cells[0, 15] == 0 and cells[0, 16] == 1 and cells[0, 49] == 3
    assert cells[16, 0] == 4 and cells[59, 49] == 15


def test_the_query_counts_the_pixels_at_or_above_the_margin_threshold_per_cell(scene):
    pixels, classes = scene
    scorer = from_xgboost(train_student(pixels[:40], classes[:40], trees=20, depth=4))
    frame = cover_frame(pixels[40:], cell=16)
    answer = cover_query(scorer, frame.lazy(), 0.6).collect().sort("cell")
    keep = scorer.ensemble.margin(frame.select(BANDS).to_numpy()) >= scorer.margin_threshold(0.6, strict=True)
    cells = frame["cell"].to_numpy()[keep]
    assert 0 < keep.sum() < frame.height
    assert answer["cell"].to_list() == np.unique(cells).tolist()
    assert answer["len"].to_list() == np.bincount(cells)[np.unique(cells)].tolist()


def test_the_student_gives_the_classification_of_pixels_it_was_not_trained_on(scene):
    pixels, classes = scene
    scorer = from_xgboost(train_student(pixels[:40], classes[:40], trees=20, depth=4))
    cloud = scorer.ensemble.margin(pixels[40:].reshape(-1, len(BANDS))) >= scorer.margin_threshold(0.5, strict=True)
    assert (cloud == np.isin(classes[40:], CLOUD_CLASSES).ravel()).mean() > 0.8


def test_the_host_record_times_the_query_as_written_on_both_polars_engines(scene, monkeypatch):
    pixels, classes = scene
    booster = train_student(pixels[:40], classes[:40], trees=20, depth=4)
    scorer = from_xgboost(booster)
    # the integer form is dau-polars' compiled scorer; this package's own exact margins stand in for it
    monkeypatch.setattr(cloud_cover, "_integer_margins", lambda model, features: scorer.ensemble.margin(features))
    frame = cover_frame(pixels[40:], cell=16).with_columns(pl.Series("cloud", np.isin(classes[40:], CLOUD_CLASSES).ravel(), dtype=pl.Int32))
    record = host_record(frame, scorer, booster, 0.6, repeats=1)
    assert record["golden_check"] and 0 < record["cloudy"] < record["pixels"] and record["agreement"] > 0.8
    assert {"polars", "polars-streaming", "integer", "xgboost"} <= set(record["forms"])
    assert all(record["forms"][name]["exact"] for name in ("polars", "polars-streaming", "integer"))
    assert record["host_best_exact_form"] in record["forms"]


def test_the_command_prints_the_record_and_writes_the_golden(scene, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cloud_cover, "load_scene", lambda acquisition, data_home=None: scene)
    # the integer form is dau-polars' compiled scorer; this package's own golden stands in for it
    monkeypatch.setattr(cloud_cover, "_integer_margins", lambda model, features: np.array(tree_ensemble_margins(model, features.tolist())))
    written = tmp_path / "record.json"

    cloud_cover.main(["--trees", "8", "--repeats", "1", "--check-pixels", "500", "--json", str(written)])

    printed, record = capsys.readouterr().out, json.loads(written.read_text())
    # a line for each form as it is timed, then the record without its golden
    assert printed.endswith(json.dumps({key: value for key, value in record.items() if key != "golden"}, indent=1) + "\n")
    assert all(name in printed for name in record["forms"])
    assert record["golden_check"] and record["golden_checked_pixels"] == 500 and sum(record["golden"]["len"]) == record["cloudy"]


def test_a_scene_loads_from_the_bucket_once_and_then_from_its_files(tmp_path, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    features = pytest.importorskip("PIL.features")
    if not features.check("jpg_2000"):
        pytest.skip("this Pillow has no JPEG 2000 codec")
    rng = np.random.default_rng(2)
    bucket, scene = tmp_path / "bucket", Scene("tiles/a/IMG_DATA/T_1", "L2/tiles/a/IMG_DATA/R20m/T_1_SCL_20m.jp2")
    # one band at each resolution of a 12-pixel tile, as 15-bit samples in the top of 16, and the classification at 20 m
    bands = {
        "B02": rng.integers(0, 1 << 15, size=(12, 12)),
        "B05": rng.integers(0, 1 << 15, size=(6, 6)),
        "B01": rng.integers(0, 1 << 15, size=(2, 2)),
    }
    classes = rng.integers(0, 12, size=(6, 6)).astype(np.uint8)
    files = {f"{scene.bands}_{band}.jp2": (samples << 1).astype(np.uint16) for band, samples in bands.items()} | {scene.classification: classes}
    for path, samples in files.items():
        (bucket / path).parent.mkdir(parents=True, exist_ok=True)
        image.fromarray(samples).save(bucket / path, num_resolutions=1)
    fetched = []

    def fetch(url: str, path: Path) -> None:
        fetched.append(url)
        shutil.copy(bucket / url.removeprefix(cloud_cover.BUCKET + "/"), path)

    monkeypatch.setattr(cloud_cover, "TILE", 12)
    monkeypatch.setattr(cloud_cover, "urlretrieve", fetch)
    pixels, loaded = load_scene(scene, str(tmp_path / "home"), bands=list(bands))
    assert sorted(fetched) == sorted(f"{cloud_cover.BUCKET}/{path}" for path in files)
    assert pixels.shape == (12, 12, 3) and pixels.dtype == np.uint16
    assert np.array_equal(pixels[:, :, 0], bands["B02"])
    assert np.array_equal(pixels[:, :, 1], bands["B05"].repeat(2, axis=0).repeat(2, axis=1))
    assert np.array_equal(pixels[:, :, 2], bands["B01"].repeat(6, axis=0).repeat(6, axis=1))
    assert np.array_equal(loaded, classes.repeat(2, axis=0).repeat(2, axis=1))
    again, _ = load_scene(scene, str(tmp_path / "home"), bands=list(bands))
    assert len(fetched) == len(files) and np.array_equal(again, pixels)
