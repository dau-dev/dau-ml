"""The quad-row Higgs selection compiled for the Artix A200T board and run through the design the
planner emits for it in verilator: the model scores on the row-tree-ensemble core as the lane's
first stage, and the design's count equals polars'."""

from shutil import which

import numpy as np
import pytest

from dau_ml.data import train
from dau_ml.encoding import FeatureEncoding
from dau_ml.higgs_row_selection import COLUMNS, M_WBB, M_WWBB, selection_frame, selection_query
from dau_ml.higgs_selection import M_BB
from dau_ml.scorer import row_scorer_from_xgboost

pl = pytest.importorskip("polars")
config = pytest.importorskip("dau_build.config", reason="dau-build not installed")
capture = pytest.importorskip("dau_polars.capture", reason="dau-polars not installed")
compiler = pytest.importorskip("dau_polars.compiler", reason="dau-polars not installed")
inference = pytest.importorskip("dau_polars.inference", reason="dau-polars not installed")
simulated = pytest.importorskip("dau_polars.simulated", reason="dau-polars not installed")
pytest.importorskip("dau.simulated_scan", reason="dau not installed")
pytest.importorskip("dau_sim.integrations.cocotb", reason="dau-sim cocotb integration not installed")


@pytest.mark.skipif(which("verilator") is None, reason="verilator not found")
def test_the_selection_answers_from_its_own_design_on_the_row_tree_ensemble_core(tmp_path) -> None:
    rng = np.random.default_rng(3)
    X = rng.gamma(2.0, 0.6, size=(2400, 28))
    y = (X[:, M_BB] + X[:, M_WBB] + rng.normal(scale=0.5, size=2400) > 2.6).astype(np.int64)
    frame = selection_frame(X, y, FeatureEncoding.fit(X[:2000, [M_WBB, M_WWBB]], bits=16))
    scorer = row_scorer_from_xgboost(train(frame.head(2000).select(COLUMNS).to_numpy(), y[:2000], trees=32, depth=4, seed=1))
    frame = frame.slice(2000)
    query = selection_query(scorer, frame.lazy(), 0.5)
    scan_encoding = inference.infer_encoding(frame, query).encoding
    assert scan_encoding is not None
    compiled = compiler.compile_scan(capture.capture_plan(query), scan_encoding).compiled
    assert compiled is not None and compiled.row_score is not None and compiled.row_score.core == "row-tree-ensemble"

    raw = simulated.simulate_scan(query, frame, scan_encoding, platform=config.resolve_platform("platforms/dau/dpv1"), build_dir=tmp_path)

    golden = query.collect()
    assert 0 < golden["len"].item() < frame.height
    answer = pl.DataFrame(compiler.decoded_answer(compiled, raw))
    assert answer.select(golden.columns).cast(golden.schema).equals(golden)
