"""The Higgs selection compiled for the VU9P board and run through the design the planner emits for
it in verilator: a booster of more than 100 trees scores on the tree-ensemble core, and the design's
histogram equals polars'."""

from shutil import which

import numpy as np
import pytest

from dau_ml.data import train
from dau_ml.encoding import FeatureEncoding
from dau_ml.higgs_selection import M_BB, selection_frame, selection_query
from dau_ml.scorer import from_xgboost

pl = pytest.importorskip("polars")
config = pytest.importorskip("dau_build.config", reason="dau-build not installed")
capture = pytest.importorskip("dau_polars.capture", reason="dau-polars not installed")
compiler = pytest.importorskip("dau_polars.compiler", reason="dau-polars not installed")
inference = pytest.importorskip("dau_polars.inference", reason="dau-polars not installed")
simulated = pytest.importorskip("dau_polars.simulated", reason="dau-polars not installed")
pytest.importorskip("dau.simulated_scan", reason="dau not installed")
pytest.importorskip("dau_sim.integrations.cocotb", reason="dau-sim cocotb integration not installed")


@pytest.mark.skipif(which("verilator") is None, reason="verilator not found")
def test_the_selection_answers_from_its_own_design_on_the_tree_ensemble_core(tmp_path) -> None:
    rng = np.random.default_rng(3)
    X = rng.gamma(2.0, 0.6, size=(2400, 28))
    y = (X[:, M_BB] + X[:, 0] + rng.normal(scale=0.5, size=2400) > 2.6).astype(np.int64)
    encoding = FeatureEncoding.fit(X[:2000], bits=16)
    scorer = from_xgboost(train(encoding.encode(X[:2000]), y[:2000], trees=120, depth=3, seed=1))
    frame = selection_frame(X[2000:], y[2000:], encoding)
    query = selection_query(scorer, frame.lazy(), 0.5)
    scan_encoding = inference.infer_encoding(frame, query).encoding
    assert scan_encoding is not None
    compiled = compiler.compile_scan(capture.capture_plan(query), scan_encoding).compiled
    assert compiled is not None and compiled.score is not None and compiled.score.core == "tree-ensemble"

    raw = simulated.simulate_scan(query, frame, scan_encoding, platform=config.resolve_platform("platforms/dau/dpv3"), build_dir=tmp_path)

    golden = query.collect().sort("m_bb_bin")
    assert 0 < golden["len"].sum() < frame.height
    answer = pl.DataFrame(compiler.decoded_answer(compiled, raw)).sort("m_bb_bin")
    assert answer.select(golden.columns).cast(golden.schema).equals(golden)
