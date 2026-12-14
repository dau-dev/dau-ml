import numpy as np
import pytest
from sklearn.datasets import make_classification

from dau_ml.data import split, train
from dau_ml.encoding import FeatureEncoding
from dau_ml.golden import IntegerEnsemble

tree_ensemble = pytest.importorskip("dau_core.tree_ensemble", reason="the installed dau-core has no tree-ensemble golden")


def _edges(features: int, bits: int) -> np.ndarray:
    """Rows at the ends of the encoded range, where an always-left or
    always-right split would show."""
    top = 2**bits - 1
    return np.array([[0] * features, [top] * features, [top if f % 2 else 0 for f in range(features)]], np.int32)


def _assert_same_margins(ensemble: IntegerEnsemble, rows: np.ndarray, bits: int) -> None:
    model = ensemble.tree_ensemble(rows.shape[1], bits)
    assert model.shape.depth == ensemble.depth
    assert tree_ensemble.tree_ensemble_margins(model, rows.tolist()) == ensemble.margin(rows).tolist()


def test_a_higgs_shaped_model_scores_the_same_on_the_card_golden():
    X, y = make_classification(n_samples=4000, n_features=28, n_informative=20, random_state=1)
    tr, _, te = split(len(y), seed=1)
    encoding = FeatureEncoding.fit(X[tr], bits=16)
    Q = encoding.encode(X)
    ensemble = IntegerEnsemble.from_xgboost(train(Q[tr], y[tr], trees=20, depth=6))
    assert ensemble.base != 0
    _assert_same_margins(ensemble, np.vstack([Q[te][:500], _edges(28, 16)]), 16)


def test_a_trained_model_and_a_float_model_score_the_same(data, encoded):
    X, y = data
    encoding, Q, _, (tr, _, te), model = encoded
    rows = np.vstack([Q[te], _edges(Q.shape[1], 12)])
    _assert_same_margins(IntegerEnsemble.from_xgboost(model), rows, 12)
    # a float model's thresholds map through the encoding, some to its ends
    floats = IntegerEnsemble.from_xgboost(train(X[tr], y[tr], trees=30, depth=4), encoding)
    _assert_same_margins(floats, rows, 12)


def test_a_split_beyond_the_features_given_is_refused(encoded):
    with pytest.raises(ValueError, match="beyond the 3 given"):
        IntegerEnsemble.from_xgboost(encoded[-1]).tree_ensemble(3, 12)


def test_shallow_leaves_and_one_sided_splits_keep_their_margin():
    # node 0 cuts feature 0 at 0 (every row goes right), node 1 is a leaf one
    # level up, node 2 cuts feature 1 at 2**4 (every row goes left), node 3 a
    # real split on feature 2
    nodes = np.arange(7, dtype=np.int32)
    left, right = nodes.copy(), nodes.copy()
    left[[0, 2, 3]], right[[0, 2, 3]] = [1, 3, 5], [2, 4, 6]
    ensemble = IntegerEnsemble(
        feature=np.array([[0, 0, 1, 2, 0, 0, 0]], np.int32),
        threshold=np.array([[0, 0, 16, 7, 0, 0, 0]], np.int64),
        left=left[None],
        right=right[None],
        leaf=np.array([[0, 100, 0, 0, -5, 11, 23]], np.int64),
        base=-3,
        frac_bits=0,
        depth=3,
    )
    rows = np.array([[a, b, c] for a in (0, 15) for b in (0, 15) for c in range(16)], np.int32)
    assert set(ensemble.margin(rows).tolist()) == {8, 20}
    _assert_same_margins(ensemble, rows, 4)
