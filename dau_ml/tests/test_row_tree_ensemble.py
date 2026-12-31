"""The row tree-ensemble golden against an independent vectorized walk, its
LOAD image layout, and the models and rows it refuses."""

from __future__ import annotations

import numpy as np
import pytest

from dau_ml.row_tree_ensemble import INT32_MAX, INT32_MIN, RowTreeEnsembleModel, RowTreeEnsembleShape, row_tree_ensemble_rows


def test_lower_score_binds_feature_order_and_reuses_only_dead_inputs():
    model = RowTreeEnsembleModel(shape=RowTreeEnsembleShape(trees=1, depth=1), feature=((1,),), threshold=((5,),), leaf=((2, 3),))
    fields, dst = model.lower_score(("b", "a"), {"a": 2, "b": 1}, free=(), reusable={"a"})
    assert fields == (1, 2) and dst == 2
    assert model.placed(fields).margin([0, 1, 6, 0]) == 3
    with pytest.raises(ValueError, match="margin needs a field"):
        model.lower_score(("b", "a"), {"a": 2, "b": 1}, free=(), reusable=set())
    with pytest.raises(ValueError, match="a"):
        model.lower_score(("b", "a"), {"b": 1}, free=(3,), reusable=set())


def _numpy_margins(model: RowTreeEnsembleModel, rows: np.ndarray) -> np.ndarray:
    feature, threshold, leaf = (np.array(t, dtype=np.int64) for t in (model.feature, model.threshold, model.leaf))
    total = np.zeros(len(rows), dtype=np.int64)
    for t in range(model.shape.trees):
        node = np.zeros(len(rows), dtype=np.int64)
        for _ in range(model.shape.depth):
            value = rows[np.arange(len(rows)), feature[t][node]]
            node = 2 * node + np.where(value < threshold[t][node], 1, 2)
        total += leaf[t][node - model.shape.nodes]
    return total


@pytest.mark.parametrize(("trees", "depth"), [(1, 1), (5, 3), (32, 4), (3, 8)])
def test_the_golden_writes_the_margin_into_one_field_and_forwards_the_rest(trees: int, depth: int) -> None:
    model = RowTreeEnsembleModel.random(RowTreeEnsembleShape(trees=trees, depth=depth), seed=trees)
    rng = np.random.default_rng(depth)
    rows = rng.integers(INT32_MIN, INT32_MAX, (200, 4), endpoint=True)
    expected = _numpy_margins(model, rows)
    for dst in range(4):
        out = np.array(row_tree_ensemble_rows(model, rows.tolist(), cfg_dst_field=dst))
        assert (out[:, dst] == expected).all()
        keep = [f for f in range(4) if f != dst]
        assert (out[:, keep] == rows[:, keep]).all()


def test_a_threshold_sends_a_row_equal_to_it_right() -> None:
    shape = RowTreeEnsembleShape(trees=1, depth=1)
    model = RowTreeEnsembleModel(shape=shape, feature=((2,),), threshold=((10,),), leaf=((-1, 1),))
    assert [model.margin((0, 0, v, 0)) for v in (9, 10, INT32_MIN, INT32_MAX)] == [-1, 1, -1, 1]


def test_the_image_lays_trees_out_node_pairs_then_leaves_padded_to_quad_rows() -> None:
    shape = RowTreeEnsembleShape(trees=1, depth=2)
    model = RowTreeEnsembleModel(shape=shape, feature=((0, 1, 3),), threshold=((-1, 2, INT32_MIN),), leaf=((5, -5, INT32_MAX, 0),))
    assert shape.image_entries == 12
    assert model.image() == (0, 0xFFFF_FFFF, 1, 2, 3, 0x8000_0000, 5, 0xFFFF_FFFB, INT32_MAX, 0, 0, 0)
    assert RowTreeEnsembleShape(trees=1, depth=1).image_entries == 4
    assert RowTreeEnsembleShape().image_entries == 32 * (2 * 15 + 16)


def test_a_margin_outside_int32_is_refused_not_wrapped() -> None:
    shape = RowTreeEnsembleShape(trees=2, depth=1)
    model = RowTreeEnsembleModel(shape=shape, feature=((0,), (0,)), threshold=((0,), (0,)), leaf=((INT32_MAX, 0), (1, INT32_MIN)))
    assert row_tree_ensemble_rows(model, [(5, 1, 2, 3)], cfg_dst_field=1) == [(5, INT32_MIN, 2, 3)]
    with pytest.raises(ValueError, match="outside int32"):
        row_tree_ensemble_rows(model, [(5, 0, 0, 0), (-5, 0, 0, 0)], cfg_dst_field=0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"trees": 0}, "trees"),
        ({"trees": 257}, "trees"),
        ({"depth": 0}, "depth"),
        ({"depth": 9}, "depth"),
    ],
)
def test_a_shape_outside_the_rtl_bounds_is_refused(kwargs: dict[str, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RowTreeEnsembleShape(**kwargs)


def test_a_malformed_model_is_refused() -> None:
    shape = RowTreeEnsembleShape(trees=1, depth=1)
    good = {"shape": shape, "feature": ((0,),), "threshold": ((0,),), "leaf": ((0, 0),)}
    for change, match in (
        ({"feature": ((0,), (0,))}, "feature must be 1 trees of 1 entries"),
        ({"leaf": ((0,),)}, "leaf must be"),
        ({"feature": ((4,),)}, "outside"),
        ({"threshold": ((INT32_MAX + 1,),)}, "int32"),
        ({"leaf": ((INT32_MIN - 1, 0),)}, "int32"),
    ):
        with pytest.raises(ValueError, match=match):
            RowTreeEnsembleModel(**{**good, **change})


def test_rows_and_destinations_outside_the_quad_row_are_refused() -> None:
    model = RowTreeEnsembleModel.random(RowTreeEnsembleShape(trees=1, depth=1))
    with pytest.raises(ValueError, match="cfg_dst_field 4"):
        row_tree_ensemble_rows(model, [(0, 0, 0, 0)], cfg_dst_field=4)
    for row in ((0, 0, 0), (0, 0, 0, INT32_MAX + 1)):
        with pytest.raises(ValueError, match="a row is 4 int32 fields"):
            model.margin(row)


def test_a_padded_model_scores_the_same_margin_at_a_larger_shape() -> None:
    model = RowTreeEnsembleModel.random(RowTreeEnsembleShape(trees=3, depth=2), seed=4)
    larger = model.padded(RowTreeEnsembleShape(trees=5, depth=4))
    rows = np.random.default_rng(4).integers(INT32_MIN, INT32_MAX, (300, 4), endpoint=True).tolist()
    assert [larger.margin(row) for row in rows] == [model.margin(row) for row in rows]
    assert larger.padded(larger.shape) == larger
    with pytest.raises(ValueError, match="does not pad"):
        larger.padded(model.shape)
