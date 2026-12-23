"""The dot-product model, its golden and its LOAD image."""

from __future__ import annotations

import pytest

from dau_ml.dot_product import FEATURES, NO_THRESHOLD, DotOp, DotProductModel, dot_product_outputs


def _model() -> DotProductModel:
    return DotProductModel(weights=((2, -1, 0), (1, 1, 1), (2, -1, 0)), bias=(10, -5, 10))


def test_scores_are_each_vectors_exact_dot_product_plus_its_bias() -> None:
    model = _model()
    assert (model.vectors, model.features) == (3, 3)
    assert model.scores((4, 3, 100)) == (10 + 8 - 3, -5 + 107, 10 + 8 - 3)


def test_score_writes_vector_zero_and_argmax_the_lowest_best_vector() -> None:
    model = _model()
    rows = [(4, 3, 100), (60, 0, 0), (0, 0, 0)]
    assert dot_product_outputs(model, rows, op=DotOp.SCORE) == [15, 130, 10]
    # vectors 0 and 2 tie on every row: the lowest wins
    assert dot_product_outputs(model, rows, op=DotOp.ARGMAX) == [1, 0, 0]


def test_a_row_below_the_threshold_is_dropped() -> None:
    model = _model()
    rows = [(4, 3, 100), (60, 0, 0), (0, 0, 0)]
    assert dot_product_outputs(model, rows, op=DotOp.SCORE, threshold=15) == [15, 130, None]
    # ARGMAX compares the best score: 102, 130, 10
    assert dot_product_outputs(model, rows, op=DotOp.ARGMAX, threshold=103) == [None, 0, None]


def test_only_a_written_score_must_fit_int32() -> None:
    model = DotProductModel(weights=((1 << 16,), (0,)), bias=(0, 0))
    with pytest.raises(ValueError, match="outside int32"):
        model.output((1 << 15,), DotOp.SCORE)
    assert model.output((1 << 15,), DotOp.SCORE, threshold=(1 << 31) + 1) is None
    assert model.output((1 << 15,), DotOp.ARGMAX) == 0
    assert model.output(((1 << 15) - 1,), DotOp.SCORE) == (1 << 31) - (1 << 16)


def test_the_image_is_the_threshold_then_each_lane_bias_and_weights() -> None:
    model = _model()
    image = model.image(4, -7)
    assert len(image) == 2 + 4 * (2 + FEATURES)
    assert image[:2] == (-7 & 0xFFFF_FFFF, 0xFFFF_FFFF)
    lane = 2 + FEATURES
    assert image[2:4] == (10, 0)
    assert image[4:7] == (2, 0xFFFF_FFFF, 0) and set(image[7 : 2 + lane]) == {0}
    assert image[2 + lane : 4 + lane] == (-5 & 0xFFFF_FFFF, 0xFFFF_FFFF)
    # the unused lane: the lowest bias and no weights
    assert image[2 + 3 * lane : 4 + 3 * lane] == (0, 0xFFFF_8000) and set(image[4 + 3 * lane :]) == {0}
    assert model.image(3)[:2] == (0, 0xFFFF_8000) == (NO_THRESHOLD & 0xFFFF_FFFF, (NO_THRESHOLD >> 32) & 0xFFFF_FFFF)


@pytest.mark.parametrize(("lanes", "threshold", "match"), [(2, 0, "3 to 16 lanes, not 2"), (17, 0, "not 17"), (4, 1 << 47, "signed 48-bit")])
def test_an_image_refuses_a_core_too_small_and_a_threshold_too_wide(lanes: int, threshold: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _model().image(lanes, threshold)


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"weights": (), "bias": ()}, "1 to 16 weight vectors"),
        ({"weights": ((0,),) * 17, "bias": (0,) * 17}, "1 to 16 weight vectors"),
        ({"weights": ((0,) * 29,), "bias": (0,)}, "same number of features"),
        ({"weights": ((0, 0), (0,)), "bias": (0, 0)}, "same number of features"),
        ({"weights": ((0,),), "bias": (0, 0)}, "one bias per weight vector"),
        ({"weights": ((1 << 17,),), "bias": (0,)}, "18 signed bits"),
        ({"weights": ((0,),), "bias": (-(1 << 45) - 1,)}, "46 signed bits"),
    ],
)
def test_a_model_refuses_what_the_core_cannot_hold(update, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DotProductModel(**update)


def test_a_row_must_fit_the_model() -> None:
    with pytest.raises(ValueError, match="has 3 features, got 2"):
        _model().scores((1, 2))
    with pytest.raises(ValueError, match="16 unsigned bits"):
        _model().scores((1 << 16, 0, 0))


def test_a_random_model_is_a_function_of_its_seed() -> None:
    assert DotProductModel.random(3, seed=1) == DotProductModel.random(3, seed=1)
    assert DotProductModel.random(3, seed=1) != DotProductModel.random(3, seed=2)
    assert DotProductModel.random(2, features=5).features == 5
