"""Linear models on integers: quantized from a trained model, the host's
scores equal the golden's on every row, a probability bound is one integer
threshold, and nearest-centroid and similarity are exact."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification
from sklearn.linear_model import LinearRegression, LogisticRegression

from dau_ml.dot_product import DotOp, dot_product_outputs
from dau_ml.encoding import FeatureEncoding
from dau_ml.linear_model import LinearScorer


@pytest.fixture(scope="module")
def data():
    """Float columns, their encoding and the encoded integer columns."""
    X, y = make_classification(n_samples=3000, n_features=10, n_informative=6, n_classes=3, n_clusters_per_class=1, random_state=0)
    encoding = FeatureEncoding.fit(X, bits=16)
    return X, encoding, encoding.encode(X).astype(np.int64), y


@pytest.fixture(scope="module")
def encoded(data):
    _, _, Q, y = data
    return Q, y


def _logistic(data, classes: bool = False):
    X, encoding, _, y = data
    estimator = LogisticRegression(max_iter=2000).fit(X, y if classes else y == 0)
    return estimator, LinearScorer.from_sklearn(estimator, encoding)


def _golden(scorer: LinearScorer, rows: np.ndarray) -> list[int | None]:
    return dot_product_outputs(scorer.dot_product, (rows + scorer.offset).tolist(), op=scorer.op)


def test_a_logistic_model_is_a_score_whose_probability_follows_the_float_model(data) -> None:
    X, _, Q, _ = data
    estimator, scorer = _logistic(data)
    assert scorer.op is DotOp.SCORE and scorer.logistic and scorer.frac_bits > 16
    assert scorer.values(Q).tolist() == _golden(scorer, Q)
    assert np.abs(scorer.probability(scorer.values(Q)) - estimator.predict_proba(X)[:, 1]).max() < 1e-3
    # every written score fits int32, so the core never refuses one
    assert np.abs(scorer.scores(Q)).max() < 1 << 31


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("p", [0.05, 0.5, 0.9])
def test_a_probability_bound_is_one_integer_threshold(data, p: float, strict: bool) -> None:
    Q = data[2]
    _, scorer = _logistic(data)
    probability, scores = scorer.probability(scorer.values(Q)), scorer.values(Q)
    kept = probability > p if strict else probability >= p
    threshold = scorer.score_threshold(p, strict)
    assert np.array_equal(kept, scores >= threshold)
    assert dot_product_outputs(scorer.dot_product, Q.tolist(), op=DotOp.SCORE, threshold=threshold) == [
        int(s) if k else None for s, k in zip(scores, kept, strict=True)
    ]


def test_a_bound_past_every_score_keeps_nothing_or_everything(data) -> None:
    Q = data[2]
    _, scorer = _logistic(data)
    assert not (scorer.values(Q) >= scorer.score_threshold(1.0, True)).any()
    assert (scorer.values(Q) >= scorer.score_threshold(0.0, False)).all()


def test_a_multiclass_model_is_the_argmax_of_its_quantized_scores(data) -> None:
    X, _, Q, _ = data
    estimator, scorer = _logistic(data, classes=True)
    assert scorer.op is DotOp.ARGMAX and not scorer.logistic and scorer.dot_product.vectors == 3
    assert scorer.values(Q).tolist() == _golden(scorer, Q)
    # the encoding and the weights' rounding move only rows on a class boundary
    assert (scorer.values(Q) == estimator.predict(X)).mean() > 0.999


def test_a_regression_trained_on_the_integers_writes_its_score(encoded) -> None:
    Q, y = encoded
    scorer = LinearScorer.from_sklearn(LinearRegression().fit(Q, y.astype(float)))
    assert scorer.op is DotOp.SCORE and not scorer.logistic
    assert scorer.values(Q).tolist() == _golden(scorer, Q)
    with pytest.raises(ValueError, match="only a logistic score"):
        scorer.probability(0)


def test_fixed_point_is_chosen_or_refused() -> None:
    assert LinearScorer.from_coefficients([0.5, -0.25], 1.0, frac_bits=2).dot_product.weights == ((2, -1),)
    with pytest.raises(ValueError, match="at 20 fractional bits"):
        LinearScorer.from_coefficients([1.0], 0.0, frac_bits=20)
    with pytest.raises(ValueError, match="at any fractional bits"):
        LinearScorer.from_coefficients([1e9], 0.0)


def test_nearest_centroid_is_the_exact_nearest_integer_centroid() -> None:
    X, _ = make_blobs(n_samples=2000, n_features=6, centers=5, random_state=1)
    Q = FeatureEncoding.fit(X, bits=16).encode(X).astype(np.int64)
    centers = KMeans(n_clusters=5, n_init=3, random_state=0).fit(Q).cluster_centers_
    scorer = LinearScorer.nearest_centroid(centers)
    c = np.round(centers).astype(np.int64)
    distance = ((Q[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    assert scorer.values(Q).tolist() == np.argmin(distance, axis=1).tolist() == _golden(scorer, Q)


def test_nearest_centroid_takes_the_lowest_of_equal_centroids() -> None:
    scorer = LinearScorer.nearest_centroid([[10, 10], [0, 0], [10, 10]])
    assert scorer.values([[9, 9], [1, 1]]).tolist() == [0, 1]


def test_similarity_is_the_signed_dot_product() -> None:
    rng = np.random.default_rng(3)
    E = rng.integers(-128, 128, (500, 28))
    q = rng.integers(-128, 128, 28)
    scorer = LinearScorer.similarity(q)
    assert scorer.values(E).tolist() == (E @ q).tolist() == _golden(scorer, E)


def test_columns_must_fit_the_model() -> None:
    scorer = LinearScorer.similarity([1, 2], offset=0)
    with pytest.raises(ValueError, match="rows of 2 features"):
        scorer.scores([[1, 2, 3]])
    with pytest.raises(ValueError, match="does not fit 16 unsigned bits"):
        scorer.scores([[-1, 0]])


def test_the_scorer_is_a_polars_expression(data) -> None:
    Q = data[2]
    frame = pl.DataFrame(Q, schema=[f"f{i}" for i in range(Q.shape[1])], orient="row")
    _, logistic = _logistic(data)
    probability = frame.select(logistic.predict(*frame.columns).alias("p"))["p"]
    assert probability.dtype == pl.Float64 and np.allclose(probability.to_numpy(), logistic.probability(logistic.values(Q)))
    _, multiclass = _logistic(data, classes=True)
    classes = frame.select(multiclass.predict(*frame.columns).alias("c"))["c"]
    assert classes.dtype == pl.Int64 and classes.to_list() == multiclass.values(Q).tolist()
