import numpy as np
import pytest
from sklearn.datasets import make_classification

from dau_ml.data import split, train
from dau_ml.encoding import FeatureEncoding


@pytest.fixture(scope="session")
def data():
    X, y = make_classification(n_samples=6000, n_features=12, n_informative=8, random_state=0)
    return X, y


@pytest.fixture(scope="session")
def encoded(data):
    X, y = data
    tr, ca, te = split(len(y), seed=0)
    encoding = FeatureEncoding.fit(X[tr], bits=12)
    Q = encoding.encode(X)
    model = train(Q[tr], y[tr], trees=30, depth=4)
    return encoding, Q, y, (tr, ca, te), model


@pytest.fixture(scope="session")
def rows(encoded):
    _, Q, _, (_, _, te), _ = encoded
    return np.ascontiguousarray(Q[te], dtype=np.float32)
