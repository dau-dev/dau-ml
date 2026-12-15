import numpy as np
import pytest
from sklearn.datasets import make_classification

from dau_ml.data import split, train
from dau_ml.encoding import FeatureEncoding


@pytest.fixture(scope="session", autouse=True)
def _render_generated_cores():
    """Compose this package's cores and render the generated ones once for
    the session.

    A generated core refuses its source path until rendered. Rendering here
    keeps that refusal strict outside the tests while letting them read the
    sources, as dau-core's suite does for its own palette.
    """
    from dau_core.config import load_config
    from dau_core.registry import loaded_cores

    load_config(["+dau-ml=cores"])
    for definition in loaded_cores().values():
        if definition.generator is not None and definition.source_package == "dau_ml.hdl":
            definition.render()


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
