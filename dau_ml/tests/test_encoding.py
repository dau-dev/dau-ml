import numpy as np

from dau_ml.encoding import FeatureEncoding


def test_threshold_disagrees_only_below_it_inside_its_quantum():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 1))
    encoding = FeatureEncoding.fit(X, bits=8)
    t = rng.normal(size=20000)
    q = encoding.encode(X)[:, 0]
    Q = np.array([encoding.encode_threshold(0, v) for v in t])
    differ = (q < Q) != (X[:, 0] < t)
    cell_x = np.floor((X[:, 0] - encoding.offset[0]) / encoding.scale[0])
    cell_t = np.floor((t - encoding.offset[0]) / encoding.scale[0])
    assert differ.any()
    assert np.all(cell_x[differ] == cell_t[differ])
    assert np.all(X[differ, 0] < t[differ])


def test_value_equal_to_threshold_goes_right():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1000, 1))
    encoding = FeatureEncoding.fit(X, bits=12)
    q = encoding.encode(X)[:, 0]
    assert all(q[i] >= encoding.encode_threshold(0, X[i, 0]) for i in range(len(q)))


def test_encode_clips_to_bits():
    encoding = FeatureEncoding.fit(np.array([[0.0], [1.0]]), bits=4)
    assert encoding.encode(np.array([[-5.0], [0.0], [1.0], [5.0]]))[:, 0].tolist() == [0, 0, 15, 15]
    assert encoding.encode_threshold(0, 9.0) == 16
    assert encoding.encode_threshold(0, -9.0) == 0
