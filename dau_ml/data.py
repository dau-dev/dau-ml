import numpy as np
import xgboost as xgb

__all__ = ("HIGGS_OPENML_ID", "load_higgs", "split", "train")

HIGGS_OPENML_ID = 23512
"""OpenML's 98,050-row subset of the UCI HIGGS dataset: 28 float features, binary label."""


def load_higgs(data_home: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Download (once, into ``data_home``) and return ``(X, y)``, dropping rows with missing values."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=HIGGS_OPENML_ID, data_home=data_home, as_frame=False, parser="liac-arff")
    X = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target).astype(np.int64)
    keep = ~np.isnan(X).any(axis=1)
    return X[keep], y[keep]


def split(n: int, seed: int, fractions: tuple[float, float] = (0.6, 0.2)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffled row indices for train, calibration and test."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(n * fractions[0])
    b = a + int(n * fractions[1])
    return order[:a], order[a:b], order[b:]


def train(X: np.ndarray, y: np.ndarray, trees: int, depth: int, seed: int = 0, nthread: int = 1) -> xgb.Booster:
    params = {"objective": "binary:logistic", "max_depth": depth, "tree_method": "hist", "seed": seed, "nthread": nthread}
    return xgb.train(params, xgb.DMatrix(X.astype(np.float32), label=y), num_boost_round=trees)
