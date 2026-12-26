"""The scorers' polars expression plugins against the integer goldens: the
margins they compute, the rows a probability filter keeps, nulls, the plan
node a compiler reads, the tile shapes that declare the plugin calls and
the error without the compiled library."""

import dataclasses
import json
import operator
import subprocess
import sys
import warnings

import numpy as np
import pytest
from dau_core.tiles import unpickled_plugins
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression

import dau_ml
from dau_ml import native
from dau_ml.calibration import Calibrator
from dau_ml.data import train
from dau_ml.linear_model import LinearScorer, linear_scorer_from_model
from dau_ml.row_tree_ensemble import INT32_MAX, INT32_MIN
from dau_ml.scorer import (
    RowScorer,
    Scorer,
    from_lightgbm,
    from_sklearn,
    from_xgboost,
    row_scorer_from_lightgbm,
    row_scorer_from_sklearn,
    row_scorer_from_xgboost,
    scorer_from_model,
)

pl = pytest.importorskip("polars")


def _lightgbm():
    return pytest.importorskip("lightgbm")


SOURCES = {
    "xgboost": lambda Q, y: from_xgboost(train(Q, y, trees=20, depth=4), feature_bits=12),
    "lightgbm-classifier": lambda Q, y: from_lightgbm(
        _lightgbm().LGBMClassifier(n_estimators=20, num_leaves=12, max_depth=5, verbose=-1).fit(Q, y), feature_bits=12
    ),
    "lightgbm-regressor": lambda Q, y: from_lightgbm(
        _lightgbm().LGBMRegressor(n_estimators=20, num_leaves=12, max_depth=5, verbose=-1).fit(Q, y), feature_bits=12
    ),
    "gradient-boosting-classifier": lambda Q, y: from_sklearn(GradientBoostingClassifier(n_estimators=20, max_depth=3).fit(Q, y), feature_bits=12),
    "gradient-boosting-regressor": lambda Q, y: from_sklearn(GradientBoostingRegressor(n_estimators=20, max_depth=3).fit(Q, y), feature_bits=12),
    "hist-gradient-boosting-classifier": lambda Q, y: from_sklearn(
        HistGradientBoostingClassifier(max_iter=20, max_depth=4).fit(Q, y), feature_bits=12
    ),
    "random-forest": lambda Q, y: from_sklearn(RandomForestClassifier(n_estimators=20, max_depth=5, random_state=0).fit(Q, y), feature_bits=12),
    "extra-trees": lambda Q, y: from_sklearn(ExtraTreesClassifier(n_estimators=20, max_depth=5, random_state=0).fit(Q, y), feature_bits=12),
    "isolation-forest": lambda Q, y: from_sklearn(
        IsolationForest(n_estimators=20, max_samples=64, random_state=0).fit(Q), feature_bits=12, frac_bits=12
    ),
}
ROW_SOURCES = {
    "xgboost": lambda Q, y: row_scorer_from_xgboost(train(Q, y, trees=20, depth=3)),
    "lightgbm": lambda Q, y: row_scorer_from_lightgbm(_lightgbm().LGBMClassifier(n_estimators=20, num_leaves=8, max_depth=3, verbose=-1).fit(Q, y)),
    "gradient-boosting": lambda Q, y: row_scorer_from_sklearn(GradientBoostingClassifier(n_estimators=20, max_depth=3).fit(Q, y)),
    "random-forest": lambda Q, y: row_scorer_from_sklearn(RandomForestClassifier(n_estimators=20, max_depth=4, random_state=0).fit(Q, y)),
    "isolation-forest": lambda Q, y: row_scorer_from_sklearn(IsolationForest(n_estimators=20, max_samples=32, random_state=0).fit(Q), frac_bits=12),
}
ROW_COLUMNS = ["a", "b", "c"]


def _rows(Q: np.ndarray, rng: np.random.Generator, low: int, high: int) -> np.ndarray:
    """``Q`` with random rows over ``[low, high]`` and the range's corners."""
    corners = np.array([[low] * Q.shape[1], [high] * Q.shape[1], [high if f % 2 else low for f in range(Q.shape[1])]])
    return np.vstack([Q, rng.integers(low, high, (500, Q.shape[1]), endpoint=True), corners]).astype(np.int64)


_BUILT: dict = {}


def _scored(kind: str, name: str, data, encoded):
    """A scorer and the same scorer with a calibrator, a frame of rows to
    score and its columns, built once per module. A scorer's rows are the
    test rows, random 12-bit rows and the corners of that range, and a row
    scorer's are three signed columns with random rows up to the int32
    extremes."""
    if (kind, name) not in _BUILT:
        if kind == "scorer":
            _, Q, y, (tr, ca, te), _ = encoded
            scorer = SOURCES[name](Q[tr], y[tr])
            calibrator = Calibrator.fit(scorer.ensemble.margin(Q[ca]), y[ca], scorer.ensemble.frac_bits)
            columns = [f"f{index}" for index in range(Q.shape[1])]
            frame = pl.DataFrame(_rows(Q[te], np.random.default_rng(0), 0, 2**12 - 1), schema=columns)
        else:
            X, y = data
            Q = np.rint(X[:, :3] * 1000).astype(np.int64)
            scorer = ROW_SOURCES[name](Q[:3000], y[:3000])
            calibrator = Calibrator.fit(scorer.margin(Q[3000:4500]), y[3000:4500], scorer.ensemble.frac_bits)
            columns = ROW_COLUMNS
            frame = pl.DataFrame(_rows(Q[4500:], np.random.default_rng(1), INT32_MIN, INT32_MAX), schema=columns).cast(pl.Int32)
        _BUILT[kind, name] = scorer, dataclasses.replace(scorer, calibrator=calibrator), frame, columns
    return _BUILT[kind, name]


@pytest.fixture(params=list(SOURCES))
def scored(request, data, encoded):
    return _scored("scorer", request.param, data, encoded)


@pytest.fixture(params=[("scorer", name) for name in SOURCES] + [("row-scorer", name) for name in ROW_SOURCES], ids="-".join)
def any_scored(request, data, encoded):
    return _scored(*request.param, data, encoded)


def _margin_of(scorer: Scorer | RowScorer, frame: "pl.DataFrame", columns: list[str]) -> np.ndarray:
    """The margins the plugin computes: the same model with an output of
    the margin itself, which a float64 holds exactly."""
    identity = dataclasses.replace(scorer.ensemble, link="identity", frac_bits=0, divisor=1.0)
    return frame.select(dataclasses.replace(scorer, ensemble=identity, calibrator=None).predict(*columns))[columns[0]].to_numpy()


def _plugin_kwargs(built: "pl.Expr | pl.LazyFrame | dict", symbol: str) -> dict:
    """The keyword arguments of the one plugin call of ``symbol`` in the
    serialized plan of ``built``: a query, an expression or a plan already
    read."""
    found = []

    def visit(node):
        if isinstance(node, dict):
            call = node.get("FfiPlugin")
            if isinstance(call, dict) and call.get("symbol") == symbol:
                found.append(call["kwargs"])
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    if not isinstance(built, dict):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the JSON plan format is deprecated upstream
            text = built.serialize(format="json") if isinstance(built, pl.LazyFrame) else built.meta.serialize(format="json")
        built = unpickled_plugins(json.loads(text))
    visit(built)
    (kwargs,) = found
    return kwargs


def _plan(built: "pl.Expr") -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the JSON plan format is deprecated upstream
        return built.meta.serialize(format="json")


def _plain(value) -> bool:
    if isinstance(value, dict):
        return all(isinstance(key, str) and _plain(item) for key, item in value.items())
    if isinstance(value, list):
        return all(_plain(item) for item in value)
    return value is None or type(value) in (bool, int, float, str)


def test_the_plugin_margin_is_the_golden_margin(any_scored):
    scorer, _, frame, columns = any_scored
    rows = frame.to_numpy().astype(np.int64)
    assert _margin_of(scorer, frame, columns).astype(np.int64).tolist() == scorer.ensemble.margin(rows).tolist()


@pytest.mark.parametrize("calibrated", [False, True])
def test_the_plugin_output_is_the_probability_of_the_golden_margin(any_scored, calibrated):
    plain, calibrated_scorer, frame, columns = any_scored
    scorer = calibrated_scorer if calibrated else plain
    out = frame.select(scorer.predict(*columns).alias("p"))["p"]
    assert out.dtype == pl.Float64
    assert np.array_equal(out.to_numpy(), scorer.probability(scorer.ensemble.margin(frame.to_numpy().astype(np.int64))))


def test_the_uncalibrated_probability_is_the_ensembles_link(scored):
    scorer, _, frame, _ = scored
    margin = scorer.ensemble.margin(frame.to_numpy().astype(np.int64))
    assert np.allclose(scorer.probability(margin), scorer.ensemble.probability(margin), rtol=1e-15, atol=0)


def test_the_calibrated_probability_is_the_calibrators(scored):
    _, scorer, frame, _ = scored
    margin = scorer.ensemble.margin(frame.to_numpy().astype(np.int64))
    assert np.allclose(scorer.probability(margin), scorer.calibrator(margin), rtol=1e-15, atol=1e-17)


def _bounds(scorer: Scorer | RowScorer, margin: np.ndarray) -> list[tuple[float, bool]]:
    """``(p, strict)`` pairs whose thresholds fall on margins the rows reach:
    for quantiles of the margins, and of the margins whose probability is
    above the next lower margin's (so the threshold is that margin), the
    margin's own probability with ``>=``, the float just below it with ``>``,
    and the float just above it with both."""
    reached = np.unique(margin)
    rising = reached[scorer.probability(reached - 1) < scorer.probability(reached)]
    levels = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
    bounds = []
    for m in np.unique(np.concatenate([np.quantile(reached, levels, method="nearest"), np.quantile(rising, levels, method="nearest")])):
        p = float(scorer.probability(np.array([m]))[0])
        bounds += [
            (p, False),
            (float(np.nextafter(p, -np.inf)), True),
            (float(np.nextafter(p, np.inf)), True),
            (float(np.nextafter(p, np.inf)), False),
        ]
    return bounds


@pytest.mark.parametrize("calibrated", [False, True])
def test_a_probability_filter_keeps_the_rows_at_or_above_the_margin_threshold(any_scored, calibrated):
    plain, calibrated_scorer, frame, columns = any_scored
    scorer = calibrated_scorer if calibrated else plain
    margin = scorer.ensemble.margin(frame.to_numpy().astype(np.int64))
    indexed = frame.with_row_index()
    at_threshold = 0
    for p, strict in _bounds(scorer, margin):
        threshold = scorer.margin_threshold(p, strict)
        kept = indexed.filter((operator.gt if strict else operator.ge)(scorer.predict(*columns), p))["index"].to_numpy()
        assert np.array_equal(kept, np.flatnonzero(margin >= threshold)), (p, strict, threshold)
        at_threshold += int((margin == threshold).sum())
    # rows sit exactly at some thresholds, so a compare off by one margin would fail above
    assert at_threshold > 0


def test_a_null_feature_gives_a_null(any_scored):
    scorer, _, frame, columns = any_scored
    full = frame.select(scorer.predict(*columns).alias("p"))["p"]
    holed = frame.with_columns(pl.when(pl.int_range(pl.len()) % 7 == 3).then(None).otherwise(pl.col(columns[-1])).alias(columns[-1]))
    out = holed.select(scorer.predict(*columns).alias("p"))["p"]
    null = np.arange(frame.height) % 7 == 3
    assert out.is_null().to_numpy().tolist() == null.tolist()
    assert np.array_equal(out.to_numpy()[~null], full.to_numpy()[~null])


def test_an_empty_frame_gives_an_empty_column(any_scored):
    scorer, _, frame, columns = any_scored
    out = frame.head(0).select(scorer.predict(*columns).alias("p"))["p"]
    assert out.dtype == pl.Float64 and out.len() == 0


def test_any_integer_dtype_scores_the_same(scored):
    scorer, _, frame, columns = scored
    expected = frame.select(scorer.predict(*columns))[columns[0]].to_numpy()
    for dtype in (pl.UInt16, pl.Int16, pl.UInt32, pl.Int32, pl.UInt64, pl.Int128):
        assert np.array_equal(frame.cast(dtype).select(scorer.predict(*columns))[columns[0]].to_numpy(), expected)


def test_a_float_column_is_an_error(scored):
    scorer, _, frame, columns = scored
    with pytest.raises(pl.exceptions.ComputeError, match="reads integer columns"):
        frame.cast(pl.Float64).select(scorer.predict(*columns))


@pytest.mark.parametrize("calibrated", [False, True])
def test_the_plan_names_the_plugin_and_its_model_rebuilds_the_scorer(any_scored, calibrated):
    plain, calibrated_scorer, frame, columns = any_scored
    scorer = calibrated_scorer if calibrated else plain
    kwargs = _plugin_kwargs(frame.lazy().filter(scorer.predict(*columns) > 0.5), "predict_trees")
    assert list(kwargs) == ["model"] and _plain(kwargs)
    rebuilt = scorer_from_model(kwargs["model"])
    assert type(rebuilt) is type(scorer)
    if isinstance(scorer, Scorer):
        assert isinstance(rebuilt, Scorer) and rebuilt.tree_ensemble == scorer.tree_ensemble
    else:
        assert isinstance(rebuilt, RowScorer) and rebuilt.row_tree_ensemble == scorer.row_tree_ensemble
    assert rebuilt.calibrator == scorer.calibrator
    for p in (0.1, 0.5, 0.9):
        assert rebuilt.margin_threshold(p, strict=True) == scorer.margin_threshold(p, strict=True)
    assert frame.select(rebuilt.predict(*columns)).equals(frame.select(scorer.predict(*columns)))


@pytest.fixture(scope="module")
def linear(data):
    X, y = data
    Q = np.clip(np.rint((X[:, :6] + 6) * 4000), 0, 2**16 - 1).astype(np.int64)
    logistic = LinearScorer.from_sklearn(LogisticRegression(max_iter=1000).fit(Q, y))
    score = dataclasses.replace(logistic, logistic=False)
    multiclass = LinearScorer.from_sklearn(LogisticRegression(max_iter=1000).fit(Q, np.digitize(X[:, 0], [-1, 0, 1])))
    centroid = LinearScorer.nearest_centroid(Q[:5])
    similarity = LinearScorer.similarity(np.arange(-3, 3))
    columns = [f"f{index}" for index in range(Q.shape[1])]
    frame = pl.DataFrame(Q, schema=columns)
    return {"logistic": logistic, "score": score, "multiclass": multiclass, "centroid": centroid, "similarity": similarity}, frame, columns


@pytest.mark.parametrize("name", ["score", "multiclass", "centroid", "similarity"])
def test_the_linear_plugin_writes_the_exact_values(linear, name):
    scorers, frame, columns = linear
    scorer = scorers[name]
    if name == "similarity":
        frame = frame.select(pl.all() - scorer.offset)
    out = frame.select(scorer.predict(*columns).alias("v"))["v"]
    assert out.dtype == pl.Int64 and out.to_list() == scorer.values(frame.to_numpy()).tolist()


def test_the_linear_plugin_probability_is_the_scorers(linear):
    scorers, frame, columns = linear
    scorer = scorers["logistic"]
    out = frame.select(scorer.predict(*columns).alias("p"))["p"]
    values = scorer.values(frame.to_numpy())
    assert out.dtype == pl.Float64 and np.array_equal(out.to_numpy(), scorer.probability(values))
    indexed = frame.with_row_index()
    for v in np.quantile(values, [0.1, 0.5, 0.9], method="nearest"):
        p = float(scorer.probability(v)[0])
        for bound, strict in ((p, False), (float(np.nextafter(p, -np.inf)), True)):
            kept = indexed.filter((operator.gt if strict else operator.ge)(scorer.predict(*columns), bound))["index"].to_numpy()
            assert np.array_equal(kept, np.flatnonzero(values >= scorer.score_threshold(bound, strict)))


def test_the_linear_plugin_nulls_empty_frames_and_range(linear):
    scorers, frame, columns = linear
    scorer = scorers["score"]
    holed = frame.with_columns(pl.when(pl.int_range(pl.len()) % 5 == 0).then(None).otherwise(pl.col("f2")).alias("f2"))
    out = holed.select(scorer.predict(*columns).alias("v"))["v"]
    assert out.is_null().to_list() == (np.arange(frame.height) % 5 == 0).tolist()
    assert frame.head(0).select(scorer.predict(*columns).alias("v"))["v"].len() == 0
    with pytest.raises(pl.exceptions.ComputeError, match="does not fit 16 unsigned bits"):
        frame.select(pl.all() - 2**16).select(scorer.predict(*columns))


@pytest.mark.parametrize("name", ["logistic", "score", "multiclass", "centroid", "similarity"])
def test_the_linear_plan_names_the_plugin_and_its_model_rebuilds_the_scorer(linear, name):
    scorers, _, columns = linear
    scorer = scorers[name]
    kwargs = _plugin_kwargs(scorer.predict(*columns), "predict_linear")
    assert list(kwargs) == ["model"] and _plain(kwargs)
    assert linear_scorer_from_model(kwargs["model"]) == scorer


def test_the_scorers_model_is_the_plugin_call(any_scored, linear):
    plain, calibrated, _, columns = any_scored
    for scorer in (plain, calibrated):
        assert _plan(dau_ml.predict_trees(*columns, model=scorer.model)) == _plan(scorer.predict(*columns))
        rebuilt = scorer_from_model(scorer.model)
        assert rebuilt.model == scorer.model and rebuilt.calibrator == scorer.calibrator
        if isinstance(scorer, Scorer):
            assert isinstance(rebuilt, Scorer) and rebuilt.tree_ensemble == scorer.tree_ensemble
        else:
            assert isinstance(rebuilt, RowScorer) and rebuilt.row_tree_ensemble == scorer.row_tree_ensemble
    scorers, _, linear_columns = linear
    for scorer in scorers.values():
        assert _plan(dau_ml.predict_linear(*linear_columns, model=scorer.model)) == _plan(scorer.predict(*linear_columns))
        assert linear_scorer_from_model(scorer.model) == scorer


@pytest.mark.parametrize("function", [dau_ml.predict_trees, dau_ml.predict_linear])
def test_the_public_functions_pass_the_model_through_unchecked(scored, function):
    scorer, _, frame, columns = scored
    model = scorer.model
    assert _plugin_kwargs(dau_ml.predict_trees(*columns, model=model), "predict_trees") == {"model": model}
    assert frame.select(dau_ml.predict_trees(*[pl.col(name) for name in columns], model=model)).equals(frame.select(scorer.predict(*columns)))
    built = function(pl.col("features"), model=2)
    assert _plugin_kwargs(built, function.__name__) == {"model": 2}
    with pytest.raises(pl.exceptions.ComputeError):
        pl.DataFrame({"features": [1, 2]}).select(built)


@pytest.mark.parametrize(("name", "symbol"), [("score", "predict_trees"), ("row-score", "predict_trees"), ("linear-model", "predict_linear")])
def test_the_tiles_declare_the_plugin_call(name, symbol):
    from dau_core.registry import tile

    (shape,) = tile(name).expressions
    assert shape.imports == ("dau_ml",)
    assert _plugin_kwargs(shape.plan_json(("model",)), symbol) == {"model": 2}


def test_without_the_library_the_scorers_say_it_is_not_built(scored, linear, monkeypatch, tmp_path):
    scorer, calibrated, _, columns = scored
    monkeypatch.setattr(native, "_PACKAGE", tmp_path)
    for call in (
        lambda: scorer.predict(*columns),
        lambda: calibrated.probability(np.array([0])),
        lambda: scorer.margin_threshold(0.5, strict=True),
        lambda: linear[0]["score"].predict(*linear[2]),
        lambda: linear[0]["logistic"].probability(0),
    ):
        with pytest.raises(ImportError, match="native library is not built"):
            call()


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param("import dau_ml.native\ndef missing(): raise ImportError('not built')\ndau_ml.native.library = missing\n", id="no-library"),
        pytest.param("import sys\nsys.modules['polars'] = None\n", id="no-polars"),
    ],
)
def test_the_tiles_load_without_the_library_or_polars(setup):
    code = setup + (
        "import dau_ml\n"
        "from dau_core.config import load_config\n"
        "from dau_core.registry import tile\n"
        "load_config(['+dau-ml=cores'])\n"
        "for name in ('score', 'row-score', 'linear-model'):\n"
        "    assert tile(name).expressions[0].imports == ('dau_ml',)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_importing_and_composing_the_package_does_not_load_the_library():
    code = (
        "import sys, dau_ml, dau_ml.scorer, dau_ml.linear_model, dau_ml.golden, dau_ml.tree_ensemble\n"
        "from dau_core.config import load_config\n"
        "load_config(['+dau-ml=cores'])\n"
        "assert 'dau_ml.dau_ml' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
