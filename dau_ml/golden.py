import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import xgboost as xgb

from dau_ml.encoding import FeatureEncoding

if TYPE_CHECKING:
    import lightgbm as lgb

__all__ = ("IntegerEnsemble",)

#: The deepest trees a tree-ensemble core can be built for.
_MAX_DEPTH = 8
#: LightGBM objectives whose prediction is the margin itself.
_LIGHTGBM_IDENTITY = ("regression", "regression_l1", "huber", "fair", "quantile")
#: scikit-learn regression losses whose prediction is the margin itself.
_SKLEARN_IDENTITY = ("squared_error", "absolute_error", "huber", "quantile")


def _lightgbm_nodes(root: dict, scale: float) -> tuple[np.ndarray, ...]:
    """A LightGBM tree's nodes in preorder as ``(feature, threshold, left, right,
    value)`` arrays, ``left`` -1 at a leaf, a split ``x <= t`` as ``q < floor(t) + 1``
    and the leaves times ``scale``."""
    nodes: list[tuple[int, int, int, int, float]] = []

    def visit(node: dict) -> int:
        n = len(nodes)
        if "leaf_value" in node:
            if "leaf_coeff" in node:
                raise ValueError("linear trees are not supported")
            nodes.append((0, 0, -1, -1, node["leaf_value"] * scale))
            return n
        if node["decision_type"] != "<=":
            raise ValueError("categorical splits are not supported")
        if node["missing_type"] == "Zero" and node["default_left"] != (node["threshold"] >= 0):
            raise ValueError("a zero_as_missing split sends zero the other way from its threshold")
        nodes.append((node["split_feature"], math.floor(node["threshold"]) + 1, 0, 0, 0.0))
        left, right = visit(node["left_child"]), visit(node["right_child"])
        nodes[n] = (*nodes[n][:2], left, right, 0.0)
        return n

    visit(root)
    return tuple(np.array(column) for column in zip(*nodes, strict=True))


@dataclass(frozen=True)
class IntegerEnsemble:
    """A tree ensemble evaluated on encoded integer features.

    Every comparison is ``q[feature] < threshold`` on integers and every leaf is an integer
    in fixed point with ``frac_bits`` fractional bits, so the margin is an exact integer sum:
    the reference a hardware scorer must match bit for bit. Node arrays are ``(trees, nodes)``
    in the source library's node numbering; a leaf points to itself, so ``depth`` steps from
    the root reach every leaf. ``link`` maps ``x``, the margin in fixed point over
    ``divisor``, to the model's output: ``"logistic"`` is the sigmoid of ``x`` (a boosted
    classifier's probability), ``"identity"`` is ``x`` (a boosted regressor's prediction, or a
    random forest's probability with ``divisor`` its tree count) and ``"isolation"`` is
    ``-2**-x`` (an isolation forest's anomaly score, with ``divisor`` the tree count times the
    average path length of its sample size).
    """

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    leaf: np.ndarray
    base: int
    frac_bits: int
    depth: int
    link: str = "logistic"
    divisor: float = 1.0

    @classmethod
    def from_xgboost(cls, booster: xgb.Booster, encoding: FeatureEncoding | None = None, frac_bits: int = 16) -> "IntegerEnsemble":
        """Build from a booster.

        With ``encoding=None`` the booster was trained on the encoded integers themselves and a
        threshold ``t`` maps to ``ceil(t)``, which is exact. Otherwise thresholds map through
        ``encoding.encode_threshold``.
        """
        learner = json.loads(booster.save_raw("json"))["learner"]
        objective = learner["objective"]["name"]
        if objective != "binary:logistic":
            raise ValueError(f"only binary:logistic is supported, got {objective}")
        base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
        trees = learner["gradient_booster"]["model"]["trees"]
        nodes = max(len(t["left_children"]) for t in trees)
        shape = (len(trees), nodes)
        feature = np.zeros(shape, np.int32)
        threshold = np.zeros(shape, np.int64)
        left = np.tile(np.arange(nodes, dtype=np.int32), (len(trees), 1))
        right = left.copy()
        leaf = np.zeros(shape, np.int64)
        depth = 0
        for i, tree in enumerate(trees):
            if any(tree["split_type"]):
                raise ValueError("categorical splits are not supported")
            node_depth = {0: 0}
            for n, (lc, rc, f, c) in enumerate(zip(tree["left_children"], tree["right_children"], tree["split_indices"], tree["split_conditions"])):
                if n not in node_depth:
                    continue
                if lc == -1:
                    leaf[i, n] = round(c * 2**frac_bits)
                    depth = max(depth, node_depth[n])
                    continue
                feature[i, n] = f
                threshold[i, n] = math.ceil(c) if encoding is None else encoding.encode_threshold(f, c)
                left[i, n], right[i, n] = lc, rc
                node_depth[lc] = node_depth[rc] = node_depth[n] + 1
        base = round(math.log(base_score / (1 - base_score)) * 2**frac_bits)
        return cls(feature, threshold, left, right, leaf, base, frac_bits, depth)

    @classmethod
    def from_lightgbm(cls, model: "lgb.Booster | Any", frac_bits: int = 16) -> "IntegerEnsemble":
        """Build from a LightGBM booster, or a fitted ``LGBMClassifier`` or ``LGBMRegressor``,
        trained on the encoded integers themselves.

        A split ``x <= t`` maps to ``q < floor(t) + 1``, which is exact on integers. The
        binary objective's sigmoid factor is folded into the leaves. Multiclass models,
        ``boosting="rf"``, linear trees, categorical splits and a ``zero_as_missing`` split
        that sends zero the other way from its threshold raise ``ValueError``.
        """
        dump = getattr(model, "booster_", model).dump_model()
        objective, *params = dump["objective"].split()
        scale = 1.0
        if objective == "binary":
            link = "logistic"
            scale = float(dict(param.split(":") for param in params).get("sigmoid", 1.0))
        elif objective == "cross_entropy":
            link = "logistic"
        elif objective in _LIGHTGBM_IDENTITY:
            link = "identity"
        else:
            raise ValueError(f"only binary, cross_entropy and {', '.join(_LIGHTGBM_IDENTITY)} objectives are supported, got {objective}")
        if dump["average_output"]:
            raise ValueError("boosting='rf' averages its trees; only boosted trees, which add, are supported")
        trees = [_lightgbm_nodes(info["tree_structure"], scale) for info in dump["tree_info"]]
        return cls._from_nodes(trees, 0.0, frac_bits, link, "max_depth (or num_leaves)")

    @classmethod
    def from_sklearn(cls, estimator: Any, frac_bits: int = 16) -> "IntegerEnsemble":
        """Build from a fitted scikit-learn ``GradientBoostingClassifier``,
        ``GradientBoostingRegressor``, ``HistGradientBoostingClassifier``,
        ``HistGradientBoostingRegressor``, ``RandomForestClassifier``, ``ExtraTreesClassifier``
        or ``IsolationForest`` trained on the encoded integers themselves.

        A split ``x <= t`` maps to ``q < floor(t) + 1``, which is exact on integers. A
        classifier must be binary, a boosted one with the log loss; a regressor's loss must have the identity
        link. Categorical splits and an ``init`` estimator other than a constant raise ``ValueError``.
        """
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            GradientBoostingClassifier,
            GradientBoostingRegressor,
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
            IsolationForest,
            RandomForestClassifier,
        )

        if isinstance(estimator, RandomForestClassifier | ExtraTreesClassifier | IsolationForest):
            return cls._from_forest(estimator, frac_bits)
        boosted = (GradientBoostingClassifier, GradientBoostingRegressor)
        histogram = (HistGradientBoostingClassifier, HistGradientBoostingRegressor)
        if not isinstance(estimator, boosted + histogram):
            raise TypeError(f"{type(estimator).__name__} is not a supported model")
        classifier = isinstance(estimator, GradientBoostingClassifier | HistGradientBoostingClassifier)
        if classifier and len(estimator.classes_) != 2:
            raise ValueError(f"only binary classifiers are supported, got {len(estimator.classes_)} classes")
        if classifier and estimator.loss != "log_loss":
            raise ValueError(f"only the log_loss loss is supported for a classifier, got {estimator.loss}")
        if not classifier and estimator.loss not in _SKLEARN_IDENTITY:
            raise ValueError(f"only the {', '.join(_SKLEARN_IDENTITY)} losses are supported for a regressor, got {estimator.loss}")
        trees = []
        if isinstance(estimator, boosted):
            zeros = np.zeros((1, estimator.n_features_in_))
            if isinstance(estimator.init_, DummyClassifier):
                p = float(np.clip(estimator.init_.predict_proba(zeros)[0, 1], np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps))
                base = math.log(p / (1 - p))
            elif isinstance(estimator.init_, DummyRegressor):
                base = float(estimator.init_.predict(zeros)[0])
            elif estimator.init_ == "zero":
                base = 0.0
            else:
                raise ValueError(f"only a constant init estimator is supported, got {type(estimator.init_).__name__}")
            for tree in (stage.tree_ for stage in estimator.estimators_[:, 0]):
                value = tree.value[:, 0, 0] * estimator.learning_rate
                trees.append((tree.feature, np.floor(tree.threshold).astype(np.int64) + 1, tree.children_left, tree.children_right, value))
        else:
            # the fitted trees and the baseline are private: scikit-learn has no public view of them
            base = float(estimator._baseline_prediction[0, 0])
            for (predictor,) in estimator._predictors:
                nodes = predictor.nodes
                if nodes["is_categorical"].any():
                    raise ValueError("categorical splits are not supported")
                left = np.where(nodes["is_leaf"], -1, nodes["left"].astype(np.int64))
                trees.append((nodes["feature_idx"], np.floor(nodes["num_threshold"]).astype(np.int64) + 1, left, nodes["right"], nodes["value"]))
        return cls._from_nodes(trees, base, frac_bits, "logistic" if classifier else "identity", "max_depth")

    @classmethod
    def _from_forest(cls, estimator: Any, frac_bits: int) -> "IntegerEnsemble":
        """Build from a fitted ``RandomForestClassifier`` or ``ExtraTreesClassifier`` (each
        leaf its fraction of the positive class, averaged over the trees) or ``IsolationForest``
        (each leaf its path length, its depth plus the average path length of the samples in it,
        averaged and mapped to the anomaly score)."""
        from sklearn.ensemble import IsolationForest
        from sklearn.ensemble._iforest import _average_path_length  # the library's own c(n)

        trees = []
        if isinstance(estimator, IsolationForest):
            for tree, features in zip(estimator.estimators_, estimator.estimators_features_, strict=True):
                t = tree.tree_
                # a tree trained on a subset of the features indexes into that subset
                feature = np.asarray(features)[t.feature] if len(features) != estimator.n_features_in_ else t.feature
                path = t.compute_node_depths() + _average_path_length(t.n_node_samples) - 1.0
                trees.append((feature, np.floor(t.threshold).astype(np.int64) + 1, t.children_left, t.children_right, path))
            divisor = len(estimator.estimators_) * float(_average_path_length([estimator.max_samples_])[0])
            return cls._from_nodes(trees, 0.0, frac_bits, "isolation", "max_samples (a tree is ceil(log2(max_samples)) deep)", divisor)
        if estimator.n_outputs_ != 1 or len(estimator.classes_) != 2:
            raise ValueError("only binary classifiers are supported")
        for t in (tree.tree_ for tree in estimator.estimators_):
            value = t.value[:, 0, :]
            trees.append((t.feature, np.floor(t.threshold).astype(np.int64) + 1, t.children_left, t.children_right, value[:, 1] / value.sum(axis=1)))
        return cls._from_nodes(trees, 0.0, frac_bits, "identity", "max_depth", len(estimator.estimators_))

    @classmethod
    def _from_nodes(cls, trees: list, base: float, frac_bits: int, link: str, knob: str, divisor: float = 1.0) -> "IntegerEnsemble":
        """Build from trees of node arrays ``(feature, threshold, left, right, value)``, a
        node's children numbered after it and ``left`` negative at a leaf. ``threshold`` is
        already the integer a feature must be below to go left. ``knob`` names the training
        parameter that bounds the depth, for the error on trees too deep for a core."""
        nodes = max(len(tree[0]) for tree in trees)
        shape = (len(trees), nodes)
        feature = np.zeros(shape, np.int32)
        threshold = np.zeros(shape, np.int64)
        left = np.tile(np.arange(nodes, dtype=np.int32), (len(trees), 1))
        right = left.copy()
        leaf = np.zeros(shape, np.int64)
        depth = 0
        for i, (f, t, lc, rc, value) in enumerate(trees):
            split = np.asarray(lc) >= 0
            index, leaves = np.flatnonzero(split), np.flatnonzero(~split)
            node_depth = np.zeros(len(split), np.int64)
            for n in index:
                node_depth[lc[n]] = node_depth[rc[n]] = node_depth[n] + 1
            depth = max(depth, int(node_depth.max()))
            feature[i, index], threshold[i, index] = np.asarray(f)[index], np.asarray(t)[index]
            left[i, index], right[i, index] = np.asarray(lc)[index], np.asarray(rc)[index]
            leaf[i, leaves] = np.round(np.asarray(value, np.float64)[leaves] * 2**frac_bits)
        if depth > _MAX_DEPTH:
            raise ValueError(f"the trees are {depth} deep, and a tree-ensemble core's are at most {_MAX_DEPTH}: train with a smaller {knob}")
        return cls(feature, threshold, left, right, leaf, round(base * 2**frac_bits), frac_bits, depth, link, divisor)

    @property
    def trees(self) -> int:
        return self.feature.shape[0]

    def leaves(self, q: np.ndarray) -> np.ndarray:
        """Leaf node id reached in every tree, shape ``(rows, trees)``."""
        rows = np.arange(q.shape[0])
        out = np.empty((q.shape[0], self.trees), np.int32)
        for t in range(self.trees):
            node = np.zeros(q.shape[0], np.int32)
            for _ in range(self.depth):
                go_left = q[rows, self.feature[t, node]] < self.threshold[t, node]
                node = np.where(go_left, self.left[t, node], self.right[t, node])
            out[:, t] = node
        return out

    def margin(self, q: np.ndarray) -> np.ndarray:
        """Integer margin in fixed point: ``base + sum of leaves``."""
        return self.base + self.leaf[np.arange(self.trees), self.leaves(q)].sum(axis=1)

    def tree_ensemble(self, features: int, feature_bits: int = 16):
        """The same model as a ``dau_ml.tree_ensemble.TreeEnsembleModel``: full
        trees of this ensemble's depth, the base folded into tree 0's leaves, and
        leaves at the fewest bits that hold them, so its margin equals
        :meth:`margin` on every row of ``features`` unsigned ``feature_bits``
        integers.

        A leaf above the deepest level is repeated below a node that compares
        feature 0 against 0, and a split whose threshold every value falls on
        one side of (at most 0, or at least ``2**feature_bits``) takes that side
        on both children, so neither comparison can change the walk."""
        from dau_ml.tree_ensemble import TreeEnsembleModel, TreeEnsembleShape

        depth, feature, threshold, leaf = self._full_trees(features, 0, 1 << feature_bits)
        leaf_bits = max(2, int(max(leaf.max(), -leaf.min() - 1)).bit_length() + 1)
        shape = TreeEnsembleShape(trees=self.trees, depth=depth, features=features, feature_bits=feature_bits, leaf_bits=leaf_bits)
        return TreeEnsembleModel(shape=shape, feature=feature.tolist(), threshold=threshold.tolist(), leaf=leaf.tolist())

    def row_tree_ensemble(self, features: int):
        """The same model as a ``dau_ml.row_tree_ensemble.RowTreeEnsembleModel``
        over the four int32 fields of a quad row: full trees of this ensemble's
        depth, feature ``i`` read from field ``i``, the base folded into tree 0's
        leaves, so its margin equals :meth:`margin` on every row of ``features``
        signed 32-bit integers (at most four). Shallow leaves and one-sided
        splits are laid out as in :meth:`tree_ensemble`, with the int32 range
        bounding the values. A model whose margin can leave int32 is refused:
        the core would close its batch out with a range error."""
        from dau_ml.row_tree_ensemble import FIELDS, INT32_MAX, INT32_MIN, RowTreeEnsembleModel, RowTreeEnsembleShape

        if features > FIELDS:
            raise ValueError(f"a quad row holds {FIELDS} fields, and the ensemble reads {features} features")
        depth, feature, threshold, leaf = self._full_trees(features, INT32_MIN, INT32_MAX + 1)
        low, high = int(leaf.min(axis=1).sum()), int(leaf.max(axis=1).sum())
        if low < INT32_MIN or high > INT32_MAX:
            raise ValueError(f"the margin spans [{low}, {high}], outside int32: score with fewer frac_bits")
        shape = RowTreeEnsembleShape(trees=self.trees, depth=depth)
        return RowTreeEnsembleModel(shape=shape, feature=feature.tolist(), threshold=threshold.tolist(), leaf=leaf.tolist())

    def _full_trees(self, features: int, lowest: int, past: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """``(depth, feature, threshold, leaf)`` of this ensemble as full trees
        over ``features`` features whose values lie in ``[lowest, past)``, the
        base folded into tree 0's leaves."""
        depth = max(self.depth, 1)
        nodes = (1 << depth) - 1
        used = self.feature[self.left != np.arange(self.feature.shape[1])]
        if used.size and used.max() >= features:
            raise ValueError(f"the ensemble splits on feature {used.max()}, beyond the {features} given")
        feature = np.zeros((self.trees, nodes), np.int64)
        threshold = np.zeros((self.trees, nodes), np.int64)
        leaf = np.zeros((self.trees, 1 << depth), np.int64)
        for t in range(self.trees):
            stack = [(0, 0, 0)]  # (full-tree node, level, ensemble node)
            while stack:
                full, level, n = stack.pop()
                if level == depth:
                    leaf[t, full - nodes] = self.leaf[t, n]
                    continue
                left, right, cut = int(self.left[t, n]), int(self.right[t, n]), int(self.threshold[t, n])
                if left == n:
                    left = right = n
                elif cut <= lowest:
                    left = right
                elif cut >= past:
                    right = left
                else:
                    feature[t, full], threshold[t, full] = self.feature[t, n], cut
                stack += [(2 * full + 1, level + 1, left), (2 * full + 2, level + 1, right)]
        leaf[0] += self.base
        return depth, feature, threshold, leaf

    def probability(self, margin: np.ndarray) -> np.ndarray:
        """The model's output for ``margin``: a classifier's probability, a regressor's
        prediction or an isolation forest's anomaly score."""
        x = np.asarray(margin, dtype=np.float64) / 2**self.frac_bits / self.divisor
        if self.link == "identity":
            return x
        if self.link == "isolation":
            return -(2.0**-x)
        return 1.0 / (1.0 + np.exp(-x))

    def margin_error_bound(self) -> float:
        """Largest margin deviation from leaf rounding: half an LSB per leaf and for the base."""
        return (self.trees + 1) * 2.0 ** -(self.frac_bits + 1)
