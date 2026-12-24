import json
import math
from dataclasses import dataclass

import numpy as np
import xgboost as xgb

from dau_ml.encoding import FeatureEncoding

__all__ = ("IntegerEnsemble",)


@dataclass(frozen=True)
class IntegerEnsemble:
    """A binary-logistic XGBoost ensemble evaluated on encoded integer features.

    Every comparison is ``q[feature] < threshold`` on integers and every leaf is an integer
    in fixed point with ``frac_bits`` fractional bits, so the margin is an exact integer sum:
    the reference a hardware scorer must match bit for bit. Node arrays are ``(trees, nodes)``
    in XGBoost's node numbering; a leaf points to itself, so ``depth`` steps from the root
    reach every leaf.
    """

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    leaf: np.ndarray
    base: int
    frac_bits: int
    depth: int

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
        return 1.0 / (1.0 + np.exp(-np.asarray(margin, dtype=np.float64) / 2**self.frac_bits))

    def margin_error_bound(self) -> float:
        """Largest margin deviation from leaf rounding: half an LSB per leaf and for the base."""
        return (self.trees + 1) * 2.0 ** -(self.frac_bits + 1)
