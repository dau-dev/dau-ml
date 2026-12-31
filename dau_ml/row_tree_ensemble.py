"""Integer tree ensembles over the four int32 fields of a quad row: the model a
row-tree-ensemble core evaluates, its golden and its LOAD image.

The trees are laid out as :mod:`dau_ml.tree_ensemble` lays them out: every
tree is full to ``depth``, node ``n`` has children ``2n+1`` (taken when
``row[feature[n]] < threshold[n]``) and ``2n+2``, nodes are numbered breadth
first, and the walk lands on leaf ``n - (2**depth - 1)``. Here a feature is
one of the row's four fields, and fields, thresholds and leaves are all
signed 32-bit integers, so the core can score the values row stages ahead of
it wrote (a rolling sum, a difference) without an encoding. The margin is the
exact sum of the leaves reached; one outside int32 cannot be written, raises
``ValueError`` and closes the core's batch out with ERR_RANGE.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import ClassVar

from dau_core.models import CheckedModel

__all__ = ("RowTreeEnsembleModel", "RowTreeEnsembleShape", "row_tree_ensemble_rows")

FIELDS = 4
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
_MASK32 = (1 << 32) - 1

QuadRow = tuple[int, int, int, int]


class RowTreeEnsembleShape(CheckedModel):
    """The dimensions a core is built for: its ``TREES`` and ``DEPTH``."""

    trees: int = 32
    depth: int = 4

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        if not 1 <= self.trees <= 256:
            raise ValueError("trees must be in [1, 256]")
        if not 1 <= self.depth <= 8:
            raise ValueError("depth must be in [1, 8]")

    @property
    def nodes(self) -> int:
        """Internal nodes per tree."""
        return (1 << self.depth) - 1

    @property
    def leaves(self) -> int:
        return 1 << self.depth

    @property
    def image_entries(self) -> int:
        """Entries in a LOAD image, its padding included: per tree two per
        node and one per leaf, padded to whole quad rows of four."""
        entries = self.trees * (2 * self.nodes + self.leaves)
        return entries + (-entries % 4)


def _int32(value: int) -> bool:
    return INT32_MIN <= value <= INT32_MAX


class RowTreeEnsembleModel(CheckedModel):
    """A full-tree ensemble at one shape: per tree, ``feature`` (a field,
    0 to 3) and ``threshold`` for each internal node and ``leaf`` for each
    leaf."""

    score_tile: ClassVar[str] = "row-score"
    shape: RowTreeEnsembleShape
    feature: tuple[tuple[int, ...], ...]
    threshold: tuple[tuple[int, ...], ...]
    leaf: tuple[tuple[int, ...], ...]

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        s = self.shape
        for name, table, width in (("feature", self.feature, s.nodes), ("threshold", self.threshold, s.nodes), ("leaf", self.leaf, s.leaves)):
            if len(table) != s.trees or any(len(row) != width for row in table):
                raise ValueError(f"{name} must be {s.trees} trees of {width} entries")
        if any(not 0 <= f < FIELDS for tree in self.feature for f in tree):
            raise ValueError(f"a node names a field outside [0, {FIELDS})")
        if not all(_int32(v) for table in (self.threshold, self.leaf) for tree in table for v in tree):
            raise ValueError("thresholds and leaves are int32")

    @classmethod
    def random(cls, shape: RowTreeEnsembleShape, seed: int = 0) -> RowTreeEnsembleModel:
        """Uniform random fields, thresholds and leaves, the leaves small
        enough that every margin fits int32: a stand-in model for benches."""
        rng = random.Random(seed)
        top = 1 << (31 - (shape.trees - 1).bit_length())
        return cls(
            shape=shape,
            feature=tuple(tuple(rng.randrange(FIELDS) for _ in range(shape.nodes)) for _ in range(shape.trees)),
            threshold=tuple(tuple(rng.randint(INT32_MIN, INT32_MAX) for _ in range(shape.nodes)) for _ in range(shape.trees)),
            leaf=tuple(tuple(rng.randrange(-top, top) for _ in range(shape.leaves)) for _ in range(shape.trees)),
        )

    def lower_score[Field: int](
        self, columns: Sequence[str], integer_fields: Mapping[str, Field], *, free: Sequence[Field], reusable: set[str]
    ) -> tuple[tuple[Field, ...], Field]:
        """Bind model inputs to unscaled fields and choose a margin destination.

        The core reads all inputs before writing the margin. If the row is
        full, it may overwrite an input after its last use.
        """
        low, high = sum(min(tree) for tree in self.leaf), sum(max(tree) for tree in self.leaf)
        if low < INT32_MIN or high > INT32_MAX:
            raise OverflowError(f"the model's margin spans [{low}, {high}], outside the int32 field it is written to")
        for column in columns:
            if column not in integer_fields:
                raise ValueError(f"the core compares {column}'s values, and the scan does not stage it as its own integers in a field")
        fields = tuple(integer_fields[column] for column in columns)
        if free:
            return fields, free[0]
        for column in columns:
            if column in reusable:
                return fields, integer_fields[column]
        raise ValueError("the staged columns fill the quad row and the query reads each of the model's columns again, so the margin needs a field")

    def placed(self, fields: Sequence[int]) -> RowTreeEnsembleModel:
        """Replace model feature indices with the corresponding hardware fields."""
        return self.replace(feature=tuple(tuple(int(fields[feature]) for feature in tree) for tree in self.feature))

    def padded(self, shape: RowTreeEnsembleShape) -> RowTreeEnsembleModel:
        """This model at a shape at least as large in both dimensions, with
        the same margin on every row: deeper levels compare field 0 against 0
        and repeat each leaf below it, and extra trees have zero leaves."""
        s = self.shape
        if shape.trees < s.trees or shape.depth < s.depth:
            raise ValueError(f"a {s} model does not pad to {shape}")
        repeat = 1 << (shape.depth - s.depth)
        extra_nodes = (0,) * (shape.nodes - s.nodes)
        empty = (0,) * shape.nodes
        spare = shape.trees - s.trees
        return RowTreeEnsembleModel(
            shape=shape,
            feature=tuple(tree + extra_nodes for tree in self.feature) + (empty,) * spare,
            threshold=tuple(tree + extra_nodes for tree in self.threshold) + (empty,) * spare,
            leaf=tuple(tuple(v for v in tree for _ in range(repeat)) for tree in self.leaf) + ((0,) * shape.leaves,) * spare,
        )

    def margin(self, row: Sequence[int]) -> int:
        """The exact sum of the leaves ``row`` reaches."""
        if len(row) != FIELDS or not all(_int32(v) for v in row):
            raise ValueError(f"a row is {FIELDS} int32 fields, got {tuple(row)}")
        total = 0
        for t in range(self.shape.trees):
            node = 0
            for _ in range(self.shape.depth):
                node = 2 * node + (1 if row[self.feature[t][node]] < self.threshold[t][node] else 2)
            total += self.leaf[t][node - self.shape.nodes]
        return total

    def image(self) -> tuple[int, ...]:
        """The LOAD image: per tree its nodes breadth first (the field, then
        the threshold) and then its leaves, each an unsigned 32-bit entry in
        two's complement, zero-padded to whole quad rows. Entry ``2i`` is the
        low half of the image's 64-bit word ``i``."""
        entries: list[int] = []
        for t in range(self.shape.trees):
            for f, th in zip(self.feature[t], self.threshold[t], strict=True):
                entries.extend((f, th & _MASK32))
            entries.extend(v & _MASK32 for v in self.leaf[t])
        return (*entries, *(0,) * (self.shape.image_entries - len(entries)))


def row_tree_ensemble_rows(model: RowTreeEnsembleModel, rows: Sequence[Sequence[int]], *, cfg_dst_field: int) -> list[QuadRow]:
    """The golden: every row with its margin written into field
    ``cfg_dst_field`` and the other fields passed through."""
    if not 0 <= cfg_dst_field < FIELDS:
        raise ValueError(f"cfg_dst_field {cfg_dst_field} is not a field")
    out: list[QuadRow] = []
    for row in rows:
        margin = model.margin(row)
        if not _int32(margin):
            raise ValueError(f"the margin {margin} is outside int32")
        fields = list(row)
        fields[cfg_dst_field] = margin
        out.append((fields[0], fields[1], fields[2], fields[3]))
    return out
