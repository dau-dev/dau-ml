# Why the tree ensembles come baked and memory-backed

The group registers three tree-ensemble cores: `tree-ensemble`, which is
memory-backed, and `tree-ensemble-baked` and `tree-ensemble-baked-d4`, which
are baked. All three evaluate the same model format with the same golden,
`tree_ensemble_margins`. This page explains why there are two variants, why
the memory-backed core is one module with parameters, and why the baked
cores are generated instead of written by hand.

## What changes more often than the hardware

A deployed scoring query changes in two ways. The model is retrained, and the
probability bound in the query's filter moves. Neither changes the shape of
the ensemble: the number of trees, their depth and the number of features
stay the same.

A memory-backed core keeps each node's feature and threshold, and each tree's
leaves, in small memories written by a LOAD batch. A retrained model of the
same shape, or a smaller one padded to it, is a reload. The margin threshold
is the first entry of the same image, because the threshold belongs to the
query, not to the model, so moving the bound is also a reload. None of this
needs a new bitstream.

A baked core renders the model's features, thresholds and leaves into the
SystemVerilog as constants. A new model is a new render and a rebuild. Its
margin threshold is a config port, `cfg_threshold`, so moving the bound still
needs no rebuild.

## What the memories cost

In a memory-backed core every node reads its feature index and threshold
from memory and then selects that feature out of the row before comparing, so
a level of the tree takes three pipeline stages and a multiplexer over all
the features at every node. In a baked core each comparison is against a
constant on a known feature, so a level is one stage and the multiplexer
disappears.

The registered resource points show how much this matters. At depth 6 the
baked core uses about a fifth of the memory-backed core's LUTs, and at depth
4 about a ninth. Depth matters as well: each level costs the same multiplexer
per tree at any depth, so the memory-backed core at depth 4 is about two
thirds the size of the one at depth 6.

The choice between the variants is therefore a choice between rebuilding when
the model changes and paying for that flexibility in logic. A model retrained
on a schedule suits the memory-backed core, and a model fixed for the life
of a design can be baked.

## Why the memory-backed core has parameters

A memory-backed core depends only on the shape of its model:
the number of trees, their depth, the number and width of the features and
the width of the leaves. Those are the module parameters `TREES`, `DEPTH`,
`FEATURES`, `FEATURE_BITS` and `LEAF_BITS` of the checked-in
`dau_ml/hdl/dau_tree_ensemble.sv`, and everything else follows from them in
the module: the per-level node memories, the stage at which the margin is
complete (`3*DEPTH + 1 + $clog2(TREES)`), the depth of the output FIFO, the
widths of the adder tree and the length of the LOAD image. A design builds
the core at the size of its model, so a small model does not pay for a large
core, and a device with room for a larger one can take a larger model, with no
new HDL and no new core name. The module's elaboration guards and the
declared `parameters` reject a shape the core cannot score.

## Why generate the baked cores

For the baked variant the constants are the model itself, so its source
cannot be written once and checked in. `TreeEnsembleCoreGenerator` renders
it from the model, with the memory-backed core's adder tree, threshold
compare and output FIFO, and the bench renders small shapes and checks them
against the same golden.

The cost is that the source does not exist until it is rendered. A
generated core's `source_path()` raises `UnrenderedCoreError` until
`render()` has written it into `dau_ml/hdl/generated/`.

## See also

- [Cores and tiles](../reference/cores-and-tiles.md): the three registered
  cores and their parameters.
- [How to add a core](../how-to/add-a-core.md): including
  rendering a baked tree-ensemble core at another shape.
