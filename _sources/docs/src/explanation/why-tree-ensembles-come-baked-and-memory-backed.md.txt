# Why the tree ensembles come baked and memory-backed

The group registers five tree-ensemble cores: `tree-ensemble`,
`tree-ensemble-d4` and `tree-ensemble-t512`, which are memory-backed, and
`tree-ensemble-baked` and `tree-ensemble-baked-d4`, which are baked. All five
evaluate the same model
format with the same golden, `tree_ensemble_margins`, and come from the same
generator. This page explains why there are two variants, and why the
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
per tree at any depth, so the memory-backed depth-4 core is about two thirds
the size of the depth-6 one.

The choice between the variants is therefore a choice between rebuilding when
the model changes and paying for that flexibility in logic. A model retrained
on a schedule suits the memory-backed core, and a model fixed for the life
of a design can be baked.

## Why generate them

Both variants share the pipeline after the comparisons: the adder tree over
the leaves, the threshold compare and the output FIFO. For the baked variant
the constants are the model itself, so its source cannot be written once and
checked in. Generating both from one `TreeEnsembleCoreGenerator` keeps the
shared parts identical, lets a new shape be added with a yaml entry, and lets
the bench render small shapes of both variants and check them against the
same golden.

The cost is that the source does not exist until it is rendered. A
generated core's `source_path()` raises `UnrenderedCoreError` until
`render()` has written it into `dau_ml/hdl/generated/`.

## See also

- [Cores and tiles](../reference/cores-and-tiles.md): the five registered
  shapes and their parameters.
- [How to add a core](../how-to/add-a-core.md): including
  rendering a tree-ensemble core at another shape.
