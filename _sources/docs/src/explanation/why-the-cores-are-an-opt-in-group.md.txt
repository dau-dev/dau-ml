# Why the cores are an opt-in group

The cores in this package could sit in dau-core, which contains the shared
palette: filters, maps, aggregators, sorters and the stream infrastructure
every design uses. They live here instead, and they reach the registry only
when something selects the `dau-ml` config group. This page explains why
both choices were made and what they cost.

## Model cores belong with their models

A tree-ensemble core is only useful with a model, and getting a model onto it
takes host code: encoding float columns as
unsigned integers, converting an XGBoost booster into an integer ensemble,
calibrating its margin, building a LOAD image. That code depends on
XGBoost and scikit-learn. In dau-core, those dependencies would be installed
by every user, and a change to how a model is quantized would mean a
dau-core release.

Here, each core sits beside the host-side code that produces its input: the
golden, the model class and the code that builds its LOAD image are in the
same module
(`dau_ml.tree_ensemble`, `dau_ml.dot_product`, `dau_ml.row_tree_ensemble`), and
the CPU scorers it is compared with are in `dau_ml.baselines`. A change to a
model format is made, tested and released in one place.

dau-core makes this possible without a fork. A `CoreDefinition` names the
package its HDL is read from (`source_package: dau_ml.hdl`), its `golden` and
`bench` are import paths, and a `generator` is any `CoreGenerator`, so the
tree-ensemble generator can live here too. The registry treats a core from
this package exactly like one of its own.

## Available is not the same as selected

Installing the package makes the group available: the `hydra.lernaplugins`
entry point puts `dau_ml.config` on the Hydra search path. It does not add
any cores to the registry. That happens when a defaults list or an override
such as `+dau-ml=cores` selects the group.

This keeps a composed registry to what a design asked for. A design that
places `linear-score` selects the group in its defaults list, and a design
that does not place any of these cores never composes them. Installing the
package cannot change the composed registry of an application that does not
use it.

Selection also keeps core names unique. A core name means one definition, and
the registry refuses a name declared by more than one composed group with a
`DuplicateCoreError`, instead of letting the later one win.

## What it costs

- **A sibling to test against.** The cores depend on dau-core's models, its
  generator interface and its benches. CI installs dau-core from its `main`
  branch for pull requests, so a change in dau-core that breaks a core here
  shows up in this repository's CI instead of at release.
- **A render step.** The baked tree-ensemble cores have no source until it is rendered
  into `dau_ml/hdl/generated/`. Reading a source before then raises
  `UnrenderedCoreError`, which is the intended behavior, so the test session
  renders them once at start.
- **A step to remember.** Code that looks up these cores must select the
  group first. The test suite does it once per session in `conftest.py`, and
  each bench that reads the registry does it before the first lookup.

## See also

- [Why the tree ensembles come baked and memory-backed](why-tree-ensembles-come-baked-and-memory-backed.md).
- [How to add a core](../how-to/add-a-core.md): the steps for a new core in
  this group.
- [Cores and tiles](../reference/cores-and-tiles.md): what the group declares.
- dau-core's
  [why cores are declared in config](https://github.com/dau-dev/dau-core/blob/main/docs/src/explanation/why-cores-are-declared-in-config.md):
  why the registry is a Hydra config tree at all.
