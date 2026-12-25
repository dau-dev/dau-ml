# Develop and contribute

Contributions are welcome under the
[Apache 2.0 license](https://github.com/dau-dev/dau-ml/blob/main/LICENSE).
Sign off every commit with a Developer Certificate of Origin line
(`git commit -s`).

## Set up

```bash
git clone https://github.com/dau-dev/dau-ml.git
cd dau-ml
make develop
```

`make develop` installs the Rust tools (rustfmt, clippy, cargo-nextest and
cargo-llvm-cov) and the package in editable mode with its development
dependencies, and builds the plugin library from `rust/` into
`dau_ml/dau_ml.abi3.so`. It needs a Rust toolchain on `PATH`. The
dependencies include cocotb and `dau-sim` for the benches, and the CPU
scorers in `dau_ml.baselines` (ONNX Runtime, TL2cgen and Treelite), which a
user installs with the `bench` extra. `make build` rebuilds the library after
a change under `rust/`. `make` with no arguments lists the targets.

The benches need Verilator on `PATH`, and skip without it. Nothing in this
repository needs Vivado. Resource points for a core are measured with
dau-build on a synthesis host, as described in dau-core's
[guide to measuring a resource envelope](https://github.com/dau-dev/dau-core/blob/main/docs/src/how-to/measure-a-resource-envelope.md).

CI tests a pull request against dau-core's `main` branch. To do the same
locally:

```bash
uv pip install "dau-core @ git+https://github.com/dau-dev/dau-core.git@main"
```

## Lint, type-check, test

```bash
make lint       # clippy, rustfmt, ruff, mdformat and codespell
make checks     # distribution check and ty
make coverage   # the Python and Rust suites, with coverage
```

`make coverage` includes the benches when Verilator is installed. CI runs them
in a separate job, with the command given in
[how to test a core in simulation](test-a-core.md).

Run `make lint`, `make checks` and `make coverage` before opening a pull
request. `make fix` applies ruff's and mdformat's fixes.

## Documentation

The pages under `docs/src` and the README make up the documentation site. It
is built with [yardang](https://github.com/python-project-templates/yardang)
from `[tool.yardang]` in `pyproject.toml`, which lists the pages in order, and
the docs workflow publishes it to GitHub Pages after each green build on
`main`. To build it locally:

```bash
uv pip install "yardang[themes]"
yardang build
```

The site lands in `docs/html`.

## Pull requests

Work on a fork and open a pull request against `main`. A draft is fine while
the change is in progress. Squash into logical commits, all signed. Open an
issue first for anything larger than a fix.
