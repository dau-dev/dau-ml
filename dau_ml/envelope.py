"""Resources and rate for a tree-ensemble scorer on a card, and the screen that decides whether to build one.

Two engines, both one row per cycle:

- baked: thresholds and leaves are constants in logic (conifer's VHDL backend, TreeLUT). Any
  change to the model is a rebuild.
- memory-backed: each tree level reads ``(feature, threshold)`` from a small memory addressed by
  the node index, muxes the feature and compares; leaves come from a memory too. New thresholds,
  leaves and split features load without a rebuild, up to the built trees, depth and features.

Sources for the baked engine:

- conifer: S. Summers et al., "Fast inference of Boosted Decision Trees in FPGAs for particle
  physics", JINST 15 (2020) P05026, arXiv:2002.02534. Table 1: 100 estimators of depth 4 at 18
  bits (features, thresholds and scores), 96,148 LUT and 42,802 FF, no DSP or BRAM, after Vivado
  synthesis for a VU9P. Section 3.4 fits ``LUT = 22 n_e + 53 n_e 2^d``. The jet task has five
  classes and each estimator is five trees (section 3.3), so a binary ensemble of ``n`` trees
  costs a fifth: 100 binary trees of depth 4 are about 17,400 LUT at 18 bits, not 96,148.
  Figure 7 shows LUT roughly linear in the common bit width; that slope is read off the plot
  (no table) and is unverified.
- TreeLUT: A. Khataei and K. Bazargan, "TreeLUT: An Efficient Alternative to Deep Neural
  Networks for Inference Acceleration Using Gradient Boosted Decision Trees", FPGA '25,
  arXiv:2501.01511, Tables 2 and 5 (VU9P, out-of-context place and route). Quantization-aware
  models with 1 to 8 feature bits and 2 to 5 leaf bits; shared comparators make them 4 to 20
  times smaller than conifer's slope predicts, so they bound what aggressive quantization buys.

No published engine does one row per cycle from memory: conifer's Forest Processing Unit loads
models without a rebuild but walks one node per three cycles per tree engine (S. Summers, FPGA
Developers' Forum, 2024-06-12). The memory-backed figures are a structural count of 7-series
primitives and are unverified until a core is synthesized.

Rate: rows/s is ``min(clock x rows/cycle, link bytes/s / packed row bytes)`` plus a fixed cost per
job. Every fact of the part and the card comes from a platform option (:func:`card_facts`); this
module holds none.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass

__all__ = (
    "CONIFER",
    "TREELUT",
    "Card",
    "Ensemble",
    "Part",
    "PublishedPoint",
    "Resources",
    "baked",
    "card_facts",
    "card_rows_per_s",
    "conifer_lut",
    "main",
    "memory_backed",
    "row_bytes",
    "screen",
    "split_rows_per_s",
    "treelut_lut",
)

CONIFER_K0 = 22
CONIFER_K1 = 53
CONIFER_BITS = 18
CONIFER_TREES_PER_ESTIMATOR = 5
CONIFER_FF_PER_LUT = 42_802 / 96_148


@dataclass(frozen=True)
class PublishedPoint:
    source: str
    trees: int
    depth: int
    feature_bits: int
    leaf_bits: int
    lut: int
    ff: int


CONIFER = PublishedPoint("conifer Table 1 (5 classes x 100 estimators)", 500, 4, 18, 18, 96_148, 42_802)
TREELUT = (
    PublishedPoint("TreeLUT MNIST (I), 10 classes x 30", 300, 5, 4, 3, 4_478, 597),
    PublishedPoint("TreeLUT MNIST (II), 10 classes x 30", 300, 4, 4, 3, 3_499, 759),
    PublishedPoint("TreeLUT JSC (I), 5 classes x 13", 65, 5, 8, 4, 2_234, 347),
    PublishedPoint("TreeLUT JSC (II), 5 classes x 10", 50, 5, 8, 2, 796, 74),
    PublishedPoint("TreeLUT NID (I), binary", 40, 3, 1, 5, 345, 33),
    PublishedPoint("TreeLUT NID (II), binary", 10, 3, 1, 5, 89, 19),
)
"""Table 5 rows; trees are classes x n_estimators from Table 2 (JSC has 16 features and 5 classes;
Table 4 prints 1616 and 55)."""


@dataclass(frozen=True)
class Part:
    """What a design may place: the platform's budget. ``lutram`` is how many of the LUTs can be
    distributed RAM."""

    lut: int
    ff: int
    lutram: int


@dataclass(frozen=True)
class Card:
    """Clock, link and job facts of a card in a host."""

    clock_mhz: float
    streamed_gb_s: float
    resident_gb_s: float
    fixed_s: float


def card_facts(platform) -> tuple[Part, Card]:
    """The part and card a platform option states (a ``dau_build.platforms.PlatformDefinition``,
    or anything shaped like one): its budget, its fastest job clock, the host-to-card rate and the
    cost of one job measured on its host, and the read rate of its memory (the lesser of its
    bandwidth and one widest beat a cycle). A fact the option does not state is an error naming
    it."""
    budget, link, memory = platform.budget, platform.host_link, platform.memory
    stated = {
        "budget.lutram": budget.lutram,
        "host_link.h2c_bytes_per_s": link.h2c_bytes_per_s,
        "host_link.job_tail_seconds": link.job_tail_seconds,
        f"storage tier {memory.name!r} bandwidth_bytes_per_s": memory.bandwidth_bytes_per_s,
    }
    missing = [name for name, value in stated.items() if value is None]
    if missing:
        raise ValueError(f"platform {platform.name!r} states no {', '.join(missing)}; compose an option that does")
    clock_mhz = max(platform.job_clock_tiers_mhz, default=platform.effective_job_clock_mhz())
    resident = min(memory.bandwidth_bytes_per_s, max(platform.width_tiers) / 8 * clock_mhz * 1e6)
    return (
        Part(lut=budget.lut, ff=budget.ff, lutram=budget.lutram),
        Card(clock_mhz, link.h2c_bytes_per_s / 1e9, resident / 1e9, link.job_tail_seconds),
    )


@dataclass(frozen=True)
class Ensemble:
    """A binary ensemble of full trees. ``feature_bits`` is the width of an encoded feature and of
    a threshold; ``leaf_bits`` of a fixed-point leaf (the golden uses 16 fractional bits)."""

    trees: int = 100
    depth: int = 4
    features: int = 28
    feature_bits: int = 16
    leaf_bits: int = 18


@dataclass(frozen=True)
class Resources:
    lut: int
    ff: int
    lutram: int = 0
    bram36: int = 0
    dsp: int = 0


def conifer_lut(trees: int, depth: int, bits: float = CONIFER_BITS) -> float:
    """conifer's fit per tree (a fifth of an estimator), scaled linearly in bit width."""
    per_tree = (CONIFER_K0 + CONIFER_K1 * 2**depth) / CONIFER_TREES_PER_ESTIMATOR
    return trees * per_tree * bits / CONIFER_BITS


def treelut_lut(trees: int, depth: int) -> float:
    """The largest LUTs per leaf slot among TreeLUT's points, times ``trees x 2^depth``. Holds only
    for quantization-aware models at 8 feature bits or fewer."""
    per_slot = max(p.lut / (p.trees * 2**p.depth) for p in TREELUT)
    return trees * 2**depth * per_slot


def baked(e: Ensemble, rows_per_cycle: int = 1) -> Resources:
    """conifer's slope at the mean of the feature and leaf widths (conifer varied them together)."""
    lut = conifer_lut(e.trees, e.depth, (e.feature_bits + e.leaf_bits) / 2) * rows_per_cycle
    return Resources(lut=math.ceil(lut), ff=math.ceil(lut * CONIFER_FF_PER_LUT))


def memory_backed(e: Ensemble, rows_per_cycle: int = 1) -> Resources:
    """Count primitives per tree and level: a ``features``-to-1 mux per feature bit (one LUT6 per
    four inputs, F7/F8 muxes free), a carry-chain comparator (two bits per LUT), the level's node
    memory in distributed RAM (``ceil(2^level / 64)`` LUTs per bit of ``feature id + threshold``),
    then a leaf memory and one adder per tree. Registers: the node index and the muxed feature per
    level, a shared feature pipeline and the adder tree."""
    id_bits = max(1, math.ceil(math.log2(e.features)))
    node_bits = id_bits + e.feature_bits
    sum_bits = e.leaf_bits + math.ceil(math.log2(max(2, e.trees)))
    mux = e.feature_bits * math.ceil(e.features / 4)
    compare = math.ceil(e.feature_bits / 2)
    lutram = sum(math.ceil(2**level / 64) * node_bits for level in range(e.depth)) + math.ceil(2**e.depth / 64) * e.leaf_bits
    logic = e.depth * (mux + compare) + sum_bits
    ff_tree = sum(range(1, e.depth + 1)) + e.depth * e.feature_bits + e.leaf_bits + sum_bits
    ff_shared = (e.depth + 2) * e.features * e.feature_bits
    k = rows_per_cycle
    return Resources(lut=k * e.trees * (logic + lutram), ff=k * (e.trees * ff_tree + ff_shared), lutram=k * e.trees * lutram)


def row_bytes(e: Ensemble, extra_bits: int = 64) -> int:
    """Packed row: every feature at ``feature_bits`` plus ``extra_bits`` for the columns the query
    carries past the scorer (default a 32-bit group key and a 32-bit value)."""
    return math.ceil((e.features * e.feature_bits + extra_bits) / 8)


def card_rows_per_s(e: Ensemble, card: Card, resident: bool, rows_per_cycle: int = 1, extra_bits: int = 64) -> float:
    link = card.resident_gb_s if resident else card.streamed_gb_s
    return min(card.clock_mhz * 1e6 * rows_per_cycle, link * 1e9 / row_bytes(e, extra_bits))


def split_rows_per_s(rows: int, card_rate: float, host_rate: float, fixed_s: float) -> float:
    """Rows/s for ``rows`` split between the card and the host running at once, the split chosen so
    both finish together; the card pays ``fixed_s`` per job. Host alone when that is faster."""
    if rows / host_rate <= fixed_s:
        return host_rate
    return rows * (card_rate + host_rate) / (rows + card_rate * fixed_s)


def screen(
    host_rows_per_s: dict[int, float],
    rows: int,
    budgets: dict[str, int],
    ensembles: list[Ensemble],
    part: Part,
    card: Card,
    extra_bits: int = 64,
) -> list[dict]:
    """One line per ensemble, engine, budget and posture. ``host_rows_per_s`` maps depth to the
    host's best rows/s for the full query; ``budgets`` maps a name to the LUT of ``part`` already
    used beside the scorer. A line passes when the engine fits (LUT, and LUTRAM for the memory-backed
    engine) and the best card plus host split beats the host alone."""
    out = []
    for e in ensembles:
        host = host_rows_per_s[e.depth]
        for engine, resources in (("baked", baked(e)), ("memory", memory_backed(e))):
            for budget, used in budgets.items():
                fits = used + resources.lut <= part.lut and resources.lutram <= part.lutram and resources.ff <= part.ff
                for resident in (False, True):
                    card_rate = card_rows_per_s(e, card, resident, extra_bits=extra_bits)
                    split = split_rows_per_s(rows, card_rate, host, card.fixed_s)
                    out.append(
                        {
                            **asdict(e),
                            "engine": engine,
                            "budget": budget,
                            "posture": "resident" if resident else "streamed",
                            "lut": resources.lut,
                            "lutram": resources.lutram,
                            "utilization": (used + resources.lut) / part.lut,
                            "fits": fits,
                            "card_rows_per_s": card_rate,
                            "card_job_rows_per_s": rows / (rows / card_rate + card.fixed_s),
                            "host_rows_per_s": host,
                            "split_rows_per_s": split,
                            "speedup": split / host,
                            "passes": fits and split > host,
                        }
                    )
    return out


def best_host_rows_per_s(reports: list[dict]) -> dict[int, float]:
    """Depth to the fastest full-query rate in ``python -m dau_ml.bench --json`` output."""
    return {r["depth"]: max(t["fused_rows_per_s"] for t in r["timing"]) for r in reports}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("timing", help="JSON written by python -m dau_ml.bench --json")
    parser.add_argument("--platform", required=True, help="platform option the card's facts come from, e.g. platforms/example/probe")
    parser.add_argument("--config-dir", help="config directory holding platform options of your own")
    parser.add_argument("--rows", type=int, default=1 << 24, help="rows per query")
    parser.add_argument("--trees", type=int, nargs="+", default=[100])
    parser.add_argument("--feature-bits", type=int, nargs="+", default=[16, 8])
    parser.add_argument("--leaf-bits", type=int, default=18)
    parser.add_argument("--features", type=int, default=28)
    parser.add_argument(
        "--budget",
        nargs=2,
        action="append",
        metavar=("NAME", "LUT"),
        help="LUT of the platform's budget a design already uses beside the scorer; default none",
    )
    args = parser.parse_args(argv)
    from dau_build.config import resolve_platform

    platform = resolve_platform(args.platform, config_dir=args.config_dir)

    with open(args.timing) as f:
        host = best_host_rows_per_s(json.load(f))
    budgets = {name: int(lut) for name, lut in args.budget} if args.budget else {"scorer-only": 0}
    ensembles = [
        Ensemble(trees, depth, args.features, bits, args.leaf_bits) for trees in args.trees for depth in sorted(host) for bits in args.feature_bits
    ]
    part, card = card_facts(platform)
    lines = screen(host, args.rows, budgets, ensembles, part, card)
    print(
        f"{platform.name}: {part.lut:,d} LUT, {part.lutram:,d} LUTRAM, {card.clock_mhz:g} MHz, {card.streamed_gb_s:g} GB/s streamed, "
        f"{card.resident_gb_s:g} GB/s resident, {card.fixed_s * 1e3:g} ms per job"
    )
    print("calibration: published LUT against conifer's slope at the point's mean width")
    for p in (CONIFER, *TREELUT):
        print(f"  {p.source:42s} {p.lut:>7,d} LUT, conifer {conifer_lut(p.trees, p.depth, (p.feature_bits + p.leaf_bits) / 2):>9,.0f}")
    print(f"\n{args.rows:,d} rows; host best (rows/s): " + ", ".join(f"depth {d} {r / 1e6:.2f}M" for d, r in sorted(host.items())))
    header = "trees depth bits engine budget            posture      LUT  LUTRAM  util  fits  card M/s  split M/s  speedup"
    print(header)
    for x in lines:
        print(
            f"{x['trees']:>5d} {x['depth']:>5d} {x['feature_bits']:>4d} {x['engine']:6s} {x['budget']:17s} {x['posture']:8s} "
            f"{x['lut']:>8,d} {x['lutram']:>7,d} {x['utilization']:>5.0%} {'yes' if x['fits'] else 'no':>5s} "
            f"{x['card_job_rows_per_s'] / 1e6:>9.1f} {x['split_rows_per_s'] / 1e6:>10.1f} {x['speedup']:>8.1f}"
        )
    passing = [x for x in lines if x["passes"] and x["feature_bits"] == max(args.feature_bits)]
    verdict = "GO" if passing else "STOP before RTL"
    print(f"\nverdict at {max(args.feature_bits)} feature bits: {verdict} ({len(passing)} of {len(lines) // len(args.feature_bits)} lines pass)")


if __name__ == "__main__":
    main()
