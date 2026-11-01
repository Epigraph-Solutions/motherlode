# %% [markdown]
# # BZ on a Real Mine: MineLib's newman1
# MineLib (https://minelib.org) is the standard benchmark library for open-pit
# mine planning. Its instances are real block models with precedence
# graphs and per-period resource limits, and the site publishes the best
# known LP and integer values for each, which makes them a good test of our
# BZ implementation.
#
# newman1 is the smallest: 1,060 blocks of an open-pit mine supplied by
# Alexandra Newman, 6 periods, an 8% discount rate, a mining limit of 2 Mt and
# a processing limit of 1.1 Mt per period. We solve the LP relaxation of its
# CPIT (constrained pit limit) problem, in which each block's destination is
# fixed in advance. That is the same problem as in `mine_planning_bz.py`, so
# the same BZ code applies: `bz.py` holds it, `minelib.py` reads the files.
#
# With `--problem pcpsp` it solves the LP relaxation of the PCPSP instead, in
# which the destination of each block (mill, leach, dump, ...) is also a
# decision: what is dug in a period can be split between destinations, each
# with its own profit and resource use. BZ still applies, because the split
# can be written with precedence constraints between per-destination layers
# of cumulative variables (see `bz.build_schedule_lp`).
#
#     python minelib_bz.py [name] [data directory] [--problem cpit|pcpsp] [--crude]
#                          [--pricing periods|jaddle|maxflow|ortools|pseudoflow]
#                          [--max-flow ortools|pseudoflow] [--master-buckets 1]
#
# `--pricing` picks the pricing solver and `--max-flow` the exact max flow
# behind the default "periods" pricing and the ultimate pit: OR-Tools'
# push-relabel or Hochbaum's pseudoflow (`closure_pf.c`, compiled on first use;
# UC Berkeley's licence, free for research and not-for-profit use only). See
# "Pricing solver" below.
#
# `--master-buckets` sets how finely BZ's master LP is padded so that Jaddle
# can reuse its compiled solver between iterations: the number of padded
# sizes per doubling of the master (default 1: 256, 512, 1024, ...; 2 adds a
# size in between; 0.5 steps by x4; 0 turns padding off). More buckets mean
# less padding but more compiles. See `bz.pad_lp`.
#
# `--crude` trades accuracy for speed: Jaddle in float16, looser master and
# BZ gap tolerances, no crossover of the master solutions, and only the fast
# per-period pricing (never the exact max flow), so the LP value is
# approximate and the bound looser.
#
# Download the instance from https://minelib.org/v1/newman1.xhtml and unzip
# `newman1.blocks`, `newman1.prec` and `newman1.cpit` (and `newman1.pcpsp`)
# into `data/minelib/newman1/`.

# %%
import gc
import json
import os
import sys

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax
import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

# --crude: a quicker, rougher solve (see "Crude mode" below). Read here
# because the precision must be set before JAX does anything.
CRUDE = "--crude" in sys.argv[1:]
jo.configure_jax("float32" if CRUDE else "float64")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from time import perf_counter

import bz
import minelib

HERE = os.path.dirname(os.path.abspath(__file__))
PROBLEM = "cpit"  # or "pcpsp"; the --problem option overrides this
argv = [a for a in sys.argv[1:] if a != "--crude"]


def take_option(name, default):
    """The value after ``name`` in ``argv`` (removing both), or ``default``."""
    if name not in argv:
        return default
    i = argv.index(name)
    value = argv[i + 1].lower()
    del argv[i : i + 2]
    return value


PROBLEM = take_option("--problem", PROBLEM)
assert PROBLEM in ("cpit", "pcpsp"), PROBLEM
PRICING_OPTION = take_option("--pricing", None)
MAX_FLOW_OPTION = take_option("--max-flow", None)
PAD_MASTER = bz.set_master_buckets(float(take_option("--master-buckets", "1")))
NAME = argv[0] if len(argv) > 0 else "newman1"
DATA = (
    argv[1]
    if len(argv) > 1
    else os.path.join(HERE, "..", "..", "data", "minelib", NAME)
)
OUT_DIR = os.path.join(HERE, NAME)  # plots and viewer pages for this mine
os.makedirs(OUT_DIR, exist_ok=True)

PRICING_TOLERANCE = dict(
    primal_feasibility_tolerance=1e-4,
    dual_feasibility_tolerance=1e-4,
    dual_gap_tolerance=1e-4,
)
MASTER_TOLERANCE = dict(
    primal_feasibility_tolerance=1e-7,
    dual_feasibility_tolerance=1e-7,
    dual_gap_tolerance=1e-7,
)
GAP_TOLERANCE = 1e-5
# Pricing solver: "periods" (bz.PeriodPricing: one exact max flow per period
# on the block graph, in parallel, with an exact solve on a reduced graph only
# when needed to converge; much the fastest on large instances), "jaddle" (the
# closure LP, solved with Jaddle), "maxflow" (PyMaxflow's Boykov–Kolmogorov
# algorithm), "ortools" (OR-Tools' C++ push-relabel max flow on the whole
# time-expanded graph) or "pseudoflow" (Hochbaum's pseudoflow on the whole
# time-expanded graph). The ultimate pit and nested pits use MAX_FLOW for
# "periods".
PRICING = "periods"
# The exact max flow for "periods" (its per-period closures and exact solve)
# and its ultimate pit: "ortools" or "pseudoflow". Pseudoflow, warm started
# from the last iteration, took zuck_large's pricing from 15.5-17.3s to
# 3.4-4.2s on the iterations that need the exact solve, and from 1.2-1.5s to
# 0.3-0.5s on the others, with less memory (see bz.PseudoflowMaxClosure and
# bench_pricing.py).
MAX_FLOW = "ortools"
PRICING_WORKERS = (
    None  # "periods": parallel max flows; None = up to one per period, as memory allows
)
EXACT_PRICING = True  # "periods": allow the exact max flow when BZ needs it

# Crude mode (--crude): float16 (set above), looser tolerances, no master
# crossover (MASTER_CROSSOVER below), and only the fast per-period pricing.
# float16 solves only reach about 1e-3 residuals, so the master stops at 1e-3,
# and BZ at a 0.1% gap.
if CRUDE:
    MASTER_TOLERANCE = dict(
        primal_feasibility_tolerance=1e-3,
        dual_feasibility_tolerance=1e-3,
        dual_gap_tolerance=1e-3,
    )
    GAP_TOLERANCE = 1e-3
    PRICING = "periods"
    EXACT_PRICING = False
    print(
        "Crude mode: float16, master tolerance 1e-3, BZ gap tolerance 1e-3, "
        "no master crossover, per-period pricing only"
    )


PRICING = PRICING_OPTION or PRICING
MAX_FLOW = MAX_FLOW_OPTION or MAX_FLOW
assert PRICING in ("periods", "jaddle", "maxflow", "ortools", "pseudoflow"), PRICING
assert MAX_FLOW in ("ortools", "pseudoflow"), MAX_FLOW
print(f"Pricing: {PRICING}" + (f" with {MAX_FLOW} max flows" if PRICING == "periods" else ""))


def closure_solver(n, arcs, race=False):
    """A max-weight closure solver of the chosen kind for this graph.
    ``race``: pseudoflow solves the reversed problem alongside (see
    ``bz.PseudoflowMaxClosure``), for the repeated pricing solves."""
    if PRICING == "periods":
        return bz.max_flow_closure(MAX_FLOW, n, arcs)
    if PRICING in ("ortools", "pseudoflow"):
        return bz.max_flow_closure(PRICING, n, arcs, race=race)
    if PRICING == "maxflow":
        return bz.BKMaxClosure(n, arcs)
    return bz.MaxClosure(n, arcs, **PRICING_TOLERANCE)


# Take each master solution to a vertex with HiGHS, for exact duals (not in
# crude mode).
MASTER_CROSSOVER = not CRUDE
SOLVE_FULL_LP_WITH_HIGHS = "auto"  # reference optimum; "auto" = only for small LPs
# Round the LP solution to a block schedule with TopoSort (see the last section).
ROUND_TO_SCHEDULE = True
TOPOSORT_RESTARTS = 50  # randomised TopoSort passes, run in parallel; 0 = none
# Then improve it with a sliding-window MIP: windows of POLISH_WINDOW periods
# (plus the next one) re-solved by HiGHS, the rest of the schedule fixed.
POLISH = False
POLISH_WINDOW = 1
POLISH_WINDOW_SECONDS = 10  # time limit per window MIP
POLISH_GAP = 1e-3  # stop each window MIP at this relative gap
POLISH_WORKERS = None  # parallel window MIPs; None = one per CPU core
POLISH_SECONDS = 600  # total time budget
# Earliest-start cuts tighten the LP (see "Shrinking the LP"), so leave them
# off to reproduce MineLib's published LP relaxation value.
EARLIEST_START_CUTS = True

# Published values from minelib.org: the UPIT optimum, and the CPIT and PCPSP
# LP relaxations computed with a modified BZ algorithm.
PUBLISHED = {
    "newman1": dict(upit=26_086_899, cpit_lp=24_486_184, pcpsp_lp=24_486_549),
    "zuck_small": dict(upit=1_422_726_898, cpit_lp=854_182_396, pcpsp_lp=905_878_172),
    "zuck_medium": dict(upit=1_075_124_490, cpit_lp=710_641_410, pcpsp_lp=750_519_109),
    "marvin": dict(upit=1_415_655_436, cpit_lp=863_916_131, pcpsp_lp=911_704_665),
    "w23": dict(upit=510_973_998, cpit_lp=400_653_199, pcpsp_lp=387_693_394),
    "zuck_large": dict(upit=122_220_280, cpit_lp=57_389_094, pcpsp_lp=57_938_790),
    "mclaughlin_limit": dict(
        upit=1_495_726_474, cpit_lp=1_078_979_501, pcpsp_lp=1_324_829_727
    ),
    "mclaughlin": dict(
        upit=1_495_886_962, cpit_lp=1_079_024_268, pcpsp_lp=1_512_971_680
    ),
}

# Best published integer schedules (MineLib; from the BZ LP with a modified
# TopoSort heuristic).
PUBLISHED_SCHEDULE = {
    "newman1": dict(cpit=23_483_671, pcpsp=23_658_230),
    "zuck_small": dict(cpit=788_652_600, pcpsp=872_372_967),
    "zuck_medium": dict(cpit=615_411_415, pcpsp=675_931_038),
    "zuck_large": dict(cpit=56_777_190, pcpsp=57_334_014),
    "marvin": dict(cpit=820_726_048, pcpsp=885_968_070),
    "w23": dict(cpit=392_226_063),
    "mclaughlin_limit": dict(cpit=1_073_327_197, pcpsp=1_321_662_551),
    "mclaughlin": dict(cpit=1_073_327_197, pcpsp=1_510_126_435),
}

# %% [markdown]
# ## Reading the Instance
instance = minelib.load(DATA, NAME, PROBLEM)
model, blocks, block_arcs = instance.model, instance.blocks, instance.arcs
if model.general_constraints:
    raise NotImplementedError("general side constraints are not supported yet")
nB, T, E = model.num_blocks, model.num_periods, model.num_destinations
profit = model.profit  # (blocks, destinations); one column for CPIT
uses = [
    C.T.toarray() for C in model.coefficients
]  # per destination: (resources, blocks)
R = model.num_resources
# A block's value if dug, sent to its best destination. The pits use it.
block_value = profit.max(axis=1)
lower_limit, upper_limit = model.limit_arrays()
discount = model.discount_factors()  # MineLib discounts period t by (1 + rate)^-t
print(
    f"{model.name} ({PROBLEM.upper()}): {nB} blocks, {len(block_arcs)} precedence arcs, "
    f"{T} periods, {E} destination(s), {R} resources, discount rate {model.discount_rate}"
)
for r in range(model.num_resources):
    print(
        f"  resource {r}: per-period limits {lower_limit[r].min():,.0f} .. {upper_limit[r].max():,.0f}"
    )

# %% [markdown]
# ## The Ultimate Pit
# The most valuable pit, ignoring time and resources, is one max-weight
# closure. MineLib publishes its value (with CPIT's fixed destinations), which
# checks the max-flow solver. For PCPSP each block counts at its best
# destination, so the pit can be larger and more valuable.
reference = PUBLISHED.get(NAME, {})
reference_lp = reference.get(f"{PROBLEM}_lp")
start = perf_counter()
# The pit limits which blocks the schedule may use, so an exact max flow is
# preferable here when the pricing solver is one.
ultimate = closure_solver(nB, block_arcs)
pit, pit_value, _ = ultimate(block_value)
print(
    f"Ultimate pit: {pit.sum()} blocks, value {pit_value:,.0f}  [{perf_counter() - start:.1f}s]"
    + (f"  (published {reference['upit']:,})" if "upit" in reference and E == 1 else "")
)

# %% [markdown]
# ## Shrinking the LP
# With upper limits only and nonnegative resource use, an optimal schedule
# stays inside the ultimate pit, so variables of blocks outside it are fixed
# at zero. This leaves the LP's value unchanged. (With lower limits, such as
# minimum tonnages, it would not be valid, so it is skipped.)
#
# Earliest-start cuts are different. A block can't be *fully* dug by period
# `t` if its cone needs more of some resource than `t + 1` periods allow, so
# every 0/1 schedule has `x[b, t] = 0` there. The LP, though, can dig a
# fraction of a block early by digging the same fraction of its cone, so
# fixing these variables at zero tightens the LP: its optimum drops, but
# stays an upper bound on every real (0/1) schedule. On newman1 the bound
# falls from 24,486,184 to 24,308,812, which narrows the gap to the best
# known integer schedule (23,483,671) from 4.1% to 3.4%.
# With several destinations a block's resource use depends on where it goes,
# and blending limits (w23's PCPSP) have negative coefficients, which also
# rule the pit reduction out: digging a worthless block can pay for itself by
# making room in a blending limit.
upper_only = np.isinf(lower_limit).all() and all((u >= 0).all() for u in uses)
keep_blocks = pit if upper_only else None
if not upper_only:
    print("Lower limits or negative resource use: the pit reduction is skipped.")
earliest = None
use = uses[0]
if upper_only and EARLIEST_START_CUTS and E == 1:
    start = perf_counter()
    # Only the pit's blocks stay in the LP, and the pit holds every block its
    # blocks need, so their cones are computed on the pit's subgraph. On
    # mclaughlin that is 1.2e8 (block, cone member) pairs instead of 5e10.
    in_pit = np.flatnonzero(pit)
    pit_index = np.full(nB, -1, dtype=np.int64)
    pit_index[in_pit] = np.arange(len(in_pit))
    pit_arcs = pit_index[block_arcs[pit[block_arcs[:, 0]]]]
    assert (pit_arcs >= 0).all(), "the ultimate pit is not closed"
    cone = bz.cone_usage(len(in_pit), pit_arcs, use[:, in_pit])
    del pit_index, pit_arcs
    if cone is None:
        # Too many pairs to form, so leave the LP untightened rather than run
        # out of memory.
        print("Earliest-start cuts skipped: the blocks' cones are too large to compute")
    else:
        cumulative = np.cumsum(upper_limit, axis=1)  # (resources, periods)
        # First period whose cumulative limit covers the cone, for every
        # resource. Blocks outside the pit are dropped anyway.
        earliest = np.zeros(nB, dtype=np.int64)
        earliest[in_pit] = np.max(
            [
                np.searchsorted(cumulative[r], cone[r] * (1 - 1e-12))
                for r in range(len(use))
            ],
            axis=0,
        )
        print(
            f"Earliest-start cuts from the blocks' cones  [{perf_counter() - start:.1f}s]"
        )
lp = bz.build_schedule_lp(
    profit,
    block_arcs,
    uses,
    lower_limit,
    upper_limit,
    discount,
    keep_blocks=keep_blocks,
    earliest=earliest,
)
print(
    f"Scheduling LP: {nB * T * E} variables, reduced to {lp.n}, with {len(lp.arcs)} precedence rows"
)

# %% [markdown]
# ## Running BZ
# As before, the starting partition groups variables by nested-pit shell and
# layer (period, and destination for PCPSP). Real instances have no single
# metal price to scale, so the nested pits scale every positive block value by
# a revenue factor.
revenue_factors = np.geomspace(0.01, 1.0, 15)
nested = np.array(
    ultimate.batch(
        np.where(
            block_value[None, :] > 0,
            revenue_factors[:, None] * block_value,
            block_value,
        )
    )
)
shell = np.where(nested.any(axis=0), np.argmax(nested, axis=0), len(revenue_factors))
print(f"Nested pits (blocks): {nested.sum(axis=1).tolist()}")
# For PCPSP, blocks are also grouped by their best destination, so the first
# master can send ore to the mill and waste to the dump.
seed = shell * E + profit.argmax(axis=1)
part = bz.initial_partition(lp, seed)  # one group per (seed, layer)

if PRICING == "periods":
    ultimate.close()  # its max-flow process is no longer needed
    pricing = bz.PeriodPricing(
        lp, workers=PRICING_WORKERS, exact=EXACT_PRICING, solver=MAX_FLOW
    )
else:
    pricing = closure_solver(lp.n, lp.arcs, race=True)
start = perf_counter()
result = bz.run_bz(
    lp,
    part,
    pricing,
    MASTER_TOLERANCE,
    gap_tolerance=GAP_TOLERANCE,
    exact_pricing=EXACT_PRICING,
    crossover=MASTER_CROSSOVER,
    pad_master=PAD_MASTER,
)
x, value = result["x"], result["lower"]
print(f"BZ finished in {perf_counter() - start:.1f}s with value {value:,.0f}")
if reference_lp:
    print(
        f"Published {PROBLEM.upper()} LP value {reference_lp:,}: "
        f"relative difference {(value - reference_lp) / reference_lp:.1e}"
    )
print(
    f"Max capacity violation {np.maximum(lp.D @ x - lp.d, 0).max():.1e}, "
    f"precedence violation {np.maximum(x[lp.arcs[:, 0]] - x[lp.arcs[:, 1]], 0).max():.1e}"
)

if SOLVE_FULL_LP_WITH_HIGHS is True or (
    SOLVE_FULL_LP_WITH_HIGHS == "auto" and lp.n <= 20_000
):
    full = lp.full_lp()
    start = perf_counter()
    highs_value = -linprog(
        full.c,
        A_ub=full.A_ineq,
        b_ub=full.b_ineq,
        bounds=np.c_[full.lower_bounds, full.upper_bounds],
        method="highs",
    ).fun
    print(
        f"HiGHS full LP: {highs_value:,.0f} in {perf_counter() - start:.1f}s "
        f"(BZ relative error {(highs_value - value) / abs(highs_value):.1e})"
    )
    del full

# %% [markdown]
# ## Freeing BZ's Memory
# From here on only BZ's solution is needed, so everything else BZ built is
# released before the rounding heuristic, which wants the memory for its
# workers: the pricing solvers (and their max-flow processes, which hold the
# whole time-expanded graph), the scheduling LP, the partition, and the
# compiled Jaddle solvers.
X = lp.dug_by(x)  # (periods, blocks): fraction dug by the end of each period
sent = lp.sent(x)  # (periods, destinations, blocks)
history, bound = result["history"], result["upper"]
for solver in (pricing, ultimate):
    if hasattr(solver, "close"):
        solver.close()
del lp, pricing, ultimate, result, nested, shell, seed, part
for name in ("cone", "earliest", "cumulative"):
    globals().pop(name, None)
jl._solve_programs.cache_clear()
jax.clear_caches()
gc.collect()

# %% [markdown]
# ## Plots and 3D Viewer
dug = np.diff(np.vstack([np.zeros(nB), X]), axis=0)
use_per_period = sum(
    sent[:, e, :] @ uses[e].T for e in range(E)
)  # (periods, resources)
value_per_period = discount * sum(sent[:, e, :] @ profit[:, e] for e in range(E))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axes[0]
its = np.arange(len(history))
ax.plot(its, [h["lower"] for h in history], "o-", label="lower bound (master)")
ax.plot(its, [h["upper"] for h in history], "s-", label="upper bound (max flow)")
if reference_lp:
    ax.axhline(reference_lp, color="k", ls="--", lw=1, label="published LP value")
ax.set_xlabel("BZ iteration")
ax.set_ylabel("discounted value")
ax.legend()
ax.set_title(f"{model.name} {PROBLEM.upper()}: bounds")

ax = axes[1]
width = 0.8 / R
for r in range(R):
    ax.bar(
        np.arange(T) + (r - (R - 1) / 2) * width,
        use_per_period[:, r],
        width=width,
        label=f"resource {r}",
    )
    ax.plot(np.arange(T), upper_limit[r], "_", ms=30, mew=2, color=f"C{r}")
ax.set_xlabel("period")
ax.set_ylabel("use (bars) and limit (dashes)")
ax.legend()
ax.set_title("Resource use per period")
fig.tight_layout()
suffix = "" if PROBLEM == "cpit" else "_pcpsp"
out = os.path.join(OUT_DIR, f"{NAME}{suffix}_bz.png")
fig.savefig(out, dpi=120)
print(f"Saved {out}")

# The viewer wants grid indices with depth increasing downward. MineLib's z
# points up. The attribute columns differ between instances (see each
# instance's MineLib page): newman1 has a grade column; zuck_small has rock
# and ore tonnes, so we colour by the ore fraction.
COLOUR_BY = {
    "newman1": ("Ore grade", lambda b: b.column(1)),
    "zuck_small": (
        "Ore fraction",
        lambda b: b.column(3) / np.maximum(b.column(2), 1e-12),
    ),
    "mclaughlin": (
        "Gold grade (oz/ton)",
        lambda b: b.column(3),
    ),  # columns: blockvalue, ton, destination, Au (oz/ton)
    "mclaughlin_limit": (
        "Gold grade (oz/ton)",
        lambda b: b.column(3),
    ),  # columns: blockvalue, ton, destination, Au (oz/ton)
    "zuck_large": (
        "Ore fraction",
        lambda b: b.column(3) / np.maximum(b.column(2), 1e-12),
    ),
    "zuck_medium": (
        "Ore fraction",
        lambda b: b.column(3) / np.maximum(b.column(2), 1e-12),
    ),
    "marvin": (
        "Copper grade (%)",
        lambda b: b.column(2),
    ),  # columns: tonn, au ppm, cu %, proc_profit
    "w23": (
        "Gold grade (AuFA)",
        lambda b: b.column(3),
    ),  # columns: dest, phase, AuRec, AuFA, tons, ...
}
grade_label, grade_of = COLOUR_BY.get(NAME, ("Profit", lambda b: block_value))
grade = grade_of(blocks)
# Resource 0 is mining; the rest are mills (w23 has two). A block counts as
# ore if the schedule sends any of it somewhere that uses a mill.
if R > 1:
    mill_use = sum(
        sent[:, e, :].sum(axis=0) * uses[e][1:].sum(axis=0) for e in range(E)
    )
    is_ore = mill_use > 0
else:
    is_ore = block_value > 0
# The destination that receives most of each block (-1 if never dug).
main_destination = np.where(X[-1] > 1e-3, sent.sum(axis=0).argmax(axis=0), -1)
gi = np.unique(blocks.x, return_inverse=True)[1]
gj = np.unique(blocks.y, return_inverse=True)[1]
gk = np.unique(-blocks.z, return_inverse=True)[1]
dug_ever = X[-1] > 1e-3
average_period = np.where(dug_ever, np.arange(T) @ dug / np.maximum(X[-1], 1e-12), -1.0)
viewer_data = dict(
    nx=int(gi.max()) + 1,
    ny=int(gj.max()) + 1,
    nz=int(gk.max()) + 1,
    T=T,
    i=gi.tolist(),
    j=gj.tolist(),
    k=gk.tolist(),
    grade=np.round(grade, 4).tolist(),
    ore=is_ore.astype(int).tolist(),
    average_period=np.round(average_period, 3).tolist(),
    dug_blocks=np.flatnonzero(dug_ever).tolist(),
    dug_by_period=np.round(np.clip(X[:, dug_ever].T, 0.0, 1.0), 4).tolist(),
    tonnes=use_per_period[:, 0].tolist(),
    ore_tonnes=(use_per_period[:, 1:].sum(axis=1) if R > 1 else np.zeros(T)).tolist(),
    discounted_value=value_per_period.tolist(),
    num_destinations=E,
    destination=main_destination.tolist(),
    lp_value=value,
    labels=dict(
        title=f"MineLib {model.name} {PROBLEM.upper()}: LP schedule",
        tonnes="Tonnes dug",
        ore="Tonnes processed",
        value="Discounted value",
        grade=grade_label,
    ),
)
with open(os.path.join(HERE, "mine_viewer_template.html")) as f:
    page = f.read().replace(
        "/*__DATA__*/null", json.dumps(viewer_data, separators=(",", ":"))
    )
out = os.path.join(OUT_DIR, f"{NAME}{suffix}_bz.html")
with open(out, "w") as f:
    f.write(page)
print(f"Saved {out}")

# %% [markdown]
# ## From the LP to a Block Schedule
# The LP digs blocks a fraction at a time. TopoSort (see `rounding.py`) rounds
# it to a schedule in which each block is dug in one period: blocks are ranked
# by when the LP digs them, in an order that respects the slopes, and each
# goes into the earliest period with room in every resource. Several rankings
# are tried and the best kept.
#
# A sliding-window MIP then improves it: for each window of a few periods,
# the blocks dug in the window or the period after it are re-scheduled
# exactly (HiGHS's MIP solver), with the rest of the schedule fixed. The LP
# optimum bounds every schedule, so the gap to it measures the schedule's
# quality.
if ROUND_TO_SCHEDULE:
    import rounding

    print("TopoSort schedules:")
    schedule = rounding.best_schedule(
        X,
        sent,
        profit,
        uses,
        lower_limit,
        upper_limit,
        discount,
        block_arcs,
        blocks.z,
        restarts=TOPOSORT_RESTARTS,
    )
    print(f"TopoSort: {schedule.value:,.0f} ({schedule.name})")
    if POLISH:
        print("Sliding-window MIP:")
        start = perf_counter()
        schedule = rounding.polish(
            schedule,
            profit,
            uses,
            lower_limit,
            upper_limit,
            discount,
            block_arcs,
            blocks.z,
            window=POLISH_WINDOW,
            time_limit=POLISH_WINDOW_SECONDS,
            gap=POLISH_GAP,
            workers=POLISH_WORKERS,
            total_time=POLISH_SECONDS,
        )
        print(f"  done in {perf_counter() - start:.1f}s")
    check = rounding.check_schedule(
        schedule.period,
        schedule.split,
        profit,
        uses,
        lower_limit,
        upper_limit,
        discount,
        block_arcs,
    )
    assert check["feasible"], check
    print(
        f"Best schedule ({schedule.name}): value {schedule.value:,.0f}, "
        f"{(bound - schedule.value) / abs(bound):.2%} below the LP bound {bound:,.0f}"
    )
    published = PUBLISHED_SCHEDULE.get(NAME, {}).get(PROBLEM)
    if published:
        print(
            f"Published best {PROBLEM.upper()} schedule {published:,}: ours is "
            f"{(schedule.value - published) / abs(published):+.2%} relative to it"
        )

    # The schedule in the 3D viewer: blocks disappear one by one, in order.
    dug_blocks = np.flatnonzero(schedule.period >= 0)
    dig_time = schedule.dig_time()
    schedule_data = dict(viewer_data)
    schedule_data.update(
        dug_blocks=dug_blocks.tolist(),
        dug_by_period=(np.arange(T)[None, :] >= schedule.period[dug_blocks, None])
        .astype(int)
        .tolist(),
        dig_time=np.round(dig_time[dug_blocks], 6).tolist(),
        average_period=schedule.period.astype(float).tolist(),
        destination=np.where(
            schedule.period >= 0, schedule.split.argmax(axis=1), -1
        ).tolist(),
        tonnes=check["used"][0].tolist(),
        ore_tonnes=(check["used"][1:].sum(axis=0) if R > 1 else np.zeros(T)).tolist(),
        discounted_value=[
            float(
                sum(
                    (
                        profit[schedule.period == t, e]
                        * schedule.split[schedule.period == t, e]
                    ).sum()
                    for e in range(E)
                )
                * discount[t]
            )
            for t in range(T)
        ],
        lp_value=schedule.value,
        labels=dict(
            viewer_data["labels"],
            title=f"MineLib {model.name} {PROBLEM.upper()}: TopoSort schedule",
        ),
    )
    with open(os.path.join(HERE, "mine_viewer_template.html")) as f:
        page = f.read().replace(
            "/*__DATA__*/null", json.dumps(schedule_data, separators=(",", ":"))
        )
    out = os.path.join(OUT_DIR, f"{NAME}{suffix}_schedule.html")
    with open(out, "w") as f:
        f.write(page)
    print(f"Saved {out}")
