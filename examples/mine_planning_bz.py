# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
# %% [markdown]
# # Open-Pit Mine Scheduling with the Bienstock–Zuckerberg Algorithm
# An open-pit mine is modelled as a grid of blocks. Each block has a value
# (revenue from its ore minus the cost of digging and processing it), and a
# block can only be dug once the blocks above it are gone, which keeps the pit
# walls stable. The scheduling problem decides *when* to dig each block over a
# horizon of `T` periods: it maximises discounted value subject to
# precedence and to per-period mining and processing capacities.
#
# Write `x[b, t] = 1` if block `b` has been dug *by* the end of period `t`.
# The LP relaxation of the schedule (the "PCPSP" of the mining literature) is
#
#     maximise    sum_{b,t} c[b,t] x[b,t]
#     subject to  x[b,t] <= x[a,t]       for each block a above b      (slope)
#                 x[b,t] <= x[b,t+1]                                    (time)
#                 D x <= d                                              (capacity)
#                 0 <= x <= 1
#
# Without the capacity rows, every constraint is of the form `x_u <= x_v`, and
# the problem is a **maximum-weight closure** problem: pick a set of nodes
# that contains every node required by a chosen node. Picard (1976) showed that
# a closure problem is a minimum cut, which is a maximum flow.
#
# The Bienstock–Zuckerberg (BZ) algorithm exploits this. It alternates between
# two LPs, and here Jaddle solves both of them:
#
# 1. **Pricing (max flow).** Relax the capacity rows with multipliers `mu >= 0`
#    and solve the closure problem with costs `c - Dᵀ mu`. This gives a
#    0/1 schedule `y` and an upper bound on the LP optimum. The flow network
#    is the same at every iteration; only the capacities of the arcs leaving
#    the source and entering the sink change. `jl.make_solver` therefore
#    compiles the max-flow LP once, and every solve is warm-started from the
#    last.
# 2. **Master.** Keep a partition of the variables into groups, and force
#    every variable in a group to take the same value. Each new `y` splits the
#    groups it cuts across. The master LP has one variable per group, so it is
#    tiny, but its solution is feasible for the full problem and gives a lower
#    bound. Its capacity duals are the next `mu`.
#
# The loop stops when the two bounds meet. On real mines the full LP has
# millions of variables, and BZ needs only a few dozen max flows and small
# master LPs to solve it.
#
# References: D. Bienstock and M. Zuckerberg, *Solving LP relaxations of
# large-scale precedence constrained problems*, IPCO 2010. G. Muñoz et al.,
# *A study of the Bienstock–Zuckerberg algorithm: applications in mining and
# resource constrained project scheduling*, Comput. Optim. Appl. 2018.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float32")

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d, fftconvolve
from scipy.optimize import linprog
import matplotlib.pyplot as plt
from time import perf_counter
import jaddle.jaddle_linear as jl
from jaddle.jaddle_basic_types import SaddleState
import json

from motherlode import bz, paths

OUT_DIR = paths.outputs("synthetic")  # plots and viewer pages


# %% [markdown]
# ## Settings
NX, NY, NZ = 50, 50, 20  # block model size (z = 0 is the surface)
T = 8  # scheduling periods
DISCOUNT_RATE = 0.10  # per period
SEED = 0

MAX_ITERATIONS = 60
GAP_TOLERANCE = 1e-4  # stop when (upper - lower) / |upper| falls below this
SOLVE_FULL_LP_WITH_JADDLE = False  # also solve the full LP directly, for timing
SOLVE_FULL_LP_WITH_HIGHS = (
    False  # reference optimum (about 3 minutes at the default size)
)

# The max flows only need to find the cut: the closure is repaired after each
# solve, so a loose tolerance is enough.
PRICING_TOLERANCE = dict(
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
)
FULL_LP_SECONDS = 300  # time limit for the direct Jaddle solve of the full LP
MASTER_TOLERANCE = dict(
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
)

# %% [markdown]
# ## A Synthetic Block Model
# The grade is a smooth random field plus an inclined ore body at depth. A
# block whose ore pays for processing is sent to the mill; the rest is waste,
# which still costs money to dig.
#
# The slope rule is a 45° approximation: block `(i, j, k)` needs the block
# directly above it and that block's four neighbours. Only blocks whose whole
# cone of predecessors lies inside the model are kept, so the model is an
# inverted pyramid and the pit never runs off its edge.
rng = np.random.default_rng(SEED)
I, J, K = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")

noise = gaussian_filter(rng.normal(size=(NX, NY, NZ)), sigma=(3, 3, 2))
noise /= noise.std()
ore_body = np.exp(
    -0.5
    * (
        ((I - 0.55 * NX + 0.6 * (K - 0.6 * NZ)) / (0.12 * NX)) ** 2
        + ((J - 0.5 * NY) / (0.25 * NY)) ** 2
        + ((K - 0.65 * NZ) / (0.25 * NZ)) ** 2
    )
)
grade_field = np.clip(1.6 * ore_body + 0.25 * noise + 0.1, 0.0, None)  # % metal

inside = (I >= K) & (I < NX - K) & (J >= K) & (J < NY - K)
block_id = -np.ones((NX, NY, NZ), dtype=np.int64)
block_id[inside] = np.arange(inside.sum())
nB = int(inside.sum())
bi, bj, bk = I[inside], J[inside], K[inside]
grade = grade_field[inside]

tonnes = np.ones(nB)  # kt per block
metal_value = 40.0  # $k per kt per % grade (price x recovery)
processing_cost = 20.0  # $k per kt
mining_cost = 4.0  # $k per kt
is_ore = grade * metal_value > processing_cost
value = tonnes * (
    np.where(is_ore, grade * metal_value - processing_cost, 0.0) - mining_cost
)

# Precedence arcs (b, a): block b requires block a. SLOPE lists the (x, y)
# offsets of the blocks one level up that a block needs.
SLOPE = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
pred = []
for di, dj in SLOPE:
    ok = bk > 0
    a = block_id[bi[ok] + di, bj[ok] + dj, bk[ok] - 1]
    pred.append(np.stack([np.flatnonzero(ok), a], axis=1))
block_arcs = np.concatenate(pred)
assert (block_arcs[:, 1] >= 0).all()

print(f"{nB} blocks, {is_ore.sum()} ore, {len(block_arcs)} precedence arcs")

# %% [markdown]
# ## Maximum-Weight Closure as a Max-Flow LP
# Picard's network has a source `s`, a sink `t` and one node per variable.
# A node of weight `w > 0` gets an arc from `s` of capacity `w`; a node of
# weight `w < 0` gets an arc to `t` of capacity `-w`; and each requirement
# "`u` needs `v`" is an arc `u -> v` of infinite capacity. The maximum
# closure is the source side of a minimum cut.
#
# As an LP in the arc flows `f`:
#
#     minimise    -sum of flow out of s
#     subject to  inflow(v) - outflow(v) = 0   at each node v      (duals pi)
#                 0 <= f <= capacity
#
# The duals `pi` of the conservation rows are the cut: Jaddle's Lagrangian is
# `cᵀf + piᵀ(A f)`, so dual feasibility on an infinite arc `u -> v` reads
# `pi_u <= pi_v`, and at the optimum `pi_v` is 1 for nodes in the closure and 0
# for the rest. A first-order solution gives `pi` only approximately, so we
# try several thresholds, close each candidate set under the requirement arcs
# (so it is always a feasible closure) and keep the best.
#
# Every node gets both a source arc and a sink arc, one of them with zero
# capacity. The LP's sparsity pattern then depends only on the graph, and
# `jl.make_solver` compiles one solver that we reuse with new weights.


class MaxClosure:
    def __init__(self, n, arcs, **solver_options):
        arcs = np.asarray(arcs)
        m = len(arcs)
        self.n = n
        # Requirement graph R[u, v] = 1 if u needs v, used to repair closures.
        self.R_T = sp.csr_matrix((np.ones(m), (arcs[:, 1], arcs[:, 0])), shape=(n, n))
        nodes = np.arange(n)
        rows = np.concatenate([nodes, nodes, arcs[:, 1], arcs[:, 0]])
        cols = np.concatenate(
            [nodes, n + nodes, 2 * n + np.arange(m), 2 * n + np.arange(m)]
        )
        vals = np.concatenate([np.ones(n), -np.ones(n), np.ones(m), -np.ones(m)])
        A_eq = sp.csc_matrix((vals, (rows, cols)), shape=(n, 2 * n + m))
        num_arcs = 2 * n + m
        c = np.concatenate([-np.ones(n), np.zeros(n + m)])
        inf_caps = np.full(m, np.inf)

        def build_lp(w):
            return jl.LP(
                c=c,
                A_eq=A_eq,
                b_eq=np.zeros(n),
                A_ineq=sp.csc_matrix((0, num_arcs)),
                b_ineq=np.zeros(0),
                lower_bounds=np.zeros(num_arcs),
                upper_bounds=jnp.concatenate(
                    [jnp.maximum(w, 0.0), jnp.maximum(-w, 0.0), inf_caps]
                ),
            )

        solve_fn = jl.make_solver(build_lp, **solver_options)
        self._solve = jax.jit(solve_fn)
        self._solve_batch = jax.jit(jax.vmap(solve_fn))
        # An empty constraint block is padded with one zero row, so the warm
        # start carries one inequality dual.
        self._warm = SaddleState(
            primal=jnp.zeros(num_arcs), dual_ineq=jnp.zeros(1), dual_eq=jnp.zeros(n)
        )

    def close(self, chosen):
        """Smallest closure containing `chosen`."""
        chosen = chosen.copy()
        while True:
            grown = chosen | (self.R_T @ chosen.astype(np.float64) > 0)
            if (grown == chosen).all():
                return chosen
            chosen = grown

    def _round(self, w, pi):
        best, best_value = np.zeros(self.n, dtype=bool), 0.0
        for theta in np.linspace(0.05, 0.95, 10):
            candidate = self.close(pi >= theta)
            v = w[candidate].sum()
            if v > best_value:
                best, best_value = candidate, v
        return best, best_value

    def __call__(self, w):
        """Max-weight closure for weights `w`, warm-started from the last call."""
        result = self._solve(jnp.asarray(w), self._warm)
        self._warm = result.solution
        return self._round(w, np.asarray(result.solution.dual_eq))

    def batch(self, W):
        """Max-weight closures for each row of `W`, solved together with vmap."""
        result = self._solve_batch(jnp.asarray(W))
        pis = np.asarray(result.solution.dual_eq)
        return [self._round(w, pi)[0] for w, pi in zip(W, pis)]


# %% [markdown]
# ## The Ultimate Pit
# With no time dimension and no capacities, the most valuable pit is a single
# max-weight closure (the Lerchs–Grossmann pit). We use its size to set
# capacities that make the schedule span all `T` periods.
start = perf_counter()
ultimate = MaxClosure(nB, block_arcs, **PRICING_TOLERANCE)
pit, pit_value = ultimate(value)
print(
    f"Ultimate pit: {pit.sum()} blocks ({(pit & is_ore).sum()} ore), "
    f"undiscounted value {pit_value:,.0f}  [{perf_counter() - start:.1f}s]"
)

mining_capacity = 1.10 * tonnes[pit].sum() / T
processing_capacity = 0.85 * tonnes[pit & is_ore].sum() / T

# %% [markdown]
# ## Nested Pits
# Scaling the metal price by a revenue factor below 1 shrinks the ultimate
# pit. The pits for increasing factors are nested, and the shells between
# them are the classic first cut at a mining sequence: dig the most
# profitable shell first. All the factors share one flow network, so a
# vmapped solver finds every nested pit in one batched solve. Block `b`'s
# shell is the first factor whose pit contains it.
start = perf_counter()
revenue_factors = np.linspace(0.6, 1.0, 9)
factor_values = tonnes * (
    np.maximum(revenue_factors[:, None] * grade * metal_value - processing_cost, 0.0)
    - mining_cost
)
nested = np.array(ultimate.batch(factor_values))
shell = np.where(nested.any(axis=0), np.argmax(nested, axis=0), len(revenue_factors))
print(
    f"Nested pits (blocks): {nested.sum(axis=1).tolist()}  [{perf_counter() - start:.1f}s]"
)

# %% [markdown]
# ## The Scheduling LP
# Variable `x[b, t]` is stored at index `t * nB + b`. Digging `b` in period
# `t` earns `value[b] * delta[t]`, where `delta[t]` is the discount factor.
# Since `x[b,t] - x[b,t-1]` is the fraction dug in period `t`, the cost of
# `x[b,t]` is `value[b] * (delta[t] - delta[t+1])`, with `delta[T] = 0`.
# Each period has two capacity rows: tonnes dug and ore tonnes processed.
n = nB * T
delta = (1.0 + DISCOUNT_RATE) ** -np.arange(1, T + 1)
cost = (value[None, :] * (delta - np.append(delta[1:], 0.0))[:, None]).ravel()


def var(b, t):
    return t * nB + b


arcs = [
    np.stack([var(block_arcs[:, 0], t), var(block_arcs[:, 1], t)], axis=1)
    for t in range(T)
]
arcs += [
    np.stack([var(np.arange(nB), t), var(np.arange(nB), t + 1)], axis=1)
    for t in range(T - 1)
]
arcs = np.concatenate(arcs)

resources = [tonnes, tonnes * is_ore]
capacities = [mining_capacity, processing_capacity]
rows, cols, vals = [], [], []
for r, q in enumerate(resources):
    for t in range(T):
        rows += [np.full(nB, r * T + t)]
        cols += [var(np.arange(nB), t)]
        vals += [q]
        if t > 0:
            rows += [np.full(nB, r * T + t)]
            cols += [var(np.arange(nB), t - 1)]
            vals += [-q]
D = sp.csr_matrix(
    (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
    shape=(len(resources) * T, n),
)
d = np.repeat(capacities, T)
print(
    f"Scheduling LP: {n} variables, {len(arcs)} precedence rows, {D.shape[0]} capacity rows"
)

# %% [markdown]
# ## Shrinking the LP
# Two standard reductions fix many variables at zero before solving:
#
# - **Pit limit.** No block outside the ultimate pit is ever worth digging,
#   so the schedule only needs the pit's blocks.
# - **Earliest start.** Digging block `b` means digging its whole cone of
#   predecessors first, so `b` cannot be finished by period `t` if the cone
#   outweighs `t + 1` periods of mining capacity.
#
# A kept variable only ever requires kept variables (a predecessor's cone is
# inside its successor's, and the pit is closed), so dropping the fixed
# variables simply drops their rows and columns.
#
# The cone of a block is every block it needs, directly or not. The slope
# rule is the same everywhere, so the blocks `l` levels above a block always
# sit at the same set of (x, y) offsets: SLOPE added to itself `l` times (a
# diamond for the 5-point rule). A block's cone tonnage is therefore a sum,
# over `l`, of the tonnage `l` levels up convolved with that offset set, and
# FFT convolutions do each level in a few milliseconds.
tonnes_grid = np.zeros((NX, NY, NZ))
tonnes_grid[inside] = tonnes
step = np.zeros((3, 3))
for di, dj in SLOPE:
    step[1 + di, 1 + dj] = 1.0
reach = np.zeros((2 * NZ - 1, 2 * NZ - 1))  # offsets reachable going l levels up
reach[NZ - 1, NZ - 1] = 1.0
cone_grid = np.zeros((NX, NY, NZ))
for l in range(NZ):
    # Flip the offsets so the convolution sums tonnes[i + offset].
    cone_grid[:, :, l:] += fftconvolve(
        tonnes_grid[:, :, : NZ - l], reach[::-1, ::-1, None], mode="same", axes=(0, 1)
    )
    reach = (convolve2d(reach, step, mode="same") > 0).astype(np.float64)
cone_tonnes = cone_grid[inside]
earliest = np.ceil(cone_tonnes / mining_capacity - 1.0 - 1e-9).astype(int)

keep = (pit[None, :] & (np.arange(T)[:, None] >= earliest[None, :])).ravel()
new_index = np.cumsum(keep) - 1
n_full, n = n, int(keep.sum())
cost = cost[keep]
D = D[:, keep].tocsr()
arcs = arcs[keep[arcs[:, 0]]]
assert keep[arcs[:, 1]].all()
arcs = new_index[arcs]
print(f"Reduced LP:    {n} variables, {len(arcs)} precedence rows")


def full_lp():
    """The whole LP in Jaddle's minimisation form."""
    m = len(arcs)
    P = sp.csr_matrix(
        (
            np.r_[np.ones(m), -np.ones(m)],
            (np.r_[np.arange(m), np.arange(m)], np.r_[arcs[:, 0], arcs[:, 1]]),
        ),
        shape=(m, n),
    )
    return jl.LP(
        c=-cost,
        A_eq=sp.csc_matrix((0, n)),
        b_eq=np.zeros(0),
        A_ineq=sp.vstack([D, P]).tocsc(),
        b_ineq=np.r_[d, np.zeros(m)],
        lower_bounds=np.zeros(n),
        upper_bounds=np.ones(n),
    )


# %% [markdown]
# ## The BZ Master Problem
# `part[i]` names the group of variable `i`, and `x = lam[part]`. In the
# group variables the slope and time rows become `lam[p] <= lam[q]` for each
# pair of groups joined by an arc (pairs inside one group drop out), and the
# capacity rows become `(D H) lam <= d`, where `H` is the 0/1 group-membership
# matrix. The duals of the capacity rows are the multipliers for the next
# pricing step.


def solve_master(part):
    num_groups = part.max() + 1
    H = sp.csr_matrix((np.ones(n), (np.arange(n), part)), shape=(n, num_groups))
    group_arcs = np.unique(part[arcs], axis=0)
    group_arcs = group_arcs[group_arcs[:, 0] != group_arcs[:, 1]]
    m = len(group_arcs)
    P = sp.csr_matrix(
        (
            np.r_[np.ones(m), -np.ones(m)],
            (
                np.r_[np.arange(m), np.arange(m)],
                np.r_[group_arcs[:, 0], group_arcs[:, 1]],
            ),
        ),
        shape=(m, num_groups),
    )
    master = jl.LP(
        c=-(H.T @ cost),
        A_eq=sp.csc_matrix((0, num_groups)),
        b_eq=np.zeros(0),
        A_ineq=sp.vstack([D @ H, P]).tocsc(),
        b_ineq=np.r_[d, np.zeros(m)],
        lower_bounds=np.zeros(num_groups),
        upper_bounds=np.ones(num_groups),
    )
    solution = bz.solve_lp(master, **MASTER_TOLERANCE)
    lam = solution.primal
    mu = np.maximum(solution.dual_ineq[: len(d)], 0.0)
    return lam[part], mu, num_groups, m


def refine(part, y):
    """Split every group into the variables y selects and the rest."""
    _, new_part = np.unique(part * 2 + y, return_inverse=True)
    return new_part


# %% [markdown]
# ## Running BZ
# The starting partition groups `x[b, t]` by block `b`'s nested-pit shell and
# by period `t`, so the first master already chooses which shells to dig by
# which period. (Starting from one group of all variables also works, but the
# first iterations then add only one group each.) After that first master,
# each iteration prices with the current multipliers, records the Lagrangian
# upper bound `max_y (c - Dᵀmu)ᵀy + muᵀd`, refines the partition with `y`, and
# re-solves the master for a new lower bound and new multipliers.
pricing = MaxClosure(n, arcs, **PRICING_TOLERANCE)
group_of = np.tile(shell, T) * T + np.repeat(np.arange(T), nB)  # full indexing
part = np.unique(group_of[keep], return_inverse=True)[1]
history = []

print(
    f"\n{'iter':>4} {'lower':>12} {'upper':>12} {'gap':>9} {'groups':>7} {'pricing':>8} {'master':>8}"
)
bz_start = perf_counter()
start = perf_counter()
x, mu, num_groups, _ = solve_master(part)
lower, upper = cost @ x, np.inf
print(
    f"{0:4d} {lower:12,.1f} {'':>12} {'':>9} {num_groups:7d} {'':>8} {perf_counter() - start:7.2f}s"
)
history.append(dict(lower=lower, upper=np.nan, groups=num_groups))
for iteration in range(1, MAX_ITERATIONS + 1):
    start = perf_counter()
    y, y_value = pricing(cost - D.T @ mu)
    pricing_time = perf_counter() - start
    upper = min(upper, y_value + mu @ d)
    gap = (upper - lower) / abs(upper)
    if gap < GAP_TOLERANCE:
        print(
            f"{iteration:4d} {lower:12,.1f} {upper:12,.1f} {gap:9.2e} {num_groups:7d} {pricing_time:7.2f}s"
        )
        history.append(dict(lower=lower, upper=upper, groups=num_groups))
        break

    new_part = refine(part, y)
    if new_part.max() == part.max():
        print("The pricing schedule is already in the master's span: stopping.")
        break
    part = new_part

    start = perf_counter()
    x_new, mu, num_groups, _ = solve_master(part)
    master_time = perf_counter() - start
    if cost @ x_new > lower:
        x, lower = x_new, cost @ x_new

    gap = (upper - lower) / abs(upper)
    history.append(dict(lower=lower, upper=upper, groups=num_groups))
    print(
        f"{iteration:4d} {lower:12,.1f} {upper:12,.1f} {gap:9.2e} {num_groups:7d} "
        f"{pricing_time:7.2f}s {master_time:7.2f}s"
    )
    if gap < GAP_TOLERANCE:
        break
bz_time = perf_counter() - bz_start
print(f"BZ finished in {bz_time:.1f}s with value {lower:,.1f}")

capacity_violation = np.maximum(D @ x - d, 0.0).max()
precedence_violation = np.maximum(x[arcs[:, 0]] - x[arcs[:, 1]], 0.0).max()
print(
    f"Max capacity violation {capacity_violation:.1e}, precedence violation {precedence_violation:.1e}"
)

# %% [markdown]
# ## Checking Against the Full LP
# HiGHS solves the full LP for a reference optimum. Jaddle can solve it
# directly too, which shows what the decomposition buys on this instance.
if SOLVE_FULL_LP_WITH_HIGHS:
    lp = full_lp()
    start = perf_counter()
    reference = -linprog(
        lp.c,
        A_ub=lp.A_ineq,
        b_ub=lp.b_ineq,
        bounds=np.c_[lp.lower_bounds, lp.upper_bounds],
        method="highs",
    ).fun
    print(
        f"HiGHS full LP: {reference:,.1f} in {perf_counter() - start:.1f}s "
        f"(BZ relative error {(reference - lower) / abs(reference):.1e})"
    )

if SOLVE_FULL_LP_WITH_JADDLE:
    start = perf_counter()
    try:
        value = cost @ bz.solve_lp(full_lp(), max_seconds=FULL_LP_SECONDS, **MASTER_TOLERANCE).primal
        print(f"Raced full LP: {value:,.1f} in {perf_counter() - start:.1f}s")
    except RuntimeError as error:
        print(f"Raced full LP: {error} ({perf_counter() - start:.1f}s)")

# %% [markdown]
# ## The Schedule
# `x[b, t] - x[b, t-1]` is the fraction of block `b` dug in period `t`. The
# LP relaxation is free to dig a block a little at a time, and it does: most
# blocks are spread over several periods, which blends the ore evenly. So
# rather than a block-by-block picture, we show how much of each nested-pit
# shell has been dug by the end of each period: the rich inner shells go
# first. (Turning the LP solution into a 0/1 schedule is a rounding step,
# such as the TopoSort heuristic of Chicoisne et al., which we leave out.)
# The other plots show the bounds closing in, a cross-section of grade
# through the ore body with the final pit, and the tonnes dug and processed
# each period against capacity.
x_full = np.zeros(n_full)
x_full[keep] = x
X = x_full.reshape(T, nB)
dug = np.diff(np.vstack([np.zeros(nB), X]), axis=0)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
its = np.arange(len(history))
ax = axes[0, 0]
ax.plot(its, [h["lower"] for h in history], "o-", label="lower bound (master)")
ax.plot(its, [h["upper"] for h in history], "s-", label="upper bound (max flow)")
if SOLVE_FULL_LP_WITH_HIGHS:
    ax.axhline(reference, color="k", ls="--", lw=1, label="HiGHS optimum")
ax.set_xlabel("BZ iteration")
ax.set_ylabel("discounted value ($k)")
ax.set_ylim(
    0.995 * history[0]["lower"], 1.005 * np.nanmax([h["upper"] for h in history])
)
ax.legend()
ax.set_title("Bounds")

j_mid = NY // 2
sel = bj == j_mid
grade_section = np.full((NX, NZ), np.nan)
grade_section[bi[sel], bk[sel]] = grade[sel]
pit_section = np.zeros((NX, NZ))
pit_section[bi[sel], bk[sel]] = X[-1, sel]

ax = axes[0, 1]
im = ax.imshow(grade_section.T, cmap="viridis", aspect="auto")
ax.contour(pit_section.T, levels=[0.5], colors="w", linewidths=1.5)
fig.colorbar(im, ax=ax, label="grade (%)")
ax.set_title(f"Grade at y = {j_mid}, with the final pit outline")
ax.set_xlabel("x")
ax.set_ylabel("depth")

ax = axes[1, 0]
shells = [s_ for s_ in range(len(revenue_factors)) if (shell == s_).any()]
colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(shells)))
for s_, color in zip(shells, colors):
    in_shell = shell == s_
    done = X[:, in_shell] @ tonnes[in_shell] / tonnes[in_shell].sum()
    ax.plot(
        np.arange(T),
        done,
        "o-",
        color=color,
        label=f"shell {s_} (RF {revenue_factors[s_]:.2f}, {in_shell.sum()} blocks)",
    )
ax.set_xlabel("period")
ax.set_ylabel("fraction dug by end of period")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=8)
ax.set_title("Nested-pit shells: inner shells are dug first")

ax = axes[1, 1]
t_axis = np.arange(T)
ax.bar(t_axis - 0.2, dug @ tonnes, width=0.4, label="dug")
ax.bar(t_axis + 0.2, dug @ (tonnes * is_ore), width=0.4, label="processed")
ax.axhline(mining_capacity, color="C0", ls="--", lw=1, label="mining capacity")
ax.axhline(processing_capacity, color="C1", ls="--", lw=1, label="processing capacity")
ax.set_xlabel("period")
ax.set_ylabel("kt")
ax.legend()
ax.set_title("Tonnes per period")

fig.tight_layout()
out = os.path.join(OUT_DIR, "mine_planning_bz.png")
fig.savefig(out, dpi=120)
print(f"Saved {out}")

# %%

# %% [markdown]
# ## A 3D Viewer
# The script also writes `synthetic/mine_planning_bz.html`, a three.js page that plays
# the LP schedule back in 3D. Open it in a browser: drag to orbit, scroll to
# zoom.
#
# The LP digs blocks fractionally, so the page shows exactly that. Over
# period `t`, each block shrinks from the top down, from the fraction left at
# the start of the period to the fraction left at its end, and a fully dug
# block disappears. "Dug material" shows the complement: what has come out so
# far. Colour by grade, or by each block's average dig period (weighted by the
# fraction dug in each period).
#
# The LP mostly digs a thin slice of many blocks at once, which blends the
# ore evenly across periods. A real plan digs each block in one period; that
# takes a rounding step or a MIP, which this example leaves out.
dug_ever = X[-1] > 1e-3
average_period = np.where(dug_ever, np.arange(T) @ dug / np.maximum(X[-1], 1e-12), -1.0)
viewer_data = dict(
    nx=NX,
    ny=NY,
    nz=NZ,
    T=T,
    i=bi.tolist(),
    j=bj.tolist(),
    k=bk.tolist(),
    grade=np.round(grade, 3).tolist(),
    ore=is_ore.astype(int).tolist(),
    average_period=np.round(average_period, 3).tolist(),
    # Cumulative fraction dug by the end of each period, for blocks the LP digs.
    dug_blocks=np.flatnonzero(dug_ever).tolist(),
    dug_by_period=np.round(np.clip(X[:, dug_ever].T, 0.0, 1.0), 4).tolist(),
    # Per-period totals.
    tonnes=(dug @ tonnes).tolist(),
    ore_tonnes=(dug @ (tonnes * is_ore)).tolist(),
    discounted_value=(delta * (dug @ value)).tolist(),
    mining_capacity=mining_capacity,
    processing_capacity=processing_capacity,
    lp_value=lower,
)
with open(paths.PAGES / "mine_viewer_template.html") as f:
    page = f.read().replace(
        "/*__DATA__*/null", json.dumps(viewer_data, separators=(",", ":"))
    )
out = os.path.join(OUT_DIR, "mine_planning_bz.html")
with open(out, "w") as f:
    f.write(page)
print(f"Saved {out}")

# %%
