# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Turn a BZ LP solution with a processing network into a block schedule.

An extension of ``rounding.py`` and ``rounding_stockpiles.py`` (which it
imports and leaves unchanged) for a ``bz_network.NetworkLP``, in the same two
steps as ``rounding_stockpiles``:

1. TopoSort (``rounding.best_schedule``) on the destinations, which only
   sees what a block does at the pit. A destination's downstream value is
   what its outputs are worth, so each block's profit there gets its outputs
   at the materials' shadow prices from the LP's duals (``topo_profit``):
   a tonne of concentrate is worth what the LP says one more would earn.
   Each period's limits optionally have the LP's process use reserved and
   always get the capacity the LP's builds add (``topo_limits``), and blend
   windows on block feeds become grade caps as in ``rounding_stockpiles``.
   Resources no block uses are left out of TopoSort.

2. With every block's period fixed, one LP over all periods chooses each dug
   block's destination split, every process flow and, if the LP still has
   build variables, the builds as true binaries (a small HiGHS MIP):
   ``best_flows``. Its rows are the ``NetworkLP``'s own, taken from ``Y``
   (y space) at each block's period, so they can't drift from the LP's.

``check`` scores a result through the LP itself.
"""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from motherlode import rounding
from motherlode.rounding_stockpiles import schedule_to_lp

__all__ = ["best_schedule", "best_flows", "check", "schedule_to_lp", "topo_profit", "topo_limits"]


def _upper_rows(lp):
    """``(row, r, t)`` for each upper resource row."""
    return [(i, lab[1], lab[2]) for i, lab in enumerate(lp.labels) if lab[0] == "resource" and lab[3] > 0]


def topo_profit(lp, z, u, mu, profit, discount):
    """Destination profits for TopoSort: each block's own profit plus its
    outputs at the materials' (undiscounted) shadow prices, averaged over the
    periods weighted by how much of each the LP made then. Also returns the
    prices."""
    T, M = lp.num_periods, len(lp.network.materials)
    price_t = lp.material_prices(mu) / discount[None, :]  # undiscounted, (M, T)
    made, _, _ = lp.material_balance(z, u)
    weight = np.where(made.sum(axis=1, keepdims=True) > 1e-9, made, 1.0)
    price = (price_t * weight).sum(axis=1) / weight.sum(axis=1)
    out = np.array(np.asarray(profit, dtype=np.float64).reshape(lp.num_blocks, -1))
    for o in lp.network.outputs:
        out[:, o.destination] += price[o.material] * np.asarray(o.tonnes, dtype=np.float64)
    return out, price


def topo_limits(lp, u, upper, reserve_processes=True):
    """``upper`` with the capacity the LP's builds add (their share, so 0 or
    1 once builds are fixed) and, optionally, less the resources the LP's
    process flows use."""
    T, P = lp.num_periods, lp.num_processes
    nx = P * T
    u = np.asarray(u, dtype=np.float64)
    out = np.array(upper, dtype=np.float64)
    process_use = lp.F @ np.r_[u[:nx], np.zeros(len(u) - nx)]
    build_use = lp.F @ np.r_[np.zeros(nx), u[nx:]]  # negative: capacity added
    for row, r, t in _upper_rows(lp):
        if not np.isfinite(out[r, t]):
            continue
        out[r, t] -= build_use[row]
        if reserve_processes:
            out[r, t] -= process_use[row]
    return np.where(np.isfinite(upper), np.maximum(out, 0.0), upper)


def grade_caps(lp, z, uses, upper, slack):
    """Blend windows' block terms as TopoSort resources ("excess metal" for
    an upper bound, "missing metal" for a lower one), each capped at what the
    LP's solution planned, loosened by ``slack``; processes' inputs to the
    windows are left to step 2. Returns ``(uses, upper)`` with rows added."""
    T, E = lp.num_periods, len(uses)
    sent = lp.sent(z)
    extra, caps = [[] for _ in range(E)], []
    for w, blend in enumerate(lp.network.blends):
        if not blend.blocks:
            continue
        for sign, bound in ((+1, blend.upper), (-1, blend.lower)):
            bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), (T,))
            if not np.isfinite(bound).any():
                continue
            use = {e: np.zeros(lp.num_blocks) for e in range(E)}
            planned = np.zeros(T)
            for e, grade, q in blend.blocks:
                g, q = np.asarray(grade, dtype=np.float64), np.asarray(q, dtype=np.float64)
                harm = np.where(np.isfinite(bound)[:, None],
                                np.maximum(sign * (g[None, :] - bound[:, None]), 0.0) * q, 0.0)
                use[e] = use[e] + harm.max(axis=0)
                planned += sent[:, e, :] @ harm.max(axis=0)
            for e in range(E):
                extra[e].append(use[e])
            caps.append((1 + slack) * planned)
    if not caps:
        return uses, upper
    return [np.vstack([u, np.array(x)]) for u, x in zip(uses, extra)], np.vstack([upper, np.array(caps)])


def best_flows(lp, period, profit, discount, integral_builds=True, rtol=1e-9, time_limit=60.0):
    """The best destination splits, process flows and builds for a
    schedule's fixed block periods, over all periods at once. Variables:
    ``y[i, e]`` (dug block ``i``'s share sent to ``e``) and ``u``; rows: each
    dug block fully split, and every row of the LP, taken from ``lp.Y`` at
    each block's period. Builds are binary if ``integral_builds`` (a MIP),
    the rest continuous. Returns ``(split (blocks, E), u, value, status)``,
    or ``None`` for ``split`` if it has no solution."""
    nB, T, E = lp.num_blocks, lp.num_periods, lp.num_destinations
    profit = np.asarray(profit, dtype=np.float64).reshape(nB, E)
    dug = np.flatnonzero(period >= 0)
    n, p = len(dug), period[dug]
    nY, nu = n * E, len(lp.g)
    if nY + nu == 0:  # nothing dug and nothing else to decide
        short = float(np.minimum(lp.d, 0.0).min(initial=0.0))
        if short < -rtol:
            return None, None, -np.inf, "nothing dug, but the limits need something"
        return np.zeros((nB, E)), np.zeros(0), 0.0, "nothing to decide"
    columns = ((p[:, None] * E + np.arange(E)[None, :]) * nB + dug[:, None]).ravel()
    A = sp.hstack([lp.Y.tocsc()[:, columns], lp.F]).tocsr()
    b = lp.d + rtol * np.maximum(np.abs(lp.d), 1.0)
    split_rows = sp.csr_matrix((np.ones(nY), (np.repeat(np.arange(n), E), np.arange(nY))), shape=(n, nY + nu))
    c = -np.r_[(profit[dug] * discount[p][:, None]).ravel(), lp.g]
    lower = np.zeros(nY + nu)
    upper = np.r_[np.ones(nY), lp.u_upper]
    nbuild = len(lp.build_columns)
    if integral_builds and nbuild:
        integrality = np.zeros(nY + nu)
        integrality[nY + nu - nbuild:] = 1
        result = milp(
            c,
            constraints=[LinearConstraint(A, -np.inf, b), LinearConstraint(split_rows, 1.0, 1.0)],
            bounds=Bounds(lower, upper),
            integrality=integrality,
            options=dict(time_limit=time_limit, mip_rel_gap=1e-6),
        )
        ok = result.x is not None
        status = "optimal MIP" if result.status == 0 else f"MIP: {result.message}"
    else:
        result = linprog(c, A_ub=A, b_ub=b, A_eq=split_rows, b_eq=np.ones(n),
                         bounds=np.c_[lower, upper], method="highs")
        ok = result.status == 0
        status = "optimal" if ok else f"LP failed: {result.message}"
    if not ok:
        return None, None, -np.inf, status
    x = result.x
    split = np.zeros((nB, E))
    y = np.clip(x[:nY].reshape(n, E), 0.0, 1.0)
    split[dug] = y / np.maximum(y.sum(axis=1, keepdims=True), 1e-12)
    u = np.clip(x[nY:], 0.0, lp.u_upper)
    if nbuild and integral_builds:
        u[nu - nbuild:] = np.round(u[nu - nbuild:])
    return split, u, float(-result.fun), status


def check(lp, period, split, u, rtol=1e-6):
    """The schedule's value and worst row violation through the LP."""
    z = schedule_to_lp(lp, period, split)
    worst = lp.violation(z, u)
    scale = max(np.abs(lp.d).max(initial=0.0), 1.0)
    return dict(value=float(lp.objective(z, u)), violation=worst, feasible=worst <= rtol * scale, z=z)


def best_schedule(lp, z, u, mu, profit, uses, lower, upper, discount, block_arcs, elevation,
                  restarts=0, workers=None, log=print, cap_slacks=(0.05, 0.2)):
    """Round the BZ solution ``(z, u)`` (row duals ``mu``) of a
    ``NetworkLP`` to a block schedule (see the module docstring). ``profit``,
    ``uses``, ``lower`` and ``upper`` are those ``build_network_lp`` was
    given. Returns a ``rounding.Schedule`` with ``flow`` (the LP's ``u``:
    process flows, then builds) and ``variants`` added."""
    uses = [np.asarray(x, dtype=np.float64) for x in uses]
    X, sent = lp.dug_by(z), lp.sent(z)
    priced, price = topo_profit(lp, z, u, mu, profit, discount)
    if log:
        log("  material prices for TopoSort: " + ", ".join(
            f"{m.name} {v:,.2f}/t" for m, v in zip(lp.network.materials, price)))
    # TopoSort only sees resources the blocks use.
    used = np.flatnonzero(np.any([x.any(axis=1) for x in uses], axis=0))
    integral = bool(lp.build_columns)

    settings = []
    for reserve in (True, False):
        limits = topo_limits(lp, u, upper, reserve_processes=reserve)
        base = ([x[used] for x in uses], lower[used], limits[used])
        label = "transportation use reserved" if reserve else "full limits"
        if any(np.array_equal(base[2], s[3][2]) for s in settings):
            continue
        settings.append((label, priced, None, base))
        for slack in cap_slacks if any(b.blocks for b in lp.network.blends) else ():
            cap_uses, cap_upper = grade_caps(lp, z, base[0], base[2], slack)
            cap_lower = np.vstack([base[1], np.full((cap_upper.shape[0] - base[2].shape[0], lp.num_periods), -np.inf)])
            settings.append((f"{label}, grade caps +{slack:.0%}", priced, slack, (cap_uses, cap_lower, cap_upper)))

    best, variants = None, []
    for label, profits, _, (topo_uses, topo_lower, topo_upper) in settings:
        if log:
            log(f"TopoSort, {label}:")
        start = perf_counter()
        schedule = rounding.best_schedule(X, sent, profits, topo_uses, topo_lower, topo_upper, discount,
                                          block_arcs, elevation, restarts=restarts, workers=workers, log=log)
        if schedule is None:
            variants.append(dict(name=label, value=None, feasible=False))
            if log:
                log("  -> no feasible TopoSort schedule: skipped")
            continue
        split, flow, value, status = best_flows(lp, schedule.period, profit, discount, integral_builds=integral)
        if split is None:
            variants.append(dict(name=label, value=None, feasible=False))
            if log:
                log(f"  -> flows: {status}: skipped")
            continue
        result = check(lp, schedule.period, split, flow)
        name = f"{label}: {schedule.name}"
        variants.append(dict(name=name, value=result["value"], feasible=result["feasible"]))
        if log:
            log(f"  -> splits and flows re-optimised ({status}): value {result['value']:,.0f}, "
                f"max violation {result['violation']:.1e}  [{perf_counter() - start:.1f}s]")
        if result["feasible"] and (best is None or result["value"] > best.value):
            best = rounding.Schedule(period=schedule.period, rank=schedule.rank, split=split,
                                     value=result["value"], name=name)
            best.flow = flow
    if best is None:
        raise RuntimeError("no feasible schedule found")
    best.variants = variants
    return best
