# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Turn a BZ LP solution with stockpiles into a block schedule.

An extension of ``rounding.py`` (which it imports and leaves unchanged) for a
``bz_stockpiles.StockpileLP``. TopoSort walks blocks one period at a time, so
it can't see a stockpile's main effect: ore set aside now is milled in some
later period. So the rounding runs in two steps.

1. TopoSort (``rounding.best_schedule``, every variant and post-pass) with the
   stockpiles as ordinary destinations, and two hints from the LP:

   - a stockpiled block is worth what the LP earned per tonne it stockpiled,
     discounted back to when it went in (``effective_profit``), so TopoSort
     values it above waste and below milling it now;
   - optionally, each period's mill capacity is reduced by the reclaims the LP
     planned (``reserved_limits``), so the walk leaves them room.

   Each hint is tried on and off, and the best result kept. With the first
   off, TopoSort makes the schedule it would make from the same LP solution
   with no stockpiles, and step 2 can only add value to it (it may send any
   dug block to a stockpile). The first hint can mislead the greedy walk into
   stockpiling ore that was worth waiting for, which is why both are tried.
   TopoSort's result moves by about 0.1% with the LP solution it starts from,
   so on instances where the stockpile is worth less than that, compare runs
   with ``restarts``.

2. With every block's period fixed, one LP over all periods chooses each dug
   block's destination split and the reclaims (``best_reclaims``), with the
   true values, the full limits and the stockpile rows. The periods are
   linked through the inventory, so this replaces ``rounding.best_split``'s
   one LP per period. A block can always be sent to a destination that uses
   no more than the stockpile does (normally waste), so this LP is feasible.

``schedule_to_lp`` writes a schedule in the LP's variables, so
``StockpileLP.violation`` and ``StockpileLP.objective`` check it independently
of how it was made.

Not handled yet: ``rounding.polish`` (the sliding-window MIP), whose windows
would need the inventory carried between them.
"""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from motherlode import bz_stockpiles as bzs
from motherlode import rounding


def _all_destinations(lp, profit, uses):
    """The instance's destinations followed by the stockpiles': true profits
    ``(nB, E)`` and resource uses (one ``(R, nB)`` array per destination)."""
    nB = lp.num_blocks
    profit = np.asarray(profit, dtype=np.float64).reshape(nB, -1)
    profit_all = np.column_stack([profit] + [s.profit for s in lp.stockpiles])
    uses_all = [np.asarray(u, dtype=np.float64) for u in uses] + [np.asarray(s.use, dtype=np.float64) for s in lp.stockpiles]
    return profit_all, uses_all


def effective_profit(lp, z, u, profit, uses):
    """Profits for TopoSort, with each stockpile destination worth its own
    profit plus what its inflow earns on reclaim: ``inflow_b * value_k *
    ratio_k``, where ``ratio_k`` is what the LP's reclaims from ``k`` earned
    (discounted) over its stockpiled tonnes valued at ``value_k`` with the
    discount of the period they went in. Zero if the LP doesn't use the pile."""
    profit_all, _ = _all_destinations(lp, profit, uses)
    T, E0 = lp.num_periods, lp.num_base_destinations
    g = lp.g.reshape(lp.num_stockpiles, T)  # g[k, t] = discount[t] * value_k
    earned = (g * np.asarray(u).reshape(lp.num_stockpiles, T)).sum(axis=1)
    inflow = lp.inflow(z)
    ratios = []
    for k, s in enumerate(lp.stockpiles):
        stocked = (g[k] * inflow[k]).sum()  # value_k * sum_t discount[t] * inflow[k, t]
        ratio = earned[k] / stocked if stocked > 1e-9 * max(abs(earned[k]), 1.0) else 0.0
        ratios.append(float(np.clip(ratio, 0.0, 1.0)))
        profit_all[:, E0 + k] = s.profit + np.asarray(s.inflow) * s.value * ratios[-1]
    return profit_all, ratios


def reserved_limits(lp, u, upper):
    """``upper`` less the resources (normally mill tonnes) the LP's reclaims use
    in each period."""
    T = lp.num_periods
    reserve = sum(
        np.outer(np.asarray(s.reclaim_use, dtype=np.float64), u[k * T : (k + 1) * T])
        for k, s in enumerate(lp.stockpiles)
    )
    return np.where(np.isfinite(upper), np.maximum(upper - reserve, 0.0), upper)


def grade_caps(lp, z, uses_all, lower, upper, slack=0.0):
    """Blend windows as TopoSort resources. TopoSort only knows ``<=``
    limits on nonnegative uses, and a blend row's coefficients have both
    signs, so each bound becomes the part of it that hurts: for an upper
    bound ``hi`` a block sent to the window's destination uses
    ``max(g_b - hi, 0) * q_b`` ("excess metal"), for a lower bound ``lo``
    ``max(lo - g_b, 0) * q_b``, and each period's limit is what the LP's
    solution ``z`` planned of it. Returns ``(uses, lower, upper)`` with these
    rows appended, or the inputs unchanged without blend windows."""
    if not lp.blend_rows:
        return uses_all, lower, upper
    T, E = lp.num_periods, len(uses_all)
    sent = lp.sent(z)  # (T, E, nB)
    extra = [[] for _ in range(E)]
    caps = []
    for w, t_row, sign, _ in lp.blend_rows:
        if t_row:  # one resource per (window, bound), all periods
            continue
        b = lp.blends[w]
        bound = np.broadcast_to(
            np.asarray(b.upper if sign > 0 else b.lower, dtype=np.float64), (T,)
        )
        g, q = np.asarray(b.grade, dtype=np.float64), np.asarray(b.tonnes, dtype=np.float64)
        harm = np.maximum(sign * (g[None, :] - bound[:, None]), 0.0) * q  # (T, nB)
        # A per-period bound gives a per-period use; TopoSort's uses are
        # per block, so use the tightest period's (exact for scalar bounds).
        use = harm.max(axis=0)
        for e in range(E):
            extra[e].append(use if e == b.destination else np.zeros_like(use))
        caps.append((1 + slack) * (sent[:, b.destination, :] @ use))
    uses_ext = [np.vstack([u, np.array(x)]) for u, x in zip(uses_all, extra)]
    lower_ext = np.vstack([lower, np.full((len(caps), T), -np.inf)])
    upper_ext = np.vstack([upper, np.array(caps)])
    return uses_ext, lower_ext, upper_ext


def best_reclaims(lp, period, split, profit, uses, lower, upper, discount, rtol=1e-9):
    """The best destination splits and reclaims for a schedule's fixed block
    periods: one LP over all periods.

    Variables: ``y[i, e]`` (dug block ``i``'s fraction sent to ``e``, the
    stockpiles last) and ``u[k, t]``. Rows: each block fully split; each
    resource limit, reclaims included; the stockpile rows of
    ``bz_stockpiles.build_stockpile_lp`` (cumulative reclaim <= cumulative
    inflow, cumulative inflow - cumulative reclaim <= capacity); and its
    blend windows (``blend_rows``). Returns
    ``(split, reclaim (K, T), value, status)``; if the LP fails, ``split``
    sends stockpile shares to the destination that uses no more than the
    stockpile, with no reclaims."""
    profit_all, uses_all = _all_destinations(lp, profit, uses)
    nB, T, K, E0 = lp.num_blocks, lp.num_periods, lp.num_stockpiles, lp.num_base_destinations
    E, R = profit_all.shape[1], uses_all[0].shape[0]
    dug = np.flatnonzero(period >= 0)
    n, p = len(dug), period[dug]
    nY, nU = n * E, K * T
    i_all = np.arange(n)

    c = -np.r_[(profit_all[dug] * discount[p][:, None]).ravel(), lp.g]

    # Each block fully split.
    A_eq = sp.csr_matrix(
        (np.ones(nY), (np.repeat(i_all, E), np.arange(nY))), shape=(n, nY + nU)
    )

    # Resource use in each (resource, period), reclaims included.
    rows, cols, vals = [], [], []
    for r in range(R):
        for e in range(E):
            q = uses_all[e][r, dug]
            nz = q != 0
            rows.append(r * T + p[nz])
            cols.append(i_all[nz] * E + e)
            vals.append(q[nz])
        for k, s in enumerate(lp.stockpiles):
            q = float(np.asarray(s.reclaim_use)[r])
            if q:
                rows.append(r * T + np.arange(T))
                cols.append(nY + k * T + np.arange(T))
                vals.append(np.full(T, q))
    use = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(R * T, nY + nU)
    )
    up, lo = upper.ravel(), lower.ravel()
    fin_up, fin_lo = np.isfinite(up), np.isfinite(lo)

    # Stockpile rows, as in build_stockpile_lp.
    rows, cols, vals = [], [], []
    for k, s in enumerate(lp.stockpiles):
        q = np.asarray(s.inflow, dtype=np.float64)[dug]
        nz = q != 0
        rows.append(k * T + p[nz])
        cols.append(i_all[nz] * E + E0 + k)
        vals.append(q[nz])
    inflow = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nU, nY + nU)
    )
    cumulative = sp.kron(sp.identity(K), sp.csr_matrix(np.tril(np.ones((T, T))))).tocsr()
    cum_in = cumulative @ inflow
    cum_out = sp.hstack([sp.csr_matrix((nU, nY)), cumulative]).tocsr()
    caps = np.repeat([s.capacity for s in lp.stockpiles], T)
    finite = np.isfinite(caps)

    blend = blend_rows(lp, dug, p, E, nY)
    A_ub = sp.vstack(
        [use[fin_up], -use[fin_lo], cum_out - cum_in, (cum_in - cum_out)[finite], blend]
    ).tocsc()
    b_ub = np.r_[
        up[fin_up] + rtol * np.abs(up[fin_up]),
        -lo[fin_lo] + rtol * np.abs(lo[fin_lo]),
        np.zeros(nU),
        caps[finite],
        np.zeros(blend.shape[0]),
    ]
    bounds = np.c_[np.r_[np.zeros(nY), np.zeros(nU)], np.r_[np.ones(nY), lp.u_upper]]
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(n), bounds=bounds, method="highs")

    if result.status == 0:
        new_split = np.zeros((nB, E))  # undug blocks: no split
        y = np.clip(result.x[:nY].reshape(n, E), 0.0, 1.0)
        new_split[dug] = y / np.maximum(y.sum(axis=1, keepdims=True), 1e-12)
        reclaim = np.clip(result.x[nY:], 0.0, lp.u_upper).reshape(K, T)
        return new_split, reclaim, float(-result.fun), "optimal"
    # Fallback: stockpile shares to a destination using no more resources.
    new_split = split.copy()
    for k, s in enumerate(lp.stockpiles):
        spare = [e for e in range(E0) if (uses_all[e] <= np.asarray(s.use) + 1e-12).all()]
        if spare:
            new_split[:, spare[0]] += new_split[:, E0 + k]
            new_split[:, E0 + k] = 0.0
    value = float((profit_all[dug] * new_split[dug] * discount[p][:, None]).sum())
    return new_split, np.zeros((K, T)), value, f"LP failed ({result.message}); stockpiles unused"


def blend_rows(lp, dug, p, E, nY):
    """The LP's ``BlendWindow`` rows (``<= 0``) in ``best_reclaims``'
    variables: the blocks ``dug``, dug in periods ``p``, with ``y[i, e]`` at
    column ``i * E + e`` and ``u[k, t]`` at ``nY + k * T + t``. Sending a
    block to waste and reclaiming nothing empties the feed, which satisfies
    every row, so they keep the LP feasible."""
    T, K, n = lp.num_periods, lp.num_stockpiles, len(dug)
    rows, cols, vals = [], [], []
    for row, (w, t, sign, _) in enumerate(lp.blend_rows):
        b = lp.blends[w]
        bound = np.broadcast_to(
            np.asarray(b.upper if sign > 0 else b.lower, dtype=np.float64), (T,)
        )[t]
        at = np.flatnonzero(p == t)
        q = np.asarray(b.tonnes, dtype=np.float64)[dug[at]]
        g = np.asarray(b.grade, dtype=np.float64)[dug[at]]
        nz = q != 0
        rows.append(np.full(int(nz.sum()), row))
        cols.append(at[nz] * E + b.destination)
        vals.append(sign * (g[nz] - bound) * q[nz])
        pile_grade = bzs._pile_grades(b, K)
        for k, s in enumerate(lp.stockpiles):
            if s.feeds == b.destination:
                rows.append([row])
                cols.append([nY + k * T + t])
                vals.append([sign * (pile_grade[k] - bound)])
    m = len(lp.blend_rows)
    if not m:
        return sp.csr_matrix((0, nY + K * T))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(m, nY + K * T),
    )


def schedule_to_lp(lp, period, split):
    """A schedule in the LP's variables: ``z[layer(t, e), b]`` is 1 for
    periods after ``b``'s, and in ``b``'s period the share of ``b`` sent to
    destinations ``<= e``."""
    nB, T, E = lp.num_blocks, lp.num_periods, lp.num_destinations
    full = np.zeros((T * E, nB))
    shares = np.cumsum(split, axis=1).T  # (E, nB)
    dug = period >= 0
    for t in range(T):
        at = period == t
        full[t * E : (t + 1) * E, at] = shares[:, at]
        full[t * E : (t + 1) * E, dug & (period < t)] = 1.0
    full = full.ravel()
    if np.abs(full[~lp.keep]).max(initial=0.0) > 1e-9:
        raise ValueError("the schedule uses variables the LP fixed at zero")
    return full[lp.keep]


def check(lp, period, split, reclaim, rtol=1e-6):
    """Independent check through the LP: the schedule's value and its worst
    violation of any LP row (resources, stockpiles, blend windows, precedence), absolute and
    relative to the largest limit."""
    z = schedule_to_lp(lp, period, split)
    u = np.asarray(reclaim).ravel()
    worst = lp.violation(z, u)
    scale = max(np.abs(lp.d).max(initial=0.0), 1.0)
    return dict(value=float(lp.objective(z, u)), violation=worst, feasible=worst <= rtol * scale, z=z, u=u)


def best_schedule(lp, z, u, profit, uses, lower, upper, discount, block_arcs, elevation,
                  restarts=0, workers=None, log=print, cap_slacks=(0.0, 0.05, 0.1, 0.2)):
    """Round the BZ solution ``(z, u)`` of a ``StockpileLP`` to a block
    schedule with stockpiles (see the module docstring). ``profit`` and
    ``uses`` are the instance's own destinations, as passed to
    ``build_stockpile_lp``; ``elevation`` is the blocks' z coordinate.

    Returns a ``rounding.Schedule`` whose ``split`` covers every destination
    (stockpiles last), with ``reclaim`` (stockpiles, periods) and ``variants``
    (each try's name and value) added. ``cap_slacks``: the slacks of the
    grade-cap variants tried when the LP has blend windows."""
    X, sent = lp.dug_by(z), lp.sent(z)
    rounding_profit, ratios = effective_profit(lp, z, u, profit, uses)
    _, uses_all = _all_destinations(lp, profit, uses)
    if log:
        log("  stockpile value used by TopoSort: " + ", ".join(
            f"{s.name} {s.value * r:,.2f}/t ({r:.0%} of {s.value:,.2f} after discounting)"
            for s, r in zip(lp.stockpiles, ratios)))

    # The settings tried: stockpiles valued from the LP, or as their own
    # profit only (so TopoSort makes the schedule it would without them; the
    # final LP then adds the stockpiles to it, so the result is never worse
    # than having none), each with and without mill capacity reserved for the
    # LP's reclaims. Settings identical to an earlier one are skipped.
    plain_profit, _ = _all_destinations(lp, profit, uses)
    reserved = reserved_limits(lp, u, upper)
    # With blend windows, each setting is also tried with the LP's grade
    # caps (``grade_caps``) as extra TopoSort resources, loosened by each of
    # ``cap_slacks``: caps exactly at the LP's fractional plan are too tight
    # for the greedy walk (on newman1 with a 1.6-1.7 window, slack 0 lost 3%
    # against no caps, 0.1 gained 1.2%, 0.3 nothing), so several are tried.
    caps = [(None, uses_all, lower, None)]
    for slack in cap_slacks if lp.blend_rows else ():
        caps.append((slack, *grade_caps(lp, z, uses_all, lower, upper, slack=slack)))
    settings = []
    for value_label, profits in (("LP stockpile value", rounding_profit), ("stockpile as waste", plain_profit)):
        for limit_label, limits in (("mill reserved for LP reclaims", reserved), ("full mill", upper)):
            if any(np.array_equal(profits, p) and np.array_equal(limits, l) for _, p, l, _ in settings):
                continue
            for slack, cap_uses, cap_lower, cap_upper in caps:
                label = f"{value_label}, {limit_label}" + (
                    "" if slack is None else f", grade caps +{slack:.0%}"
                )
                if slack is not None:
                    limits_used = np.vstack([limits, cap_upper[len(limits):]])
                else:
                    limits_used = limits
                settings.append((label, profits, limits, (cap_uses, cap_lower, limits_used)))

    best, variants = None, []
    for label, profits, _, (topo_uses, topo_lower, topo_upper) in settings:
        if log:
            log(f"TopoSort, {label}:")
        start = perf_counter()
        schedule = rounding.best_schedule(
            X, sent, profits, topo_uses, topo_lower, topo_upper, discount, block_arcs, elevation,
            restarts=restarts, workers=workers, log=log,
        )
        if schedule is None:
            variants.append(dict(name=label, value=None, feasible=False))
            if log:
                log("  -> no feasible TopoSort schedule with these settings: skipped")
            continue
        split, reclaim, value, status = best_reclaims(
            lp, schedule.period, schedule.split, profit, uses, lower, upper, discount
        )
        result = check(lp, schedule.period, split, reclaim)
        name = f"{label}: {schedule.name}"
        variants.append(dict(name=name, value=result["value"], feasible=result["feasible"]))
        if log:
            log(f"  -> splits and reclaims re-optimised ({status}): value {result['value']:,.0f}, "
                f"reclaimed {reclaim.sum():,.0f} t, max violation {result['violation']:.1e}  "
                f"[{perf_counter() - start:.1f}s]")
        if result["feasible"] and (best is None or result["value"] > best.value):
            best = rounding.Schedule(period=schedule.period, rank=schedule.rank, split=split,
                                     value=result["value"], name=name)
            best.reclaim = reclaim
    if best is None:
        raise RuntimeError("no feasible schedule found")
    best.variants = variants
    return best
