"""BZ for open-pit mine scheduling with stockpiles.

An extension of ``bz.py`` (which it imports and leaves unchanged) to linear,
fixed-grade stockpiles: ore sent to a stockpile can be reclaimed in a later
period, and each tonne reclaimed is worth a fixed amount. (Stockpiles whose
reclaimed grade is the running average of what went in are bilinear, so not
an LP; grade-binned stockpiles, one per grade band, are the usual linear
stand-in.)

Sending a block to stockpile ``k`` is one more destination in
``bz.build_schedule_lp``, so the precedence structure, and with it BZ's
max-closure pricing, is unchanged. Reclaiming is not a block decision, so it
gets its own continuous variables ``u[k * T + t]`` (tonnes reclaimed from
``k`` in period ``t``). The inventory is eliminated, which keeps every
constraint a ``<=`` row, as in ``bz``:

- no negative inventory: cumulative reclaim - cumulative inflow <= 0;
- capacity: cumulative inflow - cumulative reclaim <= capacity;
- the existing resource rows (mill tonnes, ...) also count what is reclaimed.

The LP is then ``max costᵀz + gᵀu s.t. D z + F u <= d``, the precedences on
``z``, ``0 <= z <= 1`` and ``0 <= u <= u_upper``. There are only (stockpiles x
periods) reclaim variables, so BZ's master holds them as explicit columns
next to its group variables, and the pricing problem, over ``z`` alone, is
still a max closure. Reclaims enter the pricing bound in closed form: each
sits at whichever bound its reduced cost favours.

Run it as a script for a demo on MineLib's newman1 PCPSP with a synthetic
low-grade stockpile:

    python bz_stockpiles.py [name] [data directory] [--capacity 0 2e6 inf] [--mill-scale 0.6] [--crude]
                             [--max-flow ortools|pseudoflow|gpu] [--master-buckets 1]
                             [--no-pit-reduction] [--pricing-memory 0.5]

On newman1 as published the pit is mined out in three periods with mining,
not the mill, the binding limit, so a stockpile is never worth using;
``--mill-scale`` shrinks the mill limits so that it is.

``--crude`` trades accuracy for speed, as in ``minelib_bz.py``: Jaddle in
float32, looser master and BZ gap tolerances, no crossover of the master
solutions, and only the fast per-period pricing (never the exact max flow),
so the LP value is approximate and the bound looser.

The LP is then rounded to a block schedule with stockpiles
(``rounding_stockpiles.py``; ``--no-schedule`` skips it, ``--restarts N``
adds randomised TopoSort passes). Each capacity writes an LP viewer page and
a schedule viewer page to the mine's folder. HiGHS solves the full LP as a
reference only when it is small (``--highs always|never`` overrides).

To save memory, the blocks outside the ultimate pit are dropped when that
can't change the LP (``--no-pit-reduction`` keeps them), the block LP and
the pricing solvers are built once for all capacities, and every capacity is
solved by BZ before any is rounded, so the rounding never shares memory with
the pricing solvers. ``--pricing-memory`` caps the free memory the pricing
solvers may take.
"""

from dataclasses import dataclass, field, fields
from time import perf_counter

import numpy as np
import scipy.sparse as sp

import jaddle.jaddle_linear as jl

import bz


@dataclass
class Stockpile:
    """A fixed-grade stockpile.

    ``profit`` (blocks,) is the undiscounted profit of sending a block to the
    stockpile (normally minus its mining cost; the value comes on reclaim),
    and ``use`` (resources, blocks) the resources that uses (normally just
    mining tonnes). ``inflow`` (blocks,) is the tonnes a block adds to the
    pile: zero for blocks the pile doesn't take, which then behave like waste
    if sent there. ``value`` is the undiscounted profit per tonne reclaimed,
    and ``reclaim_use`` (resources,) the resources a reclaimed tonne uses
    (normally one tonne of mill capacity). ``capacity`` limits the inventory;
    ``reclaim_limit`` (scalar or (periods,)) limits each period's reclaim and
    must be finite, for BZ's bound. ``feeds`` is the destination its
    reclaimed ore is fed to, for the ``BlendWindow`` rows on that destination
    (``None``: it counts in none)."""

    profit: np.ndarray
    use: np.ndarray
    inflow: np.ndarray
    value: float
    reclaim_use: np.ndarray
    reclaim_limit: object
    capacity: float = np.inf
    name: str = "stockpile"
    feeds: int = None


@dataclass
class BlendWindow:
    """A grade window on one destination's feed (a product spec):
    ``lower[t] <= feed grade in period t <= upper[t]``, where the feed is the
    blocks sent to ``destination`` that period plus what is reclaimed from the
    stockpiles that feed it, and its grade is the tonnage-weighted average of
    ``grade`` (blocks,) and the piles' ``pile_grade`` (stockpiles,).
    ``tonnes`` (blocks,) is each block's tonnage. The piles are fixed-grade,
    so each bound is a linear row, ``sum (grade - bound) * tonnes <= 0`` (or
    ``>= 0``), which an empty feed always satisfies. ``lower`` and ``upper``
    are scalars or (periods,); infinite where absent. Several attributes
    (Fe, SiO2, ...) are several windows."""

    destination: int
    grade: np.ndarray
    tonnes: np.ndarray
    pile_grade: np.ndarray = None
    lower: object = -np.inf
    upper: object = np.inf
    name: str = "grade"


@dataclass
class StockpileLP(bz.ScheduleLP):
    """``bz.ScheduleLP`` plus reclaim variables ``u``.

    ``D`` and ``d`` hold the schedule's resource rows (the first
    ``num_base_rows``) followed by the stockpile rows; ``F`` holds the reclaim
    variables' coefficients in all of them. ``inflow_rows`` (stockpiles x
    periods, n) gives each stockpile's inflow in each period. Destinations
    ``num_base_destinations`` and up are the stockpiles."""

    F: sp.csr_matrix = None
    g: np.ndarray = None
    u_upper: np.ndarray = None
    inflow_rows: sp.csr_matrix = None
    num_base_rows: int = 0
    num_base_destinations: int = 0
    stockpiles: list = field(default_factory=list)
    blends: list = field(default_factory=list)
    blend_rows: list = field(default_factory=list)  # (window, period, sign, row)

    @property
    def num_stockpiles(self):
        return len(self.stockpiles)

    def objective(self, z, u):
        return self.cost @ z + self.g @ u

    def inflow(self, z):
        """Tonnes into each stockpile in each period, ``(stockpiles, periods)``."""
        return (self.inflow_rows @ z).reshape(self.num_stockpiles, self.num_periods)

    def reclaim(self, u):
        """Tonnes reclaimed from each stockpile in each period."""
        return np.asarray(u).reshape(self.num_stockpiles, self.num_periods)

    def inventory(self, z, u):
        """Each stockpile's inventory at the end of each period."""
        return np.cumsum(self.inflow(z) - self.reclaim(u), axis=1)

    def feed(self, z, u):
        """Feed tonnes and average grade of each blend window in each period,
        two ``(windows, periods)`` arrays (grade NaN where nothing is fed)."""
        W, T = len(self.blends), self.num_periods
        tonnes, metal = np.zeros((W, T)), np.zeros((W, T))
        if not W:
            return tonnes, metal
        sent, reclaim = self.sent(z), self.reclaim(u)
        for w, b in enumerate(self.blends):
            y = sent[:, b.destination, :]
            tonnes[w] = y @ b.tonnes
            metal[w] = y @ (b.tonnes * b.grade)
            for k, s in enumerate(self.stockpiles):
                if s.feeds == b.destination:
                    tonnes[w] += reclaim[k]
                    metal[w] += reclaim[k] * _pile_grades(b, self.num_stockpiles)[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            return tonnes, np.where(tonnes > 1e-3, metal / tonnes, np.nan)  # < 1 kg: none

    def violation(self, z, u):
        """Largest violation of any constraint (resource, stockpile or
        precedence)."""
        rows = np.maximum(self.D @ z + self.F @ u - self.d, 0.0)
        prec = np.maximum(z[self.arcs[:, 0]] - z[self.arcs[:, 1]], 0.0)
        return max(rows.max(initial=0.0), prec.max(initial=0.0))

    def full_lp(self):
        """The whole LP over ``[z, u]`` in Jaddle's minimisation form."""
        n, m, nu = self.n, len(self.arcs), len(self.g)
        P = _precedence_rows(self.arcs, n)
        return jl.LP(
            c=-np.r_[self.cost, self.g],
            A_eq=sp.csc_matrix((0, n + nu)),
            b_eq=np.zeros(0),
            A_ineq=sp.bmat(
                [[self.D, self.F], [P, sp.csr_matrix((m, nu))]], format="csc"
            ),
            b_ineq=np.r_[self.d, np.zeros(m)],
            lower_bounds=np.zeros(n + nu),
            upper_bounds=np.r_[np.ones(n), self.u_upper],
        )


_precedence_rows = bz._precedence_rows


def _pile_grades(blend, K):
    if blend.pile_grade is None:
        return np.zeros(K)
    grades = np.asarray(blend.pile_grade, dtype=np.float64).ravel()
    if len(grades) != K:
        raise ValueError(f"{blend.name}: {len(grades)} pile grades for {K} stockpiles")
    return grades


def blend_matrices(base, stockpiles, blends):
    """The ``BlendWindow`` rows of ``build_stockpile_lp``: ``D``, ``F`` and
    the row labels ``(window, period, sign, row)``; ``d`` is zero. With
    ``y[b, e, t] = z[layer] - z[layer - 1]`` the window's upper bound in
    period ``t`` is ``sum_b (g_b - hi) q_b y[b, e, t] + sum_k (g_k - hi)
    u[k, t] <= 0`` over the piles ``k`` feeding ``e``; the lower bound is the
    same with the sign flipped."""
    nB, T, E = base.num_blocks, base.num_periods, base.num_destinations
    K = len(stockpiles)
    rows, cols, vals, f_rows, f_cols, f_vals, labels = [], [], [], [], [], [], []
    for w, b in enumerate(blends):
        e = b.destination
        if not 0 <= e < E:
            raise ValueError(f"{b.name}: no destination {e}")
        grade = np.asarray(b.grade, dtype=np.float64)
        q = np.asarray(b.tonnes, dtype=np.float64)
        support = np.flatnonzero(q)
        pile_grade = _pile_grades(b, K)
        feeding = [k for k, s in enumerate(stockpiles) if s.feeds == e]
        lower = np.broadcast_to(np.asarray(b.lower, dtype=np.float64), (T,))
        upper = np.broadcast_to(np.asarray(b.upper, dtype=np.float64), (T,))
        for t in range(T):
            for sign, bound in ((+1, upper[t]), (-1, lower[t])):
                if not np.isfinite(bound):
                    continue
                row = len(labels)
                coef = sign * (grade[support] - bound) * q[support]
                layer = t * E + e
                rows += [np.full(len(support), row)]
                cols += [layer * nB + support]
                vals += [coef]
                if layer > 0:
                    rows += [np.full(len(support), row)]
                    cols += [(layer - 1) * nB + support]
                    vals += [-coef]
                for k in feeding:
                    f_rows.append(row)
                    f_cols.append(k * T + t)
                    f_vals.append(sign * (pile_grade[k] - bound))
                labels.append((w, t, sign, row))
    m = len(labels)
    D = sp.csr_matrix(
        (
            np.concatenate(vals) if vals else np.zeros(0),
            (
                np.concatenate(rows) if rows else np.zeros(0, int),
                np.concatenate(cols) if cols else np.zeros(0, int),
            ),
        ),
        shape=(m, nB * base.num_layers),
    )
    D.sum_duplicates()
    F = sp.csr_matrix((f_vals, (f_rows, f_cols)), shape=(m, K * T))
    return D[:, base.keep].tocsr(), F, labels


def stockpile_base_lp(
    profit,
    block_arcs,
    uses,
    lower,
    upper,
    discount,
    stockpiles,
    keep_blocks=None,
    earliest=None,
):
    """The block part of ``build_stockpile_lp``: ``bz.build_schedule_lp``
    with each stockpile as one more destination. It depends on the
    stockpiles only through their ``profit`` and ``use``, not their
    capacities, so one base (with its precedence arcs, the LP's largest
    array) serves every capacity (``build_stockpile_lp(..., base=)``)."""
    profit = np.asarray(profit, dtype=np.float64)
    profit = profit.reshape(len(profit), -1)
    uses = list(uses) if isinstance(uses, (list, tuple)) else [uses]
    return bz.build_schedule_lp(
        np.column_stack([profit] + [s.profit for s in stockpiles]),
        block_arcs,
        uses + [np.asarray(s.use) for s in stockpiles],
        lower,
        upper,
        discount,
        keep_blocks=keep_blocks,
        earliest=earliest,
    )


def build_stockpile_lp(
    profit,
    block_arcs,
    uses,
    lower,
    upper,
    discount,
    stockpiles,
    keep_blocks=None,
    earliest=None,
    base=None,
    blends=(),
):
    """Build the scheduling LP with stockpiles.

    The arguments are those of ``bz.build_schedule_lp`` (``profit`` as
    (blocks, destinations), ``uses`` one (resources, blocks) array per
    destination) plus the ``Stockpile`` list, whose destinations are appended
    after the instance's own. ``base``: the ``stockpile_base_lp`` for the
    same arguments, to reuse (its arrays are shared, not copied); the
    stockpiles may differ from the ones it was built for in everything but
    ``profit`` and ``use``. ``blends``: ``BlendWindow`` grade windows,
    appended as the last rows (``StockpileLP.blend_rows``)."""
    profit = np.asarray(profit, dtype=np.float64)
    nB, T = len(profit), len(discount)
    profit = profit.reshape(nB, -1)
    E0, K = profit.shape[1], len(stockpiles)
    if base is None:
        base = stockpile_base_lp(
            profit,
            block_arcs,
            uses,
            lower,
            upper,
            discount,
            stockpiles,
            keep_blocks=keep_blocks,
            earliest=earliest,
        )
    elif base.num_destinations != E0 + K or base.num_blocks != nB:
        raise ValueError("base was built for different destinations or blocks")
    E, L, n, nu = E0 + K, T * E0 + T * K, base.n, K * T

    # Inflow of pile k in period t: inflow_b * (z[layer(t, e)] - z[layer(t, e) - 1])
    # with e its destination. e >= 1, so the previous layer is in the same period.
    rows, cols, vals = [], [], []
    for k, s in enumerate(stockpiles):
        q = np.asarray(s.inflow, dtype=np.float64)
        support = np.flatnonzero(q)
        for t in range(T):
            layer = t * E + E0 + k
            row = k * T + t
            rows += [np.full(len(support), row)] * 2
            cols += [layer * nB + support, (layer - 1) * nB + support]
            vals += [q[support], -q[support]]
    inflow_rows = sp.csr_matrix(
        (
            np.concatenate(vals) if vals else np.zeros(0),
            (
                np.concatenate(rows) if rows else np.zeros(0, int),
                np.concatenate(cols) if cols else np.zeros(0, int),
            ),
        ),
        shape=(nu, nB * L),
    )[:, base.keep].tocsr()

    # Cumulative sums over periods, one block per pile.
    cumulative = sp.kron(sp.identity(K), sp.csr_matrix(np.tril(np.ones((T, T)))))
    cum_in = (cumulative @ inflow_rows).tocsr()
    # (A) cum reclaim - cum inflow <= 0, and (B) cum inflow - cum reclaim <= cap
    # for the piles with a finite capacity.
    finite = np.repeat([np.isfinite(s.capacity) for s in stockpiles], T)
    caps = np.repeat([s.capacity for s in stockpiles], T)
    D_stock = sp.vstack([-cum_in, cum_in[finite]])
    F_stock = sp.vstack([cumulative, -cumulative.tocsr()[finite]])
    d_stock = np.r_[np.zeros(nu), caps[finite]]

    # Reclaimed tonnes count in the resource rows, with each row's sign.
    rows, cols, vals = [], [], []
    for i, (r, t, sign) in enumerate(base.capacity_rows):
        for k, s in enumerate(stockpiles):
            coefficient = sign * np.asarray(s.reclaim_use, dtype=np.float64)[r]
            if coefficient:
                rows.append(i)
                cols.append(k * T + t)
                vals.append(coefficient)
    F_base = sp.csr_matrix((vals, (rows, cols)), shape=(len(base.d), nu))

    u_upper = np.concatenate(
        [
            np.broadcast_to(np.asarray(s.reclaim_limit, dtype=np.float64), (T,))
            for s in stockpiles
        ]
    )
    if not np.isfinite(u_upper).all():
        raise ValueError("reclaim limits must be finite")
    g = np.concatenate([discount * s.value for s in stockpiles])

    D_blend, F_blend, blend_rows = blend_matrices(base, stockpiles, blends)
    first_blend = len(base.d) + len(d_stock)
    blend_rows = [(w, t, sign, first_blend + r) for w, t, sign, r in blend_rows]

    values = {f.name: getattr(base, f.name) for f in fields(base)}
    values.update(
        D=sp.vstack([base.D, D_stock, D_blend]).tocsr(),
        d=np.r_[base.d, d_stock, np.zeros(len(blend_rows))],
    )
    return StockpileLP(
        **values,
        F=sp.vstack([F_base, F_stock, F_blend]).tocsr(),
        g=g,
        u_upper=u_upper,
        inflow_rows=inflow_rows,
        num_base_rows=len(base.d),
        num_base_destinations=E0,
        stockpiles=list(stockpiles),
        blends=list(blends),
        blend_rows=blend_rows,
    )


def solve_master(lp, part, crossover=False, previous=None, pad=True, **tolerance):
    """BZ's master with reclaims: ``z = lam[part]`` and the reclaim variables
    ``u`` as explicit columns. Returns ``z``, ``u``, the duals of ``D z + F u
    <= d``, the number of groups and the state for warm-starting the next
    master (``previous``, as in ``bz.solve_master``; ``pad`` too)."""
    num_groups, nu = int(part.max()) + 1, len(lp.g)
    group_arcs = bz.group_arcs(lp.arcs, part, num_groups)
    m = len(group_arcs)
    P = _precedence_rows(group_arcs, num_groups)
    master = jl.LP(
        c=-np.r_[np.bincount(part, weights=lp.cost, minlength=num_groups), lp.g],
        A_eq=sp.csc_matrix((0, num_groups + nu)),
        b_eq=np.zeros(0),
        A_ineq=sp.bmat(
            [
                [bz.group_columns(lp.D, part, num_groups), lp.F],
                [P, sp.csr_matrix((m, nu))],
            ],
            format="csc",
        ),
        b_ineq=np.r_[lp.d, np.zeros(m)],
        lower_bounds=np.zeros(num_groups + nu),
        upper_bounds=np.r_[np.ones(num_groups), lp.u_upper],
    )
    initial = None
    if previous is not None:
        primal, dual = bz.master_warm_start(part, previous)
        initial = bz.SaddleState(
            primal=primal, dual_ineq=np.r_[dual, np.zeros(m)], dual_eq=None
        )
    solution = bz.solve_lp(
        master, initial=initial, pad=pad, crossover=crossover, **tolerance
    )
    primal = solution.primal
    lam, u = primal[:num_groups], np.clip(primal[num_groups:], 0.0, lp.u_upper)
    dual = solution.dual_ineq[: len(lp.d)]
    state = dict(part=part, lam=lam, extra=u, dual=dual)
    return lam[part], u, np.maximum(dual, 0.0), num_groups, state


def reclaim_bound(lp, mu):
    """``max_u (g - Fᵀmu)ᵀu`` over ``0 <= u <= u_upper``."""
    return np.maximum(lp.g - lp.F.T @ mu, 0.0) @ lp.u_upper


def run_bz(
    lp,
    part,
    pricing,
    master_tolerance,
    gap_tolerance=1e-4,
    max_iterations=60,
    crossover=False,
    exact_pricing=True,
    pad_master=True,
    warm_start_master=True,
    log=print,
):
    """``bz.run_bz`` for a ``StockpileLP``: the same loop, but the master also
    chooses the reclaims, and the upper bound is ``max_z (cost - Dᵀmu)ᵀz +
    max_u (g - Fᵀmu)ᵀu + muᵀd``. Returns ``z``, ``u``, ``mu``, the bounds,
    the history and ``priced``: each priced ``(mu, bound on max_z (cost -
    Dᵀmu)ᵀz)``, so the bound can be re-evaluated for another ``d``, ``g`` or
    ``u_upper`` (another right-hand side) without pricing again."""
    exact = getattr(pricing, "exact", None) if exact_pricing else None
    log(
        f"{'iter':>4} {'lower':>15} {'upper':>15} {'gap':>9} {'groups':>7} {'pricing':>8} {'master':>8}"
    )
    start = perf_counter()
    z, u, mu, num_groups, state = solve_master(
        lp, part, crossover=crossover, pad=pad_master, **master_tolerance
    )
    lower, upper = lp.objective(z, u), np.inf
    history = [dict(lower=lower, upper=np.nan, groups=num_groups)]
    priced = []
    log(
        f"{0:4d} {lower:15,.1f} {'':>15} {'':>9} {num_groups:7d} {'':>8} {perf_counter() - start:7.2f}s"
    )
    for iteration in range(1, max_iterations + 1):
        start = perf_counter()
        w = lp.cost - lp.D.T @ mu
        rest = mu @ lp.d + reclaim_bound(lp, mu)
        y, y_value, y_bound = pricing(w)
        upper = min(upper, y_bound + rest)
        gap = (upper - lower) / abs(upper)
        new_part = bz.refine(part, y) if gap >= gap_tolerance else part
        marker = " "
        if exact is not None and gap >= gap_tolerance:
            hopeful = (y_value + rest - lower) / abs(upper) < gap_tolerance
            loose = y_bound - y_value > 0.25 * (upper - lower)
            if hopeful or loose or new_part.max() == part.max():
                y, y_value, y_bound = exact(w)
                upper = min(upper, y_bound + rest)
                gap = (upper - lower) / abs(upper)
                new_part = bz.refine(part, y) if gap >= gap_tolerance else part
                marker = "*"
        priced.append((mu, y_bound))
        pricing_time = perf_counter() - start
        if gap < gap_tolerance:
            history.append(dict(lower=lower, upper=upper, groups=num_groups))
            log(
                f"{iteration:4d} {lower:15,.1f} {upper:15,.1f} {gap:9.2e} {num_groups:7d} "
                f"{pricing_time:7.2f}s{marker}"
            )
            break
        if new_part.max() == part.max():
            log("The pricing schedule is already in the master's span: stopping.")
            break
        part = new_part
        start = perf_counter()
        z_new, u_new, mu, num_groups, state = solve_master(
            lp,
            part,
            crossover=crossover,
            previous=state if warm_start_master else None,
            pad=pad_master,
            **master_tolerance,
        )
        master_time = perf_counter() - start
        if lp.objective(z_new, u_new) > lower:
            z, u, lower = z_new, u_new, lp.objective(z_new, u_new)
        gap = (upper - lower) / abs(upper)
        history.append(dict(lower=lower, upper=upper, groups=num_groups))
        log(
            f"{iteration:4d} {lower:15,.1f} {upper:15,.1f} {gap:9.2e} {num_groups:7d} "
            f"{pricing_time:7.2f}s{marker}{master_time:7.2f}s"
        )
        if gap < gap_tolerance:
            break
    return dict(z=z, u=u, mu=mu, lower=lower, upper=upper, history=history, part=part, priced=priced)


def margin_per_tonne(profit, uses):
    """Each block's mill margin per tonne, ``(mill profit - waste profit) /
    tonnes`` (0 for blocks with no tonnes), for a two-destination MineLib
    PCPSP with resource 0 mining tonnes. With the usual block value
    ``price * recovery * grade * tonnes - cost * tonnes`` it is an affine
    function of grade, so a window on it is a grade window in other units."""
    mill_use = [u[1:].sum() for u in uses]
    if len(uses) != 2 or min(mill_use) != 0 or max(mill_use) == 0:
        raise ValueError("expected one waste and one mill destination")
    waste, mill = int(np.argmin(mill_use)), int(np.argmax(mill_use))
    tonnes = uses[waste][0]
    return np.where(
        tonnes > 0,
        (profit[:, mill] - profit[:, waste]) / np.maximum(tonnes, 1e-12),
        0.0,
    )


def block_grade(spec, blocks, profit, uses):
    """The block grades a ``--grade`` spec names, and a label: ``"margin"``
    (``margin_per_tonne``) or ``"column:K"`` (attribute column ``K`` of the
    block file)."""
    if spec == "margin":
        return margin_per_tonne(profit, uses), "Margin per tonne"
    if spec.startswith("column:"):
        try:
            k = int(spec.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"--grade {spec}: K must be an integer") from None
        columns = len(blocks.attributes[0]) if len(blocks.attributes) else 0
        if not 0 <= k < columns:
            raise ValueError(
                f"--grade {spec}: the block file has attribute columns 0..{columns - 1}"
            )
        try:
            return blocks.column(k), f"Column {k}"
        except ValueError:
            raise ValueError(f"--grade {spec}: column {k} isn't numeric") from None
    raise ValueError(f"--grade {spec}: expected 'margin' or 'column:K'")


def low_grade_stockpile(
    profit, uses, upper, band=(0.2, 0.5), rehandle=0.05, capacity=np.inf
):
    """A synthetic low-grade stockpile for a two-destination MineLib PCPSP
    (waste and mill, resource 0 mining tonnes, the rest mill capacity).

    It takes blocks whose mill margin per tonne (mill profit minus waste
    profit, over tonnes) lies between the ``band`` quantiles of the positive
    margins, and values a reclaimed tonne at the band's lowest margin less a
    ``rehandle`` fraction, so no block is worth more through the pile than
    milled directly. Sending a block there costs what dumping it does."""
    mill_use = [u[1:].sum() for u in uses]
    if len(uses) != 2 or min(mill_use) != 0 or max(mill_use) == 0:
        raise ValueError("expected one waste and one mill destination")
    waste, mill = int(np.argmin(mill_use)), int(np.argmax(mill_use))
    tonnes = uses[waste][0]
    margin = margin_per_tonne(profit, uses)
    lo, hi = np.quantile(margin[margin > 0], band)
    eligible = (margin >= lo) & (margin <= hi)
    # Mill use per tonne, averaged over the band; reclaiming isn't mining.
    reclaim_use = uses[mill][:, eligible].sum(axis=1) / tonnes[eligible].sum()
    reclaim_use[0] = 0.0
    limit = (
        upper[1:].min(axis=0)
        if np.isfinite(upper[1:]).all()
        else tonnes[eligible].sum()
    )
    return Stockpile(
        profit=profit[:, waste],
        use=uses[waste],
        inflow=np.where(eligible, tonnes, 0.0),
        value=lo * (1 - rehandle),
        reclaim_use=reclaim_use,
        reclaim_limit=limit,
        capacity=capacity,
        name="low grade",
    )


def viewer_data(
    lp,
    z,
    u,
    blocks,
    profit,
    uses,
    upper,
    discount,
    grade,
    grade_label="Grade",
    title=None,
):
    """The data for ``mine_viewer_stockpile_template.html``: the fields of
    ``mine_viewer_template.html`` plus the stockpiles' inflow, reclaim and
    inventory, the mill feed, split into ore from the pit and reclaimed ore,
    and each blend window's feed tonnes and grade against the window.

    ``profit`` and ``uses`` are the instance's own destinations (as passed to
    ``build_stockpile_lp``), with resource 0 mining tonnes and the rest mills;
    ``blocks`` is ``minelib.Blocks``, for the grid coordinates."""
    nB, T, K, E0 = (
        lp.num_blocks,
        lp.num_periods,
        lp.num_stockpiles,
        lp.num_base_destinations,
    )
    piles = lp.stockpiles
    profit_all = np.column_stack(
        [np.asarray(profit).reshape(nB, -1)] + [s.profit for s in piles]
    )
    uses_all = list(uses) + [np.asarray(s.use) for s in piles]
    X = lp.dug_by(z)
    sent = lp.sent(z)  # (periods, destinations, blocks), a fresh array
    # A pile pays and uses the same as waste for blocks it doesn't take
    # (inflow 0), so the LP may send waste there. Move those shares to that
    # waste destination so they are coloured as waste. No totals change.
    for k, s in enumerate(piles):
        twin = [
            e
            for e in range(E0)
            if np.allclose(profit_all[:, e], s.profit)
            and (uses_all[e] <= np.asarray(s.use) + 1e-12).all()
        ]
        if twin:
            idle = np.asarray(s.inflow) == 0
            sent[:, twin[0], idle] += sent[:, E0 + k, idle]
            sent[:, E0 + k, idle] = 0.0
    dug = np.diff(np.vstack([np.zeros(nB), X]), axis=0)
    inflow, reclaim, inventory = lp.inflow(z), lp.reclaim(u), lp.inventory(z, u)
    reclaim_mill = sum(
        reclaim[k] * np.asarray(s.reclaim_use)[1:].sum() for k, s in enumerate(piles)
    )
    mill_direct = sum(
        sent[:, e, :] @ uses_all[e][1:].sum(axis=0) for e in range(len(uses_all))
    )
    tonnes = sum(sent[:, e, :] @ uses_all[e][0] for e in range(len(uses_all)))
    value = discount * sum(
        sent[:, e, :] @ profit_all[:, e] for e in range(len(uses_all))
    )
    value = value + (lp.g * u).reshape(K, T).sum(axis=0)
    mill_limit = upper[1:].sum(axis=0)

    mill_of = [u_[1:].sum() > 0 for u_ in uses]
    mills = [e for e in range(E0) if mill_of[e]]
    names = [
        ("mill" if len(mills) == 1 else f"mill {e}") if mill_of[e] else "waste"
        for e in range(E0)
    ]
    names += [s.name for s in piles]
    stockpiled = sum(
        sent[:, E0 + k, :].sum(axis=0) * (s.inflow > 0) for k, s in enumerate(piles)
    )
    is_ore = (sum(sent[:, e, :].sum(axis=0) for e in mills) > 1e-6) | (
        stockpiled > 1e-6
    )
    dug_ever = X[-1] > 1e-3
    main_destination = np.where(dug_ever, sent.sum(axis=0).argmax(axis=0), -1)
    average_period = np.where(
        dug_ever, np.arange(T) @ dug / np.maximum(X[-1], 1e-12), -1.0
    )
    gi = np.unique(blocks.x, return_inverse=True)[1]
    gj = np.unique(blocks.y, return_inverse=True)[1]
    gk = np.unique(-blocks.z, return_inverse=True)[1]
    block_tonnes = uses[0][0]
    clean = lambda a: np.round(np.where(np.abs(a) < 1e-6, 0.0, a), 3).tolist()
    feed_tonnes, feed_grade = lp.feed(z, u)

    def window(bound):
        bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), (T,))
        return None if not np.isfinite(bound).any() else [
            float(v) if np.isfinite(v) else None for v in bound
        ]

    blends = [
        dict(
            name=b.name,
            destination=int(b.destination),
            lower=window(b.lower),
            upper=window(b.upper),
            tonnes=clean(feed_tonnes[w]),
            grade=[None if np.isnan(v) else round(float(v), 4) for v in feed_grade[w]],
        )
        for w, b in enumerate(lp.blends)
    ]
    return dict(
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
        tonnes=clean(tonnes),
        ore_tonnes=clean(mill_direct + reclaim_mill),
        discounted_value=clean(value),
        num_destinations=lp.num_destinations,
        destination=main_destination.tolist(),
        destination_names=names,
        mill_destination=mills[0] if mills else 0,
        lp_value=float(lp.objective(z, u)),
        tonnes_per_unit=float(np.median(block_tonnes[block_tonnes > 0])),
        mill_direct=clean(mill_direct),
        mill_limit=clean(mill_limit) if np.isfinite(mill_limit).all() else None,
        stockpiles=[
            dict(
                name=s.name,
                destination=E0 + k,
                capacity=float(s.capacity) if np.isfinite(s.capacity) else None,
                value=float(s.value),
                inflow=clean(inflow[k]),
                reclaim=clean(reclaim[k]),
                inventory=clean(inventory[k]),
            )
            for k, s in enumerate(piles)
        ],
        blends=blends,
        labels=dict(
            title=title or "LP schedule with stockpiles",
            tonnes="Tonnes dug",
            ore="Tonnes processed",
            value="Discounted value",
            grade=grade_label,
        ),
    )


def write_viewer(path, data):
    """Write the stockpile viewer page for ``viewer_data``'s output."""
    import json
    import os

    template = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "mine_viewer_stockpile_template.html",
    )
    with open(template) as f:
        page = f.read().replace(
            "/*__DATA__*/null", json.dumps(data, separators=(",", ":"))
        )
    with open(path, "w") as f:
        f.write(page)


if __name__ == "__main__":
    import argparse
    import dataclasses
    import gc
    import os

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import jax
    import jaddle.jaddle_optimisers as jo
    from scipy.optimize import linprog

    import minelib

    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", nargs="?", default="newman1")
    parser.add_argument("data", nargs="?", default=None)
    parser.add_argument("--capacity", nargs="+", type=float, default=[0.0, 2e6, np.inf])
    parser.add_argument(
        "--mill-scale", type=float, default=1.0, help="scale the mill limits"
    )
    parser.add_argument(
        "--blend-min",
        type=float,
        default=None,
        help="lowest average grade of the mill feed each period (see --grade)",
    )
    parser.add_argument(
        "--blend-max",
        type=float,
        default=None,
        help="highest average grade of the mill feed each period (see --grade)",
    )
    parser.add_argument(
        "--grade",
        default=None,
        help="the blocks' grade for --blend-min/--blend-max: 'column:K' (attribute "
        "column K of the block file, 0 = the first after z) or 'margin' (mill "
        "margin per tonne, for instances without a grade, e.g. the Zuck mines). "
        "Default: the instance's grade column if it has one (newman1, McLaughlin, "
        "Marvin, w23), margin otherwise",
    )
    parser.add_argument(
        "--schedule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="round the LP to a block schedule with TopoSort (rounding_stockpiles.py)",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=0,
        help="randomised TopoSort restarts per variant",
    )
    parser.add_argument(
        "--highs",
        choices=["auto", "always", "never"],
        default="auto",
        help="solve the full LP with HiGHS as a reference (auto: only for small LPs, as in minelib_bz.py)",
    )
    parser.add_argument(
        "--max-flow",
        choices=["ortools", "pseudoflow", "gpu"],
        default="ortools",
        help="exact max flow for the nested pits and pricing: OR-Tools, Hochbaum's "
        "pseudoflow (closure_pf.c, compiled on first use; research and not-for-profit use only) "
        "or GPU push-relabel (closure_gpu.cu, compiled with nvcc on first use)",
    )
    parser.add_argument(
        "--master-buckets",
        type=float,
        default=1.0,
        help="padded master sizes per doubling, so Jaddle reuses its compiled solver "
        "(1: 256, 512, 1024, ...; 2: finer; 0.5: x4 steps; 0: no padding)",
    )
    parser.add_argument(
        "--crude",
        action="store_true",
        help="quick, rough solve: float32, loose tolerances, no crossover, fast pricing only",
    )
    parser.add_argument(
        "--pit-reduction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="drop blocks outside the ultimate pit when that can't change the LP "
        "(upper limits only, nonnegative uses and stockpile values)",
    )
    parser.add_argument(
        "--pricing-memory",
        type=float,
        default=0.5,
        help="share of free memory the per-period pricing solvers may take "
        "(lower: less memory, slower pricing)",
    )
    args = parser.parse_args()
    pad_master = bz.set_master_buckets(args.master_buckets)
    data = args.data or os.path.join(here, "data", "minelib", args.name)

    # The precision must be set before JAX computes anything.
    jo.configure_jax("float16" if args.crude else "float64")
    # Crude mode: float32 can't reliably reach 1e-7 residuals, so the master
    # stops at 1e-4 and BZ at a 0.1% gap; no crossover and no exact pricing.
    master_tol = 1e-3 if args.crude else 1e-7
    MASTER_TOLERANCE = dict(
        primal_feasibility_tolerance=master_tol,
        dual_feasibility_tolerance=master_tol,
        dual_gap_tolerance=master_tol,
    )
    GAP_TOLERANCE = 1e-3 if args.crude else 1e-5
    ACCURATE = not args.crude  # master crossover and exact pricing
    if args.crude:
        print(
            "Crude mode: float16, master tolerance 1e-3, BZ gap tolerance 1e-3, "
            "no master crossover, per-period pricing only"
        )

    instance = minelib.load(data, args.name, "pcpsp")
    model, block_arcs = instance.model, instance.arcs
    nB, T = model.num_blocks, model.num_periods
    profit = model.profit
    uses = [C.T.toarray() for C in model.coefficients]
    lower_limit, upper_limit = model.limit_arrays()
    # The code below expects resource 0 to be mining tonnes, used by every
    # destination. Some instances (McLaughlin) only have a mill resource, so
    # add an unlimited tonnes row, taking each block's tonnes from the
    # destination that uses it. Unlimited rows add nothing to the LP.
    if any(not u[0].any() for u in uses):
        tonnes = np.max([u[0] for u in uses], axis=0)
        uses = [np.vstack([tonnes, u]) for u in uses]
        no_limit = np.full((1, upper_limit.shape[1]), np.inf)
        upper_limit = np.vstack([no_limit, upper_limit])
        lower_limit = np.vstack([-no_limit, lower_limit])
        print("No mining resource: added an unlimited tonnes resource 0")
    discount = model.discount_factors()
    upper_limit[1:] *= args.mill_scale  # resources 1.. are mills
    lower_limit[1:] *= args.mill_scale
    print(
        f"{model.name} PCPSP: {nB} blocks, {T} periods, {model.num_destinations} destinations, "
        f"mill limits x{args.mill_scale}"
    )

    # Starting partition seeds, as in minelib_bz.py: nested-pit shells.
    block_value = profit.max(axis=1)
    pits = bz.max_flow_closure(args.max_flow, nB, block_arcs)
    factors = np.geomspace(0.01, 1.0, 15)
    nested = np.array(
        pits.batch(
            np.where(
                block_value[None, :] > 0, factors[:, None] * block_value, block_value
            )
        )
    )
    shell = np.where(nested.any(axis=0), np.argmax(nested, axis=0), len(factors))

    # The pile's capacity only changes its capacity rows, so everything
    # else (the block variables, their precedence arcs and the pricing
    # graphs, by far the largest part) is built once and shared by every
    # capacity.
    pile = low_grade_stockpile(profit, uses, upper_limit)
    # Blending demo: a grade window on the mill feed (blocks milled plus
    # what the pile reclaims, at the pile's average grade).
    blends = []
    # The default grade: the instance's grade column if it has one
    # (minelib.GRADE_COLUMNS), else the mill margin per tonne.
    default_grade = (
        f"column:{minelib.GRADE_COLUMNS[args.name][1]}"
        if args.name in minelib.GRADE_COLUMNS
        else "margin"
    )
    grade_spec = args.grade or default_grade
    if args.grade is not None and args.blend_min is None and args.blend_max is None:
        raise SystemExit("--grade needs --blend-min and/or --blend-max")
    if args.blend_min is not None or args.blend_max is not None:
        try:
            ore_grade, blend_label = block_grade(grade_spec, instance.blocks, profit, uses)
            if grade_spec == default_grade and args.name in minelib.GRADE_COLUMNS:
                blend_label = minelib.GRADE_COLUMNS[args.name][0]
        except ValueError as error:
            raise SystemExit(str(error))
        mill = int(np.argmax([u[1:].sum() for u in uses]))
        tonnes = np.max([u[0] for u in uses], axis=0)
        pile_grade = (pile.inflow @ ore_grade) / pile.inflow.sum()
        pile = dataclasses.replace(pile, feeds=mill)
        blends = [
            BlendWindow(
                destination=mill,
                grade=ore_grade,
                tonnes=tonnes,
                pile_grade=[pile_grade],
                lower=-np.inf if args.blend_min is None else args.blend_min,
                upper=np.inf if args.blend_max is None else args.blend_max,
                name=f"Mill feed: {blend_label.lower()}",
            )
        ]
        fed = tonnes * (margin_per_tonne(profit, uses) > 0)  # worth milling
        print(
            f"Blend window on the mill feed, {grade_spec}: in [{blends[0].lower}, "
            f"{blends[0].upper}]; ore blocks {np.percentile(ore_grade[fed > 0], 5):.3g} "
            f"(5%) to {np.percentile(ore_grade[fed > 0], 95):.3g} (95%), "
            f"average {(fed @ ore_grade) / fed.sum():.3g}; pile reclaims at {pile_grade:.3f}"
        )
    print(
        f"{pile.name}: takes {np.count_nonzero(pile.inflow)} blocks "
        f"({pile.inflow.sum():,.0f} t), {pile.value:,.2f} per tonne reclaimed, "
        f"reclaim limit {np.max(pile.reclaim_limit):,.0f} t/period"
    )

    # The ultimate-pit reduction of minelib_bz.py: with upper limits only and
    # nonnegative resource use, some optimal schedule stays inside the
    # ultimate pit. It still holds with the stockpile if the pit values each
    # block at its best route, the pile included (its own profit plus its
    # inflow's value when reclaimed), and reclaims are worth something and
    # use nothing negative: a pile-bound block outside the pit can be
    # dropped together with as many of the later reclaims, which keeps every
    # stockpile row feasible and loses no more than the block's
    # (discounted) route value.
    upper_only = (
        not blends  # blend rows have coefficients of both signs
        and np.isinf(lower_limit).all()
        and all((u >= 0).all() for u in uses)
        and (np.asarray(pile.use) >= 0).all()
        and (np.asarray(pile.reclaim_use) >= 0).all()
        and (pile.inflow >= 0).all()
        and pile.value >= 0
    )
    keep_blocks = None
    if args.pit_reduction and upper_only:
        route_value = np.maximum(block_value, pile.profit + pile.inflow * pile.value)
        if (route_value > block_value).any():
            keep_blocks = pits(route_value)[0]
        else:
            assert factors[-1] == 1.0
            keep_blocks = nested[-1]  # the ultimate pit
        print(f"Ultimate-pit reduction: {int(keep_blocks.sum())} of {nB} blocks kept")
    elif args.pit_reduction:
        print(
            "Lower limits, blend windows or negative resource use: "
            "the pit reduction is skipped."
        )
    pits.close()

    base = stockpile_base_lp(
        profit,
        block_arcs,
        uses,
        lower_limit,
        upper_limit,
        discount,
        [pile],
        keep_blocks=keep_blocks,
    )
    E, L = base.num_destinations, base.num_layers
    best = np.column_stack([profit, pile.profit]).argmax(axis=1)
    start_part = bz.initial_partition(base, shell * E + best)
    del nested, shell, best
    pricing = bz.PeriodPricing(
        base, exact=ACCURATE, solver=args.max_flow, memory_fraction=args.pricing_memory
    )

    def capacity_lp(capacity):
        """The LP for one stockpile capacity, sharing ``base``'s arrays."""
        return build_stockpile_lp(
            profit,
            block_arcs,
            uses,
            lower_limit,
            upper_limit,
            discount,
            [dataclasses.replace(pile, capacity=capacity)],
            base=base,
            blends=blends,
        )

    grade_label, grade = minelib.colour_values(args.name, instance.blocks, block_value)
    scale_tag = f"_mill{args.mill_scale:g}" if args.mill_scale != 1 else ""
    if blends:
        if grade_spec != default_grade:
            scale_tag += "_" + grade_spec.replace(":", "")
        scale_tag += "_blend{}-{}".format(
            "" if args.blend_min is None else f"{args.blend_min:g}",
            "" if args.blend_max is None else f"{args.blend_max:g}",
        )
    crude_tag = "_crude" if args.crude else ""  # don't overwrite accurate pages
    out_dir = os.path.join(here, args.name)  # viewer pages for this mine
    os.makedirs(out_dir, exist_ok=True)

    # First BZ for every capacity, keeping only each solution; the rounding
    # comes after, once the pricing solvers have freed their memory.
    summary, runs = [], []
    for capacity in args.capacity:
        print(f"\n=== Stockpile capacity {capacity:,.0f} t ===")
        lp = capacity_lp(capacity)
        print(
            f"LP: {lp.n} block variables, {len(lp.g)} reclaim variables, {len(lp.d)} rows"
        )
        start = perf_counter()
        result = run_bz(
            lp,
            start_part,
            pricing,
            MASTER_TOLERANCE,
            gap_tolerance=GAP_TOLERANCE,
            crossover=ACCURATE,
            exact_pricing=ACCURATE,
            pad_master=pad_master,
        )
        z, u, value = result["z"], result["u"], result["lower"]
        print(
            f"BZ: {value:,.0f} in {perf_counter() - start:.1f}s, max violation {lp.violation(z, u):.1e}"
        )

        # The full LP is the problem BZ exists to avoid: fine for newman1
        # (~19k variables), hours for zuck_small (~560k). "auto" uses the same
        # cut-off as minelib_bz.py.
        highs_value = None
        if args.highs == "always" or (args.highs == "auto" and lp.n <= 20_000):
            full = lp.full_lp()
            start = perf_counter()
            highs = linprog(
                full.c,
                A_ub=full.A_ineq,
                b_ub=full.b_ineq,
                bounds=np.c_[full.lower_bounds, full.upper_bounds],
                method="highs",
            )
            highs_value = -highs.fun
            print(
                f"HiGHS full LP: {highs_value:,.0f} in {perf_counter() - start:.1f}s "
                f"(BZ relative error {(highs_value - value) / abs(highs_value):.1e})"
            )
            del full
        else:
            print(
                f"HiGHS reference skipped ({lp.n:,} variables; --highs always to force it)"
            )
        inflow, reclaim, inventory = (
            lp.inflow(z)[0],
            lp.reclaim(u)[0],
            lp.inventory(z, u)[0],
        )
        print("period  inflow t  reclaim t  inventory t")
        for t in range(T):
            print(f"{t:6d} {inflow[t]:9,.0f} {reclaim[t]:10,.0f} {inventory[t]:12,.0f}")
        if blends:
            feed_tonnes, feed_grade = lp.feed(z, u)
            print("period  mill feed t  feed grade")
            for t in range(T):
                print(f"{t:6d} {feed_tonnes[0, t]:12,.0f} {feed_grade[0, t]:11.3f}")
        summary.append([capacity, value, result["upper"], highs_value, None])

        cap_text = (
            "unlimited" if not np.isfinite(capacity) else f"{capacity / 1000:,.0f} kt"
        )
        title = (
            f"MineLib {model.name} PCPSP: stockpile {cap_text}"
            + (f", mill x{args.mill_scale:g}" if args.mill_scale != 1 else "")
            + (" (crude)" if args.crude else "")
        )
        cap_tag = "inf" if not np.isfinite(capacity) else f"{capacity / 1000:g}kt"
        out = os.path.join(
            out_dir, f"{args.name}_stockpile_{cap_tag}{scale_tag}{crude_tag}_bz.html"
        )
        write_viewer(
            out,
            viewer_data(
                lp,
                z,
                u,
                instance.blocks,
                profit,
                uses,
                upper_limit,
                discount,
                grade,
                grade_label,
                title=title,
            ),
        )
        print(f"Saved {out}")
        runs.append(
            dict(
                capacity=capacity,
                z=z,
                u=u,
                bound=result["upper"],
                title=title,
                cap_tag=cap_tag,
            )
        )
        del lp, result, z, u

    # BZ is done: free the pricing solvers (and their max-flow processes),
    # the partition and Jaddle's compiled solvers before the rounding, which
    # sizes its worker pool by the memory left.
    pricing.close()
    del pricing, start_part
    jl._solve_programs.cache_clear()
    jax.clear_caches()
    gc.collect()

    if args.schedule:
        import rounding_stockpiles

    for i, run in enumerate(runs if args.schedule else []):
        capacity = run["capacity"]
        print(f"\n=== Rounding, stockpile capacity {capacity:,.0f} t ===")
        lp = capacity_lp(capacity)
        start = perf_counter()
        schedule = rounding_stockpiles.best_schedule(
            lp,
            run["z"],
            run["u"],
            profit,
            uses,
            lower_limit,
            upper_limit,
            discount,
            block_arcs,
            instance.blocks.z,
            restarts=args.restarts,
        )
        bound = run["bound"]
        print(
            f"Best schedule ({schedule.name}): {schedule.value:,.0f}, "
            f"{(bound - schedule.value) / abs(bound):.2%} below the LP bound {bound:,.0f}  "
            f"[{perf_counter() - start:.1f}s]"
        )
        z_s = rounding_stockpiles.schedule_to_lp(lp, schedule.period, schedule.split)
        u_s = schedule.reclaim.ravel()
        inflow, reclaim, inventory = (
            lp.inflow(z_s)[0],
            lp.reclaim(u_s)[0],
            lp.inventory(z_s, u_s)[0],
        )
        print("period  inflow t  reclaim t  inventory t")
        for t in range(T):
            print(f"{t:6d} {inflow[t]:9,.0f} {reclaim[t]:10,.0f} {inventory[t]:12,.0f}")
        if blends:
            feed_tonnes, feed_grade = lp.feed(z_s, u_s)
            print("period  mill feed t  feed grade")
            for t in range(T):
                print(f"{t:6d} {feed_tonnes[0, t]:12,.0f} {feed_grade[0, t]:11.3f}")
        summary[i][4] = schedule.value

        schedule_data = viewer_data(
            lp,
            z_s,
            u_s,
            instance.blocks,
            profit,
            uses,
            upper_limit,
            discount,
            grade,
            grade_label,
            title=run["title"].replace("stockpile", "TopoSort schedule, stockpile", 1),
        )
        # Blocks go one by one, in extraction order.
        dig_time = schedule.dig_time()
        schedule_data["dig_time"] = np.round(
            dig_time[schedule_data["dug_blocks"]], 6
        ).tolist()
        out = os.path.join(
            out_dir,
            f"{args.name}_stockpile_{run['cap_tag']}{scale_tag}{crude_tag}_schedule.html",
        )
        write_viewer(out, schedule_data)
        print(f"Saved {out}")
        del lp, schedule, schedule_data, z_s

    print(
        "\ncapacity t            BZ value        BZ bound         HiGHS        schedule"
    )
    for capacity, value, bound, highs_value, schedule_value in summary:
        highs_text = "skipped" if highs_value is None else f"{highs_value:,.0f}"
        schedule_text = "-" if schedule_value is None else f"{schedule_value:,.0f}"
        print(
            f"{capacity:10,.0f} {value:19,.0f} {bound:15,.0f} {highs_text:>13} {schedule_text:>15}"
        )
