# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""BZ for open-pit mine scheduling with a processing network and optional
capital.

An extension of ``bz.py`` and ``bz_stockpiles.py`` (which it imports and
leaves unchanged) to material that keeps flowing after the pit: blocks sent
to a destination produce *materials* (ore at a plant's door, a concentrate, a
tailings stream, ...), and *processes* turn one material into others, sell
it or dump it. Everything after the pit is linear and continuous:

- ``Output``: a destination's blocks produce a material, ``tonnes[b]`` per
  block sent there (block specific, so a block's grade can set how much
  concentrate it yields). A processing option chosen block by block is a
  destination, "plant A, option o", with that option's outputs.
- ``Process``: ``x`` tonnes of its input material per period become
  ``outputs[m] * x`` tonnes of each output material, earn ``value * x``
  (negative: a cost) and use ``use * x`` of the resources. The same thing
  models a processing option applied to a stream (several processes on one
  input), a transport route (``m at L1 -> m at L2``, with its own cost and
  capacity resource, e.g. conveyor or road train), a sale (no outputs,
  positive value) and a dump (no outputs, negative value).
- ``Material``: tonnes produced in a period must be consumed in that period,
  unless the material is storable (``capacity > 0``), when the difference is
  carried as inventory, between 0 and ``capacity``. A fixed-grade stockpile
  is a storable material with a reclaim process (``stockpile_network``
  rebuilds ``bz_stockpiles``' model this way).
- ``Investment``: optional capital. ``added`` tonnes of a resource's upper
  limit (normally 0: a plant not yet built) become available from the period
  it is built in, between ``first`` and ``last``, for ``capex`` once. The
  build is binary, so the LP holds its relaxation: ``build[i, tau] in [0,
  1]``, ``sum_tau build[i, tau] <= 1``, and each later period's capacity
  grows by ``added * build``. That LP is still BZ's, and its value is an
  upper bound; ``best_investments`` turns it into build decisions, by
  branch and bound over the build patterns on bounds from its duals.
- ``NetworkBlend``: a grade window on any feed, blocks sent to some
  destinations (block grades) and processes' inputs (each at its material's
  nominal grade), as ``bz_stockpiles.BlendWindow``.

Materials have one nominal grade each downstream of the pit: averaging the
grades of what is mixed is bilinear (the pooling problem), as for
stockpiles. Splitting a product into grade bins (one material per bin,
chosen block by block through ``Output``) is the linear stand-in.

Process flows and builds are continuous variables ``u`` outside the
precedence graph, exactly like ``bz_stockpiles``' reclaims, so the LP is
``max costᵀz + gᵀu s.t. D z + F u <= d``, the precedences on ``z``, ``0 <= z
<= 1`` and ``0 <= u <= u_upper``, and ``bz_stockpiles.run_bz`` solves it
unchanged: BZ's master holds ``u`` as explicit columns and pricing is still
a max closure over ``z``. Every row is built once in *y space* (the share
``y[b, e, t]`` of block ``b`` sent to ``e`` in ``t``, ``Y``), and ``D`` is
``Y`` in the cumulative variables; ``rounding_network.py`` reuses ``Y`` for a
schedule's fixed periods.

Run it as a script for a demo on MineLib's newman1 PCPSP: the mill becomes
plant A with two options, one making concentrate B and a tailings stream C
(stockpiled, dumped or reprocessed at plant 2), one making only B but
slower; B goes to port by conveyor (limited) or road train (dearer); and
plant 2 is an optional investment.

    python -m motherlode.bz_network [name] [data directory] [--mill-scale 0.6]
                         [--invest CAPEX FIRST LAST] [--plant2 TONNES] [--crude]
                         [--restarts N] [--no-schedule] [--max-solves 12]
"""

import itertools
from dataclasses import dataclass, field, fields, replace
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from motherlode import bz, paths
from motherlode import bz_stockpiles as bzs


@dataclass
class Material:
    """A material after the pit. ``capacity``: the most that can be held in
    store at the end of a period (0: what is made in a period is used in it;
    ``inf``: unlimited storage). ``grade``: its nominal grade per attribute,
    a dict, used by ``NetworkBlend`` rows on processes that take it."""

    name: str
    capacity: float = 0.0
    grade: dict = field(default_factory=dict)


@dataclass
class Output:
    """Blocks sent to ``destination`` produce ``tonnes[b]`` (blocks,) of
    ``material`` (an index into ``Network.materials``)."""

    destination: int
    material: int
    tonnes: np.ndarray


@dataclass
class Process:
    """A linear process on one input material: ``x`` tonnes in become
    ``outputs[m] * x`` tonnes of each material ``m``, earn ``value * x``
    (undiscounted; negative for a cost) and use ``use * x`` of each resource
    (``use``: (resources,), or ``None`` for none). ``limit``: the most it
    can take each period (scalar or (periods,); ``None``: derived from the
    resource limits or the most of its input there can be)."""

    name: str
    input: int
    outputs: dict = field(default_factory=dict)
    value: float = 0.0
    use: np.ndarray = None
    limit: object = None


@dataclass
class Investment:
    """Optional capital: ``added`` (scalar or (periods,)) more of resource
    ``resource``'s upper limit in every period from the build period on,
    for ``capex`` (undiscounted, paid in the build period). It can be built
    once, in a period from ``first`` to ``last`` (``None``: the last), or
    never."""

    name: str
    resource: int
    added: object
    capex: float
    first: int = 0
    last: int = None


@dataclass
class NetworkBlend:
    """``lower[t] <= feed grade in period t <= upper[t]``. The feed is the
    blocks sent to each destination in ``blocks`` (a list of ``(destination,
    grade (blocks,), tonnes (blocks,))``) plus the input of each process in
    ``processes`` (a list of ``(process, grade)``: its input material's
    nominal grade; or ``(process, grade, weight)``, for ``weight`` tonnes of
    feed per tonne in). Each bound is a linear row, as in
    ``bz_stockpiles.BlendWindow``."""

    name: str
    blocks: list = field(default_factory=list)
    processes: list = field(default_factory=list)
    lower: object = -np.inf
    upper: object = np.inf

    def flows(self):
        """``processes`` as ``(process, grade, weight)``."""
        return [(*f, 1.0)[:3] for f in self.processes]


@dataclass
class Network:
    materials: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    processes: list = field(default_factory=list)
    investments: list = field(default_factory=list)
    blends: list = field(default_factory=list)


@dataclass
class NetworkLP(bz.ScheduleLP):
    """``bz.ScheduleLP`` plus the network's variables ``u``: the process
    flows ``x[p, t]`` at ``p * T + t``, then the builds, one per
    ``(investment, period)`` in ``build_columns``. ``Y`` holds every row in y
    space (columns ``layer * num_blocks + b``, all blocks, not reduced) and
    ``D`` the same rows in the cumulative variables. ``labels[i]`` names row
    ``i``: ``("resource", r, t, sign)``, ``("supply", m, t)`` (consumed -
    produced <= 0, cumulative for a storable material), ``("store", m, t)``
    (produced - consumed <= capacity), ``("blend", w, t, sign)`` or
    ``("build", i)``. ``produce`` (rows, materials x periods) is each row's
    coefficient on a tonne of material ``m`` produced in ``t`` (for prices)."""

    F: sp.csr_matrix = None
    g: np.ndarray = None
    u_upper: np.ndarray = None
    Y: sp.csr_matrix = None
    labels: list = field(default_factory=list)
    produce: sp.csr_matrix = None
    network: Network = None
    build_columns: list = field(default_factory=list)  # (investment, period)
    num_resources: int = 0

    @property
    def num_processes(self):
        return len(self.network.processes)

    def objective(self, z, u):
        return self.cost @ z + self.g @ u

    def flows(self, u):
        """Tonnes into each process in each period, ``(processes, periods)``."""
        P, T = self.num_processes, self.num_periods
        return np.asarray(u)[: P * T].reshape(P, T)

    def builds(self, u):
        """Each investment's build share in each period, ``(investments,
        periods)`` (0 outside its window)."""
        out = np.zeros((len(self.network.investments), self.num_periods))
        start = self.num_processes * self.num_periods
        for j, (i, t) in enumerate(self.build_columns):
            out[i, t] = u[start + j]
        return out

    def material_balance(self, z, u):
        """Tonnes of each material produced and consumed in each period, and
        held at the end of it, three ``(materials, periods)`` arrays."""
        net, T = self.network, self.num_periods
        M, E, nB = len(net.materials), self.num_destinations, self.num_blocks
        sent = self.sent(z)  # (T, E, nB)
        x = self.flows(u)
        made, used = np.zeros((M, T)), np.zeros((M, T))
        for o in net.outputs:
            made[o.material] += sent[:, o.destination, :] @ np.asarray(o.tonnes, float)
        for p, proc in enumerate(net.processes):
            used[proc.input] += x[p]
            for m, rate in proc.outputs.items():
                made[m] += rate * x[p]
        return made, used, np.cumsum(made - used, axis=1)

    def feed(self, z, u):
        """Feed tonnes and average grade of each blend window in each
        period (grade NaN where nothing is fed)."""
        W, T = len(self.network.blends), self.num_periods
        tonnes, metal = np.zeros((W, T)), np.zeros((W, T))
        sent, x = self.sent(z), self.flows(u)
        for w, blend in enumerate(self.network.blends):
            for e, grade, q in blend.blocks:
                y = sent[:, e, :]
                tonnes[w] += y @ np.asarray(q, float)
                metal[w] += y @ (np.asarray(q, float) * np.asarray(grade, float))
            for p, grade, weight in blend.flows():
                tonnes[w] += weight * x[p]
                metal[w] += weight * x[p] * grade
        with np.errstate(invalid="ignore", divide="ignore"):
            return tonnes, np.where(tonnes > 1e-3, metal / tonnes, np.nan)

    def violation(self, z, u):
        rows = np.maximum(self.D @ z + self.F @ u - self.d, 0.0)
        prec = np.maximum(z[self.arcs[:, 0]] - z[self.arcs[:, 1]], 0.0)
        return max(rows.max(initial=0.0), prec.max(initial=0.0))

    def material_prices(self, mu):
        """Each material's shadow price per tonne in each period from the
        row duals ``mu`` (discounted, as the LP's objective is), ``(materials,
        periods)``: what one more tonne produced then would be worth."""
        M, T = len(self.network.materials), self.num_periods
        return -(self.produce.T @ mu).reshape(M, T)

    full_lp = bzs.StockpileLP.full_lp


class _Rows:
    """Rows in y space, one at a time: ``Y`` (blocks), ``F`` (``u``),
    ``produce`` (unit production of each material) and ``d``."""

    def __init__(self, num_blocks, num_destinations, num_periods, num_materials):
        self.nB, self.E, self.T, self.M = num_blocks, num_destinations, num_periods, num_materials
        self.y, self.f, self.p = ([], [], []), ([], [], []), ([], [], [])
        self.d, self.labels = [], []

    def new(self, label, rhs):
        self.d.append(float(rhs))
        self.labels.append(label)
        return len(self.d) - 1

    def blocks(self, row, t, e, coef):
        coef = np.asarray(coef, dtype=np.float64)
        support = np.flatnonzero(coef)
        if len(support):
            self.y[0].append(np.full(len(support), row))
            self.y[1].append((t * self.E + e) * self.nB + support)
            self.y[2].append(coef[support])

    def flow(self, row, column, value):
        if value:
            for part, x in zip(self.f, (row, column, value)):
                part.append(x)

    def produced(self, row, m, t, value):
        for part, x in zip(self.p, (row, m * self.T + t, value)):
            part.append(x)

    def matrices(self, num_u):
        m = len(self.d)
        cat = lambda xs, dtype: np.concatenate(xs) if xs else np.zeros(0, dtype)  # noqa: E731
        Y = sp.csr_matrix(
            (cat(self.y[2], float), (cat(self.y[0], int), cat(self.y[1], int))),
            shape=(m, self.nB * self.T * self.E),
        )
        Y.sum_duplicates()
        F = sp.csr_matrix((self.f[2], (self.f[0], self.f[1])), shape=(m, num_u))
        F.sum_duplicates()
        produce = sp.csr_matrix((self.p[2], (self.p[0], self.p[1])), shape=(m, self.M * self.T))
        return Y, F, produce, np.array(self.d)


def y_to_z(Y, num_blocks, keep):
    """Rows over ``y`` as rows over the cumulative ``z``: ``y_l = z_l -
    z_(l-1)`` (layers in order, the previous layer of a period's first being
    the last of the period before), so ``z_(l-1)`` gets ``-Y_l``."""
    Y = Y.tocoo()
    later = Y.col >= num_blocks
    D = sp.csr_matrix(
        (
            np.r_[Y.data, -Y.data[later]],
            (np.r_[Y.row, Y.row[later]], np.r_[Y.col, Y.col[later] - num_blocks]),
        ),
        shape=Y.shape,
    )
    D.sum_duplicates()
    return D[:, keep].tocsr()


def _per_period(value, T, name):
    return np.broadcast_to(np.asarray(value, dtype=np.float64), (T,)).copy()


def _check(network, num_destinations, num_resources, num_periods):
    M, P = len(network.materials), len(network.processes)
    for o in network.outputs:
        if not 0 <= o.destination < num_destinations:
            raise ValueError(f"output of material {o.material}: no path {o.destination}")
        if not 0 <= o.material < M:
            raise ValueError(f"output to path {o.destination}: no material {o.material}")
    for proc in network.processes:
        if not 0 <= proc.input < M or not all(0 <= m < M for m in proc.outputs):
            raise ValueError(f"transportation {proc.name}: unknown material")
        if proc.use is not None and len(np.ravel(proc.use)) != num_resources:
            raise ValueError(f"transportation {proc.name}: use has {len(np.ravel(proc.use))} resources, not {num_resources}")
    for inv in network.investments:
        last = num_periods - 1 if inv.last is None else inv.last
        if not 0 <= inv.first <= last < num_periods:
            raise ValueError(f"investment {inv.name}: window {inv.first}..{last} outside 0..{num_periods - 1}")
        if not 0 <= inv.resource < num_resources:
            raise ValueError(f"investment {inv.name}: no resource {inv.resource}")
    # What is made must be usable: a material that can't be stored needs a
    # process taking it (a dump at least), or the LP may be infeasible.
    produced = {o.material for o in network.outputs} | {
        m for proc in network.processes for m in proc.outputs
    }
    consumed = {proc.input for proc in network.processes}
    for m in produced - consumed:
        if network.materials[m].capacity <= 0:
            raise ValueError(
                f"material {network.materials[m].name} is produced but no transportation step takes it "
                "and it can't be stored: add a dump or a sale"
            )
    for w in network.blends:
        for p, _, _ in w.flows():
            if not 0 <= p < P:
                raise ValueError(f"blend {w.name}: no transportation step {p}")


def process_limits(network, uses, upper, num_periods, outputs_by_material=None):
    """Each process's finite upper bound per period, ``(processes, periods)``,
    which BZ's bound needs: its own ``limit``, else the tightest resource
    it uses (with every investment on that resource built), else the most
    of its input material there can be over the whole horizon (propagated
    from the blocks through the processes upstream, which must not form a
    cycle of unlimited processes)."""
    T, net = num_periods, network
    M, P = len(net.materials), len(net.processes)
    added = np.zeros_like(upper)
    for inv in net.investments:
        added[inv.resource] += _per_period(inv.added, T, inv.name)
    limit = np.full((P, T), np.inf)
    for p, proc in enumerate(net.processes):
        if proc.limit is not None:
            limit[p] = np.minimum(limit[p], _per_period(proc.limit, T, proc.name))
        if proc.use is not None:
            use = np.ravel(np.asarray(proc.use, dtype=np.float64))
            for r in np.flatnonzero(use > 0):
                with np.errstate(divide="ignore", invalid="ignore"):
                    cap = (upper[r] + added[r]) / use[r]
                limit[p] = np.minimum(limit[p], np.where(np.isfinite(cap), cap, np.inf))
    # The most of each material: from the blocks (each block's largest
    # output of it over the destinations, summed), then what processes
    # upstream can make of it, materials in topological order.
    most = np.zeros(M)
    by_material = {}
    for o in net.outputs:
        by_material.setdefault(o.material, []).append(np.asarray(o.tonnes, dtype=np.float64))
    for m, arrays in by_material.items():
        most[m] = np.max(np.vstack(arrays), axis=0).clip(min=0).sum()
    feeds = [[p for p, proc in enumerate(net.processes) if m in proc.outputs] for m in range(M)]
    done, order = np.zeros(M, bool), []
    while len(order) < M:
        ready = [
            m for m in range(M) if not done[m]
            and all(done[net.processes[p].input] or np.isfinite(limit[p]).all() for p in feeds[m])
        ]
        if not ready:
            names = [net.materials[m].name for m in range(M) if not done[m]]
            raise ValueError(f"transportation steps form a cycle with no limit through {names}: give one a limit")
        for m in ready:
            for p in feeds[m]:
                proc = net.processes[p]
                total = limit[p].sum() if np.isfinite(limit[p]).all() else most[proc.input]
                most[m] += max(proc.outputs[m], 0.0) * min(total, most[proc.input] if done[proc.input] else total)
            done[m] = True
            order.append(m)
    for p, proc in enumerate(net.processes):
        limit[p] = np.minimum(limit[p], most[proc.input])
    if not np.isfinite(limit).all():
        raise AssertionError("an unbounded process slipped through")
    return limit


def network_base_lp(profit, block_arcs, num_resources, discount, keep_blocks=None, earliest=None):
    """The block part of ``build_network_lp``: the cumulative variables, the
    objective and the precedence arcs of ``bz.build_schedule_lp``, without
    its resource rows (``build_network_lp`` writes every row itself). It
    depends on nothing but the blocks, their destinations' profits and the
    periods, so one base (and one ``bz.PeriodPricing``) serves every network
    and every set of limits on the same destinations."""
    profit = np.asarray(profit, dtype=np.float64)
    nB, T = len(profit), len(discount)
    profit = profit.reshape(nB, -1)
    E = profit.shape[1]
    no_limit = np.full((1, T), np.inf)
    return bz.build_schedule_lp(
        profit,
        block_arcs,
        [sp.csr_matrix((1, nB))] * E,
        -no_limit,
        no_limit,
        discount,
        keep_blocks=keep_blocks,
        earliest=earliest,
    )


def build_network_lp(profit, block_arcs, uses, lower, upper, discount, network,
                     keep_blocks=None, earliest=None, base=None):
    """The scheduling LP with a processing network.

    ``profit`` (blocks, destinations) and ``uses`` (one (resources, blocks)
    array per destination) are the destinations' as in
    ``bz.build_schedule_lp``; a destination's profit is what sending a
    block there earns at the pit (mining, transport to it, processing),
    while the value of what it produces comes through the processes.
    ``lower`` and ``upper`` (resources, periods) limit each resource's use
    by blocks, processes, and net of investments. ``base``: a
    ``network_base_lp`` for the same profits, to share."""
    profit = np.asarray(profit, dtype=np.float64)
    nB, T = len(profit), len(discount)
    profit = profit.reshape(nB, -1)
    E = profit.shape[1]
    uses = [np.asarray(u.toarray() if sp.issparse(u) else u, dtype=np.float64) for u in uses]
    if len(uses) != E:
        raise ValueError(f"{E} destinations but resource use for {len(uses)}")
    R = uses[0].shape[0]
    lower = np.asarray(lower, dtype=np.float64).reshape(R, T)
    upper = np.asarray(upper, dtype=np.float64).reshape(R, T)
    net = network
    _check(net, E, R, T)
    if base is None:
        base = network_base_lp(profit, block_arcs, R, discount, keep_blocks, earliest)
    elif base.num_destinations != E or base.num_blocks != nB or base.num_periods != T:
        raise ValueError("base was built for different destinations, blocks or periods")
    M, P = len(net.materials), len(net.processes)

    build_columns = []
    for i, inv in enumerate(net.investments):
        last = T - 1 if inv.last is None else inv.last
        build_columns += [(i, t) for t in range(inv.first, last + 1)]
    nx, nu = P * T, P * T + len(build_columns)
    rows = _Rows(nB, E, T, M)

    # Resources: blocks, process flows and, for upper limits, the capacity
    # investments add from their build period on.
    proc_use = np.array([
        np.zeros(R) if proc.use is None else np.ravel(np.asarray(proc.use, dtype=np.float64))
        for proc in net.processes
    ]).reshape(P, R)
    for inv in net.investments:
        last = T - 1 if inv.last is None else inv.last
        if not np.isfinite(upper[inv.resource, inv.first:]).all():
            raise ValueError(
                f"investment {inv.name}: resource {inv.resource} needs a finite upper limit "
                f"from period {inv.first} on (0 for a plant not yet built)"
            )
    for r in range(R):
        for t in range(T):
            for sign, limit in ((+1, upper[r, t]), (-1, lower[r, t])):
                if not np.isfinite(limit):
                    continue
                row = rows.new(("resource", r, t, sign), sign * limit)
                for e in range(E):
                    rows.blocks(row, t, e, sign * uses[e][r])
                for p in np.flatnonzero(proc_use[:, r]):
                    rows.flow(row, p * T + t, sign * proc_use[p, r])
                if sign > 0:
                    for j, (i, tau) in enumerate(build_columns):
                        inv = net.investments[i]
                        if inv.resource == r and tau <= t:
                            rows.flow(row, nx + j, -_per_period(inv.added, T, inv.name)[t])

    # Material balance. Production of m in t: its outputs from blocks and
    # processes; consumption: the processes taking it. Not storable: both
    # ways per period. Storable: cumulative, consumed <= produced (and
    # inventory <= capacity if finite).
    outputs_of = [[o for o in net.outputs if o.material == m] for m in range(M)]
    makers = [[(p, proc.outputs[m]) for p, proc in enumerate(net.processes) if m in proc.outputs]
              for m in range(M)]
    takers = [[p for p, proc in enumerate(net.processes) if proc.input == m] for m in range(M)]
    for m, mat in enumerate(net.materials):
        storable = mat.capacity > 0
        for t in range(T):
            span = range(t + 1) if storable else (t,)
            sides = [("supply", -1, 0.0)]
            if not storable or np.isfinite(mat.capacity):
                sides.append(("store", +1, mat.capacity if storable else 0.0))
            for kind, sign, rhs in sides:  # sign * (produced - consumed) <= rhs
                row = rows.new((kind, m, t), rhs)
                for s in span:
                    for o in outputs_of[m]:
                        rows.blocks(row, s, o.destination, sign * np.asarray(o.tonnes, dtype=np.float64))
                    for p, rate in makers[m]:
                        rows.flow(row, p * T + s, sign * rate)
                    for p in takers[m]:
                        rows.flow(row, p * T + s, -sign)
                    rows.produced(row, m, s, sign)

    # Blend windows: sum sign * (grade - bound) * tonnes <= 0.
    for w, blend in enumerate(net.blends):
        lo, hi = _per_period(blend.lower, T, blend.name), _per_period(blend.upper, T, blend.name)
        for t in range(T):
            for sign, bound in ((+1, hi[t]), (-1, lo[t])):
                if not np.isfinite(bound):
                    continue
                row = rows.new(("blend", w, t, sign), 0.0)
                for e, grade, q in blend.blocks:
                    rows.blocks(row, t, e, sign * (np.asarray(grade, float) - bound) * np.asarray(q, float))
                for p, grade, weight in blend.flows():
                    rows.flow(row, p * T + t, sign * weight * (grade - bound))

    # Each investment is built at most once.
    for i, inv in enumerate(net.investments):
        row = rows.new(("build", i), 1.0)
        for j, (k, _) in enumerate(build_columns):
            if k == i:
                rows.flow(row, nx + j, 1.0)

    Y, F, produce, d = rows.matrices(nu)
    limits = process_limits(net, uses, upper, T)
    g = np.r_[
        np.concatenate([discount * proc.value for proc in net.processes]) if P else np.zeros(0),
        [-net.investments[i].capex * discount[t] for i, t in build_columns],
    ]
    values = {f.name: getattr(base, f.name) for f in fields(base)}
    values.update(D=y_to_z(Y, nB, base.keep), d=d, capacity_rows=[])
    return NetworkLP(
        **values,
        F=F,
        g=g,
        u_upper=np.r_[limits.ravel(), np.ones(len(build_columns))],
        Y=Y,
        labels=rows.labels,
        produce=produce,
        network=net,
        build_columns=build_columns,
        num_resources=R,
    )


def stockpile_network(stockpiles, blends=(), num_destinations=None):
    """``bz_stockpiles``' model as a network: each ``Stockpile`` is a
    storable material its destination (``num_destinations + k``, after the
    instance's own) fills with ``inflow``, reclaimed by a process worth
    ``value`` per tonne, using ``reclaim_use``, at most ``reclaim_limit``;
    each ``BlendWindow`` counts the reclaims of the piles that feed its
    destination at their ``pile_grade``. Returns the ``Network`` and the
    stockpile destinations' profits and uses, to append."""
    E0, K = num_destinations, len(stockpiles)
    net = Network()
    for k, s in enumerate(stockpiles):
        net.materials.append(Material(s.name, capacity=s.capacity if s.capacity > 0 else 0.0))
        net.outputs.append(Output(E0 + k, k, np.asarray(s.inflow, dtype=np.float64)))
        net.processes.append(Process(
            f"reclaim {s.name}", k, value=s.value, use=np.asarray(s.reclaim_use, dtype=np.float64),
            limit=s.reclaim_limit,
        ))
    # With capacity 0, as in bz_stockpiles, what goes in must be reclaimed
    # in the same period.
    reclaim_index = {k: k for k in range(K)}
    for b in blends:
        grades = bzs._pile_grades(b, K)
        net.blends.append(NetworkBlend(
            b.name,
            blocks=[(b.destination, b.grade, b.tonnes)],
            processes=[(reclaim_index[k], grades[k]) for k, s in enumerate(stockpiles) if s.feeds == b.destination],
            lower=b.lower,
            upper=b.upper,
        ))
    profits = np.column_stack([s.profit for s in stockpiles]) if K else None
    return net, profits, [np.asarray(s.use) for s in stockpiles]


# --------------------------------------------------------------------------
# Investments: from the LP relaxation to build decisions.


def fix_investments(network, upper, discount, pattern):
    """The network with each investment's build fixed: ``pattern[i]`` is its
    build period or ``None`` (never). Returns the network without
    investments, the upper limits with the built capacity added, and the
    (discounted) capital spent, to subtract from the objective."""
    T = upper.shape[1]
    upper = np.array(upper, dtype=np.float64)
    spent = 0.0
    for inv, tau in zip(network.investments, pattern):
        if tau is None:
            continue
        upper[inv.resource, tau:] += _per_period(inv.added, T, inv.name)[tau:]
        spent += inv.capex * discount[tau]
    return replace(network, investments=[]), upper, spent


def all_patterns(lp, u):
    """Every build pattern (each investment never, or in a period of its
    window) with its support in the relaxation's builds ``u``: the product
    over investments of the share built in that period (``1 - total`` for
    never). The support only orders patterns whose bounds tie."""
    shares = lp.builds(u)
    options = []
    for i, inv in enumerate(lp.network.investments):
        last = lp.num_periods - 1 if inv.last is None else inv.last
        options.append([(None, 1.0 - shares[i].sum())] + [(t, shares[i, t]) for t in range(inv.first, last + 1)])
    return {
        tuple(t for t, _ in combo): float(np.prod([max(w, 1e-9) for _, w in combo]))
        for combo in itertools.product(*options)
    }


class PatternBounds:
    """Upper bounds on each build pattern's LP value (after its capex)
    without solving it, from duals BZ has already priced.

    BZ's bound for duals ``mu >= 0`` is ``max_z (cost - Dᵀmu)ᵀz + max_u (g -
    Fᵀmu)⁺ᵀu_upper + muᵀd``, valid for any ``mu``. Fixing a pattern keeps
    ``D`` and the flows' ``g`` and ``F``; it drops the build columns and
    rows, raises the built resource's upper limits (``d``) from the build
    period on and with them the flows' ``u_upper``. So each priced ``(mu,
    pricing bound)``, from the relaxation (build rows' duals dropped) or any
    fixed solve, bounds every pattern at the cost of a few dot products, and
    a pattern's bound is the least over all of them."""

    def __init__(self, lp, uses, upper, discount):
        self.network, self.uses, self.upper, self.discount = lp.network, uses, upper, discount
        self.T = lp.num_periods
        self.keep = np.flatnonzero([label[0] != "build" for label in lp.labels])
        self.labels = [lp.labels[i] for i in self.keep]
        self.row = {label: k for k, label in enumerate(self.labels)}
        nx = lp.num_processes * self.T
        self.F = lp.F[self.keep][:, :nx].tocsc()
        self.g = lp.g[:nx]
        self.d = lp.d[self.keep]
        self.duals = []  # (mu on the kept rows, pricing bound)
        self.rhs = {}
        self.best = {}  # pattern -> (bound, number of duals folded in)

    def add(self, result, relaxed=False):
        for mu, priced in result["priced"]:
            mu = np.asarray(mu)[self.keep] if relaxed else np.asarray(mu)
            if len(mu) != len(self.d):
                raise ValueError("duals for different rows")
            self.duals.append((mu, float(priced)))

    def pattern_rhs(self, pattern):
        """``d``, the flows' ``u_upper`` and the capex spent with ``pattern``
        fixed, as ``build_network_lp`` of the fixed network has them."""
        if pattern not in self.rhs:
            fixed, upper, spent = fix_investments(self.network, self.upper, self.discount, pattern)
            d = self.d.copy()
            for r, t in zip(*np.nonzero(upper != self.upper)):
                d[self.row[("resource", int(r), int(t), +1)]] = upper[r, t]
            u_upper = process_limits(fixed, self.uses, upper, self.T).ravel()
            self.rhs[pattern] = d, u_upper, spent
        return self.rhs[pattern]

    def bound(self, pattern):
        value, seen = self.best.get(pattern, (np.inf, 0))
        if seen < len(self.duals):
            d, u_upper, spent = self.pattern_rhs(pattern)
            for mu, priced in self.duals[seen:]:
                flows = np.maximum(self.g - self.F.T @ mu, 0.0) @ u_upper
                value = min(value, priced + mu @ d + flows - spent)
            self.best[pattern] = value, len(self.duals)
        return value

    def tighten(self, pattern, value):
        """A bound from elsewhere (a fixed solve's own)."""
        self.best[pattern] = min(self.bound(pattern), value), len(self.duals)


def describe_pattern(network, pattern, years=None):
    parts = []
    for inv, tau in zip(network.investments, pattern):
        when = "never" if tau is None else f"period {tau if years is None else years[tau]}"
        parts.append(f"{inv.name}: {when}")
    return ", ".join(parts) or "no investments"


# --------------------------------------------------------------------------
# Reports.


def print_network(lp, z, u, out=print):
    """Per-period tables: materials, process flows and builds."""
    T, net = lp.num_periods, lp.network
    made, used, held = lp.material_balance(z, u)
    head = "".join(f"{t:>12d}" for t in range(T))
    out(f"{'material (made / used / held, kt)':38s}{head}")
    for m, mat in enumerate(net.materials):
        for label, row in (("made", made[m]), ("used", used[m]), ("held", held[m])):
            if label == "held" and mat.capacity <= 0:
                continue
            out(f"  {mat.name + ' ' + label:36s}" + "".join(f"{v / 1e3:12,.1f}" for v in row))
    x = lp.flows(u)
    out(f"{'transportation (kt in)':38s}{head}")
    for p, proc in enumerate(net.processes):
        out(f"  {proc.name:36s}" + "".join(f"{v / 1e3:12,.1f}" for v in x[p]))
    if net.investments:
        b = lp.builds(u)
        out(f"{'investment (share built)':38s}{head}")
        for i, inv in enumerate(net.investments):
            out(f"  {inv.name:36s}" + "".join(f"{v:12.3f}" for v in b[i]))
    if net.blends:
        tonnes, grade = lp.feed(z, u)
        out(f"{'blend (feed grade)':38s}{head}")
        for w, blend in enumerate(net.blends):
            out(f"  {blend.name:36s}" + "".join(f"{v:12.3f}" for v in grade[w]))


def viewer_data(lp, z, u, blocks, profit, uses, upper, discount, grade, grade_label="Grade",
                title=None, names=None, feed_resources=(1,), prices=None, investments=None, grid=None):
    """The data for ``mine_viewer_stockpile_template.html`` from a
    ``NetworkLP`` solution: the pit's fields, the plant feed (blocks' use of
    ``feed_resources``) against its limit, storable materials as stockpiles
    (made in, used out, held), blend windows, and ``network``: every
    material's made, used and held tonnes (with its LP ``prices`` per tonne,
    if given), every process's flow, and the investments. ``investments``
    overrides the LP's (none once builds are fixed): a list of ``(Investment,
    build period or None)``. ``grid``: the whole block model, if ``blocks``
    are only some of it (so gaps between them stay gaps)."""
    nB, T, E = lp.num_blocks, lp.num_periods, lp.num_destinations
    net, P = lp.network, lp.num_processes
    profit = np.asarray(profit, dtype=np.float64).reshape(nB, E)
    uses = [np.asarray(x, dtype=np.float64) for x in uses]
    feed_resources = list(feed_resources)
    X, sent = lp.dug_by(z), lp.sent(z)
    dug = np.diff(np.vstack([np.zeros(nB), X]), axis=0)
    made, used, held = lp.material_balance(z, u)
    x = lp.flows(u)
    clean = lambda a: np.round(np.where(np.abs(a) < 1e-6, 0.0, a), 3).tolist()  # noqa: E731

    tonnes = sum(sent[:, e, :] @ uses[e][0] for e in range(E))
    feed = sum(sent[:, e, :] @ uses[e][feed_resources].sum(axis=0) for e in range(E))
    # Processes using the feed resources (reclaims to the plant) feed it too.
    feeds_plant = [p for p, proc in enumerate(net.processes)
                   if proc.use is not None and np.asarray(proc.use, dtype=np.float64)[feed_resources].sum() > 0]
    per_period_u = np.zeros(T)
    np.add.at(per_period_u, np.r_[np.tile(np.arange(T), P), [t for _, t in lp.build_columns]].astype(int),
              lp.g * np.asarray(u))
    value = discount * sum(sent[:, e, :] @ profit[:, e] for e in range(E)) + per_period_u
    feed_limit = np.asarray(upper, dtype=np.float64)[feed_resources].sum(axis=0)
    producing = sorted({o.destination for o in net.outputs})
    feeding = [e for e in range(E) if uses[e][feed_resources].any()]
    dug_ever = X[-1] > 1e-3
    is_ore = sum((sent[:, e, :].sum(axis=0) for e in producing), np.zeros(nB)) > 1e-6
    grid = blocks if grid is None else grid
    gi, gj, gk = (np.searchsorted(np.unique(whole), some) for whole, some in (
        (grid.x, blocks.x), (grid.y, blocks.y), (-grid.z, -blocks.z)))
    gi, gj, gk = gi - gi.min(), gj - gj.min(), gk - gk.min()
    block_tonnes = uses[0][0]
    storable = [m for m, mat in enumerate(net.materials) if mat.capacity > 0]

    def window(bound):
        bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), (T,))
        return None if not np.isfinite(bound).any() else [float(v) if np.isfinite(v) else None for v in bound]

    feed_tonnes, feed_grade = lp.feed(z, u)
    shares = lp.builds(u)
    if investments is None:
        investments = [(inv, None) for inv in net.investments]
        share_of = lambda i: shares[i]  # noqa: E731
    else:
        def share_of(i):
            s = np.zeros(T)
            if investments[i][1] is not None:
                s[investments[i][1]] = 1.0
            return s
    built = []
    for i, (inv, tau) in enumerate(investments):
        s = share_of(i)
        if tau is None and s.max(initial=0) > 1 - 1e-6:
            tau = int(np.argmax(s))
        built.append(dict(name=inv.name, capex=float(inv.capex), built=tau, share=np.round(s, 4).tolist()))
    price = lambda m: None if prices is None else round(float(prices[m]), 4)  # noqa: E731
    return dict(
        nx=int(gi.max()) + 1, ny=int(gj.max()) + 1, nz=int(gk.max()) + 1, T=T,
        i=gi.tolist(), j=gj.tolist(), k=gk.tolist(),
        grade=np.round(grade, 4).tolist(),
        ore=is_ore.astype(int).tolist(),
        average_period=np.round(np.where(dug_ever, np.arange(T) @ dug / np.maximum(X[-1], 1e-12), -1.0), 3).tolist(),
        dug_blocks=np.flatnonzero(dug_ever).tolist(),
        dug_by_period=np.round(np.clip(X[:, dug_ever].T, 0.0, 1.0), 4).tolist(),
        tonnes=clean(tonnes),
        ore_tonnes=clean(feed + sum((x[p] for p in feeds_plant), np.zeros(T))),
        discounted_value=clean(value),
        num_destinations=E,
        destination=np.where(dug_ever, sent.sum(axis=0).argmax(axis=0), -1).tolist(),
        destination_names=names or [f"path {e}" for e in range(E)],
        mill_destination=feeding[0] if feeding else 0,
        lp_value=float(lp.objective(z, u)),
        tonnes_per_unit=float(np.median(block_tonnes[block_tonnes > 0])),
        mill_direct=clean(feed),
        mill_limit=clean(feed_limit) if np.isfinite(feed_limit).all() else None,
        stockpiles=[
            dict(name=net.materials[m].name,
                 # The destination whose blocks make this material, so the
                 # heap is coloured like the blocks sent to it.
                 destination=next((o.destination for o in net.outputs if o.material == m),
                                  E + next((p for p, proc in enumerate(net.processes) if proc.input == m), P + j)),
                 capacity=float(net.materials[m].capacity) if np.isfinite(net.materials[m].capacity) else None,
                 value=price(m), value_label="LP value per tonne", out_label="used",
                 inflow=clean(made[m]), reclaim=clean(used[m]), inventory=clean(held[m]),
                 feeds_mill=any(net.processes[p].input == m for p in feeds_plant))
            for j, m in enumerate(storable)
        ],
        blends=[
            dict(name=b.name, destination=int(b.blocks[0][0]) if b.blocks else (feeding[0] if feeding else 0),
                 lower=window(b.lower), upper=window(b.upper), tonnes=clean(feed_tonnes[w]),
                 grade=[None if np.isnan(v) else round(float(v), 4) for v in feed_grade[w]])
            for w, b in enumerate(net.blends)
        ],
        network=dict(
            materials=[dict(name=mat.name, made=clean(made[m]), used=clean(used[m]),
                            held=clean(held[m]) if mat.capacity > 0 else None, price=price(m))
                       for m, mat in enumerate(net.materials)],
            processes=[dict(name=proc.name, input=proc.input, value=float(proc.value), flow=clean(x[p]))
                       for p, proc in enumerate(net.processes)],
            investments=built,
        ),
        labels=dict(title=title or "LP schedule with a transportation network", tonnes="Tonnes dug",
                    ore="Tonnes to the plants", value="Discounted value", grade=grade_label,
                    feed="Plant feed from the pit (kt)"),
    )


def pile_grade_blends(network, name, blocks, grade, lower=-np.inf, upper=np.inf, mode="worst"):
    """Grade-target ``NetworkBlend`` rows on a feed of ``blocks`` (a list of
    ``(destination, grade, tonnes)``) plus every process named "reclaim ..."
    (taking a pile filled by ``Output``s), each pile counted at one grade.
    ``mode="average"``: the tonnage-weighted average of the blocks the pile
    can take (as ``bz_stockpiles``), which the LP can exploit by filling the
    pile with its worst blocks. ``mode="worst"``: per limit, the pile's
    lowest grade for ``lower`` and its highest for ``upper`` (one row set
    each), so the assumed grade can never flatter the feed; with narrow
    grade bins (``demo_network(bins=, bin_grade=)``) this costs little."""
    grade = np.asarray(grade, dtype=np.float64)
    sides = []
    if np.isfinite(np.asarray(lower, dtype=np.float64)).any():
        sides.append(("min", lower, -np.inf, np.min))
    if np.isfinite(np.asarray(upper, dtype=np.float64)).any():
        sides.append(("max", -np.inf, upper, np.max))
    if mode == "average" or len(sides) < 2:
        sides = [("", lower, upper, None)] if mode == "average" else sides
    blends = []
    for tag, lo, hi, pick in sides:
        reclaims = []
        for p, proc in enumerate(network.processes):
            if not proc.name.startswith("reclaim"):
                continue
            into = sum(np.asarray(o.tonnes, dtype=np.float64) for o in network.outputs if o.material == proc.input)
            if mode == "average" or pick is None:
                g = float(into @ grade / max(into.sum(), 1e-12))
            else:
                g = float(pick(grade[into > 0]))
            reclaims.append((p, g))
        label = name if mode == "average" or len(sides) == 1 else f"{name} ({tag})"
        blends.append(NetworkBlend(label, blocks=list(blocks), processes=reclaims, lower=lo, upper=hi))
    return blends


def demo_network(profit, uses, upper, discount, mill_scale=1.0, plant2=None, invest=None,
                 stockpile=None, band=(0.2, 0.5), rehandle=0.05, bins=1, bin_grade=None):
    """The ``__main__`` demo on a two-destination MineLib PCPSP (waste and
    mill, resource 0 mining tonnes, then the mill's), with the mill's value
    moved into a processing network:

    - plant A, the old mill, takes a block either way: option 1 (destination
      1) makes concentrate B (80% of the block's value units) and tailings C
      (half its tonnes, holding another 30% of its value units); option 2
      (destination 2) makes B only (95%) but uses 30% more mill time;
    - B is the block's mill margin in thousands, so a unit sells for 1000,
      less 20 to port by conveyor (at most a third of the B there can be in
      a period) or 60 by road train;
    - C can be dumped (1/t) or stockpiled and reprocessed at plant 2, making
      B at the tailings' average value, less 2/t; plant 2 has capacity 0
      unless ``invest = (capex, first, last)`` builds ``plant2`` t/period
      (default: a third of the mill's), a new resource;
    - with ``stockpile`` (a capacity in tonnes), a low-grade ore stockpile
      (destination 3, costing what waste does at the pit) takes the blocks
      whose mill margin per tonne lies between the ``band`` quantiles of the
      positive margins, as ``bz_stockpiles.low_grade_stockpile`` does. Its
      ore is reclaimed to plant A under option 1, using the band's mill time
      per tonne, at fixed yields: B at the band's *lowest* margin per tonne
      (so no block is worth more through the pile than milled at once) and C
      at half its tonnes, less ``rehandle`` of that margin per tonne;
    - with ``bins > 1``, the band is split into that many piles
      (destinations 3, 4, ...) at quantiles of ``bin_grade`` (the grade a
      grade target uses; margin per tonne if ``None``), each its own
      material holding ``stockpile / bins`` and reclaimed at its own lowest
      margin, so the blocks in a pile differ less from what the pile is
      assumed to be (see ``pile_grade_blends``).

    Returns ``(profit, uses, lower, upper, network, names)``."""
    mill_use = [u[1:].sum() for u in uses]
    waste, mill = int(np.argmin(mill_use)), int(np.argmax(mill_use))
    tonnes = np.asarray(uses[waste][0], dtype=np.float64)
    margin = profit[:, mill] - profit[:, waste]
    value_units = np.maximum(margin, 0.0) / 1e3  # B units
    T = len(discount)
    R0 = uses[0].shape[0]
    # New resources: conveyor (B units) and plant 2 (C tonnes).
    conveyor, plant2_r = R0, R0 + 1
    pad = lambda u: np.vstack([u, np.zeros((2, u.shape[1]))])  # noqa: E731
    mill_u = pad(uses[mill])
    opt2_u = mill_u.copy()
    opt2_u[1:R0] *= 1.3
    new_uses = [pad(uses[waste]), mill_u, opt2_u]
    # At the pit both options cost the mining (waste profit); the mill's
    # processing cost is in the value units' margin already.
    new_profit = np.column_stack([profit[:, waste], profit[:, waste], profit[:, waste]])
    total_B = value_units.sum()
    mill_cap = float(np.min(upper[1:]))
    upper_new = np.vstack([upper, np.full((1, T), total_B / 3 / T * 1.0), np.zeros((1, T))])
    upper_new[1:R0] *= mill_scale
    lower_new = np.full_like(upper_new, -np.inf)
    ore = value_units > 0
    c_value = 0.30 * value_units[ore].sum() / max((0.5 * tonnes[ore]).sum(), 1e-9)  # B per t of C
    materials = [
        Material("B concentrate"),
        Material("C tailings", capacity=np.inf),
    ]
    use_conveyor = np.zeros(R0 + 2)
    use_conveyor[conveyor] = 1.0
    use_p2 = np.zeros(R0 + 2)
    use_p2[plant2_r] = 1.0
    processes = [
        Process("B to port, conveyor", 0, value=1000.0 - 20.0, use=use_conveyor),
        Process("B to port, road train", 0, value=1000.0 - 60.0),
        Process("C dump", 1, value=-1.0),
        Process("C at plant 2", 1, outputs={0: c_value}, value=-2.0, use=use_p2),
    ]
    outputs = [
        Output(1, 0, 0.80 * value_units),
        Output(1, 1, np.where(ore, 0.5 * tonnes, 0.0)),
        Output(2, 0, 0.95 * value_units),
    ]
    investments = []
    if invest is not None:
        capex, first, last = invest
        capacity = plant2 if plant2 is not None else mill_scale * mill_cap / 3
        investments.append(Investment("plant 2", plant2_r, capacity, capex, int(first), int(last)))
    names = ["waste", "plant A option 1", "plant A option 2"]
    if stockpile is not None:
        per_tonne = np.where(tonnes > 0, margin / np.maximum(tonnes, 1e-12), 0.0)
        lo, hi = np.quantile(per_tonne[per_tonne > 0], band)
        in_band = (per_tonne >= lo) & (per_tonne <= hi)
        key, key_name = (per_tonne, "/t") if bin_grade is None else (np.asarray(bin_grade, dtype=np.float64), "")
        edges = np.quantile(key[in_band], np.linspace(0, 1, bins + 1))
        for k in range(bins):
            k_lo, k_hi = edges[k], edges[k + 1]
            eligible = in_band & (key >= k_lo) & ((key < k_hi) if k < bins - 1 else (key <= k_hi))
            if not eligible.any():
                continue
            b_lo = float(per_tonne[eligible].min())  # the bin's lowest margin per tonne
            reclaim_use = mill_u[:, eligible].sum(axis=1) / tonnes[eligible].sum()
            reclaim_use[0] = 0.0  # reclaiming isn't mining
            label = "LG ore" if bins == 1 else f"LG ore bin {k + 1}"
            lg = len(materials)
            materials.append(Material(label, capacity=float(stockpile) / bins))
            outputs.append(Output(len(names), lg, np.where(eligible, tonnes, 0.0)))
            processes.append(Process(
                f"reclaim {label} to plant A", lg, outputs={0: 0.80 * b_lo / 1e3, 1: 0.5},
                value=-rehandle * b_lo, use=reclaim_use,
            ))
            new_profit = np.column_stack([new_profit, profit[:, waste]])
            new_uses = new_uses + [new_uses[0]]
            names.append("low-grade stockpile" if bins == 1 else f"LG stockpile {k + 1} ({k_lo:.2f}–{k_hi:.2f}{key_name})")
    network = Network(materials, outputs, processes, investments)
    return new_profit, new_uses, lower_new, upper_new, network, names


def best_investments(solve, round_schedule, lp, result, discount, uses, upper, max_solves=12, log=print):
    """Turn the relaxed LP's builds into decisions by branch and bound over
    the build patterns: every pattern has an upper bound on its LP value
    (``PatternBounds``, from the relaxation's duals at first). Take the
    pattern with the highest bound, fix its builds (``fix_investments``),
    solve that LP with ``solve(network, upper, part)`` (BZ, warm-started from
    the relaxation's partition) and fold its duals into every pattern's
    bound; round it with ``round_schedule(lp, result, upper)`` only if its
    own bound beats the best schedule so far (``None`` to skip rounding:
    patterns are then ranked by LP value). Stop when no pattern left can beat
    the best, or after ``max_solves`` fixed solves.

    Returns ``(tries, open_bounds)``: the solved patterns, best first, and
    the bound of each pattern not solved (none above the best value unless
    ``max_solves`` stopped the search)."""
    bounds = PatternBounds(lp, uses, upper, discount)
    bounds.add(result, relaxed=True)
    support = all_patterns(lp, result["u"])
    remaining = set(support)
    incumbent, tries = -np.inf, []
    while remaining and len(tries) < max_solves:
        pattern = max(remaining, key=lambda p: (bounds.bound(p), support[p]))
        if bounds.bound(pattern) <= incumbent:
            break
        remaining.discard(pattern)
        log(f"\n--- builds: {describe_pattern(lp.network, pattern)} "
            f"(bound {bounds.bound(pattern):,.0f}, best so far {incumbent:,.0f}) ---")
        fixed, upper_fixed, spent = solve.fix(pattern)
        start = perf_counter()
        lp_f, res_f = solve(fixed, upper_fixed, result.get("part"))
        d, u_upper, _ = bounds.pattern_rhs(pattern)
        if lp_f.labels != bounds.labels or not np.allclose(lp_f.d, d) or not np.allclose(lp_f.u_upper, u_upper):
            raise AssertionError("PatternBounds' rows differ from the fixed LP's")
        bounds.add(res_f)
        bounds.tighten(pattern, res_f["upper"] - spent)
        lp_value, bound = res_f["lower"] - spent, bounds.bound(pattern)
        log(f"LP {lp_value:,.0f} (bound {bound:,.0f}) after capex {spent:,.0f}  "
            f"[{perf_counter() - start:.1f}s]")
        entry = dict(pattern=pattern, lp=lp_value, bound=bound, spent=spent, schedule=None, value=None)
        if round_schedule is None:
            incumbent = max(incumbent, lp_value)
        elif bound > incumbent:
            schedule = round_schedule(lp_f, res_f, upper_fixed)
            entry.update(schedule=schedule, value=schedule.value - spent)
            incumbent = max(incumbent, entry["value"])
            log(f"schedule {entry['value']:,.0f}")
        else:
            log(f"not rounded: no schedule can beat {incumbent:,.0f}")
        tries.append(entry)
        del lp_f, res_f
    key = (lambda e: e["lp"]) if round_schedule is None else (
        lambda e: -np.inf if e["value"] is None else e["value"])
    return sorted(tries, key=lambda e: -key(e)), {p: bounds.bound(p) for p in remaining}


if __name__ == "__main__":
    import argparse
    import gc
    import os

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from scipy.optimize import linprog

    from motherlode import minelib

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", nargs="?", default="newman1")
    parser.add_argument("data", nargs="?", default=None)
    parser.add_argument("--mill-scale", type=float, default=1.0, help="scale the mill limits")
    parser.add_argument("--invest", nargs=3, type=float, metavar=("CAPEX", "FIRST", "LAST"), default=None,
                        help="plant 2 as an optional investment, built in a period FIRST..LAST")
    parser.add_argument("--plant2", type=float, default=None, help="plant 2's capacity, t/period")
    parser.add_argument("--blend-min", type=float, default=None,
                        help="lowest average grade of plant A's feed each period (see --grade)")
    parser.add_argument("--blend-max", type=float, default=None,
                        help="highest average grade of plant A's feed each period (see --grade)")
    parser.add_argument("--grade", default=None,
                        help="the blocks' grade for --blend-min/--blend-max: 'column:K' or 'margin' "
                             "(default: the instance's grade column if it has one, margin otherwise)")
    parser.add_argument("--stockpile", type=float, default=None, metavar="TONNES",
                        help="add a low-grade ore stockpile of this capacity (inf: unlimited)")
    parser.add_argument("--stockpile-bins", type=int, default=1, metavar="N",
                        help="split the stockpile into N bins, each holding TONNES / N: by the "
                             "--grade grade with a grade target, by margin per tonne otherwise")
    parser.add_argument("--pile-grade", choices=["worst", "average"], default="worst",
                        help="grade each pile counts at in a grade target: per limit its lowest "
                             "(minimum) or highest (maximum) block grade, or its average")
    parser.add_argument("--schedule", action=argparse.BooleanOptionalAction, default=True,
                        help="round to a block schedule (rounding_network.py)")
    parser.add_argument("--restarts", type=int, default=0, help="randomised TopoSort restarts per variant")
    parser.add_argument("--max-solves", "--max-candidates", dest="max_solves", type=int, default=12,
                        help="most build patterns solved (the search usually stops sooner)")
    parser.add_argument("--highs", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--max-flow", choices=bz.MAX_FLOWS, default="auto")
    parser.add_argument("--crude", action="store_true")
    parser.add_argument("--pricing-memory", type=float, default=0.5)
    args = parser.parse_args()
    data = args.data or str(paths.minelib_data() / args.name)

    if bz.has_jaddle():
        import jaddle.jaddle_optimisers as jo

        jo.configure_jax("float32" if args.crude else "float64")
    master_tol = 1e-3 if args.crude else 1e-7
    MASTER_TOLERANCE = dict(primal_feasibility_tolerance=master_tol, dual_feasibility_tolerance=master_tol,
                            dual_gap_tolerance=master_tol)
    GAP_TOLERANCE = 1e-3 if args.crude else 1e-5
    ACCURATE = not args.crude

    instance = minelib.load(data, args.name, "pcpsp")
    model, block_arcs = instance.model, instance.arcs
    nB, T = model.num_blocks, model.num_periods
    uses0 = [C.T.toarray() for C in model.coefficients]
    lower0, upper0 = model.limit_arrays()
    # The demo expects resource 0 to be mining tonnes, used by every
    # destination; some instances (McLaughlin) only have a mill, so add an
    # unlimited tonnes row, as bz_stockpiles.py does.
    if any(not u[0].any() for u in uses0):
        tonnes = np.max([u[0] for u in uses0], axis=0)
        uses0 = [np.vstack([tonnes, u]) for u in uses0]
        no_limit = np.full((1, upper0.shape[1]), np.inf)
        upper0, lower0 = np.vstack([no_limit, upper0]), np.vstack([-no_limit, lower0])
        print("No mining resource: added an unlimited tonnes resource 0")
    discount = model.discount_factors()
    default_grade = (f"column:{minelib.GRADE_COLUMNS[args.name][1]}"
                     if args.name in minelib.GRADE_COLUMNS else "margin")
    if args.grade is not None and args.blend_min is None and args.blend_max is None:
        raise SystemExit("--grade needs --blend-min and/or --blend-max")
    ore_grade = None
    if args.blend_min is not None or args.blend_max is not None:
        grade_spec = args.grade or default_grade
        try:
            ore_grade, blend_label = bzs.block_grade(grade_spec, instance.blocks, model.profit, uses0)
        except ValueError as error:
            raise SystemExit(str(error))
        if grade_spec == default_grade and args.name in minelib.GRADE_COLUMNS:
            blend_label = minelib.GRADE_COLUMNS[args.name][0]
    profit, uses, lower, upper, network, names = demo_network(
        model.profit, uses0, upper0, discount, args.mill_scale, args.plant2, args.invest, args.stockpile,
        bins=args.stockpile_bins, bin_grade=ore_grade,
    )
    if args.stockpile_bins > 1 and args.stockpile is None:
        raise SystemExit("--stockpile-bins needs --stockpile")
    E = len(names)
    print(f"{model.name}: {nB} blocks, {T} periods; destinations {names}; mill x{args.mill_scale:g}")
    for proc in network.processes:
        print(f"  process {proc.name}: {network.materials[proc.input].name} -> "
              f"{ {network.materials[m].name: round(r, 4) for m, r in proc.outputs.items()} }, value {proc.value:g}/t")
    for inv in network.investments:
        print(f"  investment {inv.name}: +{np.max(inv.added):,.0f} t/period of resource {inv.resource} "
              f"for {inv.capex:,.0f}, periods {inv.first}..{inv.last}")

    # Grade target on plant A's feed: blocks under either option at their
    # own grade, plus reclaimed LG ore at each pile's assumed grade
    # (--pile-grade: worst per limit, or the pile's average).
    if ore_grade is not None:
        feed_tonnes = np.max([u[0] for u in uses0], axis=0)
        network.blends.extend(pile_grade_blends(
            network, f"Plant A feed: {blend_label.lower()}",
            [(1, ore_grade, feed_tonnes), (2, ore_grade, feed_tonnes)], ore_grade,
            lower=-np.inf if args.blend_min is None else args.blend_min,
            upper=np.inf if args.blend_max is None else args.blend_max,
            mode=args.pile_grade,
        ))
        fed = (feed_tonnes > 0) & (bzs.margin_per_tonne(model.profit, uses0) > 0)  # worth milling
        print(f"Grade target on plant A's feed, {grade_spec}: in [{args.blend_min}, {args.blend_max}]; "
              f"ore blocks {np.percentile(ore_grade[fed], 5):.3g} (5%) to {np.percentile(ore_grade[fed], 95):.3g} (95%)")
        for blend in network.blends:
            if blend.processes:
                print(f"  {blend.name}: piles counted at "
                      + ", ".join(f"{g:.3f}" for _, g in blend.processes))

    # Partition seeds: nested pits on each block's best value through the
    # network at the LP-free guess of B at 1000 and C at nothing.
    guess = profit.copy()
    for o in network.outputs:
        if o.material == 0:
            guess[:, o.destination] += 1000.0 * o.tonnes
    block_value = guess.max(axis=1)
    pits = bz.max_flow_closure(args.max_flow, nB, block_arcs)
    factors = np.geomspace(0.01, 1.0, 15)
    nested = np.array(pits.batch(np.where(block_value[None, :] > 0, factors[:, None] * block_value, block_value)))
    shell = np.where(nested.any(axis=0), np.argmax(nested, axis=0), len(factors))
    pits.close()

    base = network_base_lp(profit, block_arcs, len(upper), discount)
    start_part = bz.initial_partition(base, shell * E + guess.argmax(axis=1))
    pricing = bz.PeriodPricing(base, exact=ACCURATE, solver=args.max_flow, memory_fraction=args.pricing_memory)

    def solve(net, upper_used, part=None, label="LP"):
        lp = build_network_lp(profit, block_arcs, uses, lower, upper_used, discount, net, base=base)
        print(f"{label}: {lp.n} block variables, {len(lp.g)} flow/build variables, {len(lp.d)} rows")
        start = perf_counter()
        result = bzs.run_bz(lp, start_part if part is None else part, pricing, MASTER_TOLERANCE,
                            gap_tolerance=GAP_TOLERANCE, crossover=ACCURATE, exact_pricing=ACCURATE)
        print(f"BZ: {result['lower']:,.0f} (bound {result['upper']:,.0f}) in {perf_counter() - start:.1f}s, "
              f"max violation {lp.violation(result['z'], result['u']):.1e}")
        if args.highs == "always" or (args.highs == "auto" and lp.n <= 20_000):
            full = lp.full_lp()
            start = perf_counter()
            highs = linprog(full.c, A_ub=full.A_ineq, b_ub=full.b_ineq,
                            bounds=np.c_[full.lower_bounds, full.upper_bounds], method="highs")
            result["highs"] = -highs.fun
            print(f"HiGHS full LP: {-highs.fun:,.0f} in {perf_counter() - start:.1f}s "
                  f"(BZ relative error {(-highs.fun - result['lower']) / abs(highs.fun):.1e})")
        return lp, result

    solve.fix = lambda pattern: fix_investments(network, upper, discount, pattern)

    print("\n=== LP" + (" relaxation (builds continuous)" if network.investments else "") + " ===")
    lp, result = solve(network, upper)
    print_network(lp, result["z"], result["u"])

    # Viewer pages, in the mine's folder.
    from motherlode import rounding_network

    grade_label, grade = minelib.colour_values(args.name, instance.blocks, block_value)
    out_dir = paths.outputs(args.name)
    tag = (f"_mill{args.mill_scale:g}" if args.mill_scale != 1 else "") + (
        f"_invest{args.invest[0]:g}_{int(args.invest[1])}-{int(args.invest[2])}" if args.invest else ""
    ) + (f"_pile{args.stockpile / 1e3:g}kt" if args.stockpile is not None else "") + (
        f"x{args.stockpile_bins}" if args.stockpile is not None and args.stockpile_bins > 1 else ""
    ) + (
        "_blend{}-{}".format("" if args.blend_min is None else f"{args.blend_min:g}",
                             "" if args.blend_max is None else f"{args.blend_max:g}")
        if args.blend_min is not None or args.blend_max is not None else ""
    ) + ("_crude" if args.crude else "")

    def write_page(lp_w, z_w, u_w, mu_w, upper_w, title, suffix, investments=None, schedule=None):
        prices = rounding_network.topo_profit(lp_w, z_w, u_w, mu_w, profit, discount)[1]
        data = viewer_data(lp_w, z_w, u_w, instance.blocks, profit, uses, upper_w, discount, grade, grade_label,
                           title=title, names=names, prices=prices, investments=investments)
        if schedule is not None:
            data["dig_time"] = np.round(schedule.dig_time()[data["dug_blocks"]], 6).tolist()
        path = os.path.join(out_dir, f"{args.name}_network{tag}_{suffix}.html")
        bzs.write_viewer(path, data)
        print(f"Saved {path}")

    relaxed = " (builds relaxed)" if network.investments else ""
    write_page(lp, result["z"], result["u"], result["mu"], upper,
               f"MineLib {model.name}: processing network, LP{relaxed}", "bz")

    round_schedule = None
    if args.schedule:
        def round_schedule(lp_r, res, upper_r):
            start = perf_counter()
            schedule = rounding_network.best_schedule(
                lp_r, res["z"], res["u"], res["mu"], profit, uses, lower, upper_r, discount,
                block_arcs, instance.blocks.z, restarts=args.restarts,
            )
            bound = res["upper"]
            print(f"Best schedule ({schedule.name}): {schedule.value:,.0f}, "
                  f"{(bound - schedule.value) / abs(bound):.2%} below the LP bound  [{perf_counter() - start:.1f}s]")
            return schedule

    if network.investments:
        start = perf_counter()
        tries, open_bounds = best_investments(solve, round_schedule, lp, result, discount, uses, upper,
                                              max_solves=args.max_solves)
        search_time = perf_counter() - start
        relaxed = result["upper"]
        print("\nbuilds                                LP value       LP bound       schedule   vs relaxation bound")
        for e in tries:
            v = e["value"] if e["value"] is not None else e["lp"]
            print(f"{describe_pattern(network, e['pattern']):30s} {e['lp']:14,.0f} {e['bound']:14,.0f} "
                  f"{'-' if e['value'] is None else format(e['value'], ',.0f'):>14} "
                  f"{(relaxed - v) / abs(relaxed):12.2%}")
        for pattern, b in sorted(open_bounds.items(), key=lambda x: -x[1]):
            print(f"{describe_pattern(network, pattern):30s} {'not solved':>14} {b:14,.0f}")
        best = tries[0]
        best_value = best["value"] if best["value"] is not None else best["lp"]
        ceiling = max([e["bound"] for e in tries] + list(open_bounds.values()))
        print(f"\nBest: {describe_pattern(network, best['pattern'])}, {best_value:,.0f}: "
              f"{(ceiling - best_value) / abs(ceiling):.2%} below the best LP bound over all "
              f"{len(tries) + len(open_bounds)} build patterns ({ceiling:,.0f}; relaxation {relaxed:,.0f})")
        print(f"Search: {len(tries)} fixed solves, "
              f"{sum(e['schedule'] is not None for e in tries)} rounded, {search_time:.1f}s")
        if best["schedule"] is not None:
            fixed, upper_fixed, spent = solve.fix(best["pattern"])
            lp_f = build_network_lp(profit, block_arcs, uses, lower, upper_fixed, discount, fixed, base=base)
            z_s = rounding_network.schedule_to_lp(lp_f, best["schedule"].period, best["schedule"].split)
            print_network(lp_f, z_s, best["schedule"].flow)
            # Prices from the fixed-build LP's duals, re-solved warm.
            _, res_f = solve(fixed, upper_fixed, result.get("part"), label="Best builds' LP")
            write_page(lp_f, z_s, best["schedule"].flow, res_f["mu"], upper_fixed,
                       f"MineLib {model.name}: processing network, schedule ({describe_pattern(network, best['pattern'], years=range(1, T + 1))})",
                       "schedule", investments=list(zip(network.investments, best["pattern"])),
                       schedule=best["schedule"])
    elif round_schedule is not None:
        pricing.close()
        bz.free_jaddle()
        gc.collect()
        schedule = round_schedule(lp, result, upper)
        z_s = rounding_network.schedule_to_lp(lp, schedule.period, schedule.split)
        print_network(lp, z_s, schedule.flow)
        write_page(lp, z_s, schedule.flow, result["mu"], upper,
                   f"MineLib {model.name}: processing network, schedule", "schedule", schedule=schedule)
