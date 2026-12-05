# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Contents: what materials carry besides their tonnes (Fe, silica, ...), and
steps that change both, as a plain ``bz_network.Network``.

A material's *bundle* is ``(tonnes, content 1, content 2, ...)``. A step turns
its input's bundle into each output's with a table (a matrix), so anything
linear is allowed: tonnes lost, Fe split between two products, tonnes of
concentrate made per tonne of Fe.

A bundle has to stay together. Where a mixture is split between two steps that
treat contents differently, the Fe each gets is its share times the mixture's
grade, both unknown, which isn't linear. So:

- Before a stockpile, each block (or part of a block) chooses its own steps.
  A path and a choice at each such split is a *route*, one destination for
  the solver. A block's bundle is then known all along its route, and
  everything it makes, earns and uses on the way is a block number. Steps
  that treat contents the same and differ only per tonne (a conveyor and a
  road) share one mixture and add no routes.
- After a stockpile, a tonne holds fixed contents (``Contents.piles``), so a
  step's table becomes plain rates. A step that leads to a split then has one
  copy (clone) per route, sharing its limit through a hidden resource.

Only contents that matter are followed: those something downstream is paid,
charged, limited or made by (``relevant``).
"""

import itertools
from dataclasses import dataclass, field

import numpy as np

from motherlode import bz_network as bzn

WARN_ROUTES, MAX_ROUTES = 16, 64
PILES = ("lowest", "average", "highest")


@dataclass
class Step:
    """What a process does with contents. ``tables[m]``: (1 + contents, 1 +
    contents), how much of each part of ``m``'s bundle (rows) it makes per
    unit of each part of its input's (columns); ``[0, 0]`` is the process'
    own rate. ``value`` and ``use``: per unit of each content in (``value``
    with what sinks pay). ``sinks``: {sink id: share}."""

    tables: dict
    value: np.ndarray  # (contents,)
    use: np.ndarray  # (resources, contents)
    sinks: dict = field(default_factory=dict)


@dataclass
class Target:
    """A grade target on content ``content``: ``weights[k]`` tonnes of feed
    per tonne process ``k`` takes."""

    name: str
    content: int
    weights: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    id: str = None


@dataclass
class Contents:
    names: list
    made: list  # per output: (contents, blocks)
    steps: list  # per process
    targets: list = field(default_factory=list)
    piles: dict = field(default_factory=dict)  # material -> one setting per content: PILES or a number


@dataclass
class Routes:
    """The solver's problem, and whose its parts are. ``made`` and ``sinks``:
    where contents come from, ``{(material or sink id, content): [(route or
    None, process or None, amounts (blocks,) or a number per unit)]}``."""

    profit: np.ndarray
    uses: list
    lower: np.ndarray
    upper: np.ndarray
    network: object
    names: list
    path_of: np.ndarray
    process_of: np.ndarray
    material_of: np.ndarray
    made: dict
    sinks: dict
    piles: dict  # material -> contents per tonne
    followed: list  # per material: whether its contents are followed block by block
    # The steps chosen on the way: per route and per process, ``{trail: step}``.
    # A trail is what was passed, ending in the material the choice is at
    # (``None`` for a step that stands for all that share a mixture).
    route_turns: list
    process_turns: list
    tracked: list  # per step: the materials it makes that are followed, or held with contents


class RouteError(ValueError):
    """``kind`` and ``index``: what it is about."""

    def __init__(self, message, kind=None, index=None):
        super().__init__(message)
        self.kind, self.index = kind, index


class _Builder:
    def __init__(self, network, contents, path_names):
        self.net, self.c, self.path_names = network, contents, path_names
        self.M, self.P, self.K = len(network.materials), len(network.processes), len(contents.names)
        self.stored = [m.capacity > 0 for m in network.materials]
        self.takers = [[k for k, q in enumerate(network.processes) if q.input == m] for m in range(self.M)]
        self.warnings = []  # (message, kind, index)
        self.mixed = set()  # sinks that get an unknown part of a mixture's contents
        self._relevant()
        self.tracked = [[m for m, A in s.tables.items() if self.rel[m].any() or A[0, 1:].any()] for s in contents.steps]
        # Followed block by block (or clone by clone), not as one mixture.
        self.followed = [self.rel[m].any() and not self.stored[m] for m in range(self.M)]
        self.choice = [self.followed[m] and self._differ(m) for m in range(self.M)]
        self.count = {}
        for m in range(self.M):
            self._count(m, ())
        self.mat, self.private, self.materials, self.material_of = {}, {}, [], []
        for m, material in enumerate(network.materials):
            for k in self.takers[m] if self.choice[m] else [None]:
                name = material.name if k is None else f"{material.name} for {network.processes[k].name}"
                (self.mat if k is None else self.private)[m if k is None else (m, k)] = len(self.materials)
                self.materials.append(bzn.Material(name, capacity=material.capacity, grade=material.grade))
                self.material_of.append(m)
        # What can go into each pile, per tonne.
        self.low, self.high = np.full((self.M, self.K), np.inf), np.full((self.M, self.K), -np.inf)
        self.total = np.zeros((self.M, self.K + 1))
        self.from_flows = np.zeros(self.M, bool)

    def _relevant(self):
        """``rel[m, j]``: content ``j`` of material ``m`` matters."""
        c = self.c
        self.rel = np.zeros((self.M, self.K), bool)
        own = []
        for k, step in enumerate(c.steps):
            need = (step.value != 0) | (step.use != 0).any(axis=0)
            for t in c.targets:
                need[t.content] |= t.weights[k] > 0
            for A in step.tables.values():
                need |= A[0, 1:] != 0
            own.append(need)
        while True:
            before = self.rel.copy()
            for k, step in enumerate(c.steps):
                m = self.net.processes[k].input
                self.rel[m] |= own[k]
                for o, A in step.tables.items():
                    self.rel[m] |= (A[1:, 1:] != 0)[self.rel[o]].any(axis=0)
            if np.array_equal(before, self.rel):
                return

    def _differ(self, m):
        """Whether the steps taking ``m`` treat its contents differently."""
        followed = sorted({o for k in self.takers[m] for o in self.tracked[k]})
        none = np.zeros((self.K + 1, self.K + 1))

        def treatment(k):
            s = self.c.steps[k]
            parts = [s.value, s.use.ravel(), [t.weights[k] for t in self.c.targets]]
            parts += [s.tables.get(o, none)[np.r_[True, self.rel[o]]].ravel() for o in followed]
            return np.concatenate([np.ravel(p) for p in parts])

        first, *others = [treatment(k) for k in self.takers[m]]
        return any(not np.allclose(first, x, rtol=1e-12, atol=0) for x in others)

    def _branches(self, m):
        """The steps that stand for what happens to ``m``: each one at a
        choice, any one otherwise."""
        return self.takers[m] if self.choice[m] else self.takers[m][:1]

    def _count(self, m, above):
        """The number of routes from material ``m`` on."""
        if not self.followed[m] or not self.takers[m]:
            return 1
        if m in above:
            names = [self.net.materials[i].name for i in above[above.index(m):]]
            raise RouteError(f"{' and '.join(names)} go round in a loop, so their contents can't be followed: "
                             "make one of them a stockpile", "materials", m)
        if m not in self.count:
            self.count[m] = sum(self._product(k, (*above, m)) for k in self._branches(m))
        return self.count[m]

    def _product(self, k, above=()):
        out = 1
        for o in self.tracked[k]:
            out *= self._count(o, above)
        return out

    # ----------------------------------------------------------------
    # Walking downstream. A walk returns alternatives, (labels, actions) each;
    # an action is (kind, key, amounts).

    def _combine(self, lists):
        return [(sum((a[0] for a in combo), ()), sum((a[1] for a in combo), []))
                for combo in itertools.product(*lists)]

    def _step(self, k, q, pooled, trail=()):
        """Alternatives for bundles ``q`` (1 + contents, blocks or 1) going
        into step ``k`` (standing for all of its material's takers if
        ``pooled``). ``trail``: see ``Routes.route_turns``."""
        s, acts = self.c.steps[k], []
        if s.value.any():
            acts.append(("value", None, s.value @ q[1:]))
        for r in np.flatnonzero(s.use.any(axis=1)):
            acts.append(("use", r, s.use[r] @ q[1:]))
        for w, t in enumerate(self.c.targets):
            if t.weights[k] > 0:
                acts.append(("target", w, t.weights[k] * q[[0, 1 + t.content]]))
        for sid, share in s.sinks.items():
            same = not pooled or all(self.c.steps[i].sinks.get(sid, 0.0) == share
                                     for i in self.takers[self.net.processes[k].input])
            if not same:
                self.mixed.add(sid)
            elif share > 0:
                acts.append(("sink", sid, share * q[1:]))
        lists = [self._walk(o, self._made(k, o, q), trail) for o in self.tracked[k]]
        return [(labels, acts + rest) for labels, rest in self._combine(lists)]

    def _made(self, k, o, q):
        out = self.c.steps[k].tables[o] @ q
        keep = np.r_[True, self.rel[o]]
        out[~keep] = 0.0
        tiny = 1e-9 * np.maximum(np.abs(q).max(initial=0.0), 1.0)
        bad = out < -tiny
        for i in np.flatnonzero(bad.any(axis=1)):
            what = "tonnes" if i == 0 else self.c.names[i - 1]
            many = f" for {int(bad[i].sum()):,} blocks" if q.shape[1] > 1 else ""
            raise RouteError(f"{self.net.processes[k].name} makes a negative amount of {what} in "
                             f"{self.net.materials[o].name}{many}", "processes", k)
        out = np.maximum(out, 0.0)
        empty = (out[0] <= tiny) & (out[1:] > tiny).any(axis=0)
        if empty.any():
            many = f" for {int(empty.sum()):,} blocks" if q.shape[1] > 1 else ""
            raise RouteError(f"{self.net.processes[k].name} puts contents but no tonnes in "
                             f"{self.net.materials[o].name}{many}", "processes", k)
        return out

    def _walk(self, m, q, trail):
        acts = [("made", m, q[1:])]
        if not self.followed[m]:
            if self.stored[m] and self.rel[m].any():
                self._into_pile(m, q)
            return [((), acts + [("put", self.mat[m], q[0])])]
        out = []
        for k in self._branches(m):
            at = self.private[m, k] if self.choice[m] else self.mat[m]
            label = (self.net.processes[k].name,) if self.choice[m] else ()
            turn = [("turn", trail + (m,), k)] if self.choice[m] else []
            onward = trail + (m, k if self.choice[m] else None)
            for labels, rest in self._step(k, q, not self.choice[m] and len(self.takers[m]) > 1, onward):
                out.append((label + labels, acts + turn + [("put", at, q[0])] + rest))
        return out

    # ----------------------------------------------------------------
    # Piles.

    def _into_pile(self, m, q):
        some = q[0] > 0
        if some.any():
            ratio = q[1:, some] / q[0, some]
            self.low[m] = np.minimum(self.low[m], ratio.min(axis=1))
            self.high[m] = np.maximum(self.high[m], ratio.max(axis=1))
            self.total[m] += q.sum(axis=1)
            self.from_flows[m] |= self.in_flows

    def _settings(self, m):
        return self.c.piles.get(m) or ["lowest"] * self.K

    def _pile(self, m):
        """The contents of a tonne taken from material ``m``."""
        out = np.zeros(self.K)
        name = self.net.materials[m].name
        for j in np.flatnonzero(self.rel[m]) if self.stored[m] else ():
            how, what = self._settings(m)[j], self.c.names[j]
            if how not in PILES:
                out[j] = float(how)
            elif not np.isfinite(self.low[m, j]):
                continue  # nothing goes in
            elif how == "average":
                if self.from_flows[m] and self.high[m, j] > self.low[m, j] * (1 + 1e-9):
                    raise RouteError(f"{name} isn't filled only by blocks, so it has no known average {what}: "
                                     "choose lowest or highest, or type it", "materials", m)
                out[j] = self.total[m, 1 + j] / self.total[m, 0]
            else:
                out[j] = self.low[m, j] if how == "lowest" else self.high[m, j]
            if how == "lowest" and out[j] <= 0 < self.high[m, j]:
                self.warnings.append((f"Some of what can go into {name} holds no {what}, so all of it counts as holding none. "
                                      "Limit which blocks can go in, or change what a tonne of it holds", "materials", m))
        return out

    def _reach(self, m):
        """The piles that what is taken from ``m`` can end up in."""
        found, todo, seen = set(), [o for k in self.takers[m] for o in self.tracked[k]], set()
        while todo:
            o = todo.pop()
            if o in seen:
                continue
            seen.add(o)
            if self.followed[o]:
                todo += [x for k in self.takers[o] for x in self.tracked[k]]
            elif self.stored[o]:
                found.add(o)
        return found

    def _pile_order(self):
        """Materials whose takers are flows (not followed by block), each
        after the piles that feed it."""
        flows = [m for m in range(self.M) if not self.followed[m] and self.takers[m]]
        reach = {m: self._reach(m) for m in flows}
        done, order = set(), []
        while len(order) < len(flows):
            ready = []
            for m in flows:
                typed = not self.stored[m] or all(self._settings(m)[j] not in PILES for j in np.flatnonzero(self.rel[m]))
                if m not in done and (typed or all(x in done for x in flows if m in reach[x])):
                    ready.append(m)
            if not ready:
                left = [m for m in flows if m not in done]
                raise RouteError(f"What {' and '.join(self.net.materials[m].name for m in left)} hold depends on themselves: "
                                 "type what a tonne of one of them holds", "materials", left[0])
            order += ready
            done |= set(ready)
        return order

    # ----------------------------------------------------------------

    def build(self, profit, uses, lower, upper):
        net, (n, E), R = self.net, profit.shape, len(upper)
        # Count first: a problem with too many routes is refused quickly.
        totals = np.ones(E, dtype=object)
        for out in net.outputs:
            if np.any(out.tonnes):
                totals[out.destination] *= self._count(out.material, ())
        if sum(totals) > WARN_ROUTES:
            splits = [net.materials[m].name for m in range(self.M) if self.choice[m]]
            text = (f"The paths and the options for {', '.join(splits)} make {sum(totals):,} combinations")
            if sum(totals) > MAX_ROUTES:
                raise RouteError(f"{text}, and {MAX_ROUTES} is the most that can be solved: use fewer options, or put a "
                                 "stockpile in between", "destinations", int(np.argmax(totals)))
            self.warnings.append((f"{text}, so solving may be slow", "destinations", int(np.argmax(totals))))

        made, sinks = {}, {}
        blends = [bzn.NetworkBlend(t.name, lower=t.lower, upper=t.upper) for t in self.c.targets]

        def record(route, process, kind, key, amounts):
            if kind in ("made", "sink"):
                store = made if kind == "made" else sinks
                for j in range(self.K):
                    if amounts[j].any():
                        store.setdefault((key, j), []).append((route, process, amounts[j]))
            elif kind == "target":
                tonnes, content = amounts
                grade = np.divide(content, tonnes, out=np.zeros_like(content), where=tonnes > 0)
                if route is not None:
                    blends[key].blocks.append((route, grade, tonnes))
                else:
                    blends[key].processes.append((process, float(grade[0]), float(tonnes[0])))

        # Blocks.
        self.in_flows = False
        route_profit, route_uses, names, path_of, outputs, route_turns = [], [], [], [], [], []
        for e in range(E):
            lists = []
            for o, out in enumerate(net.outputs):
                if out.destination == e and np.any(out.tonnes):
                    q = np.vstack([out.tonnes, self.c.made[o]])
                    q[1:][~self.rel[out.material]] = 0.0
                    lists.append(self._walk(out.material, q, (("output", o),)))
            for labels, acts in self._combine(lists):
                route = len(names)
                names.append(self.path_names[e] + (": " + ", ".join(labels) if labels else ""))
                path_of.append(e)
                p, u = profit[:, e].copy(), uses[e].copy()
                puts, turns = {}, {}
                for kind, key, amounts in acts:
                    if kind == "value":
                        p += amounts
                    elif kind == "use":
                        u[key] += amounts
                    elif kind == "put":
                        puts[key] = puts.get(key, 0.0) + amounts
                    elif kind == "turn":
                        turns[key] = amounts
                    else:
                        record(route, None, kind, key, amounts)
                route_profit.append(p)
                route_uses.append(u)
                route_turns.append(turns)
                outputs += [bzn.Output(route, m, a) for m, a in puts.items()]

        # Flows: steps on followed materials pass on only what isn't followed
        # block by block; the others are clones, one per route from them.
        self.in_flows = True
        processes, process_of, shared, piles, process_turns = [], [], [], {}, []
        for k, q in enumerate(net.processes):
            if self.followed[q.input]:
                at = self.private[q.input, k] if self.choice[q.input] else self.mat[q.input]
                rates = {self.mat[o]: r for o, r in q.outputs.items() if o not in self.tracked[k]}
                processes.append(bzn.Process(q.name, at, rates, q.value, q.use, q.limit))
                process_of.append(k)
                process_turns.append({})
        for m in self._pile_order():
            piles[m] = self._pile(m)
            bundle = np.r_[1.0, piles[m]][:, None]
            for k in self.takers[m]:
                q, clones = net.processes[k], []
                alternatives = self._step(k, bundle, pooled=False)
                for labels, acts in alternatives:
                    at, value, use = len(processes), q.value, np.zeros(R) if q.use is None else np.array(q.use, dtype=float)
                    rates = {self.mat[o]: r for o, r in q.outputs.items() if o not in self.tracked[k]}
                    turns = {}
                    for kind, key, amounts in acts:
                        if kind == "value":
                            value += float(amounts[0])
                        elif kind == "use":
                            use[key] += float(amounts[0])
                        elif kind == "put":
                            rates[key] = rates.get(key, 0.0) + float(amounts[0])
                        elif kind == "turn":
                            turns[key] = amounts
                        else:
                            record(None, at, kind, key, amounts)
                    name = q.name + (": " + ", ".join(labels) if labels else "")
                    processes.append(bzn.Process(name, self.mat[m], rates, value, use if use.any() else None, q.limit))
                    process_of.append(k)
                    process_turns.append(turns)
                    clones.append(at)
                if len(clones) > 1 and q.limit is not None:
                    shared.append((q.limit, clones))

        # A sink's contents are only known if all that feeds it is followed.
        for sid, j in list(sinks):
            feeders = [q.input for q, s in zip(net.processes, self.c.steps) if s.sinks.get(sid, 0.0) > 0]
            if sid in self.mixed or not all(self.rel[m, j] for m in feeders):
                del sinks[sid, j]

        # Clones share their limit: one resource each, used by nothing else.
        for i, (limit, clones) in enumerate(shared):
            for p, q in enumerate(processes):
                use = np.zeros(R) if q.use is None else np.asarray(q.use)
                use = np.r_[use, np.zeros(R + i + 1 - len(use))]
                use[R + i] = p in clones
                q.use = use
            lower = np.vstack([lower, np.full((1, lower.shape[1]), -np.inf)])
            upper = np.vstack([upper, np.broadcast_to(limit, (1, upper.shape[1]))])
        if shared:
            route_uses = [np.vstack([u, np.zeros((len(shared), n))]) for u in route_uses]
        return Routes(
            np.column_stack(route_profit), route_uses, lower, upper,
            bzn.Network(self.materials, outputs, processes, net.investments, blends), names,
            np.array(path_of), np.array(process_of, dtype=int), np.array(self.material_of, dtype=int), made, sinks, piles,
            self.followed, route_turns, process_turns, self.tracked,
        )


def build_routes(network, contents, profit, uses, lower, upper, path_names):
    """``(Routes, warnings)`` for a network whose ``outputs`` and ``processes``
    are the problem's own, with the ``contents`` they carry. Raises
    ``RouteError`` where contents can't be followed. Contents that matter
    nowhere leave the network as it was. ``network.blends`` are not copied
    (see ``spread_blend``); the targets of ``contents`` are the new
    network's."""
    builder = _Builder(network, contents, path_names)
    return builder.build(profit, uses, lower, upper), builder.warnings


def spread_blend(blend, routes):
    """A grade target on paths and processes, on their routes and clones."""
    blocks = [(int(r), grade, tonnes) for e, grade, tonnes in blend.blocks for r in np.flatnonzero(routes.path_of == e)]
    flows = [(int(p), grade, weight) for k, grade, weight in blend.flows() for p in np.flatnonzero(routes.process_of == k)]
    return bzn.NetworkBlend(blend.name, blocks, flows, blend.lower, blend.upper)
