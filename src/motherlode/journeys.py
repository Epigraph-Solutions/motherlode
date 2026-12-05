# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Whole journeys of the rock in a solution, from the pit to the sinks.

A journey is one way through the network: a path, then materials and steps in
turn, to a sink (or a dump, or a stockpile that still holds it at the end).
Each has the tonnes of rock dug that take it:

- What a step takes from a mixture is an equal share of everything in it, and
  a stockpile is one mixture of all that is in it in that period.
- Rock that becomes several products takes the journey of each, so it is
  counted once on each.
- Each block takes the journeys of what it was mixed into, in the same shares.
- A step that is reached a second time (material going round in a loop) is not
  listed again: the journey goes on from where the step was first reached.
"""

import numpy as np

DUST = 1e-6  # shares of the rock too small to show
ROUNDS = 100  # times round a loop within a period


class _Tracer:
    def __init__(self, problem, lp, z, u):
        self.p, self.T = problem, lp.num_periods
        routes, net = problem.routes, lp.network
        self.sent, self.x = lp.sent(z), lp.flows(u)
        made, _, held = lp.material_balance(z, u)
        held = np.maximum(held, 0.0)
        M, P = len(problem.materials), len(problem.processes)
        self.followed = [False] * M if routes is None else routes.followed
        self.tracked = [[]] * P if routes is None else routes.tracked
        self.route_turns = [{}] * lp.num_destinations if routes is None else routes.route_turns
        self.process_turns = [{}] * len(net.processes) if routes is None else routes.process_turns
        self.ends = [[] for _ in range(P)]  # each process' sinks
        for sid, p, share, _ in problem.sinks:
            k = problem.process_of[p]
            if share > 0 and sid not in self.ends[k]:
                self.ends[k].append(sid)
        # Where each mixture goes: shares (solver's processes, periods), and
        # the share held over.
        self.takers = [[] for _ in range(M)]
        for q, proc in enumerate(net.processes):
            self.takers[problem.material_of[proc.input]].append(q)
        self.share, self.keep = {}, np.zeros((M, self.T))
        for m in range(M):
            stored = problem.materials[m].capacity > 0
            own = np.flatnonzero(np.asarray(problem.material_of) == m)
            kept = held[own].sum(axis=0) if stored else np.zeros(self.T)
            out = np.maximum(self.x[self.takers[m]], 0.0).reshape(-1, self.T)
            whole = out.sum(axis=0) + kept
            scale = np.divide(1.0, whole, out=np.zeros(self.T), where=whole > 1e-6)
            self.keep[m] = kept * scale
            self.share.update({q: row * scale for q, row in zip(self.takers[m], out)})
        self.found, self.pending = {}, {}

    # ``r`` is the rock from each origin: what one path's blocks, with or
    # without one output, sent in one period.

    def add(self, store, key, r):
        store[key] = store[key] + r if key in store else r

    def finish(self, chain, r):
        self.add(self.found, chain, r)

    def arrive(self, m, chain, r, t, turns, trail):
        """``r`` tonnes of rock, as material ``m``."""
        chain += (("material", m),)
        if not self.followed[m]:
            self.add(self.pending, (m, chain), r)
        elif trail + (m,) in turns:  # its own choice
            k = turns[trail + (m,)]
            self.step(k, chain, r, t, turns, trail + (m, k))
        else:
            self.mixed(m, chain, r, t, lambda q: (turns, trail + (m, None)))

    def mixed(self, m, chain, r, t, then):
        if self.keep[m, t] <= 0 and not any(self.share[q][t] > 0 for q in self.takers[m]):
            return self.finish(chain, r)
        for q in self.takers[m]:
            if self.share[q][t] > 0:
                self.step(self.p.process_of[q], chain, r * self.share[q][t], t, *then(q))

    def step(self, k, chain, r, t, turns, trail):
        node = ("process", int(k))
        chain = chain[:chain.index(node)] if node in chain else chain
        chain += (node,)
        makes = [o for o, rate in self.p.processes[k].outputs.items() if rate > 0 or o in self.tracked[k]]
        for sid in self.ends[k]:
            self.finish(chain + (("sink", sid),), r)
        for o in makes:
            self.arrive(o, chain, r, t, turns, trail)
        if not makes and not self.ends[k]:
            self.finish(chain, r)

    def _origins(self):
        """``(period, path, output or None, its blocks, tonnes)`` each."""
        p, rock, out = self.p, self.p.tonnes, []
        dust = DUST * 1e-3 * self.total
        for t in range(self.T):
            for route in range(self.sent.shape[1]):
                y, idle = self.sent[t, route] * rock, np.ones(len(rock), dtype=bool)
                for i, o in enumerate(p.outputs):
                    if o.destination == p.path_of[route]:
                        makes = o.tonnes > 0
                        idle &= ~makes
                        out.append((t, route, i, makes, float(y[makes].sum())))
                out.append((t, route, None, idle, float(y[idle].sum())))
        return [o for o in out if o[-1] > dust]

    def run(self):
        """``{journey: tonnes from each origin}``."""
        p, stock = self.p, {}
        self.total = max(float(self.sent.sum(axis=(0, 1)) @ p.tonnes), 1e-9)
        dust = DUST * 1e-3 * self.total
        self.origins = self._origins()
        for t in range(self.T):
            self.pending, stock = stock, {}
            for at, (when, route, i, _, tonnes) in enumerate(self.origins):
                if when != t:
                    continue
                r = np.zeros(len(self.origins))
                r[at] = tonnes
                e = int(p.path_of[route])
                chain = (("path", e),)
                if i is not None:
                    self.arrive(p.outputs[i].material, chain, r, t, self.route_turns[route], (("output", i),))
                else:
                    made = any(out.destination == e for out in p.outputs)
                    self.finish(chain + ((("nothing", None),) if made else ()), r)
            for _ in range(ROUNDS):
                now, self.pending = self.pending, {}
                for (m, chain), r in now.items():
                    if r.sum() <= dust:
                        continue
                    if self.keep[m, t] > 0:
                        self.add(stock, (m, chain), r * self.keep[m, t])
                    self.mixed(m, chain, r, t, lambda q: (self.process_turns[q], ()))
                if not self.pending:
                    break
            for (m, chain), r in self.pending.items():
                self.finish(chain, r)
        for (m, chain), r in stock.items():
            self.finish(chain + (("left", m),), r)
        return self.found

    def blocks(self, r):
        """The tonnes of each block's rock in ``r``."""
        out = np.zeros(len(self.p.tonnes))
        for (t, route, _, which, tonnes), amount in zip(self.origins, r):
            if amount > 0:
                out += self.sent[t, route] * self.p.tonnes * which * (amount / tonnes)
        return out


def journeys(problem, lp, z, u, names, top=5):
    """The ``top`` journeys with the most rock: ``dict(total, shown, more,
    shared)``, with the rock dug in all, how many journeys there are besides,
    and whether some rock is counted on several. Each of ``shown`` has its
    ``tonnes``, the solver's paths it starts with (``routes``, most rock
    first) and its ``steps``, ``(kind, name)`` each. ``names``:
    ``{"destinations" or "sinks": {id: name}}``.

    Of each dug block, in order: ``most``, which of ``shown`` takes most of
    its rock (the one with more rock of two that take the same; ``top`` for
    one not shown), and ``takes``, the ones with over 1% of it, as bits."""
    tracer = _Tracer(problem, lp, z, u)
    total = float(tracer.sent.sum(axis=(0, 1)) @ problem.tonnes)
    ids = list(problem.index["destinations"])
    paths = [names["destinations"][i] for i in ids]

    def label(node):
        kind, at = node
        if kind == "path":
            return kind, paths[at]
        if kind == "material":
            return ("stockpile" if problem.materials[at].capacity > 0 else kind), problem.materials[at].name
        if kind == "process":
            return kind, problem.processes[at].name
        return kind, names["sinks"][at] if kind == "sink" else ""

    found = sorted(((float(r.sum()), chain, r) for chain, r in tracer.run().items()), key=lambda x: -x[0])
    found = [f for f in found if f[0] > DUST * max(total, 1e-9)]
    # (journeys, dug blocks): what each takes of a block's rock.
    dug = np.flatnonzero(lp.dug_by(z)[-1] > 1e-3)
    parts = np.array([tracer.blocks(r)[dug] for _, _, r in found[:top]]).reshape(len(found[:top]), len(dug))
    other = np.zeros(len(dug))
    for _, _, r in found[top:]:
        other = np.maximum(other, tracer.blocks(r)[dug])
    most = np.full(len(dug), top)
    takes = np.zeros(len(dug), dtype=int)
    rock = tracer.sent.sum(axis=(0, 1))[dug] * problem.tonnes[dug]
    if len(parts):
        best = parts.max(axis=0)
        first = (parts >= best * (1 - 1e-6)).argmax(axis=0)
        most = np.where((best > 0) & (best >= other * (1 - 1e-6)), first, top)
        takes = ((parts > 0.01 * rock) * (1 << np.arange(len(parts)))[:, None]).sum(axis=0)

    def routes(r):
        by = {}
        for (_, route, *_), amount in zip(tracer.origins, r):
            if amount > 0:
                by[route] = by.get(route, 0.0) + amount
        return sorted(by, key=lambda e: -by[e])

    return dict(
        total=round(total, 3), more=max(len(found) - top, 0),
        shared=bool(sum(f[0] for f in found) > total * (1 + 1e-3)),
        most=most.tolist(), takes=takes.tolist(),
        shown=[dict(tonnes=round(r, 3), routes=routes(by), steps=[label(n) for n in chain])
               for r, chain, by in found[:top]])
