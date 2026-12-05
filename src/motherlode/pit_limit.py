# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Which blocks could ever be worth digging: the ultimate pit, for a problem
with a transportation network.

Give each block the most it could ever earn: its best path, with everything
it makes sold the best way there is, no capacity limits, and no waiting. The
ultimate pit is the set of blocks that earns the most in total, where a block
comes with everything that has to be dug before it. Real plans earn less, as
capacity is limited and money comes later, so the rest is never worth digging.

Why leaving out the other blocks loses nothing. Take any plan (an LP's or a
real schedule) and stop digging outside the pit ``P``. Every step takes one
material, so each block's share of every flow can be taken out of the plan,
and what is left still balances. At any time, the blocks dug so far and ``P``
together can be dug without anything else, so the part outside ``P`` adds up
to at most 0 (or it would be in ``P``). Discounting never grows, so the
discounted sum is at most 0 too. What is left uses less of everything.

Using less can break a limit, though: a minimum, a grade target, or a ratio
written as a limit with negative use. A block that could help with one of
those, at any price, always stays, with everything above it. The argument
then holds as before, since no block that is left out helped.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class PitLimit:
    """``keep`` (blocks,): which blocks to plan with. ``needed``: how many of
    them stay only for a minimum, a target or a ratio. ``why``: why nothing
    was left out, or ``None``."""

    keep: np.ndarray
    needed: int = 0
    why: str = None


def best_prices(network, rounds=1000):
    """``(prices, settled)``: the most a tonne of each material can earn with
    no capacity limits, and whether the sums settled (they don't if material
    can go round a loop and earn each time)."""
    M = len(network.materials)
    price = np.zeros(M)
    for _ in range(rounds):
        new = np.full(M, -np.inf)
        for q in network.processes:
            new[q.input] = max(new[q.input], q.value + sum(r * price[o] for o, r in q.outputs.items()))
        for m, material in enumerate(network.materials):
            if material.capacity > 0 or not np.isfinite(new[m]):  # it can be left lying, or is never made
                new[m] = max(new[m], 0.0)
        new = np.clip(new, -1e12, 1e12)
        change, price = np.abs(new - price).max(initial=0.0), new
        if change <= 1e-12 * max(np.abs(price).max(initial=0.0), 1.0):
            return price, bool((np.abs(price) < 1e12).all())  # not just stopped by the clip
    return price, False


def best_values(profit, network, prices):
    """The most each block can earn, (blocks,)."""
    value = np.array(profit, dtype=np.float64)
    for o in network.outputs:
        value[:, o.destination] += prices[o.material] * np.asarray(o.tonnes, dtype=np.float64)
    return value.max(axis=1)


def _limit_rows(uses, lower, upper, network):
    """Every limit that a plan has to stay under, as ``(what each path's
    blocks add {path: (blocks,)}, what each step adds {step: number}, the
    limit)``. The same row for another period is given once."""
    for r in range(len(upper)):
        flows = {p: float(q.use[r]) for p, q in enumerate(network.processes) if q.use is not None and q.use[r]}
        for sign, limits in ((1, upper[r]), (-1, lower[r])):
            limits = limits[np.isfinite(limits)]
            if len(limits):
                yield ({e: sign * u[r] for e, u in enumerate(uses)}, {p: sign * v for p, v in flows.items()},
                       limits.min() if sign > 0 else -limits.max())
    for blend in network.blends:
        for sign, bounds in ((1, blend.upper), (-1, blend.lower)):
            for bound in np.unique(bounds):
                if not np.isfinite(bound):
                    continue
                # One path's or step's parts can come in several pieces.
                blocks, flows = {}, {}
                for e, grade, tonnes in blend.blocks:
                    blocks[e] = blocks.get(e, 0.0) + sign * (np.asarray(grade) - bound) * np.asarray(tonnes)
                for p, grade, weight in blend.flows():
                    flows[p] = flows.get(p, 0.0) + sign * weight * (grade - bound)
                yield blocks, flows, 0.0


def helpful_blocks(num_blocks, uses, lower, upper, network):
    """The blocks that could make room under a limit, (blocks,): by being
    dug, or through what is made of them."""
    found = np.zeros(num_blocks, dtype=bool)
    steps = np.zeros(len(network.processes), dtype=bool)
    for blocks, flows, limit in _limit_rows(uses, lower, upper, network):
        most = max([np.max(v, initial=0.0) for v in blocks.values()] + list(flows.values()), default=0.0)
        if limit >= 0 and most <= 0:
            continue  # nothing can break it
        for v in blocks.values():
            found |= np.broadcast_to(v < 0, num_blocks)
        for p, v in flows.items():
            steps[p] |= v < 0
    # A material helps if a step that helps takes it, or what it becomes.
    helps = np.zeros(len(network.materials), dtype=bool)
    for _ in range(len(helps) + 1):
        for p, q in enumerate(network.processes):
            helps[q.input] |= steps[p] or any(r > 0 and helps[m] for m, r in q.outputs.items())
    for o in network.outputs:
        if helps[o.material]:
            found |= np.asarray(o.tonnes) > 0
    return found


def with_above(chosen, arcs):
    """The chosen blocks and all that must be dug before them, (blocks,)."""
    n, first = len(chosen), np.flatnonzero(chosen)
    if not len(first):
        return np.array(chosen)
    # One extra node that needs every chosen block.
    tails = np.r_[arcs[:, 0], np.full(len(first), n)]
    graph = sp.csr_matrix((np.ones(len(tails), dtype=np.int8), (tails, np.r_[arcs[:, 1], first])), shape=(n + 1, n + 1))
    out = np.zeros(n + 1, dtype=bool)
    out[sp.csgraph.breadth_first_order(graph, n, return_predecessors=False)] = True
    return out[:n]


def renumber(arcs, keep):
    """The precedences among the kept blocks, numbered as they are then."""
    number = np.full(len(keep), -1, dtype=np.int64)
    number[keep] = np.arange(np.count_nonzero(keep))
    return number[arcs[keep[arcs[:, 0]] & keep[arcs[:, 1]]]]


def find(profit, uses, lower, upper, discount, network, arcs, max_flow="auto"):
    """The ``PitLimit`` of a problem, in the terms of
    ``bz_network.build_network_lp``."""
    from motherlode import bz

    n = len(profit)
    everything = np.ones(n, dtype=bool)
    if not (np.diff(discount) <= 0).all():
        return PitLimit(everything, why="the discount rate is negative, so waiting can make a block worth more")
    if (any((np.asarray(o.tonnes) < 0).any() for o in network.outputs)
            or any(r < 0 for q in network.processes for r in q.outputs.values())):
        return PitLimit(everything, why="something is made in negative amounts")
    prices, settled = best_prices(network)
    if not settled:
        return PitLimit(everything, why="material can go round a loop and earn each time, so there is no most a block can earn")

    keep = with_above(helpful_blocks(n, uses, lower, upper, network), arcs)
    needed, rest = int(keep.sum()), ~keep
    if not rest.any():
        return PitLimit(everything, needed, "every block could help with a minimum, a grade target or a ratio, or is above one that could")
    # The ultimate pit of the other blocks, the needed ones being dug anyway.
    value = best_values(profit, network, prices)[rest]
    if (value > 0).any():
        # Blocks that only break even (air is worth 0) can go as well: a
        # speck off every block, 1e-12 of all the values in total.
        value -= 1e-12 * np.abs(value).sum() / len(value)
        solver = bz.max_flow_closure(max_flow, len(value), renumber(arcs, rest))
        keep[rest] = solver(value)[0]
        solver.close()
    if not keep.any():
        return PitLimit(everything, why="no block is worth digging")
    return PitLimit(keep, needed)
