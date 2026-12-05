# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Turn a BZ LP solution into a block extraction schedule: TopoSort.

The LP relaxation digs blocks fractionally. TopoSort (Chicoisne, Espinoza,
Goycoolea, Moreno and Rubio, *A new algorithm for the open-pit mine production
scheduling problem*, Operations Research 60(3), 2012) rounds it to a real
schedule, in which each block is dug in one period:

1. Give every block a priority from the LP: its expected dig period.
   Priorities are made monotone down each slope, so sorting by them (shallower
   blocks first on ties) puts every block after the blocks it needs.
2. Walk the blocks in that order and put each in the earliest period that is
   no earlier than its predecessors' and still has room in every resource. A
   block that fits nowhere stays in the ground, and so does everything below
   it.

The order of that walk is also an extraction order within each period. MineLib's
best published schedules were made this way from the BZ LP. Trying several
tie-breaks, with and without bumping, and keeping the best is cheap and
usually helps.

For PCPSP each block's destination split is a decision too. During the walk a
block is charged its LP destination mix (of that period's phase, if plants open
over time: ``destination_mix``); once every block has a period, one
small LP per period re-optimises the splits (the LP mix is feasible for it, so
this only improves the value).

Everything works on plain arrays, so it doesn't depend on how the LP was
solved:

- ``X``: ``(T, nB)`` fraction of each block dug by the end of each period;
- ``sent``: ``(T, E, nB)`` fraction sent to each destination in each period;
- ``profit``: ``(nB, E)`` undiscounted profit per destination;
- ``uses``: one ``(R, nB)`` resource-use array per destination;
- ``lower``, ``upper``: ``(R, T)`` limits (infinite where absent);
- ``discount``: ``(T,)`` discount factors; ``block_arcs``: ``(b, a)`` = b needs a;
- ``z``: block elevations (predecessors are always higher).
"""

import functools
import itertools
import os
import pickle
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from motherlode import bz, paths


@dataclass
class Schedule:
    """A block schedule. ``period[b]`` is the period block ``b`` is dug in
    (-1: never), ``rank[b]`` its position in the extraction order (-1: never),
    and ``split[b, e]`` the fraction of it sent to destination ``e``."""

    period: np.ndarray
    rank: np.ndarray
    split: np.ndarray
    value: float = 0.0
    name: str = ""

    def dig_time(self):
        """Each dug block's time in the extraction order, in periods: block
        number ``k`` of the ``n`` dug in period ``t`` gets ``t + k / n``."""
        time = np.full(len(self.period), -1.0)
        for t in np.unique(self.period[self.period >= 0]):
            members = np.flatnonzero(self.period == t)
            members = members[np.argsort(self.rank[members])]
            time[members] = t + np.arange(len(members)) / len(members)
        return time


def _sorted_arcs(block_arcs, z):
    """The arcs sorted by the elevation of the needing block, highest first
    (int32 when the block indices fit), and the cuts between elevations:
    ``np.split(arcs, cuts)`` is ``_levels``, as views of one array."""
    if len(block_arcs) and not (z[block_arcs[:, 1]] > z[block_arcs[:, 0]]).all():
        raise ValueError("TopoSort assumes every predecessor lies above its block")
    order = np.argsort(-z[block_arcs[:, 0]], kind="stable")
    small = len(z) < np.iinfo(np.int32).max
    arcs = (block_arcs.astype(np.int32) if small else block_arcs)[order]
    del order
    cuts = np.flatnonzero(np.diff(z[arcs[:, 0]])) + 1
    return arcs, cuts


def _levels(block_arcs, z):
    """Arcs grouped by the elevation of the needing block, highest first."""
    return np.split(*_sorted_arcs(block_arcs, z))


def _arc_graph(arcs, nB):
    """Predecessor and successor lists as CSR matrices: row ``b`` of
    ``preds`` lists the blocks ``b`` needs, row ``a`` of ``succs`` the blocks
    that need ``a``."""
    preds = sp.csr_matrix((np.ones(len(arcs), dtype=np.int8), (arcs[:, 0], arcs[:, 1])), shape=(nB, nB))
    return preds, preds.T.tocsr()


class _SpillPickler(pickle.Pickler):
    """Pickles every large array as its own ``.npy`` file in ``directory``
    (each array once, however often it appears), so the pickle itself stays
    small. ``load_job`` maps the files back read-only, and worker processes
    that load the same job share one copy of them in the page cache."""

    def __init__(self, file, directory, min_bytes=1 << 20):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.directory, self.min_bytes, self.saved = directory, min_bytes, {}

    def persistent_id(self, obj):
        if type(obj) is not np.ndarray or obj.dtype.hasobject or obj.nbytes < self.min_bytes:
            return None
        if id(obj) not in self.saved:
            path = os.path.join(self.directory, f"{len(self.saved)}.npy")
            np.save(path, obj)
            self.saved[id(obj)] = (path, obj)  # holding obj keeps its id unique
        return self.saved[id(obj)][0]


class _MappedUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        return np.load(pid, mmap_mode="r")


def load_job(path):
    """A job written by ``best_schedule`` for ``topo_worker.py``, with its
    large arrays memory-mapped read-only."""
    with open(path, "rb") as f:
        return _MappedUnpickler(f).load()


def _available_memory():
    """Bytes of memory available to new processes (Linux's MemAvailable)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _worker_memory(nB, n_arcs, E, R):
    """A cautious estimate of one ``topo_worker.py``'s own peak memory, in
    bytes, not counting the shared mapped arrays (about 1.5 times what was
    measured on mclaughlin: 0.58 GB for 2.1M blocks and 73M arcs)."""
    return 200e6 + 5.0 * n_arcs + (100 + 64 * E * R) * nB


def monotone(priority, levels):
    """``priority`` raised so no block comes before a block it needs:
    ``p[b] >= p[a]`` for every predecessor ``a``. Levels are processed from
    the surface down, so each predecessor is final when it is read."""
    p = np.array(priority, dtype=np.float64)
    for arcs in levels:
        np.maximum.at(p, arcs[:, 0], p[arcs[:, 1]])
    return p


@functools.cache
def _cone_sums_kernel():
    """The device part of ``successor_value``, compiled once per shape:
    ``(j0, targets, needers, vs, n) -> (n, k)`` cone sums over the columns
    ``j0 .. j0 + 32 * words`` (``vs[s, w]`` is the value of column
    ``j0 + 32 w + s``)."""
    import jax
    import jax.numpy as jnp

    @functools.partial(jax.jit, static_argnames="n")
    def chunk_sums(j0, targets, needers, vs, n):
        words, k = vs.shape[1], vs.shape[2]
        columns = 32 * words
        # Every block's set starts as itself if it is one of this chunk's
        # columns (bit j of a row is column j0 + j). Row n stays empty and
        # row n + 1 takes the padded updates.
        cols = j0 + jnp.arange(columns)
        own_row = jnp.where(cols < n, cols, n + 1)
        own_word = jnp.arange(columns) // 32
        own_bit = jnp.left_shift(jnp.uint32(1), (jnp.arange(columns) % 32).astype(jnp.uint32))
        bits = jnp.zeros((n + 2, words), jnp.uint32).at[own_row, own_word].set(own_bit)

        def sweep(bits, step):
            t, c = step
            union = jax.lax.reduce(bits[c], jnp.uint32(0), jax.lax.bitwise_or, (1,))
            return bits.at[t].set(bits[t] | union), None

        bits, _ = jax.lax.scan(sweep, bits, (targets, needers))
        # A block is not in its own downward cone.
        bits = bits.at[own_row, own_word].set(bits[own_row, own_word] & ~own_bit)[:n]

        def add(s, total):
            members_s = jnp.right_shift(bits, s.astype(jnp.uint32)) & 1
            return total + members_s.astype(vs.dtype) @ vs[s]

        return jax.lax.fori_loop(0, 32, add, jnp.zeros((n, k), vs.dtype))

    return chunk_sums


def _cone_sums_numpy(j0, targets, needers, vs, n):
    """``_cone_sums_kernel``'s sums, in NumPy."""
    words, k = vs.shape[1], vs.shape[2]
    cols = j0 + np.arange(32 * words)
    inside = cols < n
    own_row, own_word = cols[inside], (np.arange(32 * words) // 32)[inside]
    own_bit = np.left_shift(np.uint32(1), (np.arange(32 * words) % 32).astype(np.uint32))[inside]
    bits = np.zeros((n + 1, words), np.uint32)  # row n stays empty
    np.bitwise_or.at(bits, (own_row, own_word), own_bit)
    for t, c in zip(targets, needers):
        real = t < n  # the others are padding
        t = t[real]
        bits[t] |= np.bitwise_or.reduce(bits[c[real]], axis=1)
    np.bitwise_and.at(bits, (own_row, own_word), ~own_bit)
    total = np.zeros((n, k), vs.dtype)
    for s in range(32):
        total += ((bits[:n] >> np.uint32(s)) & 1).astype(vs.dtype) @ vs[s]
    return total


def successor_value(block_arcs, z, value, members, memory=1 << 30, width=64):
    """For each block in ``members``, the total ``value`` of the members that
    need it, directly or not (its downward cone, itself excluded); 0 for
    blocks outside ``members``. ``value`` may be ``(nB,)`` or ``(nB, k)`` for
    several sums from one sweep; negative values count as 0.

    ``members`` must be closed upward (every predecessor of a member is a
    member), so every path between members stays inside them. The cones
    overlap, so they are computed exactly as bitsets: sweeping from the
    deepest level up, a block's set is itself plus the union of the sets of
    the blocks that need it. This runs in JAX on the GPU if there is one it can
    use, and in NumPy if not.
    The columns (the blocks counted) are processed in chunks, as many as fit
    in about ``memory`` bytes of device memory at a time.

    Each step of the sweep updates a batch of blocks on one level at once:
    row ``i`` lists up to ``width`` blocks that need block ``i``, and a block
    needed by more has its list split over several rows, in later steps."""
    idx = np.flatnonzero(members)
    n, nB = len(idx), len(z)
    value = np.asarray(value, dtype=np.float64)
    single = value.ndim == 1
    v = np.maximum(value.reshape(nB, -1)[idx], 0.0)  # (n, k)
    k = v.shape[1]
    out = np.zeros((nB, k))
    if n == 0:
        return out[:, 0] if single else out
    pos = np.full(nB, -1, dtype=np.int64)
    pos[idx] = np.arange(n)
    inside = members[block_arcs[:, 0]] & members[block_arcs[:, 1]]
    needer, needed = pos[block_arcs[inside, 0]], pos[block_arcs[inside, 1]]
    del inside
    level = np.unique(z[idx], return_inverse=True)[1]  # 0 = deepest

    # Rows: (needed block, piece), each with up to `width` needers, sorted by
    # the needed block's level (deepest first: a needing block is always
    # deeper, so its set is complete when read), then piece.
    order = np.argsort(needed, kind="stable")
    needer, needed = needer[order], needed[order]
    del order
    degree = np.bincount(needed, minlength=n)
    width = int(max(1, min(width, degree.max(initial=1))))
    first = np.r_[0, np.cumsum(degree)[:-1]]
    rank = np.arange(len(needed)) - first[needed]
    piece, slot = rank // width, rank % width
    pieces = -(-degree // width)  # rows per needed block
    row_block = np.repeat(np.arange(n), pieces)
    row_piece = np.arange(len(row_block)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    row_of_arc = (np.cumsum(pieces) - pieces)[needed] + piece
    del rank, piece

    # Group the rows into steps of at most `batch` rows from one (level,
    # piece), padded: a padded row updates a spare row of the bitsets from
    # needers that are all an empty row.
    words_total = -(-n // 32)
    words = int(max(1, min(words_total, memory // (12 * (n + 2)))))  # bits + float sums
    batch = int(max(32, min(4096, (memory // 4) // (4 * width * words))))
    order = np.lexsort((row_piece, level[row_block]))
    key = (level[row_block] * (row_piece.max(initial=0) + 1) + row_piece)[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    sizes = np.diff(np.r_[starts, len(key)])
    steps_of = -(-sizes // batch)
    offset = np.arange(len(key)) - np.repeat(starts, sizes)
    step = np.repeat(np.cumsum(steps_of) - steps_of, sizes) + offset // batch
    lane = offset % batch
    num_steps = int(steps_of.sum())
    targets = np.full((num_steps, batch), n + 1, dtype=np.int32)
    targets[step, lane] = row_block[order]
    where = np.empty(len(order), dtype=np.int64)  # row -> flat (step, lane)
    where[order] = step * batch + lane
    needers = np.full((num_steps * batch, width), n, dtype=np.int32)
    needers[where[row_of_arc], slot] = needer
    needers = needers.reshape(num_steps, batch, width)
    del needer, needed, slot, row_of_arc, where, order, key

    columns = 32 * words
    if bz.jax_gpu() is None:
        chunk_sums, dtype = _cone_sums_numpy, np.float64
    else:
        import jax
        import jax.numpy as jnp

        chunk_sums = _cone_sums_kernel()
        dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        targets, needers = jax.device_put(targets), jax.device_put(needers)
    total = np.zeros((n, k))
    for j0 in range(0, n, columns):
        vj = np.zeros((columns, k))
        vj[: min(columns, n - j0)] = v[j0 : j0 + columns]
        vs = vj.reshape(words, 32, k).transpose(1, 0, 2)  # vs[s, w] = column 32 w + s
        total += np.asarray(chunk_sums(np.int32(j0), targets, needers, np.asarray(vs, dtype), n=n))
    out[idx] = total
    return out[:, 0] if single else out


def monotone_up(score, levels):
    """``score`` raised so every block scores at least as much as every block
    that needs it: ``s[a] >= s[b]`` when ``b`` needs ``a``. Levels are
    processed from the deepest up, so each needing block is final when read.
    Sorting by the result, highest first, then respects the slopes."""
    s = np.array(score, dtype=np.float64)
    for arcs in reversed(levels):
        np.maximum.at(s, arcs[:, 1], s[arcs[:, 0]])
    return s


def check_schedule(period, split, profit, uses, lower, upper, discount, block_arcs, rtol=1e-8):
    """Check a schedule independently of how it was made. Returns its value,
    the number of precedence violations and the worst resource violation
    (relative to the limit)."""
    T, (nB, E) = len(discount), profit.shape
    b, a = block_arcs[:, 0], block_arcs[:, 1]
    dug = period >= 0
    bad_precedence = int((dug[b] & (~dug[a] | (period[a] > period[b]))).sum())
    R = uses[0].shape[0]
    used = np.zeros((R, T))
    for e in range(E):
        weight = np.where(dug, split[:, e], 0.0)
        for r in range(R):
            np.add.at(used[r], period[dug], (weight * uses[e][r])[dug])
    over = np.where(np.isfinite(upper), used - upper, -np.inf)
    under = np.where(np.isfinite(lower), lower - used, -np.inf)
    scale = np.maximum(np.abs(np.where(np.isfinite(upper), upper, 0)), 1.0)
    worst = max(0.0, float(np.max(np.maximum(over, under) / scale)))
    value = float(sum((profit[dug, e] * split[dug, e] * discount[period[dug]]).sum() for e in range(E)))
    return dict(value=value, precedence_violations=bad_precedence, resource_violation=worst,
                feasible=bad_precedence == 0 and worst <= rtol, used=used)


def toposort(order, q, upper, block_arcs_csr, T, rtol=1e-9, value=None, discount=None,
             score=None, bump=False, dest_use=None, dest_value=None, phase=None, release=None):
    """The greedy pass: each block in ``order`` goes to the earliest period at
    or after its predecessors' with room for its resource use ``q[:, b]`` (the
    LP's destination mix). With ``phase`` (see ``destination_mix``) the mix
    depends on the period: ``q[phase[t], :, b]``, worth ``value[phase[t],
    b]``. With ``release``, no block goes before its ``release[b]`` (a block's
    must be no earlier than its predecessors'). Returns ``(period, rank, choice)``, where ``choice[b]`` is -1 if the
    block went at its mix, or the destination it was sent to whole.

    Options (each needs ``value``, the undiscounted value at the mix, and
    ``discount``):

    - ``dest_use`` ``(E, R, nB)`` and ``dest_value`` ``(E, nB)`` (PCPSP): when
      the mix doesn't fit in the earliest allowed period, the block may go
      whole to any destination with room, then or in a later period before
      the mix fits (a full mill can push ore to a stockpile or leach pad), if
      that is worth more, discounted, than waiting for room for the mix.
    - ``bump`` with ``score``: when a block still doesn't fit, blocks already
      placed in that period that nothing placed depends on, and that score
      lower (value per tonne unlocked), can be evicted to make room. They are
      re-placed in the earliest later period with room (or left in the
      ground). A bump is kept only if it raises the discounted value of the
      blocks involved, against placing the new block in its next feasible
      period instead; otherwise it is undone. Evicted blocks are never bumped
      again, so this stays one pass. Each period keeps a heap of its
      evictable blocks (lazily cleaned), so a bump only looks at a few
      candidates.
    """
    import heapq

    if phase is None:
        q = q[None]
        value = None if value is None else value[None]
        phase = np.zeros(T, dtype=np.int64)
    phase = [int(k) for k in phase] + [0]  # phase[T]: never
    K, R, nB = q.shape
    indptr, indices = block_arcs_csr.indptr, block_arcs_csr.indices
    period = np.full(nB, -1, dtype=np.int64)
    rank = np.full(nB, -1, dtype=np.int64)
    choice = np.full(nB, -1, dtype=np.int64)
    cap = [[float(upper[r, t]) * (1 + rtol) + rtol for r in range(R)] for t in range(T)]
    used = [[0.0] * R for _ in range(T)]
    bump = bool(bump) and score is not None and value is not None and discount is not None
    dynamic = dest_use is not None and value is not None and discount is not None
    if value is not None:
        value = value.tolist()
        discount = [float(d) for d in discount] + [0.0]  # discount[T] = never
    if bump:
        score = score.tolist()
        dependents = [0] * nB  # placed blocks that directly need each block
        leaves = [[] for _ in range(T)]  # heaps of (score, block): placed, nothing placed needs it
        moved = bytearray(nB)  # evicted once already
    if dynamic:
        E = dest_use.shape[0]
        dest_value = np.asarray(dest_value)
    qcur = [None] * nB  # resource use of each placed block
    qmix = [None] * nB  # its use at its mix in each phase, or the same whole use in all
    k = 0

    def fits(t, qb):
        u, c = used[t], cap[t]
        return all(u[r] + qb[r] <= c[r] for r in range(R))

    def first_fit(t, qk):
        while t < T and not fits(t, qk[phase[t]]):
            t += 1
        return t

    def place(b, t, qk, how=-1):
        nonlocal k
        period[b] = t
        rank[b] = k
        choice[b] = how
        qb = qk[phase[t]]
        qcur[b], qmix[b] = qb, qk
        k += 1
        u = used[t]
        for r in range(R):
            u[r] += qb[r]
        if bump:
            for a in indices[indptr[b] : indptr[b + 1]].tolist():
                dependents[a] += 1
            heapq.heappush(leaves[t], (score[b], b))

    def remove(b):
        t = period[b]
        u, qb = used[t], qcur[b]
        for r in range(R):
            u[r] -= qb[r]
        period[b] = -1
        for a in indices[indptr[b] : indptr[b + 1]].tolist():
            dependents[a] -= 1
            if dependents[a] == 0:
                heapq.heappush(leaves[period[a]], (score[a], a))

    def worth(b, t):
        return value[phase[t]][b] * discount[t]

    def try_bump(b, t, qk):
        """Make room for ``b`` in period ``t`` by evicting cheaper leaves;
        keep it only if it pays. Returns True if ``b`` was placed."""
        qb = qk[phase[t]]
        baseline = worth(b, first_fit(t + 1, qk))
        heap, popped, evicted = leaves[t], [], []
        u, c = used[t], cap[t]
        over = [r for r in range(R) if u[r] + qb[r] > c[r]]
        freed = [0.0] * R
        while heap and any(u[r] - freed[r] + qb[r] > c[r] for r in over):
            s_e, e = heapq.heappop(heap)
            if period[e] != t or dependents[e] or e == b:
                continue  # stale entry: moved, or no longer a leaf
            popped.append((s_e, e))
            if s_e >= score[b]:
                break  # the heap is ordered: every other leaf scores higher
            if moved[e]:
                continue
            if not any(qcur[e][r] > 0 for r in over):
                continue  # doesn't free what's short
            evicted.append(e)
            for r in range(R):
                freed[r] += qcur[e][r]
        if not evicted or any(u[r] - freed[r] + qb[r] > c[r] for r in range(R)):
            for item in popped:
                heapq.heappush(heap, item)
            return False
        # Tentatively evict, place b, and re-place the evicted blocks later.
        saved = {e: (period[e], qmix[e], choice[e]) for e in evicted}
        for e in evicted:
            remove(e)
        place(b, t, qk)
        gain = worth(b, t) - baseline
        replaced = {}
        for e in evicted:
            q_e = saved[e][1]
            t_e = first_fit(t + 1, q_e)
            replaced[e] = t_e
            gain += worth(e, t_e) - worth(e, t)
            if t_e < T:
                place(e, t_e, q_e, saved[e][2])
        if gain > 1e-9 * abs(baseline) + 1e-9:
            for e in evicted:
                moved[e] = 1
            for item in popped:
                if item[1] not in saved:
                    heapq.heappush(heap, item)
            return True
        # Undo: take b and the re-placed blocks out, put the evicted ones back.
        for e in evicted:
            if replaced[e] < T:
                remove(e)
        remove(b)
        for e in evicted:
            place(e, *saved[e])
        for item in popped:
            if item[1] not in saved:
                heapq.heappush(heap, item)
        return False

    qs = q[:, :, order].transpose(2, 0, 1).tolist()  # block, phase, resource
    for b, qk in zip(order.tolist(), qs):
        start, end = indptr[b], indptr[b + 1]
        t = 0
        if end > start:
            pp = period[indices[start:end]]
            if (pp < 0).any():
                continue
            t = int(pp.max())
        if release is not None:
            t = max(t, int(release[b]))
        if fits(t, qk[phase[t]]):
            place(b, t, qk)
            continue
        later = first_fit(t + 1, qk)
        if dynamic:
            # Send it whole somewhere with room, now or later, if that beats
            # waiting for the mix to fit.
            best_e, best_t, best_v = -1, later, worth(b, later)
            for e in range(E):
                v, q_e = float(dest_value[e, b]), None
                for t_e in range(t, later if v > 0 else t + 1):
                    if v * discount[t_e] <= best_v:
                        break
                    q_e = q_e or dest_use[e, :, b].tolist()
                    if fits(t_e, q_e):
                        best_e, best_t, best_v = e, t_e, v * discount[t_e]
                        break
            if best_e >= 0 and best_t == t:
                place(b, t, [dest_use[best_e, :, b].tolist()] * K, best_e)
                continue
        if bump and value[phase[t]][b] > 0 and try_bump(b, t, qk):
            continue
        if dynamic and best_e >= 0:
            place(b, best_t, [dest_use[best_e, :, b].tolist()] * K, best_e)
        elif later < T:
            place(b, later, qk)
    return period, rank, choice


def improve(period, split, profit, uses, upper, discount, block_arcs, z, allowed, rtol=1e-9, max_rounds=4,
            graph=None):
    """Post-passes that never lower a feasible schedule's value, repeated
    until nothing changes:

    - prune: remove dug blocks that are unprofitable at every destination and
      that nothing dug depends on (often waste dug late for nothing);
    - push waste later: each negative-value block moves to the latest period
      with room that is no later than any dug block needing it. TopoSort puts
      every block in the earliest period with room, which is right for ore but
      strips waste years before the ore under it is needed (on zuck_small,
      240 Mt in the first four periods against 118 Mt in MineLib's best
      schedule); a cost paid later is discounted more. Blocks are processed
      from the bottom up, so the blocks needing one have already moved;
    - pull forward: periods in order, each positive-value block moves to the
      earliest earlier period with room, after its predecessors;
    - fill: top up each period with profitable undug blocks (from
      ``allowed``) whose predecessors are all dug by then, best value per
      tonne first, each to the most valuable destination with room.

    ``graph`` is ``_arc_graph(block_arcs, nB)``, built here if not given
    (pass it when calling repeatedly on a large instance).

    Returns the new ``(period, split)``."""
    period, split = period.copy(), split.copy()
    T, (nB, E) = len(discount), profit.shape
    R = uses[0].shape[0]
    dest_use = np.stack(uses)  # (E, R, nB)
    Q = np.einsum("erb,be->rb", dest_use, split)  # use of each block under its split
    cap = np.where(np.isfinite(upper), upper * (1 + rtol) + rtol, np.inf)  # (R, T)
    used = np.zeros((R, T))
    dug = period >= 0
    for r in range(R):
        np.add.at(used[r], period[dug], Q[r, dug])
    b_arc, a_arc = block_arcs[:, 0], block_arcs[:, 1]
    preds, succs = graph if graph is not None else _arc_graph(block_arcs, nB)
    p_ptr, p_idx = preds.indptr, preds.indices
    s_ptr, s_idx = succs.indptr, succs.indices  # row a: the blocks that need a
    best_value = profit.max(axis=1)
    per_period = np.nanmean(np.where(np.isfinite(upper), np.abs(upper), np.nan), axis=1)
    weight = np.where(np.isfinite(per_period) & (per_period > 0), 1.0 / np.where(per_period > 0, per_period, 1), 0.0)
    order_e = np.argsort(-profit, axis=1)  # destinations by profit, best first
    # Only arcs out of allowed, profitable blocks matter for filling.
    fill_arcs = (allowed & (best_value > 0))[b_arc]
    fb, fa = b_arc[fill_arcs], a_arc[fill_arcs]

    for _ in range(max_rounds):
        changed = False

        # Prune.
        dug = period >= 0
        both = dug[b_arc] & dug[a_arc]
        dep = np.bincount(a_arc[both], minlength=nB)
        stack = np.flatnonzero(dug & (dep == 0) & (best_value < 0)).tolist()
        while stack:
            x = stack.pop()
            if period[x] < 0 or dep[x] or best_value[x] >= 0:
                continue
            used[:, period[x]] -= Q[:, x]
            period[x] = -1
            changed = True
            for a in p_idx[p_ptr[x] : p_ptr[x + 1]]:
                if period[a] >= 0:
                    dep[a] -= 1
                    if dep[a] == 0 and best_value[a] < 0:
                        stack.append(int(a))

        # Push waste later.
        value = (profit * split).sum(axis=1)
        waste = np.flatnonzero((period >= 0) & (value < 0))
        for b in waste[np.lexsort((-period[waste], z[waste]))]:  # deepest first
            t = period[b]
            sp_ = period[s_idx[s_ptr[b] : s_ptr[b + 1]]]
            sp_ = sp_[sp_ >= 0]
            t_max = int(sp_.min()) if len(sp_) else T - 1
            for t2 in range(t_max, t, -1):
                if np.all(used[:, t2] + Q[:, b] <= cap[:, t2]):
                    used[:, t] -= Q[:, b]
                    used[:, t2] += Q[:, b]
                    period[b] = t2
                    changed = True
                    break

        # Pull forward.
        dug = np.flatnonzero(period >= 0)
        for b in dug[np.lexsort((-z[dug], period[dug]))]:
            t = period[b]
            if t == 0 or value[b] <= 0:
                continue
            pp = period[p_idx[p_ptr[b] : p_ptr[b + 1]]]
            t_min = int(pp.max()) if len(pp) else 0
            for t2 in range(t_min, t):
                if np.all(used[:, t2] + Q[:, b] <= cap[:, t2]):
                    used[:, t] -= Q[:, b]
                    used[:, t2] += Q[:, b]
                    period[b] = t2
                    changed = True
                    break

        # Fill.
        for t in range(T):
            while True:
                candidate = (period < 0) & allowed & (best_value > 0)
                sel = candidate[fb]
                blocked = np.zeros(nB, dtype=bool)
                pa = period[fa[sel]]
                np.logical_or.at(blocked, fb[sel], (pa < 0) | (pa > t))
                ready = np.flatnonzero(candidate & ~blocked)
                if not len(ready):
                    break
                load = (np.abs(dest_use[order_e[ready, 0], :, ready]) * weight[None, :]).sum(axis=1)
                ready = ready[np.argsort(-best_value[ready] / np.maximum(load, 1e-12))]
                added = 0
                for b in ready:
                    for e in order_e[b]:
                        if profit[b, e] <= 0:
                            break
                        q_e = dest_use[e, :, b]
                        if np.all(used[:, t] + q_e <= cap[:, t]):
                            period[b] = t
                            split[b] = 0.0
                            split[b, e] = 1.0
                            Q[:, b] = q_e
                            used[:, t] += q_e
                            added += 1
                            changed = True
                            break
                if not added:
                    break
        if not changed:
            break
    return period, split


def _ordering(spec, levels, rng=None):
    """The block order of one TopoSort variant, optionally with random noise
    on its priority and score (re-made monotone, so still slope-safe)."""
    priority, expected, z = spec["priority"], spec["expected"], spec["z"]
    tie = spec.get("tie")
    if rng is not None:
        priority = monotone(priority + rng.uniform(0.0, spec["noise"], len(priority)), levels)
    keys = [-z, expected]
    if tie is not None:
        score = spec[tie]
        if rng is not None:
            score = monotone_up(score * np.exp(rng.normal(0.0, 0.2, len(score))), levels)
        keys.append(-score)
    keys.append(priority)
    order = np.lexsort(tuple(keys))
    return order[spec["candidates"][order]]


def _run_variant(spec, shared, levels, rng=None):
    """One TopoSort pass (optionally randomised), then the post-passes.
    Returns ``(period, rank, split, value)``; the value uses the greedy
    destination splits (before the per-period re-split)."""
    order = _ordering(spec, levels, rng)
    T = len(shared["discount"])
    period, rank, choice = toposort(
        order, shared["q"], shared["upper"], shared["csr"], T,
        value=shared["mixed_value"], discount=shared["discount"], score=shared["density"],
        bump=spec["bump"], dest_use=shared["dest_use"], dest_value=shared["dest_value"], phase=shared["phase"],
        release=spec["release"],
    )
    split = shared["mixes"][shared["phase"][np.maximum(period, 0)], np.arange(len(period))]
    whole = choice >= 0
    split[whole] = 0.0
    split[whole, choice[whole]] = 1.0
    period, split = improve(
        period, split, shared["profit"], shared["uses"], shared["upper"], shared["discount"],
        shared["block_arcs"], spec["z"], shared["allowed"], graph=(shared["csr"], shared["succs"]),
    )
    rank = extraction_rank(period, spec["z"])  # the post-passes move blocks
    return period, rank, split, float(_block_values(period, split, shared["profit"], shared["discount"]).sum())


def random_restarts(specs, shared, levels, seeds):
    """Randomised TopoSort passes (``topo_worker.py`` runs a share of the
    seeds); returns the best ``(value, period, split, name)``."""
    best = None
    for seed in seeds:
        rng = np.random.default_rng(seed)
        spec = specs[seed % len(specs)]
        period, _, split, value = _run_variant(spec, shared, levels, rng)
        if best is None or value > best[0]:
            best = (value, period, split, spec["name"] + f", random seed {seed}")
    return best


def best_split(period, mix, profit, uses, lower, upper, discount):
    """Re-optimise each period's destination splits (PCPSP), one LP per
    period. ``mix`` is the current (feasible) split, kept for a period whose
    LP fails."""
    nB, E = profit.shape
    split = mix.copy()
    if E == 1:
        return split
    R = uses[0].shape[0]
    for t in np.unique(period[period >= 0]):
        members = np.flatnonzero(period == t)
        n = len(members)
        # Variables y[i, e] at index i * E + e.
        c = -(profit[members] * discount[t]).ravel()
        A_eq = sp.csr_matrix((np.ones(n * E), (np.repeat(np.arange(n), E), np.arange(n * E))), shape=(n, n * E))
        Q = np.stack([uses[e][:, members] for e in range(E)], axis=2).reshape(R, n * E)  # (R, n*E)
        rows, rhs = [], []
        for r in range(R):
            if np.isfinite(upper[r, t]):
                rows.append(Q[r])
                rhs.append(upper[r, t])
            if np.isfinite(lower[r, t]):
                rows.append(-Q[r])
                rhs.append(-lower[r, t])
        result = linprog(
            c, A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None,
            A_eq=A_eq, b_eq=np.ones(n), bounds=(0, 1), method="highs",
        )
        if result.status == 0:
            split[members] = np.clip(result.x.reshape(n, E), 0.0, 1.0)
    return split


def destination_mix(sent, profit, uses, upper, dust=1e-3):
    """Each block's destination mix in the LP, by phase.

    A destination is closed to a block in the periods when a resource it
    needs there has limit 0 (a plant not built yet). The periods with the
    same resources closed are a phase. A block's mix over the whole LP can
    only be used in a phase where all of it is open: it would leave a block
    that the LP sends to a plant half before and half after an expansion
    waiting for the expansion, with everything below it. So each phase has
    its own mix: the LP's in that phase's periods if it digs a fair share of
    the block then, else its mix over all periods with what is closed sent to
    the block's best open destination. Specks an LP solved to a tolerance
    sends to closed destinations (less than ``dust``) are dropped. A resource
    some blocks use negatively is a ratio, not a capacity, and closes nothing.

    Returns the mix over all periods ``(nB, E)`` (a block's best destination
    if barely dug), the mixes by phase ``(phases, nB, E)``, each period's
    phase ``(T,)``, and whether a block could go to a destination in any
    period ``(nB, E)``."""
    (nB, E), T = profit.shape, upper.shape[1]
    shuts = [r for r in np.flatnonzero((upper <= 0).any(axis=1)) if not any((u[r] < 0).any() for u in uses)]
    patterns, phase = np.unique(upper[shuts] <= 0, axis=1, return_inverse=True)  # one column per phase
    phase = np.ravel(phase)
    if not shuts:
        patterns, phase = np.zeros((0, 1), bool), np.zeros(T, dtype=np.int64)
    K = patterns.shape[1]
    closed = np.zeros((K, nB, E), bool)
    for k in range(K):
        for r in np.asarray(shuts, dtype=np.int64)[patterns[:, k]]:
            for e in range(E):
                closed[k, :, e] |= uses[e][r] > 0
    open_ever = ~closed.all(axis=0)

    def best_of(allowed):
        return np.eye(E)[np.where(allowed, profit, -np.inf).argmax(axis=1)]

    def clean(mix, shut):
        """``mix`` without what is ``shut``: specks dropped, the rest of it
        sent to the best open destination."""
        rows = np.flatnonzero((shut & (mix != 0)).any(axis=1))
        if not len(rows):
            return mix
        mix, part, off = mix.copy(), mix[rows].clip(min=0.0), shut[rows]
        kept = np.where(off, 0.0, part)
        lost = part.sum(axis=1) - kept.sum(axis=1)
        kept += np.where(lost > dust, lost, 0.0)[:, None] * best_of(~shut)[rows]
        share = kept.sum(axis=1, keepdims=True)
        new = np.where(share > dust, kept / np.maximum(share, 1e-12), best_of(~shut)[rows])
        mix[rows] = np.where(off.all(axis=1)[:, None], mix[rows], new)  # nothing open: it can't go
        return mix

    total = sent.sum(axis=0).T  # (nB, E)
    dug = total.sum(axis=1)
    mix = np.where(dug[:, None] > 1e-6, total / np.maximum(dug, 1e-12)[:, None], best_of(open_ever))
    mix = clean(mix, ~open_ever)
    if K == 1:
        return mix, mix[None], phase, open_ever
    mixes = np.empty((K, nB, E))
    for k in range(K):
        part = sent[phase == k].sum(axis=0).T
        amount = part.sum(axis=1)
        own = amount > 0.05 * np.maximum(dug, 1e-6)
        mixes[k] = clean(np.where(own[:, None], part / np.maximum(amount, 1e-12)[:, None], mix), closed[k])
    return mix, mixes, phase, open_ever


def best_schedule(X, sent, profit, uses, lower, upper, discount, block_arcs, z,
                  restarts=0, workers=None, spill_dir=None, log=print):
    """Run TopoSort with the expected-time priority, with three tie-breaks and
    with or without bumping (and, if a limit changes over time, with or
    without holding blocks back to their LP start), every pass followed by the post-passes of ``improve``; then ``restarts`` randomised
    passes of the best few variants, in parallel worker processes. Returns
    the most valuable schedule (with every variant's value in ``variants``),
    or ``None`` if no variant is feasible.

    The workers share the large arrays through files in a temporary folder
    inside ``spill_dir`` (default: the cache folder; avoid a RAM-backed
    one such as a tmpfs ``/tmp``). Their number is at most ``workers``
    (default: one per CPU) and as many as the available memory allows."""
    T, nB = X.shape
    E = profit.shape[1]
    arcs, cuts = _sorted_arcs(block_arcs, z)  # the slope arcs, top level first
    levels = np.split(arcs, cuts)
    csr, succs = _arc_graph(arcs, nB)

    # The LP's destination mix per block (its best destination if barely dug).
    mix, mixes, phase, open_ever = destination_mix(sent, profit, uses, upper)
    q = sum(uses[e] * mix[:, e][None, :] for e in range(E))  # (R, nB)

    expected = monotone((1.0 - X).sum(axis=0), levels)
    priorities = [("expected time", expected, X[-1] >= 0.5, 0.3)]

    # The value a block unlocks: the (positive, best-destination) value of
    # every candidate block below that needs it. A predecessor always unlocks
    # at least as much as its successors, so sorting by it, highest first,
    # still puts every block after the blocks it needs.
    #
    # Value per tonne unlocked: the block's own value plus the value below it,
    # over the "tonnage" of the same blocks, where a block's tonnage is its
    # share of a period's capacity, summed over the resources (so instances
    # whose only limit is the mill, like mclaughlin, count waste as free).
    # Ratios aren't monotone down the slopes, so each block takes the best
    # ratio of anything below it: a block on the way to a rich zone ranks
    # with the zone.
    start = perf_counter()
    members = X[-1] >= 0.5  # the candidates of the expected-time priority
    own_value = np.maximum(np.where(open_ever, profit, -np.inf).max(axis=1), 0.0)
    capacity = np.where(np.isfinite(upper), np.abs(upper), np.nan)
    per_period = np.nanmean(capacity, axis=1)  # (R,) typical capacity per resource
    load = np.zeros(nB)
    for r in range(q.shape[0]):
        if np.isfinite(per_period[r]) and per_period[r] > 0:
            load += np.abs(q[r]) / per_period[r]
    below = successor_value(block_arcs, z, np.stack([own_value, load], axis=1), members)
    unlocked = below[:, 0]
    density = monotone_up(
        np.where(members, (own_value + below[:, 0]) / np.maximum(load + below[:, 1], 1e-12), 0.0), levels
    )
    if log:
        log(f"  successor values and densities for {int(members.sum()):,} blocks [{perf_counter() - start:.1f}s]")

    shared = dict(
        q=np.stack([sum(uses[e] * m[:, e][None, :] for e in range(E)) for m in mixes]), phase=phase,
        upper=upper, csr=csr, succs=succs, discount=discount, mixed_value=(mixes * profit).sum(axis=2),
        density=density, mixes=mixes, profit=profit, uses=uses, block_arcs=arcs,
        dest_use=np.stack(uses) if E > 1 else None, dest_value=profit.T if E > 1 else None,
        allowed=X[-1] > 1e-6,
    )
    # Each priority with three tie-breaks (expected time; successor value;
    # value per tonne), each with and without bumping. The final tie-break,
    # higher blocks first, keeps every order consistent with the slopes.
    specs = []
    # If a limit changes over time (a plant opens), also with no block before
    # the LP starts on it. With mining to spare before the opening, digging
    # everything as early as it fits strips waste years too soon, and lower
    # ore takes the mill. (Blocks above one start no later, so this stays
    # consistent with the slopes.)
    releases = [("", None)]
    if (upper != upper[:, :1]).any():
        started = X >= 0.01
        releases.append((", LP start", np.where(started.any(axis=0), started.argmax(axis=0), 0)))
    for (name, priority, candidates, noise), (held, release) in itertools.product(priorities, releases):
        for tie, label in ((None, ""), ("unlocked", ", successor value"), ("density", ", value per tonne")):
            for bump in (False, True):
                specs.append(dict(
                    name=name + held + label + (", bumping" if bump else ""), priority=priority, expected=expected,
                    z=z, candidates=candidates, tie=tie, unlocked=unlocked, density=density, bump=bump,
                    noise=noise, release=release,
                ))

    results, best_schedule_ = [], None

    def consider(name, period, rank, split, seconds):
        nonlocal best_schedule_
        split = best_split(period, split, profit, uses, lower, upper, discount)
        check = check_schedule(period, split, profit, uses, lower, upper, discount, block_arcs)
        results.append(dict(name=name, value=check["value"], feasible=check["feasible"], seconds=seconds))
        if log:
            log(f"  {name:55s} value {check['value']:18,.0f}  blocks {int((period >= 0).sum()):8,}  "
                f"{'feasible' if check['feasible'] else 'INFEASIBLE'}  [{seconds:.1f}s]")
        if check["feasible"] and (best_schedule_ is None or check["value"] > best_schedule_.value):
            best_schedule_ = Schedule(period=period, rank=rank, split=split, value=check["value"], name=name)
        return check["value"]

    for spec in specs:
        start = perf_counter()
        period, rank, split, _ = _run_variant(spec, shared, levels)
        spec["value"] = consider(spec["name"], period, rank, split, perf_counter() - start)

    if restarts:
        # Randomised passes of the three best variants, in parallel. The job
        # is written once; its large arrays go to .npy files that every
        # worker maps read-only, so they are in memory once, not per worker.
        import subprocess
        import tempfile
        from concurrent.futures import ThreadPoolExecutor

        start = perf_counter()
        top = sorted(specs, key=lambda spec: -spec["value"])[:3]
        with tempfile.TemporaryDirectory(prefix="toposort-", dir=spill_dir or paths.cache()) as tmp:
            job = os.path.join(tmp, "job.pickle")
            with open(job, "wb") as f:
                _SpillPickler(f, tmp).dump(dict(specs=top, shared=shared, cuts=cuts))
            # Workers share the mapped files (counted once) and each needs
            # per_worker more; keep a fifth of the available memory spare.
            spilled = sum(os.path.getsize(os.path.join(tmp, name)) for name in os.listdir(tmp))
            per_worker = _worker_memory(nB, len(arcs), E, q.shape[0])
            fit = max(1, int((0.8 * _available_memory() - spilled) // per_worker))
            workers = min(workers or os.cpu_count(), restarts, fit)
            if log:
                log(f"  {restarts} random restarts on {workers} workers (memory for {fit} at "
                    f"~{per_worker / 2**30:.1f} GiB each, plus {spilled / 2**30:.1f} GiB shared)")
            seeds = np.array_split(np.arange(restarts), workers)

            def run(chunk):
                out = subprocess.run(paths.module_command("workers.topo_worker", job, *chunk), capture_output=True)
                if out.returncode:
                    raise RuntimeError(f"topo_worker.py failed ({out.returncode}):\n{out.stderr.decode()}")
                return pickle.loads(out.stdout)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                found = [r for r in pool.map(run, seeds) if r is not None]
        value, period, split, name = max(found, key=lambda r: r[0])
        consider(f"best of {restarts} random restarts ({name})", period, extraction_rank(period, z), split,
                 perf_counter() - start)

    if best_schedule_ is None:  # no variant was feasible
        return None
    best_schedule_.variants = results
    return best_schedule_


def extraction_rank(period, z):
    """An extraction order for a schedule: by period, then from the surface
    down. Predecessors always lie above, so this respects the slopes."""
    rank = np.full(len(period), -1, dtype=np.int64)
    dug = np.flatnonzero(period >= 0)
    order = dug[np.lexsort((-z[dug], period[dug]))]
    rank[order] = np.arange(len(order))
    return rank


def _window_problem(period, split, t0, t1, profit, uses, lower, upper, discount, block_arcs, rtol=1e-9):
    """The MIP that re-optimises periods ``t0..t1`` plus a spill period
    ``s = t1 + 1`` (or "never dug" when ``s == T``), with the current schedule
    as a feasible start. Free blocks are those currently dug in ``t0..s``
    (plus, when ``s == T``, undug blocks whose predecessors are all dug); each
    goes to a window period or to the spill. The rest stays fixed: nothing
    fixed earlier can need a free block, and nothing a free block needs is
    fixed later. Returns ``None`` if the window has no free blocks."""
    T, (nB, E) = len(discount), profit.shape
    R = uses[0].shape[0]
    s = t1 + 1
    never = s >= T
    if not never:
        free = (period >= t0) & (period <= s)
    else:
        # The undug blocks that could be added: those whose predecessors are
        # all dug (deeper ones can join in later passes).
        undug = period < 0
        blocked = np.zeros(nB, dtype=bool)
        np.logical_or.at(blocked, block_arcs[:, 0], undug[block_arcs[:, 1]])
        free = (period >= t0) | (undug & ~blocked)
    blocks = np.flatnonzero(free)
    n = len(blocks)
    if n == 0:
        return None
    K = t1 - t0 + 1
    P = K + (0 if never else 1)  # periods with destination variables
    periods = list(range(t0, t1 + 1)) + ([] if never else [s])
    pos = np.full(nB, -1)
    pos[blocks] = np.arange(n)

    # Variables: x[i, k] (k < K, binary, "dug by period t0 + k"), then
    # y[i, e, p] (p < P, continuous, "sent to e in window period p").
    nx, ny = n * K, n * E * P

    def xv(i, k):
        return i * K + k

    def yv(i, e, p):
        return nx + (i * E + e) * P + p

    i_all = np.arange(n)
    c = np.zeros(nx + ny)
    for p, t in enumerate(periods):
        for e in range(E):
            c[yv(i_all, e, p)] = -profit[blocks, e] * discount[t]

    rows, cols, vals, lo, hi = [], [], [], [], []
    row = 0

    def add_rows(cs, vs, l, h):
        """One row per line of the stacked (m, k) column / value arrays."""
        nonlocal row
        cs, vs = np.atleast_2d(cs), np.atleast_2d(vs)
        m = cs.shape[0]
        rows.append(np.repeat(np.arange(row, row + m), cs.shape[1]))
        cols.append(cs.ravel())
        vals.append(np.asarray(vs, dtype=np.float64).ravel())
        lo.extend([l] * m)
        hi.extend([h] * m)
        row += m

    # Splits: sum_e y[i, e, p] = x[i, p] - x[i, p - 1] (x[i, -1] = 0), and the
    # spill takes the rest: sum_e y[i, e, K] = 1 - x[i, K - 1].
    for p in range(P):
        ycols = np.stack([yv(i_all, e, p) for e in range(E)], axis=1)
        if p < K:
            xs = [xv(i_all, p)] + ([xv(i_all, p - 1)] if p > 0 else [])
            cs = np.concatenate([ycols, np.stack(xs, axis=1)], axis=1)
            vs = np.concatenate([np.ones((n, E)), -np.ones((n, 1)), np.ones((n, len(xs) - 1))], axis=1)
            add_rows(cs, vs, 0.0, 0.0)
        else:
            cs = np.concatenate([ycols, xv(i_all, K - 1)[:, None]], axis=1)
            add_rows(cs, np.ones((n, E + 1)), 1.0, 1.0)
    # Chain: x[i, k] <= x[i, k + 1].
    for k in range(K - 1):
        add_rows(np.stack([xv(i_all, k), xv(i_all, k + 1)], axis=1), np.tile([1.0, -1.0], (n, 1)), -np.inf, 0.0)
    # Slopes between free blocks: x[b, k] <= x[a, k].
    both = free[block_arcs[:, 0]] & free[block_arcs[:, 1]]
    fb, fa = pos[block_arcs[both, 0]], pos[block_arcs[both, 1]]
    if len(fb):
        for k in range(K):
            add_rows(np.stack([xv(fb, k), xv(fa, k)], axis=1), np.tile([1.0, -1.0], (len(fb), 1)), -np.inf, 0.0)
    # Resources in each window period (and the spill): all their use comes
    # from free blocks. The same small tolerance as the checker, so the
    # current schedule is a feasible start.
    for p, t in enumerate(periods):
        for r in range(R):
            if not (np.isfinite(upper[r, t]) or np.isfinite(lower[r, t])):
                continue
            cs = np.concatenate([yv(i_all, e, p) for e in range(E)])
            vs = np.concatenate([uses[e][r, blocks] for e in range(E)])
            keep = vs != 0
            add_rows(cs[keep][None, :], vs[keep][None, :],
                     lower[r, t] - rtol * abs(lower[r, t]), upper[r, t] + rtol * abs(upper[r, t]))

    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(row, nx + ny))

    # The current schedule as the starting solution.
    start = np.zeros(nx + ny)
    pb = period[blocks]
    for k in range(K):
        start[xv(i_all, k)] = ((pb >= 0) & (pb <= periods[k])).astype(np.float64)
    for p, t in enumerate(periods):
        sel = np.flatnonzero(pb == t)
        for e in range(E):
            start[yv(sel, e, p)] = split[blocks[sel], e]

    return dict(
        c=c, A=A, lo=np.array(lo), hi=np.array(hi), integrality=np.r_[np.ones(nx), np.zeros(ny)],
        start=start, blocks=blocks, K=K, P=P, E=E, periods=periods, never=never,
    )


def _decode(problem, solution, period, split):
    """The schedule with a window's free blocks set from its MIP solution."""
    blocks, K, P, E = problem["blocks"], problem["K"], problem["P"], problem["E"]
    n, nx = len(blocks), len(blocks) * K
    x = np.round(solution[:nx].reshape(n, K))
    y = np.clip(solution[nx:].reshape(n, E, P), 0.0, None)
    first = np.where(x.any(axis=1), x.argmax(axis=1), K)
    targets = np.array(problem["periods"] + ([-1] if problem["never"] else []))
    new_period, new_split = period.copy(), split.copy()
    new_period[blocks] = targets[first]
    share = y[np.arange(n), :, np.minimum(first, P - 1)]
    dug = new_period[blocks] >= 0
    total = share[dug].sum(axis=1, keepdims=True)
    new_split[blocks[dug]] = share[dug] / np.maximum(total, 1e-12)
    return new_period, new_split


def _block_values(period, split, profit, discount):
    """Each block's discounted value under the schedule (0 if never dug)."""
    dug = period >= 0
    value = np.zeros(len(period))
    value[dug] = (profit[dug] * split[dug]).sum(axis=1) * discount[period[dug]]
    return value


def _solve_all(problems, time_limit, gap, workers):
    """Solve the window MIPs in parallel, one worker process each
    (``mip_worker.py``, HiGHS on one thread)."""
    import pickle
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    keys = ("c", "A", "lo", "hi", "integrality", "start")

    def run(problem):
        data = {k: problem[k] for k in keys}
        data.update(time_limit=time_limit, gap=gap)
        try:
            out = subprocess.run(
                paths.module_command("workers.mip_worker"), input=pickle.dumps(data), capture_output=True,
                timeout=time_limit + 120, check=True,
            )
            return pickle.loads(out.stdout)
        except (subprocess.SubprocessError, pickle.UnpicklingError) as error:
            return dict(x=None, status=f"worker failed: {error}", gap=np.inf)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, problems))


def polish(schedule, profit, uses, lower, upper, discount, block_arcs, z, window=2,
           time_limit=30.0, gap=1e-3, workers=None, max_passes=3, total_time=600.0, log=print):
    """Sliding-window MIP improvement of a feasible schedule.

    Each window of ``window`` periods, plus the following period as a spill,
    is re-solved with HiGHS's MIP solver from the current schedule, the rest
    fixed. Windows ``window + 1`` periods apart share no periods and no
    blocks, so each pass runs in ``window + 1`` waves of windows solved in
    parallel (one process each), and their improvements combine. A window's
    result is kept only if it adds value, and every combined schedule must
    pass the checker. Passes repeat until one finds no improvement, or the
    time budget runs out."""
    import os

    T = len(discount)
    workers = workers or os.cpu_count()
    stride = window + 1
    period, split, value = schedule.period.copy(), schedule.split.copy(), schedule.value
    start = perf_counter()
    for sweep in range(max_passes):
        improved = False
        for offset in range(stride):
            if perf_counter() - start > total_time:
                break
            tick = perf_counter()
            windows, problems = [], []
            for t0 in range(offset, T, stride):
                t1 = min(t0 + window - 1, T - 1)
                problem = _window_problem(period, split, t0, t1, profit, uses, lower, upper, discount, block_arcs)
                if problem is not None:
                    windows.append((t0, t1))
                    problems.append(problem)
            if not problems:
                continue
            results = _solve_all(problems, time_limit, gap, workers)
            base = _block_values(period, split, profit, discount)
            new_period, new_split, gains = period.copy(), split.copy(), []
            for (t0, t1), problem, result in zip(windows, problems, results):
                if result["x"] is None:
                    continue
                p2, s2 = _decode(problem, result["x"], period, split)
                blocks = problem["blocks"]
                gain = _block_values(p2, s2, profit, discount)[blocks].sum() - base[blocks].sum()
                if gain > 1e-9 * abs(value) + 1e-6:
                    new_period[blocks], new_split[blocks] = p2[blocks], s2[blocks]
                    gains.append((t0, t1, gain))
            if not gains:
                continue
            check = check_schedule(new_period, new_split, profit, uses, lower, upper, discount, block_arcs)
            if check["feasible"] and check["value"] > value:
                if log:
                    where = ", ".join(f"{t0}-{t1}" for t0, t1, _ in gains)
                    log(f"  pass {sweep + 1}, wave {offset + 1}: periods {where}: {value:,.0f} -> "
                        f"{check['value']:,.0f} (+{(check['value'] - value) / abs(value):.2%})  "
                        f"[{perf_counter() - tick:.1f}s]")
                period, split, value = new_period, new_split, check["value"]
                improved = True
            elif log:
                log(f"  pass {sweep + 1}, wave {offset + 1}: combined schedule failed the check; skipped")
        if not improved or perf_counter() - start > total_time:
            break
    return Schedule(period=period, rank=extraction_rank(period, z), split=split, value=value,
                    name=schedule.name + " + window MIP")
