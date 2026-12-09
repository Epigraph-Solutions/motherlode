# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""The Bienstock–Zuckerberg (BZ) algorithm for open-pit mine scheduling LPs,
for any precedence graph and any per-period resource limits.

This is the machinery of ``examples/mine_planning_bz.py`` without the synthetic block
model, so it can run on real instances such as MineLib's (see
``examples/minelib_bz.py``). The scheduling LP uses the cumulative ("by") variables
``x[b, t] = 1`` if block ``b`` is dug by the end of period ``t``, stored at
index ``t * num_blocks + b``. Both of BZ's LPs, the max-flow pricing problem
and the master, are LPs. Pricing uses an exact max flow, OR-Tools' or
push-relabel on the GPU (see ``PeriodPricing``), and the master is solved with
HiGHS. With a graphics card, Jaddle (through JAX) races HiGHS on the master,
or cuPDLPx solves it alone (see ``solve_lp``). Jaddle and JAX are only imported for that, and for
``MaxClosure``: without them everything runs on the processor.
"""

import functools
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from motherlode import linear, paths


def has_jaddle():
    """Whether Jaddle (and so JAX) is installed."""
    from importlib.util import find_spec

    return find_spec("jaddle") is not None


def jax_gpu():
    """JAX's graphics card, or ``None`` if there is none it can use or Jaddle
    isn't installed."""
    if not has_jaddle():
        return None
    import jax

    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return None


def has_cupdlpx():
    """Whether cuPDLPx is installed."""
    from importlib.util import find_spec

    return find_spec("cupdlpx") is not None


def free_jaddle():
    """Drop Jaddle's and JAX's compiled solvers, if they were ever loaded."""
    import sys

    if "jaddle.jaddle_linear" in sys.modules:
        import jax

        sys.modules["jaddle.jaddle_linear"]._solve_programs.cache_clear()
        jax.clear_caches()


@contextmanager
def jaddle_profile(profile):
    """Run with Jaddle's precision profile set to ``profile`` (``None``: leave
    it). Jaddle reads ``JADDLE_JAX_PROFILE`` when it builds a solver, so a
    solver built (and first traced) inside this block keeps that precision
    whatever the global profile. Only narrowing makes sense: "float16" or
    "float32" under a float64 run, or "float16" under float32."""
    if profile is None:
        yield
        return
    old = os.environ.get("JADDLE_JAX_PROFILE")
    os.environ["JADDLE_JAX_PROFILE"] = profile
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("JADDLE_JAX_PROFILE", None)
        else:
            os.environ["JADDLE_JAX_PROFILE"] = old


class MaxClosure:
    """Maximum-weight closure, solved as the dual of Picard's max-flow LP.

    Picard's network has a source arc of capacity ``w`` into each node of
    weight ``w > 0``, a sink arc of capacity ``-w`` out of each node of weight
    ``w < 0``, and an infinite-capacity arc ``u -> v`` for each requirement
    "``u`` needs ``v``"; the maximum closure is the source side of a minimum
    cut. Jaddle's PDHG solves an LP and its dual together, so we hand it the
    max-flow LP's dual, the closure LP::

        maximise wᵀx  subject to  x_u - x_v <= 0  (dual: flow f_uv >= 0),  0 <= x <= 1

    The flows on the requirement arcs come back as its duals. Both forms give
    the same saddle-point problem, but this one solves 2-3x faster: the node
    values ``x`` are boxed in ``[0, 1]``, while in the max-flow form the node
    potentials are free and wander far outside that range before settling.

    ``x`` is only approximate, so several thresholds are tried, each candidate
    set is closed under the requirement arcs (so it is always a feasible
    closure), and the best is kept. The flows give a bound that holds however
    loosely the LP was solved: by weak duality, for any ``f >= 0``,
    ``max closure value <= sum_i max(0, w_i - (Pᵀf)_i)``, where ``P`` is the
    requirement-row matrix. So a low-precision solve (``profile="float16"``,
    tolerances about 1e-3) still gives a feasible closure and a sound bound,
    only a looser one.

    The LP's sparsity pattern depends only on the graph, so ``jl.make_solver``
    compiles one solver that is reused, warm-started, for every new set of
    weights. ``profile`` is the Jaddle precision profile it is built in (see
    ``jaddle_profile``); ``None`` uses the global one.
    """

    def __init__(self, n, arcs, profile=None, **solver_options):
        import jax
        import jax.numpy as jnp

        import jaddle.jaddle_linear as jl
        import jaddle.jaddle_optimisers as jo
        from jaddle.jaddle_basic_types import SaddleState

        arcs = np.asarray(arcs)
        m = len(arcs)
        self.n = n
        self._profile = profile
        # Requirement graph R[u, v] = 1 if u needs v, used to repair closures.
        self.R_T = sp.csr_matrix((np.ones(m), (arcs[:, 1], arcs[:, 0])), shape=(n, n))
        rows = np.r_[np.arange(m), np.arange(m)]
        self.P = sp.csc_matrix(
            (np.r_[np.ones(m), -np.ones(m)], (rows, np.r_[arcs[:, 0], arcs[:, 1]])),
            shape=(m, n),
        )

        def build_lp(w):
            return jl.LP(
                c=-w,
                A_eq=sp.csc_matrix((0, n)),
                b_eq=np.zeros(0),
                A_ineq=self.P,
                b_ineq=np.zeros(m),
                lower_bounds=np.zeros(n),
                upper_bounds=np.ones(n),
            )

        with jaddle_profile(profile):
            solve_fn = jl.make_solver(build_lp, **solver_options)
            # Jaddle's iterates are at least float32 (float16 only stores the
            # scaled matrix); warm starts of that dtype avoid a retrace.
            dtype = jnp.promote_types(jo.jaddle_dtype(), jnp.float32)
            if dtype == jnp.float64 and not jax.config.jax_enable_x64:
                dtype = jnp.float32
        self._solve = jax.jit(solve_fn)
        self._solve_batch = jax.jit(jax.vmap(solve_fn))
        # An empty constraint block is padded with one zero row, so the warm
        # start carries one equality dual.
        self._warm = SaddleState(
            primal=jnp.zeros(n, dtype),
            dual_ineq=jnp.zeros(m, dtype),
            dual_eq=jnp.zeros(1, dtype),
        )
        self._warm_batch = None

    def close(self, chosen):
        """Smallest closure containing ``chosen`` (or, for a 2-D ``chosen``,
        containing each of its columns)."""
        chosen = chosen.copy()
        while True:
            grown = chosen | (self.R_T @ chosen.astype(np.float64) > 0)
            if (grown == chosen).all():
                return chosen
            chosen = grown

    def _round(self, w, x):
        """The best closure among ``x``'s threshold sets (all closed at once)
        and the empty one, and its value."""
        candidates = self.close(x[:, None] >= np.linspace(0.05, 0.95, 10)[None, :])
        values = w @ candidates
        best = int(np.argmax(values))
        if values[best] <= 0.0:
            return np.zeros(self.n, dtype=bool), 0.0
        return candidates[:, best], values[best]

    def bound(self, w, flows):
        """Upper bound on the max closure value from any flows ``f >= 0``."""
        return np.maximum(w - self.P.T @ np.maximum(flows, 0.0), 0.0).sum()

    def __call__(self, w):
        """Max-weight closure for weights ``w``, warm-started from the last call.
        Returns the closure, its value and an upper bound on the optimum."""
        import jax.numpy as jnp

        w = np.asarray(w, dtype=np.float64)
        with jaddle_profile(self._profile):
            result = self._solve(jnp.asarray(w), self._warm)
        self._warm = result.solution
        closure, value = self._round(w, np.asarray(result.solution.primal))
        return closure, value, self.bound(w, np.asarray(result.solution.dual_ineq))

    def solve_batch(self, W):
        """``__call__`` for each row of ``W``, solved together with vmap and
        each warm-started from the same row of the last ``solve_batch``.
        Returns the closures ``(k, n)``, their values and the upper bounds."""
        import jax
        import jax.numpy as jnp

        W = np.asarray(W, dtype=np.float64)
        k = len(W)
        if self._warm_batch is None or self._warm_batch.primal.shape[0] != k:
            self._warm_batch = jax.tree.map(
                lambda a: jnp.broadcast_to(a, (k, *a.shape)), self._warm
            )
        with jaddle_profile(self._profile):
            result = self._solve_batch(jnp.asarray(W), self._warm_batch)
        self._warm_batch = result.solution
        xs = np.asarray(result.solution.primal)
        flows = np.asarray(result.solution.dual_ineq)
        rounded = [self._round(w, x) for w, x in zip(W, xs)]
        closures = np.array([c for c, _ in rounded])
        values = np.array([v for _, v in rounded])
        bounds = np.array([self.bound(w, f) for w, f in zip(W, flows)])
        return closures, values, bounds

    def batch(self, W):
        """Max-weight closures for each row of ``W``, solved together with vmap."""
        import jax.numpy as jnp

        W = np.asarray(W, dtype=np.float64)
        with jaddle_profile(self._profile):
            result = self._solve_batch(jnp.asarray(W))
        xs = np.asarray(result.solution.primal)
        return [self._round(w, x)[0] for w, x in zip(W, xs)]


class ORToolsMaxClosure:
    """Maximum-weight closure with OR-Tools' C++ push-relabel max flow, on
    Picard's network.

    Same interface as ``MaxClosure``. Push-relabel copes much better than
    augmenting-path methods with the long precedence chains of a
    time-expanded mining graph. The network's structure is fixed (a source arc and a sink
    arc for every node, then the requirement arcs), so it is built once and
    each call only updates capacities. There is no warm start: every call
    solves from scratch.

    OR-Tools can't share a process with highspy (used by Jaddle's
    crossover), so the graph lives in a worker process (``workers/ortools_flow.py``);
    each call sends it the new capacities and gets the cut back.

    OR-Tools needs integer capacities, so the weights are scaled to int64
    (``2**61 / sum|w|``, about 1e-10 relative resolution) and rounded. The
    closure is optimal for the rounded weights; with ``err = w - rounded``, any
    closure ``S`` has ``w(S) <= rounded(S) + sum|err|``, so the max flow plus
    ``sum|err|`` is a sound upper bound.
    """

    def __init__(self, n, arcs):
        import socket
        import subprocess
        from multiprocessing.connection import Connection

        arcs = np.asarray(arcs)
        self.n, self._source, self._sink = n, n, n + 1
        self._num_requirements = len(arcs)
        nodes = np.arange(n, dtype=np.int32)
        tails = np.concatenate(
            [np.full(n, n, np.int32), nodes, arcs[:, 0].astype(np.int32)]
        )
        heads = np.concatenate(
            [nodes, np.full(n, n + 1, np.int32), arcs[:, 1].astype(np.int32)]
        )
        # A plain subprocess rather than multiprocessing, whose spawned
        # children would re-run the calling script.
        ours, theirs = socket.socketpair()
        self._process = subprocess.Popen(
            paths.module_command("workers.ortools_flow", theirs.fileno()),
            pass_fds=[theirs.fileno()],
        )
        theirs.close()
        self._conn = Connection(ours.detach())
        self._conn.send(("build", tails, heads))
        self._conn.recv()

    def __call__(self, w):
        w = np.asarray(w, dtype=np.float64)
        n = self.n
        scale = 2.0**61 / max(np.abs(w).sum(), 1e-300)
        w_int = np.rint(w * scale).astype(np.int64)
        source_caps = np.maximum(w_int, 0)
        total = int(source_caps.sum())
        caps = np.concatenate(
            [
                source_caps,
                np.maximum(-w_int, 0),
                np.full(self._num_requirements, total + 1, np.int64),
            ]
        )
        self._conn.send(("solve", self._source, self._sink, caps))
        ok, status, flow, side = self._conn.recv()
        if not ok:
            raise RuntimeError(f"OR-Tools max flow failed: {status}")
        closure = np.zeros(n + 2, dtype=bool)
        closure[side] = True
        closure = closure[:n]
        value = w[closure].sum()
        err = np.abs(w - w_int / scale).sum()
        bound = (total - flow) / scale + err
        return closure, value, bound

    def batch(self, W):
        return [self(w)[0] for w in W]

    def close(self):
        if self._process.poll() is None:
            self._conn.send(("stop",))
            self._process.wait(timeout=10)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_GPU_LIB = None


def _find_nvcc():
    """``$NVCC``, else ``nvcc`` on the PATH, else the one pip's
    ``nvidia-cuda-nvcc`` package installs (``nvidia/cu*/bin/nvcc``)."""
    import glob
    import shutil
    import sys

    if os.environ.get("NVCC"):
        return os.environ["NVCC"]
    if shutil.which("nvcc"):
        return shutil.which("nvcc")
    for path in sys.path:
        found = sorted(glob.glob(os.path.join(path, "nvidia", "cu*", "bin", "nvcc")))
        if found:
            return found[-1]
    raise FileNotFoundError("The GPU solver needs nvcc to compile it: set NVCC, or pip install nvidia-cuda-nvcc")


def _load_closure_gpu():
    """``closure_gpu.cu`` (next to this file), compiled on first use with
    nvcc into the cache folder (CUDA runtime linked statically) and loaded
    with ctypes. The library is named after its source's contents, so a
    changed source is compiled again."""
    global _GPU_LIB
    if _GPU_LIB is not None:
        return _GPU_LIB
    import ctypes
    import hashlib
    import subprocess

    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "closure_gpu.cu")
    with open(source, "rb") as f:
        version = hashlib.sha256(f.read()).hexdigest()[:12]
    library = str(paths.cache() / f"closure_gpu-{version}.so")
    if not os.path.exists(library):
        nvcc = _find_nvcc()
        temporary = f"{library}.{os.getpid()}.tmp"
        subprocess.run(
            [nvcc, "-O3", "-shared", "-Xcompiler", "-fPIC", "-cudart", "static",
             "-arch=native", "-o", temporary, source],
            check=True,
        )
        os.replace(temporary, library)
    lib = ctypes.CDLL(library)
    c_void_p, c_int, c_longlong, POINTER = (
        ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.POINTER,
    )
    lib.gpu_create.argtypes = [c_int, c_longlong, POINTER(c_int), POINTER(c_int)]
    lib.gpu_create.restype = c_void_p
    lib.gpu_set_params.argtypes = [c_void_p, c_int, c_int]
    lib.gpu_set_params.restype = None
    lib.gpu_solve.argtypes = [
        c_void_p,
        POINTER(c_longlong),  # source capacities
        POINTER(c_longlong),  # sink capacities
        c_int,  # warm start
        POINTER(ctypes.c_ubyte),  # out: closure indicator
        POINTER(c_longlong),  # out: 7 statistics
    ]
    lib.gpu_solve.restype = c_longlong
    lib.gpu_free.argtypes = [c_void_p]
    lib.gpu_free.restype = None
    lib.gpu_mem_info.argtypes = [POINTER(c_longlong), POINTER(c_longlong)]
    lib.gpu_mem_info.restype = c_int
    _GPU_LIB = lib
    return lib


class GPUMaxClosure:
    """Maximum-weight closure with lock-free parallel push-relabel (Hong) on
    the GPU, on Picard's network (``closure_gpu.cu``).

    Same interface as ``MaxClosure``. The graph is copied to the GPU once;
    each call sends the source and sink capacities and gets the closure back.
    Capacities are scaled to int64 and rounded as in ``ORToolsMaxClosure``,
    with the same sound bound.

    ``warm_start``: keep the last call's flows on the GPU. The new sink flows
    are clipped to the new capacities and the source arcs re-saturated; the
    deficits that leaves are pushed back down the flow paths to the sink
    (``k_repair``) before push-relabel runs. Warm starts need the same
    integer scale as the last call, so the scale is kept while
    ``sum|w| * scale`` stays within [2**57, 2**61] (at most 16x coarser than
    a fresh one) and reset, with a cold start, otherwise. ``cycles``:
    push/relabel sweeps per kernel launch; ``relabel_every``: launches
    between global relabels. Global relabels took ~83% of the time at one
    per 64 sweeps; one per 512 (the defaults) halved zuck_large's pricing.
    """

    def __init__(self, n, arcs, warm_start=True, cycles=16, relabel_every=32):
        import ctypes

        self.n = n
        self.warm_start = warm_start
        self._scale = None
        self._lib = _load_closure_gpu()
        arcs = np.asarray(arcs)
        tails = np.ascontiguousarray(arcs[:, 0], dtype=np.int32)
        heads = np.ascontiguousarray(arcs[:, 1], dtype=np.int32)
        int_p = ctypes.POINTER(ctypes.c_int)
        self._handle = self._lib.gpu_create(
            n, len(arcs), tails.ctypes.data_as(int_p), heads.ctypes.data_as(int_p)
        )
        if not self._handle:
            raise MemoryError(f"GPU closure: no memory for {n:,} nodes and {len(arcs):,} arcs")
        self._lib.gpu_set_params(self._handle, cycles, relabel_every)
        self.stats = {}

    def __call__(self, w):
        import ctypes

        w = np.asarray(w, dtype=np.float64)
        total = max(np.abs(w).sum(), 1e-300)
        warm = self.warm_start and self._scale is not None and 2.0**57 <= total * self._scale <= 2.0**61
        if not warm:
            self._scale = 2.0**60 / total  # headroom for the next calls' weights to grow
        scale = self._scale
        w_int = np.rint(w * scale).astype(np.int64)
        pos = np.ascontiguousarray(np.maximum(w_int, 0))
        neg = np.ascontiguousarray(np.maximum(-w_int, 0))
        closure = np.zeros(self.n, dtype=np.uint8)
        stats = np.zeros(7, dtype=np.int64)
        ll_p = ctypes.POINTER(ctypes.c_longlong)
        cut = self._lib.gpu_solve(
            self._handle, pos.ctypes.data_as(ll_p), neg.ctypes.data_as(ll_p), int(warm),
            closure.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), stats.ctypes.data_as(ll_p),
        )
        if cut < 0:
            raise RuntimeError("GPU closure: CUDA error")
        names = (
            "launches", "global_relabels", "bfs_levels", "repair_launches",
            "push_us", "relabel_us", "repair_us",
        )
        self.stats = dict(zip(names, stats.tolist()), warm=warm)
        closure = closure.astype(bool)
        value = w[closure].sum()
        bound = (int(pos.sum()) - cut) / scale + np.abs(w - w_int / scale).sum()
        return closure, value, max(bound, value)

    def batch(self, W):
        return [self(w)[0] for w in W]

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.gpu_free(self._handle)
        self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


MAX_FLOWS = ("auto", "ortools", "gpu")


def gpu_free_memory():
    """Bytes of free GPU memory (0 if CUDA can't be queried)."""
    import ctypes

    free, total = ctypes.c_longlong(0), ctypes.c_longlong(0)
    if not _load_closure_gpu().gpu_mem_info(ctypes.byref(free), ctypes.byref(total)):
        return 0
    return free.value


def gpu_memory(n, num_arcs):
    """Device bytes one ``closure_gpu.cu`` solver needs, with some margin:
    24 per arc (two CSR copies and the flow) and ~50 per node."""
    return 32e6 + 26.0 * num_arcs + 60.0 * n


@functools.lru_cache(maxsize=1)
def gpu_problem():
    """Why the GPU solver can't be used here, or ``None`` if it can. Looked up
    once per run, as it may have to compile the solver."""
    import subprocess

    try:
        return None if gpu_free_memory() > 0 else "no NVIDIA graphics card was found"
    except (OSError, subprocess.SubprocessError) as error:  # no nvcc, no g++, ...
        return str(error)


def choose_max_flow(name):
    """The max-flow solver to use: ``name``, or for "auto", "gpu" if the GPU
    solver can be used here and "ortools" if not."""
    if name not in MAX_FLOWS:
        raise ValueError(f"unknown max-flow solver {name!r}")
    if name != "auto":
        return name
    return "ortools" if gpu_problem() else "gpu"


def max_flow_closure(name, n, arcs):
    """An exact max-flow closure solver: "ortools" (``ORToolsMaxClosure``),
    "gpu" (``GPUMaxClosure``, warm started) or "auto" (the GPU if it can be
    used and has the memory, else OR-Tools)."""
    if name == "auto":
        if choose_max_flow(name) == "gpu":
            try:
                return GPUMaxClosure(n, arcs)
            except MemoryError as error:
                print(f"{error}: using OR-Tools instead")
        return ORToolsMaxClosure(n, arcs)
    if name == "ortools":
        return ORToolsMaxClosure(n, arcs)
    if name == "gpu":
        return GPUMaxClosure(n, arcs)
    raise ValueError(f"unknown max-flow solver {name!r}")


def _available_memory():
    """Bytes of memory available to new processes (Linux's MemAvailable)."""
    import os

    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


class PeriodPricing:
    """BZ pricing for a ``ScheduleLP`` that works on the block graph, one
    period at a time, instead of on the LP's whole time-expanded graph.

    Two reductions:

    1. One node per block and period (exact). A block's layers are dug from
       some layer ``s`` on. Slope arcs only join the last layers of periods,
       so all that matters to other blocks is the period ``s`` falls in; the
       destination layer within it is the block's own choice. With ``F(s)``
       the weight of the layers from ``s`` on and ``G(t)`` the best ``F`` over
       period ``t``'s layers (``G(T) = 0``), pricing is a closure on nodes
       "dug by period t" with weights ``G(t) - G(t+1)``, the slope arcs in
       each period and a chain "dug by t needs dug by t+1". For PCPSP this
       halves the nodes; for CPIT it changes nothing.

    2. One closure per period (``__call__``). Dropping the chain arcs leaves
       an independent closure on the block graph for each period, solved in
       parallel worker processes. The sum of their values bounds the pricing
       optimum from above. When their pits nest (each inside the next), they
       are optimal. When they don't, the pits made nested, by union (dug by
       ``t`` if any earlier period's pit has it) or intersection, give a
       feasible closure, usually very close to optimal (within 2e-5 on
       mclaughlin's PCPSP).

    ``exact`` solves the reduced problem of (1) exactly, for when the
    per-period bound is too loose to certify convergence; ``run_bz`` calls it
    only then. It uses push-relabel on the GPU (``GPUMaxClosure``) when
    ``solver`` is "gpu", and OR-Tools' max flow (``ORToolsMaxClosure``)
    otherwise.

    ``solver`` picks what solves the per-period closures: "auto" (the GPU if
    it can be used, else OR-Tools), "ortools" (one
    OR-Tools max flow per period, in parallel worker processes), "gpu" (all
    periods in one warm-started ``GPUMaxClosure``) or "jaddle"
    (``MaxClosure``: all periods' closure LPs in one batched Jaddle solve,
    each warm-started from its last solution). Jaddle's closures are
    only approximate, and its bounds valid but looser; ``jaddle_options`` go
    to ``MaxClosure`` (tolerances, ``profile``).

    Assumes what ``build_schedule_lp`` produces: a block kept in some period
    is kept, with all its layers, in every later period.
    """

    def __init__(
        self,
        lp,
        workers=None,
        exact=True,
        solver="auto",
        jaddle_options=None,
        memory_fraction=0.5,
        log=print,
    ):
        """``exact=False`` skips building the exact solver (the large graph);
        ``exact`` can't be called then. ``workers`` only applies to
        ``solver="ortools"``. ``solver="gpu"`` puts copies of the block
        graph, one per period (as many as fit in ``memory_fraction`` of the
        free GPU memory), on the GPU as one disjoint graph and solves all
        their closures in one warm-started ``GPUMaxClosure`` call; the exact
        solver is a ``GPUMaxClosure`` too. ``memory_fraction``: the share of
        free memory the per-period solvers (as many as fit, up to one per
        period) may take; lower it to trade pricing speed for memory.
        ``solver="auto"``: "gpu" if it can be used and has the memory for the
        graphs, else "ortools"."""
        if solver == "auto":
            solver = choose_max_flow(solver)
            if solver == "gpu":
                try:
                    self.__init__(lp, workers, exact, "gpu", jaddle_options, memory_fraction, log)
                    return
                except MemoryError as error:
                    if log:
                        log(f"{error}: using OR-Tools instead")
                    self._exact = None  # frees what it put on the GPU
                    solver = "ortools"
        if solver not in ("ortools", "gpu", "jaddle"):
            raise ValueError(f"unknown pricing solver {solver!r}")
        self.solver = solver

        nB, T, E, L = lp.num_blocks, lp.num_periods, lp.num_destinations, lp.num_layers
        self.T, self.E, self.L = T, E, L
        where = np.flatnonzero(lp.keep)  # LP variable -> layer * nB + block
        layer = (where // nB).astype(np.int32)
        block = where % nB
        del where
        keep = lp.keep.reshape(L, nB)
        if not (keep.reshape(T, E, nB) == keep[E - 1 :: E][:, None, :]).all():
            raise ValueError(
                "PeriodPricing needs a period's layers kept or dropped together"
            )
        kept = keep[E - 1 :: E]  # (T, nB): block kept in period t
        if not (kept[:-1] <= kept[1:]).all():
            raise ValueError(
                "PeriodPricing needs a block kept in a period to be kept in later ones"
            )
        cols = np.flatnonzero(kept[-1])
        self.m = m = len(cols)
        pos = np.full(nB, -1, dtype=np.int64)
        pos[cols] = np.arange(m)
        self._layer, self._col = layer, pos[block].astype(np.int32)
        del block
        self._kept = kept[:, cols]  # (T, m)

        # The block graph: the slope arcs of the last layer, which keeps every
        # block (earlier periods' slope arcs are subsets of it). The variables
        # are numbered layer by layer, so the last layer's are the last ones.
        first_last = lp.n - int(keep[L - 1].sum())
        a0, a1 = lp.arcs[:, 0], lp.arcs[:, 1]
        top = np.flatnonzero((a0 >= first_last) & (a1 >= first_last))
        arcs = np.stack([self._col[a0[top]], self._col[a1[top]]], axis=1)
        del top, a0, a1

        # The exact reduced problem first (its graph is the big one), then as
        # many per-period workers as the remaining memory allows.
        start = perf_counter()
        self._exact, num_exact_arcs = None, 0
        if exact:
            index = np.full((T, m), -1, dtype=np.int32)
            index[self._kept] = np.arange(int(self._kept.sum()), dtype=np.int32)
            # Counted first and written into one column-major array, so the
            # graph (34M arcs on zuck_large) is never held twice.
            out_degree = np.bincount(arcs[:, 0], minlength=m)
            num_exact_arcs = int((self._kept @ out_degree).sum())
            num_exact_arcs += int(self._kept[:-1].sum())
            exact_arcs = np.empty((num_exact_arcs, 2), dtype=np.int32, order="F")
            at = 0
            for t in range(T):
                out = arcs[self._kept[t, arcs[:, 0]]]
                exact_arcs[at : at + len(out), 0] = index[t, out[:, 0]]
                exact_arcs[at : at + len(out), 1] = index[t, out[:, 1]]
                at += len(out)
            for t in range(T - 1):
                j = np.flatnonzero(self._kept[t])
                exact_arcs[at : at + len(j), 0] = index[t, j]
                exact_arcs[at : at + len(j), 1] = index[t + 1, j]
                at += len(j)
            assert at == num_exact_arcs
            del index, out_degree
            num_exact_nodes = int(self._kept.sum())
            self._exact = max_flow_closure(
                "gpu" if solver == "gpu" else "ortools", num_exact_nodes, exact_arcs
            )
            del exact_arcs

        self._gpu = None
        if solver == "gpu":
            # As many period copies as fit, solved together as one graph.
            fit = int(memory_fraction * gpu_free_memory() // gpu_memory(m, len(arcs)))
            if fit < 1:
                raise MemoryError("GPU pit: not enough GPU memory for one block graph")
            copies = min(T, fit)
            offsets = (np.arange(copies, dtype=np.int64) * m)[:, None, None]
            union = (arcs[None].astype(np.int64) + offsets).reshape(-1, 2)
            self._gpu = GPUMaxClosure(copies * m, union)
            del union
            self._copies = copies
            self._solvers, self._jaddle = [], None
            rounds = -(-T // copies)
            solver_note = f"{copies} period copies on the GPU ({rounds} launch{'es' if rounds > 1 else ''} per pit solve)"
        elif solver == "jaddle":
            self._solvers, self._jaddle = [], MaxClosure(m, arcs, **(jaddle_options or {}))
            import jaddle.jaddle_optimisers as jo

            options = jaddle_options or {}
            solver_note = (
                f"Jaddle closure LPs ({options.get('profile') or jo._active_profile()}, "
                f"tolerance {options.get('primal_feasibility_tolerance', 1e-3):g})"
            )
        else:
            # Memory per solver, measured with some margin, and use
            # ``memory_fraction`` of the free memory. OR-Tools: ~100 bytes per arc, Picard's terminal
            # arcs included, plus its worker process.
            per_solver = 150e6 + 100.0 * (2 * m + len(arcs))
            fit = max(1, int(memory_fraction * _available_memory() // per_solver))
            count = min(workers or os.cpu_count(), T, fit)
            self._solvers = [ORToolsMaxClosure(m, arcs) for _ in range(count)]
            self._jaddle = None
            solver_note = f"{count} OR-Tools solvers (memory for {fit})"
        if log:
            exact_note = (
                f"exact graph {int(self._kept.sum()):,} nodes, {num_exact_arcs:,} arcs"
                if exact
                else "no exact solver"
            )
            log(
                f"Period pits: {m:,} blocks, {len(arcs):,} slope arcs, {solver_note}; "
                f"{exact_note}  [{perf_counter() - start:.1f}s]"
            )

    def _collapse(self, w):
        """The reduced weights ``(T, m)`` and each block's best layer offset
        within each period ``(T, m)``."""
        T, E, m = self.T, self.E, self.m
        full = np.zeros((self.L, m))
        full[self._layer, self._col] = w
        F = np.cumsum(full[::-1], axis=0)[::-1].reshape(
            T, E, m
        )  # F[t, e]: from layer tE + e on
        del full
        best = F.argmax(axis=1)
        G = np.where(
            self._kept, np.take_along_axis(F, best[:, None, :], axis=1)[:, 0], 0.0
        )
        return G - np.vstack([G[1:], np.zeros((1, m))]), best

    def _expand(self, Y, best):
        """LP variables of the nested block closures ``Y`` (``Y[t]``: dug by
        period ``t``): each block from its best layer in its first period."""
        dug = Y.any(axis=0)
        first = Y.argmax(axis=0)
        start = np.where(dug, first * self.E + best[first, np.arange(self.m)], self.L)
        return self._layer >= start[self._col]

    def __call__(self, w):
        """Per-period pricing: a feasible closure (in the LP's variables), its
        value and an upper bound on the optimum."""
        from concurrent.futures import ThreadPoolExecutor

        w = np.asarray(w, dtype=np.float64)
        Wc, best = self._collapse(w)
        T, k = self.T, len(self._solvers)

        if self._jaddle is not None:
            # Blocks not kept in a period get weight 0 there rather than a
            # large negative one, which would swamp the others after Jaddle's
            # scaling. Nothing kept needs them, so dropping them from any
            # closure leaves a closure of the same value: the optimum and the
            # bound are unchanged.
            C, _, bounds = self._jaddle.solve_batch(np.where(self._kept, Wc, 0.0))
            C &= self._kept
            bound = bounds.sum()
        elif self._gpu is not None:
            # The same weights as the CPU branch below, all periods at once.
            # A round's bound is the sum of its copies' bounds.
            Wk = Wc.copy()
            for t in range(T):
                kept = self._kept[t]
                if not kept.all():
                    Wk[t, ~kept] = -(np.maximum(Wk[t, kept], 0.0).sum() + 1.0)
            C = np.zeros((T, self.m), dtype=bool)
            bound = 0.0
            c = self._copies
            for t0 in range(0, T, c):
                rows = Wk[t0 : t0 + c]
                if len(rows) < c:  # pad the last round with all-negative copies
                    rows = np.vstack([rows, np.full((c - len(rows), self.m), -1.0)])
                closure, _, b = self._gpu(rows.ravel())
                part = closure.reshape(c, self.m)[: min(c, T - t0)]
                C[t0 : t0 + len(part)] = part & self._kept[t0 : t0 + len(part)]
                bound += b
        else:

            def run(i):
                out = []
                for t in range(i, T, k):
                    kept, wt = self._kept[t], Wc[t].copy()
                    if not kept.all():
                        # Never dig blocks not kept in this period. Nothing
                        # kept needs them, so this only takes them out.
                        wt[~kept] = -(np.maximum(wt[kept], 0.0).sum() + 1.0)
                    closure, _, bound = self._solvers[i](wt)
                    out.append((t, closure & kept, bound))
                return out

            with ThreadPoolExecutor(max_workers=k) as pool:
                results = [r for chunk in pool.map(run, range(k)) for r in chunk]
            C = np.zeros((T, self.m), dtype=bool)
            bound = 0.0
            for t, closure, b in results:
                C[t] = closure
                bound += b
        nested = (
            np.logical_or.accumulate(C, axis=0),
            np.logical_and.accumulate(C[::-1], axis=0)[::-1],
        )
        y = max((self._expand(Y, best) for Y in nested), key=lambda y: w[y].sum())
        return y, w[y].sum(), bound

    def exact(self, w):
        """Exact pricing, on the reduced graph: the optimal closure, its value
        and an upper bound (equal to it up to OR-Tools' integer rounding)."""
        if self._exact is None:
            raise RuntimeError("PeriodPricing was built with exact=False")
        w = np.asarray(w, dtype=np.float64)
        Wc, best = self._collapse(w)
        closure, _, bound = self._exact(Wc[self._kept])
        Y = np.zeros((self.T, self.m), dtype=bool)
        Y[self._kept] = closure
        y = self._expand(Y, best)
        return y, w[y].sum(), bound

    def close(self):
        for solver in [self._exact, self._gpu, *self._solvers]:
            if solver is not None:
                solver.close()


def cone_usage(
    num_blocks, block_arcs, use, max_nonzeros=200_000_000, chunk_products=1 << 26
):
    """Resource use of each block's cone (the block and everything it needs,
    directly or not), as a ``(num_resources, num_blocks)`` array, or
    ``None`` if the cones hold more than ``max_nonzeros`` (block, cone
    member) pairs in total.

    This forms the transitive closure of the precedence graph, about 5 bytes
    per pair. That is cheap for small graphs but grows quickly with pit
    depth: all of mclaughlin's 2.1M blocks have about 5e10 pairs, hence the
    limit, while its ultimate pit (110k blocks) has 1.2e8. Pass a pit's
    subgraph when only its blocks matter. For a regular grid,
    ``mine_planning_bz.py`` does the same with FFT convolutions.

    The cones grow breadth first: each pass extends only the pairs the last
    pass found (the frontier) by one arc. The frontier's rows are processed
    in chunks of about ``chunk_products`` sparse products, and the count is
    checked after each chunk, so memory stays near ``max_nonzeros`` pairs
    even when one pass would add far more.
    """
    n = num_blocks
    R = sp.csr_matrix(
        (np.ones(len(block_arcs), np.int32), (block_arcs[:, 0], block_arcs[:, 1])),
        shape=(n, n),
    )
    out_degree = np.diff(R.indptr).astype(np.int64)
    cone = sp.identity(n, dtype=bool, format="csr")
    frontier = sp.identity(n, dtype=np.int32, format="csr")
    while frontier.nnz:
        # Products per frontier row, which bound the nonzeros its reach can have.
        work = np.cumsum(frontier @ out_degree)
        cuts = np.searchsorted(work, np.arange(chunk_products, work[-1], chunk_products))
        edges = np.unique(np.r_[0, cuts, n])
        found, pieces = cone.nnz, []
        for a, b in zip(edges[:-1], edges[1:]):
            reach = (frontier[a:b] @ R).astype(bool)
            new = reach > cone[a:b]  # reached, and not in the cone yet
            found += new.nnz
            if found > max_nonzeros:
                return None
            pieces.append(new)
        new = sp.vstack(pieces, format="csr")
        cone = cone + new
        frontier = new.astype(np.int32)
    return np.asarray(use @ cone.T.astype(np.float64))


@dataclass
class ScheduleLP:
    """The cumulative scheduling LP, ``max costᵀz s.t. D z <= d,
    z[arcs[:, 0]] <= z[arcs[:, 1]], 0 <= z <= 1``, restricted to the
    variables in ``keep`` (the others are fixed at 0).

    The variables come in layers ``l = t * num_destinations + e`` (period
    ``t``, destination ``e``): ``z[l * num_blocks + b]`` is the fraction of
    block ``b`` dug by the end of period ``t`` and sent to destinations
    ``<= e`` in that period, plus everything dug in earlier periods. With one
    destination (CPIT) a layer is a period and ``z`` is "dug by period t"."""

    num_blocks: int
    num_periods: int
    cost: np.ndarray
    D: sp.csr_matrix
    d: np.ndarray
    arcs: np.ndarray
    keep: np.ndarray
    capacity_rows: list = field(default_factory=list)  # (resource, period, sign)
    num_destinations: int = 1

    @property
    def n(self):
        return len(self.cost)

    @property
    def num_layers(self):
        return self.num_periods * self.num_destinations

    def expand(self, z):
        """A reduced solution as a ``(num_layers, num_blocks)`` array."""
        full = np.zeros(self.num_blocks * self.num_layers)
        full[self.keep] = z
        return full.reshape(self.num_layers, self.num_blocks)

    def dug_by(self, z):
        """Fraction of each block dug by the end of each period,
        ``(num_periods, num_blocks)``."""
        return self.expand(z)[self.num_destinations - 1 :: self.num_destinations]

    def sent(self, z):
        """Fraction of each block sent to each destination in each period,
        ``(num_periods, num_destinations, num_blocks)``."""
        y = self.expand(z)
        for layer in range(self.num_layers - 1, 0, -1):  # in place, last first
            y[layer] -= y[layer - 1]
        return y.reshape(self.num_periods, self.num_destinations, self.num_blocks)

    def full_lp(self):
        """The whole (reduced) LP in Jaddle's minimisation form."""
        n, m = self.n, len(self.arcs)
        P = _precedence_rows(self.arcs, n)
        return linear.LP(
            c=-self.cost,
            A_eq=sp.csc_matrix((0, n)),
            b_eq=np.zeros(0),
            A_ineq=sp.vstack([self.D, P]).tocsc(),
            b_ineq=np.r_[self.d, np.zeros(m)],
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
        )


def build_schedule_lp(
    profit, block_arcs, use, lower, upper, discount, keep_blocks=None, earliest=None
):
    """Build the cumulative scheduling LP, for CPIT or PCPSP.

    ``profit`` is ``(num_blocks,)`` for one destination (CPIT) or
    ``(num_blocks, num_destinations)`` (PCPSP): the undiscounted profit of
    sending block ``b`` to destination ``e``. ``use`` is the matching
    ``(num_resources, num_blocks)`` array, or a list of them, one per
    destination. ``lower`` and ``upper`` are ``(num_resources, num_periods)``
    limits on each period's use (infinite where absent). ``discount[t]`` is the
    discount factor of period ``t``.

    The layers are ordered ``(t, e)`` lexicographically, and ``y[b, e, t] =
    z[layer(t, e)] - z[previous layer]`` is the fraction of ``b`` sent to ``e``
    in period ``t``. Every constraint other than the resource limits is then a
    precedence, so BZ's pricing is still a max closure:

    - within a block, each layer needs the next: ``z[l] <= z[l + 1]``;
    - slope: a block finished by period ``t`` (its last layer of ``t``)
      needs its predecessors finished by period ``t``.

    The objective ``sum_l c_l (z_l - z_(l-1))`` with ``c_(t,e) = profit[b, e]
    * discount[t]`` sums by parts to ``sum_l z_l (c_l - c_(l+1))``, with
    ``c_L = 0``. ``keep_blocks`` (a block mask) and ``earliest`` (the first
    period each block can be finished by) fix variables at zero.
    """
    profit = np.asarray(profit, dtype=np.float64)
    nB, T = len(profit), len(discount)
    profit = profit.reshape(nB, -1)
    E = profit.shape[1]
    uses = [
        sp.csr_matrix(u) for u in (use if isinstance(use, (list, tuple)) else [use])
    ]
    if len(uses) != E:
        raise ValueError(f"{E} destinations but resource use for {len(uses)}")
    L = T * E

    def var(b, layer):
        return layer * nB + b

    # c[l, b] = profit[b, e(l)] * discount[t(l)], then cost = c_l - c_(l+1).
    c = (discount[:, None, None] * profit.T[None, :, :]).reshape(L, nB)
    cost = (c - np.vstack([c[1:], np.zeros((1, nB))])).ravel()

    keep = np.ones((T, nB), dtype=bool)
    if keep_blocks is not None:
        keep &= keep_blocks[None, :]
    if earliest is not None:
        keep &= np.arange(T)[:, None] >= earliest[None, :]
    keep = np.repeat(keep, E, axis=0)  # (layers, blocks)

    # Only arcs out of kept variables, picked before the time expansion: on the
    # largest instances (tens of millions of block arcs, 20 periods) expanding
    # first would need tens of GB. They are written straight into one array,
    # already in the kept variables' numbering, and as int32 when that fits:
    # the arcs are the LP's largest array (40M on zuck_large with a stockpile).
    index_type = np.int32 if nB * L < 2**31 else np.int64
    new_index = (np.cumsum(keep.ravel(), dtype=np.int64) - 1).astype(index_type)
    block_arcs = np.asarray(block_arcs).astype(index_type, copy=False)
    # Count first, so the arcs go straight into an array of the right size.
    # A block's slope arcs count in period t if the block is kept in t.
    out_degree = np.bincount(block_arcs[:, 0], minlength=nB)
    size = sum(int(out_degree @ keep[t * E + E - 1]) for t in range(T))
    size += sum(int(keep[layer].sum()) for layer in range(L - 1))
    del out_degree
    # Column-major, so each end's column is contiguous (the max-flow solvers
    # take them as two arrays without copying).
    arcs = np.empty((size, 2), dtype=index_type, order="F")
    flat_keep = keep.ravel()
    at = 0

    def put(tails, heads):
        # A kept variable must only require kept variables, or dropping the
        # rest would lose constraints.
        nonlocal at
        if not flat_keep[heads].all():
            raise ValueError("the variable reduction is not closed under precedence")
        arcs[at : at + len(tails), 0] = new_index[tails]
        arcs[at : at + len(tails), 1] = new_index[heads]
        at += len(tails)

    for t in range(T):
        last = t * E + E - 1
        out = block_arcs[keep[last, block_arcs[:, 0]]]
        put(var(out[:, 0], last), var(out[:, 1], last))
    del out
    for layer in range(L - 1):
        kept = np.flatnonzero(keep[layer]).astype(index_type)
        put(var(kept, layer), var(kept, layer + 1))
    assert at == size

    # One row per finite limit: use of r in period t = sum_e q_e(z_(t,e) -
    # z_prev(t,e)), written as `sign * use <= sign * limit` (sign -1 for a
    # lower limit).
    R = uses[0].shape[0]
    rows, cols, vals, d, capacity_rows = [], [], [], [], []
    for r in range(R):
        qs = [u[r].toarray().ravel() for u in uses]
        for t in range(T):
            for sign, limit in ((+1, upper[r, t]), (-1, lower[r, t])):
                if not np.isfinite(limit):
                    continue
                row = len(d)
                for e, q in enumerate(qs):
                    support = np.flatnonzero(q)
                    if not len(support):
                        continue
                    layer = t * E + e
                    rows += [np.full(len(support), row)]
                    cols += [var(support, layer)]
                    vals += [sign * q[support]]
                    if layer > 0:
                        rows += [np.full(len(support), row)]
                        cols += [var(support, layer - 1)]
                        vals += [-sign * q[support]]
                d.append(sign * limit)
                capacity_rows.append((r, t, sign))
    D = sp.csr_matrix(
        (
            np.concatenate(vals) if vals else np.zeros(0),
            (
                np.concatenate(rows) if rows else np.zeros(0, int),
                np.concatenate(cols) if cols else np.zeros(0, int),
            ),
        ),
        shape=(len(d), nB * L),
    )
    D.sum_duplicates()

    keep = flat_keep
    return ScheduleLP(
        num_blocks=nB,
        num_periods=T,
        cost=cost[keep],
        D=D[:, keep].tocsr(),
        d=np.array(d),
        arcs=arcs,
        keep=keep,
        capacity_rows=capacity_rows,
        num_destinations=E,
    )


def scale_lp(lp):
    """``lp`` (a ``linear.LP`` with no equality rows) with its columns and rows
    rescaled to similar sizes, and the factors to undo it: ``x = cols *
    scaled x`` and ``duals = rows * scaled duals``.

    Jaddle's accuracy test is relative to the size of the whole right-hand
    side. The resource rows are in tonnes (1e6 and more) and the precedence
    rows in fractions of a block, so unscaled, a solution that ignores the
    precedences passes it (and HiGHS' interior point method loses accuracy
    too). Each column is measured in its upper bound, each row is divided by
    its largest entry, and the cost by its largest entry."""
    A = sp.csr_matrix(lp.A_ineq)
    upper = np.asarray(lp.upper_bounds, dtype=np.float64)
    usable = np.isfinite(upper) & (upper > 0)
    # Unbounded columns are flows, like the largest bounded ones.
    cols = np.where(usable, upper, upper[usable].max(initial=1.0))
    A = A @ sp.diags(cols)
    largest = abs(A).max(axis=1).toarray().ravel()
    rows = 1.0 / np.where(largest > 0, largest, 1.0)
    cost = cols * np.asarray(lp.c, dtype=np.float64)
    size = np.abs(cost).max(initial=0.0) or 1.0
    scaled = linear.LP(
        c=cost / size,
        A_eq=sp.csc_matrix((0, len(cols))),
        b_eq=np.zeros(0),
        A_ineq=(sp.diags(rows) @ A).tocsc(),
        b_ineq=rows * np.asarray(lp.b_ineq, dtype=np.float64),
        lower_bounds=np.asarray(lp.lower_bounds, dtype=np.float64) / cols,
        upper_bounds=upper / cols,
    )
    return scaled, cols, size * rows


MASTER_DEVICES = ("auto", "cpu", "gpu", "cupdlpx")


def master_device(name):
    """Where the master is solved, as ``solve_lp`` takes it: JAX's graphics
    card for Jaddle ("gpu"), "cupdlpx" for cuPDLPx, or ``None`` for HiGHS alone
    on the processor ("cpu", and "auto" when there is no card Jaddle can use).
    Raises ``ValueError`` if ``name`` isn't one, or there is no such device."""
    if name not in MASTER_DEVICES:
        raise ValueError(f"unknown master device {name!r}")
    if name == "cpu":
        return None
    if name == "cupdlpx":
        if not has_cupdlpx():
            raise ValueError("cuPDLPx, which solves it there, isn't installed")
        if gpu_problem():
            raise ValueError(gpu_problem())
        return "cupdlpx"
    device = jax_gpu()
    if device is None and name == "gpu":
        raise ValueError("no graphics card that JAX can use was found" if has_jaddle() else
                         "Jaddle, which solves it there, isn't installed")
    return device


@contextmanager
def jax_device(device):
    """Run everything inside on ``device`` (``None``: no change), other
    threads' work too (``jax.default_device`` is for one thread only)."""
    import jax

    before = jax.config.jax_default_device
    if device is not None:
        jax.config.update("jax_default_device", device)
    try:
        yield
    finally:
        jax.config.update("jax_default_device", before)


def solve_lp(lp, crossover=False, device="auto", info=None, **options):
    """Solve ``lp`` (a ``linear.LP`` with no equality rows), rescaled by
    ``scale_lp``, and return its ``linear.Solution``. ``device``: as
    ``master_device`` gives it, or "auto" for ``master_device("auto")``.

    With ``None``, HiGHS solves it alone (``linear.solve_highs``), and of
    ``options`` only ``max_seconds`` applies. With a graphics card, Jaddle on
    it and HiGHS on the processor race (``jl.solve_concurrent``) and the first
    converged solution is used; ``options`` go to Jaddle, but ``max_seconds``
    bounds both. With "cupdlpx", cuPDLPx solves it alone on the graphics card
    (see ``_solve_cupdlpx``). Raises ``RuntimeError`` if neither converges.

    ``info``: a dict to be given the ``"winner"``, "jaddle", "cupdlpx" or
    "highs", and
    whether it was ``"raced"``.

    Jaddle presolves, so it can't be warm-started and doesn't see the LP's own
    shape. HiGHS always ends at a vertex. ``crossover``: take Jaddle's solution
    to a vertex too, for an exact solution and duals (cuPDLPx's is never
    crossed over)."""
    if isinstance(device, str) and device != "cupdlpx":
        device = master_device(device)
    scaled, cols, rows = scale_lp(lp)
    if device is None:
        solution, winner = linear.solve_highs(scaled, options.get("max_seconds")), "highs"
    elif device == "cupdlpx":
        solution, winner = _solve_cupdlpx(scaled, options), "cupdlpx"
    else:
        with jax_device(device):
            solution, winner = _race(scaled, crossover, options)
    if info is not None:
        info.update(winner=winner, raced=device not in (None, "cupdlpx"))
    return linear.Solution(
        primal=cols * solution.primal,
        dual_ineq=rows * solution.dual_ineq[: len(rows)],
        dual_eq=np.zeros(0),
    )


# Jaddle's tolerances when its solution is crossed over: crossover only needs
# a point near the optimal vertex, so a tighter PDLP solve buys little.
CROSSOVER_TOLERANCE = 1e-4


def _race(scaled, crossover, options):
    """Jaddle against HiGHS on ``scaled``: the solution and the winner.

    Like ``jl.solve_concurrent``, but with ``crossover`` Jaddle's leg crosses
    its solution over to a vertex before it finishes, so it wins only if
    Jaddle and its crossover beat HiGHS's interior point method and its
    crossover. Its tolerances are then loosened to ``CROSSOVER_TOLERANCE``,
    and it counts as converged only if the crossover does. The first leg to
    converge wins; the other is cancelled (Jaddle at its next chunk, HiGHS
    at once) and isn't waited for, though Jaddle's crossover, which can't be
    cancelled, runs to its end in the background."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    import threading

    import jaddle.jaddle_linear as jl

    model = jl.LP(**vars(scaled))
    options = dict(options)
    if crossover:
        options = {k: max(v, CROSSOVER_TOLERANCE) if k.endswith("_tolerance") else v for k, v in options.items()}
    ipm_options = {"solver": "ipm", "run_crossover": "on"}
    if options.get("max_seconds") is not None:
        ipm_options["time_limit"] = float(options["max_seconds"])
    ipm = jl._highs_model(jl._highs_model(model).getLp(), ipm_options)
    ipm.HandleUserInterrupt = True  # without it cancelSolve() does nothing
    cancel = threading.Event()

    def accepted(name, leg):
        if name == "highs" or not jl._leg_accepted(leg):
            return jl._leg_accepted(leg)
        crossed = leg.get("crossover")
        return not crossover or crossed is None or bool(crossed.get("converged"))

    legs = {
        "jaddle": lambda: jl.solve_with_presolve(model, run_crossover=crossover, cancel=cancel, **options),
        "highs": lambda: jl._highs_ipm_leg(ipm),
    }
    pool = ThreadPoolExecutor(max_workers=len(legs))
    futures = {pool.submit(leg): name for name, leg in legs.items()}
    results, winner = {}, None
    try:
        pending = set(futures)
        while pending and winner is None:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                name = futures[future]
                results[name] = future.result()
                if winner is None and accepted(name, results[name]):
                    winner = name
    finally:
        cancel.set()
        ipm.cancelSolve()
        pool.shutdown(wait=False)
    if winner is None:
        reasons = ", ".join(f"{name}: {leg['stop_reason']}" for name, leg in results.items())
        m, n = scaled.A_ineq.shape
        raise RuntimeError(f"No solver converged on an LP with {n:,} columns and {m:,} rows ({reasons})")
    result = results[winner]
    # Float64 even when Jaddle works in less.
    primal = np.asarray(result["highs_solution"]["col_value"], dtype=np.float64)
    dual = np.asarray(result["solution"].dual_ineq, dtype=np.float64)
    return linear.Solution(primal=primal, dual_ineq=dual, dual_eq=np.zeros(0)), winner


def _solve_cupdlpx(scaled, options):
    """cuPDLPx alone on ``scaled``. Of ``options``, ``max_seconds`` bounds
    it, and the tightest of the ``*_tolerance`` ones is its relative
    tolerance. Raises ``RuntimeError`` if it doesn't converge."""
    import cupdlpx

    tolerance = min([v for k, v in options.items() if k.endswith("_tolerance")] or [1e-7])
    model = cupdlpx.Model(
        objective_vector=scaled.c,
        constraint_matrix=sp.csr_matrix(scaled.A_ineq),
        constraint_lower_bound=None,
        constraint_upper_bound=scaled.b_ineq,
        variable_lower_bound=scaled.lower_bounds,
        variable_upper_bound=scaled.upper_bounds,
    )
    model.setParams(verbose=False, eps_optimal_relative=tolerance, eps_feasible_relative=tolerance)
    if options.get("max_seconds") is not None:
        model.setParams(time_sec_limit=float(options["max_seconds"]))
    model.optimize()
    if model.Status != cupdlpx.PDLP.OPTIMAL:
        m, n = scaled.A_ineq.shape
        raise RuntimeError(f"cuPDLPx didn't solve an LP with {n:,} columns and {m:,} rows ({model.StatusName})")
    # cuPDLPx's duals have HiGHS' signs.
    return linear.Solution(
        primal=np.asarray(model.X, dtype=np.float64),
        dual_ineq=-np.asarray(model.Pi, dtype=np.float64),
        dual_eq=np.zeros(0),
    )


def relabel(labels):
    """``labels`` renumbered ``0, 1, ...`` in increasing order, as int32: the
    same as ``np.unique(labels, return_inverse=True)[1]``, but without
    sorting, so it needs no n-sized work arrays. ``labels`` must be small
    nonnegative integers (it allocates ``labels.max() + 1`` flags)."""
    present = np.zeros(int(labels.max()) + 1, dtype=bool)
    present[labels] = True
    number = np.cumsum(present, dtype=np.int64) - 1
    return number.astype(np.int32)[labels]


def initial_partition(lp, seed):
    """BZ's starting partition: one group per (``seed[b]``, layer) pair, for
    a per-block integer ``seed`` (such as nested-pit shell and best
    destination). Returns int32 group labels for the kept variables."""
    L = lp.num_layers
    seed = np.asarray(seed, dtype=np.int64)
    labels = (seed[None, :] * L + np.arange(L)[:, None]).ravel()[lp.keep]
    return relabel(labels)


def group_arcs(arcs, part, num_groups, chunk=1 << 22):
    """The distinct pairs ``(part[u], part[v])`` of groups joined by an arc
    ``u -> v``, sorted, as an ``(m, 2)`` array. Found through one int64 key
    per arc (a row-wise unique over tens of millions of arcs is far slower
    and needs several times the memory), ``chunk`` arcs at a time, so the
    work arrays stay small however many arcs there are."""
    keys = []
    for start in range(0, len(arcs), chunk):
        a = arcs[start : start + chunk]
        p, q = part[a[:, 0]], part[a[:, 1]]
        between = p != q
        keys.append(
            np.unique(p[between].astype(np.int64) * num_groups + q[between])
        )
    keys = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    return np.stack(np.divmod(keys, num_groups), axis=1)


def group_columns(D, part, num_groups):
    """``D @ H`` for the group indicator ``H[i, part[i]] = 1``: each group's
    columns of ``D`` summed, without forming ``H``."""
    D = sp.csr_matrix(D)
    # Copies of data and indptr: sum_duplicates rewrites them in place, and
    # they would otherwise be D's own.
    grouped = sp.csr_matrix(
        (D.data.copy(), part[D.indices], D.indptr.copy()),
        shape=(D.shape[0], num_groups),
    )
    grouped.sum_duplicates()
    return grouped


def _precedence_rows(arcs, n):
    """``P z <= 0`` for ``z[arcs[:, 0]] <= z[arcs[:, 1]]``."""
    m = len(arcs)
    return sp.csr_matrix(
        (
            np.r_[np.ones(m), -np.ones(m)],
            (np.r_[np.arange(m), np.arange(m)], np.r_[arcs[:, 0], arcs[:, 1]]),
        ),
        shape=(m, n),
    )


def solve_master(lp, part, crossover=False, **tolerance):
    """The BZ master: ``x = lam[part]``, one variable per group. Returns the
    solution in the LP's variables, the capacity-row duals and the number of
    groups. ``crossover``: see ``solve_lp``."""
    num_groups = int(part.max()) + 1
    group_arc_list = group_arcs(lp.arcs, part, num_groups)
    m = len(group_arc_list)
    master = linear.LP(
        c=-np.bincount(part, weights=lp.cost, minlength=num_groups),
        A_eq=sp.csc_matrix((0, num_groups)),
        b_eq=np.zeros(0),
        A_ineq=sp.vstack(
            [group_columns(lp.D, part, num_groups), _precedence_rows(group_arc_list, num_groups)]
        ).tocsc(),
        b_ineq=np.r_[lp.d, np.zeros(m)],
        lower_bounds=np.zeros(num_groups),
        upper_bounds=np.ones(num_groups),
    )
    solution = solve_lp(master, crossover=crossover, **tolerance)
    dual = solution.dual_ineq[: len(lp.d)]
    return solution.primal[part], np.maximum(dual, 0.0), num_groups


def refine(part, y):
    """Split every group into the variables ``y`` selects and the rest."""
    return relabel(part.astype(np.int32, copy=False) * 2 + y)


def highs_mark(race):
    """The log's mark for a race HiGHS won, from ``solve_lp``'s ``info``."""
    return "*" if race.get("raced") and race["winner"] == "highs" else ""


def run_bz(
    lp,
    part,
    pricing,
    master_tolerance,
    gap_tolerance=1e-4,
    max_iterations=60,
    crossover=False,
    exact_pricing=True,
    log=print,
):
    """Run BZ from the starting partition ``part``. Each iteration prices with
    the current multipliers (upper bound ``max_y (c - Dᵀmu)ᵀy + muᵀd``, taken
    from the pricing flows so it is valid even for an inexact solve),
    refines the partition with ``y`` and re-solves the master (lower bound).

    ``pricing(w)`` returns ``(y, value, bound)``. If it also has an
    ``exact(w)`` (``PeriodPricing``), ``pricing`` may be approximate, and
    ``exact`` is called instead when the approximate answer could be holding
    BZ back: when the gap measured with the closure's value rather than the
    bound would already be small enough, when the approximation's own slack
    (bound minus value) is over a quarter of the gap (its bound isn't
    helping and its closure may be poor), or when ``y`` adds nothing to the
    partition. Exact pricing iterations are marked with ``*`` after the
    pricing time. ``exact_pricing=False`` never calls ``exact``: BZ then
    stops when the gap from the approximate bounds is small enough, or when
    the approximate ``y`` adds nothing to the partition. Master solves that
    HiGHS won (see ``solve_lp``) are marked with ``*`` after the master
    time."""
    exact = getattr(pricing, "exact", None) if exact_pricing else None
    log(
        f"{'iter':>4} {'lower':>15} {'upper':>15} {'gap':>9} {'groups':>7} {'pit':>8} {'master':>8}"
    )
    start = perf_counter()
    race = {}
    x, mu, num_groups = solve_master(lp, part, crossover=crossover, info=race, **master_tolerance)
    lower, upper = lp.cost @ x, np.inf
    history = [dict(lower=lower, upper=np.nan, groups=num_groups)]
    log(
        f"{0:4d} {lower:15,.1f} {'':>15} {'':>9} {num_groups:7d} {'':>8} {perf_counter() - start:7.2f}s{highs_mark(race)}"
    )
    for iteration in range(1, max_iterations + 1):
        start = perf_counter()
        w = lp.cost - lp.D.T @ mu
        y, y_value, y_bound = pricing(w)
        upper = min(upper, y_bound + mu @ lp.d)
        gap = (upper - lower) / abs(upper)
        new_part = refine(part, y) if gap >= gap_tolerance else part
        marker = " "
        if exact is not None and gap >= gap_tolerance:
            hopeful = (y_value + mu @ lp.d - lower) / abs(upper) < gap_tolerance
            loose = y_bound - y_value > 0.25 * (upper - lower)
            if hopeful or loose or new_part.max() == part.max():
                y, y_value, y_bound = exact(w)
                upper = min(upper, y_bound + mu @ lp.d)
                gap = (upper - lower) / abs(upper)
                new_part = refine(part, y) if gap >= gap_tolerance else part
                marker = "*"
        pricing_time = perf_counter() - start
        if gap < gap_tolerance:
            history.append(dict(lower=lower, upper=upper, groups=num_groups))
            log(
                f"{iteration:4d} {lower:15,.1f} {upper:15,.1f} {gap:9.2e} {num_groups:7d} "
                f"{pricing_time:7.2f}s{marker}"
            )
            break
        if new_part.max() == part.max():
            log("The pit schedule is already in the master's span: stopping.")
            break
        part = new_part
        start = perf_counter()
        x_new, mu, num_groups = solve_master(lp, part, crossover=crossover, info=race, **master_tolerance)
        master_time = perf_counter() - start
        if lp.cost @ x_new > lower:
            x, lower = x_new, lp.cost @ x_new
        gap = (upper - lower) / abs(upper)
        history.append(dict(lower=lower, upper=upper, groups=num_groups))
        log(
            f"{iteration:4d} {lower:15,.1f} {upper:15,.1f} {gap:9.2e} {num_groups:7d} "
            f"{pricing_time:7.2f}s{marker}{master_time:7.2f}s{highs_mark(race)}"
        )
        if gap < gap_tolerance:
            break
    return dict(x=x, mu=mu, lower=lower, upper=upper, history=history)
