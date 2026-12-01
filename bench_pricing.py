"""Benchmark BZ pricing solvers on a MineLib CPIT instance.

    python bench_pricing.py zuck_large [--solvers ortools,pseudoflow,maxflow] [--timeout 600]

Builds the instance's pit-reduced scheduling LP and nested-pit partition as
``minelib_bz.py`` does, solves the first BZ master for the capacity duals
``mu``, and then times the pricing problem ``max closure of c - Dᵀmu`` for
``mu`` and two perturbations of it (x1.03, x0.97) with each solver, in that
order (pseudoflow warm-starts problems 1 and 2 from the one before;
"pseudoflow-cold" doesn't). Each solver
runs in its own subprocess with a timeout, so one that runs out of memory or
never finishes doesn't stop the others; its peak memory is reported too.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SOLVERS = ("ortools", "pseudoflow", "pseudoflow-cold", "maxflow", "gpu", "gpu-cold", "jaddle")


def make_solver(name, n, arcs):
    import bz

    if name in ("ortools", "pseudoflow", "gpu"):
        return bz.max_flow_closure(name, n, arcs)  # pseudoflow: warm started
    if name == "pseudoflow-cold":
        return bz.PseudoflowMaxClosure(n, arcs, warm_start=False)
    if name == "gpu-cold":
        return bz.GPUMaxClosure(n, arcs, warm_start=False)
    if name == "maxflow":
        return bz.BKMaxClosure(n, arcs)
    tolerance = dict(
        primal_feasibility_tolerance=1e-4, dual_feasibility_tolerance=1e-4, dual_gap_tolerance=1e-4
    )
    return bz.MaxClosure(n, arcs, **tolerance)


def build_problems(name, data_dir, out_path):
    """Write the pricing weights for mu, 1.03 mu and 0.97 mu to ``out_path``."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import jaddle.jaddle_optimisers as jo

    jo.configure_jax("float64")
    import bz
    import minelib

    start = perf_counter()
    inst = minelib.load(data_dir, name, "cpit")
    m = inst.model
    nB, T = m.num_blocks, m.num_periods
    profit = m.profit[:, 0]
    use = m.coefficients[0].T.toarray()
    lower, upper = m.limit_arrays()
    ultimate = bz.ORToolsMaxClosure(nB, inst.arcs)
    pit, _, _ = ultimate(profit)
    lp = bz.build_schedule_lp(profit, inst.arcs, use, lower, upper, m.discount_factors(), keep_blocks=pit)
    factors = np.geomspace(0.01, 1.0, 15)
    nested = np.array(ultimate.batch(np.where(profit[None, :] > 0, factors[:, None] * profit, profit)))
    shell = np.where(nested.any(axis=0), np.argmax(nested, axis=0), len(factors))
    part = np.unique((np.tile(shell, T) * T + np.repeat(np.arange(T), nB))[lp.keep], return_inverse=True)[1]
    tolerance = dict(
        primal_feasibility_tolerance=1e-7, dual_feasibility_tolerance=1e-7, dual_gap_tolerance=1e-7
    )
    _, mu, _, _ = bz.solve_master(lp, part, crossover=True, **tolerance)
    W = np.array([lp.cost - lp.D.T @ (mu * f) for f in (1.0, 1.03, 0.97)])
    np.savez(out_path, W=W, arcs=lp.arcs)
    print(
        f"{name}: pricing graph with {lp.n:,} nodes and {len(lp.arcs):,} arcs "
        f"(setup {perf_counter() - start:.1f}s)",
        flush=True,
    )


def worker(solver_name, path):
    """Solve every pricing problem in ``path``; print one JSON line each."""
    if solver_name == "jaddle":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import jaddle.jaddle_optimisers as jo

        jo.configure_jax("float64")
    z = np.load(path)
    W, arcs = z["W"], z["arcs"]
    start = perf_counter()
    solver = make_solver(solver_name, W.shape[1], arcs)
    print(json.dumps(dict(event="built", seconds=perf_counter() - start)), flush=True)
    for k, w in enumerate(W):
        start = perf_counter()
        _, value, bound = solver(w)
        print(
            json.dumps(
                dict(
                    event="solved", problem=k, seconds=perf_counter() - start,
                    value=float(value), bound=float(bound),
                    peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                )
            ),
            flush=True,
        )
    # OR-Tools keeps its graph in a worker process: shut it down so its peak
    # memory is counted (RUSAGE_CHILDREN covers finished child processes).
    if hasattr(solver, "close"):
        solver.close()
    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    print(json.dumps(dict(event="peak", peak_gb=peak / 1e6)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--data", default=None)
    parser.add_argument("--solvers", default="ortools,pseudoflow,maxflow")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--problems", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.problems)
        return

    data_dir = args.data or os.path.join(HERE, "..", "..", "data", "minelib", args.name)
    with tempfile.TemporaryDirectory() as tmp:
        problems = os.path.join(tmp, "pricing.npz")
        build_problems(args.name, data_dir, problems)
        results = {}
        for solver_name in args.solvers.split(","):
            assert solver_name in SOLVERS, solver_name
            print(f"== {solver_name}", flush=True)
            cmd = [sys.executable, __file__, args.name, "--worker", solver_name, "--problems", problems]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
            rows, start = [], perf_counter()
            try:
                out, _ = proc.communicate(timeout=args.timeout)
                status = "ok" if proc.returncode == 0 else f"exit code {proc.returncode}"
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
                status = f"timed out after {args.timeout:.0f}s"
            for line in out.splitlines():
                if line.startswith("{"):
                    rows.append(json.loads(line))
            for row in rows:
                if row["event"] == "built":
                    print(f"  built in {row['seconds']:.1f}s")
                elif row["event"] == "peak":
                    print(f"  peak memory, including any worker process: {row['peak_gb']:.1f} GB")
                else:
                    print(
                        f"  problem {row['problem']}: {row['seconds']:7.2f}s  value {row['value']:,.2f}  "
                        f"bound {row['bound']:,.2f}"
                    )
            print(f"  {status} (total {perf_counter() - start:.1f}s)")
            results[solver_name] = {r["problem"]: r["value"] for r in rows if r["event"] == "solved"}

        # Exact solvers should find closures of the same value.
        names = [s for s in results if s != "jaddle" and results[s]]
        for a in names:
            for b in names:
                if a < b:
                    for k in set(results[a]) & set(results[b]):
                        va, vb = results[a][k], results[b][k]
                        if abs(va - vb) > 1e-9 * max(1.0, abs(va)):
                            print(f"DISAGREE on problem {k}: {a} {va:,.4f} vs {b} {vb:,.4f}")


if __name__ == "__main__":
    main()
