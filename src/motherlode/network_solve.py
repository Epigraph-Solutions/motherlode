# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Solve a problem file (see ``network_spec.py``) with ``bz_network.py``, and
write what came out of it.

    motherlode solve problem.json [output directory]

The output directory (default ``runs/<problem file's name>``) gets
``result.json`` (what the studio draws: flows, stocks, resource
use, builds and prices per period) and the viewer pages ``lp.html`` and
``schedule.html``. ``result.json`` is written after the LP and again after
the schedule, so a run stopped early keeps its LP.

Everything is printed to standard output. With ``--events``, lines starting
with ``@@`` are JSON for the studio: the stage, and the bounds after each
iteration.
"""

import argparse
import csv
import gc
import json
import os
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from motherlode import paths

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

EVENTS = False
ITERATION = re.compile(r"\s*(\d+)\s+(-?[\d,]+\.\d)\s+(-?[\d,]+\.\d)?")


def event(kind, **data):
    if EVENTS:
        print("@@" + json.dumps(plain(dict(event=kind, **data))), flush=True)


def clean(a, digits=4):
    """Nested lists, with dust rounded away."""
    a = np.asarray(a, dtype=np.float64)
    a = np.where(np.abs(a) < 1e-6, 0.0, a)
    return [[None if not np.isfinite(v) else round(float(v), digits) for v in row] for row in np.atleast_2d(a)]


def plain(x):
    """``x`` as JSON allows it: no infinities or NaNs, no NumPy types."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def write_blocks(path, problem, lp, z, blocks, named):
    """The block schedule, one row per block, period and destination with a
    share of the block: routes to one destination are added up. Blocks keep
    their ids in the block model; periods count from 1."""
    sent = lp.sent(z)  # (T, E, nB)
    ids = list(problem.index["destinations"])
    by_dest = np.zeros((sent.shape[0], len(ids), sent.shape[2]))
    np.add.at(by_dest, (slice(None), problem.path_of), sent)
    t, d, b = np.nonzero(by_dest > 1e-6)
    order = np.lexsort((d, t, b))
    t, d, b = t[order], d[order], b[order]
    share = by_dest[t, d, b]
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "x", "y", "z", "period", "destination", "destination_name", "share", "tonnes"])
        for ti, di, bi, s in zip(t, d, b, share):
            w.writerow([int(blocks.id[bi]), blocks.x[bi], blocks.y[bi], blocks.z[bi], int(ti) + 1, ids[di],
                        named["destinations"].get(ids[di], ids[di]), round(float(s), 6),
                        round(float(s * problem.tonnes[bi]), 3)])
    tmp.replace(path)


def schematic_data(problem, lp, z, u, upper, spent_by_period, builds, prices=None):
    """Everything the studio draws, by the problem's ids: a list of one
    number per period for each destination, output, process, ... Routes and
    copies (see ``network_contents.py``) are added up."""
    T, net = lp.num_periods, lp.network
    ids = {k: list(v) for k, v in problem.index.items()}
    sent = lp.sent(z)  # (T, E, nB)
    x = lp.flows(u)
    made, used, held = lp.material_balance(z, u)
    path_of, process_of, material_of = problem.path_of, problem.process_of, problem.material_of

    def grouped(rows, owner, count):
        out = np.zeros((count, T))
        np.add.at(out, owner, rows)
        return out

    M = len(ids["materials"])
    weight = np.where(made.sum(axis=1) > 1e-9, made.sum(axis=1), 1e-9)
    if prices is not None:
        total = np.bincount(material_of, weight, M)
        prices = np.bincount(material_of, weight * prices, M) / np.where(total > 0, total, 1.0)
    by_id = lambda kind, rows: dict(zip(ids[kind], clean(rows))) if len(ids[kind]) else {}  # noqa: E731
    E, P, R = lp.num_destinations, len(net.processes), len(upper)
    tonnes = grouped(np.array([sent[:, e, :] @ problem.tonnes for e in range(E)]), path_of, len(ids["destinations"]))
    use = np.zeros((R, T))
    for r in range(R):
        for e in range(E):
            use[r] += sent[:, e, :] @ problem.uses[e][r]
        for p, proc in enumerate(net.processes):
            if proc.use is not None:
                use[r] += proc.use[r] * x[p]
    earned = {"pit": sum(sent[:, e, :] @ problem.path_profit[:, path_of[e]] for e in range(E))}
    processes_earn = sum((proc.value * x[p] for p, proc in enumerate(net.processes)), np.zeros(T))
    # What contents earn after the pit is in the routes' profits.
    processes_earn = processes_earn + sum(sent[:, e, :] @ (problem.profit[:, e] - problem.path_profit[:, path_of[e]]) for e in range(E))
    earned["network"] = processes_earn
    sinks = {sid: np.zeros(T) for sid in ids["sinks"]}
    for sid, p, rate, _ in problem.sinks:
        sinks[sid] = sinks[sid] + rate * x[p]
    feed_tonnes, feed_grade = lp.feed(z, u)
    path_sent = lambda o: sum(sent[:, e, :] @ o.tonnes for e in np.flatnonzero(path_of == o.destination))  # noqa: E731

    def contents(sources):
        """Contents per period, ``{id of a material or sink: {content id: [...]}}``."""
        out = {}
        for (key, j), parts in sources.items():
            series = sum(sent[:, e, :] @ a if e is not None else float(a[0]) * x[p] for e, p, a in parts)
            out.setdefault(ids["materials"][key] if isinstance(key, int) else key, {})[ids["contents"][j]] = clean(series)[0]
        return out

    value = problem.discount * (earned["pit"] + processes_earn) - spent_by_period
    return dict(
        value=float(value.sum()),
        mined=clean(tonnes.sum(axis=0))[0],
        destinations=by_id("destinations", tonnes),
        outputs=by_id("outputs", np.array([path_sent(o) for o in problem.outputs]).reshape(-1, T)),
        processes=by_id("processes", grouped(x, process_of, len(ids["processes"]))),
        made=by_id("materials", grouped(made, material_of, M)), used=by_id("materials", grouped(used, material_of, M)),
        held=by_id("materials", grouped(held, material_of, M)),
        contents=dict(materials=contents(problem.routes.made), sinks=contents(problem.routes.sinks),
                      piles={ids["materials"][m]: {ids["contents"][j]: float(v) for j, v in enumerate(row)}
                             for m, row in problem.routes.piles.items() if net.materials[list(material_of).index(m)].capacity > 0})
        if problem.routes is not None else {},
        sinks={k: clean(v)[0] for k, v in sinks.items()},
        resources=by_id("resources", use[1:]), limits=by_id("resources", upper[1:]),
        blends=[dict(name=b.name, tonnes=clean(feed_tonnes[w])[0], grade=clean(feed_grade[w])[0],
                     lower=clean(np.broadcast_to(b.lower, (T,)))[0], upper=clean(np.broadcast_to(b.upper, (T,)))[0])
                for w, b in enumerate(net.blends)],
        builds=by_id("investments", builds),
        discounted_value=clean(value)[0],
        pit_value=clean(earned["pit"])[0], network_value=clean(processes_earn)[0], capital=clean(spent_by_period)[0],
        prices={mid: round(float(v), 4) for m, (mid, v) in enumerate(zip(ids["materials"], prices))
                if problem.routes is None or not problem.routes.followed[m]} if prices is not None else {},
    )


def main():
    global EVENTS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("problem")
    parser.add_argument("out", nargs="?", default=None)
    parser.add_argument("--events", action="store_true", help="print JSON lines for the studio")
    args = parser.parse_args()
    EVENTS = args.events
    solve(args.problem, args.out)


def solve(path, out=None):
    """Solve the problem file ``path`` into the folder ``out``."""
    sys.stdout.reconfigure(line_buffering=True)

    from motherlode import network_spec as ns

    spec = json.loads(Path(path).read_text())
    out = Path(out) if out else paths.runs() / Path(path).stem
    out.mkdir(parents=True, exist_ok=True)
    event("stage", name="Reading the pit")
    ns.check_shape(spec)
    pit = ns.load_pit(spec["pit"].get("instance"))
    problem, issues, numbers = ns.compile_problem(spec, pit)
    for issue in issues:
        print(f"{issue['level']}: {issue['message']}")
    if issues.errors:
        event("failed", message=issues.errors[0]["message"])
        raise SystemExit("The problem has errors: nothing was solved.")
    settings = {**ns.SOLVE, **(spec.get("solve") or {})}
    crude = settings["precision"] == "crude"

    event("stage", name="Starting the solver")
    from scipy.optimize import linprog

    from motherlode import bz
    from motherlode import bz_network as bzn
    from motherlode import bz_stockpiles as bzs
    from motherlode import journeys, minelib, pit_limit
    from motherlode import rounding_network

    # Jaddle solves the master only on a graphics card, so it isn't loaded for the processor.
    if settings["master"] not in ("cpu", "cupdlpx") and bz.has_jaddle():
        import jaddle.jaddle_optimisers as jo

        jo.configure_jax("float32" if crude else "float64")
    tol = 1e-3 if crude else 1e-7
    tolerance = dict(primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol, dual_gap_tolerance=tol)
    gap_tolerance = 1e-3 if crude else 1e-5
    max_flow = settings["max_flow"]
    if max_flow not in bz.MAX_FLOWS:
        raise SystemExit(f"unknown max-flow solver {max_flow!r}")
    if max_flow == "gpu" and bz.gpu_problem():
        raise SystemExit(f"The graphics card solver can't be used: {bz.gpu_problem()}\n"
                         "Set the pit solver to Automatic or OR-Tools instead.")
    if max_flow == "auto":
        print("Pit solver: the graphics card" if bz.choose_max_flow(max_flow) == "gpu" else
              f"Pit solver: OR-Tools ({bz.gpu_problem()})")

    try:
        device = bz.master_device(settings["master"])
    except ValueError as error:
        raise SystemExit(f"The master problem can't be run there: {error}.\n"
                         "Set the master solver to Automatic or Processor instead.")
    print("Master solver: HiGHS on the processor" if device is None else
          "Master solver: cuPDLPx on the graphics card" if device == "cupdlpx" else
          "Master solver: Jaddle on the graphics card, racing HiGHS on the processor")
    tolerance["device"] = device

    folder = paths.minelib_data() / pit.name
    arcs = minelib.read_precedence(folder / f"{pit.name}.prec", pit.num_blocks)
    blocks, pit_report = pit.blocks, None
    if settings["pit_limit"]:
        event("stage", name="Finding the blocks worth digging")
        begin = perf_counter()
        limit = pit_limit.find(problem.profit, problem.uses, problem.lower, problem.upper, problem.discount,
                               problem.network, arcs, max_flow)
        kept = int(limit.keep.sum())
        pit_report = dict(blocks=pit.num_blocks, kept=kept, needed=limit.needed, why=limit.why)
        if limit.why:
            print(f"Ultimate pit: no blocks left out, because {limit.why}", end="")
        else:
            print(f"Ultimate pit: planning with {kept:,} of {pit.num_blocks:,} blocks; the rest can never pay", end="")
            if limit.needed:
                print(f" ({limit.needed:,} stay because they, or blocks below them, could help meet a minimum, a grade "
                      "target or a ratio)", end="")
            if kept < pit.num_blocks:
                problem, blocks, arcs = problem.only(limit.keep), pit.blocks.only(limit.keep), pit_limit.renumber(arcs, limit.keep)
        print(f"  [{perf_counter() - begin:.1f}s]")
    profit, uses, lower, upper, discount, network = (
        problem.profit, problem.uses, problem.lower, problem.upper, problem.discount, problem.network)
    nB, E = profit.shape
    T = len(discount)
    names = problem.names
    print(f"{spec.get('name') or pit.name}: {nB:,} blocks, {T} periods, {E} {'paths' if problem.routes is None else 'routes'}, "
          f"{len(network.materials)} materials, {len(network.processes)} processing and transportation steps")

    # Partition seeds: nested pits on each block's best value through the
    # network at guessed prices, as bz_network's demo.
    event("stage", name="Nested pits")
    block_value = problem.guess.max(axis=1)
    pits = bz.max_flow_closure(max_flow, nB, arcs)
    factors = np.geomspace(0.01, 1.0, 15)
    nested = np.array(pits.batch(np.where(block_value[None, :] > 0, factors[:, None] * block_value, block_value)))
    shell = np.where(nested.any(axis=0), np.argmax(nested, axis=0), len(factors))
    pits.close()
    base = bzn.network_base_lp(profit, arcs, len(upper), discount)
    start_part = bz.initial_partition(base, shell * E + problem.guess.argmax(axis=1))
    pricing = bz.PeriodPricing(base, exact=not crude, solver=max_flow, memory_fraction=0.5)

    result = dict(problem=spec, stages={}, periods=T, tries=[], issues=list(issues), numbers=numbers, pit=pit_report)
    started = perf_counter()

    def save():
        result["seconds"] = round(perf_counter() - started, 1)
        tmp = out / "result.json.tmp"
        tmp.write_text(json.dumps(plain(result)))
        tmp.replace(out / "result.json")
        event("result", stages=list(result["stages"]))

    stage = {"name": "LP"}

    def log(line):
        print(line)
        match = ITERATION.match(line)
        if match:
            low, high = (None if g is None else float(g.replace(",", "")) for g in match.groups()[1:])
            event("iteration", solve=stage["name"], iteration=int(match.group(1)), lower=low, upper=high)

    def solve(net, upper_used, part=None, label="LP"):
        lp = bzn.build_network_lp(profit, arcs, uses, lower, upper_used, discount, net, base=base)
        print(f"{label}: {lp.n:,} block variables, {len(lp.g):,} flow and build variables, {len(lp.d):,} rows")
        begin = perf_counter()
        res = bzs.run_bz(lp, start_part if part is None else part, pricing, tolerance, gap_tolerance=gap_tolerance,
                         crossover=not crude, exact_pricing=not crude, log=log)
        res["violation"] = float(lp.violation(res["z"], res["u"]))
        print(f"BZ: {res['lower']:,.0f} (bound {res['upper']:,.0f}) in {perf_counter() - begin:.1f}s, "
              f"max violation {res['violation']:.1e}")
        if settings["highs"] == "always" or (settings["highs"] == "auto" and lp.n <= 20_000):
            full = lp.full_lp()
            begin = perf_counter()
            highs = linprog(full.c, A_ub=full.A_ineq, b_ub=full.b_ineq,
                            bounds=np.c_[full.lower_bounds, full.upper_bounds], method="highs")
            if highs.status == 0:
                res["highs"] = -highs.fun
                print(f"HiGHS full LP: {-highs.fun:,.0f} in {perf_counter() - begin:.1f}s")
            else:
                print(f"HiGHS full LP: {highs.message}")
        return lp, res

    solve.fix = lambda pattern: bzn.fix_investments(network, upper, discount, pattern)

    def prices_of(lp_w, z_w, u_w, mu_w):
        return rounding_network.topo_profit(lp_w, z_w, u_w, mu_w, profit, discount)[1]

    if problem.grade is not None:
        grade_label, grade = problem.grade_label, problem.grade
    else:
        grade_label, grade = minelib.colour_values(pit.name, blocks, block_value)

    named = {k: {d["id"]: d.get("name") or d["id"] for d in spec.get(k) or []} for k in ("destinations", "sinks")}

    def report(key, lp_w, z_w, u_w, mu_w, upper_w, title, builds, spent, bound, investments=None, schedule=None, **more):
        prices = prices_of(lp_w, z_w, u_w, mu_w)
        stage_data = schematic_data(problem, lp_w, z_w, u_w, upper_w, spent, builds, prices)
        stage_data.update(bound=float(bound), **more)
        page = bzn.viewer_data(lp_w, z_w, u_w, blocks, profit, uses, upper_w, discount, grade, grade_label,
                               title=title, names=names, feed_resources=problem.feed_resources, prices=prices,
                               investments=investments, grid=pit.blocks)
        page["journeys"] = journeys.journeys(problem, lp_w, z_w, u_w, named)
        if problem.routes is not None:  # a tonne's price leaves out what its contents are worth
            for m, shown in zip(problem.material_of, page["network"]["materials"]):
                if problem.routes.followed[m]:
                    shown["price"] = None
        if schedule is not None:
            page["dig_time"] = np.round(schedule.dig_time()[page["dug_blocks"]], 6).tolist()
        bzs.write_viewer(out / f"{key}.html", page)
        write_blocks(out / f"{key}_blocks.csv", problem, lp_w, z_w, blocks, named)
        result["stages"][key] = dict(stage_data, page=f"{key}.html", blocks=f"{key}_blocks.csv")
        save()

    has_builds = bool(network.investments)
    event("stage", name="Solving the LP")
    print("\n=== LP" + (" (builds can be fractions)" if has_builds else "") + " ===")
    lp, res = solve(network, upper)
    bzn.print_network(lp, res["z"], res["u"])
    shares = lp.builds(res["u"])
    capex = np.array([i.capex for i in network.investments])
    spent = (capex @ shares) * discount if has_builds else np.zeros(T)
    added_upper = np.array(upper)
    for i, inv in enumerate(network.investments):
        added_upper[inv.resource] += bzn._per_period(inv.added, T, inv.name) * np.cumsum(shares[i])
    title = spec.get("name") or pit.name
    result["history"] = res["history"]
    report("lp", lp, res["z"], res["u"], res["mu"], added_upper, f"{title}: LP", shares, spent, res["upper"],
           highs=res.get("highs"), violation=res["violation"])

    round_schedule = None
    if settings["schedule"]:
        def round_schedule(lp_r, res_r, upper_r):
            event("stage", name="Rounding to a block schedule")
            begin = perf_counter()
            schedule = rounding_network.best_schedule(
                lp_r, res_r["z"], res_r["u"], res_r["mu"], profit, uses, lower, upper_r, discount, arcs, blocks.z,
                restarts=int(settings["restarts"]))
            print(f"Best schedule ({schedule.name}): {schedule.value:,.0f}, "
                  f"{(res_r['upper'] - schedule.value) / abs(res_r['upper']):.2%} below the LP bound  "
                  f"[{perf_counter() - begin:.1f}s]")
            return schedule

    if has_builds:
        event("stage", name="Choosing what to build")

        def search_solve(net, upper_used, part=None, label="LP"):
            stage["name"] = "Builds fixed"
            event("stage", name="Choosing what to build")
            return solve(net, upper_used, part, label)

        search_solve.fix = solve.fix
        tries, open_bounds = bzn.best_investments(search_solve, round_schedule, lp, res, discount, uses, upper,
                                                  max_solves=int(settings["max_solves"]))
        years = range(1, T + 1)
        result["tries"] = [dict(pattern=bzn.describe_pattern(network, e["pattern"], years),
                                lp=float(e["lp"]), bound=float(e["bound"]),
                                value=None if e["value"] is None else float(e["value"])) for e in tries]
        result["tries"] += [dict(pattern=bzn.describe_pattern(network, p, years), lp=None, bound=float(b), value=None)
                            for p, b in sorted(open_bounds.items(), key=lambda x: -x[1])]
        best = tries[0]
        ceiling = max([e["bound"] for e in tries] + list(open_bounds.values()))
        fixed, upper_fixed, _ = solve.fix(best["pattern"])
        builds = np.zeros((len(network.investments), T))
        for i, tau in enumerate(best["pattern"]):
            if tau is not None:
                builds[i, tau] = 1.0
        spent = (capex @ builds) * discount
        stage["name"] = "Best builds"
        lp_f, res_f = solve(fixed, upper_fixed, res.get("part"), label="Best builds' LP")
        pattern = bzn.describe_pattern(network, best["pattern"], years)
        investments = list(zip(network.investments, best["pattern"]))
        print(f"\nBest: {pattern}")
        if best["schedule"] is not None:
            schedule = best["schedule"]
            z_s = rounding_network.schedule_to_lp(lp_f, schedule.period, schedule.split)
            bzn.print_network(lp_f, z_s, schedule.flow)
            report("schedule", lp_f, z_s, schedule.flow, res_f["mu"], upper_fixed, f"{title}: schedule ({pattern})",
                   builds, spent, ceiling, investments, schedule, builds_text=pattern)
        else:
            bzn.print_network(lp_f, res_f["z"], res_f["u"])
            report("builds", lp_f, res_f["z"], res_f["u"], res_f["mu"], upper_fixed, f"{title}: LP ({pattern})",
                   builds, spent, ceiling, investments, builds_text=pattern, violation=res_f["violation"])
        pricing.close()
    elif round_schedule is not None:
        pricing.close()
        bz.free_jaddle()
        gc.collect()
        schedule = round_schedule(lp, res, upper)
        z_s = rounding_network.schedule_to_lp(lp, schedule.period, schedule.split)
        bzn.print_network(lp, z_s, schedule.flow)
        report("schedule", lp, z_s, schedule.flow, res["mu"], upper, f"{title}: schedule", np.zeros((0, T)),
               np.zeros(T), res["upper"], schedule=schedule)
    else:
        pricing.close()
    event("done", seconds=round(perf_counter() - started, 1))


if __name__ == "__main__":
    main()
