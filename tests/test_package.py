# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Checks that the installed program works, on a mine small enough to write here."""

import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pytest
import scipy.sparse as sp

from motherlode import network_spec, paths

SIDE, DEPTH = 5, 3


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder with one mine, "tiny": ore at the bottom of a 5 x 5 x 3
    block model."""
    folder = tmp_path / "data" / "minelib" / "tiny"
    folder.mkdir(parents=True)
    number = lambda x, y, z: z * SIDE * SIDE + y * SIDE + x  # noqa: E731  (z = 0: the surface)
    blocks, prec, profit, use = [], [], [], []
    for z in range(DEPTH):
        for y in range(SIDE):
            for x in range(SIDE):
                b = number(x, y, z)
                ore = z > 0 and (x + y) % 2 == 0
                above = [number(i, j, z - 1) for i in range(x - 1, x + 2) for j in range(y - 1, y + 2)
                         if z and 0 <= i < SIDE and 0 <= j < SIDE]
                blocks.append(f"{b} {x} {y} {DEPTH - z} 1000 {int(ore)}")
                prec.append(" ".join(map(str, [b, len(above), *above])))
                profit.append(f"{b} -1000 {9000 if ore else -2000}")
                use += [f"{b} 0 0 1000", f"{b} 1 0 1000"] + [f"{b} 1 1 1000"]
    num, periods = len(blocks), 4
    limits = [f"{r} {t} L {cap}" for r, cap in ((0, 25000), (1, 8000)) for t in range(periods)]
    (folder / "tiny.blocks").write_text("\n".join(blocks) + "\n")
    (folder / "tiny.prec").write_text("\n".join(prec) + "\n")
    (folder / "tiny.pcpsp").write_text("\n".join([
        "NAME: tiny", "TYPE: PCPSP", f"NBLOCKS: {num}", f"NPERIODS: {periods}", "NDESTINATIONS: 2",
        "NRESOURCE_SIDE_CONSTRAINTS: 2", "NGENERAL_SIDE_CONSTRAINTS: 0", "DISCOUNT_RATE: 0.1",
        "OBJECTIVE_FUNCTION:", *profit, "RESOURCE_CONSTRAINT_COEFFICIENTS:", *use,
        "RESOURCE_CONSTRAINT_LIMITS:", *limits, "EOF"]) + "\n")
    monkeypatch.setenv("MOTHERLODE_HOME", str(tmp_path))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    return tmp_path


def test_home_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTHERLODE_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.home() == paths.Path.home() / "motherlode"
    (tmp_path / "data" / "minelib").mkdir(parents=True)
    assert paths.home() == tmp_path


def test_solve(home):
    """The command solves a problem and rounds it, in every helper process."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    spec["solve"].update(restarts=2, highs="always")
    (home / "tiny.json").write_text(json.dumps(spec))
    done = subprocess.run([sys.executable, "-m", "motherlode", "solve", "tiny.json"], cwd=home,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    stages = json.loads((home / "runs" / "tiny" / "result.json").read_text())["stages"]
    lp, schedule = stages["lp"], stages["schedule"]
    assert 0 < schedule["value"] <= lp["bound"] * (1 + 1e-6)
    assert np.isclose(lp["value"], lp["bound"], rtol=1e-4)
    assert (home / "runs" / "tiny" / "schedule.html").is_file()


def sink_problem(lower=None, stored=False, split=False, move=False):
    """The tiny mine selling ore at a port, with grades 1 to 5 and a target
    there. ``stored``: through a stockpile. ``split``: some can go to a second
    port. ``move``: with a truck leg in between."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    spec["solve"].update(highs="never", max_flow="ortools")
    plant = next(d for d in spec["destinations"] if "r2" in d["use"])
    plant["profit"] = "profit0"
    spec["materials"] = [dict(id="m1", name="Ore", unit="t", capacity="inf" if stored else 0)]
    spec["outputs"] = [dict(id="y1", destination=plant["id"], material="m1", **{"yield": "where(c0 > 0, 1000, 0)"})]
    spec["sinks"] = [dict(id="s1", name="Port", price=1), dict(id="s2", name="Other port", price=1)]
    spec["processes"] = [dict(id="p1", name="Ship", input="m1", outputs={}, sinks={"s1": 0.5}, value=10, use={}, limit=8000)]
    if move:
        spec["materials"].append(dict(id="m2", name="Ore at rail", unit="t", capacity=0))
        spec["processes"] = [dict(id="p0", name="Truck", input="m1", outputs={"m2": 1}, sinks={}, value=0, use={}, limit=8000),
                             dict(spec["processes"][0], input="m2")]
    if split:
        spec["processes"].append(dict(id="p2", name="Ship away", input="m1", outputs={}, sinks={"s2": 1}, value=9, use={}, limit=8000))
    spec["blends"] = [dict(id="g1", name="Port grade", lower=lower, upper=None, grade="1 + x", tonnes="1000",
                           destinations=[], processes={}, sinks=["s1"], yields={}, counts={})]
    return spec


def test_sink_grade_target(home):
    """A grade target at a sink, followed from the blocks."""
    pit = network_spec.load_pit("tiny")
    free = solved(home, sink_problem(), "free")
    tight = solved(home, sink_problem(lower=3.5), "tight")
    for stage in ("lp", "schedule"):
        blend = tight[stage]["blends"][0]
        sold = tight[stage]["sinks"]["s1"]
        assert sum(sold) > 0 and np.allclose(blend["tonnes"], sold, atol=1)  # weighted by what arrives
        assert all(g is None or g >= 3.5 - 1e-3 for g in blend["grade"])
        assert min(g for g in free[stage]["blends"][0]["grade"] if g is not None) < 3.4  # so it was needed
    assert tight["lp"]["bound"] <= free["lp"]["bound"] * (1 + 1e-6)  # here it costs nothing

    def sources(**options):
        problem, issues, _ = network_spec.compile_problem(sink_problem(lower=3.5, **options), pit)
        assert not issues.errors
        return problem.sources["g1"], [i["message"] for i in issues if "outside the limits" in i["message"]]

    assert sources() == (dict(outputs=["y1"], processes=[]), [])
    assert sources(move=True) == (dict(outputs=["y1"], processes=[]), [])  # only moved on the way
    for options in (dict(stored=True), dict(split=True)):  # counted at the worst block's grade, 1
        found, warned = sources(**options)
        assert found == dict(outputs=[], processes=["p1"]) and len(warned) == 1

    # A grade typed for what is stored, and one for blocks.
    spec = sink_problem(lower=3.5, stored=True)
    spec["blends"][0]["counts"] = {"p1": 4}
    problem, issues, _ = network_spec.compile_problem(spec, pit)
    assert not issues.errors and problem.network.blends[0].flows() == [(0, 4.0, 0.5)]
    spec = sink_problem(lower=3.5)
    spec["blends"][0]["yields"] = {"y1": "2 + x"}
    problem, issues, _ = network_spec.compile_problem(spec, pit)
    (_, grade, tonnes), = problem.network.blends[0].blocks
    assert not issues.errors and grade.max() == 6 and tonnes.max() == 500
    # Both ports together: nothing is split any more, but the shares differ.
    spec = sink_problem(lower=3.5, split=True)
    spec["blends"][0]["sinks"] = ["s1", "s2"]
    assert network_spec.compile_problem(spec, pit)[0].sources["g1"]["processes"] == ["p1", "p2"]
    spec["processes"][0]["sinks"]["s1"] = 1
    assert network_spec.compile_problem(spec, pit)[0].sources["g1"] == dict(outputs=["y1"], processes=[])


def fe_problem(stored=False, options=("1", "2")):
    """The brief's example on the tiny mine. Ore is 100 t per 1000 t block,
    with 10 to 50 t of Fe. Option 1 makes 0.5 t of B and 0.3 t of C per tonne,
    with 50% and 12.5% of the Fe. Option 2 makes 0.8 t of B with all of it."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    spec["solve"].update(highs="never", max_flow="ortools")
    spec["pit"]["fields"] = [dict(name="ore", formula="c1 > 0"), dict(name="fe", formula="where(ore, 10 + 10 * x, 0)")]
    plant = next(d for d in spec["destinations"] if "r2" in d["use"])
    plant["profit"] = "profit0"
    spec["contents"] = [dict(id="fe", name="Fe", unit="t")]
    spec["materials"] = [dict(id="A", name="A", unit="t", capacity="inf" if stored else 0),
                         dict(id="B", name="B", unit="t", capacity=0), dict(id="C", name="C", unit="t", capacity=0)]
    spec["outputs"] = [dict(id="y1", destination=plant["id"], material="A", carries={"fe": "fe"}, **{"yield": "where(ore, 100, 0)"})]
    step = dict(input="A", sinks={}, use={}, limit=None, role="processing")
    spec["processes"] = [p for p in [
        dict(step, id="o1", name="Option 1", outputs={"B": 0.5, "C": 0.3}, value=0,
             rates={"B": {"fe": {"fe": 0.5}}, "C": {"fe": {"fe": 0.125}}}),
        dict(step, id="o2", name="Option 2", outputs={"B": 0.8}, value=-20, rates={"B": {"fe": {"fe": 1}}})] if p["id"][1] in options]
    move = dict(outputs={}, use={}, limit=None)
    spec["processes"] += [dict(move, id="sb", name="Sell B", input="B", sinks={"port": 1}, value=-2),
                          dict(move, id="sc", name="Sell C", input="C", sinks={"yard": 1}, value=0)]
    spec["sinks"] = [dict(id="port", name="Port", price=10, pays={"fe": 200}), dict(id="yard", name="Yard", price=5, pays={"fe": 100})]
    return spec


def compiled(spec):
    problem, issues, _ = network_spec.compile_problem(spec, network_spec.load_pit("tiny"))
    assert not issues.errors, issues.errors
    return problem, [i["message"] for i in issues]


def best(spec):
    """``(value, report)``: the LP solved whole by HiGHS."""
    from scipy.optimize import linprog

    from motherlode import bz_network, minelib, network_solve

    p, _ = compiled(spec)
    arcs = minelib.read_precedence(paths.minelib_data() / "tiny" / "tiny.prec", 75)
    lp = bz_network.build_network_lp(p.profit, arcs, p.uses, p.lower, p.upper, p.discount, p.network)
    full = lp.full_lp()
    found = linprog(full.c, A_ub=full.A_ineq, b_ub=full.b_ineq, bounds=np.c_[full.lower_bounds, full.upper_bounds], method="highs")
    assert found.status == 0, found.message
    z, u = found.x[:lp.n], found.x[lp.n:]
    prices = np.ones(len(p.network.materials))
    return -found.fun, network_solve.schematic_data(p, lp, z, u, p.upper, np.zeros(lp.num_periods), np.zeros((0, lp.num_periods)), prices)


def total(report, *keys):
    for k in keys:
        report = report[k]
    return np.sum(report)


def by_hand(steps, **limits):
    """``fe_problem`` as one path per option, every number worked out:
    ``steps`` is ``(value per block formula)`` per path."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    spec["solve"].update(highs="never", max_flow="ortools")
    spec["pit"]["fields"] = [dict(name="ore", formula="c1 > 0"), dict(name="fe", formula="where(ore, 10 + 10 * x, 0)")]
    plant = next(d for d in spec["destinations"] if "r2" in d["use"])
    spec["destinations"] = [d for d in spec["destinations"] if d is not plant]
    spec["destinations"] += [dict(plant, id=f"h{i}", name=f"H{i}", profit=f"profit0 + where(ore, {v}, 0)") for i, v in enumerate(steps)]
    return spec


OPTION1 = "50 * (10 - 2) + 0.5 * fe * 200 + 30 * 5 + 0.125 * fe * 100"
OPTION2 = "-20 * 100 + 80 * (10 - 2) + fe * 200"


def test_contents_brief(home):
    """100 t of A with 40 t Fe: 50 t B (20 t) and 30 t C (5 t), or 80 t B (40 t)."""
    for option, (b, b_fe, c, c_fe) in {"1": (0.5, 0.5, 0.3, 0.125), "2": (0.8, 1, 0, 0)}.items():
        spec = fe_problem(options=(option,))
        spec["pit"]["fields"][1]["formula"] = "where(ore, 40, 0)"
        if option == "2":
            spec["materials"], spec["processes"] = spec["materials"][:2], [p for p in spec["processes"] if p["id"] != "sc"]
        value, r = best(spec)
        a = total(r, "made", "A")
        assert a > 0 and np.isclose(total(r, "contents", "materials", "A", "fe"), 0.4 * a)
        assert np.isclose(total(r, "made", "B"), b * a) and np.isclose(total(r, "contents", "materials", "B", "fe"), b_fe * 0.4 * a)
        assert np.isclose(total(r, "contents", "sinks", "port", "fe"), b_fe * 0.4 * a)
        if c:
            assert np.isclose(total(r, "made", "C"), c * a) and np.isclose(total(r, "contents", "materials", "C", "fe"), c_fe * 0.4 * a)
        assert np.isclose(sum(r["discounted_value"]), value, rtol=1e-4) and np.isclose(r["value"], value, rtol=1e-4)
        money = np.array(r["pit_value"]) + np.array(r["network_value"])
        assert np.allclose(money * 1.1 ** -np.arange(4.0), r["discounted_value"], rtol=1e-4, atol=1)


def test_contents_block_choice(home):
    """Each block picks its option: the same as one path per option, by hand."""
    value, r = best(fe_problem())
    assert np.isclose(value, best(by_hand([OPTION1, OPTION2]))[0], rtol=1e-7)
    assert total(r, "processes", "o1") > 1 and total(r, "processes", "o2") > 1  # both are worth using
    assert value > best(by_hand([OPTION1]))[0] + 1 and value > best(by_hand([OPTION2]))[0] + 1
    p, _ = compiled(fe_problem())
    assert p.names == ["Waste dump", "Plant feed 1: Option 1", "Plant feed 1: Option 2"]
    # The route's split adds up: B is what both options make of it.
    assert np.isclose(total(r, "made", "B"), 0.5 * total(r, "processes", "o1") + 0.8 * total(r, "processes", "o2"))
    assert np.isclose(total(r, "made", "A"), total(r, "processes", "o1") + total(r, "processes", "o2"))


def test_contents_costs(home):
    """Cost and resource use per unit of content, and tonnes made from it."""
    spec = fe_problem()
    spec["processes"][0].update(value_per={"fe": -30}, use_per={"r2": {"fe": 5}})
    spec["processes"][1].update(outputs={"B": 0}, rates={"B": {"": {"fe": 1.5}, "fe": {"fe": 1}}})
    hand = by_hand([OPTION1 + " - 30 * fe", "-20 * 100 + 1.5 * fe * (10 - 2) + fe * 200"])
    hand["destinations"][1]["use"] = {**hand["destinations"][1]["use"], "r2": f"{hand['destinations'][1]['use']['r2']} + 5 * fe"}
    value, r = best(spec)
    assert np.isclose(value, best(hand)[0], rtol=1e-7) and total(r, "processes", "o2") > 0
    assert max(r["resources"]["r2"]) <= 8000 * (1 + 1e-6)


def test_contents_chain(home):
    """A second choice further on: C is sold, or leached into B."""
    spec = fe_problem()
    spec["processes"].append(dict(id="leach", name="Leach", input="C", outputs={"B": 0.4}, sinks={}, value=-3, use={}, limit=None,
                                  rates={"B": {"fe": {"fe": 0.9}}}))
    leached = "50 * (10 - 2) + 0.5 * fe * 200 + 30 * -3 + 12 * (10 - 2) + 0.9 * 0.125 * fe * 200"
    value, r = best(spec)
    assert np.isclose(value, best(by_hand([OPTION1, leached, OPTION2]))[0], rtol=1e-7) and total(r, "processes", "leach") > 0
    assert compiled(spec)[0].profit.shape[1] == 4
    # A limit on a step in the middle of a route.
    spec["processes"][-1]["limit"] = 5
    limited, r = best(spec)
    assert limited < value and max(r["processes"]["leach"]) <= 5 + 1e-6


def test_contents_transport(home):
    """Ways that differ only per tonne share a mixture, and steps that say
    nothing of a content keep its grade."""
    spec = fe_problem()
    rail = dict(id="rail", name="Rail", unit="t", capacity=0)
    spec["materials"].append(rail)
    truck = dict(input="B", sinks={}, use={}, limit=None)
    spec["processes"][2]["input"] = "rail"
    spec["processes"] += [dict(truck, id="t1", name="Truck", outputs={"rail": 1}, value=-1),
                          dict(truck, id="t2", name="Belt", outputs={"rail": 1}, value=0, limit=100)]
    value, r = best(spec)
    assert compiled(spec)[0].profit.shape[1] == 3
    assert max(r["processes"]["t2"]) <= 100 + 1e-6 and total(r, "processes", "t1") > 0
    assert np.isclose(total(r, "contents", "sinks", "port", "fe"), total(r, "contents", "materials", "B", "fe"))
    spec["processes"][-1]["limit"] = None
    assert np.isclose(best(spec)[0], best(fe_problem())[0], rtol=1e-7)
    # Losing some Fe on the way makes them different.
    spec["processes"][-1]["rates"] = {"rail": {"fe": {"fe": 0.9}}}
    assert compiled(spec)[0].profit.shape[1] == 5


def test_contents_pile(home):
    """Past a stockpile a tonne holds what was asked, and clones share limits."""
    values = {}
    for how in (None, "lowest", "average", "highest", 0.1, 0.3):
        spec = fe_problem(stored=True)
        spec["materials"][0]["contents"] = {"fe": how}
        values[how], r = best(spec)
        fe = {None: 0.1, "lowest": 0.1, "highest": 0.5}.get(how, how)
        if how == "average":
            fe = r["contents"]["piles"]["A"]["fe"]
            assert 0.1 < fe < 0.5
        assert compiled(spec)[0].profit.shape[1] == 2
        assert np.isclose(r["contents"]["piles"]["A"]["fe"], fe)
        o1, o2 = total(r, "processes", "o1"), total(r, "processes", "o2")
        assert np.isclose(total(r, "contents", "materials", "B", "fe"), fe * (0.5 * o1 + o2), rtol=1e-4, atol=0.1)
    assert np.isclose(values[None], values["lowest"]) and np.isclose(values[0.1], values["lowest"])
    assert values["lowest"] < values["average"] < values["highest"]

    # Reclaim into a choice: A pile -> feed F -> the options.
    spec = fe_problem(stored=True)
    spec["materials"][0]["contents"] = {"fe": "highest"}
    spec["materials"].append(dict(id="F", name="F", unit="t", capacity=0))
    for p in spec["processes"][:2]:
        p["input"] = "F"
    spec["processes"].append(dict(id="rec", name="Reclaim", input="A", outputs={"F": 1}, sinks={}, value=0, use={}, limit=None))
    assert np.isclose(best(spec)[0], values["highest"], rtol=1e-7)
    spec["processes"][0]["limit"] = 150
    spec["processes"][-1]["limit"] = 250
    p, _ = compiled(spec)
    assert sorted(q.name for q in p.network.processes if q.name.startswith("Reclaim")) == ["Reclaim: Option 1", "Reclaim: Option 2"]
    _, r = best(spec)
    assert max(r["processes"]["rec"]) <= 250 + 1e-6 and max(r["processes"]["o1"]) <= 150 + 1e-6 and total(r, "processes", "rec") > 0
    assert len(r["resources"]) == len(spec["resources"])


def journeys_of(spec):
    """``{journey: tonnes of rock}`` of the LP's solution, and the report."""
    from scipy.optimize import linprog

    from motherlode import bz_network, journeys, minelib

    p, _ = compiled(spec)
    arcs = minelib.read_precedence(paths.minelib_data() / "tiny" / "tiny.prec", 75)
    lp = bz_network.build_network_lp(p.profit, arcs, p.uses, p.lower, p.upper, p.discount, p.network)
    full = lp.full_lp()
    found = linprog(full.c, A_ub=full.A_ineq, b_ub=full.b_ineq, bounds=np.c_[full.lower_bounds, full.upper_bounds], method="highs")
    names = {k: {d["id"]: d["name"] for d in spec[k]} for k in ("destinations", "sinks")}
    z, u = found.x[:lp.n], found.x[lp.n:]
    report = journeys.journeys(p, lp, z, u, names, top=50)
    out = {" > ".join(name or kind for kind, name in j["steps"]): j["tonnes"] for j in report["shown"]}
    assert len(out) == len(report["shown"]) <= 50
    # Every dug block's own journeys, against the paths it was sent down.
    dug = np.flatnonzero(lp.dug_by(z)[-1] > 1e-3)
    assert len(report["most"]) == len(report["takes"]) == len(dug)
    for b, most, takes in zip(dug, report["most"], report["takes"]):
        journey = report["shown"][most]
        assert takes >> most & 1 and any(lp.sent(z)[:, e, b].sum() > 1e-6 for e in journey["routes"])
    return out, report, lp.flows(u)


def test_journeys(home):
    """The rock on every journey from the pit to a sink."""
    # No contents: the mixture is split, and passes a stockpile.
    found, report, x = journeys_of(sink_problem(split=True, move=False))
    assert not report["shared"] and np.isclose(sum(found.values()), report["total"], rtol=1e-4)
    for name, p in (("Ship > Port", 0), ("Ship away > Other port", 1)):
        assert np.isclose(sum(r for j, r in found.items() if j.endswith(name)), x[p].sum(), rtol=1e-3, atol=1)
    found, report, x = journeys_of(sink_problem(stored=True, move=True))
    shipped = sum(r for j, r in found.items() if j.endswith("Ore > Truck > Ore at rail > Ship > Port"))
    assert shipped > 0 and np.isclose(shipped, x[0].sum(), rtol=1e-3)
    assert np.isclose(sum(found.values()), report["total"], rtol=1e-4)
    assert any(("stockpile", "Ore") in j["steps"] for j in report["shown"])

    # Contents: each block's options show, and two products make two journeys.
    # A block is 1000 t of rock and 100 t of ore.
    found, report, x = journeys_of(fe_problem())
    start = "Plant feed 1 > A > "
    b, c = found[start + "Option 1 > B > Sell B > Port"], found[start + "Option 1 > C > Sell C > Yard"]
    assert report["shared"] and np.isclose(b, c) and np.isclose(b, 10 * x[0].sum(), rtol=1e-3)
    assert np.isclose(found[start + "Option 2 > B > Sell B > Port"], 10 * x[1].sum(), rtol=1e-3)
    assert np.isclose(sum(found.values()) - c, report["total"], rtol=1e-4)

    # A choice further on, a mixture followed through two ways, and a choice
    # after a stockpile.
    spec = fe_problem()
    spec["processes"].append(dict(id="leach", name="Leach", input="C", outputs={"B": 0.4}, sinks={}, value=-3, use={}, limit=None,
                                  rates={"B": {"fe": {"fe": 0.9}}}))
    found, report, x = journeys_of(spec)
    leached = found[start + "Option 1 > C > Leach > B > Sell B > Port"]
    assert leached > 0 and np.isclose(leached, 10 * x[-1].sum() / 0.3, rtol=1e-3)  # 0.3 t of C per tonne of ore
    spec = fe_problem()
    spec["materials"].append(dict(id="rail", name="Rail", unit="t", capacity=0))
    truck = dict(input="B", sinks={}, use={}, limit=None)
    spec["processes"][2]["input"] = "rail"
    spec["processes"] += [dict(truck, id="t1", name="Truck", outputs={"rail": 1}, value=-1),
                          dict(truck, id="t2", name="Belt", outputs={"rail": 1}, value=0, limit=100)]
    found, report, x = journeys_of(spec)
    assert any(j.endswith("B > Truck > Rail > Sell B > Port") for j in found)
    assert any(j.endswith("B > Belt > Rail > Sell B > Port") for j in found)
    spec = fe_problem(stored=True)
    spec["materials"][0]["contents"] = {"fe": "highest"}
    spec["materials"].append(dict(id="F", name="F", unit="t", capacity=0))
    for p in spec["processes"][:2]:
        p["input"] = "F"
    spec["processes"].append(dict(id="rec", name="Reclaim", input="A", outputs={"F": 1}, sinks={}, value=0, use={}, limit=None))
    spec["processes"][0]["limit"] = 150
    found, report, x = journeys_of(spec)
    for option in (1, 2):
        taken = [r for j, r in found.items() if j.startswith(f"{start}Reclaim > F > Option {option} > B")]
        assert len(taken) <= 1 and np.isclose(sum(taken), 10 * x[option - 1].sum(), rtol=1e-3, atol=10)

    # Material going round in a loop: the journeys end.
    spec = sink_problem(move=True)
    spec["blends"] = []
    spec["processes"].append(dict(id="back", name="Send back", input="m2", outputs={"m1": 0.5}, sinks={}, value=1000, use={}, limit=100))
    found, report, x = journeys_of(spec)
    assert x[-1].sum() > 0 and all(j.count("Truck") <= 1 for j in found)
    assert np.isclose(sum(found.values()), report["total"], rtol=1e-3)


def test_contents_target(home):
    """A grade target on a content, in the LP and the schedule."""
    spec = fe_problem()
    free = solved(home, spec, "free")
    target = dict(id="g1", name="Port Fe", content="fe", lower=0.55, upper=None, destinations=[], processes={}, sinks=["port"])
    spec["blends"] = [target]
    tight = solved(home, spec, "tight")
    for stage in ("lp", "schedule"):
        r = tight[stage]
        tonnes, fe = np.array(r["sinks"]["port"]), np.array(r["contents"]["sinks"]["port"]["fe"])
        assert tonnes.sum() > 0 and (fe >= 0.55 * tonnes - 0.01 * tonnes.max()).all()
        assert np.allclose(r["blends"][0]["tonnes"], tonnes, atol=0.5)
        assert (np.array(free[stage]["contents"]["sinks"]["port"]["fe"]) < 0.54 * np.array(free[stage]["sinks"]["port"])).any()
        a, b = r["contents"]["materials"]["A"]["fe"], r["contents"]["materials"]["B"]["fe"]
        assert sum(b) <= sum(a) + 0.1
    assert tight["lp"]["bound"] < free["lp"]["bound"]
    assert np.isclose(free["lp"]["bound"], best(fe_problem())[0], rtol=1e-4)
    assert tight["schedule"]["value"] <= tight["lp"]["bound"] * (1 + 1e-6)
    # It can be on what a step takes, and reports the grade without limits.
    spec["blends"] = [dict(target, lower=0.35, sinks=[], processes={"o1": "worst"})]
    r = best(spec)[1]
    assert all(g is None or g >= 0.35 - 1e-6 for g in r["blends"][0]["grade"])
    # A minimum on a pile counted at its highest is pointed out.
    spec = fe_problem(stored=True)
    spec["blends"], spec["materials"][0]["contents"] = [target], {"fe": "highest"}
    assert any("may not really be met" in m for m in compiled(spec)[1])
    spec["materials"][0]["contents"] = {}
    assert not any("may not really be met" in m for m in compiled(spec)[1])


def test_contents_build(home):
    """A processing step that has to be built first."""
    spec = fe_problem()
    spec["resources"].append(dict(id="r3", name="Mill 2", unit="t", lower=None, upper=0, box=False))
    spec["processes"][1].update(use={"r3": 1}, value=0)
    spec["investments"] = [dict(id="i1", name="Mill 2", resource="r3", added=400, capex=3000, first=2, last=3)]
    r = solved(home, spec, "build")["schedule"]
    used, built = r["processes"]["o2"], r["builds"]["i1"]
    assert sum(built) == 1 and sum(used) > 0 and not any(used[:built.index(1)]) and max(used) <= 400 + 0.1


def test_contents_unused(home):
    """Contents nothing depends on change nothing."""
    spec = sink_problem(lower=3.5, split=True)
    value = best(spec)[0]
    spec["contents"] = [dict(id="fe", name="Fe", unit="t")]
    spec["outputs"][0]["carries"] = {"fe": "x"}
    assert np.isclose(best(spec)[0], value, rtol=1e-9) and compiled(spec)[0].profit.shape[1] == 2


def test_contents_errors(home):
    def says(change, level="error"):
        spec = fe_problem()
        change(spec)
        return " | ".join(i["message"] for i in network_spec.compile_problem(spec, network_spec.load_pit("tiny"))[1] if i["level"] == level)

    def loop(spec):
        spec["processes"].append(dict(id="back", name="Back", input="C", outputs={"A": 0.5}, sinks={}, value=0, use={}, limit=None))

    def negative(spec):
        spec["processes"][0]["rates"]["B"][""] = {"fe": -2}

    def many(spec):
        for i in range(70):
            spec["processes"].append(dict(spec["processes"][0], id=f"x{i}", name=f"X{i}", value_per={"fe": i + 1}))

    def unsaid(spec):
        spec["processes"][0]["rates"] = {"B": {"": {"fe": 1}}}

    def more(spec):
        spec["processes"][0]["rates"]["B"]["fe"] = {"fe": 1}

    def no_tonnes(spec):
        spec["outputs"][0]["carries"]["fe"] = "1"

    def formula_target(spec):
        spec["processes"][1]["rates"]["B"][""] = {"fe": 1}
        spec["blends"] = [dict(id="g", name="G", lower=1, grade="fe", tonnes="1", sinks=["port"], destinations=[], processes={})]

    assert "in a loop" in says(loop)
    assert "negative amount of tonnes in B for" in says(negative)
    assert "combinations" in says(many)
    assert "say how much Fe" in says(unsaid)
    assert "times the Fe it takes" in says(more, "warning")
    assert "make no tonnes" in says(no_tonnes)
    assert "has to be a content" in says(formula_target)
    with pytest.raises(ValueError, match="must be a table"):
        network_spec.check_shape({**fe_problem(), "processes": [dict(id="p", rates={"B": 3})]})


def random_problem(seed, *extras):
    """A random mine of 5 x 5 x 4 blocks, mostly waste: a plant making
    concentrate to sell or stockpile, and tailings to dump. ``extras`` adds
    limits that digging more can help with."""
    from motherlode import bz_network as bzn

    rng, T, n = np.random.default_rng(seed), 3, 100
    at = np.array([(z, y, x) for z in range(4) for y in range(5) for x in range(5)])
    arcs = np.array([(b, a) for b in range(n) for a in range(n)
                     if at[b, 0] - at[a, 0] == 1 and abs(at[b, 1:] - at[a, 1:]).max() <= 1])
    metal = np.where(rng.random(n) < 0.15, rng.uniform(0, 14, n), rng.uniform(0, 0.8, n))
    ratio = rng.uniform(0, 1, n)
    tonnes = np.ones(n)
    profit = np.column_stack([-tonnes, -2 * tonnes])  # waste, plant
    uses = [np.vstack([tonnes, 0 * tonnes, 0 * tonnes]), np.vstack([tonnes, tonnes, 0 * tonnes])]
    upper = np.array([[15.0] * T, [6.0] * T, [0.0] * T])
    lower = np.full_like(upper, -np.inf)
    net = bzn.Network(
        [bzn.Material("concentrate"), bzn.Material("tailings"), bzn.Material("pile", capacity=20.0 if seed % 2 else np.inf)],
        [bzn.Output(1, 0, metal), bzn.Output(1, 1, 0.5 * tonnes)],
        [bzn.Process("sell", 0, value=1.5, limit=10.0), bzn.Process("store", 0, {2: 0.9}, value=-0.1),
         bzn.Process("sell later", 2, value=1.6, use=np.array([0.0, 0.1, 0.0])), bzn.Process("dump", 1, value=-0.2)])
    if "target" in extras:
        net.blends.append(bzn.NetworkBlend("plant feed", [(1, ratio, tonnes)], [], 0.65, np.inf))
    if "minimum" in extras:
        lower[1] = [2.0, 0.0, 1.0]
    if "ratio" in extras:
        uses[1][2] = rng.uniform(-0.4, 0.6, n)
    if "step" in extras:  # a step that makes room in the plant
        net.processes[3].use = np.array([0.0, -0.5, 0.0])
    return profit, uses, lower, upper, 1.1 ** -np.arange(T), net, arcs


def lp_value(profit, uses, lower, upper, discount, net, arcs):
    from scipy.optimize import linprog

    from motherlode import bz_network

    full = bz_network.build_network_lp(profit, arcs, uses, lower, upper, discount, net).full_lp()
    found = linprog(full.c, A_ub=full.A_ineq, b_ub=full.b_ineq, bounds=np.c_[full.lower_bounds, full.upper_bounds], method="highs")
    assert found.status in (0, 2), found.message
    return -found.fun if found.status == 0 else None


@pytest.mark.parametrize("extras", [(), ("target",), ("minimum",), ("ratio",), ("step",), ("target", "ratio", "step")])
def test_pit_limit(extras):
    """Leaving out the blocks that can never pay doesn't change the best
    value, whatever kind of limits there are."""
    from motherlode import pit_limit

    left_out, solved = 0, 0
    for seed in range(8):
        problem = random_problem(seed, *extras)
        profit, uses, lower, upper, discount, net, arcs = problem
        limit = pit_limit.find(*problem, "ortools")
        keep = limit.keep
        assert keep[arcs[keep[arcs[:, 0]], 1]].all()  # nothing kept needs a block that isn't
        cut = network_spec.Problem(profit, uses, lower, upper, discount, net, [], profit[:, 0], None, "", profit,
                                   path_profit=profit).only(keep)
        whole = lp_value(*problem)
        some = lp_value(cut.profit, cut.uses, lower, upper, discount, cut.network, pit_limit.renumber(arcs, keep))
        assert (whole is None) == (some is None)
        if whole is not None:
            assert np.isclose(whole, some, rtol=1e-7, atol=1e-7)
            solved += whole > 1
        left_out += np.count_nonzero(~keep)
    assert solved >= 3
    if "minimum" not in extras and "step" not in extras:  # those can need every block
        assert left_out > 100


def test_pit_limit_refused():
    """Where a block's most isn't known, or waiting pays, all blocks stay."""
    from motherlode import bz_network as bzn
    from motherlode import pit_limit

    *rest, discount, net, arcs = random_problem(0)
    assert "negative" in pit_limit.find(*rest, 1 / discount, net, arcs, "ortools").why
    net.processes.append(bzn.Process("loop", 2, {0: 1.2}, limit=5.0))
    limit = pit_limit.find(*rest, discount, net, arcs, "ortools")
    assert "loop" in limit.why and limit.keep.all()


def test_pit_limit_solve(home):
    """A whole solve with the blocks left out and without, the first with
    contents followed and a target on them."""
    poor = fe_problem()
    poor["pit"]["fields"][0]["formula"] = "(c1 > 0) * (x < 2)"
    poor["blends"] = [dict(id="g", name="Fe", lower=0.2, upper=None, content="fe", destinations=[], processes={}, sinks=["port"])]
    poor["sinks"][0]["pays"]["fe"] = 1000  # so that digging pays
    sink, pile = sink_problem(lower=1.5), sink_problem(lower=1.2, stored=True)
    pile["blends"][0]["counts"] = {"p1": "average"}
    for spec in (sink, pile):  # ore on one side only
        spec["outputs"][0]["yield"] = "where((c1 > 0) * (x < 2), 1000, 0)"
    for name, spec in (("contents", poor), ("sink", sink), ("pile", pile)):
        values = {}
        for on in (True, False):
            spec["solve"].update(pit_limit=on, schedule=True)
            stages = solved(home, spec, f"{name}{on}")
            pit = json.loads((home / "runs" / f"{name}{on}" / "result.json").read_text())["pit"]
            values[on] = stages["lp"]["value"]
            assert 0 < stages["schedule"]["value"] <= stages["schedule"]["bound"] * (1 + 1e-6)
            if on:
                assert pit["why"] is None and pit["kept"] < pit["blocks"] == 75
            else:
                assert pit is None
        assert np.isclose(values[True], values[False], rtol=1e-4)


def test_pit_solver(home, monkeypatch):
    """Automatic uses the graphics card if it works, and otherwise OR-Tools."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    assert spec["solve"]["max_flow"] == "auto"
    spec["solve"].update(highs="never", schedule=False)
    bound = {}
    for name, hidden in (("any", False), ("none", True)):
        if hidden:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        bound[name] = solved(home, spec, name)["lp"]["bound"]
    assert np.isclose(bound["any"], bound["none"], rtol=1e-4)


def test_pit_solver_fallback(monkeypatch):
    """No room on the graphics card: OR-Tools solves it."""
    from motherlode import bz

    class Full:
        def __init__(self, *_, **__):
            raise MemoryError("no room")

    monkeypatch.setattr(bz, "gpu_problem", lambda: None)
    monkeypatch.setattr(bz, "GPUMaxClosure", Full)
    with pytest.raises(MemoryError):
        bz.max_flow_closure("gpu", 2, np.array([[0, 1]]))
    solver = bz.max_flow_closure("auto", 2, np.array([[0, 1]]))
    assert solver(np.array([3.0, -1.0]))[0].tolist() == [True, True]
    solver.close()


def optional_plant(capex, only=False):
    """The tiny mine with a second, better plant to build, or (``only``) with
    its own plant to build."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    spec["solve"].update(highs="never")
    plant = next(d for d in spec["destinations"] if "r2" in d["use"])
    if only:
        resource = next(r for r in spec["resources"] if r["id"] == "r2")
        resource["upper"] = 0
    else:
        resource = dict(id="r3", name="Second plant", unit="t", lower=None, upper=0, box=False)
        spec["resources"].append(resource)
        spec["destinations"].append(dict(id="d3", name="Second plant", profit=f"({plant['profit']}) * 1.1",
                                         use={"r1": plant["use"]["r1"], "r3": "1000"}))
    spec["investments"].append(dict(id="i1", name="Build", resource=resource["id"], added=8000, capex=capex,
                                    first=2, last=3))
    return spec


def solved(home, spec, name):
    (home / f"{name}.json").write_text(json.dumps(spec))
    done = subprocess.run([sys.executable, "-m", "motherlode", "solve", f"{name}.json"], cwd=home,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads((home / "runs" / name / "result.json").read_text())["stages"]


def test_master_device(home):
    """The master's device: all of its work runs there, and only its work."""
    jax = pytest.importorskip("jax")

    from motherlode import bz

    cpu = jax.devices("cpu")[0]  # JAX has no graphics card here
    assert bz.master_device("auto") is None and bz.master_device("cpu") is None
    with pytest.raises(ValueError, match="unknown"):
        bz.master_device("abacus")
    before = jax.config.jax_default_device
    with bz.jax_device(cpu):
        assert jax.config.jax_default_device == cpu
        with bz.jax_device(None):
            assert jax.config.jax_default_device == cpu
    with pytest.raises(KeyError), bz.jax_device(cpu):
        raise KeyError
    assert jax.config.jax_default_device == before

    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    assert spec["solve"]["master"] == "auto"
    values, said = {}, {}
    for master in ("auto", "cpu", "gpu", "abacus"):  # JAX has no graphics card here
        spec["solve"].update(master=master, schedule=False, highs="never", max_flow="ortools")
        (home / "m.json").write_text(json.dumps(spec))
        done = subprocess.run([sys.executable, "-m", "motherlode", "solve", "m.json", master], cwd=home,
                              capture_output=True, text=True, timeout=600)
        said[master] = done.stdout + done.stderr
        if done.returncode == 0:
            values[master] = json.loads((home / master / "result.json").read_text())["stages"]["lp"]["value"]
    assert list(values) == ["auto", "cpu"] and np.isclose(values["auto"], values["cpu"], rtol=1e-4), said
    assert "HiGHS on the processor" in said["cpu"]
    assert "no graphics card" in said["gpu"] and "Traceback" not in said["gpu"] + said["abacus"]


def test_optional_destination(home):
    """A destination that has to be built: built if cheap, never if dear, and
    not used before it is."""
    cheap = solved(home, optional_plant(2000), "cheap")["schedule"]
    built = cheap["builds"]["i1"]
    sent = cheap["destinations"]["d3"]
    assert sum(built) == 1 and built[0] == built[3] == 0
    assert sum(sent) > 0 and not any(sent[:built.index(1)])

    dear = solved(home, optional_plant(1e7), "dear")["schedule"]
    assert not any(dear["builds"]["i1"]) and not any(dear["destinations"]["d3"])
    # Never built, it must not get in the way of the rest of the schedule.
    assert dear["value"] > 0.75 * dear["bound"]
    assert cheap["value"] > dear["value"]

    # Nothing is worth digging.
    nothing = solved(home, optional_plant(1e7, only=True), "nothing")["schedule"]
    assert nothing["value"] == 0 and not any(nothing["mined"])


def test_rounding_before_opening():
    """A block the LP splits between an open plant and one that opens later
    needn't wait for the opening: it can go to the open plant before."""
    from motherlode import rounding

    T, profit = 3, np.array([[5.0, 6.0], [5.0, 6.0]])
    uses = [np.array([[1.0, 1.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 1.0]])]
    upper = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    sent = np.zeros((T, 2, 2))
    sent[0, 0, 0], sent[2, 1, 0] = 0.5, 0.5  # block 0: half now, half when the second plant opens
    sent[1, 0, 1], sent[2, 1, 1] = 0.5, 0.5
    mix, mixes, phase, _ = rounding.destination_mix(sent, profit, uses, upper)
    assert phase[0] == phase[1] != phase[2]
    assert np.allclose(mixes[phase[0]], [[1, 0], [1, 0]]) and np.allclose(mixes[phase[2]], [[0, 1], [0, 1]])
    schedule = rounding.best_schedule(
        np.cumsum(sent.sum(axis=1), axis=0), sent, profit, uses, np.full((2, T), -np.inf), upper,
        0.5 ** np.arange(T), np.zeros((0, 2), dtype=np.int64), np.zeros(2), log=None)
    assert sorted(schedule.period) == [0, 1]
    assert np.allclose(schedule.split[:, 0], 1)


def test_destination_open_early(home):
    """Blocks that use none of what is built are pointed out."""
    pit = network_spec.load_pit("tiny")
    spec = optional_plant(2000)
    warnings = lambda: [i["message"] for i in network_spec.compile_problem(spec, pit)[1] if "before it is built" in i["message"]]  # noqa: E731
    assert not warnings()
    spec["destinations"][-1]["use"]["r3"] = "where(z > 1, 1000, 0)"
    assert len(warnings()) == 1


def pit_files(home):
    folder = home / "data" / "minelib" / "tiny"
    return {e: (folder / f"tiny{e}").read_bytes() for e in (".blocks", ".prec", ".pcpsp")}


def add(files, name="mine", upload="0" * 32):
    """Upload {file name: contents} and make them a pit."""
    from motherlode import add_pit

    for file, data in files.items():
        add_pit.receive(upload, file, io.BytesIO(data), len(data))
    return add_pit.finish(upload, name)


def zipped(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def test_add_pit(home):
    """Plain files, zip files in folders, and no model."""
    files = pit_files(home)
    out = add({f"Any Name{e}": data for e, data in files.items()})
    assert out["name"] == "mine" and out["blocks"] == 75 and out["model"] and out["periods"] == 4 and not out["warnings"]
    pit = network_spec.load_pit("mine")
    assert np.array_equal(pit.model.profit, network_spec.load_pit("tiny").model.profit)

    archive = zipped({"x/mine.blocks": files[".blocks"], "../../evil.prec": files[".prec"], "readme.txt": b"hello",
                      "/abs/mine.pcpsp": files[".pcpsp"]})
    assert add({"mine.files.zip": archive}, "zipped")["model"]
    assert sorted(f.name for f in (home / "data/minelib/zipped").iterdir()) == ["zipped.blocks", "zipped.pcpsp", "zipped.prec"]
    assert not list(home.rglob("evil*"))

    out = add({"a.blocks": files[".blocks"], "a.prec": files[".prec"]}, "bare")
    assert not out["model"] and "Blank" in out["warnings"][0]
    assert {i["name"] for i in network_spec.list_instances()} == {"tiny", "mine", "zipped", "bare"}

    # z counting downwards.
    flipped = "\n".join(" ".join([*p[:3], str(9 - int(p[3])), *p[4:]]) for p in map(str.split, files[".blocks"].decode().splitlines()))
    assert "downwards" in add({"a.blocks": flipped.encode(), "a.prec": files[".prec"]}, "down")["warnings"][0]


@pytest.mark.parametrize("change, says", [
    ({".prec": None}, "The .prec file is missing"),
    ({".blocks": None}, "The .blocks file is missing"),
    ({".blocks": b"0 0 0\n"}, "The .blocks file, line 1"),
    ({".blocks": b"0 0 0 zero\n"}, "The .blocks file can't be read"),
    ({".blocks": b"0 0 0 nan\n"}, "isn't a number"),
    ({".blocks": b"\xff\xfe\x00"}, "isn't a text file"),
    ({".blocks": b"5 0 0 1\n"}, "block ids are not"),
    ({".prec": b"0 1 9999\n"}, "out of range"),
    ({".prec": b"0 -2 1\n"}, "negative number"),
    ({".prec": b"0 1 1\n1 1 0\n"}, "in a circle"),
    ({".prec": b"0 1 0\n"}, "in a circle"),
    ({".prec": b"these are not numbers\n"}, "The .prec file"),
    ({".pcpsp": b"TYPE: PCPSP\n"}, "The .pcpsp file can't be read"),
    ({".pcpsp": b"NAME: a\nTYPE: CPIT\nNBLOCKS: 0\n"}, "another kind of problem"),
    ({".pcpsp": b"NAME: a\nTYPE: PCPSP\nNBLOCKS: 1\nOBJECTIVE_FUNCTION:\n0 5\n"}, "same pit"),
    ({".zip": b"not a zip"}, "can't be unpacked"),
    ({".zip": zipped({"notes.txt": b"hi"})}, "no MineLib files"),
    ({".exe": b"x"}, "isn't a MineLib file"),
])
def test_add_pit_refused(home, change, says):
    """Files that can't be used are explained, and leave nothing behind."""
    files = {f"a{e}": d for e, d in {**pit_files(home), **change}.items() if d is not None}
    with pytest.raises(ValueError, match=re.escape(says)):
        add(files)
    assert sorted(f.name for f in (home / "data/minelib").iterdir() if f.name != ".adding") == ["tiny"]
    assert not list((home / "data/minelib/.adding").glob("*"))


def test_add_pit_names(home, monkeypatch):
    from motherlode import add_pit

    files = {f"a{e}": d for e, d in pit_files(home).items()}
    with pytest.raises(ValueError, match="already a pit"):
        add(files, "TINY")
    with pytest.raises(ValueError, match="two .blocks"):
        add({**files, "b.blocks": files["a.blocks"]})
    with pytest.raises(ValueError, match="Bad upload"):
        add(files, upload="../../../etc")
    # Cancelled before the check, and while it is being checked.
    add_pit.receive("2" * 32, "a.blocks", io.BytesIO(files["a.blocks"]), len(files["a.blocks"]))
    add_pit.cancel("2" * 32)
    with pytest.raises(ValueError, match="No files arrived"):
        add_pit.finish("2" * 32, "gone")
    check = add_pit._check
    monkeypatch.setattr(add_pit, "_check", lambda folder: (add_pit.cancel("0" * 32), check(folder))[1])
    assert add(files, "late")["blocks"] == 75
    assert network_spec.load_pit("late").num_blocks == 75
    with pytest.raises(ValueError, match="stopped part way"):
        add_pit.receive("1" * 32, "a.blocks", io.BytesIO(b"short"), 100)


def test_page(home):
    """The command serves the page, all its files, and the mine."""
    port = 18765
    server = subprocess.Popen([sys.executable, "-m", "motherlode", "--no-browser", "--port", str(port)],
                              stdout=subprocess.DEVNULL, env=os.environ)
    get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60).read().decode()  # noqa: E731
    try:
        for _ in range(100):
            try:
                page = get("/")
                break
            except OSError:
                time.sleep(0.2)
        for name in ("style.css", "core.js", "draw.js", "panels.js", "results.js", "main.js"):
            assert f"/studio/{name}" in page and get(f"/studio/{name}")
        assert [i["name"] for i in json.loads(get("/api/instances"))["instances"]] == ["tiny"]

        def post(path, body, kind="application/json", **headers):
            request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body, {"Content-Type": kind, **headers})
            try:
                with urllib.request.urlopen(request, timeout=60) as answer:
                    return answer.status, json.loads(answer.read())
            except urllib.error.HTTPError as error:
                return error.code, json.loads(error.read())

        upload = "a" * 32
        for ending, data in pit_files(home).items():
            path = f"/api/pit/upload?upload={upload}&file=x{ending}"
            assert post(path, data, "text/plain")[0] == 415
            assert post(path, data, "application/octet-stream", Origin="http://evil.example")[0] == 403
            assert post(path, data, "application/octet-stream") == (200, {})
        assert post("/api/pit/add", json.dumps(dict(upload=upload, name="../up")).encode())[0] == 400
        status, out = post("/api/pit/add", json.dumps(dict(upload=upload, name="sent")).encode())
        assert status == 200 and out["blocks"] == 75
        assert {i["name"] for i in json.loads(get("/api/instances"))["instances"]} == {"tiny", "sent"}
    finally:
        server.terminate()
        server.wait(20)


def test_cupdlpx_master():
    """cuPDLPx gives HiGHS' solution and duals."""
    pytest.importorskip("cupdlpx")
    from motherlode import bz, linear

    try:
        bz.master_device("cupdlpx")
    except ValueError as error:
        pytest.skip(str(error))
    lp = linear.LP(np.array([-1.0, -1.0]), None, None, sp.csr_matrix([[1.0, 2.0], [3.0, 1.0]]),
                   np.array([4.0, 6.0]), np.zeros(2), np.full(2, np.inf))
    info = {}
    solution = bz.solve_lp(lp, device="cupdlpx", info=info, max_seconds=60)
    assert info == {"winner": "cupdlpx", "raced": False}
    np.testing.assert_allclose(solution.primal, [1.6, 1.2], atol=1e-4)
    np.testing.assert_allclose(solution.dual_ineq, [0.4, 0.2], atol=1e-4)
