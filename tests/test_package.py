"""Checks that the installed program works, on a mine small enough to write here."""

import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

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
    finally:
        server.terminate()
        server.wait(20)
