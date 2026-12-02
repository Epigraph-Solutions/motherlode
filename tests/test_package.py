"""Checks that the installed program works, on a mine small enough to write here."""

import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

from mine_planning import network_spec, paths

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
    monkeypatch.setenv("MINE_PLANNING_HOME", str(tmp_path))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    return tmp_path


def test_home_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("MINE_PLANNING_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.home() == paths.Path.home() / "mine-planning"
    (tmp_path / "data" / "minelib").mkdir(parents=True)
    assert paths.home() == tmp_path


def test_solve(home):
    """The command solves a problem and rounds it, in every helper process."""
    spec = network_spec.TEMPLATES["plain"](network_spec.load_pit("tiny"))
    spec["solve"].update(restarts=2, highs="always")
    (home / "tiny.json").write_text(json.dumps(spec))
    done = subprocess.run([sys.executable, "-m", "mine_planning", "solve", "tiny.json"], cwd=home,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    stages = json.loads((home / "runs" / "tiny" / "result.json").read_text())["stages"]
    lp, schedule = stages["lp"], stages["schedule"]
    assert 0 < schedule["value"] <= lp["bound"] * (1 + 1e-6)
    assert np.isclose(lp["value"], lp["bound"], rtol=1e-4)
    assert (home / "runs" / "tiny" / "schedule.html").is_file()


def test_page(home):
    """The command serves the page, all its files, and the mine."""
    port = 18765
    server = subprocess.Popen([sys.executable, "-m", "mine_planning", "--no-browser", "--port", str(port)],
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
