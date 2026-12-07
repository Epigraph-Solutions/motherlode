# Motherlode

![Motherlode logo](https://raw.githubusercontent.com/Epigraph-Solutions/motherlode/main/motherlode_logo.png)

Plans open-pit mines: which blocks to dig, when, and where to send them. It can
model stockpiles, a network of transportation steps, plants and paths you
might build, and limits on ore grade. You draw the problem on a web page that runs on your own
computer, press **Solve**, and look at the schedule.

## Install

You need **Linux** and **Python 3.11 or newer**. Install Motherlode from PyPI
into a virtual environment of its own:

```
python3 -m venv ~/motherlode-env
~/motherlode-env/bin/pip install motherlode
~/motherlode-env/bin/motherlode
```

That runs everything on the processor. If you have an NVIDIA graphics card whose
driver supports CUDA 13 (`nvidia-smi` shows the version), use this as the second
line instead:

```
~/motherlode-env/bin/pip install "motherlode[cuda13]"
```

The GPU version downloads several GB. Its pit solver is compiled the first time
you use it, which also needs `g++` (`sudo apt install g++` on Ubuntu).

To work on Motherlode itself, install it from a copy of this repository
instead: see [Work on it](#work-on-it).

## Add a mine

Mines are read in the [MineLib](https://minelib.org) format. Each one gets its
own folder:

```
data/minelib/newman1/newman1.blocks
data/minelib/newman1/newman1.prec
data/minelib/newman1/newman1.pcpsp
```

To try one, download newman1's files from <https://minelib.org/v1/newman1.xhtml>.
On the page, press **New**, then **Add a pit**, and choose them (zipped or not).
You can also put the unzipped files in that folder yourself and reload the page.

`data` goes in your *home folder*, along with `problems` (saved problems),
`runs` (results) and `outputs` (the scripts' plots and pages). The home folder is:

1. the one you give with `--home FOLDER`, or in `MOTHERLODE_HOME`;
2. otherwise the folder you're in, if it has `data/minelib`;
3. otherwise `~/motherlode`.

## Use

```
.venv/bin/motherlode                       # open Motherlode in its own window (--tab: in a browser tab)
.venv/bin/motherlode solve problem.json    # solve a saved problem
```

`problems/Newman1 processing demo.json` is an example. It needs newman1.

**Pit solver** is *Automatic* by default: it uses the graphics card if it can, and
OR-Tools on the processor if not.

**Master solver** sets how the master problem is solved. On the *processor*, HiGHS
solves it. On the *graphics card (Jaddle)*, Jaddle solves it there while HiGHS races it
on the processor, and the first to finish is used. On the *graphics card (cuPDLPx)*,
cuPDLPx solves it alone on the graphics card. *Automatic* uses the graphics card
(Jaddle) if it can. Jaddle and cuPDLPx come with the GPU version only.

## Blocks that can never pay

Before planning, Motherlode finds the *ultimate pit*: the blocks that could be
worth digging even with no limits and no waiting. It plans only with those. The
best plan is worth the same, but the problem can be much smaller: mclaughlin goes
from 2,140,342 blocks to 180,749.

Minimums, grade targets and ratios can make a losing block useful, so any block
that could help with one stays, with everything above it. The Summary tab says
how many stay. To plan with every block, untick **Leave out blocks that can
never pay**. The 3D Plan view shows only the blocks planned with.

The 3D Plan view's info panel lists the five journeys that take the most rock, step by
step from the pit to where it ends up.

## Processing that changes tonnes and grade

Add a **content** (such as Fe) on the left, and say in each yield how much of it
a block has. Then connect the material to one **Processing** step per option.
The plan chooses between the options, block by block.

Example: 100 t of A holding 40 t of Fe becomes *either* 50 t of B (20 t Fe) and
30 t of C (5 t Fe), *or* 80 t of B (40 t Fe).

| Step | Makes | Per t of A | Per t of Fe in A |
|---|---|---|---|
| Option 1 | B, t | 0.5 | |
| | Fe in B, t | | 0.5 |
| | C, t | 0.3 | |
| | Fe in C, t | | 0.125 |
| Option 2 | B, t | 0.8 | |
| | Fe in B, t | | 1 |

Any box can be filled, so tonnes can depend on Fe too. Sinks can pay per t of Fe,
and grade targets can limit it. Leave a content's row empty to keep the grade.

- **Before a stockpile**, every block's Fe is followed exactly. This assumes
  blocks that take different options aren't mixed first.
- **After a stockpile**, every tonne counts as holding the same Fe. You choose
  how much: the lowest, average or highest that can go in, or a number.
- Each combination of a path and its options makes the problem bigger. 64 is the
  most.

To try it, press **New** and choose **Processing options**.

## What's in here

| Folder | What it holds |
|---|---|
| `src/motherlode` | the program |
| `examples` | walk-throughs of the method, written as notebook-style scripts |
| `scripts` | a solver benchmark, and a converter to MPS files |
| `tests` | quick checks |
| `problems` | example problems |

In `src/motherlode`:

| File | What it does |
|---|---|
| `bz.py` | the Bienstock–Zuckerberg (BZ) method and the pit solvers |
| `linear.py` | the LPs, and solving one with HiGHS |
| `bz_stockpiles.py`, `bz_network.py` | add stockpiles, then the transportation network |
| `network_contents.py` | follows contents such as Fe through processing options |
| `rounding*.py` | turn the LP's answer into a block-by-block schedule |
| `pit_limit.py` | finds the blocks that could be worth digging |
| `minelib.py` | reads MineLib files |
| `network_spec.py`, `network_solve.py` | problem files, and solving them |
| `network_studio.py`, `pages/` | the web page |
| `closure_gpu.cu` | the GPU pit solver |
| `workers/` | jobs that run as separate programs |

## Build a standalone program

`scripts/build_standalone.sh` compiles the processor version with Nuitka into one
executable, `build/motherlode`, which runs without Python. The top of the script
says what it needs. To give the program to anyone, hand out
`build/motherlode-<version>-linux-<arch>.tar.gz`, which also holds `LICENSE`
and `THIRD_PARTY_LICENSES.txt`, the notices the bundled code's licenses require.

## Work on it

```
git clone https://github.com/Epigraph-Solutions/motherlode.git
cd motherlode
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,examples]"
.venv/bin/pytest
.venv/bin/python examples/minelib_bz.py newman1
.venv/bin/python -m motherlode.bz_network newman1 --help
```

## License

Motherlode is dual licensed.

- **Open source:** the [GNU Affero General Public License v3.0](https://github.com/Epigraph-Solutions/motherlode/blob/main/LICENSE)
  (`AGPL-3.0-only`). You may use, change and share it under those terms. If you
  change it and let people use it over a network, you must offer them your
  source code under the same license.
- **Commercial:** if you want to use Motherlode in software or services you
  don't release under the AGPL, you can buy a commercial license from Epigraph Solutions instead.
  Contact [brendanvr@epigraph-solutions.com](mailto:brendanvr@epigraph-solutions.com) to discuss terms.

Copyright © 2026 Brendan van Rooyen trading as Epigraph Solutions.

The optional GPU version uses NVIDIA CUDA, which is not part of Motherlode and is
licensed separately under NVIDIA's own terms.

### Contributing

Because Motherlode is also licensed commercially, contributions can only be
accepted from people who agree to a Contributor License Agreement. It lets the
contribution be released under both licenses. See [CONTRIBUTING.md](https://github.com/Epigraph-Solutions/motherlode/blob/main/CONTRIBUTING.md).
