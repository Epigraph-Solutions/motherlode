"""Where things are kept.

The *home folder* holds the mines (``data/minelib/<name>/``), the saved
problems (``problems/``), the studio's solves (``runs/``) and the scripts'
plots and pages (``outputs/``). It is ``$MINE_PLANNING_HOME`` if set, else the
current folder if it has ``data/minelib`` in it, else ``~/mine-planning``.

The *cache folder* holds what can be made again: the compiled GPU solver and
temporary files. It is ``~/.cache/mine-planning`` (``$XDG_CACHE_HOME`` is
respected).
"""

import os
import sys
from pathlib import Path

PAGES = Path(__file__).resolve().parent / "pages"


def home():
    if os.environ.get("MINE_PLANNING_HOME"):
        return Path(os.environ["MINE_PLANNING_HOME"]).expanduser().resolve()
    here = Path.cwd()
    return here if (here / "data" / "minelib").is_dir() else Path.home() / "mine-planning"


def minelib_data():
    return home() / "data" / "minelib"


def problems():
    return home() / "problems"


def runs():
    return home() / "runs"


def outputs(name):
    """The folder for ``name``'s plots and pages, made if it isn't there."""
    folder = home() / "outputs" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cache():
    """The cache folder, made if it isn't there."""
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mine-planning"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def module_command(name, *args):
    """The command that runs a module of this package in its own process.
    ``-P`` keeps the current folder's files from being imported by mistake."""
    return [sys.executable, "-P", "-m", f"mine_planning.{name}", *map(str, args)]
