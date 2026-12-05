# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Where things are kept.

The *home folder* holds the mines (``data/minelib/<name>/``), the saved
problems (``problems/``), the studio's solves (``runs/``) and the scripts'
plots and pages (``outputs/``). It is ``$MOTHERLODE_HOME`` if set, else the
current folder if it has ``data/minelib`` in it, else ``~/motherlode``.

The *cache folder* holds what can be made again: the compiled GPU solver and
temporary files. It is ``~/.cache/motherlode`` (``$XDG_CACHE_HOME`` is
respected).
"""

import os
import sys
from pathlib import Path

PAGES = Path(__file__).resolve().parent / "pages"


def home():
    if os.environ.get("MOTHERLODE_HOME"):
        return Path(os.environ["MOTHERLODE_HOME"]).expanduser().resolve()
    here = Path.cwd()
    return here if (here / "data" / "minelib").is_dir() else Path.home() / "motherlode"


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
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "motherlode"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def module_command(name, *args):
    """The command that runs a module of this package in its own process.
    ``-P`` keeps the current folder's files from being imported by mistake.
    A Nuitka build has no interpreter to ask, so it runs itself again with
    ``--run-module`` (see ``cli.main``)."""
    if "__compiled__" in globals():  # set by Nuitka
        return [os.path.realpath("/proc/self/exe"), "--run-module", name, *map(str, args)]
    return [sys.executable, "-P", "-m", f"motherlode.{name}", *map(str, args)]
