# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""The ``motherlode`` command.

    motherlode                            open Motherlode in the browser
    motherlode solve problem.json [out]   solve a saved problem
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

from motherlode import __version__, paths


# The modules that ``paths.module_command`` runs. Each has a ``main()`` that
# reads ``sys.argv``.
HELPERS = ("network_solve", "workers.mip_worker", "workers.ortools_flow", "workers.topo_worker")


def run_helper(name, args):
    if name not in HELPERS:
        sys.exit(f"motherlode: no helper module {name!r}")
    sys.argv = [f"motherlode.{name}", *args]
    importlib.import_module(f"motherlode.{name}").main()


def main():
    if sys.argv[1:2] == ["--run-module"]:  # a helper process of a Nuitka build
        return run_helper(sys.argv[2], sys.argv[3:])
    parser = argparse.ArgumentParser(
        prog="motherlode", description="Draw, check and solve mine scheduling problems.")
    parser.add_argument("--version", action="version", version=__version__)
    home = argparse.ArgumentParser(add_help=False)
    home.add_argument("--home", metavar="FOLDER", help="the folder with data/minelib, problems and runs (default: "
                      "this folder if it has data/minelib, else ~/motherlode)")
    commands = parser.add_subparsers(dest="command", metavar="command")
    studio = commands.add_parser("studio", parents=[home], help="open Motherlode in a window of its own (the default)")
    studio.add_argument("--port", type=int, default=8765)
    studio.add_argument("--tab", action="store_true", help="open the page in a browser tab, not a window of its own")
    studio.add_argument("--no-browser", action="store_true", help="don't open the page")
    solve = commands.add_parser("solve", parents=[home], help="solve a problem file")
    solve.add_argument("problem")
    solve.add_argument("out", nargs="?", default=None, help="output folder (default: runs/<problem's name>)")
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("studio", "solve", "-h", "--help", "--version"):
        argv = ["studio", *argv]
    args = parser.parse_args(argv)
    if args.home:
        os.environ["MOTHERLODE_HOME"] = str(Path(args.home).expanduser().resolve())
    if args.command == "solve":
        from motherlode import network_solve

        network_solve.solve(args.problem, args.out)
    else:
        from motherlode import network_studio

        network_studio.serve(args.port, not args.no_browser, args.tab)


if __name__ == "__main__":
    main()
