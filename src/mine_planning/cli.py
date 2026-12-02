"""The ``mine-planning`` command.

    mine-planning                            open the studio in the browser
    mine-planning solve problem.json [out]   solve a saved problem
"""

import argparse
import os
import sys
from pathlib import Path

from mine_planning import __version__, paths


def main():
    parser = argparse.ArgumentParser(
        prog="mine-planning", description="Draw, check and solve mine scheduling problems.")
    parser.add_argument("--version", action="version", version=__version__)
    home = argparse.ArgumentParser(add_help=False)
    home.add_argument("--home", metavar="FOLDER", help="the folder with data/minelib, problems and runs (default: "
                      "this folder if it has data/minelib, else ~/mine-planning)")
    commands = parser.add_subparsers(dest="command", metavar="command")
    studio = commands.add_parser("studio", parents=[home], help="open the studio in the browser (the default)")
    studio.add_argument("--port", type=int, default=8765)
    studio.add_argument("--no-browser", action="store_true", help="don't open the page")
    solve = commands.add_parser("solve", parents=[home], help="solve a problem file")
    solve.add_argument("problem")
    solve.add_argument("out", nargs="?", default=None, help="output folder (default: runs/<problem's name>)")
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("studio", "solve", "-h", "--help", "--version"):
        argv = ["studio", *argv]
    args = parser.parse_args(argv)
    if args.home:
        os.environ["MINE_PLANNING_HOME"] = str(Path(args.home).expanduser().resolve())
    if args.command == "solve":
        from mine_planning import network_solve

        network_solve.solve(args.problem, args.out)
    else:
        from mine_planning import network_studio

        network_studio.serve(args.port, not args.no_browser)


if __name__ == "__main__":
    main()
