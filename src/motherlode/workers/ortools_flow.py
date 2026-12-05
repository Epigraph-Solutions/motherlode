# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""A worker process holding an OR-Tools max-flow graph (see
``bz.ORToolsMaxClosure``).

OR-Tools and highspy both export HiGHS's C++ symbols, from incompatible
versions, so they can't be loaded in the same process: whichever is imported
second fails. Jaddle's crossover needs highspy, so the max flow runs here, in
a separate process that only imports NumPy and OR-Tools. The parent starts
it as ``python -m motherlode.workers.ortools_flow <fd>``, where ``fd`` is its end of a socket
pair.
"""

import sys
from multiprocessing.connection import Connection

import numpy as np


def serve(conn):
    """Answer requests on ``conn`` until told to stop.

    ``("build", tails, heads)`` adds the arcs (capacities start at zero).
    ``("solve", source, sink, capacities)`` sets every arc's capacity and
    returns ``(status_ok, flow, source_side_nodes)``.
    """
    from ortools.graph.python import max_flow

    flow = max_flow.SimpleMaxFlow()
    arc_ids = None
    while True:
        try:
            message = conn.recv()
        except EOFError:  # the parent has gone
            return
        kind = message[0]
        if kind == "build":
            _, tails, heads = message
            arc_ids = np.asarray(
                flow.add_arcs_with_capacity(tails, heads, np.zeros(len(tails), np.int64)),
                dtype=np.int32,
            )
            conn.send(len(arc_ids))
        elif kind == "solve":
            _, source, sink, capacities = message
            flow.set_arcs_capacity(arc_ids, capacities)
            status = flow.solve(source, sink)
            ok = status == max_flow.SimpleMaxFlow.OPTIMAL
            side = np.asarray(flow.get_source_side_min_cut(), dtype=np.int32) if ok else None
            conn.send((ok, str(status), flow.optimal_flow() if ok else 0, side))
        else:  # "stop"
            conn.close()
            return


def main():
    serve(Connection(int(sys.argv[1])))


if __name__ == "__main__":
    main()
