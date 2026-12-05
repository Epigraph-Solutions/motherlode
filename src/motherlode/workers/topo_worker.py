# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Randomised TopoSort passes for ``rounding.best_schedule``.

    python -m motherlode.workers.topo_worker job.pickle seed [seed ...] > best.pickle

The job (written once by ``best_schedule``, its large arrays in ``.npy`` files
next to it) holds the variants to randomise and the shared arrays; the worker
maps the arrays read-only, runs one pass per seed and returns the best
``(value, period, split, name)``. Several run at once, sharing the mapped
arrays.
"""

import pickle
import sys

import numpy as np

from motherlode import rounding

def main():
    job = rounding.load_job(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2:]]
    levels = np.split(job["shared"]["block_arcs"], job["cuts"])
    best = rounding.random_restarts(job["specs"], job["shared"], levels, seeds)
    sys.stdout.buffer.write(pickle.dumps(best))


if __name__ == "__main__":
    main()
