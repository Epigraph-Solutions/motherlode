"""Randomised TopoSort passes for ``rounding.best_schedule``.

    python topo_worker.py job.pickle seed [seed ...] > best.pickle

The job (written once by ``best_schedule``, its large arrays in ``.npy`` files
next to it) holds the variants to randomise and the shared arrays; the worker
maps the arrays read-only, runs one pass per seed and returns the best
``(value, period, split, name)``. Several run at once, sharing the mapped
arrays.
"""

import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import rounding  # noqa: E402

if __name__ == "__main__":
    job = rounding.load_job(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2:]]
    levels = np.split(job["shared"]["block_arcs"], job["cuts"])
    best = rounding.random_restarts(job["specs"], job["shared"], levels, seeds)
    sys.stdout.buffer.write(pickle.dumps(best))
