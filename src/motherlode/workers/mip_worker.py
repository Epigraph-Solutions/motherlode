# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Solve one MIP with HiGHS, for ``rounding.polish``.

    python -m motherlode.workers.mip_worker < problem.pickle > result.pickle

The problem is a dict with ``c`` (minimised), ``A`` (a SciPy CSR matrix),
row bounds ``lo``/``hi``, ``integrality`` (1 for integer columns), a feasible
``start`` and the options ``time_limit`` and ``gap`` (relative MIP gap). Column
bounds are [0, 1]. The windows of the sliding-window MIP are solved by several
of these processes at once; each uses one thread.

The problem is rescaled before HiGHS sees it: each row by its largest
coefficient or bound, the objective by its largest cost. Unscaled, the mine
windows have costs up to 1e6, capacities near 6e7 and capacity-row
coefficients near 7e4, and HiGHS's root cut separation then crawled: on one
zuck_small window it ran 240 s past a 30 s time limit without improving the
start, where the scaled model stopped on time with a 4% better solution.
Scaling rows changes what the feasibility tolerance means, so it is
tightened to 1e-9 (relative to each row's size).
"""

import pickle
import sys

import numpy as np
import scipy.sparse as sp


def solve(problem):
    import highspy

    A = problem["A"].tocsr().astype(np.float64)
    m, n = A.shape
    inf = highspy.kHighsInf
    lo, hi = np.asarray(problem["lo"], dtype=np.float64), np.asarray(problem["hi"], dtype=np.float64)
    row_max = np.zeros(m)
    np.maximum.at(row_max, np.repeat(np.arange(m), np.diff(A.indptr)), np.abs(A.data))
    size = np.maximum.reduce([np.ones(m), row_max, np.where(np.isfinite(lo), np.abs(lo), 0),
                              np.where(np.isfinite(hi), np.abs(hi), 0)])
    A = (sp.diags(1.0 / size) @ A).tocsr()
    lo, hi = lo / size, hi / size
    c = np.asarray(problem["c"], dtype=np.float64)
    c = c / max(np.abs(c).max(), 1e-300)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(problem["time_limit"]))
    h.setOptionValue("mip_rel_gap", float(problem["gap"]))
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("mip_feasibility_tolerance", 1e-9)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = c
    lp.col_lower_ = np.zeros(n)
    lp.col_upper_ = np.ones(n)
    lp.row_lower_ = np.where(np.isfinite(lo), lo, -inf)
    lp.row_upper_ = np.where(np.isfinite(hi), hi, inf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    kinds = (highspy.HighsVarType.kContinuous, highspy.HighsVarType.kInteger)
    lp.integrality_ = [kinds[int(v)] for v in problem["integrality"]]
    h.passModel(lp)
    start = highspy.HighsSolution()
    start.col_value = list(problem["start"])
    start.value_valid = True
    h.setSolution(start)
    h.run()
    info = h.getInfo()
    feasible = info.primal_solution_status == 2  # kSolutionStatusFeasible
    return dict(
        x=np.array(h.getSolution().col_value) if feasible else None,
        status=h.modelStatusToString(h.getModelStatus()),
        gap=info.mip_gap,
    )


def main():
    result = solve(pickle.load(sys.stdin.buffer))
    sys.stdout.buffer.write(pickle.dumps(result))


if __name__ == "__main__":
    main()
