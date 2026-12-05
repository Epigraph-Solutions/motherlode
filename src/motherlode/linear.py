# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""The LPs the program builds, and solving one with HiGHS."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class LP:
    """``min cᵀx s.t. A_eq x = b_eq, A_ineq x <= b_ineq, lower_bounds <= x <=
    upper_bounds``. The fields are those of Jaddle's ``LP``."""

    c: np.ndarray
    A_eq: sp.spmatrix
    b_eq: np.ndarray
    A_ineq: sp.spmatrix
    b_ineq: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray


@dataclass
class Solution:
    """A primal solution and the rows' duals, with the signs of ``c + Aᵀy =
    reduced cost``: ``dual_ineq >= 0``."""

    primal: np.ndarray
    dual_ineq: np.ndarray
    dual_eq: np.ndarray


def solve_highs(lp, max_seconds=None):
    """Solve ``lp`` (no equality rows) with HiGHS' interior point method and
    its crossover, so the solution is a vertex; if that stops short of optimal,
    with HiGHS' own choice of method. Raises ``RuntimeError`` if neither
    converges. ``max_seconds`` bounds each attempt."""
    import highspy

    A = sp.csc_matrix(lp.A_ineq)
    m, n = A.shape
    model = highspy.HighsLp()
    model.num_col_, model.num_row_ = n, m
    model.col_cost_ = np.asarray(lp.c, dtype=np.float64)
    model.col_lower_ = np.asarray(lp.lower_bounds, dtype=np.float64)
    model.col_upper_ = np.asarray(lp.upper_bounds, dtype=np.float64)
    model.row_lower_ = np.full(m, -highspy.kHighsInf)
    model.row_upper_ = np.asarray(lp.b_ineq, dtype=np.float64)
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_ = A.indptr
    model.a_matrix_.index_ = A.indices
    model.a_matrix_.value_ = A.data.astype(np.float64)
    reasons = []
    for method in ("ipm", "choose"):
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        highs.setOptionValue("solver", method)
        highs.setOptionValue("run_crossover", "on")
        if max_seconds is not None:
            highs.setOptionValue("time_limit", float(max_seconds))
        highs.passModel(model)
        highs.run()
        status = highs.getModelStatus()
        if status == highspy.HighsModelStatus.kOptimal:
            found = highs.getSolution()
            return Solution(
                primal=np.array(found.col_value, dtype=np.float64),
                dual_ineq=-np.array(found.row_dual, dtype=np.float64),
                dual_eq=np.zeros(0),
            )
        reasons.append(f"{method}: {highs.modelStatusToString(status)}")
    raise RuntimeError(f"HiGHS didn't solve an LP with {n:,} columns and {m:,} rows ({', '.join(reasons)})")
