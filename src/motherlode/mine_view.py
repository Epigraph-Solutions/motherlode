# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""The 3D view of a pit before any solve: every block, coloured by grade."""

import html
import json

import numpy as np

from motherlode import minelib
from motherlode import network_spec as ns
from motherlode import paths


def grades(pit, fields=(), formula=None, label=None):
    """``(label, values)`` to colour the blocks by: the problem's grade
    ``formula`` if it works, else what the solve's 3D view would use."""
    if formula and formula.strip():
        try:
            return label or formula, ns.Formulas(pit, list(fields)).blocks(formula)
        except ns.FormulaError:
            pass  # the editor already says what is wrong with it
    value = np.zeros(pit.num_blocks) if pit.model is None else np.max(pit.model.profit, axis=1)
    return minelib.colour_values(pit.name, pit.blocks, value)


def page(pit, fields=(), formula=None, label=None):
    """The viewer page for ``pit``."""
    label, grade = grades(pit, fields, formula, label)
    grade = np.nan_to_num(np.asarray(grade, dtype=np.float64), posinf=0.0, neginf=0.0)
    i, j, k = (np.unique(some, return_inverse=True)[1] for some in (pit.blocks.x, pit.blocks.y, -pit.blocks.z))
    n = pit.num_blocks
    data = dict(
        preview=True, nx=int(i.max()) + 1, ny=int(j.max()) + 1, nz=int(k.max()) + 1, T=1,
        i=i.tolist(), j=j.tolist(), k=k.tolist(),
        grade=np.round(grade, 4).tolist(), ore=(grade > 0).astype(int).tolist(),
        dug_blocks=[], dug_by_period=[], average_period=[-1] * n, destination=[-1] * n,
        tonnes=[0], ore_tonnes=[0], discounted_value=[0], lp_value=0,
        num_destinations=0, tonnes_per_unit=1, mill_destination=0,
        # The label goes into the page as HTML.
        labels=dict(title=pit.name, grade=html.escape(str(label))),
    )
    template = (paths.PAGES / "mine_viewer_stockpile_template.html").read_text(encoding="utf-8")
    # "<" is escaped so that nothing in the data can close the script.
    return template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
