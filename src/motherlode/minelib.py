# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Readers for the MineLib open-pit mining library (https://minelib.org).

An instance comes as three kinds of file:

- ``<name>.blocks``: one block per line, ``id x y z`` followed by
  instance-specific attributes (grade, tonnage, rock type, ...), which are
  described on each instance's web page rather than in the file.
- ``<name>.prec``: one block per line, ``b n p1 ... pn``: block ``b`` can only
  be dug once its ``n`` predecessors ``p1 ... pn`` have been dug.
- an optimisation model, one per problem type:
    - ``<name>.upit``: the ultimate pit problem (a maximum-weight closure).
    - ``<name>.cpit``: the constrained pit limit problem. Each block has a
      fixed destination, and digging it uses known amounts of some resources
      (tonnage, mill capacity) that are limited in each period.
    - ``<name>.pcpsp``: the precedence-constrained production scheduling
      problem, where the destination of each block is also a decision.

Model files are ``KEY: value`` header lines followed by sections, each a
``SECTION_NAME:`` line and then data lines, ending with ``EOF``. The objective
coefficients are undiscounted; a block dug in period ``t`` (counting from 0)
earns its profit divided by ``(1 + DISCOUNT_RATE) ** t``.

Reference: D. Espinoza, M. Goycoolea, E. Moreno and A. Newman, *MineLib: a
library of open pit mining problems*, Annals of Operations Research 206 (2013).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp


@dataclass
class Blocks:
    """The block model. ``attributes`` holds the remaining columns as strings,
    since their meaning (and type) differs between instances."""

    id: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    attributes: list

    def column(self, k, dtype=float):
        """Attribute column ``k`` (0 = the first column after ``z``)."""
        return np.array([row[k] for row in self.attributes], dtype=dtype)

    def only(self, keep):
        """Just the blocks in the mask ``keep``."""
        return Blocks(self.id[keep], self.x[keep], self.y[keep], self.z[keep],
                      [self.attributes[b] for b in np.flatnonzero(keep)])


@dataclass
class ResourceLimit:
    """A limit on resource ``r`` in period ``t``: ``lower <= use <= upper``."""

    resource: int
    period: int
    lower: float
    upper: float


@dataclass
class Model:
    """A UPIT, CPIT or PCPSP model file.

    ``profit`` has one row per block and one column per destination (a single
    column for UPIT and CPIT). ``coefficients[d]`` is the sparse
    ``(num_blocks, num_resources)`` matrix of resource use when blocks are sent
    to destination ``d``.
    """

    name: str
    type: str
    num_blocks: int
    num_periods: int = 1
    num_destinations: int = 1
    num_resources: int = 0
    discount_rate: float = 0.0
    limits: list = field(default_factory=list)
    profit: np.ndarray = None
    coefficients: list = field(default_factory=list)
    general_constraints: dict = field(default_factory=dict)

    def limit_arrays(self):
        """Lower and upper limits as ``(num_resources, num_periods)`` arrays,
        with -inf / +inf where a side has no limit."""
        lower = np.full((self.num_resources, self.num_periods), -np.inf)
        upper = np.full((self.num_resources, self.num_periods), np.inf)
        for lim in self.limits:
            lower[lim.resource, lim.period] = lim.lower
            upper[lim.resource, lim.period] = lim.upper
        return lower, upper

    def discount_factors(self):
        """``1 / (1 + rate) ** t`` for each period ``t = 0, ..., T-1``."""
        return (1.0 + self.discount_rate) ** -np.arange(self.num_periods)


def read_blocks(path):
    ids, xyz, attributes = [], [], []
    with open(path) as f:
        for line_number, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 4:
                raise ValueError(f"{path}:{line_number}: expected 'id x y z ...'")
            ids.append(int(parts[0]))
            xyz.append([float(v) for v in parts[1:4]])
            attributes.append(parts[4:])
    ids = np.array(ids)
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError(f"{path}: block ids are not 0 .. {len(ids) - 1}")
    order = np.argsort(ids)
    xyz = np.array(xyz)[order]
    return Blocks(
        id=ids[order],
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        attributes=[attributes[i] for i in order],
    )


def read_precedence(path, num_blocks=None):
    """Precedence arcs as an ``(m, 2)`` array of ``(b, p)``: block ``b``
    needs block ``p``.

    The file is read as one flat array of integers (the largest MineLib
    instances have tens of millions of arcs, too many for Python objects),
    and then walked record by record: ``b``, a count ``n``, then ``n``
    predecessors."""
    data = np.fromfile(path, dtype=np.int64, sep=" ")
    starts, blocks, counts = [], [], []
    pos, size = 0, len(data)
    while pos < size:
        if pos + 1 >= size:
            raise ValueError(f"{path}: truncated record for block {data[pos]}")
        count = int(data[pos + 1])
        if count < 0:
            raise ValueError(f"{path}: block {data[pos]} has a negative number of predecessors")
        blocks.append(data[pos])
        counts.append(count)
        starts.append(pos + 2)
        pos += 2 + count
    if pos != size:
        raise ValueError(f"{path}: the last record lists fewer predecessors than its count")
    # One record per non-empty line, or a count somewhere doesn't match its line.
    with open(path, "rb") as f:
        lines = sum(1 for line in f if line.strip())
    if lines != len(blocks):
        raise ValueError(
            f"{path}: {lines} lines but {len(blocks)} records; some predecessor count is wrong"
        )
    counts = np.array(counts, dtype=np.int64)
    first = np.repeat(np.array(starts, dtype=np.int64) - (np.cumsum(counts) - counts), counts)
    preds = data[first + np.arange(counts.sum())]
    arcs = np.stack([np.repeat(np.array(blocks, dtype=np.int64), counts), preds], axis=1)
    if num_blocks is not None and len(arcs) and (arcs.min() < 0 or arcs.max() >= num_blocks):
        raise ValueError(f"{path}: block index out of range")
    return arcs


_HEADER_KEYS = {
    "NAME": ("name", str),
    "TYPE": ("type", str),
    "NBLOCKS": ("num_blocks", int),
    "NPERIODS": ("num_periods", int),
    "NDESTINATIONS": ("num_destinations", int),
    "NRESOURCE_SIDE_CONSTRAINTS": ("num_resources", int),
    "NGENERAL_SIDE_CONSTRAINTS": ("num_general", int),
    "DISCOUNT_RATE": ("discount_rate", float),
}


def read_model(path):
    """Read a ``.upit``, ``.cpit`` or ``.pcpsp`` file."""
    header, sections, current = {}, {}, None
    with open(path) as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            if text == "EOF":
                break
            key, colon, value = text.partition(":")
            key = key.strip()
            if colon and key in _HEADER_KEYS:
                attr, cast = _HEADER_KEYS[key]
                header[attr] = cast(value.strip())
            elif colon and not value.strip() and key.replace("_", "").isalpha():
                current = sections.setdefault(key, [])
            elif current is not None:
                current.append(text.split())
            else:
                raise ValueError(f"{path}: unexpected line before any section: {text!r}")

    num_general = header.pop("num_general", 0)
    model = Model(**header)
    model.type = model.type.upper()
    nB, D, R = model.num_blocks, model.num_destinations, model.num_resources

    profit = np.full((nB, D), np.nan)
    for row in sections.get("OBJECTIVE_FUNCTION", []):
        profit[int(row[0])] = [float(v) for v in row[1 : 1 + D]]
    if np.isnan(profit).any():
        raise ValueError(f"{path}: OBJECTIVE_FUNCTION misses some blocks")
    model.profit = profit

    for row in sections.get("RESOURCE_CONSTRAINT_LIMITS", []):
        r, t, kind = int(row[0]), int(row[1]), row[2].upper()
        values = [float(v) for v in row[3:]]
        if kind == "L":
            lower, upper = -np.inf, values[0]
        elif kind == "G":
            lower, upper = values[0], np.inf
        elif kind == "I":
            lower, upper = values[0], values[1]
        else:
            raise ValueError(f"{path}: unknown limit type {kind!r}")
        model.limits.append(ResourceLimit(r, t, lower, upper))

    entries = [[[], [], []] for _ in range(D)]
    for row in sections.get("RESOURCE_CONSTRAINT_COEFFICIENTS", []):
        if model.type == "PCPSP":
            b, dest, r, q = int(row[0]), int(row[1]), int(row[2]), float(row[3])
        else:
            b, dest, r, q = int(row[0]), 0, int(row[1]), float(row[2])
        entries[dest][0].append(b)
        entries[dest][1].append(r)
        entries[dest][2].append(q)
    model.coefficients = [
        sp.csr_matrix((vals, (rows, cols)), shape=(nB, R)) for rows, cols, vals in entries
    ]

    # General side constraints (PCPSP only) are kept as raw rows.
    if num_general:
        model.general_constraints = {
            k: v for k, v in sections.items() if k.startswith("GENERAL_CONSTRAINT")
        }
    return model


@dataclass
class Instance:
    blocks: Blocks
    arcs: np.ndarray
    model: Model


def load(directory, name, problem="cpit"):
    """Load ``<name>.blocks``, ``<name>.prec`` and ``<name>.<problem>`` from
    ``directory``."""
    directory = Path(directory)
    blocks = read_blocks(directory / f"{name}.blocks")
    arcs = read_precedence(directory / f"{name}.prec", len(blocks.id))
    model = read_model(directory / f"{name}.{problem}")
    if model.num_blocks != len(blocks.id):
        raise ValueError(
            f"{name}: the model has {model.num_blocks} blocks, the block file {len(blocks.id)}"
        )
    return Instance(blocks=blocks, arcs=arcs, model=model)


# What each instance's attribute columns mean (from its MineLib page; the
# file format leaves them to the instance). GRADE_COLUMNS: the ones with a
# real grade column, as (label, column). The Zuck mines have none: their
# columns are tonnes, mill margin, tonnes and ore tonnes.
GRADE_COLUMNS = {
    "newman1": ("Ore grade", 1),
    "mclaughlin": ("Gold grade (oz/ton)", 3),  # blockvalue, ton, destination, Au
    "mclaughlin_limit": ("Gold grade (oz/ton)", 3),
    "marvin": ("Copper grade (%)", 2),  # tonn, au ppm, cu %, proc_profit
    "w23": ("Gold grade (AuFA)", 3),  # dest, phase, AuRec, AuFA, tons, ...
}


def colour_values(name, blocks, fallback):
    """``(label, values)`` to colour an instance's blocks by in the viewers:
    its grade column if it has one, the ore fraction (ore over total tonnes,
    so 0 or 1) for the Zuck mines, otherwise ``("Profit", fallback)``."""
    if name in GRADE_COLUMNS:
        label, k = GRADE_COLUMNS[name]
        return label, blocks.column(k)
    if name.startswith("zuck_"):
        return "Ore fraction", blocks.column(3) / np.maximum(blocks.column(2), 1e-12)
    return "Profit", fallback
