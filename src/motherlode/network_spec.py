# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Problem files for ``bz_network.py``: a JSON description of a pit, its
destinations and the processing network after it, and its translation into
the arrays and dataclasses ``build_network_lp`` takes.

The page in ``pages/studio/`` draws and edits these files, ``network_solve.py``
solves them. A problem is a dict:

- ``pit``: ``instance`` (a folder with ``<name>.blocks``, ``<name>.prec`` and
  usually ``<name>.pcpsp``), ``periods``, ``discount_rate``, ``tonnes`` and
  ``grade`` (block formulas) and ``fields``, a list of named formulas.
- ``resources``: ``lower`` and ``upper`` limits per period. ``box`` draws
  them as a plant around what uses them (and changes nothing else).
- ``destinations``: ``profit`` (a block formula) and ``use`` ({resource id:
  block formula}).
- ``materials``: ``capacity`` (0: used in the period it is made, a number,
  or ``"inf"``).
- ``outputs``: blocks sent to ``destination`` make ``yield`` (a block
  formula) of ``material``.
- ``processes``: ``input`` (a material id), ``outputs`` ({material id:
  rate}), ``sinks`` ({sink id: rate}), ``value``, ``use`` ({resource id:
  rate}) and ``limit``.
- ``sinks``: where material leaves, earning ``price`` per unit. (The solver
  has no sinks: a process' value gets ``rate * price``.)
- ``investments``: ``resource``, ``added``, ``capex``, ``first``, ``last``.
  Whatever uses a resource with limit 0 waits for its investment: a process
  (an optional plant) or a destination (an optional destination, whose every
  block should use some of the resource).
- ``blends``: a window ``lower``..``upper`` on the feed of ``destinations``
  and ``processes`` ({process id: grade}), with block formulas ``grade`` and
  ``tonnes``. A process' grade is a number, a formula, ``"worst"`` or
  ``"average"`` (of the blocks that fill its input, see
  ``bz_network.pile_grade_blends``).
  ``sinks`` (ids) adds what reaches those sinks. Blocks whose material goes
  straight there count at their own ``grade`` (or the formula ``yields`` has
  for that output id); anything that passes a stockpile, splits with other
  sinks or is changed on the way counts at one grade, ``counts`` ({process id:
  grade}, as for ``processes``; ``"worst"`` if left out).
- ``contents``: what materials carry besides their tonnes, e.g. Fe (see
  ``network_contents.py``). Everything about them is optional:
  ``carries`` of an output ({content: block formula}); ``pays`` of a sink
  ({content: price per unit}); ``contents`` of a storable material ({content:
  ``"lowest"``, ``"average"``, ``"highest"`` or a number}: what a tonne taken
  from it holds, ``"lowest"`` if left out); ``content`` of a blend (a content
  id: the target is on it per tonne, at ``sinks`` and ``processes``, and
  ``grade`` isn't used). Of a process: ``value_per`` ({content: value}),
  ``use_per`` ({resource: {content: use}}) and ``rates`` ({material: {made:
  {per: rate}}}, where ``made`` and ``per`` are a content or ``""`` for
  tonnes; tonnes per tonne stay in ``outputs``). A content that ``rates``
  leaves out keeps the input's grade. ``role`` (``"processing"``) is only a
  label for the page.
- ``solve``: solver settings.

Periods in a problem file count from 1. Anything given per period is one
number or a list of one per period; ``None`` (or ``""``) is no limit.

A *block formula* gives one number per block, from the block file's columns
(``c0``, ``c1``, ..., after ``id x y z``), ``x``, ``y``, ``z``, the model
file's ``profit0``, ``profit1``, ... (per destination) and ``use0_1``
(resource 0, destination 1), and the problem's own fields. A *number* may be
a formula too, if it gives one number, e.g. ``total(gold, ore) / total(tonnes,
ore)``. ``FUNCTIONS`` lists what formulas can call.
"""

import ast
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from motherlode import minelib, paths, pit_limit
from motherlode import network_contents as nc

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class FormulaError(ValueError):
    """A formula that can't be read or doesn't give usable numbers."""


# --------------------------------------------------------------------------
# Pits.


@dataclass
class Pit:
    """An instance's blocks and (if it has one) its PCPSP model. ``columns``:
    every name a formula can use before the problem's own fields."""

    name: str
    blocks: minelib.Blocks
    model: minelib.Model
    columns: dict
    labels: dict  # what the columns mean, where known

    @property
    def num_blocks(self):
        return len(self.blocks.id)


# What the MineLib pages call the columns (the files don't say).
COLUMN_LABELS = {
    "newman1": ["rock type", "ore grade", "tonnes", "min. CAF", "extraction value", "processing value",
                "destination a priori"],
    "marvin": ["tonnes", "gold (ppm)", "copper (%)", "processing profit"],
    "mclaughlin": ["block value", "tons", "destination", "gold (oz/ton)"],
    "mclaughlin_limit": ["block value", "tons", "destination", "gold (oz/ton)"],
    "zuck_small": ["cost", "value", "rock tonnes", "ore tonnes"],
    "zuck_medium": ["cost", "value", "rock tonnes", "ore tonnes"],
    "zuck_large": ["cost", "value", "rock tonnes", "ore tonnes"],
}


def list_instances(data=None):
    """The folders in ``data`` (default: the home folder's ``data/minelib``)
    with a block and a precedence file, smallest block file first."""
    data = data or paths.minelib_data()
    found = []
    for folder in sorted(Path(data).iterdir()) if Path(data).is_dir() else []:
        name = folder.name
        if (folder / f"{name}.blocks").is_file() and (folder / f"{name}.prec").is_file():
            found.append(dict(name=name, bytes=(folder / f"{name}.blocks").stat().st_size,
                              model=(folder / f"{name}.pcpsp").is_file()))
    return sorted(found, key=lambda x: x["bytes"])


def load_pit(name, data=None):
    """Read an instance's blocks and model (not its precedences)."""
    data = data or paths.minelib_data()
    if name not in {i["name"] for i in list_instances(data)}:
        raise ValueError(f"No pit called {name!r} in {data}")
    folder = Path(data) / name
    blocks = minelib.read_blocks(folder / f"{name}.blocks")
    model = None
    if (folder / f"{name}.pcpsp").is_file():
        model = minelib.read_model(folder / f"{name}.pcpsp")
        if model.num_blocks != len(blocks.id):
            raise ValueError(f"{name}: the model has {model.num_blocks} blocks, the block file {len(blocks.id)}")
    columns, labels = {}, {}
    known = COLUMN_LABELS.get(name, [])
    for k in range(min((len(row) for row in blocks.attributes), default=0)):
        try:
            columns[f"c{k}"] = blocks.column(k)
        except ValueError:
            columns[f"c{k}"] = blocks.column(k, dtype=str)
        if k < len(known):
            labels[f"c{k}"] = known[k]
    columns.update(x=blocks.x, y=blocks.y, z=blocks.z)
    if model is not None:
        for d in range(model.num_destinations):
            columns[f"profit{d}"] = model.profit[:, d]
            labels[f"profit{d}"] = f"profit on model path {d}"
            use = model.coefficients[d].toarray()
            for r in range(model.num_resources):
                columns[f"use{r}_{d}"] = use[:, r]
                labels[f"use{r}_{d}"] = f"use of model resource {r} on path {d}"
    return Pit(name, blocks, model, columns, labels)


def describe_pit(pit):
    """What the editor shows about a pit."""
    columns = []
    for key, values in pit.columns.items():
        item = dict(name=key, label=pit.labels.get(key, ""))
        if values.dtype.kind in "US":
            kinds, counts = np.unique(values, return_counts=True)
            order = np.argsort(-counts)[:8]
            item.update(kind="text", values=[str(kinds[i]) for i in order])
        else:
            item.update(kind="number", min=float(values.min()), max=float(values.max()), mean=float(values.mean()))
        columns.append(item)
    out = dict(name=pit.name, blocks=pit.num_blocks, columns=columns, periods=None, discount_rate=None,
               destinations=0, resources=0)
    if pit.model is not None:
        m = pit.model
        out.update(periods=m.num_periods, discount_rate=m.discount_rate, destinations=m.num_destinations,
                   resources=m.num_resources)
    return out


# --------------------------------------------------------------------------
# Formulas.


def _mask(where, n):
    if where is None:
        return np.ones(n, bool)
    return np.broadcast_to(np.asarray(where).astype(bool), (n,))


def _functions(n):
    """Functions over arrays of ``n`` blocks."""
    full = lambda a: np.broadcast_to(np.asarray(a, dtype=np.float64), (n,))  # noqa: E731

    def aggregate(f, empty):
        def call(a, where=None):
            values = full(a)[_mask(where, n)]
            return float(f(values)) if len(values) else empty
        return call

    def fold(f):
        def call(*args):
            if len(args) < 2:
                raise FormulaError(f"{f.__name__[:3]}() compares two or more values; use lowest() or "
                                   "highest() for the smallest or largest over all blocks")
            out = args[0]
            for a in args[1:]:
                out = f(out, a)
            return out
        return call

    def quantile(a, q, where=None):
        values = full(a)[_mask(where, n)]
        if not len(values):
            raise FormulaError("quantile() of no blocks")
        if not 0 <= q <= 1:
            raise FormulaError("quantile(values, q): q is between 0 and 1")
        return float(np.quantile(values, q))

    def average(a, where=None, weight=1.0):
        mask = _mask(where, n)
        w = full(weight)[mask]
        return float(full(a)[mask] @ w / w.sum()) if w.sum() else 0.0

    def divide(a, b):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return np.where(b != 0, a / np.where(b != 0, b, 1.0), 0.0)

    return dict(
        min=fold(np.minimum), max=fold(np.maximum), abs=np.abs, sqrt=np.sqrt, exp=np.exp, log=np.log,
        where=lambda c, a, b: np.where(np.asarray(c).astype(bool), a, b),
        clip=lambda a, lo, hi: np.clip(a, lo, hi), divide=divide,
        total=aggregate(np.sum, 0.0), lowest=aggregate(np.min, 0.0), highest=aggregate(np.max, 0.0),
        average=average, quantile=quantile, count=lambda c: float(_mask(c, n).sum()),
    )


# Shown in the editor. The first six work block by block.
FUNCTIONS = [
    ("where(test, a, b)", "a for the blocks where the test holds, b for the others"),
    ("max(a, b)", "the larger of the two, block by block"),
    ("min(a, b)", "the smaller of the two, block by block"),
    ("clip(a, low, high)", "a, kept between low and high"),
    ("divide(a, b)", "a / b, or 0 where b is 0"),
    ("abs(a), sqrt(a), exp(a), log(a)", "block by block"),
    ("total(a, test)", "one number: the sum over the blocks where the test holds"),
    ("average(a, test, weight)", "one number: the weighted average"),
    ("lowest(a, test), highest(a, test)", "one number: the smallest or largest"),
    ("quantile(a, q, test)", "one number: the value a share q of the blocks lie below"),
    ("count(test)", "one number: how many blocks pass the test"),
]
FUNCTION_NAMES = set(_functions(1))
RESERVED = FUNCTION_NAMES | {"and", "or", "not", "if", "else", "in", "is", "True", "False", "None", "lambda"}

_BINARY = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.Mod: np.mod, ast.Pow: np.power, ast.BitXor: np.power,
}
_COMPARE = {
    ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
    ast.Eq: np.equal, ast.NotEq: np.not_equal,
}


class Formulas:
    """Evaluates formulas over a pit's columns and a problem's fields. Only
    arithmetic, comparisons, and/or/not, ``a if test else b`` and
    ``FUNCTIONS`` are understood; nothing else of Python is reachable."""

    MAX_LENGTH, MAX_NODES = 2000, 400

    def __init__(self, pit, fields=()):
        self.n, self.columns = pit.num_blocks, pit.columns
        self.fields = {}
        for f in fields:
            self.fields[str(f.get("name", ""))] = f.get("formula", "")
        self.cache, self.active = {}, []
        self.functions = _functions(self.n)

    def lookup(self, name):
        if name in self.cache:
            return self.cache[name]
        if name in self.columns:
            return self.columns[name]
        if name not in self.fields:
            hint = ""
            if name in FUNCTION_NAMES:
                hint = f" ({name} is a function: write {name}(...))"
            raise FormulaError(f"unknown name {name!r}{hint}")
        if name in self.active:
            raise FormulaError(f"field {name!r} is defined in terms of itself")
        self.active.append(name)
        try:
            self.cache[name] = self.evaluate(self.fields[name])
        except FormulaError as error:
            raise FormulaError(f"in field {name!r}: {error}") from None
        finally:
            self.active.pop()
        return self.cache[name]

    def evaluate(self, formula):
        """The raw value: an array (one per block), a number or a string."""
        if isinstance(formula, (int, float)) and not isinstance(formula, bool):
            return float(formula)
        text = str(formula or "").strip()
        if not text:
            raise FormulaError("empty formula")
        if len(text) > self.MAX_LENGTH:
            raise FormulaError("formula too long")
        try:
            tree = ast.parse(text, mode="eval")
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            raise FormulaError(f"can't read {text!r}") from None
        if sum(1 for _ in ast.walk(tree)) > self.MAX_NODES:
            raise FormulaError("formula too long")
        try:
            with np.errstate(all="ignore"):
                return self._eval(tree.body)
        except FormulaError:
            raise
        except RecursionError:
            raise FormulaError("formula nested too deeply") from None
        except (TypeError, ValueError, np.exceptions.DTypePromotionError) as error:
            text = str(error)
            if "ufunc" in text or "dtype" in text or "could not convert" in text:
                text = "text and numbers are mixed up"
            raise FormulaError(text) from None

    def _eval(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return node.value
            if isinstance(node.value, (int, float)):
                try:
                    return float(node.value)  # floats only: no huge integers
                except OverflowError:
                    raise FormulaError("number too large") from None
            if isinstance(node.value, str):
                return node.value
        elif isinstance(node, ast.Name):
            return self.lookup(node.id)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            a, b = self._eval(node.left), self._eval(node.right)
            if isinstance(a, str) or isinstance(b, str):
                raise FormulaError("text can only be compared, e.g. c0 == \"FROR\"")
            a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
            return _BINARY[type(node.op)](a, b)
        elif isinstance(node, ast.UnaryOp):
            a = self._eval(node.operand)
            if isinstance(node.op, ast.Not):
                return np.logical_not(a)
            if isinstance(node.op, ast.USub):
                return -np.asarray(a, dtype=np.float64)
            if isinstance(node.op, ast.UAdd):
                return np.asarray(a, dtype=np.float64)
        elif isinstance(node, ast.BoolOp):
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = self._eval(node.values[0])
            for v in node.values[1:]:
                out = combine(out, self._eval(v))
            return out
        elif isinstance(node, ast.Compare):
            left, out = self._eval(node.left), None
            for op, right in zip(node.ops, node.comparators):
                if type(op) not in _COMPARE:
                    raise FormulaError("compare with <, <=, >, >=, == or !=")
                right = self._eval(right)
                test = _COMPARE[type(op)](left, right)
                out, left = test if out is None else np.logical_and(out, test), right
            return out
        elif isinstance(node, ast.IfExp):
            test = np.asarray(self._eval(node.test)).astype(bool)
            return np.where(test, self._eval(node.body), self._eval(node.orelse))
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in self.functions:
                raise FormulaError("unknown function " + (repr(node.func.id) if isinstance(node.func, ast.Name) else ""))
            args = [self._eval(a) for a in node.args]
            kwargs = {k.arg: self._eval(k.value) for k in node.keywords}
            try:
                return self.functions[node.func.id](*args, **kwargs)
            except TypeError as error:
                if "argument" in str(error):
                    raise FormulaError(f"wrong number of values given to {node.func.id}()") from None
                raise
        raise FormulaError("only arithmetic, comparisons and the listed functions are allowed")

    def _finite(self, value):
        value = np.asarray(value)
        if value.dtype.kind not in "bifu":
            raise FormulaError("gives text, not numbers")
        value = value.astype(np.float64)
        bad = ~np.isfinite(value)
        if bad.any():
            raise FormulaError(f"isn't a number for {int(bad.sum()):,} blocks (a division by 0? use divide(a, b))"
                               if value.ndim else "isn't a finite number (a division by 0?)")
        return value

    def blocks(self, formula):
        """One number per block."""
        return np.broadcast_to(self._finite(self.evaluate(formula)), (self.n,)).copy()

    def number(self, formula):
        """One number."""
        value = self._finite(self.evaluate(formula))
        if value.ndim:
            raise FormulaError("gives one value per block, but one number is needed "
                               "(use total, average, lowest, highest or quantile)")
        return float(value)

    def preview(self, formula):
        """Statistics of a formula, for the editor."""
        raw = np.asarray(self.evaluate(formula))
        if raw.dtype.kind in "US":
            kinds, counts = np.unique(raw, return_counts=True)
            return dict(kind="text", values=[str(k) for k in kinds[np.argsort(-counts)][:8]])
        value = self._finite(raw)
        if not value.ndim:
            return dict(kind="number", value=float(value))
        counts, edges = np.histogram(value, bins=24)
        return dict(kind="test" if raw.dtype.kind == "b" else "blocks", min=float(value.min()),
                    max=float(value.max()), mean=float(value.mean()), total=float(value.sum()),
                    nonzero=int(np.count_nonzero(value)), blocks=self.n,
                    histogram=counts.tolist(), edges=[float(edges[0]), float(edges[-1])])


# --------------------------------------------------------------------------
# From a problem to the solver's inputs.


@dataclass
class Problem:
    """What ``build_network_lp`` takes, and the problem's ids in the solver's
    order. Resource 0 is always the pit's tonnes, with no limits of its own
    (the viewer wants it); the problem's resources follow."""

    profit: np.ndarray
    uses: list
    lower: np.ndarray
    upper: np.ndarray
    discount: np.ndarray
    network: object
    names: list
    tonnes: np.ndarray
    grade: np.ndarray
    grade_label: str
    guess: np.ndarray  # each destination's profit with its outputs at guessed prices
    index: dict = field(default_factory=dict)  # kind -> {id: position}
    feed_resources: list = field(default_factory=lambda: [0])
    sinks: list = field(default_factory=list)  # (sink id, process, rate, price)
    # Grade target id -> what its sinks' feed is made of: the outputs whose
    # blocks are followed, and the processes counted at one grade.
    sources: dict = field(default_factory=dict)
    # With contents, the solver's paths are routes and some of its processes
    # and materials are copies: whose each one is, and where contents come from.
    path_of: np.ndarray = None
    process_of: np.ndarray = None
    material_of: np.ndarray = None
    outputs: list = field(default_factory=list)  # the problem's own
    materials: list = field(default_factory=list)
    processes: list = field(default_factory=list)
    path_profit: np.ndarray = None  # (blocks, the problem's paths)
    routes: object = None

    def only(self, keep):
        """The same problem with just the blocks in the mask ``keep``."""
        n = len(keep)

        def outputs(items):
            return [replace(o, tonnes=o.tonnes[keep]) for o in items]

        def sources(items):  # only what comes straight from blocks is per block
            return {key: [(e, p, a if e is None else a[keep]) for e, p, a in parts] for key, parts in items.items()}

        network = replace(self.network, outputs=outputs(self.network.outputs), blends=[
            replace(b, blocks=[(e, np.broadcast_to(grade, n)[keep], np.broadcast_to(tonnes, n)[keep])
                               for e, grade, tonnes in b.blocks]) for b in self.network.blends])
        profit, uses = self.profit[keep], [u[:, keep] for u in self.uses]
        routes = None if self.routes is None else replace(
            self.routes, profit=profit, uses=uses, network=network, made=sources(self.routes.made), sinks=sources(self.routes.sinks))
        return replace(
            self, profit=profit, uses=uses, network=network, routes=routes, tonnes=self.tonnes[keep],
            grade=None if self.grade is None else self.grade[keep], guess=self.guess[keep], outputs=outputs(self.outputs),
            path_profit=self.path_profit[keep])


class Issues(list):
    """Errors and warnings, each tied to the element it is about."""

    def add(self, level, message, kind=None, id=None, key=None):
        self.append(dict(level=level, message=message, kind=kind, id=id, key=key))

    def error(self, message, kind=None, id=None, key=None):
        self.add("error", message, kind, id, key)

    def warning(self, message, kind=None, id=None, key=None):
        self.add("warning", message, kind, id, key)

    @property
    def errors(self):
        return [i for i in self if i["level"] == "error"]


class InvalidProblem(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__("; ".join(i["message"] for i in issues.errors))


def blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


_LISTS = ("resources", "destinations", "materials", "outputs", "processes", "sinks", "investments", "blends", "contents")
_ONE = dict(resources="resource", destinations="path", materials="material", outputs="yield",
            processes="transportation", sinks="sink", investments="investment", blends="grade target", contents="content")


def check_shape(spec):
    """Raise ``ValueError`` unless ``spec`` has the right overall shape, so
    the rest can assume dicts and lists where it expects them."""
    if not isinstance(spec, dict) or not isinstance(spec.get("pit"), dict):
        raise ValueError("not a problem file: it has no pit")
    fields = spec["pit"].get("fields") or []
    if not isinstance(fields, list) or not all(isinstance(f, dict) for f in fields):
        raise ValueError("not a problem file: bad block fields")
    if not isinstance(spec.get("solve") or {}, dict):
        raise ValueError("not a problem file: bad solve settings")
    for kind in _LISTS:
        items = spec.get(kind) or []
        if not isinstance(items, list) or not all(isinstance(i, dict) and isinstance(i.get("id"), str) for i in items):
            raise ValueError(f"not a problem file: {kind} must be a list of items with an id")
        ids = [i["id"] for i in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"not a problem file: two {kind} share an id")
        for item in items:
            tables = ("processes", "yields", "counts") if kind == "blends" else (
                "use", "outputs", "sinks", "carries", "pays", "contents", "value_per", "use_per", "rates")
            for key in tables:
                if not isinstance(item.get(key) or {}, dict):
                    raise ValueError(f"not a problem file: {key} of {item['id']} must be a table")
            for key in ("use_per", "rates"):
                inner = list((item.get(key) or {}).values())
                if key == "rates" and all(isinstance(v, dict) for v in inner):
                    inner += [row for v in inner for row in v.values()]
                if not all(isinstance(v, dict) for v in inner):
                    raise ValueError(f"not a problem file: {key} of {item['id']} must be a table")
            if kind == "blends":
                for key in ("destinations", "sinks"):
                    listed = item.get(key) or []
                    if not isinstance(listed, list) or not all(isinstance(e, str) for e in listed):
                        raise ValueError(f"not a problem file: {key} of {item['id']} must be a list")


class _Compiler:
    def __init__(self, spec, pit):
        check_shape(spec)
        self.spec, self.pit, self.issues = spec, pit, Issues()
        self.lists = {k: spec.get(k) or [] for k in _LISTS}
        self.index = {k: {item["id"]: i for i, item in enumerate(v)} for k, v in self.lists.items()}
        p = spec["pit"]
        self.formulas = Formulas(pit, p.get("fields") or [])
        self.T = self._whole(p.get("periods"), "periods", 1, 200)
        self.ratios = set()  # resources some blocks use a negative amount of
        self.sources = {}  # what feeds each grade target's sinks
        self.numbers = {}  # formulas that gave one number, for the drawing

    def _whole(self, value, key, low, high):
        try:
            n = int(value)
            if n != float(value) or not low <= n <= high:
                raise ValueError
            return n
        except (TypeError, ValueError):
            self.issues.error(f"The number of {key} must be a whole number from {low} to {high}", "pit", None, key)
            return 1

    def name(self, kind, item):
        one = "processing" if kind == "processes" and item.get("role") == "processing" else _ONE[kind]
        return f"{one.capitalize()} “{item.get('name') or item['id']}”"

    def blocks(self, formula, what, kind, id, key, default=None):
        if blank(formula) and default is not None:
            return np.full(self.formulas.n, float(default))
        try:
            return self.formulas.blocks(formula)
        except FormulaError as error:
            self.issues.error(f"{what}: {error}", kind, id, key)
            return np.zeros(self.formulas.n)

    def number(self, value, what, kind, id, key, default=None):
        if blank(value) and default is not None:
            return float(default)
        if value == "inf":
            return np.inf
        try:
            out = self.formulas.number(value)
        except FormulaError as error:
            self.issues.error(f"{what}: {error}", kind, id, key)
            return 0.0
        if isinstance(value, str):
            self.numbers[f"{kind}/{id}/{key}"] = out
        return out

    def periods(self, value, what, kind, id, key, default):
        """One number per period."""
        if isinstance(value, list):
            if len(value) != self.T:
                self.issues.error(f"{what}: {len(value)} values for {self.T} periods", kind, id, key)
                return np.full(self.T, float(default))
            return np.array([default if blank(v) else self.number(v, what, kind, id, key) for v in value], dtype=float)
        return np.full(self.T, float(default) if blank(value) else self.number(value, what, kind, id, key))

    def ref(self, kind, id, what, owner_kind, owner_id, key):
        if id in self.index[kind]:
            return self.index[kind][id]
        self.issues.error(f"{what}: {'no' if blank(id) else 'unknown'} {_ONE[kind]}"
                          f"{'' if blank(id) else f' {id!r}'}", owner_kind, owner_id, key)
        return None

    # ----------------------------------------------------------------

    def compile(self):
        from motherlode import bz_network as bzn

        issues, lists, T, n = self.issues, self.lists, self.T, self.formulas.n
        p = self.spec["pit"]
        seen = set()
        for f in p.get("fields") or []:
            name = str(f.get("name", ""))
            if not NAME.match(name) or name in RESERVED:
                issues.error(f"Block field {name!r}: use letters, digits and _ for its name", "pit", None, "fields")
            elif name in self.pit.columns:
                issues.error(f"Block field {name!r} has the name of a column", "pit", None, "fields")
            elif name in seen:
                issues.error(f"Two block fields are called {name!r}", "pit", None, "fields")
            else:
                try:
                    self.formulas.lookup(name)
                except FormulaError as error:
                    issues.error(f"Block field {name!r}: {error}", "pit", None, f"field:{name}")
            seen.add(name)

        rate = self.number(p.get("discount_rate"), "Discount rate", "pit", None, "discount_rate", 0.0)
        if not -0.5 < rate < 10:
            issues.error("The discount rate must be a fraction, e.g. 0.08 for 8%", "pit", None, "discount_rate")
            rate = 0.0
        discount = (1.0 + rate) ** -np.arange(T)
        tonnes = self.blocks(p.get("tonnes"), "Block tonnes", "pit", None, "tonnes")
        if (tonnes < 0).any():
            issues.error("Block tonnes: some are negative", "pit", None, "tonnes")
        elif not tonnes.any():
            issues.error("Block tonnes: every block has 0", "pit", None, "tonnes")
        grade = None if blank(p.get("grade")) else self.blocks(p["grade"], "Block grade", "pit", None, "grade")

        # Resources (after the solver's resource 0, the pit's tonnes).
        R = 1 + len(lists["resources"])
        lower, upper = np.full((R, T), -np.inf), np.full((R, T), np.inf)
        for r, item in enumerate(lists["resources"], 1):
            what = self.name("resources", item)
            lower[r] = self.periods(item.get("lower"), f"{what} minimum", "resources", item["id"], "lower", -np.inf)
            upper[r] = self.periods(item.get("upper"), f"{what} limit", "resources", item["id"], "upper", np.inf)
            if np.isposinf(lower[r]).any():
                issues.error(f"{what}: its minimum can't be infinite", "resources", item["id"], "lower")
            if (lower[r] > upper[r]).any():
                issues.error(f"{what}: its minimum is above its limit", "resources", item["id"], "lower")

        # Destinations.
        E = len(lists["destinations"])
        if not E:
            issues.error("Add at least one path for the blocks", "pit")
        profit = np.zeros((n, max(E, 1)))
        uses = [np.vstack([tonnes, np.zeros((R - 1, n))]) for _ in range(max(E, 1))]
        for e, item in enumerate(lists["destinations"]):
            what = self.name("destinations", item)
            profit[:, e] = self.blocks(item.get("profit"), f"{what} value", "destinations", item["id"], "profit", 0.0)
            for rid, formula in (item.get("use") or {}).items():
                r = self.ref("resources", rid, f"{what} use", "destinations", item["id"], "use")
                if r is not None:
                    use = self.blocks(formula, f"{what} use of {lists['resources'][r].get('name')}", "destinations",
                                      item["id"], f"use:{rid}", 0.0)
                    if (use < 0).any():  # a ratio written as a limit of 0; the LP is fine with it
                        self.ratios.add(rid)
                        issues.warning(f"{what}: its use of {lists['resources'][r].get('name')} is negative for some "
                                       "blocks, so a block schedule may be hard to find", "destinations", item["id"],
                                       f"use:{rid}")
                    uses[e][1 + r] = use

        # Materials and what blocks make of them.
        materials = []
        for item in lists["materials"]:
            capacity = self.number(item.get("capacity"), f"{self.name('materials', item)} storage", "materials",
                                   item["id"], "capacity", 0.0)
            if capacity < 0:
                issues.error(f"{self.name('materials', item)}: storage can't be negative", "materials", item["id"], "capacity")
            materials.append(bzn.Material(item.get("name") or item["id"], capacity=max(capacity, 0.0)))
        outputs, output_ids, carried = [], [], []
        for item in lists["outputs"]:
            e = self.ref("destinations", item.get("destination"), "Yield", "outputs", item["id"], "destination")
            m = self.ref("materials", item.get("material"), "Yield", "outputs", item["id"], "material")
            if e is None or m is None:
                continue
            what = f"Yield of {materials[m].name} from {lists['destinations'][e].get('name')}"
            made = self.blocks(item.get("yield"), what, "outputs", item["id"], "yield")
            if (made < 0).any():
                issues.error(f"{what}: negative for {int((made < 0).sum()):,} blocks (use max(0, ...))",
                             "outputs", item["id"], "yield")
            elif not made.any():
                issues.warning(f"{what}: 0 for every block", "outputs", item["id"], "yield")
            outputs.append(bzn.Output(e, m, made))
            output_ids.append(item["id"])
            carried.append(self._carried(item, made, what))

        # Processes.
        processes, sinks, steps = [], [], []
        for k, item in enumerate(lists["processes"]):
            what, me = self.name("processes", item), ("processes", item["id"])
            m = self.ref("materials", item.get("input"), f"{what} input", *me, "input")
            rates = {}
            for mid, value in (item.get("outputs") or {}).items():
                o = self.ref("materials", mid, f"{what} output", *me, "outputs")
                if o is not None:
                    rates[o] = self.number(value, f"{what}: rate of {materials[o].name}", *me, f"outputs:{mid}")
                    if rates[o] < 0:
                        issues.error(f"{what}: a rate can't be negative", *me, f"outputs:{mid}")
                    if o == m:
                        issues.error(f"{what} makes its own input", *me, f"outputs:{mid}")
            value = self.number(item.get("value"), f"{what} value", *me, "value", 0.0)
            for sid, share in (item.get("sinks") or {}).items():
                s = self.ref("sinks", sid, f"{what} sink", *me, "sinks")
                if s is not None:
                    share = self.number(share, f"{what}: rate to {lists['sinks'][s].get('name')}", *me, f"sinks:{sid}", 1.0)
                    price = self.number(lists["sinks"][s].get("price"), f"{self.name('sinks', lists['sinks'][s])} price",
                                        "sinks", sid, "price", 0.0)
                    if share < 0:
                        issues.error(f"{what}: a rate can't be negative", *me, f"sinks:{sid}")
                    value += share * price
                    sinks.append((sid, k, share, price))
            use = np.zeros(R)
            for rid, amount in (item.get("use") or {}).items():
                r = self.ref("resources", rid, f"{what} use", *me, "use")
                if r is not None:
                    use[1 + r] = self.number(amount, f"{what}: use of {lists['resources'][r].get('name')}", *me, f"use:{rid}", 0.0)
            limit = None
            if not blank(item.get("limit")):
                limit = self.periods(item["limit"], f"{what} limit", *me, "limit", np.inf)
                if (limit < 0).any():
                    issues.error(f"{what}: its limit can't be negative", *me, "limit")
            for key, v in [("value", value)] + [(f"use:{i}", u) for i, u in enumerate(use)]:
                if not np.isfinite(v):
                    issues.error(f"{what}: its {key.split(':')[0]} must be finite", *me, key)
            processes.append(bzn.Process(item.get("name") or item["id"], 0 if m is None else m, outputs=rates,
                                         value=value, use=use if use.any() else None, limit=limit))
            steps.append(self._step(item, what, rates, materials, R))

        # Investments.
        investments = []
        for item in lists["investments"]:
            what, me = self.name("investments", item), ("investments", item["id"])
            r = self.ref("resources", item.get("resource"), what, *me, "resource")
            added = self.periods(item.get("added"), f"{what}: capacity added", *me, "added", 0.0)
            capex = self.number(item.get("capex"), f"{what}: cost", *me, "capex", 0.0)
            first = 1 if blank(item.get("first")) else int(self.number(item["first"], f"{what}: first period", *me, "first"))
            last = T if blank(item.get("last")) else int(self.number(item["last"], f"{what}: last period", *me, "last"))
            if not 1 <= first <= last <= T:
                issues.error(f"{what}: build periods {first} to {last} aren't within 1 to {T}", *me, "first")
                first, last = 1, T
            if (added < 0).any() or not np.isfinite(added).all():
                issues.error(f"{what}: the capacity it adds must be finite and not negative", *me, "added")
            elif not added[first - 1:].any():
                issues.warning(f"{what} adds no capacity", *me, "added")
            if r is None:
                continue
            if not np.isfinite(upper[1 + r, first - 1:]).all():
                issues.error(f"{what}: {lists['resources'][r].get('name')} needs a limit to add to "
                             "(0 for a plant not yet built)", "resources", item.get("resource"), "upper")
            investments.append(bzn.Investment(item.get("name") or item["id"], 1 + r, added, capex, first - 1, last - 1))

        network = bzn.Network(materials, outputs, processes, investments)
        targets = self._blends(network, bzn, sinks, output_ids, steps)
        self._flow_warnings(network, upper)
        self._open_early(uses, upper, tonnes, investments)
        names = [d.get("name") or d["id"] for d in lists["destinations"]]
        routes, path_profit, own = None, profit, network
        if lists["contents"] and E and not issues.errors:
            routes = self._routes(network, profit, uses, lower, upper, names, carried, steps, targets)
        if routes is not None:
            network.blends = [nc.spread_blend(b, routes) for b in network.blends]
            routes.network.blends = network.blends + routes.network.blends
            network, profit, uses, names = routes.network, routes.profit, routes.uses, routes.names
            lower, upper = routes.lower, routes.upper
            sinks = [(sid, int(q), share, price) for sid, k, share, price in sinks
                     for q in np.flatnonzero(routes.process_of == k)]
        path_of, process_of, material_of = (
            (routes.path_of, routes.process_of, routes.material_of) if routes is not None else
            (np.arange(profit.shape[1]), np.arange(len(network.processes)), np.arange(len(network.materials))))
        self._minimums(lower, uses, network.processes)
        problem = Problem(
            profit, uses, lower, upper, discount, network, names,
            tonnes, grade, p.get("grade_label") or (str(p["grade"]) if grade is not None else ""),
            self._guess(profit, network), self.index, self._feed_resources(uses), sinks,
            self.sources, path_of, process_of, material_of, own.outputs, own.materials, own.processes, path_profit, routes,
        )
        if not issues.errors:
            # The solver's own checks, for anything missed above.
            try:
                bzn._check(network, profit.shape[1], len(upper), T)
                bzn.process_limits(network, uses, upper, T)
            except ValueError as error:
                issues.error(str(error)[:1].upper() + str(error)[1:])
        return problem

    def _carried(self, item, made, what):
        """What each block's output holds of each content, (contents, blocks)."""
        lists, me = self.lists, ("outputs", item["id"])
        out = np.zeros((len(lists["contents"]), self.formulas.n))
        for cid, formula in (item.get("carries") or {}).items():
            j = self.ref("contents", cid, what, *me, "carries")
            if j is None:
                continue
            name = lists["contents"][j].get("name") or cid
            out[j] = self.blocks(formula, f"{what}: {name}", *me, f"carries:{cid}", 0.0)
            if (out[j] < 0).any():
                self.issues.error(f"{what}: {name} is negative for {int((out[j] < 0).sum()):,} blocks (use max(0, ...))",
                                  *me, f"carries:{cid}")
            elif ((out[j] > 0) & (made <= 0)).any():
                self.issues.error(f"{what}: {int(((out[j] > 0) & (made <= 0)).sum()):,} blocks have {name} but make no tonnes",
                                  *me, f"carries:{cid}")
        return out

    def _step(self, item, what, rates, materials, R):
        """A process' ``network_contents.Step``."""
        lists, me = self.lists, ("processes", item["id"])
        names = [c.get("name") or c["id"] for c in lists["contents"]]
        K, at = len(names), {"": 0, **{c["id"]: j + 1 for j, c in enumerate(lists["contents"])}}
        finite = lambda v, text, key: v if np.isfinite(v) else self.issues.error(f"{text} must be finite", *me, key) or 0.0  # noqa: E731

        def number(value, text, key):
            return finite(self.number(value, f"{what}: {text}", *me, key, 0.0), f"{what}: {text}", key)

        value, use, tables, shares = np.zeros(K), np.zeros((R, K)), {}, {}
        if not K:
            return nc.Step(tables, value, use, shares)
        for cid, v in (item.get("value_per") or {}).items():
            j = self.ref("contents", cid, f"{what} value", *me, "value_per")
            if j is not None:
                value[j] = number(v, f"value per unit of {names[j]}", f"value_per:{cid}")
        for rid, row in (item.get("use_per") or {}).items():
            r = self.ref("resources", rid, f"{what} use", *me, "use_per")
            for cid, v in row.items():
                j = self.ref("contents", cid, f"{what} use", *me, "use_per")
                if r is not None and j is not None:
                    use[1 + r, j] = number(v, f"use of {lists['resources'][r].get('name')} per unit of {names[j]}",
                                           f"use_per:{rid}:{cid}")
        for sid, share in (item.get("sinks") or {}).items():
            if sid not in self.index["sinks"]:
                continue
            shares[sid] = number(1.0 if blank(share) else share, "rate", f"sinks:{sid}")
            sink = lists["sinks"][self.index["sinks"][sid]]
            for cid, price in (sink.get("pays") or {}).items():
                j = self.ref("contents", cid, f"{self.name('sinks', sink)} price", "sinks", sid, "pays")
                if j is not None:
                    price = self.number(price, f"{self.name('sinks', sink)} price of {names[j]}", "sinks", sid, f"pays:{cid}", 0.0)
                    value[j] += shares[sid] * finite(price, f"{self.name('sinks', sink)} price of {names[j]}", f"pays:{cid}")
        for mid in item.get("outputs") or {}:
            if mid not in self.index["materials"]:
                continue
            m = self.index["materials"][mid]
            if not np.isfinite(rates[m]):
                self.issues.error(f"{what}: rate of {materials[m].name} must be finite", *me, f"outputs:{mid}")
                continue
            A, rows = np.zeros((K + 1, K + 1)), (item.get("rates") or {}).get(mid) or {}
            A[0, 0] = rates[m]
            for made, row in rows.items():
                if made not in at:
                    self.ref("contents", made, f"{what} rates", *me, "rates")
                    continue
                part = names[at[made] - 1] if made else "tonnes"
                for per, v in row.items():
                    if per not in at:
                        self.ref("contents", per, f"{what} rates", *me, "rates")
                    elif made or per:
                        A[at[made], at[per]] = number(v, f"{part} in {materials[m].name} per {'unit of ' + names[at[per] - 1] if per else 'tonne'}",
                                                      f"rates:{mid}:{made}:{per}")
            for j, c in enumerate(lists["contents"]):
                if c["id"] in rows:
                    continue
                if A[0, 1:].any():  # the same grade wouldn't be linear
                    self.issues.error(f"{what}: say how much {names[j]} goes into {materials[m].name}, as its tonnes depend on contents",
                                      *me, f"rates:{mid}:{c['id']}:{c['id']}")
                else:
                    A[1 + j, 1 + j] = rates[m]
            tables[m] = A
        for j in range(K):
            out = sum(A[1 + j, 1 + j] for A in tables.values()) + sum(shares.values())
            if out > 1 + 1e-9 and tables:
                self.issues.warning(f"{what} passes on {out:g} times the {names[j]} it takes", *me, "rates")
        return nc.Step(tables, value, use, shares)

    def _routes(self, network, profit, uses, lower, upper, names, carried, steps, targets):
        """The problem with its contents followed (``network_contents``), or
        ``None`` if they can't be."""
        lists, piles = self.lists, {}
        for m, item in enumerate(lists["materials"]):
            what, me = f"{self.name('materials', item)}: what a tonne holds", ("materials", item["id"])
            set_ = item.get("contents") or {}
            piles[m] = []
            for c in lists["contents"]:
                v = set_.get(c["id"])
                if blank(v) or v in nc.PILES:
                    piles[m].append("lowest" if blank(v) else v)
                    continue
                v = self.number(v, what, *me, f"contents:{c['id']}")
                if not 0 <= v < np.inf:
                    self.issues.error(f"{what} must be finite and not negative", *me, f"contents:{c['id']}")
                piles[m].append(v)
        if self.issues.errors:
            return None
        contents = nc.Contents([c.get("name") or c["id"] for c in lists["contents"]], carried, steps, targets, piles)
        try:
            routes, warnings = nc.build_routes(network, contents, profit, uses, lower, upper, names)
        except nc.RouteError as error:
            message, kind, index = str(error), error.kind, error.index
            self.issues.error(message, kind, lists[kind][index]["id"] if kind else None)
            return None
        for message, kind, index in warnings:
            self.issues.warning(message, kind, lists[kind][index]["id"])
        for t, blend in zip(targets, routes.network.blends):  # a pile's assumed grade that flatters the feed
            taken = {network.processes[routes.process_of[q]].input for q, _, _ in blend.flows()}
            for limit, safe, word in ((t.lower, "lowest", "minimum"), (t.upper, "highest", "maximum")):
                for m in sorted(taken):
                    how = piles[m][t.content]
                    if np.isfinite(limit).any() and m in routes.piles and network.materials[m].capacity > 0 and how in nc.PILES and how != safe:
                        self.issues.warning(f"Grade target “{t.name}”: {network.materials[m].name} counts at its {how} "
                                            f"{contents.names[t.content]}, so the {word} may not really be met", "blends", t.id)
        return routes

    def _sink_sources(self, sids, network, sinks):
        """What the feed of some sinks (counted together) is made of: ``[(output, weight)]``, blocks whose
        grade is followed all the way, and ``[(process, weight)]``, flows that
        count at one grade.

        Blocks can be followed through a material if it can't be stored and
        every process taking it passes the same share of it on to the sinks, so
        what arrives in a period is that share of what the blocks made in it.
        A process that only moves a material (one output, 1 for 1) is seen
        through. Past a stockpile, a split with other sinks or a process that
        changes the material, the grade of what arrives would depend on two
        unknowns at once (the pooling problem), so it counts at one grade."""
        processes, M = network.processes, len(network.materials)
        direct = np.zeros(len(processes))
        elsewhere = np.zeros(len(processes), bool)  # sends to other sinks
        for s, k, share, _ in sinks:
            if s in sids:
                direct[k] += share
            elsewhere[k] |= s not in sids and share > 0
        known = {}

        def moves(k):
            """The material a process only moves its input to, or None."""
            made = {m: r for m, r in processes[k].outputs.items() if r > 0}
            if direct[k] > 0 or elsewhere[k] or len(made) != 1:
                return None
            (m, rate), = made.items()
            return m if abs(rate - 1) < 1e-12 else None

        def passed_on(k):
            m = moves(k)
            return direct[k] if m is None else share_of(m)

        def share_of(m):
            """The share of a material that reaches the sink, 0 if it can't be followed."""
            if m not in known:
                known[m] = 0.0  # for a loop of processes
                takers = [k for k, q in enumerate(processes) if q.input == m]
                shares = [passed_on(k) for k in takers]
                if shares and network.materials[m].capacity <= 0 and np.ptp(shares) <= 1e-9 * max(shares):
                    known[m] = float(shares[0])
            return known[m]

        for m in range(M):
            share_of(m)
        blocks = [(o, known[out.material]) for o, out in enumerate(network.outputs) if known[out.material] > 0]
        flows = []
        for k, q in enumerate(processes):
            followed = known[q.input] > 0
            weight = 0.0 if followed else direct[k]
            if not (followed and moves(k) is not None):
                weight += sum(rate * known[m] for m, rate in q.outputs.items())
            if weight > 0:
                flows.append((k, float(weight)))
        return blocks, flows

    def _content_target(self, item, what, lo, hi, steps):
        """A grade target on a content, as a ``network_contents.Target``."""
        lists, me = self.lists, ("blends", item["id"])
        j = self.ref("contents", item["content"], what, *me, "content")
        if item.get("destinations"):
            self.issues.error(f"{what} is on a content, so it can't count blocks sent down a path: tick what reaches a sink, or what "
                              "a step takes", *me, "destinations")
        weights = np.zeros(len(steps))
        for pid in item.get("processes") or {}:
            k = self.ref("processes", pid, what, *me, "processes")
            if k is not None:
                weights[k] += 1
        for sid in item.get("sinks") or []:
            if self.ref("sinks", sid, what, *me, "sinks") is not None:
                weights += [s.sinks.get(sid, 0.0) for s in steps]
        self.sources[item["id"]] = dict(outputs=[], processes=[])
        if j is None:
            return None
        if not weights.any():
            self.issues.warning(f"{what} isn't attached to anything", *me, "destinations")
        return nc.Target(item.get("name") or item["id"], j, weights, lo, hi, item["id"])

    def _blends(self, network, bzn, sinks, output_ids, steps):
        """Adds the grade targets on formulas to the network, and returns
        those on contents."""
        lists, T, targets = self.lists, self.T, []
        process_ids = [q["id"] for q in lists["processes"]]
        for item in lists["blends"]:
            what, me = self.name("blends", item), ("blends", item["id"])
            lo = self.periods(item.get("lower"), f"{what} minimum", *me, "lower", -np.inf)
            hi = self.periods(item.get("upper"), f"{what} maximum", *me, "upper", np.inf)
            if (lo > hi).any():
                self.issues.error(f"{what}: its minimum is above its maximum", *me, "lower")
            if not (np.isfinite(lo).any() or np.isfinite(hi).any()):
                self.issues.warning(f"{what} has no minimum or maximum, so it " + (
                    "does nothing" if blank(item.get("content")) else "only reports the grade"), *me, "lower")
            if not blank(item.get("content")):
                target = self._content_target(item, what, lo, hi, steps)
                if target is not None:
                    targets.append(target)
                continue
            grade = self.blocks(item.get("grade"), f"{what} grade", *me, "grade")
            fed = []
            if item.get("destinations"):
                mass = self.blocks(item.get("tonnes"), f"{what} tonnes", *me, "tonnes")
            for did in item.get("destinations") or []:
                e = self.ref("destinations", did, what, *me, "destinations")
                if e is not None:
                    fed.append((e, grade, mass))

            own = {}

            def grade_of(o):
                """The grade of what blocks make as output ``o``."""
                if o not in own:
                    formula = (item.get("yields") or {}).get(output_ids[o])
                    out = network.outputs[o]
                    own[o] = grade if blank(formula) else self.blocks(
                        formula, f"{what}: grade of {network.materials[out.material].name} from "
                        f"{lists['destinations'][out.destination].get('name')}", *me, f"yields:{output_ids[o]}")
                return own[o]

            lows, highs = [], []

            def count(k, setting, key, weight, yields):
                """A process' input, at one grade."""
                g_lo = g_hi = 0.0
                if setting in ("worst", "average") or blank(setting):
                    process = network.processes[k]
                    made = [(out.tonnes, grade_of(o) if yields else grade)
                            for o, out in enumerate(network.outputs) if out.material == process.input]
                    made_by_process = any(process.input in q.outputs for q in network.processes)
                    if made_by_process or not any(w.any() for w, _ in made):
                        self.issues.error(f"{what}: {process.name} isn't fed only by blocks, so type the grade of "
                                          "what it takes", *me, f"{key}:{process_ids[k]}")
                    elif setting == "average":
                        g_lo = g_hi = float(sum(w @ g for w, g in made) / sum(w.sum() for w, _ in made))
                    else:
                        g_lo = float(min(g[w > 0].min() for w, g in made if w.any()))
                        g_hi = float(max(g[w > 0].max() for w, g in made if w.any()))
                else:
                    g_lo = g_hi = self.number(setting, f"{what}: grade of {network.processes[k].name}", *me,
                                              f"{key}:{process_ids[k]}")
                lows.append((k, g_lo, weight))
                highs.append((k, g_hi, weight))

            for pid, setting in (item.get("processes") or {}).items():
                k = self.ref("processes", pid, what, *me, "processes")
                if k is not None:
                    count(k, setting, "processes", 1.0, False)
            sids = [sid for sid in item.get("sinks") or [] if self.ref("sinks", sid, what, *me, "sinks") is not None]
            blocks, flows = self._sink_sources(set(sids), network, sinks) if sids else ([], [])
            if sids and self._content_made(set(sids), network, steps):
                self.issues.error(f"{what}: the tonnes that reach it depend on contents, so its grade has to be a content too", *me, "grade")
            fed += [(network.outputs[o].destination, grade_of(o), share * network.outputs[o].tonnes) for o, share in blocks]
            self.sources[item["id"]] = dict(outputs=[output_ids[o] for o, _ in blocks],
                                            processes=[process_ids[k] for k, _ in flows])
            for k, weight in flows:
                count(k, (item.get("counts") or {}).get(process_ids[k]), "counts", weight, True)
            if not fed and not lows:
                self.issues.warning(f"{what} isn't attached to anything", *me, "destinations")
                continue
            if not fed:  # no block's own grade counts
                low, high = lo[np.isfinite(lo)], hi[np.isfinite(hi)]
                if (len(low) and max(g for _, g, _ in lows) < low.min()) or (len(high) and min(g for _, g, _ in highs) > high.max()):
                    self.issues.warning(f"{what}: everything in this feed counts at a grade outside the limits, so nothing "
                                        "can be sent. Type a grade, or make what feeds it unable to be stored", *me, "lower")
            name = item.get("name") or item["id"]
            if lows == highs:
                network.blends.append(bzn.NetworkBlend(name, fed, lows, lo, hi))
            else:  # the pile's worst grade differs per side: one row set each
                if np.isfinite(lo).any():
                    network.blends.append(bzn.NetworkBlend(f"{name} (min)", fed, lows, lower=lo))
                if np.isfinite(hi).any():
                    network.blends.append(bzn.NetworkBlend(f"{name} (max)", fed, highs, upper=hi))
        return targets

    def _content_made(self, sids, network, steps):
        """Whether tonnes a step makes from contents go on to these sinks."""
        reach = {q.input for q, s in zip(network.processes, steps) if any(s.sinks.get(sid, 0) > 0 for sid in sids)}
        while True:
            more = {q.input for q in network.processes if any(m in reach for m in q.outputs)} - reach
            if not more:
                return any(m in reach and A[0, 1:].any() for s in steps for m, A in s.tables.items())
            reach |= more

    def _flow_warnings(self, network, upper):
        lists, issues = self.lists, self.issues
        made = {o.material for o in network.outputs} | {m for q in network.processes for m in q.outputs}
        used = {q.input for q in network.processes}
        for m, item in enumerate(lists["materials"]):
            what, me = self.name("materials", item), ("materials", item["id"])
            if m in made and m not in used:
                if network.materials[m].capacity > 0:
                    issues.warning(f"{what} is never used", *me)
                else:
                    issues.error(f"{what} is made but nothing takes it and it can't be stored: connect it to a processing or transportation "
                                 "step or a sink, or give it storage", *me)
            elif m not in made and m in used:
                issues.warning(f"Nothing makes {what[0].lower() + what[1:]}", *me)
            elif m not in made:
                issues.warning(f"{what} isn't connected to anything", *me)
        for d in lists["destinations"]:
            if not any(o.get("destination") == d["id"] for o in lists["outputs"]) and blank(d.get("profit")):
                issues.warning(f"{self.name('destinations', d)} earns nothing, costs nothing and makes nothing",
                               "destinations", d["id"], "profit")
        for s in lists["sinks"]:
            if not any(s["id"] in (q.get("sinks") or {}) for q in lists["processes"]):
                issues.warning(f"Nothing is sent to {self.name('sinks', s)[0].lower() + self.name('sinks', s)[1:]}", "sinks", s["id"])
        for r, item in enumerate(lists["resources"], 1):
            rid = item["id"]
            users = [x for k in ("destinations", "processes") for x in lists[k] if rid in (x.get("use") or {})]
            invests = any(i.get("resource") == rid for i in lists["investments"])
            if not users:
                issues.warning(f"Nothing uses {self.name('resources', item)[0].lower() + self.name('resources', item)[1:]}", "resources", rid)
            elif not invests and rid not in self.ratios and not upper[r].any():
                issues.warning(f"{self.name('resources', item)} has limit 0 in every period and no investment adds to it",
                               "resources", rid, "upper")
        patterns = 1.0
        for inv in network.investments:
            patterns *= inv.last - inv.first + 2
        if patterns > 20_000:
            issues.warning(f"{patterns:,.0f} combinations of builds: the search may be slow. Narrow the build periods",
                           "investments", lists["investments"][0]["id"], "first")

    def _open_early(self, uses, upper, tonnes, investments):
        """Blocks that can go to an optional destination before it is built,
        because they use none of what is built for it."""
        unbuilt = {i.resource for i in investments if upper[i.resource, 0] <= 0}
        for e, item in enumerate(self.lists["destinations"]):
            waits = [r for r in unbuilt if self.lists["resources"][r - 1]["id"] in (item.get("use") or {})
                     and self.lists["resources"][r - 1]["id"] not in self.ratios]
            if not waits:
                continue
            free = int(((tonnes > 0) & ~(uses[e][waits] > 0).any(axis=0)).sum())
            if free:
                names = " or ".join(str(self.lists["resources"][r - 1].get("name")) for r in waits)
                self.issues.warning(f"{self.name('destinations', item)}: {free:,} blocks use no {names}, so they can be "
                                    "sent here before it is built", "destinations", item["id"],
                                    f"use:{self.lists['resources'][waits[0] - 1]['id']}")

    def _minimums(self, lower, uses, processes):
        """Minimums no plan can meet: more than every block would use, for
        resources only blocks use. (The LP solver doesn't notice: it tries
        forever.)"""
        for r, item in enumerate(self.lists["resources"], 1):
            needed = np.maximum(lower[r], 0.0).sum()
            if needed > 0 and not any(q.use is not None and q.use[r] for q in processes):
                most = np.max([u[r] for u in uses], axis=0).clip(min=0).sum()
                if needed > most * (1 + 1e-9):
                    self.issues.error(f"{self.name('resources', item)}: its minimums add up to {needed:,.0f}, but all the "
                                      f"blocks together use at most {most:,.0f}", "resources", item["id"], "lower")

    def _guess(self, profit, network):
        """Destination profits with outputs at guessed prices, to seed the
        solver: a material is worth what its best process earns on it
        (capacities ignored), followed downstream."""
        price, _ = pit_limit.best_prices(network, rounds=min(len(network.materials) + 1, 50))
        guess = np.array(profit)
        for o in network.outputs:
            guess[:, o.destination] += price[o.material] * o.tonnes
        return guess

    def _feed_resources(self, uses):
        """The resource the 3D viewer calls the plant: the first one drawn
        as a box that blocks use, else the first some destinations don't."""
        for r, item in enumerate(self.lists["resources"], 1):
            if item.get("box") and any(u[r].any() for u in uses):
                return [r]
        for r in range(1, len(uses[0])):
            used = [u[r].any() for u in uses]
            if any(used) and not all(used):
                return [r]
        return [0]


def compile_problem(spec, pit):
    """``(problem, issues, numbers)``. ``problem`` is only fit to solve when
    ``issues.errors`` is empty. ``numbers``: the value of every formula that
    gives one number, by ``kind/id/key``."""
    compiler = _Compiler(spec, pit)
    problem = compiler.compile()
    return problem, compiler.issues, compiler.numbers


def problem_size(problem):
    """Rough counts of the LP the solver will see."""
    nB, E = problem.profit.shape
    T, net = len(problem.discount), problem.network
    builds = sum(i.last - i.first + 1 for i in net.investments)
    patterns = 1
    for i in net.investments:
        patterns *= i.last - i.first + 2
    return dict(blocks=nB, destinations=E, paths=len(problem.index.get("destinations", ())), periods=T, block_variables=nB * E * T,
                flow_variables=len(net.processes) * T, build_variables=builds, patterns=patterns)


# --------------------------------------------------------------------------
# Starting points.

SOLVE = dict(precision="accurate", max_flow="auto", master="auto", schedule=True, restarts=0, max_solves=12, highs="never", pit_limit=True)


def _constant(row):
    """A limit row as the file writes it: one number, or a list."""
    values = [None if not np.isfinite(v) else float(v) for v in row]
    return values[0] if all(v == values[0] for v in values) else values


def blank_problem(pit):
    """Just the pit."""
    m = pit.model
    grade = minelib.GRADE_COLUMNS.get(pit.name)
    tonnes = "1"
    if m is not None and m.num_resources:
        tonnes = f"max({', '.join(f'use0_{d}' for d in range(m.num_destinations))})" if m.num_destinations > 1 else "use0_0"
    return dict(
        format=1, name=f"{pit.name} problem", notes="",
        pit=dict(instance=pit.name, name="Open pit", periods=m.num_periods if m else 10,
                 discount_rate=m.discount_rate if m else 0.08, tonnes=tonnes,
                 grade=f"c{grade[1]}" if grade else "", grade_label=grade[0] if grade else "",
                 fields=[]),
        resources=[], destinations=[], materials=[], outputs=[], processes=[], sinks=[], investments=[], blends=[],
        solve=dict(SOLVE),
    )


def plain_problem(pit):
    """The instance's own PCPSP: its destinations, profits and resources."""
    if pit.model is None:
        raise ValueError(f"{pit.name} has no model file: start from a blank problem")
    spec, m = blank_problem(pit), pit.model
    lower, upper = m.limit_arrays()
    users = [[d for d in range(m.num_destinations) if pit.columns[f"use{r}_{d}"].any()] for r in range(m.num_resources)]
    # A plant: a capacity only one of several destinations uses.
    plants = {
        r for r in range(m.num_resources)
        if len(users[r]) == 1 < m.num_destinations and (pit.columns[f"use{r}_{users[r][0]}"] >= 0).all() and upper[r].any()
    }
    for r in range(m.num_resources):
        everywhere = len(users[r]) == m.num_destinations
        spec["resources"].append(dict(
            id=f"r{r + 1}", name="Mining" if everywhere and r == 0 else f"Plant {r}" if r in plants else f"Resource {r}",
            unit="t", lower=_constant(lower[r]), upper=_constant(upper[r]), box=r in plants))
    for d in range(m.num_destinations):
        use = {f"r{r + 1}": f"use{r}_{d}" for r in range(m.num_resources) if d in users[r]}
        plant = any(d in users[r] for r in plants)
        spec["destinations"].append(dict(id=f"d{d + 1}", name=f"Plant feed {d}" if plant else "Waste dump" if d == 0 else f"Path {d}",
                                         profit=f"profit{d}", use=use))
    return spec


def demo_problem(pit, mill_scale=0.6, stockpile=2e6, invest=(500_000.0, 2, 5)):
    """``bz_network.demo_network`` as a problem: a mill with two options, a
    concentrate B going to port two ways, tailings C dumped or reprocessed at
    an optional plant 2, and a low-grade stockpile."""
    m = pit.model
    if m is None or m.num_destinations != 2:
        raise ValueError(f"The processing demo needs a pit with two paths; {pit.name} "
                         f"has {m.num_destinations if m else 'no model file'}")
    use = [m.coefficients[d].toarray() for d in range(2)]
    # As the demo: every resource but the first (mining tonnes) is the mill's.
    # Without a mining resource (McLaughlin) they all are.
    mining = all(u[:, 0].any() for u in use)
    mill_use = [u[:, 1 if mining else 0:].sum() for u in use]
    if min(mill_use) != 0 or max(mill_use) == 0:
        raise ValueError(f"The processing demo needs one waste and one mill path; {pit.name} has others")
    waste, mill = int(np.argmin(mill_use)), int(np.argmax(mill_use))
    spec = blank_problem(pit)
    spec["name"] = f"{pit.name} processing demo"
    lower, upper = m.limit_arrays()
    T = m.num_periods
    tonnes = f"use0_{waste}" if mining else "max(use0_0, use0_1)"
    spec["pit"]["tonnes"] = "tonnes"
    spec["pit"]["fields"] = [
        dict(name="tonnes", formula=tonnes),
        dict(name="margin", formula=f"profit{mill} - profit{waste}"),
        dict(name="v", formula="max(margin, 0) / 1000"),
        dict(name="ore", formula="v > 0"),
        dict(name="margin_t", formula="divide(margin, tonnes)"),
        dict(name="lg_low", formula="quantile(margin_t, 0.2, margin_t > 0)"),
        dict(name="lg_high", formula="quantile(margin_t, 0.5, margin_t > 0)"),
        dict(name="low_grade", formula="margin_t >= lg_low and margin_t <= lg_high"),
    ]
    mill_rows = [r for r in range(m.num_resources) if not (mining and r == 0)]
    waste_use, mill_use1, mill_use2, reclaim_use = {}, {}, {}, {}
    if mining:
        spec["resources"].append(dict(id="mining", name="Mining", unit="t", lower=_constant(lower[0]),
                                      upper=_constant(upper[0]), box=False))
        waste_use["mining"] = "tonnes"
        mill_use1["mining"] = mill_use2["mining"] = f"use0_{mill}"
    for r in mill_rows:
        rid = "mill" if len(mill_rows) == 1 else f"mill{r}"
        spec["resources"].append(dict(id=rid, name="Plant A", unit="t", lower=None,
                                      upper=_constant(upper[r] * mill_scale), box=True))
        mill_use1[rid], mill_use2[rid] = f"use{r}_{mill}", f"1.3 * use{r}_{mill}"
        reclaim_use[rid] = f"total(use{r}_{mill}, low_grade) / total(tonnes, low_grade)"
    spec["resources"] += [
        dict(id="conveyor", name="Conveyor", unit="units", lower=None, upper=f"total(v) / 3 / {T}", box=False),
        dict(id="plant2", name="Plant 2", unit="t", lower=None, upper=0.0, box=False),
    ]
    cost = f"profit{waste}"
    spec["destinations"] = [
        dict(id="waste", name="Waste dump", note="mining cost only", profit=cost, use=dict(waste_use)),
        dict(id="opt1", name="Option 1", note="1.0× mill time", profit=cost, use=dict(mill_use1)),
        dict(id="opt2", name="Option 2", note="1.3× mill time", profit=cost, use=dict(mill_use2)),
        dict(id="lgpile", name="Low-grade stockpile", note="waste cost · LG band", profit=cost, use=dict(waste_use)),
    ]
    spec["materials"] = [
        dict(id="B", name="B", unit="unit", note="concentrate", capacity=0),
        dict(id="C", name="C", unit="t", note="tailings", capacity="inf"),
        dict(id="LG", name="LG", unit="t", note="LG ore", capacity=stockpile),
    ]
    spec["outputs"] = [
        dict(id="o1", destination="opt1", material="B", **{"yield": "0.80 * v"}),
        dict(id="o2", destination="opt1", material="C", **{"yield": "where(ore, 0.5 * tonnes, 0)"}),
        dict(id="o3", destination="opt2", material="B", **{"yield": "0.95 * v"}),
        dict(id="o4", destination="lgpile", material="LG", **{"yield": "where(low_grade, tonnes, 0)"}),
    ]
    floor = "lowest(margin_t, low_grade)"
    spec["processes"] = [
        dict(id="conv", name="B to port: conveyor", input="B", outputs={}, sinks={"port": 1}, value=-20,
             use={"conveyor": 1}, limit=None),
        dict(id="road", name="B to port: road train", input="B", outputs={}, sinks={"port": 1}, value=-60, use={}, limit=None),
        dict(id="cdump", name="C dump", input="C", outputs={}, sinks={"dump": 1}, value=-1, use={}, limit=None),
        dict(id="p2", name="Plant 2", input="C", outputs={"B": "0.3 * total(v) / total(0.5 * tonnes, ore)"}, sinks={},
             value=-2, use={"plant2": 1}, limit=None),
        dict(id="reclaim", name="Reclaim LG ore", note="mill time · rehandle", input="LG", outputs={"B": f"0.80 * {floor} / 1000", "C": 0.5}, sinks={},
             value=f"-0.05 * {floor}", use=reclaim_use, limit=None),
    ]
    spec["sinks"] = [dict(id="port", name="Port", price=1000), dict(id="dump", name="Dump", price=0)]
    capacity = mill_scale * float(np.min(upper[mill_rows])) / 3
    last = min(int(invest[2]), T)
    spec["investments"] = [dict(id="build2", name="Plant 2", resource="plant2", added=capacity, capex=invest[0],
                                first=min(int(invest[1]), last), last=last)]
    # Laid out as the schematic in the docs: the reclaim sits with the plant.
    place = dict(pit=(20, 250), waste=(360, 60), opt2=(360, 235), opt1=(360, 385), lgpile=(360, 720), reclaim=(360, 550),
                 B=(790, 200), C=(790, 520), LG=(730, 720), conv=(1060, 60), road=(1060, 200), p2=(1060, 410),
                 cdump=(1060, 590), port=(1360, 125), dump=(1360, 590))
    spec["pit"].update(x=place["pit"][0], y=place["pit"][1])
    for kind in ("destinations", "materials", "processes", "sinks"):
        for item in spec[kind]:
            item["x"], item["y"] = place[item["id"]]
    return spec


def options_problem(pit):
    """Ore that holds metal, treated one of two ways: option 1 makes a rich
    product and some middlings, option 2 keeps all the metal in more tonnes
    of product. The plan chooses block by block."""
    m, grade = pit.model, minelib.GRADE_COLUMNS.get(pit.name)
    if grade is None:
        raise ValueError(f"Processing options need a pit with a grade; {pit.name}'s isn't known. Start from a blank problem")
    spec = plain_problem(pit)
    plants = [d for d in spec["destinations"] if not d["name"].startswith("Waste")]
    if m.num_destinations != 2 or len(plants) != 1:
        raise ValueError(f"Processing options need a pit with one waste and one plant path; {pit.name} has others")
    (plant,), (waste,) = plants, [d for d in spec["destinations"] if d not in plants]
    spec["name"], percent = f"{pit.name} processing options", "%" in grade[0]
    spec["pit"]["fields"] = [
        dict(name="tonnes", formula=spec["pit"]["tonnes"]),
        dict(name="margin", formula=f"max({plant['profit']} - {waste['profit']}, 0)"),
        dict(name="ore", formula="margin > 0"),
        dict(name="metal", formula=f"where(ore, tonnes * c{grade[1]}{' / 100' if percent else ''}, 0)"),
    ]
    spec["pit"]["tonnes"] = "tonnes"
    plant.update(name="Plant feed", profit=waste["profit"])
    spec["contents"] = [dict(id="metal", name="Metal", unit="t" if percent else "unit")]
    spec["materials"] = [dict(id=i, name=i, unit="t", note=note, capacity=0)
                         for i, note in (("A", "ore"), ("B", "product"), ("C", "middlings"))]
    spec["outputs"] = [dict(id="y1", destination=plant["id"], material="A", carries={"metal": "metal"}, **{"yield": "where(ore, tonnes, 0)"})]
    price = "total(margin) / total(metal)"
    step = dict(input="A", sinks={}, use={}, limit=None, role="processing", value=0)
    move = dict(outputs={}, use={}, limit=None, value=0)
    spec["processes"] = [
        dict(step, id="o1", name="Option 1", note="product and middlings", outputs={"B": 0.5, "C": 0.3},
             rates={"B": {"metal": {"metal": 0.5}}, "C": {"metal": {"metal": 0.125}}}),
        dict(step, id="o2", name="Option 2", note="product only", outputs={"B": 0.8}, rates={"B": {"metal": {"metal": 1}}},
             value="-0.4 * total(margin) / total(tonnes, ore)"),
        dict(move, id="sb", name="B to port", input="B", sinks={"port": 1}),
        dict(move, id="sc", name="C to yard", input="C", sinks={"yard": 1}),
    ]
    spec["sinks"] = [dict(id="port", name="Port", price=0, pays={"metal": f"1.6 * {price}"}),
                     dict(id="yard", name="Yard", price=0, pays={"metal": f"0.6 * {price}"})]
    return spec


TEMPLATES = dict(demo=demo_problem, options=options_problem, plain=plain_problem, blank=blank_problem)
