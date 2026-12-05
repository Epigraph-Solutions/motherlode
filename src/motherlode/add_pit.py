# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Adding a pit to the home folder from MineLib files the page sends.

The files of one upload go to ``data/minelib/.adding/<upload>/`` as
``pit.blocks``, ``pit.prec``, ... (a zip file is unpacked there). Only when
they all read well does the folder become ``data/minelib/<name>/``, so a pit
in the list is always whole. An existing pit is never replaced.
"""

import re
import shutil
import time
import zipfile

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from motherlode import minelib, paths

ENDINGS = (".blocks", ".prec", ".pcpsp", ".cpit", ".upit")
SPARE = 1 << 30  # disk space to leave free
CHUNK = 1 << 20
UPLOAD = re.compile(r"[0-9a-f]{32}\Z")


def _adding():
    return paths.minelib_data() / ".adding"


def _folder(upload):
    if not UPLOAD.match(str(upload or "")):
        raise ValueError("Bad upload")
    return _adding() / upload


def _room(size):
    if shutil.disk_usage(paths.minelib_data()).free < size + SPARE:
        raise ValueError("There isn't enough disk space for these files")


def _copy(source, target, size):
    left = size
    with open(target, "xb") as f:
        while left > 0:
            data = source.read(min(CHUNK, left))
            if not data:
                raise ValueError("The upload stopped part way")
            f.write(data)
            left -= len(data)


def cancel(upload):
    """Forget an upload."""
    shutil.rmtree(_folder(upload), ignore_errors=True)


def receive(upload, filename, stream, size):
    """Take one file of an upload: ``size`` bytes from ``stream``."""
    folder, name = _folder(upload), str(filename or "").lower()
    ending = next((e for e in (*ENDINGS, ".zip") if name.endswith(e)), None)
    if ending is None:
        cancel(upload)
        raise ValueError(f"{filename} isn't a MineLib file")
    paths.minelib_data().mkdir(parents=True, exist_ok=True)
    for old in _adding().iterdir() if _adding().is_dir() else []:  # left by a crash
        if old != folder and time.time() - old.stat().st_mtime > 86_400:
            shutil.rmtree(old, ignore_errors=True)
    try:
        _room(size)
        folder.mkdir(parents=True, exist_ok=True)
        if ending != ".zip":
            _place(stream, folder, ending, size)
            return
        packed = folder / "upload.zip"
        _copy(stream, packed, size)
        _unpack(packed, folder, filename)
        packed.unlink()
    except BaseException:
        cancel(upload)
        raise


def _place(stream, folder, ending, size):
    target = folder / f"pit{ending}"
    if target.exists():
        raise ValueError(f"There are two {ending} files. Choose one of each kind")
    _copy(stream, target, size)


def _unpack(packed, folder, filename):
    """The MineLib files in a zip file, wherever in it they are. Their names
    in it are only looked at for their endings."""
    try:
        with zipfile.ZipFile(packed) as z:
            wanted = []
            for info in z.infolist():
                base = info.filename.rsplit("/", 1)[-1].lower()
                ending = next((e for e in ENDINGS if base.endswith(e)), None)
                if ending and not info.is_dir() and not base.startswith("."):
                    wanted.append((info, ending))
            if not wanted:
                raise ValueError(f"{filename} has no MineLib files in it")
            _room(sum(info.file_size for info, _ in wanted))
            for info, ending in wanted:
                with z.open(info) as source:
                    _place(source, folder, ending, info.file_size)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as error:
        raise ValueError(f"{filename} can't be unpacked: {error}") from None


def _read(reader, path, *args):
    """Read a file, with errors a person can act on."""
    what = f"The {path.suffix} file"
    try:
        return reader(path, *args)
    except UnicodeDecodeError:
        raise ValueError(f"{what} isn't a text file") from None
    except MemoryError:
        raise ValueError(f"{what} needs more memory than there is") from None
    except ValueError as error:
        text = str(error)
        text = re.sub(re.escape(str(path)) + r":(\d+):", what + r", line \1:", text).replace(str(path), what)
        raise ValueError(text if text.startswith(what) else f"{what} can't be read: {text}") from None
    except (IndexError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{what} can't be read. Something is missing or out of place in it ({error})") from None


def _check(folder):
    """Read an upload's files. Returns what is in them and any warnings."""
    for ending, what in ((".blocks", "the block model"), (".prec", "which blocks must be dug before which")):
        if not (folder / f"pit{ending}").is_file():
            raise ValueError(f"The {ending} file is missing ({what})")
    warnings = []
    blocks = _read(minelib.read_blocks, folder / "pit.blocks")
    n = len(blocks.id)
    if not all(np.isfinite(v).all() for v in (blocks.x, blocks.y, blocks.z)):
        raise ValueError("The .blocks file has a position that isn't a number")

    arcs = _read(minelib.read_precedence, folder / "pit.prec", n)
    if not len(arcs):
        warnings.append("No block has to wait for another, so every block can be dug straight away.")
    else:
        graph = sp.csr_matrix((np.ones(len(arcs), dtype=np.int8), (arcs[:, 0], arcs[:, 1])), shape=(n, n))
        if (arcs[:, 0] == arcs[:, 1]).any() or connected_components(graph, connection="strong")[0] < n:
            raise ValueError("The .prec file has blocks that wait for each other in a circle, so they can never be dug")
        step = blocks.z[arcs[:, 1]] - blocks.z[arcs[:, 0]]
        if (step < 0).all():
            warnings.append("Every block waits for blocks with a lower z, so z seems to count downwards. Motherlode "
                            "needs z to count upwards: it can solve the LP, but not make a block schedule.")
        elif (step <= 0).any():
            warnings.append(f"{int((step <= 0).sum()):,} times, a block waits for one that isn't above it. Motherlode "
                            "can solve the LP, but not make a block schedule.")

    out = dict(blocks=n, precedences=len(arcs), model=False, warnings=warnings)
    path = folder / "pit.pcpsp"
    if not path.is_file():
        warnings.append("There is no .pcpsp file, so there are no values, limits or periods. Start from Blank.")
        return out
    model = _read(minelib.read_model, path)
    if model.type != "PCPSP":
        raise ValueError(f"The .pcpsp file holds another kind of problem ({model.type})")
    if model.num_blocks != n:
        raise ValueError(f"The .pcpsp file has {model.num_blocks:,} blocks, but the .blocks file has {n:,}. "
                         "Are they from the same pit?")
    _read(lambda _: model.limit_arrays(), path)
    if model.num_periods < 1 or model.num_destinations < 1 or not np.isfinite(model.profit).all():
        raise ValueError("The .pcpsp file needs at least one period and one path, and a number for every value")
    if model.general_constraints:
        warnings.append("The .pcpsp file has general side constraints. Motherlode leaves those out.")
    out.update(model=True, periods=model.num_periods, destinations=model.num_destinations, resources=model.num_resources)
    return out


def finish(upload, name):
    """Check an upload and make it the pit ``name``. If anything is wrong the
    upload is forgotten. From here on it can't be cancelled: its folder gets
    another name first, so no file can go while it is being checked."""
    folder = _adding() / f"{_folder(upload).name}.checking"
    try:
        _folder(upload).rename(folder)
    except OSError:
        raise ValueError("No files arrived") from None
    try:
        data = paths.minelib_data()
        if name.lower() in {f.name.lower() for f in data.iterdir()}:
            raise ValueError(f"There is already a pit called “{name}”. Choose another name")
        out = _check(folder)
        for ending in ENDINGS:
            if (folder / f"pit{ending}").is_file():
                (folder / f"pit{ending}").rename(folder / f"{name}{ending}")
        folder.rename(data / name)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return dict(out, name=name)
