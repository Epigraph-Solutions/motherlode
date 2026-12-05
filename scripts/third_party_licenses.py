# SPDX-FileCopyrightText: 2026 Brendan van Rooyen trading as Epigraph Solutions
# SPDX-License-Identifier: AGPL-3.0-only
"""Write the license notices of everything a Nuitka build bundles.

    python scripts/third_party_licenses.py REPORT.xml DIST_FOLDER OUT.txt

Run it with the Python the program was built with (``build_standalone.sh``
does), after Nuitka has built it with ``--report=REPORT.xml``. It gathers:

- Python's own license;
- the license files of every Python distribution Nuitka compiled modules from;
- notices for libraries that OR-Tools' wheel bundles without their own
  license files (kept in ``scripts/third_party/``);
- the Debian copyright files of system libraries Nuitka copied in.

Every native library in DIST_FOLDER must be accounted for: if one comes from
nowhere it knows, the script stops with an error rather than writing an
incomplete list.
"""

import importlib.metadata as md
import subprocess
import sys
import sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent / "third_party"

# Libraries in OR-Tools' wheel whose notices its own LICENSE file lacks:
# (name, file name prefixes, notice file, where to get the source).
ORTOOLS_BUNDLED = [
    ("Abseil C++", ("libabsl_",), "abseil.txt", "https://github.com/abseil/abseil-cpp"),
    ("Protocol Buffers", ("libprotobuf", "libutf8_validity"), "protobuf.txt",
     "https://github.com/protocolbuffers/protobuf"),
    ("RE2", ("libre2",), "re2.txt", "https://github.com/google/re2"),
    ("zlib", ("libz.",), "zlib.txt", "https://github.com/madler/zlib"),
    ("bzip2", ("libbz2",), "bzip2.txt", "https://sourceware.org/bzip2/"),
    ("COIN-OR Cbc, Cgl, Clp, CoinUtils and Osi (Eclipse Public License 2.0; "
     "their source code is available from https://github.com/coin-or)",
     ("libCbc", "libCgl", "libClp", "libCoinUtils", "libOsi"), "coin-or.txt", "https://github.com/coin-or"),
    ("SCIP", ("libscip",), "scip.txt", "https://github.com/scipopt/scip"),
    ("HiGHS", ("libhighs",), "highs.txt", "https://github.com/ERGO-Code/HiGHS"),
]

# System libraries that are never copied in, so need no notice.
GLIBC = ("libc.so", "libm.so", "libpthread.so", "libdl.so", "librt.so", "libutil.so", "ld-linux")


def rule(title):
    return f"\n{'=' * 79}\n{title}\n{'=' * 79}\n\n"


def is_native(path):
    name = path.name
    return name.endswith(".so") or ".so." in name


def module_key(path):
    """``pkg/_mod.cpython-314-x86_64-linux-gnu.so`` as Nuitka names it: ``pkg/_mod.so``."""
    path = Path(path)
    if path.suffix == ".so" and "." in path.stem:
        path = path.with_name(path.name.split(".")[0] + ".so")
    return path.as_posix()


def distribution_files(dist):
    """The license files of a distribution, by the metadata's License-File or by name."""
    files = [f for f in dist.files or [] if f.parts and ".dist-info" in f.parts[0]]
    named = {*(dist.metadata.get_all("License-File") or [])}
    picked = [f for f in files if f.name in {Path(n).name for n in named}
              or any(w in f.name.upper() for w in ("LICEN", "COPYING", "NOTICE"))]
    return sorted({Path(f.locate()) for f in picked if Path(f.locate()).is_file()})


def debian_copyright(lib_name):
    """The copyright file of the Debian package that ships ``lib_name``."""
    found = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
    for line in found.splitlines():
        parts = line.strip().split(" => ")
        if len(parts) == 2 and parts[0].split()[0] == lib_name:
            real = Path(parts[1]).resolve()
            owner = subprocess.run(["dpkg-query", "-S", str(real)], capture_output=True, text=True)
            if owner.returncode == 0:
                package = owner.stdout.split(":")[0]
                copyright_file = Path("/usr/share/doc") / package / "copyright"
                if copyright_file.is_file():
                    return package, copyright_file
    return None


def main():
    report, dist_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    root = ET.parse(report).getroot()

    names = set()
    for module in root.iter("module"):
        names.update(n for n in module.get("distribution", "").split(",") if n)
    names.discard("motherlode")
    dists = sorted((md.distribution(n) for n in names), key=lambda d: d.metadata["Name"].lower())

    # Which file names each distribution installed, to place native libraries.
    # Libraries go by file name (Nuitka may move them up to the top folder), and
    # extension modules by package path.
    owned = {}
    for dist in dists:
        for f in dist.files or []:
            owned.setdefault(f.name, dist.metadata["Name"])
            owned.setdefault(module_key(f), dist.metadata["Name"])

    natives = sorted(p for p in dist_dir.rglob("*") if p.is_file() and is_native(p))
    dynload = Path(sysconfig.get_path("stdlib")) / "lib-dynload"  # the base Python's, even in a venv
    system, ortools_used, unknown = {}, set(), []
    for path in natives:
        name = path.name
        owner = owned.get(module_key(path.relative_to(dist_dir))) or owned.get(name)
        if owner:
            if owner == "ortools":
                for i, (_, prefixes, _, _) in enumerate(ORTOOLS_BUNDLED):
                    if name.startswith(prefixes):
                        ortools_used.add(i)
            continue
        if "/" not in module_key(path.relative_to(dist_dir)) and any(dynload.glob(name.split(".")[0] + ".*so")):
            continue  # part of Python itself
        if name.startswith(GLIBC):
            continue
        found = debian_copyright(name)
        if found:
            system.setdefault(found[0], (found[1], []))[1].append(name)
        else:
            unknown.append(str(path.relative_to(dist_dir)))
    if unknown:
        sys.exit("No license source known for:\n  " + "\n  ".join(unknown))

    parts = [
        "THIRD-PARTY LICENSES\n\n"
        "Motherlode is Copyright (C) 2026 Brendan van Rooyen trading as Epigraph\n"
        "Solutions, and licensed under the GNU Affero General Public License v3.0\n"
        "(see LICENSE). This program also contains the third-party software below,\n"
        "each under its own license.\n"
    ]

    stdlib_license = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
    parts.append(rule(f"Python {sysconfig.get_python_version()}") + stdlib_license.read_text())

    for dist in dists:
        title = f"{dist.metadata['Name']} {dist.version}"
        license_expr = dist.metadata.get("License-Expression") or ""
        if license_expr:
            title += f" ({license_expr})"
        texts = distribution_files(dist)
        if not texts:
            sys.exit(f"{dist.metadata['Name']} has no license file in its metadata")
        body = "\n\n".join(f"--- {t.name} ---\n\n{t.read_text(errors='replace')}" for t in texts)
        parts.append(rule(title) + body)

    for i in sorted(ortools_used):
        title, _, notice, source = ORTOOLS_BUNDLED[i]
        parts.append(rule(f"{title}, bundled in OR-Tools\nSource: {source}") + (HERE / notice).read_text())

    for package, (copyright_file, libs) in sorted(system.items()):
        parts.append(rule(f"{package} ({', '.join(sorted(libs))})") + copyright_file.read_text())

    out.write_text("".join(parts))
    print(f"Wrote {out}: {len(dists)} Python distributions, {len(ortools_used)} OR-Tools libraries, "
          f"{len(system)} system packages")


if __name__ == "__main__":
    main()
