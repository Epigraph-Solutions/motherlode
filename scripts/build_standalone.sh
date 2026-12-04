#!/usr/bin/env bash
# Build the CPU version of Motherlode as a single executable with Nuitka:
#
#     scripts/build_standalone.sh
#     build/motherlode
#
# That one file is the whole program. It needs no Python, but likely needs a
# glibc as new as this machine's. The first time it runs, it unpacks itself into
# ~/.cache/motherlode/app/<version and build time>; later runs start from there.
# Folders left by older builds can be deleted.
#
# Needs gcc and a Python (3.11 or newer) with its development headers: on
# Ubuntu, `sudo apt install python3-dev`, or use one that uv installed.
#
#     PYTHON=...  the Python to build with (default: python3)
#     JOBS=...    C files compiled at once (default: 8; lower it if memory runs out)
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-8}

"$PYTHON" -c 'import os, sys, sysconfig
sys.exit(not os.path.exists(os.path.join(sysconfig.get_path("include"), "Python.h")))' || {
    echo "$PYTHON has no development headers (Python.h): see the top of $0" >&2
    exit 1
}

# A fresh environment without Jaddle and JAX, which the CPU version doesn't use.
"$PYTHON" -m venv --clear build/venv
build/venv/bin/pip install -q . nuitka patchelf zstandard

# Each build unpacks into its own folder, so a new build never runs old files.
STAMP="$(PYTHONPATH=src build/venv/bin/python -c 'import motherlode; print(motherlode.__version__)')-$(date +%Y%m%d%H%M%S)"

# Nuitka puts OR-Tools' libraries in the program twice: in ortools/.libs, where
# OR-Tools looks for them, and again at the top, which is left out here. They are
# named one by one, as other packages have libraries with names much like them.
# libbz2 and libz stay: Python needs them at the top too.
SKIP=()
OR_LIBS=$(build/venv/bin/python -c 'import os, ortools; print(os.path.join(os.path.dirname(ortools.__file__), ".libs"))')
for lib in "$OR_LIBS"/lib*; do
    case ${lib##*/} in
        libbz2.* | libz.*) ;;
        *) SKIP+=("--noinclude-dlls=${lib##*/}") ;;
    esac
done
# SciPy's larger parts that are never used.
for part in stats integrate interpolate ndimage; do
    SKIP+=("--nofollow-import-to=scipy.$part")
done

# Nuitka can't call the executable "motherlode" while it builds: the folder with
# the package's data files has that name. It is renamed afterwards.
PATH="$PWD/build/venv/bin:$PATH" PYTHONPATH="$PWD/src" build/venv/bin/python -m nuitka \
    --mode=onefile --onefile-tempdir-spec="{CACHE_DIR}/motherlode/app/$STAMP" \
    --python-flag=-m --assume-yes-for-downloads \
    --include-package=motherlode --include-package-data=motherlode \
    --nofollow-import-to=jax --nofollow-import-to=jaddle --nofollow-import-to=pandas \
    --nofollow-import-to=pytest --nofollow-import-to='*.tests' \
    "${SKIP[@]}" \
    --output-dir=build/nuitka --output-filename=motherlode.bin \
    --jobs="$JOBS" --low-memory src/motherlode

mv build/nuitka/motherlode.bin build/motherlode
echo "Built build/motherlode"
