#!/usr/bin/env bash
# Build the CPU version of Motherlode as a standalone program with Nuitka:
#
#     scripts/build_standalone.sh
#     build/nuitka/motherlode.dist/motherlode.bin
#
# Ship the whole motherlode.dist folder. It needs no Python, but likely needs a
# glibc as new as this machine's.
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
build/venv/bin/pip install -q . nuitka patchelf

# The executable can't be called "motherlode": the folder with the package's
# data files has that name.
PATH="$PWD/build/venv/bin:$PATH" PYTHONPATH="$PWD/src" build/venv/bin/python -m nuitka \
    --mode=standalone --python-flag=-m --assume-yes-for-downloads \
    --include-package=motherlode --include-package-data=motherlode \
    --nofollow-import-to=jax --nofollow-import-to=jaddle --nofollow-import-to=pandas \
    --nofollow-import-to=pytest --nofollow-import-to='*.tests' \
    --output-dir=build/nuitka --output-filename=motherlode.bin \
    --jobs="$JOBS" --low-memory src/motherlode

echo "Built build/nuitka/motherlode.dist/motherlode.bin"
