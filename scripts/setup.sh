#!/usr/bin/env bash
# Linux virtual environment (.venv) with the same pins as the Docker image: CPU torch plus requirements-cpu.txt
# (or the Linux lock, once it exists). Same pins, not bit-for-bit the same environment: Python itself and the system
# libraries come from this machine. Needs Python 3.12 as `python`, libgomp1 (OpenMP, for LightGBM) and libexpat1.
# Usage: bash scripts/setup.sh (it works from the repository root whatever the current folder)
set -euo pipefail
cd "$(dirname "$0")/.."

python -c 'import sys; assert sys.version_info[:2] == (3, 12), "needs Python 3.12, found " + sys.version'
python -m venv .venv
PY=.venv/bin/python

# CPU torch first (no CUDA packages), then everything else
$PY -m pip install --no-deps --require-hashes --index-url https://download.pytorch.org/whl/cpu -r docker/torch-cpu.txt
# the Linux lock (exact wheels, hash-checked) once it exists, else the pins it is made from
if [ -f requirements-linux.lock.txt ]; then
  $PY -m pip install --no-deps --require-hashes -r requirements-linux.lock.txt
else
  $PY -m pip install --no-deps -r requirements-cpu.txt
fi
# the project itself, built with the pinned setuptools already in the venv
$PY -m pip install --no-deps --no-build-isolation -e .
$PY -m pip check
echo "done: source .venv/bin/activate"
