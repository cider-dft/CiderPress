#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
ulimit -s 20000

echo "GPAW TEST 1"
PYTHONHASHSEED=0 gdb -batch -ex=r -ex=where --args python -m pytest -s -c pytest_mpi.ini ciderpress/gpaw
