#!/bin/bash
# All checks of validate.py (Linux, one GPU), with the new files in a scratch directory; archive and bposd need
# BBPEPS_ARCHIVE (see validate.py).  Usage: validate.sh [shots of gross] [shots of colour]
cd "$(dirname "$0")"; PY=${PYTHON:-python3}; PYB=${PYTHON_BPOSD:-$PY}   # PYTHON: with bbpeps and CuPy; PYTHON_BPOSD: with ldpc
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 CUPY_CACHE_DIR=${CUPY_CACHE_DIR:-$HOME/.cupy_bbpeps}
T=../../validate_out; rm -rf $T; mkdir -p $T/ml $T/bposd; NG=${1:-200}; NC=${2:-50}
( for p in 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.11; do $PYB sample_bposd.py gross 12 6 --p $p --shots 1000 --out $T/bposd > /dev/null 2>>$T/bposd.err & done; wait
  $PYB validate.py bposd $T/bposd 2>&1 | tail -12 ) &
$PY -u validate.py distance 2>&1 | grep -v "screen size" || exit 1
$PY -u validate.py kernels 2>&1 | grep -v "screen size" || exit 1
for p in 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.11; do $PY sample_ml.py gross 12 6 --p $p --shots $NG --out $T/ml 2>&1 | grep -i -E "error|Traceback"; done
for p in 0.100 0.105 0.110 0.115 0.120; do $PY sample_ml.py colour 15 15 --p $p --shots $NC --out $T/ml 2>&1 | grep -i -E "error|Traceback"; done
$PY -u validate.py archive $T/ml 2>&1 | grep -v "screen size"
wait
echo VALIDATION FINISHED
