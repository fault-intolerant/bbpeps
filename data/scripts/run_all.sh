#!/bin/bash
# The production run (Linux, one GPU): BP+OSD on the CPU and exact ML on the GPU, side by side.  Resumable; a
# second copy exits at once.  Start it detached:
#   setsid nohup bash run_all.sh > /dev/null 2>&1 &
exec 7>/tmp/bbpeps_run.lock; flock -n 7 || { echo "already running"; exit 0; }
cd "$(dirname "$0")"; PY=${PYTHON:-python3}; PYB=${PYTHON_BPOSD:-$PY}   # PYTHON: with bbpeps and CuPy; PYTHON_BPOSD: with ldpc
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 CUPY_CACHE_DIR=${CUPY_CACHE_DIR:-$HOME/.cupy_bbpeps}
D=..; mkdir -p $D/ml $D/bposd
echo "$(date -Is) START" >> $D/run_all.log
$PYB run.py bposd --out $D --jobs 8 >> $D/run_all.log 2>&1 &
$PY -u run.py ml --out $D 2>&1 | grep --line-buffered -v "screen size" >> $D/run_all.log
wait
$PY summarize.py $D > /dev/null 2>> $D/run_all.log
echo "$(date -Is) ALL DONE" >> $D/run_all.log
