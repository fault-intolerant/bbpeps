#!/bin/bash
# Coherent X rotations (Linux, one GPU): waits until enough memory is free, then runs the points of $1 (a file
# with one "code Lx Ly p shots [extra args]" per line) one after the other.  Resumable; a second copy exits.
#   setsid nohup bash run_coherent.sh points.txt > /dev/null 2>&1 &
exec 7>/tmp/bbpeps_coherent.lock; flock -n 7 || { echo "already running"; exit 0; }
cd "$(dirname "$0")"
PY=${PYTHON:-python3}   # with bbpeps and CuPy
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 CUPY_CACHE_DIR=${CUPY_CACHE_DIR:-$HOME/.cupy_bbpeps}
LOG=../coherent/run.log; mkdir -p ../coherent
free_now() {                       # at least 8 GB of RAM available
  local avail
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  [ "$avail" -ge 8 ]
}
wait_free() {
  until free_now; do echo "$(date -Is) waiting for memory" >> $LOG; sleep 300; done
}
echo "$(date -Is) START $1" >> $LOG
while read -r code Lx Ly p shots extra; do
  [ -z "$code" ] && continue; [[ "$code" == \#* ]] && continue
  wait_free
  t0=$(date +%s)
  if [ "$code" = mcmc ]; then        # "mcmc code Lx Ly p steps [args]": the MCMC cross-check
    args=($extra)
    nice -n 10 $PY -u mcmc_coherent.py $Lx $Ly $p --p $shots --steps ${args[0]} "${args[@]:1}" 2>&1 | grep --line-buffered -v "screen size" | tail -1 >> $LOG
  else
    nice -n 10 $PY -u sample_coherent.py $code $Lx $Ly --p $p --shots $shots $extra 2>&1 | grep --line-buffered -v "screen size" | tail -1 >> $LOG
  fi
  echo "$(date -Is) $code ${Lx}x${Ly} p=$p exit=${PIPESTATUS[0]} $(( $(date +%s) - t0 )) s" >> $LOG
done < "$1"
echo "$(date -Is) DONE $1" >> $LOG
