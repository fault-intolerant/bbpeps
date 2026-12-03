"""All data points, one after the other; resumable (every point skips the shots that it already has).

  python run.py ml     [--cap N] [--out DIR]      exact ML on the GPU, in the order of common.POINTS
  python run.py bposd  [--cap N] [--out DIR] [--jobs J]   BP+OSD for the gross polynomials, J points at a time (CPU)

--cap limits the shots per point (pilot runs).  The interpreter of this script runs the points.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from common import DATA, HERE, POINTS, tag

ap = argparse.ArgumentParser()
ap.add_argument('what', choices=['ml', 'bposd'])
ap.add_argument('--cap', type=int, default=0)
ap.add_argument('--out', default=DATA)
ap.add_argument('--jobs', type=int, default=8)
a = ap.parse_args()
log = open(os.path.join(a.out, f'run_{a.what}.log'), 'a')


def point(pt):
    name, Lx, Ly, p, shots = pt
    shots = min(shots, a.cap) if a.cap else shots
    cmd = [sys.executable, '-u', os.path.join(HERE, f'sample_{a.what}.py'), name, str(Lx), str(Ly), '--p', str(p),
           '--shots', str(shots), '--out', os.path.join(a.out, a.what)]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    last = (res.stdout.strip().splitlines() or [''])[-1]
    log.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {tag(name, Lx, Ly, p)} shots={shots} exit={res.returncode} '
              f'{time.time() - t0:.0f}s {last}\n')
    if res.returncode:
        log.write(res.stderr[-2000:] + '\n')
    log.flush()
    print(tag(name, Lx, Ly, p), 'exit', res.returncode, f'{time.time() - t0:.0f} s', flush=True)
    return res.returncode


os.makedirs(os.path.join(a.out, a.what), exist_ok=True)
log.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} START {a.what} cap={a.cap}\n')
if a.what == 'ml':
    codes = [point(pt) for pt in POINTS]
else:
    with ThreadPoolExecutor(a.jobs) as pool:
        codes = list(pool.map(point, [pt for pt in POINTS if pt[0] == 'gross']))
log.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} END {a.what} failures={sum(1 for c in codes if c)}\n')
print('ALL DONE, failures:', sum(1 for c in codes if c), flush=True)
