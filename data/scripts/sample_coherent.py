"""Coherent X rotations: per-shot values of the entanglement fidelity (bbpeps.decoding.coherent).

  python sample_coherent.py colour 9 9 --p 0.11 --shots 20000
  python sample_coherent.py gross 12 6 --p 0.06 --shots 500

Every qubit is rotated by exp(-i theta X) with sin^2 theta = p; the syndrome is measured without error.
Shot i draws the error of shot i of the stochastic data (common.error, the same seeds), i.e. from the
twirled distribution, and records F(s) P(s) / P_tw(s) for the corrections S (stochastic decision), C
(argmax |alpha|) and U (best logical unitary); the mean over shots is the entanglement fidelity
(importance sampling).  All chains are computed (C and U need every alpha_h, and P(s) / P_tw(s) then
serves as a control variate); --which S C skips U.  The search of C with bounds of the runs before 22 Nov
(files without _all) is no longer in bbpeps.  One JSON line per shot in data/coherent/<tag>.jsonl; resumable.

--check N: the first N shots are also computed in complex128 / float64 and the relative deviations are
written to <tag>_check.jsonl (to justify single precision).
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np

from common import CODES, DATA, done_shots, error, make_code, tag

ap = argparse.ArgumentParser()
ap.add_argument('code', choices=list(CODES))
ap.add_argument('size', type=int, nargs=2)
ap.add_argument('--p', type=float, required=True)
ap.add_argument('--shots', type=int, required=True)
ap.add_argument('--which', nargs='+', default=None, help='S C U (default), or S C (no U); all chains in both cases')
ap.add_argument('--backend', default='cupy')
ap.add_argument('--dtype', default='complex64')
ap.add_argument('--batch', type=int, default=0, help='color code: shots per batch (default: by size)')
ap.add_argument('--gb', type=float, default=2.0, help='GPU memory of the vector, in GB')
ap.add_argument('--rss', type=float, default=6.0, help='abort if the process uses more host memory (GB)')
ap.add_argument('--check', type=int, default=0)
ap.add_argument('--suffix', default='', help='appended to the file name, e.g. _all for a run with all chains')
ap.add_argument('--out', default=os.path.join(DATA, 'coherent'))
a = ap.parse_args()


def watchdog(limit_gb):
    """Kill the process if its resident memory exceeds limit_gb (Linux: /proc; elsewhere: max RSS)."""
    def rss_gb():
        try:
            return int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) / 2 ** 20
        except OSError:
            import resource
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20

    def run():
        while True:
            if rss_gb() > limit_gb:
                print(json.dumps(dict(error=f'host memory above {limit_gb} GB, aborted')), flush=True)
                os._exit(3)
            time.sleep(2)
    threading.Thread(target=run, daemon=True).start()


watchdog(a.rss)
from bbpeps.decoding.coherent import CoherentDecoder  # noqa: E402

name, (Lx, Ly), p = a.code, a.size, a.p
theta = float(np.arcsin(np.sqrt(p)))
code = make_code(name, Lx, Ly)
allchains = code.k <= 4
which = tuple(a.which or ('S', 'C', 'U'))
real = 'float32' if a.dtype == 'complex64' else 'float64'
dec = CoherentDecoder(code, theta, backend=a.backend, dtype=a.dtype, real_dtype=real, max_bytes=int(a.gb * 2 ** 30))
os.makedirs(a.out, exist_ok=True)
base = os.path.join(a.out, 'coherent_' + tag(name, Lx, Ly, p) + a.suffix)
path = base + '.jsonl'
done = done_shots(path)
todo = [i for i in range(a.shots) if i not in done]
out = open(path, 'a')
t0 = time.perf_counter()


def write(f, rec):
    f.write(json.dumps(rec) + '\n')
    f.flush()


def record(i, e, r, dt):
    rec = dict(shot=i, p=p, theta=theta, weight=int(e.sum()), log_ptw=r['log_ptw'], hS=r['hS'],
               chains=r['chains'], seconds=round(dt, 5), dtype=a.dtype)
    for key in ('T', 'S', 'C', 'U', 'w', 'hC'):
        if key in r:
            rec[key] = r[key]
    return rec


batch = a.batch or (64 if code.n <= 200 else 16 if code.n <= 300 else 1)
for s in range(0, len(todo), batch if allchains else 1):
    ids = todo[s:s + (batch if allchains else 1)]
    errs = [error(code, name, Lx, Ly, p, i) for i in ids]
    t = time.perf_counter()
    res = dec.batch_all(errs) if allchains and set(which) == {'S', 'C', 'U'} else [dec.shot(e, which) for e in errs]
    dt = (time.perf_counter() - t) / len(ids)
    for i, e, r in zip(ids, errs, res):
        write(out, record(i, e, r, dt))
    if (s // max(1, len(ids))) % 50 == 0:
        print(json.dumps(dict(file=os.path.basename(path), done=len(done) + s + len(ids), of=a.shots,
                              mean_seconds=round((time.perf_counter() - t0) / (s + len(ids)), 4))), flush=True)

if a.check:
    ref = CoherentDecoder(code, theta, backend=a.backend, dtype='complex128', real_dtype='float64',
                          max_bytes=int(a.gb * 2 ** 30))
    with open(base + '_check.jsonl', 'w') as f:
        for i in range(min(a.check, a.shots)):
            e = error(code, name, Lx, Ly, p, i)
            x, y = dec.shot(e, which), ref.shot(e, which)
            write(f, dict(shot=i, **{k: abs(x[k] - y[k]) / y[k] for k in which}, same_hC=x.get('hC') == y.get('hC')))
print(json.dumps(dict(file=path, new=len(todo), total=len(done) + len(todo), wall=round(time.perf_counter() - t0, 1))), flush=True)
