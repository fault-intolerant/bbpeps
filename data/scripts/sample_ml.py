"""Exact ML decoding of one data point; one JSON line per shot in data/ml/<tag>.jsonl.  Resumable.

  python sample_ml.py gross 12 6 --p 0.10 --shots 2000
  python sample_ml.py colour 15 15 --p 0.11 --shots 4000

The reference error of a shot is the sampled error, so the true class is 0; the decoder does not use that.
gross (the polynomials of the gross code on any torus): Algorithm 1 of the paper (Sec. IV B), decision and max q exact, the entropy an
unbiased estimate.  colour: the full posterior.
"""
import argparse
import json
import os
import time

import numpy as np

from common import CODES, DATA, done_shots, entropy_rng, error, make_code, tag

ap = argparse.ArgumentParser()
ap.add_argument('code', choices=list(CODES))
ap.add_argument('size', type=int, nargs=2)
ap.add_argument('--p', type=float, required=True)
ap.add_argument('--shots', type=int, required=True)
ap.add_argument('--backend', default='cupy')
ap.add_argument('--dtype', default='float32')
ap.add_argument('--batch', type=int, default=0, help='colour: shots per GPU batch (default: by size)')
ap.add_argument('--gb', type=float, default=8.0, help='memory of the vector, in GB')
ap.add_argument('--out', default=os.path.join(DATA, 'ml'))
a = ap.parse_args()

from bbpeps import MLDecoder  # noqa: E402

name, (Lx, Ly), p = a.code, a.size, a.p
code = make_code(name, Lx, Ly)
dec = MLDecoder(code, p, backend=a.backend, dtype=a.dtype, max_bytes=int(a.gb * 2 ** 30))
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, tag(name, Lx, Ly, p) + '.jsonl')
done = done_shots(path)
todo = [i for i in range(a.shots) if i not in done]
out = open(path, 'a')
t0 = time.perf_counter()


def write(rec):
    out.write(json.dumps(rec) + '\n')
    out.flush()
    os.fsync(out.fileno())


if CODES[name][2] == 'adaptive':
    for n, i in enumerate(todo):
        e = error(code, name, Lx, Ly, p, i)
        t = time.perf_counter()
        r = dec.adaptive(e, entropy=True, rng=entropy_rng(name, Lx, Ly, p, i))
        m = r.marginal[r.marginal > 0]
        write(dict(shot=i, p=p, weight=int(e.sum()), success=bool(r.best == 0), tied=len(r.tied), max_q=r.max_q,
                   q_true=r.q(0), H_estimate=r.entropy, H_marginal=float(-(m * np.log2(m)).sum()),
                   chains_for_decision=r.chains_for_decision, full_chains=r.full_chains, log_ps=r.log_ps,
                   seconds=round(time.perf_counter() - t, 4), dtype=a.dtype))
        if (n + 1) % 500 == 0:
            print(json.dumps(dict(file=os.path.basename(path), done=len(done) + n + 1, of=a.shots,
                                  mean_seconds=(time.perf_counter() - t0) / (n + 1))), flush=True)
else:
    batch = a.batch or (256 if code.n <= 200 else 32 if code.n <= 300 else 1)
    for s in range(0, len(todo), batch):
        ids = todo[s:s + batch]
        errs = [error(code, name, Lx, Ly, p, i) for i in ids]
        t = time.perf_counter()
        posts = dec.posterior_batch(errs)
        dt = (time.perf_counter() - t) / len(ids)
        for i, e, post in zip(ids, errs, posts):
            q = post.q
            top = float(q.max())
            write(dict(shot=i, p=p, weight=int(e.sum()), success=bool(q[0] >= top), tied=int((q >= top * (1 - 1e-9)).sum()),
                       max_q=top, q_true=float(q[0]), H=post.entropy, log_ps=post.log_ps, seconds=round(dt, 5), dtype=a.dtype))
print(json.dumps(dict(file=path, new=len(todo), total=len(done) + len(todo), wall=round(time.perf_counter() - t0, 1))), flush=True)
