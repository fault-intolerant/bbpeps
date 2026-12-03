"""Tables of all data points: data/summary.md and data/summary.json.

  python summarize.py [DIR]

Errors are one standard error of the mean.  ML: the fraction of wrong decisions, and 1 - max q, an estimate of
the same failure rate with a smaller variance.  I_c / k = 1 - <H> / k for bit-flip noise, H the posterior
entropy in bits (for the gross polynomials the unbiased estimate of MLDecoder.adaptive, Algorithm 1).  BP+OSD is on the same errors,
so the difference to ML uses the difference shot by shot.
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

from common import DATA, POINTS, make_code, tag

D = sys.argv[1] if len(sys.argv) > 1 else DATA
se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float('nan')  # noqa: E731
fmt = lambda m, e: f'{m:.4f} ± {e:.4f}'  # noqa: E731


def load(path):
    """Records of one point by shot; reads path, or path + '.gz' as stored in the repository."""
    if os.path.exists(path):
        f = open(path)
    elif os.path.exists(path + '.gz'):
        f = gzip.open(path + '.gz', 'rt')
    else:
        return {}
    with f:
        return {r['shot']: r for r in map(json.loads, f)}


rows, k = [], {}
for name, Lx, Ly, p, shots in POINTS:
    M = load(os.path.join(D, 'ml', tag(name, Lx, Ly, p) + '.jsonl'))
    if not M:
        continue
    if (name, Lx, Ly) not in k:
        k[name, Lx, Ly] = make_code(name, Lx, Ly).k
    kk = k[name, Lx, Ly]
    B = load(os.path.join(D, 'bposd', tag(name, Lx, Ly, p) + '.jsonl'))
    S = sorted(M)
    fail = np.array([not M[i]['success'] for i in S], float)
    soft = np.array([1 - M[i]['max_q'] for i in S])
    H = np.array([M[i]['H_estimate'] if 'H_estimate' in M[i] else M[i]['H'] for i in S])
    r = dict(code=name, Lx=Lx, Ly=Ly, n=2 * Lx * Ly, k=kk, p=p, shots=len(S), planned=shots, ml_fail=fail.mean(), ml_fail_se=se(fail),
             soft=soft.mean(), soft_se=se(soft), ic=1 - H.mean() / kk, ic_se=se(H) / kk,
             seconds=float(np.mean([M[i]['seconds'] for i in S])))
    if 'full_chains' in M[S[0]]:
        r['full_chains'] = float(np.mean([M[i]['full_chains'] for i in S]))
    P = [i for i in S if i in B]
    if P:
        f2, s2 = np.array([not M[i]['success'] for i in P], float), np.array([1 - M[i]['max_q'] for i in P])
        r['bposd_shots'] = len(P)
        for key in ('osd0', 'osd_cs10'):
            b = np.array([B[i][key + '_fail'] for i in P], float)
            r[key], r[key + '_se'] = b.mean(), se(b)
            r[key + '_minus_ml'], r[key + '_minus_ml_se'] = (b - s2).mean(), se(b - s2)
            r[key + '_ratio'] = b.mean() / s2.mean()
            cov = np.cov(b, s2, ddof=1)[0, 1] / len(P)
            r[key + '_ratio_se'] = float(np.sqrt(max((se(b) / s2.mean()) ** 2 + (b.mean() * se(s2) / s2.mean() ** 2) ** 2
                                                     - 2 * cov * b.mean() / s2.mean() ** 3, 0)))
            r[key + '_ml_ok_bp_fail'] = int(((f2 == 0) & (b == 1)).sum())
            r[key + '_ml_fail_bp_ok'] = int(((f2 == 1) & (b == 0)).sum())
    rows.append(r)
L = ['# Summary of data/', '', 'Made by `scripts/summarize.py`; see `README.md`.', '',
     '|code|torus|n|k|p|shots|ML fail (decision)|1 - max q|I_c / k|OSD-0|OSD-CS(10)|OSD-CS(10) / ML|full chains|s/shot|',
     '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    bp = [fmt(r[key], r[key + '_se']) if key in r else '' for key in ('osd0', 'osd_cs10')]
    ratio = f"{r['osd_cs10_ratio']:.2f} ± {r['osd_cs10_ratio_se']:.2f}" if 'osd_cs10' in r else ''
    L.append(f"|{r['code']}|{r['Lx']}x{r['Ly']}|{r['n']}|{r['k']}|{r['p']}|{r['shots']}|{fmt(r['ml_fail'], r['ml_fail_se'])}|"
             f"{fmt(r['soft'], r['soft_se'])}|{fmt(r['ic'], r['ic_se'])}|{bp[0]}|{bp[1]}|{ratio}|"
             f"{r.get('full_chains', float('nan')):.2f}|{r['seconds']:.3g}|")
open(os.path.join(D, 'summary.md'), 'w').write('\n'.join(L) + '\n')
json.dump(rows, open(os.path.join(D, 'summary.json'), 'w'), indent=1)
print('\n'.join(L))
