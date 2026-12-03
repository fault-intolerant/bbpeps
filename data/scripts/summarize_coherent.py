"""Summary of data/coherent: the entanglement fidelities of S, C, U against the twirled T.

  python summarize_coherent.py [DATA_DIR]      -> coherent/summary.json, coherent/summary.md

For every point (code, torus, p): the plain importance-sampling mean of F(s) P(s) / P_tw(s), and, when
P(s) / P_tw(s) = w is known for every shot (all chains computed), the regression estimate with w as a
control variate (E[w] = 1 exactly): mean(v) - beta (mean(w) - 1), beta = Cov(v, w) / Var(w).  The
effective sample size (sum w)^2 / sum w^2 is given as a fraction of the shots, and the tail index k of the
weights (Hill): k < 0.5 reliable, k > 0.7 not.  T is 1 - <1 - max q> of
the same errors, recorded by the sampler; T_vs_ml is its largest deviation from the stochastic run.
"""
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(HERE)


def lines(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt') as f:
        return [json.loads(l) for l in f if l.strip()]


def est(v, w=None):
    v = np.asarray(v, float)
    n = len(v)
    out = dict(mean=v.mean(), se=v.std(ddof=1) / np.sqrt(n))
    if w is not None:
        w = np.asarray(w, float)
        C = np.cov(v, w)
        beta = C[0, 1] / C[1, 1] if C[1, 1] > 0 else 0.0
        r = v - beta * (w - 1)
        out.update(cv=r.mean(), cv_se=r.std(ddof=1) / np.sqrt(n))
    return out


rows = []
for path in sorted(glob.glob(os.path.join(DATA, 'coherent', 'coherent_*.jsonl*'))):
    if '_check' in path:
        continue
    m = re.search(r'coherent_(\w+?)_(\d+)x(\d+)_p(\d+)(_\w+)?\.jsonl', path)
    name, Lx, Ly, ppm = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    suffix = m.group(5) or ''
    R = lines(path)
    shots = {r['shot']: r for r in R}
    w = [shots[i]['w'] for i in sorted(shots)] if all('w' in r for r in R) else None
    row = dict(code=name + suffix, Lx=Lx, Ly=Ly, p=ppm / 1e6, shots=len(shots),
               seconds=float(np.mean([r['seconds'] for r in R])), chains=float(np.mean([r['chains'] for r in R])))
    for key in ('S', 'C', 'U'):
        if all(key in r for r in R):
            row[key] = est([shots[i][key] for i in sorted(shots)], w)
    if w is not None:
        w = np.asarray(w)
        row['w_mean'], row['ess'] = float(w.mean()), float(w.sum() ** 2 / (w ** 2).sum() / len(w))
        # tail index of the weights (Hill estimator over the largest 3 sqrt(N)): below 0.5 the variance is
        # finite and the errors are reliable, above 0.7 importance sampling is not to be trusted
        ws = np.sort(w)[::-1]
        M = max(10, int(3 * np.sqrt(len(ws))))
        row['tail_k'] = float(np.mean(np.log(ws[:M])) - np.log(ws[M])) if len(ws) > M else float('nan')
    if all('T' in r for r in R):            # max_h q(h|s) of the twirled posterior, recorded with the shot
        row['T'] = est([shots[i]['T'] for i in sorted(shots)])
    ml = [f for f in glob.glob(os.path.join(DATA, 'ml', f'{name}_{Lx}x{Ly}_p{ppm:06d}.jsonl*'))]
    if ml:                                  # the stochastic run on the same errors: must agree with T
        Tml = {r['shot']: r['max_q'] for r in lines(ml[0])}
        common = [i for i in sorted(shots) if i in Tml]
        if common and 'T' in row:
            row['T_vs_ml'] = float(max(abs(Tml[i] - shots[i]['T']) for i in common))
    rows.append(row)

out = os.path.join(DATA, 'coherent')
with open(os.path.join(out, 'summary.json'), 'w') as f:
    json.dump(rows, f, indent=1, default=float)


def fmt(e, key='mean'):
    if not e:
        return ''
    if key == 'cv' and 'cv' in e:
        return f"{e['cv']:.4f} ± {e['cv_se']:.4f}"
    return f"{e['mean']:.4f} ± {e['se']:.4f}"


with open(os.path.join(out, 'summary.md'), 'w') as f:
    f.write('# Summary of data/coherent\n\nEntanglement fidelity F_e; T on the same errors (stochastic run). '
            'S, C, U: plain importance sampling, and with the control variate w where available.\n\n')
    f.write('|code|torus|p|shots|T|S|S (cv)|C|C (cv)|U|U (cv)|ESS/N|tail k|chains|s/shot|\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write(f"|{r['code']}|{r['Lx']}x{r['Ly']}|{r['p']}|{r['shots']}|{fmt(r.get('T'))}|{fmt(r.get('S'))}|{fmt(r.get('S'), 'cv')}|"
                f"{fmt(r.get('C'))}|{fmt(r.get('C'), 'cv')}|{fmt(r.get('U'))}|{fmt(r.get('U'), 'cv')}|"
                f"{r.get('ess', float('nan')):.3f}|{r.get('tail_k', float('nan')):.2f}|{r['chains']:.2f}|{r['seconds']:.3g}|\n")
print(open(os.path.join(out, 'summary.md')).read())
