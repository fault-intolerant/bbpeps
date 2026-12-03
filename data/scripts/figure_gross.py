"""Draft figure of the gross-polynomial coherent data (data/coherent/coherent_gross_*.jsonl.gz).

  python3 figure_gross.py [DATA_DIR]                        -> coherent/coherent_gross.pdf / .png
  python3 figure_gross.py --sizes 6x6 --keys T S C --out coherent_gross_6x6_TSC

One row per torus (the codes differ in k, so each has its own panels).  Left: 1 - F_e against p = sin^2 theta
for T, S, C, U, two standard errors.  T, S, C at each p from the run that gives C the smaller error (the
pruned run, or the run with all chains with the control variate w); U from the runs with all chains.
Right: differences of F_e from T, computed shot by shot on the same errors (paired), from the run that
gives the difference the smaller error (with the control variate where all chains were computed).
Draft only: not the style of the paper's figures.
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('data', nargs='?', default=os.path.dirname(HERE))
ap.add_argument('--sizes', nargs='+', default=None, help='e.g. 6x6 12x6 (default: all tori with data)')
ap.add_argument('--keys', nargs='+', default=list('TSCU'), help='corrections to show')
ap.add_argument('--out', default='coherent_gross', help='file name in coherent/, without extension')
a = ap.parse_args()
DATA = a.data
KEYS = [k for k in 'TSCU' if k in a.keys]
COL = {'T': '#2a78d6', 'S': '#eb6834', 'C': '#1baf7a', 'U': '#eda100'}
MARK = {'T': 'o', 'S': 's', 'C': '^', 'U': 'D'}
NAME = {'T': 'T  twirled noise, ML', 'S': 'S  stochastic decision', 'C': 'C  argmax |alpha|',
        'U': 'U  best logical unitary'}


def load(path):
    return [json.loads(l) for l in gzip.open(path)]


def estimate(R, key, minus=None):
    """Mean of F_e (or of the paired difference key - minus) and its standard error; with w, the
    control-variate estimate."""
    v = np.array([r[key] for r in R])
    if minus:
        v = v - np.array([r[minus] for r in R])
    if (key == 'T' and not minus) or 'w' not in R[0]:
        return v.mean(), v.std() / np.sqrt(len(v))
    w = np.array([r['w'] for r in R])
    b = np.cov(v, w)[0, 1] / w.var()
    x = v - b * (w - 1)
    return x.mean(), x.std() / np.sqrt(len(x))


def source(pr, al, key):
    """Shots used at one p: the run with all chains if it gives C the smaller error (control variate), else
    the pruned run; U only from the run with all chains.  All keys of a point come from the same run."""
    if key == 'U' or pr is None:
        return al
    if al is None:
        return pr
    return al if estimate(al, 'C')[1] < estimate(pr, 'C')[1] else pr


def ppm(path):
    return int(os.path.basename(path).split('_p')[1][:6])


SIZES = sorted({tuple(int(x) for x in os.path.basename(f).split('_')[2].split('x'))
                for f in glob.glob(os.path.join(DATA, 'coherent', 'coherent_gross_*x*_p*.jsonl.gz'))})
if a.sizes:
    SIZES = [tuple(int(x) for x in z.split('x')) for z in a.sizes]
fig, axes = plt.subplots(len(SIZES), 2, figsize=(8.4, 3.0 * len(SIZES)), squeeze=False)
NK = {(6, 6): (72, 12, 6), (9, 6): (108, 8, 10), (12, 6): (144, 12, 12)}
for (Lx, Ly), (a1, a2) in zip(SIZES, axes):
    pat = os.path.join(DATA, 'coherent', f'coherent_gross_{Lx}x{Ly}_p*.jsonl.gz')
    pruned = {ppm(f): load(f) for f in glob.glob(pat) if '_all' not in f}
    allc = {ppm(f): load(f) for f in glob.glob(pat) if '_all' in f}
    for key in KEYS:
        pts = []
        for q in sorted(set(pruned) | set(allc)):
            R = source(pruned.get(q), allc.get(q), key)
            if R and key in R[0]:
                m, se = estimate(R, key)
                pts.append((q / 1e6, 1 - m, se))
        if not pts:
            continue
        p, y, e = map(np.array, zip(*pts))
        a1.errorbar(p, y, np.minimum(2 * e, 0.95 * y), color=COL[key], marker=MARK[key], ms=5, lw=2, capsize=2,
                    label=NAME[key])
    if 'U' in KEYS:                  # U spans a wider range
        a1.set_yscale('log')
    a1.set_ylabel('1 - F_e')
    nkd = NK.get((Lx, Ly))
    a1.set_title(f'gross polynomials {Lx}x{Ly}' + (f'  [[{nkd[0]},{nkd[1]},{nkd[2]}]]' if nkd else ''), fontsize=10)
    for key in [k for k in KEYS if k != 'T']:
        pts = []
        for q in sorted(set(pruned) | set(allc)):
            runs = [R for R in (pruned.get(q), allc.get(q)) if R and key in R[0]]
            if runs:                     # the run with the smaller error of this difference
                pts.append((q / 1e6,) + min((estimate(R, key, minus='T') for R in runs), key=lambda x: x[1]))
        if pts:
            p, y, e = map(np.array, zip(*pts))
            a2.errorbar(p, y, 2 * e, color=COL[key], marker=MARK[key], ms=5, lw=2, capsize=2, label=f'{key} - T')
    a2.axhline(0, color='0.6', lw=1, zorder=0)
    a2.set_ylabel('F_e - F_e(T), paired')
    a2.set_title('gain over the twirled noise (same shots)', fontsize=10)
    for ax in (a1, a2):
        ax.set_xlim(0.035, 0.105)
axes[0, 0].legend(frameon=False, fontsize=8)
axes[0, 1].legend(frameon=False, fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel('p = sin^2 theta')
for ax in axes.ravel():
    ax.grid(color='0.92', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(DATA, 'coherent', f'{a.out}.{ext}'), dpi=200)
print(os.path.join(DATA, 'coherent', f'{a.out}.png'))
