"""Draft figure and crossings of the coherent-error data (data/coherent/summary.json).

  python3 figure_coherent.py [DATA_DIR]   -> coherent/coherent_colour.pdf / .png, crossings printed

Four panels for the color code (T, S, C, U), 1 - F_e against p = sin^2 theta for every size, with
two standard errors (the control-variate estimate for S, C, U); then the crossings of successive sizes
(piecewise-linear interpolation of the difference, 4000 bootstrap draws), as in paper/make_figures.py.
Gross-code points, if present, are printed as a table.  Draft only: not the style of the paper's figures.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(HERE)
rows = json.load(open(os.path.join(DATA, 'coherent', 'summary.json')))
COLORS = {6: '#0072B2', 9: '#D55E00', 12: '#009E73', 15: '#CC79A7'}
MARK = {6: 'o', 9: 's', 12: '^', 15: 'D'}


def value(r, key):
    e = r.get(key)
    if not e:
        return None
    if 'cv' in e:
        return e['cv'], e['cv_se']
    return e['mean'], e['se']


def crossing(p, d):
    roots = [p[i] - d[i] * (p[i + 1] - p[i]) / (d[i + 1] - d[i]) for i in range(len(p) - 1)
             if d[i] * d[i + 1] <= 0 and d[i] != d[i + 1]]
    return min(roots, key=lambda x: abs(x - p.mean())) if roots else np.nan


colour = [r for r in rows if r['code'] == 'colour']
sizes = sorted({r['Lx'] for r in colour})
fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0), sharex=True)
labels = {'T': 'T: twirled noise, ML', 'S': 'S: stochastic decision', 'C': 'C: argmax |alpha|', 'U': 'U: best logical unitary'}
series = {}
for ax, key in zip(axes.ravel(), 'TSCU'):
    for L in sizes:
        rr = sorted([r for r in colour if r['Lx'] == L and value(r, key)], key=lambda r: r['p'])
        if not rr:
            continue
        p = np.array([r['p'] for r in rr])
        v = np.array([value(r, key) for r in rr])
        series[(key, L)] = (p, 1 - v[:, 0], v[:, 1])
        ax.errorbar(p, 1 - v[:, 0], 2 * v[:, 1], color=COLORS.get(L), marker=MARK.get(L, 'o'), ms=3.5, lw=1,
                    capsize=1.5, label=f'{L}x{L}')
    ax.set_title(labels[key], fontsize=9)
    ax.axvspan(0.107, 0.111, color='0.9', lw=0, zorder=0)
    ax.set_ylabel('1 - F_e')
for ax in axes[1]:
    ax.set_xlabel('p = sin^2 theta')
axes[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(DATA, 'coherent', f'coherent_colour.{ext}'), dpi=200)

rng = np.random.default_rng(1)
print('crossings of 1 - F_e (color code), successive sizes, common p only:')
for key in 'TSCU':
    for a, b in zip(sizes, sizes[1:]):
        if (key, a) not in series or (key, b) not in series:
            continue
        pa, ya, ea = series[(key, a)]
        pb, yb, eb = series[(key, b)]
        common = np.intersect1d(pa, pb)
        if len(common) < 2:
            continue
        ia, ib = np.searchsorted(pa, common), np.searchsorted(pb, common)
        d0 = yb[ib] - ya[ia]
        x0 = crossing(common, d0)
        xs = np.array([crossing(common, rng.normal(yb[ib], eb[ib]) - rng.normal(ya[ia], ea[ia])) for _ in range(4000)])
        ok = ~np.isnan(xs)
        print(f'  {key} {a}->{b}: {x0:.4f} +- {xs[ok].std() if ok.any() else np.nan:.4f}  (root in {ok.mean():.2f} of draws)')

gross = [r for r in rows if r['code'].startswith('gross')]
if gross:
    print('\ngross polynomials (1 - F_e; S, C plain importance sampling unless all chains were computed):')
    for r in sorted(gross, key=lambda r: (r['code'], r['Lx'], r['p'])):
        cells = [f"{k} {1 - value(r, k)[0]:.4f}+-{value(r, k)[1]:.4f}" for k in 'TSCU' if value(r, k)]
        print(f"  {r['code']} {r['Lx']}x{r['Ly']} p={r['p']}: " + '  '.join(cells) + f"  ({r['shots']} shots, {r['chains']:.1f} chains)")
