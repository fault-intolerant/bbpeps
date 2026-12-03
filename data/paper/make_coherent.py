"""Collect the numbers behind Fig. 11 and Sec. IV D of the paper (coherent X rotations) into coherent_gross.csv.

Source: the per-shot files data/coherent/coherent_gross_<Lx>x6_p<ppm>_all.jsonl.gz (see data/coherent/README.md).
Run from anywhere:  python3 data/paper/make_coherent.py

Per shot (errors drawn from the Pauli twirl, p = sin^2 theta, the same errors as for Fig. 9):
  T = max_h q(h|s)                       twirl with MLD:            1 - p_L = E[T]
  S = |W^coh_hhat|^2 / P_tw(s)           rotation, decision hhat:   F_e = E[S]
  C = max_h |W^coh_h|^2 / P_tw(s)        rotation, hhat^coh:        F_e = E[C]
  w = P(s) / P_tw(s)                     E[w] = 1; only in the runs with all chains ("_all")
With w, every mean is the regression estimate with w as control variate (x - b (w - 1), b = cov(x, w) / var(w)),
as in data/scripts/figure_gross.py. All errors are one standard error.

Only the runs with all chains are used (the paper describes these; the longer runs without w are ignored).
differ = fraction of syndromes, under the rotation, on which hhat^coh != hhat (mean of w * [hS != hC]);
maxq_same / maxq_differ = mean of T over the shots with equal / different decisions.
"""
import csv, gzip, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COHERENT = os.path.join(os.path.dirname(HERE), "coherent")
CODES = {6: (72, 12), 9: (108, 8), 12: (144, 12)}


def shots(name):
    """Per-shot records of data/coherent/<name>.jsonl.gz, or None if the file does not exist."""
    path = os.path.join(COHERENT, name + ".jsonl.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def mean_se(x, w=None):
    x = np.asarray(x, float)
    if w is not None:
        x = x - np.cov(x, w)[0, 1] / w.var() * (w - 1)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def columns(R):
    g = lambda k: np.array([r[k] for r in R], float)
    return g("T"), g("S"), g("C"), (g("w") if "w" in R[0] else None)


rows = []
for Lx, (n, k) in CODES.items():
    for p in (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10):
        tag = f"coherent_gross_{Lx}x6_p{round(p * 1e6):06d}"
        A = shots(tag + "_all")
        if A is None:
            continue
        T, S, C, w = columns(A)
        row = [Lx, 6, n, k, p, len(A)]
        for x, cv in ((1 - T, None), (1 - S, w), (1 - C, w)):   # T is a plain mean over the twirl
            row += [f"{v:.6g}" for v in mean_se(x, cv)]
        for x in (S - T, C - S):
            row += [f"{v:.6g}" for v in mean_se(x, w)]
        d = np.array([r["hS"] != r["hC"] for r in A])
        row += [f"{v:.6g}" for v in mean_se(w * d, w)]
        row += [f"{T[~d].mean():.6g}", f"{T[d].mean():.6g}" if d.any() else ""]
        rows.append(row)

header = ["Lx", "Ly", "n", "k", "p", "shots", "tw", "tw_se", "rot", "rot_se", "coh", "coh_se",
          "rot_minus_tw", "rot_minus_tw_se", "coh_minus_rot", "coh_minus_rot_se",
          "differ", "differ_se", "maxq_same", "maxq_differ"]
with open(os.path.join(HERE, "coherent_gross.csv"), "w", newline="") as f:
    f.write("# source: data/coherent/coherent_gross_*_all.jsonl.gz; errors are one standard error\n")
    f.write("# tw, rot, coh = 1 - F_e for the twirl with MLD, the rotation with hhat, the rotation with hhat^coh; see make_coherent.py\n")
    wr = csv.writer(f)
    wr.writerow(header)
    wr.writerows(rows)
print("wrote coherent_gross.csv", len(rows), "rows")
