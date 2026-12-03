"""Coherent X rotations, color code: Markov chain over errors whose syndromes follow P(s) exactly.

  python mcmc_coherent.py colour 6 6 --p 0.13 --chains 64 --steps 3000 --burn 500

A cross-check of the importance sampling of sample_coherent.py that does not use the weights
w = P(s) / P_tw(s) in the estimate.  The target over errors is pi(e) = P_tw(e) w(s(e)), whose syndrome
marginal is P(s).  A step resamples the error on one column of cells (both qubits of every cell) from the
twirled distribution and accepts with probability min(1, w(s') / w(s)) (Metropolis-Hastings with a
proposal that leaves P_tw invariant).  The estimate of the entanglement fidelity of X in {T?, S, C, U} is
the average of F_X(s) = X / w over the states of all chains after the burn-in; F_X(s) lies in [0, 1].
Errors of the average: batch means over blocks of steps, chains as independent replicas.
Results go to data/coherent/mcmc_<tag>.json.
"""
import argparse
import json
import os
import time

import numpy as np

from common import DATA, make_code, tag

ap = argparse.ArgumentParser()
ap.add_argument('code')
ap.add_argument('size', type=int, nargs=2)
ap.add_argument('--p', type=float, required=True)
ap.add_argument('--chains', type=int, default=64)
ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--burn', type=int, default=500)
ap.add_argument('--seed', type=int, default=20261121)
ap.add_argument('--backend', default='numpy')
ap.add_argument('--dtype', default='complex128')
ap.add_argument('--gb', type=float, default=0.25)
a = ap.parse_args()

from bbpeps.decoding.coherent import CoherentDecoder  # noqa: E402

name, (Lx, Ly), p = a.code, a.size, a.p
theta = float(np.arcsin(np.sqrt(p)))
code = make_code(name, Lx, Ly)
real = 'float32' if a.dtype == 'complex64' else 'float64'
dec = CoherentDecoder(code, theta, backend=a.backend, dtype=a.dtype, real_dtype=real, max_bytes=int(a.gb * 2 ** 30))
rng = np.random.default_rng(a.seed)
cols = [np.array([code.qubit(t, i, j) for t in range(code.q) for j in range(Ly)]) for i in range(Lx)]
E = (rng.random((a.chains, code.n)) < p).astype(np.uint8)


def evaluate(errors):
    res = dec.batch_all(list(errors))
    return np.array([r['w'] for r in res]), np.array([[r['S'] / r['w'], r['C'] / r['w'], r['U'] / r['w']] for r in res])


w, F = evaluate(E)
trace, acc, t0 = [], 0, time.time()
for step in range(a.steps):
    prop = E.copy()
    c = rng.integers(Lx, size=a.chains)
    for b in range(a.chains):
        prop[b, cols[c[b]]] = rng.random(len(cols[c[b]])) < p
    w2, F2 = evaluate(prop)
    ok = rng.random(a.chains) < np.minimum(1, w2 / w)
    E[ok], w[ok], F[ok] = prop[ok], w2[ok], F2[ok]
    acc += ok.mean()
    if step >= a.burn:
        trace.append(F.copy())
trace = np.array(trace)                         # (steps, chains, 3)
nb = 20
blocks = trace[: len(trace) // nb * nb].reshape(nb, -1, a.chains, 3).mean(axis=(1, 2))
est = trace.mean(axis=(0, 1))
se = blocks.std(axis=0, ddof=1) / np.sqrt(nb)
out = dict(code=name, Lx=Lx, Ly=Ly, p=p, chains=a.chains, steps=a.steps, burn=a.burn, acceptance=acc / a.steps,
           S=est[0], S_se=se[0], C=est[1], C_se=se[1], U=est[2], U_se=se[2], seconds=round(time.time() - t0, 1))
os.makedirs(os.path.join(DATA, 'coherent'), exist_ok=True)
with open(os.path.join(DATA, 'coherent', 'mcmc_' + tag(name, Lx, Ly, p) + '.json'), 'w') as f:
    json.dump(out, f, indent=1, default=float)
print(json.dumps(out, default=float))
