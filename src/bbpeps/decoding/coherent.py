"""Coherent X rotations: the entanglement fidelity of Pauli corrections (Sec. IV D of the
paper).

Every qubit is rotated by exp(-i theta X) and the Z checks are measured without error.  The error e has
the amplitude A(e) = cos^(n-|e|) (-i sin)^|e|, and for the syndrome s and the reference r_s the class
amplitudes are, Eq. (19),

    W^coh_h(s) = sum_{b in im H_X^dagger} A(r_s + l_h + b),

the overlap of the PEPS with the caps (cos theta, -i sin theta): the same chains as for stochastic errors,
with complex weights.  In this module alpha_h stands for W^coh_h.  With a reference maximally entangled
with the k logical qubits (d = 2^k):

    P(s) = sum_h |alpha_h|^2,
    Pauli correction Xbar^hhat:   F(s) P(s) = |alpha_hhat|^2,          Eq. (20)
    best logical unitary:         F_U(s) P(s) = (sum_chi |lambda_chi|)^2 / d^2,
                                  lambda_chi = sum_h (-1)^(chi.h) alpha_h,

and the entanglement fidelity is F_e = sum_s F(s) P(s).  The corrections compared, with the names used
in the code and in data/coherent:

    T  the Pauli twirl (p = sin^2 theta) with MLD: F = sum_s max_h W_h; per shot max_h q(h|s)
    S  the rotation with the decision hhat = argmax_h W_h, the MLD of the twirl
    C  the rotation with hhat^coh = argmax_h |alpha_h|
    U  the rotation with the best logical unitary.  Not in the paper.

Sampling (Sec. IV D, footnote): e is drawn from the twirl, so that s has the probability P_tw(s) = sum_h W_h(s), and
F_e = E[F(s) P(s) / P_tw(s)] (importance sampling).  The ratio w(s) = P(s) / P_tw(s) has mean one and
serves as a control variate.  All chains are contracted for every syndrome: amplitudes can cancel in the
marginal, so the chains cannot be ranked by it as in Algorithm 1.
"""
from __future__ import annotations

import numpy as np

from ..core import gf2
from .decoder import MLDecoder


def weights(theta, n):
    """The caps (w0, w1) per qubit: the amplitudes and the probabilities of the twirl."""
    c, s = np.cos(theta), np.sin(theta)
    one = np.ones(n)
    return {'amp': (c * one, -1j * s * one), 'tw': (c * c * one, s * s * one)}


def walsh(a, k):
    """lambda_chi = sum_h (-1)^(chi.h) a_h over the last axis (length 2^k)."""
    a = np.array(a, dtype=complex)
    for j in range(k):
        a = a.reshape(a.shape[:-1] + (-1, 2, 1 << j))
        a = np.concatenate([a[..., 0, :] + a[..., 1, :], a[..., 0, :] - a[..., 1, :]], axis=-1)
        a = a.reshape(a.shape[:-2] + (-1,))
    return a


# ---------------------------------------------------------------- exact tables (small codes)

def z_logicals(code):
    """Z-type logical operators dual to code.logicals: parity(e & z_j) is bit j of the class of e
    (for e without syndrome), and it vanishes on the X stabilizers."""
    cands = gf2.nullspace(code.hx, code.n)          # Z operators that commute with all X checks
    L = code.logicals
    # pick combinations z_j with <z_j, l_i> = delta_ij
    rows = [sum(((bin(c & l).count('1') & 1) << i) for i, l in enumerate(L)) for c in cands]
    out = []
    for j in range(code.k):
        x = gf2.solve([sum(((rows[a] >> i) & 1) << a for a in range(len(cands))) for i in range(code.k)],
                      1 << j, len(cands))
        if x is None:
            raise ValueError('no dual Z logical found')
        z = 0
        for a in range(len(cands)):
            if x >> a & 1:
                z ^= cands[a]
        out.append(z)
    return out


def exact_tables(code, theta, max_n=20):
    """alpha_h(s) and the twirled W_h(s) for every syndrome, by enumerating all 2^n errors.

    Returns (alpha, W): arrays (syndromes, 2^k), the class h relative to the error with that syndrome
    and Z-logical parities 0.  Only for n <= max_n (memory: about 2^n complex numbers at a time).
    """
    n, k = code.n, code.k
    if n > max_n:
        raise MemoryError(f'exact tables need n <= {max_n}')
    c, s = np.cos(theta), np.sin(theta)
    Z = z_logicals(code)
    hz = code.hz
    syn_index, alpha, W = {}, [], []
    chunk = 1 << min(n, 16)
    for start in range(0, 1 << n, chunk):
        e = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
        w = np.bitwise_count(e).astype(np.int64)
        amp = (c ** (n - w)) * (s ** w) * np.array([1, -1j, -1, 1j])[w % 4]
        syn = np.zeros(len(e), dtype=np.int64)
        for j, row in enumerate(hz):
            syn |= (np.bitwise_count(e & row) & 1).astype(np.int64) << j
        cls = np.zeros(len(e), dtype=np.int64)
        for j, z in enumerate(Z):
            cls |= (np.bitwise_count(e & z) & 1).astype(np.int64) << j
        for sv in np.unique(syn):
            if int(sv) not in syn_index:
                syn_index[int(sv)] = len(alpha)
                alpha.append(np.zeros(1 << k, dtype=complex))
                W.append(np.zeros(1 << k))
            i = syn_index[int(sv)]
            m = syn == sv
            np.add.at(alpha[i], cls[m], amp[m])
            np.add.at(W[i], cls[m], np.abs(amp[m]) ** 2)
    return np.array(alpha), np.array(W), syn_index


def exact_fidelities(code, theta, max_n=20):
    """The exact entanglement fidelities of T, S, C and U (and the checks sum P = 1)."""
    alpha, W, _ = exact_tables(code, theta, max_n)
    P = (np.abs(alpha) ** 2).sum(axis=1)
    lam = np.abs(walsh(alpha, code.k)).sum(axis=1)
    d = 2 ** code.k
    hS = W.argmax(axis=1)
    return {'T': W.max(axis=1).sum(), 'S': (np.abs(alpha[np.arange(len(W)), hS]) ** 2).sum(),
            'C': (np.abs(alpha) ** 2).max(axis=1).sum(), 'U': (lam ** 2 / d ** 2).sum(),
            'sum_P': P.sum(), 'sum_W': W.sum()}


# ---------------------------------------------------------------- the decoder

class CoherentDecoder:
    """Per-shot values of the entanglement fidelity under coherent X rotations by theta.

    Two decoders with the same sweep (so the same chains): ``tw`` (the probabilities of the twirl: the
    decision S and P_tw) and ``amp`` (the complex amplitudes).
    adaptive: use Algorithm 1 for the decision S (many logical qubits) instead of the full posterior.
    """

    def __init__(self, code, theta, backend='numpy', dtype='complex128', real_dtype=None, max_bytes=2 ** 28,
                 adaptive=None, direction='auto', **kw):
        self.code, self.theta = code, float(theta)
        w = weights(self.theta, code.n)
        real_dtype = real_dtype or ('float64' if backend == 'numpy' else 'float32')
        self.amp = MLDecoder(code, weights=w['amp'], backend=backend, dtype=dtype, max_bytes=max_bytes,
                             direction=direction, **kw)
        self.tw = MLDecoder(code, weights=w['tw'], backend=backend, dtype=real_dtype, max_bytes=max_bytes,
                            direction=self.amp.direction, **kw)
        assert self.tw._chains == self.amp._chains
        self.adaptive = (self.amp.n_chains > 4) if adaptive is None else adaptive
        self._chain_of = {}
        for i, h2 in enumerate(self.amp._chains):
            for c in self.amp._twist_classes:
                self._chain_of[int(h2 ^ c)] = i

    def shot(self, error, which=('S', 'C', 'U')):
        """Values F(s) P(s) / P_tw(s) for the corrections in ``which``, for the syndrome of ``error``
        (the error is also the reference).  Returns a dict with these values, the decisions, log P_tw(s),
        the number of complex chains computed, and w = P(s) / P_tw(s) when all chains were computed.
        C and U need all chains; S alone needs the chain of its class."""
        code = self.code
        e = code.to_mask(error)
        out = {}
        if 'S' in which:
            if self.adaptive:
                post = self.tw.adaptive(e)
                out['hS'], out['log_ptw'], out['T'] = int(post.best), post.log_ps, float(post.max_q)
            else:
                post = self.tw.posterior(e)
                out['hS'], out['log_ptw'], out['T'] = int(np.argmax(post.q)), post.log_ps, float(post.q.max())
        else:
            out['log_ptw'] = float(np.logaddexp.reduce(self.tw.log_marginals([e])[0]))
        lptw = out['log_ptw']
        todo = range(self.amp.n_chains) if 'C' in which or 'U' in which else [self._chain_of[out['hS']]]
        logs = {}                                   # chain index -> (classes, complex log alpha)
        for i in todo:
            cls, la = self.amp.chain_values([e], i)
            logs[i] = (cls, la[0])
        if 'S' in which:
            cls, la = logs[self._chain_of[out['hS']]]
            out['S'] = float(np.exp(2 * la[list(cls).index(out['hS'])].real - lptw))
        if len(logs) == self.amp.n_chains:
            k = code.k
            la = np.full(2 ** k, -np.inf + 0j)
            for cls, l in logs.values():
                la[cls] = l
            ref = la.real.max()
            a = np.exp(la - ref)
            mod2 = np.abs(a) ** 2
            out['w'] = float(mod2.sum() * np.exp(2 * ref - lptw))      # P(s) / P_tw(s)
            if 'C' in which:
                out['hC'] = int(np.argmax(mod2))
                out['C'] = float(mod2[out['hC']] * np.exp(2 * ref - lptw))
            if 'U' in which:
                out['U'] = float(np.abs(walsh(a, k)).sum() ** 2 / 4 ** k * np.exp(2 * ref - lptw))
        out['chains'] = len(logs)
        return out

    def batch_all(self, errors):
        """S, C, U and P(s) / P_tw(s) for a batch of errors, with all chains (for few logical qubits,
        e.g. the color code); the twirled posterior is the full one.  On the GPU the shots of a batch share
        every kernel launch.  Returns a list of dicts as ``shot``."""
        code, k = self.code, self.code.k
        masks = [code.to_mask(e) for e in errors]
        posts = self.tw.posterior_batch(masks)
        la = np.full((len(masks), 2 ** k), -np.inf + 0j)
        for i in range(self.amp.n_chains):
            cls, logs = self.amp.chain_values(masks, i)
            la[:, cls] = logs
        out = []
        for b, post in enumerate(posts):
            lptw, hS = post.log_ps, int(np.argmax(post.q))
            ref = la[b].real.max()
            a = np.exp(la[b] - ref)
            f = np.exp(2 * ref - lptw)
            mod2 = np.abs(a) ** 2
            hC = int(np.argmax(mod2))
            out.append(dict(hS=hS, hC=hC, log_ptw=float(lptw), T=float(post.q.max()), S=float(mod2[hS] * f), C=float(mod2[hC] * f),
                            U=float(np.abs(walsh(a, k)).sum() ** 2 / 4 ** k * f), w=float(mod2.sum() * f),
                            chains=self.amp.n_chains))
        return out

