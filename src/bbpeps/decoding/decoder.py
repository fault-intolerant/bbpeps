"""Exact maximum-likelihood decoding of X errors (Sec. IV of the paper).

For a reference error r_s with the measured syndrome s, the class weights are

    W_h(s) = sum_{b in im H_X^dagger} P(r_s + l_h + b) = 2^{-k/2} Z(r_s + l_h),     Eqs. (12), (14)

and the chain capped with r_s + l_{h_2} gives the weights of the 2^{k_1} classes h_2 + theta(m) that
differ by the logical operators l(m) of the strings, with k_1 the rank of theta (Eq. (17) and its
footnote, which calls theta gamma).  ``MLDecoder.posterior`` runs all chains and returns the full posterior q(h | s).

For many logical qubits the chains are the bottleneck.  ``MLDecoder.adaptive`` is Algorithm 1 of the paper:
the marginal weight

    Wbar_{h_2} = sum_m W_{h_2 + theta(m)} = 2^{k_1 - k/2} Tr M_{chi=0},

the trace of the trivial flux sector alone, for every h_2; then full chains in decreasing order of the
marginal, stopping as soon as the best class weight exceeds the next marginal; and the chain rule
H(h | s) = H(h_2 | s) + sum_{h_2} q(h_2 | s) H(h | h_2, s) with the average over h_2 replaced by one
sample h_2* ~ q(. | s).

Which classes one chain gives is found by linear algebra over GF(2), so the decoder also works on tori
where a string can give a stabilizer.  Not in the paper: Z errors are decoded with the same engine on
``code.dual()``, the rates may differ from qubit to qubit, and the (min, +) chain gives minimum weights
and the distance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import gf2
from .transfer import TransferEngine


@dataclass
class Posterior:
    """Result for one reference error.  Class h = 0 is the class of the reference itself."""
    q: np.ndarray            # posterior q(h | s), length 2^k; bit a of h multiplies code.logicals[a]
    log_ps: float            # ln P(s)

    @property
    def best(self):
        return int(np.argmax(self.q))

    @property
    def entropy(self):
        """Posterior entropy H(h | s) in bits."""
        q = self.q[self.q > 0]
        return float(-(q * np.log2(q)).sum())


@dataclass
class AdaptivePosterior:
    """Result of ``MLDecoder.adaptive`` for one reference error (class 0 is the class of the reference).

    marginal        q(h_2 | s) for every chain, in the order of the decoder's chains;
    chains          {h_2 (class of its chain): q(h_1, h_2 | s) for the classes h_2 ^ twist_classes};
    best, max_q     the ML class and its posterior probability, both exact;
    tied            all classes whose probability equals max_q (they all lie in expanded chains,
                    because the expansion stops only when max_q exceeds the next marginal);
    entropy         estimate of H(h | s) in bits (None if not requested);
    full_chains     full chains that were run; chains_for_decision: those needed for ``best``.
    """
    marginal: np.ndarray
    chains: dict
    twist_classes: np.ndarray
    best: int
    tied: list
    max_q: float
    entropy: float | None
    log_ps: float
    full_chains: int
    chains_for_decision: int

    def q(self, h):
        """q(h | s) if the chain of class h was expanded, else None."""
        for h2, joint in self.chains.items():
            hit = np.flatnonzero(self.twist_classes == (h ^ h2))
            if len(hit):
                return float(joint[hit[0]])
        return None


class MLDecoder:
    """Exact ML decoder for independent X errors with rate(s) p on the code (a ``BBCode`` or any
    ``TorusCode``: a two-dimensional translation-invariant CSS code with several qubits and checks per cell).

    p          one number, or an array with one rate per qubit.
    backend    'cpu' (C kernel if built, else NumPy), 'c', 'numpy', 'cupy' or 'auto'.
    dtype      'float32' or 'float64', for all kernels.  Default: 'float32', which is twice as fast and
               gives the class probabilities to about 1e-6 (not enough to resolve 1 - max q below that,
               at very low p); 'float64' for the NumPy kernel, which is the reference.
    threads    threads of the C kernel (default: all cores).
    direction  'x': cut across the horizontal bonds of a column (w_x * Ly bits), columns absorbed with
               increasing x; '-x': with decreasing x; 'y', '-y': the same along y (w_y * Lx bits);
               'auto': the axis with the smaller cut and, with ``recut``, the sense with the shorter
               state index.
    recut      sum out a combination of selectors as soon as no remaining qubit reads it, and start
               the chain where the state index is shortest (the recut, see ``transfer``; default).  False:
               the cut between two columns, selectors summed out one at a time.
    generated, rescale_every
               options of the GPU kernel, see ``TransferEngine``.
    """

    def __init__(self, code, p=None, backend='cpu', dtype=None, direction='auto', max_bytes=2 ** 30, threads=None,
                 recut=True, weights=None, generated=True, rescale_every=1):
        """weights = (w0, w1), instead of p: the cap of every qubit, w0 if the reference does not flip it and
        w1 if it does (numbers or arrays over qubits; w1 may be complex, w0 must be positive).  The class
        values are then sum_b prod_q w(r_q + (l_h + b)_q) instead of probabilities; for p this is (1 - p, p).
        Used for coherent errors (Sec. IV D, ``decoding.coherent``): the caps (cos theta, -i sin theta) give
        the class amplitudes W^coh_h of Eq. (19)."""
        self.code = code
        if weights is None:
            self.p = np.broadcast_to(np.asarray(p, dtype=float), (code.n,)).copy()
            if not ((self.p > 0) & (self.p < 1)).all():
                raise ValueError('error rates must lie strictly between 0 and 1')
            w0, w1 = 1 - self.p, self.p
        else:
            if p is not None:
                raise ValueError('give p or weights, not both')
            self.p = None
            w0 = np.broadcast_to(np.asarray(weights[0], dtype=float), (code.n,)).copy()
            w1 = np.broadcast_to(np.asarray(weights[1]), (code.n,)).copy()
            if not (w0 > 0).all():
                raise ValueError('w0 must be positive')
        self._t = w1 / w0                           # the engine's weight of a flipped qubit
        self._log_w0 = float(np.log(w0).sum())
        complex_weights = np.iscomplexobj(self._t)
        ext = lambda ax: code.extents()[ax]  # noqa: E731
        dtype = dtype or ('complex128' if complex_weights else 'float64' if backend == 'numpy' else 'float32')
        if complex_weights and not np.issubdtype(np.dtype(dtype), np.complexfloating):
            raise ValueError('complex weights need a complex dtype')

        def engine(direction):
            inner, perm = (code, np.arange(code.n)) if direction[-1] == 'x' else code.swap_xy()
            if direction[0] == '-':
                inner, flip = inner.flip_x()
                perm = perm[flip]
            return TransferEngine(inner, backend, dtype, max_bytes, threads, recut=recut, generated=generated,
                                  rescale_every=rescale_every), perm

        if direction == 'auto':
            direction = 'x' if ext(0) * code.Ly <= ext(1) * code.Lx else 'y'
            if recut:               # both senses: the cheaper chain (start vectors times vector length)
                cost = lambda e: e.nwin - len(e.string_flips()) + e.program.slots  # noqa: E731
                both = [(d, *engine(d)) for d in (direction, '-' + direction)]
                direction, self.engine, self._perm = min(both, key=lambda b: cost(b[1]))
        if not hasattr(self, 'engine'):
            self.engine, self._perm = engine(direction)
        self.direction = direction
        self._plan()

    @classmethod
    def for_z_errors(cls, code, p, **kw):
        """Decoder for Z errors of ``code``; errors and corrections keep the qubit indexing."""
        return cls(code.dual(), p, **kw)

    def _outer(self, mask):
        """Qubit mask of the inner (possibly x-y swapped) code -> mask of self.code."""
        return sum(1 << int(self._perm[q]) for q in range(self.code.n) if mask >> q & 1)

    def _plan(self):
        code, eng = self.code, self.engine
        flips = eng.string_flips()
        self._reps = eng.representatives()
        self._nstrings = len(flips)
        # strings whose logical operators l(m) are independent: one chain gives all their classes
        span, gens = gf2.Span(), []
        for kappa in flips:
            cls = code.class_of(self._outer(eng.string_logical(kappa)))
            if cls and span.add(cls) is not None:
                gens.append((kappa, cls))
        self._twists = [(0, 0)]
        for kappa, cls in gens:
            self._twists += [(k ^ kappa, c ^ cls) for k, c in self._twists]
        # one chain for every h_2: the classes modulo those of the strings
        chains = [0]
        for a in range(code.k):
            if span.add(1 << a) is not None:
                chains += [h ^ 1 << a for h in chains]
        self._chains = chains
        self.n_chains, self.classes_per_chain = len(chains), len(self._twists)
        # strings beyond the independent ones repeat every class of a chain this many times
        self._repeat = 2 ** (len(flips) - len(gens))
        self._twist_classes = np.array([c for _, c in self._twists], dtype=np.int64)
        self.has_trivial_sector = eng.sector_program is not None

    # ------------------------------------------------------------ class weights
    def _chain(self, e_masks, minplus=False):
        """One chain for a batch of errors (bit masks): values (shots, twists) and log scales (shots,)."""
        r = np.array([self.code.to_array(e)[self._perm] for e in e_masks])
        t = self._t[self._perm]
        kappas = [k for k, _ in self._twists]
        return self.engine.traces(r, t, kappas, minplus=minplus)

    def chain_values(self, errors, i):
        """The class values of chain number ``i`` (h_2 = self._chains[i]) for a batch of reference errors.

        Returns (classes, log_values): classes[j] = h_2 ^ twist class j, and the values are
        exp(log_values) with complex log for complex weights; absolute, i.e. sum_b prod_q w(...).
        """
        code = self.code
        vals, scale = self._chain([code.to_mask(e) ^ code.logical(self._chains[i]) for e in errors])
        with np.errstate(divide='ignore'):
            logs = np.log(vals.astype(complex) if np.iscomplexobj(vals) else vals) + (scale + self._log_units())[:, None]
        return self._chains[i] ^ self._twist_classes, logs

    def log_marginals(self, errors):
        """log of the marginal weights of every chain (``marginal_weights``, absolute), shape
        (shots, n_chains); for non-negative weights only."""
        out = []
        for e in errors:
            w, ref = self.marginal_weights(e)
            with np.errstate(divide='ignore'):
                out.append(np.log(w) + ref + self._log_units())
        return np.array(out)

    def posterior_batch(self, errors):
        """Posteriors for several reference errors at once (one list entry per error).

        On the GPU the errors of a batch share every kernel launch, which is what makes small
        codes fast there; on the CPU this is the same as calling ``posterior`` in a loop.
        """
        code = self.code
        rs = [code.to_mask(e) for e in errors]
        cls = np.array([c for _, c in self._twists])
        Z, ref = np.zeros((len(rs), 2 ** code.k)), None
        for h2 in self._chains:
            vals, log_scale = self._chain([r ^ code.logical(h2) for r in rs])
            ref = log_scale if ref is None else ref
            Z[:, h2 ^ cls] = vals * np.exp(log_scale - ref)[:, None]
        ref = ref + self._log_units()
        total = Z.sum(axis=1)
        return [Posterior(q=Z[b] / total[b], log_ps=float(np.log(total[b]) + ref[b])) for b in range(len(rs))]

    def posterior(self, error):
        """Posterior over the 2^k classes, relative to ``error`` as the reference."""
        return self.posterior_batch([error])[0]

    # ------------------------------------------------------------ many logical qubits (Algorithm 1)
    def marginal_weights(self, error):
        """The marginal weights Wbar_{h_2}, proportional to Tr M_{chi=0}, for the chains capped with error + l_{h_2}.

        Returns (weights, log_scale), one weight per chain, in the order of ``self._chains``; in units
        in which the values of a full chain sum to its marginal weight.
        """
        code = self.code
        r = code.to_mask(error)
        t = self._t[self._perm]
        batch = np.array([code.to_array(r ^ code.logical(h2))[self._perm] for h2 in self._chains])
        vals, scale = self.engine.trivial_sector_trace(batch, t)
        ref = float(scale.max())
        return vals * np.exp(scale - ref) / self._repeat, ref

    def adaptive(self, error, entropy=False, rng=None):
        """ML decision and max_h q(h | s) with as few full chains as possible (Algorithm 1 of the paper).

        entropy   also estimate the posterior entropy H(h | s) with the chain rule: H(h_2 | s) is exact,
                  and H(h_1 | h_2, s) is taken for one sample h_2* ~ q(. | s).  Unbiased; needs one more
                  full chain unless h_2* was already expanded.  ``rng`` is a numpy Generator.

        The loop stops when the best class weight exceeds the next marginal weight strictly, where
        Algorithm 1 of the paper stops when it reaches it: with the strict comparison every class
        that ties with the best one lies in an expanded chain (``tied``).
        """
        code = self.code
        r = code.to_mask(error)
        marg, ref = self.marginal_weights(r)
        total = marg.sum()
        q2 = marg / total                                   # q(h_2 | s)
        chains = {}

        def expand(i):
            if i not in chains:
                vals, scale = self._chain([r ^ code.logical(self._chains[i])])
                chains[i] = vals[0] * np.exp(scale[0] - ref) / total       # q(h_1, h_2 | s), over the twists
            return chains[i]

        order = np.argsort(-q2, kind='stable')
        best_q, best = -1.0, 0
        for n, i in enumerate(order):
            joint = expand(i)
            j = int(np.argmax(joint))
            if joint[j] > best_q:
                best_q, best = float(joint[j]), self._chains[i] ^ int(self._twist_classes[j])
            if n + 1 == len(order) or best_q > q2[order[n + 1]] * (1 + 1e-9):      # "exceeds": strictly
                break
        decided = len(chains)
        tied = sorted(int(self._chains[i] ^ c) for i, joint in chains.items()
                      for c in self._twist_classes[joint >= best_q * (1 - 1e-9)])
        h = None
        if entropy:
            star = int((rng or np.random.default_rng()).choice(len(q2), p=q2))
            cond = expand(star) / q2[star]                  # q(h_1 | h_2*, s)
            nz = lambda x: x[x > 0]  # noqa: E731
            h = float(-(nz(q2) * np.log2(nz(q2))).sum() - (nz(cond) * np.log2(nz(cond))).sum())
        return AdaptivePosterior(marginal=q2, chains={self._chains[i]: v for i, v in chains.items()},
                                 twist_classes=self._twist_classes, best=best, tied=tied, max_q=best_q, entropy=h,
                                 log_ps=float(np.log(total) + ref + self._log_units()),
                                 full_chains=len(chains), chains_for_decision=decided)

    def _log_units(self):
        """ln of the factor between the engine's values and class weights: the engine sums over the
        representatives only and drops prod (1 - p_q); W_h = Z_h / |ker H_X^dagger|."""
        return (self._nstrings - len(self.code.code_symmetries)) * np.log(2) + self._log_w0

    def chain_rule_entropy(self, error, post, rng=None):
        """A new estimate of H(h | s) in bits from a result ``post`` of ``adaptive`` for the reference
        ``error``: H(h_2 | s) is exact, and H(h_1 | h_2*, s) is taken for a new sample h_2* ~ q(. | s).
        If the chain of h_2* is not in ``post``, it is computed and added to it."""
        q2 = post.marginal
        star = int((rng or np.random.default_rng()).choice(len(q2), p=q2))
        h2 = self._chains[star]
        if h2 not in post.chains:
            vals, _ = self._chain([self.code.to_mask(error) ^ self.code.logical(h2)])
            post.chains[h2] = vals[0] / vals[0].sum() * q2[star]
            post.full_chains += 1
        cond = post.chains[h2] / post.chains[h2].sum()        # q(h_1 | h_2*, s)
        nz = lambda x: x[x > 0]  # noqa: E731
        return float(-(nz(q2) * np.log2(nz(q2))).sum() - (nz(cond) * np.log2(nz(cond))).sum())

    def decode(self, syndrome):
        """Most likely class for a syndrome (bit mask over Z checks): returns a correction (bit mask).
        With more than four chains, Algorithm 1 (``adaptive``) finds the class instead of the full posterior."""
        r = self.code.reference_error(syndrome)
        if self.has_trivial_sector and self.n_chains > 4:
            return r ^ self.code.logical(self.adaptive(r).best)
        return r ^ self.code.logical(self.posterior(r).best)

    def class_min_weights(self, error=0):
        """Minimum weight of error + l_h + (stabilizer) for every class h (min-plus chain)."""
        code = self.code
        r = code.to_mask(error)
        out = np.zeros(2 ** code.k)
        for h2 in self._chains:
            vals, _ = self._chain([r ^ code.logical(h2)], minplus=True)
            for (_, cls), v in zip(self._twists, vals[0]):
                out[h2 ^ cls] = v
        return out.astype(int)


def x_distance(code, **kw):
    """Minimum weight of a nontrivial X logical operator, from the min-plus chain."""
    if code.k == 0:
        return None
    return int(MLDecoder(code, 0.5 - 1e-9, **kw).class_min_weights()[1:].min())


def distance(code, **kw):
    """Code distance min(d_X, d_Z)."""
    if code.k == 0:
        return None
    return min(x_distance(code, **kw), x_distance(code.dual(), **kw))


# ---------------------------------------------------------------- brute force (for validation)

def brute_force_posterior(code, error, p):
    """The same posterior by enumerating all stabilizers; needs n <= 64 and a small code."""
    if code.n > 64:
        raise ValueError('brute force needs n <= 64')
    p = np.broadcast_to(np.asarray(p, dtype=float), (code.n,))
    basis = gf2.Span(code.hx).vectors
    words = np.zeros(1, dtype=np.uint64)
    for b in basis:
        words = np.concatenate([words, words ^ np.uint64(b)])
    lr = np.log(p / (1 - p))
    r = code.to_mask(error)
    W = np.zeros(2 ** code.k)
    for h in range(2 ** code.k):
        e = words ^ np.uint64(r ^ code.logical(h))
        logw = np.zeros(len(e))
        for q in range(code.n):
            logw += lr[q] * ((e >> np.uint64(q)) & np.uint64(1))
        W[h] = np.exp(logw).sum()
    total = W.sum()
    return Posterior(q=W / total, log_ps=float(np.log(total) + np.log1p(-p).sum()))
