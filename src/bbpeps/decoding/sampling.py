"""Monte Carlo estimate of the ML logical error rate and the coherent information.

Protocol of Sec. IV C: draw an error e, take it as the reference error (so the true
class is h = 0; the decoder does not use this), and compute the exact posterior
q(h | s).  Shot number i always uses the random stream (seed, i), so runs can be
resumed and different decoders can be compared on the same errors.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .decoder import MLDecoder


def draw_error(code, p, seed, shot):
    """The error of shot number ``shot``: a 0/1 array over qubits."""
    rng = np.random.default_rng([int(seed), int(shot)])
    return (rng.random(code.n) < np.broadcast_to(p, (code.n,))).astype(np.uint8)


def _record(shot, weight, q, true_class, log_ps, entropy, seconds):
    top = float(q.max())
    tied = q >= top * (1 - 1e-9)
    return dict(shot=shot, weight=weight, success=(1 / int(tied.sum()) if tied[true_class] else 0.0),
                max_q=top, q_true=float(q[true_class]), entropy=entropy, log_ps=log_ps, seconds=round(seconds, 5))


def _adaptive_record(shot, weight, post, true_class, seconds, entropy):
    """Record from an AdaptivePosterior.  q_true is None if the chain of the true class was not run;
    then the true class is certainly not the ML class."""
    q_true = post.q(true_class)
    success = 1 / len(post.tied) if true_class in post.tied else 0.0
    return dict(shot=shot, weight=weight, success=success, max_q=post.max_q,
                q_true=q_true, entropy=entropy, log_ps=post.log_ps, full_chains=post.full_chains,
                seconds=round(seconds, 5))


class _Runner:
    """Decodes shots by number; keeps a cache of posteriors by syndrome.

    Two errors with the same syndrome have the same class weights up to a relabelling of the
    classes: if q0 is the posterior relative to the reference r0, the class of e is the class c of
    e + r0, and everything recorded follows from q0 and c.  At low error rates most syndromes
    repeat (the trivial one above all), so most shots need no contraction.

    With Algorithm 1 the entropy is an estimate from one sampled chain.  A repeated syndrome draws its
    own sample, from the random stream of its shot, so that the estimates of different shots are
    independent; the chain is computed, and kept, if the cached result does not have it yet.
    """

    def __init__(self, code, p, seed, decoder, batch, cache, adaptive=False, entropy=True):
        self.code, self.p, self.seed, self.dec, self.batch = code, p, seed, decoder, max(1, batch)
        self.adaptive, self.entropy = adaptive, entropy
        self.cache = {} if cache else None
        self.cache_limit = max(1, 2 ** 26 // (8 << code.k))        # about 64 MB of posteriors
        self.hits = 0

    def run(self, shots):
        """Records for the given shot numbers, in the same order."""
        code, out, todo = self.code, {}, []
        for i in shots:
            e = draw_error(code, self.p, self.seed, i)
            mask, syn = code.to_mask(e), None
            if self.cache is not None:
                syn = code.syndrome(mask)
                if syn in self.cache:
                    r0, q, log_ps, entropy = self.cache[syn]
                    true = code.class_of(mask ^ r0)
                    if self.adaptive:                  # q is the AdaptivePosterior of r0
                        t0, before = time.time(), q.full_chains
                        if self.entropy:
                            entropy = self.dec.chain_rule_entropy(r0, q, self._entropy_rng(i))
                        dt = time.time() - t0 if q.full_chains > before else 0.0
                        out[i] = _adaptive_record(i, int(e.sum()), q, true, dt, entropy)
                    else:
                        out[i] = _record(i, int(e.sum()), q, true, log_ps, entropy, 0.0)
                    self.hits += 1
                    continue
            if self.adaptive:      # Algorithm 1: marginal weights, then full chains only as far as needed
                t0 = time.time()
                post = self.dec.adaptive(mask, entropy=self.entropy, rng=self._entropy_rng(i))
                out[i] = _adaptive_record(i, int(e.sum()), post, 0, time.time() - t0, post.entropy)
                if self.cache is not None and len(self.cache) < self.cache_limit:
                    self.cache.setdefault(syn, (mask, post, post.log_ps, post.entropy))
                continue
            todo.append((i, e, mask, syn))
            if len(todo) == self.batch:
                self._decode(todo, out)
                todo = []
        if todo:
            self._decode(todo, out)
        return [out[i] for i in shots]

    def _entropy_rng(self, shot):
        return np.random.default_rng([int(self.seed), int(shot), 1])

    def _decode(self, todo, out):
        t0 = time.time()
        posts = self.dec.posterior_batch([mask for _, _, mask, _ in todo])
        dt = (time.time() - t0) / len(todo)
        for (i, e, mask, syn), post in zip(todo, posts):
            out[i] = _record(i, int(e.sum()), post.q, 0, post.log_ps, post.entropy, dt)
            if self.cache is not None and len(self.cache) < self.cache_limit:
                self.cache.setdefault(syn, (mask, post.q, post.log_ps, post.entropy))


_worker_runner = None


def _worker_init(code, p, seed, batch, cache, adaptive, entropy, decoder_kw):
    global _worker_runner
    _worker_runner = _Runner(code, p, seed, MLDecoder(code, p, **decoder_kw), batch, cache, adaptive, entropy)


def _worker_run(shots):
    return _worker_runner.run(shots)


def sample(code, p, shots, seed=0, out=None, decoder=None, progress=None, batch=1, jobs=1, cache=True,
           adaptive=False, entropy=True, **decoder_kw):
    """Decode ``shots`` sampled errors; returns one record (dict) per shot.

    out       path of a JSON-lines file: records are appended, and shots already there are skipped.
    decoder   an existing MLDecoder (otherwise one is built with ``decoder_kw``).
    progress  called as progress(done, shots, record) after every shot.
    batch     shots decoded together.  On the GPU this is what makes small codes fast.
    jobs      worker processes, each with its own decoder (by default with one thread each).
              Best for small and medium codes on the CPU; large codes already use all cores.
    cache     reuse the posterior of a syndrome that has been decoded before (see ``_Runner``).
    adaptive  use ``MLDecoder.adaptive`` (Algorithm 1 of the paper) instead of the full posterior: the ML decision and
              max_q are exact, the entropy is the unbiased chain-rule estimate (entropy=False skips
              it and saves a chain), with its own sampled chain for every shot, cached or not.
              Meant for codes with many logical qubits.

    Record: shot, weight (of the error), success (1 if the ML class is the true one, 1/m for an
    m-fold tie), max_q, q_true, entropy (bits), log_ps and seconds (0 for a cached syndrome).
    """
    done = {}
    if out and os.path.exists(out):
        with open(out) as f:
            done = {r['shot']: r for r in map(json.loads, filter(str.strip, f))}
    pending = [i for i in range(shots) if i not in done]
    fh = open(out, 'a') if out else None

    def keep(recs):
        for rec in recs:
            done[rec['shot']] = rec
            if fh:
                fh.write(json.dumps(rec) + '\n')
            if progress:
                progress(len(done), shots, rec)
        if fh:
            fh.flush()

    try:
        if jobs > 1 and pending:
            if decoder is not None:
                raise ValueError('jobs > 1 builds its own decoders; pass decoder options instead')
            import multiprocessing as mp
            kw = dict({'threads': 1}, **decoder_kw)
            size = max(batch, min(256, -(-len(pending) // (4 * jobs))))
            chunks = [pending[i:i + size] for i in range(0, len(pending), size)]
            init = (code, p, seed, batch, cache, adaptive, entropy, kw)
            with mp.get_context('spawn').Pool(jobs, _worker_init, init) as pool:
                for recs in pool.imap(_worker_run, chunks):
                    keep(recs)
        elif pending:
            runner = _Runner(code, p, seed, decoder or MLDecoder(code, p, **decoder_kw), batch, cache,
                             adaptive, entropy)
            size = max(batch, 1)
            for i in range(0, len(pending), size):
                keep(runner.run(pending[i:i + size]))
    finally:
        if fh:
            fh.close()
    return [done[i] for i in sorted(done) if i < shots]


def summarize(records, k):
    """Averages with 95% confidence half-widths (1.96 standard errors).

    ler        fraction of wrong ML decisions.
    ler_soft   mean of 1 - max_h q(h | s): the same quantity, Eq. (18), with smaller variance.
    ic         coherent information k - E H(h | s), in bits.
    """
    def mean_ci(x):
        x = np.asarray(x, dtype=float)
        return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float('nan')

    ler = mean_ci([1 - r['success'] for r in records])
    soft = mean_ci([1 - r['max_q'] for r in records])
    has_entropy = all(r['entropy'] is not None for r in records)
    ent = mean_ci([r['entropy'] for r in records]) if has_entropy else (float('nan'), float('nan'))
    out = dict(shots=len(records), ler=ler[0], ler_ci=ler[1], ler_soft=soft[0], ler_soft_ci=soft[1],
               ic=k - ent[0], ic_ci=ent[1], seconds_per_shot=float(np.mean([r.get('seconds', 0) for r in records])))
    if all('full_chains' in r for r in records):
        out['full_chains'] = float(np.mean([r['full_chains'] for r in records]))
    return out
