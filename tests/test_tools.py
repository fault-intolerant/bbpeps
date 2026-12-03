import json

import numpy as np

from bbpeps import BBCode, MLDecoder, PEPSTensor, sample, summarize
from bbpeps.__main__ import main
from bbpeps.anyons import AnyonModule
from bbpeps.draw import figure
from bbpeps.decoding import draw_error


def test_sampling_is_reproducible_and_resumable(tmp_path):
    code = BBCode.named('toric', 4, 4)
    out = tmp_path / 'run.jsonl'
    first = sample(code, 0.08, 20, seed=5, out=str(out))
    again = sample(code, 0.08, 40, seed=5, out=str(out))
    assert again[:20] == first and len(again) == 40
    assert len(out.read_text().splitlines()) == 40
    fresh = sample(code, 0.08, 40, seed=5)
    strip = lambda rs: [{k: v for k, v in r.items() if k != 'seconds'} for r in rs]  # noqa: E731
    assert strip(fresh) == strip([json.loads(l) for l in out.read_text().splitlines()])
    s = summarize(again, code.k)
    assert 0 <= s['ler'] <= 1 and 0 <= s['ic'] <= code.k + 1e-9
    assert np.array_equal(draw_error(code, 0.08, 5, 3), draw_error(code, 0.08, 5, 3))


def test_record_fields_match_the_posterior():
    code = BBCode.named('colour', 3, 3)
    dec = MLDecoder(code, 0.1, dtype='float64')
    rec = sample(code, 0.1, 5, seed=1, decoder=dec)[3]
    post = dec.posterior(draw_error(code, 0.1, 1, 3))
    assert np.isclose(rec['max_q'], post.q.max()) and np.isclose(rec['entropy'], post.entropy)
    assert np.isclose(rec['q_true'], post.q[0])


def test_figure_and_cli(tmp_path, capsys):
    tensor, module = PEPSTensor('x3+y+y2', 'y3+x+x2'), AnyonModule('x3+y+y2', 'y3+x+x2')
    tex = figure(tensor, module, np.eye(8, dtype=np.uint8)[1])
    assert tex.count(r'\begin{scope}') == tex.count(r'\end{scope}') and 'stringred' in tex
    assert 'stringred,line width' not in figure(tensor)
    main(['info', 'gross', '--size', '6', '6'])
    main(['info', '1+x', '1+x2'])                     # common factor: tensor only
    main(['sample', 'toric', '--size', '3', '3', '--p', '0.05', '--shots', '5', '--z'])
    main(['draw', 'colour', '--symmetry', '0', '--out', str(tmp_path / 'c.tex')])
    text = capsys.readouterr().out
    assert 'dimension 8' in text and 'common factor' in text and 'LER' in text
    assert (tmp_path / 'c.tex').read_text().startswith(r'\documentclass')


def _same(a, b):
    assert [r['shot'] for r in a] == [r['shot'] for r in b]
    for x, y in zip(a, b):
        for key in ('weight', 'success', 'max_q', 'q_true', 'entropy', 'log_ps'):
            assert np.isclose(x[key], y[key], rtol=1e-9, atol=1e-12), (x, y)


def test_cache_batch_and_jobs_give_the_same_records():
    code = BBCode.named('q30', 5, 3)
    plain = sample(code, 0.02, 300, seed=3, cache=False)
    cached = sample(code, 0.02, 300, seed=3)
    assert sum(r['seconds'] == 0 for r in cached) > 100          # most syndromes repeat at p = 0.02
    _same(plain, cached)
    _same(plain, sample(code, 0.02, 300, seed=3, batch=7))
    _same(plain, sample(code, 0.02, 300, seed=3, jobs=2, batch=3))


def test_posterior_batch_equals_single():
    code = BBCode.named('colour', 6, 3)
    dec = MLDecoder(code, 0.1, dtype='float64')
    errors = [draw_error(code, 0.1, 0, i) for i in range(5)]
    for e, post in zip(errors, dec.posterior_batch(errors)):
        one = dec.posterior(e)
        assert np.allclose(post.q, one.q, rtol=1e-12) and np.isclose(post.log_ps, one.log_ps)


def test_adaptive_sampling_agrees_with_full_sampling():
    code = BBCode.named('gross', 6, 3)
    full = sample(code, 0.06, 60, seed=2, cache=False, dtype='float64')       # exact comparison: double precision
    for kw in (dict(cache=False), dict(), dict(jobs=2)):
        ad = sample(code, 0.06, 60, seed=2, adaptive=True, dtype='float64', **kw)
        for a, b in zip(full, ad):
            assert np.isclose(a['success'], b['success'])                   # also for tied classes
            assert np.isclose(a['max_q'], b['max_q'], rtol=1e-8) and np.isclose(a['log_ps'], b['log_ps'], rtol=1e-9)
            assert b['q_true'] is None or np.isclose(a['q_true'], b['q_true'], rtol=1e-7, atol=1e-12)
    s = summarize(ad, code.k)
    assert s['full_chains'] < 16 and np.isfinite(s['ic'])
    assert np.isnan(summarize(sample(code, 0.06, 5, seed=2, adaptive=True, entropy=False), code.k)['ic'])


def test_cached_syndromes_draw_their_own_chain_for_the_entropy():
    code = BBCode.named('toric', 3, 3)
    p, shots = 0.15, 300
    dec = MLDecoder(code, p, dtype='float64')
    assert dec.has_trivial_sector and dec.n_chains > 1
    ad = sample(code, p, shots, seed=1, adaptive=True, decoder=dec)
    assert sum(r['seconds'] == 0 for r in ad) > 100                       # most syndromes repeat
    by_syndrome, exact = {}, []
    for r in ad:
        e = draw_error(code, p, 1, r['shot'])
        q = dec.posterior(e).q
        nz = lambda x: x[x > 0]  # noqa: E731
        q2 = np.array([q[h2 ^ dec._twist_classes].sum() for h2 in dec._chains])
        H2 = -(nz(q2) * np.log2(nz(q2))).sum()
        cond = [-(nz(q[h2 ^ dec._twist_classes] / w) * np.log2(nz(q[h2 ^ dec._twist_classes] / w))).sum()
                for h2, w in zip(dec._chains, q2)]
        # the estimate of a shot is H(h_2 | s) + H(h_1 | h_2*, s) for one of the chains
        assert np.isclose(r['entropy'], H2 + np.array(cond), atol=1e-9).any()
        assert np.isclose(r['max_q'], q.max())
        exact.append(-(nz(q) * np.log2(nz(q))).sum())
        by_syndrome.setdefault(code.syndrome(e), []).append(round(r['entropy'], 9))
    # shots with the same syndrome do not share one sample ...
    assert any(len(set(v)) > 1 for v in by_syndrome.values())
    # ... and the mean is that of the exact entropy within the Monte Carlo error
    d = np.array([r['entropy'] for r in ad]) - np.array(exact)
    assert abs(d.mean()) < 4 * d.std(ddof=1) / np.sqrt(shots)
