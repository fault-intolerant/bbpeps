"""Coherent X rotations: complex amplitudes from the PEPS against exhaustive enumeration."""
import numpy as np
import pytest

from bbpeps import BBCode, MLDecoder
from bbpeps.core.code import TorusCode
from bbpeps.decoding.coherent import CoherentDecoder, exact_fidelities, exact_tables, walsh, z_logicals


def test_walsh_is_the_hadamard_transform():
    for k in (1, 2, 3):
        rng = np.random.default_rng(k)
        a = rng.normal(size=2 ** k) + 1j * rng.normal(size=2 ** k)
        H = np.array([[(-1) ** bin(c & h).count('1') for h in range(2 ** k)] for c in range(2 ** k)])
        assert np.allclose(walsh(a, k), H @ a)


@pytest.mark.parametrize('code', [BBCode.named('toric', 3, 2), BBCode.named('colour', 3, 3),
                                  TorusCode.named('color488', 2, 2), BBCode.named('gross', 3, 3)])
@pytest.mark.parametrize('theta', [0.25, 0.45])
def test_shot_values_against_enumeration(code, theta):
    alpha, W, idx = exact_tables(code, theta)
    ex = exact_fidelities(code, theta)
    assert ex['sum_P'] == pytest.approx(1) and ex['sum_W'] == pytest.approx(1)
    assert ex['C'] >= ex['S'] - 1e-12 and ex['U'] >= ex['C'] - 1e-12
    Z = z_logicals(code)
    dec = CoherentDecoder(code, theta, adaptive=code.k > 4)
    rng = np.random.default_rng(1)
    for _ in range(5):
        e = int((rng.random(code.n) < np.sin(theta) ** 2) @ (1 << np.arange(code.n)))
        i = idx[code.syndrome(e)]
        ce = sum((bin(e & z).count('1') & 1) << j for j, z in enumerate(Z))
        al, ptw = alpha[i][[ce ^ h for h in range(2 ** code.k)]], W[i].sum()
        for which in (('S', 'C', 'U'), ('S', 'C')):
            r = dec.shot(e, which)
            assert r['log_ptw'] == pytest.approx(np.log(ptw), abs=1e-10)
            assert r['S'] == pytest.approx(abs(al[r['hS']]) ** 2 / ptw, rel=1e-10)
            assert r['C'] == pytest.approx((abs(al) ** 2).max() / ptw, rel=1e-10)
            if 'U' in which:
                assert r['U'] == pytest.approx(np.abs(walsh(al, code.k)).sum() ** 2 / 4 ** code.k / ptw, rel=1e-10)
            assert r['w'] == pytest.approx((abs(al) ** 2).sum() / ptw, rel=1e-10)
            assert abs(al[r['hC']]) ** 2 == pytest.approx((abs(al) ** 2).max(), rel=1e-10)
        only = dec.shot(e, ('S',))                               # the chain of the decision alone
        assert only['S'] == pytest.approx(r['S'], rel=1e-10) and only['chains'] == 1 and 'C' not in only
        for b in dec.batch_all([e, e]):
            assert all(b[key] == pytest.approx(r[key], rel=1e-10) for key in ('T', 'S', 'C', 'w'))


def test_weights_reproduce_the_stochastic_decoder():
    code = BBCode.named('colour', 6, 6)
    p = 0.08
    e = (np.random.default_rng(2).random(code.n) < p).astype(np.uint8)
    a = MLDecoder(code, p, backend='numpy').posterior(e)
    b = MLDecoder(code, weights=(1 - p, p), backend='numpy').posterior(e)
    assert np.allclose(a.q, b.q) and a.log_ps == pytest.approx(b.log_ps)
