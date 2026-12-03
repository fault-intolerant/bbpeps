import itertools

import numpy as np
import pytest

from bbpeps import (BBCode, MLDecoder, PEPSTensor, brute_force_posterior, code_tree, distance, gf2, have_c_kernel,
                    parse_poly, x_distance)

# every engine test runs on the pure NumPy kernel and on the compiled C kernel
BACKENDS = ['numpy', pytest.param('c', marks=pytest.mark.skipif(not have_c_kernel(), reason='C kernel not built'))]


def test_parse():
    assert parse_poly('x3+y+y2') == ((0, 1), (0, 2), (3, 0))
    assert parse_poly('x^3 + y + y^2') == parse_poly('x3+y+y2')
    assert parse_poly('x^-1y^3+1') == ((-1, 3), (0, 0))
    assert parse_poly('x*y + x^{2}y') == ((1, 1), (2, 1))
    with pytest.raises(ValueError):
        parse_poly('x+z')


@pytest.mark.parametrize('name, size, k', [
    ('toric', (4, 4), 2), ('toric', (5, 3), 2), ('colour', (6, 6), 4), ('colour', (4, 4), 0),
    ('gross', (12, 6), 12), ('gross', (6, 6), 12), ('gross', (9, 6), 8), ('q30', (5, 3), 4), ('q30', (5, 4), 0),
])
def test_k(name, size, k):
    code = BBCode.named(name, *size)
    assert code.k == k
    assert all((a & b).bit_count() % 2 == 0 for a in code.hx for b in code.hz)
    assert len(code.logicals) == k and len(code.code_symmetries) == k // 2
    for a, l in enumerate(code.logicals):
        assert code.syndrome(l) == 0 and code.class_of(l) == 1 << a


def test_reference_error_and_dual():
    code = BBCode.named('gross', 6, 6)
    rng = np.random.default_rng(0)
    e = rng.integers(0, 2, code.n)
    s = code.syndrome(e)
    assert code.syndrome(code.reference_error(s)) == s
    dual = code.dual()
    assert sorted(dual.hz) == sorted(code.hx) and dual.k == code.k


@pytest.mark.parametrize('name, dims', [('toric', (2, 2)), ('gross', (8, 8)), ('q30', (4, 4)), ('l7m3', (8, 4))])
def test_tree_and_tensor(name, dims):
    code = BBCode.named(name, 6, 6)
    T = PEPSTensor.from_code(code)
    assert (T.D_x, T.D_y) == dims
    for size in [(3, 3), (4, 4), (5, 3), (6, 6), (7, 3)]:
        assert T.contract_gf2(*size)


def test_colour_tensor_is_eq_tensorcolor():
    f, g = '1+x+xy', '1+y+xy'
    assert {(PEPSTensor(f, g, prefer=d).D_x, PEPSTensor(f, g, prefer=d).D_y) for d in 'xy'} == {(2, 4), (4, 2)}
    T = PEPSTensor(f, g)                    # the default tree is the one of Fig. 2(b): D_x = 2, D_y = 4
    assert T.legs == {'R': ((0, 0),), 'L': ((1, 0),), 'U': ((0, 0), (1, 0)), 'D': ((0, 1), (1, 1))}
    dense = T.dense()
    assert dense.shape == (2, 2, 2, 2, 4, 4) and dense.sum() == 2 ** 4
    # Eq. (7), index by index: delta_{r u1} delta_{l u2} delta_{a, l+r+d2} delta_{b, r+d1+d2}
    for a, b, l, r, D, U in itertools.product(range(2), range(2), range(2), range(2), range(4), range(4)):
        d1, d2, u1, u2 = D & 1, D >> 1, U & 1, U >> 1
        want = r == u1 and l == u2 and a == (l + r + d2) % 2 and b == (r + d1 + d2) % 2
        assert dense[a, b, l, r, D, U] == int(want)
    assert all(T.contract_gf2(*s) for s in [(3, 3), (6, 6), (4, 5)])


def test_gross_tensor_is_eq_tensorgross():
    T = PEPSTensor('x3+y+y2', 'y3+x+x2')
    assert T.legs == {'R': ((0, 0), (1, 0), (2, 0)), 'L': ((1, 0), (2, 0), (3, 0)),
                      'U': ((0, 0), (0, 1), (0, 2)), 'D': ((0, 1), (0, 2), (0, 3))}
    assert T.tree.steiner_vertices == ((0, 0),)
    dense = T.dense()
    bits = lambda v: [v >> k & 1 for k in range(3)]  # noqa: E731
    for a, b, L, R, D, U in itertools.product(range(2), range(2), *[range(8)] * 4):
        l, r, d, u = bits(L), bits(R), bits(D), bits(U)
        want = (r[0] == u[0] and r[1] == l[0] and r[2] == l[1] and u[1] == d[0] and u[2] == d[1]
                and a == (l[2] + d[0] + d[1]) % 2 and b == (d[2] + l[0] + l[1]) % 2)
        assert dense[a, b, L, R, D, U] == int(want)


@pytest.mark.parametrize('A, B, size', [('1+x', '1+y', (3, 3)), ('1+x+xy', '1+y+xy', (3, 3)),
                                        ('xy+x2y', '1+y+x2y2', (3, 2))])
def test_overlap_is_selector_sum(A, B, size):
    code = BBCode(A, B, *size)
    T = PEPSTensor(A, B)
    rng = np.random.default_rng(1)
    caps = rng.random((code.n, 2))
    ref = 0.0
    for g in range(2 ** code.N):
        y = 0
        for c in range(code.N):
            if g >> c & 1:
                y ^= code.hx[c]
        ref += np.prod([caps[q, y >> q & 1] for q in range(code.n)])
    assert np.isclose(T.overlap(*size, caps), ref, rtol=1e-10)


CASES = [
    ('1+x', '1+y', (3, 3)), ('1+x', '1+y', (4, 3)), ('1+x+xy', '1+y+xy', (3, 3)), ('1+x+xy', '1+y+xy', (3, 6)),
    ('xy+x2y', '1+y+x2y2', (5, 3)), ('xy+x2y', '1+y+x2y2', (4, 3)), ('x3+y+y2', 'y3+x+x2', (3, 3)),
    ('x3+y+y2', 'y3+x+x2', (4, 3)), ('1+y', '1+y+y2', (3, 4)),
    ('x2+y', '1+x+xy2', (2, 5)), ('1+x+x^-1y2', '1+y+x2y^-1', (3, 3)),
]


@pytest.mark.parametrize('A, B, size', CASES)
@pytest.mark.parametrize('direction', ['x', 'y'])
@pytest.mark.parametrize('backend', BACKENDS)
def test_posterior_against_brute_force(A, B, size, direction, backend):
    code = BBCode(A, B, *size)
    rng = np.random.default_rng(2)
    p = 0.08
    dec = MLDecoder(code, p, direction=direction, backend=backend, dtype='float64')
    assert dec.n_chains * dec.classes_per_chain == 2 ** code.k
    for _ in range(3):
        e = (rng.random(code.n) < p).astype(np.uint8)
        got, want = dec.posterior(e), brute_force_posterior(code, e, p)
        assert np.allclose(got.q, want.q, rtol=1e-9, atol=1e-13)
        assert np.isclose(got.log_ps, want.log_ps, rtol=1e-10)


@pytest.mark.parametrize('backend', BACKENDS)
def test_nonuniform_rates_and_float32(backend):
    code = BBCode.named('q30', 5, 3)
    rng = np.random.default_rng(3)
    p = rng.uniform(0.02, 0.2, code.n)
    e = (rng.random(code.n) < p).astype(np.uint8)
    want = brute_force_posterior(code, e, p)
    got = MLDecoder(code, p, backend=backend, dtype='float64').posterior(e)
    assert np.allclose(got.q, want.q, rtol=1e-9) and np.isclose(got.log_ps, want.log_ps, rtol=1e-10)
    assert np.allclose(MLDecoder(code, p, backend=backend, dtype='float32').posterior(e).q, want.q, atol=1e-5)


@pytest.mark.skipif(not have_c_kernel(), reason='C kernel not built')
@pytest.mark.parametrize('name, size', [('gross', (6, 3)), ('colour', (6, 6)), ('l7m3', (7, 3)), ('q30', (10, 3)),
                                          ('colour', (3, 9)), ('toric', (5, 4))])
def test_c_kernel_in_float32(name, size):
    """Full posterior, Algorithm 1 (block of the trivial sector) and minimum weights against float64 NumPy."""
    code = BBCode.named(name, *size)
    ref, c32 = MLDecoder(code, 0.07, backend='numpy', dtype='float64'), MLDecoder(code, 0.07, backend='c', dtype='float32')
    rng = np.random.default_rng(5)
    for _ in range(3):
        e = (rng.random(code.n) < 0.07).astype(np.uint8)
        assert np.allclose(c32.posterior(e).q, ref.posterior(e).q, atol=2e-5)
        if ref.has_trivial_sector:
            a, b = c32.adaptive(e), ref.adaptive(e)
            assert np.allclose(a.marginal, b.marginal, atol=2e-5) and np.isclose(a.max_q, b.max_q, atol=2e-5)
    assert np.array_equal(c32.class_min_weights(), ref.class_min_weights())


@pytest.mark.parametrize('backend', BACKENDS)
def test_chunking_and_threads_do_not_change_the_result(backend):
    code = BBCode.named('colour', 3, 6)
    e = np.zeros(code.n, dtype=np.uint8)
    e[[1, 7, 20]] = 1
    a = MLDecoder(code, 0.1, direction='y', backend=backend, threads=1, dtype='float64').posterior(e)
    b = MLDecoder(code, 0.1, direction='y', backend=backend, threads=5, max_bytes=2 ** 12, dtype='float64').posterior(e)
    c = MLDecoder(code, 0.1, direction='y', backend=backend, threads=5, dtype='float64').posterior(e)
    assert np.allclose(a.q, b.q, rtol=1e-12) and np.allclose(a.q, c.q, rtol=1e-12)
    assert np.isclose(a.log_ps, c.log_ps, rtol=1e-12)


def test_paper_chain_counts():
    for name, size, chains in [('colour', (6, 6), 4), ('q30', (5, 3), 4), ('toric', (4, 4), 2)]:
        dec = MLDecoder(BBCode.named(name, *size), 0.1, direction='x', dtype='float64')
        assert (dec.n_chains, dec.classes_per_chain) == (chains, chains)


def test_decode_and_z_errors():
    code = BBCode.named('q30', 5, 3)
    dec = MLDecoder(code, 0.05, dtype='float64')
    e = 1 << code.qubit(0, 1, 1) | 1 << code.qubit(1, 2, 1)
    fix = dec.decode(code.syndrome(e))
    assert code.syndrome(fix) == code.syndrome(e) and code.class_of(fix ^ e) == 0
    zdec = MLDecoder.for_z_errors(code, 0.05, dtype='float64')
    x_syndrome = lambda z: sum(((r & z).bit_count() & 1) << c for c, r in enumerate(code.hx))  # noqa: E731
    z = 1 << 3 | 1 << 17
    fix = zdec.decode(zdec.code.syndrome(z))
    assert zdec.code.syndrome(z) == x_syndrome(z) and x_syndrome(fix) == x_syndrome(z)
    assert zdec.code.class_of(fix ^ z) == 0


def brute_distance(code):
    best = code.n
    span = gf2.Span(code.hx).vectors
    words = [0]
    for b in span:
        words += [w ^ b for w in words]
    for h in range(1, 2 ** code.k):
        l = code.logical(h)
        best = min(best, min((w ^ l).bit_count() for w in words))
    return best


@pytest.mark.parametrize('name, size', [('toric', (3, 3)), ('toric', (4, 3)), ('colour', (3, 3)), ('gross', (3, 3))])
@pytest.mark.parametrize('backend', BACKENDS)
def test_distance_against_brute_force(name, size, backend):
    code = BBCode.named(name, *size)
    assert x_distance(code, backend=backend) == brute_distance(code)
    assert x_distance(code, direction='y', backend=backend) == brute_distance(code)


def test_known_distances():
    assert distance(BBCode.named('toric', 5, 5)) == 5
    assert distance(BBCode.named('q30', 5, 3)) == 5
    assert distance(BBCode.named('q30', 10, 3)) == 6
    assert code_tree('1+x', '1+y').n_x == 1


def test_float32_does_not_underflow():
    # twelve errors at p = 1e-4: every term is below 1e-45, the smallest float32
    code = BBCode.named('q30', 5, 3)
    e = np.zeros(code.n, dtype=np.uint8)
    e[::3][:12] = 1
    want = brute_force_posterior(code, e, 1e-4)
    got = MLDecoder(code, 1e-4, backend='numpy', dtype='float32').posterior(e)
    assert np.isfinite(got.log_ps) and np.isclose(got.log_ps, want.log_ps, rtol=1e-5)
    assert np.allclose(got.q, want.q, atol=1e-5)


@pytest.mark.skipif(not have_c_kernel(), reason='C kernel not built')
def test_c_kernel_rescales_and_matches_numpy_on_a_larger_code():
    code = BBCode.named('colour', 9, 9)
    e = (np.random.default_rng(7).random(code.n) < 0.1).astype(np.uint8)
    a, b = MLDecoder(code, 0.1, backend='numpy', dtype='float64').posterior(e), MLDecoder(code, 0.1, backend='c', dtype='float64').posterior(e)
    assert np.allclose(a.q, b.q, rtol=1e-10) and np.isclose(a.log_ps, b.log_ps, rtol=1e-12)
    # 300 flipped qubits at p = 1e-3: every term is far below the smallest double without rescaling
    tiny = np.ones(code.n, dtype=np.uint8)
    post = MLDecoder(code, 1e-3, backend='c', dtype='float64').posterior(tiny)
    assert np.isfinite(post.log_ps) and np.isclose(post.q.sum(), 1)


@pytest.mark.skipif(not have_c_kernel(), reason='C kernel not built')
@pytest.mark.parametrize('A, B, size, direction', [
    ('x3+y+y2', 'y3+x+x2', (4, 3), 'y'),        # cuts of 12 bits or more: the fused path of the C kernel,
    ('x3+y+y2', 'y3+x+x2', (3, 4), 'x'),        # with drops at low and at high positions
    ('1+y+x4', 'x+x2+x3y', (2, 3), 'x'),
])
def test_fused_c_kernel_equals_numpy(A, B, size, direction):
    code = BBCode(A, B, *size)
    c, n = (MLDecoder(code, 0.07, backend=b, direction=direction, dtype='float64') for b in ('c', 'numpy'))
    assert c.engine.nwin >= 12
    e = (np.random.default_rng(11).random(code.n) < 0.07).astype(np.uint8)
    pc, pn = c.posterior(e), n.posterior(e)
    assert np.allclose(pc.q, pn.q, rtol=1e-10, atol=1e-300) and np.isclose(pc.log_ps, pn.log_ps, rtol=1e-12)
    assert np.array_equal(c.class_min_weights(e), n.class_min_weights(e))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('name, size, direction', [
    ('gross', (6, 3), 'x'), ('gross', (12, 3), 'x'), ('colour', (6, 6), 'y'), ('q30', (5, 3), 'x'),
    ('toric', (4, 4), 'x'), ('l7m3', (7, 3), 'x'), ('colour', (4, 5), 'x'), ('colour', (3, 6), 'x'),
])
def test_algorithm_1_against_the_full_posterior(name, size, direction, backend):
    """Marginal weights = Tr M_{chi=0}, the stopping rule and the chain-rule entropy (Algorithm 1)."""
    code = BBCode.named(name, *size)
    dec = MLDecoder(code, 0.1, backend=backend, direction=direction, dtype='float64')
    assert dec.has_trivial_sector
    for i in range(6):
        e = (np.random.default_rng(i).random(code.n) < 0.1).astype(np.uint8)
        full = dec.posterior(e)
        got = dec.adaptive(e, entropy=True, rng=np.random.default_rng(i))
        by_chain = [full.q[h2 ^ dec._twist_classes] for h2 in dec._chains]
        # the trace of the trivial sector is the marginal weight: Eq. (17) summed over h_1
        assert np.allclose(got.marginal, [c.sum() for c in by_chain], rtol=1e-9, atol=1e-14)
        # the decision and max_h q are exact although not all chains were run
        assert np.isclose(got.max_q, full.q.max(), rtol=1e-9) and np.isclose(full.q[got.best], full.q.max(), rtol=1e-9)
        assert np.isclose(got.log_ps, full.log_ps, rtol=1e-10) and got.full_chains <= dec.n_chains
        for h2, joint in got.chains.items():
            assert np.allclose(joint, full.q[h2 ^ dec._twist_classes], rtol=1e-8, atol=1e-14)
        assert got.q(got.best) == pytest.approx(got.max_q)
        assert got.tied == [h for h in range(2 ** code.k) if full.q[h] >= full.q.max() * (1 - 1e-9)]
        # averaged over the sample h_2* the chain-rule estimate is the posterior entropy
        ent = lambda x: float(-(x[x > 0] * np.log2(x[x > 0])).sum())  # noqa: E731
        mean = ent(got.marginal) + sum(m * ent(c / m) for m, c in zip(got.marginal, by_chain) if m > 0)
        assert np.isclose(mean, full.entropy, rtol=1e-8, atol=1e-10)


def test_trivial_sector_trace_is_the_sum_of_the_twisted_traces():
    from bbpeps import TransferEngine
    code = BBCode.named('colour', 6, 6)
    for backend in BACKENDS[:1] + (['c'] if have_c_kernel() else []):
        eng = TransferEngine(code, backend=backend)
        flips = [0]
        for kappa in eng.string_flips():
            flips += [a ^ kappa for a in flips]
        r = (np.random.default_rng(1).random(code.n) < 0.1).astype(np.int64)
        t = np.full(code.n, 1 / 9)
        vals, a = eng.run(r, t, eng.representatives(), flips)
        tr, b = eng.trivial_sector_trace(r, t)
        assert eng.sector_program.bits == eng.nwin - 2 and len(flips) == 4
        assert np.isclose(vals.sum() * np.exp(a), tr * np.exp(b), rtol=1e-11)


@pytest.mark.parametrize('name, size', [('toric', (4, 4)), ('colour', (6, 6)), ('q30', (5, 3)), ('gross', (6, 3)),
                                          ('l7m3', (7, 3)), ('colour', (4, 5))])
def test_in_place_form_equals_the_plain_program(name, size):
    """The program on a vector of fixed length, one bit updated in place per step (the form that
    the C and GPU kernels execute), against the plain program, for the chain and the trivial sector."""
    from bbpeps import TransferEngine
    code = BBCode.named(name, *size)
    plain, in_place = TransferEngine(code, backend='numpy'), TransferEngine(code, backend='numpy', in_place=True)
    rng = np.random.default_rng(5)
    r, t = (rng.random(code.n) < 0.1).astype(np.int64), rng.uniform(0.05, 0.3, code.n)
    flips = [0]
    for kappa in plain.string_flips():
        flips += [a ^ kappa for a in flips]
    reps = plain.representatives()
    (va, sa), (vb, sb) = plain.run(r, t, reps, flips), in_place.run(r, t, reps, flips)
    assert np.allclose(va * np.exp(sa), vb * np.exp(sb), rtol=1e-11)
    (ta, sa), (tb, sb) = plain.trivial_sector_trace(r, t), in_place.trivial_sector_trace(r, t)
    assert np.isclose(ta * np.exp(sa), tb * np.exp(sb), rtol=1e-11)
    assert np.array_equal(plain.run(r, None, reps, flips, minplus=True)[0],
                          in_place.run(r, None, reps, flips, minplus=True)[0])
    assert plain.program.slots <= plain.nwin + 1 < plain.program.peak + 1     # at most one bit more than the cut


@pytest.mark.parametrize('name, size', [('toric', (4, 4)), ('colour', (6, 6)), ('q30', (5, 3)), ('gross', (6, 3)),
                                          ('l7m3', (7, 3)), ('colour', (4, 5))])
@pytest.mark.parametrize('flip', [False, True])
def test_recut_gives_the_same_class_weights(name, size, flip):
    """The sweep with early sums (a combination of selectors is summed out as soon as no remaining
    qubit reads it; the chain starts where the state index is shortest) against the cut between two
    columns: the weights of all classes of a chain, and the trace of the trivial sector."""
    from bbpeps import TransferEngine
    code = BBCode.named(name, *size)
    if flip:
        code = code.flip_x()[0]
    rng = np.random.default_rng(5)
    r, t = (rng.random(code.n) < 0.1).astype(np.int64), rng.uniform(0.05, 0.3, code.n)

    def weights(eng):
        flips, classes = [0], [0]
        for kappa in eng.string_flips():
            c = code.class_of(eng.string_logical(kappa))
            flips, classes = flips + [a ^ kappa for a in flips], classes + [a ^ c for a in classes]
        vals, scale = eng.run(r, t, eng.representatives(), flips)
        out = {}
        for c, v in zip(classes, vals * np.exp(scale) * 2.0 ** len(eng.string_flips())):
            out[c] = out.get(c, 0.0) + v
        return out

    plain, new = TransferEngine(code, backend='numpy'), TransferEngine(code, backend='numpy', recut=True)
    assert new.recut and new.nwin <= plain.nwin and new.program.slots <= plain.program.slots
    a, b = weights(plain), weights(new)
    assert set(a) == set(b) and all(np.isclose(a[c], b[c], rtol=1e-10) for c in a)
    if plain.sector_program is not None:
        (ta, sa), (tb, sb) = plain.trivial_sector_trace(r, t), new.trivial_sector_trace(r, t)
        assert np.isclose(ta * np.exp(sa), tb * np.exp(sb), rtol=1e-10)


def test_recut_shortens_the_gross_cut():
    """Recut: for the gross code the cut can be moved so that one bit less is stored."""
    dec = MLDecoder(BBCode.named('gross', 12, 6), 0.1, backend='numpy')
    assert dec.direction == '-x' and dec.engine.nwin == 17 and len(dec._reps) == 2048 == dec.engine.start_vectors
    assert dec.engine.sector_program.bits == 11
    plain = MLDecoder(BBCode.named('gross', 12, 6), 0.1, backend='numpy', recut=False)
    assert plain.direction == 'x' and plain.engine.nwin == 18 and len(plain._reps) == 4096


@pytest.mark.parametrize('name, size', [('gross', (4, 3)), ('q30', (5, 3)), ('colour', (6, 6))])
def test_all_directions_and_recut_agree(name, size):
    code = BBCode.named(name, *size)
    from bbpeps.decoding import draw_error
    e = draw_error(code, 0.1, 3, 0)
    ref = MLDecoder(code, 0.1, dtype='float64', direction='x', recut=False).posterior(e)
    for direction in ('x', '-x', 'y', '-y', 'auto'):
        for recut in (False, True):
            got = MLDecoder(code, 0.1, dtype='float64', direction=direction, recut=recut).posterior(e)
            assert np.allclose(got.q, ref.q, rtol=1e-9, atol=1e-13) and np.isclose(got.log_ps, ref.log_ps)


@pytest.mark.parametrize('name, size, flip', [('gross', (5, 3), False), ('gross', (5, 3), True), ('gross', (7, 3), True),
                                                ('colour', (4, 6), False), ('colour', (5, 3), False)])
def test_open_code_symmetries_give_the_same_traces(name, size, flip):
    """Relations that do not close around the torus still leave the chain invariant when both of its
    ends are flipped, so one start vector per orbit of all of them is enough (TransferEngine.traces);
    against the sum over one start vector per orbit of the closed strings, and for the trivial sector."""
    from bbpeps import TransferEngine
    code = BBCode.named(name, *size)
    if flip:
        code = code.flip_x()[0]
    eng = TransferEngine(code, backend='numpy', recut=True)
    assert eng.recut and len(eng._orbit[1]) > 1 and len(eng._sector_orbit[0]) < 1 << eng.sector_program.bits
    rng = np.random.default_rng(3)
    r, t = (rng.random((2, code.n)) < 0.15).astype(np.int64), rng.uniform(0.05, 0.3, code.n)
    flips = [0]
    for kappa in eng.string_flips():
        flips += [a ^ kappa for a in flips]
    (va, sa), (vb, sb) = eng.run(r, t, eng.representatives(), flips), eng.traces(r, t, flips)
    assert np.allclose(va * np.exp(sa)[:, None], vb * np.exp(sb)[:, None], rtol=1e-10)
    tr, st = eng.trivial_sector_trace(r, t)
    assert np.allclose(tr * np.exp(st), (va * np.exp(sa)[:, None]).sum(axis=1), rtol=1e-10)
    assert np.array_equal(eng.run(r, None, eng.representatives(), flips, minplus=True)[0],
                          eng.traces(r, None, flips, minplus=True)[0])
    # and the decoder: ln P(s) against the sum over all stabilizers
    e = (rng.random(code.n) < 0.1).astype(np.uint8)
    assert np.isclose(MLDecoder(code, 0.1, backend='numpy').posterior(e).log_ps, brute_force_posterior(code, e, 0.1).log_ps)


# Tori shorter than a check along the sweep (Lx < w_x): a selector is on the cut more than once, and
# the string of a code symmetry flips it once for every period between it and the columns it is read from
SHORT = [([(0, 0), (2, 0)], [(0, 0), (0, 1)], (1, 3)),
         ([(2, 0), (-1, 0), (1, -1), (-2, -1)], [(0, 1), (0, -1)], (2, 2)),
         ([(1, 0), (2, -1), (-1, 1), (-2, -1)], [(0, 0), (-1, 0), (1, -1), (0, -1)], (3, 2)),
         ([(-2, 1), (1, 1)], [(2, 1), (0, -1)], (3, 1))]


@pytest.mark.parametrize('f, g, size', SHORT)
@pytest.mark.parametrize('backend', BACKENDS)
def test_tori_shorter_than_a_check(f, g, size, backend):
    code = BBCode(f, g, *size)
    assert code.k > 0 and code.Lx < code.extents()[0]
    rng = np.random.default_rng(4)
    for direction in ('x', '-x'):
        dec = MLDecoder(code, 0.1, direction=direction, backend=backend, dtype='float64')
        assert not dec.engine.recut and dec.n_chains * dec.classes_per_chain == 2 ** code.k
        for _ in range(3):
            e = (rng.random(code.n) < 0.2).astype(np.uint8)
            got, want = dec.posterior(e), brute_force_posterior(code, e, 0.1)
            assert np.allclose(got.q, want.q, rtol=1e-9, atol=1e-13) and np.isclose(got.log_ps, want.log_ps)
            if dec.has_trivial_sector:
                ad = dec.adaptive(e)
                assert np.isclose(ad.max_q, want.q.max()) and np.isclose(ad.log_ps, want.log_ps)
                assert np.isclose(want.q[ad.best], want.q.max())
        assert x_distance(code, direction=direction, backend=backend) == brute_distance(code)


@pytest.mark.parametrize('f, g, size, direction', [('1+x', '1+y', (1, 1), 'x'), ('1+x', '1+y', (2, 1), 'x'),
                                                   ('x+x2y', 'y+x2y', (2, 4), 'y')])
@pytest.mark.parametrize('backend', BACKENDS)
def test_trivial_sector_without_stored_selectors(f, g, size, direction, backend):
    """Every bit of the cut is paired with a string: the block of the trivial sector has one state."""
    code = BBCode(f, g, *size)
    dec = MLDecoder(code, 0.1, direction=direction, backend=backend, dtype='float64', recut=False)
    assert dec.has_trivial_sector and dec.engine.nwin == dec._nstrings
    e = np.zeros(code.n, dtype=np.uint8)
    e[0] = 1
    full, ad = dec.posterior(e), dec.adaptive(e)
    assert np.isclose(ad.max_q, full.q.max()) and np.isclose(ad.log_ps, full.log_ps)
    assert np.allclose(ad.marginal, [full.q[h2 ^ dec._twist_classes].sum() for h2 in dec._chains])


def test_decode_uses_algorithm_1_for_many_chains():
    code = BBCode.named('gross', 6, 3)
    dec = MLDecoder(code, 0.05, dtype='float64')
    assert dec.has_trivial_sector and dec.n_chains > 4
    rng = np.random.default_rng(6)
    for _ in range(4):
        e = code.to_mask((rng.random(code.n) < 0.05).astype(np.uint8))
        fix = dec.decode(code.syndrome(e))
        assert code.syndrome(fix) == code.syndrome(e)
        q = dec.posterior(e).q                       # relative to e: the class of the correction
        assert np.isclose(q[code.class_of(fix ^ e)], q.max())


@pytest.mark.skipif(not have_c_kernel(), reason='C kernel not built')
def test_c_kernel_checks_its_indices_and_complex_weights_warn():
    from bbpeps.decoding import TransferEngine
    code = BBCode.named('colour', 3, 3)
    eng = TransferEngine(code, backend='c')
    r, t = np.zeros(code.n, dtype=np.uint8), np.full(code.n, 0.1)
    with pytest.raises(ValueError, match='outside the vector'):
        eng.run(r, t, nus=[1 << eng.program.slots])
    with pytest.warns(UserWarning, match='complex weights'):
        dec = MLDecoder(code, weights=(0.9, -0.3j), backend='c', dtype='complex128')
    assert not dec.engine.use_c
