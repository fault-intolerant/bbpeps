"""General translation-invariant CSS codes: the Steiner forest and its tensor in any dimension (Sec. III D)."""
import numpy as np
import pytest

from bbpeps import BBCode, PEPSTensor
from bbpeps.core.css import CSSCode, parse_laurent
from bbpeps.peps.forest import ForestTensor, entanglement_bound, search_placements, selector_sum
from bbpeps.peps.steiner import pareto_trees

GROSS = ('x3+y+y2', 'y3+x+x2')
COLOR = ('1+x+xy', '1+y+xy')


def test_parse_laurent():
    assert parse_laurent('x^-1 y3 + z', 3) == {(-1, 3, 0), (0, 0, 1)}
    assert parse_laurent('1+x+x', 2) == {(0, 0)}
    assert parse_laurent('0', 3) == frozenset()
    with pytest.raises(ValueError):
        parse_laurent('z', 2)


@pytest.mark.parametrize('f, g, size', [(*GROSS, (12, 6)), (*COLOR, (6, 6)), ('xy+x2y', '1+y+x2y2', (5, 3))])
def test_bb_codes_are_css_codes(f, g, size):
    css, bb = CSSCode.from_bb(f, g), BBCode(f, g, *size)
    assert sorted(css.x_checks(size)) == sorted(bb.hx) and sorted(css.z_checks(size)) == sorted(bb.hz)
    assert css.k(size) == bb.k and len(css.code_symmetries(size)) == len(bb.code_symmetries)


@pytest.mark.parametrize('name, tori, k', [
    ('color488', [(4, 4), (6, 6), (4, 6)], 4),
    ('toric3d_1', [(2, 2, 2), (3, 3, 3), (2, 3, 4)], 3),
    ('toric3d_2', [(2, 2, 2), (3, 3, 3), (2, 3, 4)], 3),
])
def test_codes_of_app_a(name, tori, k):
    code = CSSCode.named(name)
    for L in tori:
        assert code.commute(L) and code.k(L) == k


def test_exact_pareto_fronts():
    pts = lambda f, g: set(parse_laurent(f, 2)) | set(parse_laurent(g, 2))  # noqa: E731
    assert [t.counts for t in pareto_trees(pts(*COLOR))] == [(1, 2), (2, 1)]
    assert [t.counts for t in pareto_trees(pts(*GROSS))] == [(3, 3)]
    # the gross polynomials with the b qubits in other cells: no tree shorter than 4 + 4
    assert [t.counts for t in pareto_trees(pts('1+x+x^-1y3', '1+y+x3y^-1'))] == [(4, 4)]
    # a front with a point that no weighted length singles out: (6, 3) lies on the segment between
    # (4, 4) and (8, 2), so the old search with a few weights could not return it
    trees = pareto_trees({(0, 2), (0, 4), (2, 4), (4, 2), (4, 3)})
    assert [t.counts for t in trees] == [(4, 4), (6, 3), (8, 2)] and all(t.is_tree() for t in trees)
    # three dimensions: the star of TC_1^(3)
    assert [t.counts for t in pareto_trees({(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)})] == [(1, 1, 1)]


@pytest.mark.parametrize('f, g', [GROSS, COLOR, ('1+x', '1+y'), ('xy+x2y', '1+y+x2y2'), ('x3y+x2+1', 'x3y2+x2+1')])
def test_forest_of_a_bb_code_is_the_bb_tensor(f, g):
    T, P = ForestTensor(CSSCode.from_bb(f, g)), PEPSTensor(f, g)
    assert T.bond_dims == (P.D_x, P.D_y)
    assert np.array_equal(T.dense(), P.dense())
    assert all(T.leg(n) == tuple((0, t) for t in P.legs[n]) for n in 'LRDU')


@pytest.mark.parametrize('name, dims, tori', [
    ('color488', (2, 4), [(2, 2), (3, 3), (4, 5), (6, 6)]),
    ('toric3d_1', (2, 2, 2), [(1, 2, 2), (2, 2, 2), (3, 3, 3), (2, 3, 4)]),
    ('toric3d_2', (4, 4, 4), [(2, 2, 2), (3, 3, 3), (2, 3, 4)]),
])
def test_forest_tensors_of_app_a(name, dims, tori):
    T = ForestTensor.named(name)
    assert T.bond_dims == dims
    assert all(T.contract_gf2(L) for L in tori)


def test_color488_tensor_is_that_of_app_a():
    """The octagon has the tree of the color code and the legs of Eq. (7); the bit beta of
    the square lies on no leg."""
    T = ForestTensor.named('color488')
    P = PEPSTensor(*COLOR)
    assert all(T.leg(n) == tuple((0, t) for t in P.legs[n]) for n in 'LRDU')
    beta = (1, (0, 0))
    assert beta in T.bits and not any(beta in leg for leg in T.legs.values())
    assert all(beta in T.reads(a) for a in range(4))


@pytest.mark.parametrize('name, L', [('color488', (2, 2)), ('color488', (1, 3)), ('toric3d_1', (2, 2, 2)),
                                     ('toric3d_2', (1, 2, 2))])
def test_forest_overlap_is_selector_sum(name, L):
    T = ForestTensor.named(name)
    caps = np.random.default_rng(3).random((T.code.n(L), 2))
    assert T.overlap(L, caps) == pytest.approx(selector_sum(T.code, L, caps), rel=1e-12)


def test_search_finds_the_cells_of_the_paper():
    alt = CSSCode.from_bb('1+x+x^-1y3', '1+y+x3y^-1')     # f' = x^-1 g, g' = y^-1 f: b qubits in other cells
    best = search_placements(alt, radius=1)[0]
    assert best['counts'] == (3, 3) and best['shifts'] == ((0, 0), (-1, 1))
    # the entanglement on the 12 x 12 torus: no PEPS with these cells has D < 16, while the cells of
    # Eq. (4) allow D = 8, which the tree reaches
    assert entanglement_bound(alt, (12, 12)) == (4, 4)
    assert entanglement_bound(CSSCode.named('gross'), (12, 12)) == (3, 3)
    # with the qubits of Eq. (4) the tree is already the best one within these shifts
    assert search_placements(CSSCode.named('gross'), radius=1)[0]['shifts'] == ((0, 0), (0, 0))


def test_search_with_relabelled_lattices():
    res = search_placements(CSSCode.named('color'), radius=1, lattice=1, torus=(6, 6))
    assert sum(res[0]['counts']) == 3 and all(sum(r['counts']) >= 3 for r in res)
    assert all(all(b <= c for b, c in zip(r['bound'], r['counts'])) for r in res)


# ---------------------------------------------------------------- the decoder for general two-dimensional codes

from bbpeps import MLDecoder, brute_force_posterior, distance  # noqa: E402
from bbpeps.core.code import TorusCode  # noqa: E402


@pytest.mark.parametrize('name, size', [('color488', (3, 3)), ('color488', (4, 2)), ('color488', (2, 4)),
                                        ('toric', (3, 4))])
@pytest.mark.parametrize('direction, recut', [('x', True), ('-x', True), ('y', True), ('auto', True), ('auto', False)])
def test_general_decoder_against_brute_force(name, size, direction, recut):
    code = TorusCode.named(name, *size)
    dec = MLDecoder(code, 0.08, backend='numpy', dtype='float64', direction=direction, recut=recut)
    rng = np.random.default_rng(sum(size))
    for _ in range(2):
        e = (rng.random(code.n) < 0.15).astype(np.uint8)
        a, b = dec.posterior(e), brute_force_posterior(code, e, 0.08)
        assert np.allclose(a.q, b.q, atol=1e-12) and a.log_ps == pytest.approx(b.log_ps, abs=1e-10)


def test_general_decoder_kernels_algorithm_1_and_z_errors():
    code = TorusCode.named('color488', 4, 2)
    ref = MLDecoder(code, 0.09, backend='numpy', dtype='float64')
    rng = np.random.default_rng(5)
    errors = [(rng.random(code.n) < 0.15).astype(np.uint8) for _ in range(3)]
    for kw, tol in ((dict(backend='c', dtype='float64'), 1e-12), (dict(backend='c', dtype='float32'), 1e-6)):
        if kw['backend'] == 'c' and not __import__('bbpeps').have_c_kernel():
            continue
        dec = MLDecoder(code, 0.09, **kw)
        assert all(np.allclose(dec.posterior(e).q, ref.posterior(e).q, atol=tol) for e in errors)
    for e in errors:
        a, full = ref.adaptive(e, entropy=True, rng=np.random.default_rng(0)), ref.posterior(e)
        assert full.q[a.best] == pytest.approx(full.q.max(), abs=1e-12) and a.max_q == pytest.approx(full.q.max(), abs=1e-12)
    z = MLDecoder.for_z_errors(code, 0.09, backend='numpy', dtype='float64')
    assert np.allclose(z.posterior(errors[0]).q, brute_force_posterior(code.dual(), errors[0], 0.09).q, atol=1e-12)


def test_color488_distance_and_cut():
    for L in (4, 6):
        code = TorusCode.named('color488', L, L)
        assert code.k == 4 and distance(code) == 2 * L
    # the square selectors are summed out at once: the cut holds one octagon selector per row
    assert MLDecoder(TorusCode.named('color488', 8, 8), 0.1).engine.nwin == 8


def test_torus_code_needs_two_dimensions_and_hz():
    with pytest.raises(ValueError):
        TorusCode(CSSCode.named('toric3d_1'), 3, 3)
    with pytest.raises(ValueError):
        TorusCode(CSSCode([['1+x'], ['1+y']]), 3, 3)
