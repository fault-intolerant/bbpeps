import numpy as np
import pytest

from bbpeps import BBCode, PEPSTensor, gf2
from bbpeps.anyons import AnyonModule
from bbpeps.peps import bond_bounds, extents, strip_entropy
from bbpeps.anyons import virtual_symmetry, local_symmetry_dim, preserves_parities, pull_through, string_logical

GROSS = ('x3+y+y2', 'y3+x+x2')
COLOUR = ('1+x+xy', '1+y+xy')
Q30 = ('xy+x2y', '1+y+x2y2')


def test_gross_module():
    m = AnyonModule(*GROSS)
    assert m.dim == 8
    assert set(m.basis) == {(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (1, 2)}
    assert m.order('x') == m.order('y') == 12 and m.preserving_lattice() == ((12, 0), (0, 12))
    # experimental (not in the paper): dim Fix = 0, 0, 4, 0, 6, 8 for translations by l = 1, 2, 3, 4, 6, 12
    assert [len(m.fixed_labels(l, 0)) for l in (1, 2, 3, 4, 6, 12)] == [0, 0, 4, 0, 6, 8]
    assert m.twist_dimension((1, 0)) == m.twist_dimension((0, 1)) == 256
    assert m.fractionalization_trivial


def test_colour_and_q30_modules():
    c = AnyonModule(*COLOUR)
    assert c.dim == 2 and c.return_period('x') == c.return_period('y') == 3
    assert np.array_equal(c.label_shift('x'), c.label_shift('y')) and c.order('y') == 3
    q = AnyonModule(*Q30)
    assert q.dim == 2 and q.order('x') == 1 and q.order('y') == 3
    assert q.twist_dimension((1, 0)) == 1 and q.twist_dimension((0, 1)) == 4
    assert AnyonModule('1+x', '1+y').dim == 1


def test_common_factor_is_rejected():
    with pytest.raises(ValueError):
        AnyonModule('1+x', '1+x2')          # common factor 1 + x


@pytest.mark.parametrize('f, g', [GROSS, COLOUR, Q30, ('1+x', '1+y'), ('x3y+x2+1', 'x3y2+x2+1'),
                                  ('1+x+x^-1y3', '1+y+x3y^-1'), ('x2+y', '1+x+xy2')])
def test_periodic_code_symmetries_span_ker_hx_dagger(f, g):
    m = AnyonModule(f, g)
    for size in [(3, 3), (6, 6), (12, 6), (7, 3), (5, 3), (4, 6), (9, 6)]:
        code = BBCode(f, g, *size)
        labels = m.periodic_labels(*size)
        assert m.k(*size) == code.k
        rel = [m.torus_code_symmetry(label, *size) for label in labels]
        span = gf2.Span(code.code_symmetries)
        assert gf2.rank(rel) == len(code.code_symmetries) and all(f in span for f in rel)


def test_translation_of_labels():
    m = AnyonModule(*GROSS)
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, m.dim)
    f = m.code_symmetry(label, range(-3, 6), range(-3, 6))
    for axis, d in (('x', (1, 0)), ('y', (0, 1))):
        shifted = (m.label_shift(axis) @ label) % 2      # the code symmetry moved by d: lambda'_w = lambda_{w-d}
        g = m.code_symmetry(shifted, range(-3 + d[0], 5 + d[0]), range(-3 + d[1], 5 + d[1]))
        assert np.array_equal(g, f[:8, :8])


@pytest.mark.parametrize('polys, r', [(GROSS, 5), (Q30, 3), (COLOUR, 2)])
def test_tensor_symmetries(polys, r):
    tensor, m = PEPSTensor(*polys), AnyonModule(*polys)
    assert local_symmetry_dim(tensor) == r
    dense = tensor.dense()
    for j in range(m.dim):
        label = np.eye(m.dim, dtype=np.uint8)[j]
        for cell in [(0, 0), (1, 0), (2, 5), (-3, 1)]:
            sym = virtual_symmetry(tensor, m, label, cell)
            assert preserves_parities(tensor, sym['bits']) and pull_through(tensor, sym, dense)
        # the X's of neighbouring tensors cancel on every bond
        here = virtual_symmetry(tensor, m, label, (0, 0))
        assert here['R'] == virtual_symmetry(tensor, m, label, (1, 0))['L']
        assert here['U'] == virtual_symmetry(tensor, m, label, (0, 1))['D']
    # a flip that does not preserve the parities is not a symmetry
    bad = {'L': (1,) + (0,) * (tensor.n_x - 1), 'R': (0,) * tensor.n_x, 'D': (0,) * tensor.n_y, 'U': (0,) * tensor.n_y}
    assert not pull_through(tensor, bad, dense)


def test_basis_code_symmetry_flips_the_monomials_that_contain_it():
    tensor, m = PEPSTensor(*GROSS), AnyonModule(*GROSS)
    j = m.basis.index((1, 1))
    sym = virtual_symmetry(tensor, m, np.eye(8, dtype=np.uint8)[j])
    # the bit alpha_t of the tensor at the origin copies c_{-t}: it flips if [tau_{-t}] contains [tau_{u_j}]
    assert all(sym['bits'][t] == m.coords(-t[0], -t[1])[j] for t in tensor.vertices)
    # fbar = x^-3 + y^-1 + y^-2 vanishes in the anyon module, and so does every monomial multiple of it
    for w in [(0, 0), (2, -1), (-4, 5)]:
        s = m.coords(w[0] - 3, w[1]) ^ m.coords(w[0], w[1] - 1) ^ m.coords(w[0], w[1] - 2)
        assert not s.any()


def test_colour_code_symmetries_are_those_of_fig_colorsym():
    tensor, m = PEPSTensor(*COLOUR), AnyonModule(*COLOUR)
    assert m.basis == ((0, 0), (1, 0))                  # [1] and [x], Sec. III B
    # the class of a single check depends only on w_x + w_y modulo 3
    assert all(np.array_equal(m.coords(wx, wy), m.coords((wx + wy) % 3, 0)) for wx in range(-4, 4) for wy in range(-4, 4))
    one, x = (virtual_symmetry(tensor, m, e) for e in np.eye(2, dtype=np.uint8))
    # Fig. 5(b): lambda^(0,0) flips l, r, u_1, u_2, d_1;  lambda^(1,0) flips l, u_2, d_1, d_2
    assert (one['L'], one['R'], one['U'], one['D']) == ((1,), (1,), (1, 1), (1, 0))
    assert (x['L'], x['R'], x['U'], x['D']) == ((1,), (0,), (0, 1), (1, 1))


@pytest.mark.parametrize('name, size', [('gross', (12, 6)), ('gross', (6, 6)), ('colour', (6, 6)), ('q30', (5, 3))])
def test_strings_give_half_of_the_logical_operators(name, size):
    code = BBCode.named(name, *size)
    m = AnyonModule(code.f, code.g)
    ops = [string_logical(code, m, label) for label in m.periodic_labels(*size)]
    assert all(code.syndrome(l) == 0 for l in ops)
    assert gf2.rank([code.class_of(l) for l in ops]) == code.k // 2


def test_string_needs_a_closed_code_symmetry():
    code = BBCode.named('colour', 6, 4)
    m = AnyonModule(code.f, code.g)
    with pytest.raises(ValueError):
        string_logical(code, m, [1, 0])


def test_bounds():
    assert extents(*GROSS) == (3, 3) and extents(*COLOUR) == (1, 1)
    g = bond_bounds(*GROSS)
    assert g['entanglement'] == (8, 8) and (8, 8) in g['trees']
    c = bond_bounds(*COLOUR)
    # colour code: entanglement allows 2 x 2; experimental translation bound: D_x >= 4 if D_y = 2 and vice versa
    assert c['entanglement'] == (2, 2) and c['return_period'] == (3, 3) and c['condition'] == (True, True)
    assert c['translation'] == (4, 4) and set(c['trees']) == {(2, 4), (4, 2)}
    t = bond_bounds('1+x', '1+y')
    assert t['translation'] == (2, 2) and t['trees'] == [(2, 2)]
    # the polynomials of the gross code: S = 6 Ly - (number of code symmetries on the torus)
    for Ly, k1 in ((3, 4), (6, 6)):
        assert strip_entropy(BBCode.named('gross', 12, Ly)) == 6 * Ly - k1
