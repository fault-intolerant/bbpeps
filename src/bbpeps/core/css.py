"""Translation-invariant CSS codes given by a polynomial matrix (Sec. III D, "Beyond BB codes").

A code has q qubits and s X checks per cell of the D-dimensional hypercubic lattice and is fixed by the
q x s matrix H_X^dagger of Laurent polynomials in D variables x, y, z, ...: one row per qubit of a cell,
one column per X check.  As for BB codes (Eq. (2)) the cell v is the monomial tau_v, and the X
check c at the cell u acts on the qubit a of the cell u + t for every monomial t of the entry (a, c),
so that a qubit reads the parity of the selectors at the supports of the entries in its row.  The Z
checks are given, if at all, by the r x q matrix H_Z: the Z check b at the cell v returns the parity
of the qubits a at v - t for the monomials t of the entry (b, a).  A BB code is H_X^dagger = (f, g)^T
and H_Z = (g f).

On the torus L = (L_1, ..., L_D) the cell v has the index ((v_1 L_2 + v_2) L_3 + v_3) ..., the qubit a
of the cell v the index a N + (index of v) with N the number of cells, and the selector of the check c
at v the index c N + (index of v).  Checks and qubit sets are Python ints (bit q = qubit q).
"""
from __future__ import annotations

import itertools
import re
from functools import reduce

from . import gf2

VARIABLES = 'xyzw'

NAMED_CODES = {                            # BB codes, name: (f, g)
    'toric': ('1+x', '1+y'),                 # the toric code (Sec. II)
    'color': ('1+x+xy', '1+y+xy'),           # the color code on the honeycomb lattice, Eq. (3)
    'colour': ('1+x+xy', '1+y+xy'),          # the same; the name used by the data files
    'gross': ('x3+y+y2', 'y3+x+x2'),         # Eq. (4): [[72,12,6]], [[108,8,10]], [[144,12,12]] on 6, 9, 12 x 6
    'q30': ('xy+x2y', '1+y+x2y2'),           # [[30,4,5]] on the 5 x 3 torus
    'l7m3': ('x3y+x2+1', 'x3y2+x2+1'),       # [[42,6,6]] on the 7 x 3 torus
}
_TOKEN = re.compile(r'([xyzw])\^?\{?(-?\d+)?\}?')


def parse_laurent(p, dim):
    """'x+xy', 'x^-1 y3 + z', '0', or an iterable of exponent tuples -> frozenset of exponent tuples."""
    if isinstance(p, (set, frozenset, list, tuple)):
        out = set()
        for t in p:
            t = tuple(int(c) for c in t)
            if len(t) != dim:
                raise ValueError(f'exponent {t} is not of dimension {dim}')
            out ^= {t}
        return frozenset(out)
    out = set()
    for term in str(p).replace(' ', '').replace('*', '').split('+'):
        if term in ('', '0'):
            continue
        e, pos = [0] * dim, 0
        if term != '1':
            for m in _TOKEN.finditer(term):
                if m.start() != pos:
                    break
                axis = VARIABLES.index(m.group(1))
                if axis >= dim:
                    raise ValueError(f'variable {m.group(1)} in {term!r} needs dimension > {dim}')
                e[axis] += int(m.group(2)) if m.group(2) else 1
                pos = m.end()
            if pos != len(term):
                raise ValueError(f'cannot parse monomial {term!r}')
        out ^= {tuple(e)}
    return frozenset(out)


def laurent_str(P):
    if not P:
        return '0'

    def mono(t):
        s = ''.join(f'{VARIABLES[i]}{"" if e == 1 else f"^{e}" if e < 0 or e > 9 else e}' for i, e in enumerate(t) if e)
        return s or '1'
    return ' + '.join(mono(t) for t in sorted(P))


def _dim_of(entries):
    used = 0
    for p in entries:
        if isinstance(p, str):
            used = max([used] + [VARIABLES.index(ch) + 1 for ch in p if ch in VARIABLES])
        else:
            used = max([used] + [len(t) for t in p])
    return max(used, 2)


def _shift(P, d):
    return frozenset(tuple(a + b for a, b in zip(t, d)) for t in P)


def _bar(P):
    return frozenset(tuple(-a for a in t) for t in P)


class CSSCode:
    """The translation-invariant CSS code of the polynomial matrix H_X^dagger (and optionally H_Z)."""

    def __init__(self, hx_dagger, hz=None, name=None, dim=None):
        rows = [list(r) for r in hx_dagger]
        flat = [p for r in rows for p in r] + ([p for r in hz for p in r] if hz is not None else [])
        self.dim = dim or _dim_of(flat)
        self.HXd = tuple(tuple(parse_laurent(p, self.dim) for p in r) for r in rows)
        self.q, self.s = len(self.HXd), len(self.HXd[0])
        if any(len(r) != self.s for r in self.HXd):
            raise ValueError('H_X^dagger must have the same number of entries in every row')
        self.HZ = None if hz is None else tuple(tuple(parse_laurent(p, self.dim) for p in r) for r in hz)
        if self.HZ is not None and any(len(r) != self.q for r in self.HZ):
            raise ValueError('H_Z must have one entry per qubit of a cell in every row')
        self.r = 0 if self.HZ is None else len(self.HZ)
        self.name = name

    def __repr__(self):
        cols = '; '.join(', '.join(laurent_str(p) for p in r) for r in self.HXd)
        return f'CSSCode({self.name or "CSS"}: D = {self.dim}, q = {self.q}, s = {self.s}, H_X^dagger = [{cols}])'

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_bb(cls, f, g, name=None):
        """The BB code of f and g: H_X^dagger = (f, g)^T, H_Z = (g f)."""
        return cls([[f], [g]], [[g, f]], name=name)

    @classmethod
    def named(cls, name):
        return NAMED_CSS_CODES[name]()

    def dual(self, name=None):
        """The code with X and Z exchanged (needs H_Z): its X check b acts on the qubits of the old Z check b."""
        if self.HZ is None:
            raise ValueError('the dual needs H_Z')
        hxd = [[_bar(self.HZ[b][a]) for b in range(self.r)] for a in range(self.q)]
        hz = [[_bar(self.HXd[a][c]) for a in range(self.q)] for c in range(self.s)]
        return CSSCode(hxd, hz, name=name or f'{self.name or "CSS"}-dual', dim=self.dim)

    def shifted(self, shifts, name=None):
        """The same code with the qubit a of every cell moved by shifts[a] cells: another choice of the
        qubits that share a cell.  The state and the code are unchanged; the PEPS changes."""
        hxd = [[_shift(p, shifts[a]) for p in row] for a, row in enumerate(self.HXd)]
        hz = None if self.HZ is None else [[_shift(p, tuple(-c for c in shifts[a])) for a, p in enumerate(row)]
                                           for row in self.HZ]
        return CSSCode(hxd, hz, name=name or self.name, dim=self.dim)

    def transformed(self, matrix, name=None):
        """The same code on the lattice relabelled by an integer matrix of determinant +-1: every exponent
        t becomes matrix t.  The rectangular tori of the new lattice are other tori of the old one."""
        M = [tuple(int(c) for c in row) for row in matrix]
        T = lambda P: frozenset(tuple(sum(M[i][j] * t[j] for j in range(self.dim)) for i in range(self.dim)) for t in P)  # noqa: E731
        hxd = [[T(p) for p in row] for row in self.HXd]
        hz = None if self.HZ is None else [[T(p) for p in row] for row in self.HZ]
        return CSSCode(hxd, hz, name=name or self.name, dim=self.dim)

    # ------------------------------------------------------------ the checks at the origin
    def check_support(self, c):
        """The cells t on which the X check c at the origin acts: the union of the supports of column c."""
        return frozenset().union(*[self.HXd[a][c] for a in range(self.q)])

    def extents(self):
        """w_i: each X check spans w_i + 1 cells along direction i (the largest over the checks)."""
        out = [0] * self.dim
        for c in range(self.s):
            pts = self.check_support(c)
            if pts:
                for i in range(self.dim):
                    out[i] = max(out[i], max(t[i] for t in pts) - min(t[i] for t in pts))
        return tuple(out)

    # ------------------------------------------------------------ on a torus
    @staticmethod
    def cells(L):
        return list(itertools.product(*[range(n) for n in L]))

    @staticmethod
    def cell_index(v, L):
        return reduce(lambda acc, iv: acc * iv[1] + iv[0] % iv[1], zip(v, L), 0)

    def n(self, L):
        return self.q * _prod(L)

    def qubit(self, a, v, L):
        return a * _prod(L) + self.cell_index(v, L)

    def x_checks(self, L):
        """Qubit masks of the X checks, in the order (c, cell)."""
        out = []
        for c in range(self.s):
            for u in self.cells(L):
                m = 0
                for a in range(self.q):
                    for t in self.HXd[a][c]:
                        m ^= 1 << self.qubit(a, tuple(x + y for x, y in zip(u, t)), L)
                out.append(m)
        return out

    def z_checks(self, L):
        """Qubit masks of the Z checks, in the order (b, cell); needs H_Z."""
        if self.HZ is None:
            raise ValueError('no H_Z given')
        out = []
        for b in range(self.r):
            for v in self.cells(L):
                m = 0
                for a in range(self.q):
                    for t in self.HZ[b][a]:
                        m ^= 1 << self.qubit(a, tuple(x - y for x, y in zip(v, t)), L)
                out.append(m)
        return out

    def commute(self, L):
        """True if every X check overlaps every Z check on an even number of qubits."""
        Z = self.z_checks(L)
        return all((x & z).bit_count() % 2 == 0 for x in self.x_checks(L) for z in Z)

    def k(self, L):
        """Number of logical qubits on the torus L: n - rank H_X - rank H_Z (needs H_Z)."""
        return self.n(L) - gf2.rank(self.x_checks(L)) - gf2.rank(self.z_checks(L))

    def code_symmetries(self, L):
        """Basis of ker H_X^dagger on the torus: selector fields (bit c N + cell) whose checks multiply to one."""
        X, n = self.x_checks(L), self.n(L)
        by_qubit = [0] * n
        for i, row in enumerate(X):
            for qb in range(n):
                if row >> qb & 1:
                    by_qubit[qb] |= 1 << i
        return gf2.nullspace(by_qubit, len(X))

    def entanglement_entropy(self, L, region):
        """Entanglement entropy (bits) of the code state sum_c |H_X^dagger c> between the qubits in
        ``region`` (mask) and the rest: rank H_X|_A + rank H_X|_B - rank H_X."""
        X = self.x_checks(L)
        rest = ((1 << self.n(L)) - 1) ^ region
        return gf2.rank([r & region for r in X]) + gf2.rank([r & rest for r in X]) - gf2.rank(X)

    def strip_entropy(self, L, axis, width=None):
        """Entropy of the strip of ``width`` layers (default L[axis] // 2) perpendicular to ``axis``."""
        width = L[axis] // 2 if width is None else width
        region = sum(1 << self.qubit(a, v, L) for a in range(self.q) for v in self.cells(L) if v[axis] < width)
        return self.entanglement_entropy(L, region)


def _prod(L):
    return reduce(lambda a, b: a * b, L, 1)


# ---------------------------------------------------------------- the codes of the paper

def _color488():
    """The 4.8.8 color code with the square as the cell (Sec. III D): octagon first, square second.
    Self-dual: the Z checks act on the qubits of the X checks."""
    hxd = [['x+xy', '1'], ['1+y', '1'], ['y+xy', '1'], ['1+x', '1']]
    code = CSSCode(hxd, name='color488')
    hz = [[_bar(code.HXd[a][b]) for a in range(4)] for b in range(2)]
    return CSSCode(code.HXd, hz, name='color488')


def _toric3d_1():
    """TC_1^(3), the three-dimensional toric code of Sec. III D: qubits on the edges (three per cell), X checks on the vertices, Z checks on
    the plaquettes."""
    return CSSCode([['1+x'], ['1+y'], ['1+z']],
                   [['1+y', '1+x', '0'], ['1+z', '0', '1+x'], ['0', '1+z', '1+y']], name='toric3d_1')


# every named code as a CSSCode: the BB codes of NAMED_CODES and the codes with several qubits or checks per cell
NAMED_CSS_CODES = {name: (lambda name=name: CSSCode.from_bb(*NAMED_CODES[name], name=name)) for name in NAMED_CODES}
NAMED_CSS_CODES.update({
    'color488': _color488,
    'toric3d_1': _toric3d_1,
    # TC_2^(3), not in the paper: qubits on the plaquettes, X checks on the edges, Z checks on the cubes;
    # the dual of TC_1^(3).  Its Steiner forest has all bonds 4
    'toric3d_2': lambda: _toric3d_1().dual(name='toric3d_2'),
})
