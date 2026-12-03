"""Translation-invariant CSS codes on a two-dimensional torus, in the conventions of the paper (Sec. II).

``TorusCode`` is a ``CSSCode`` (q qubits and s X checks per cell, the matrix H_X^dagger, and H_Z) on the
Lx x Ly torus, with what the decoder needs: the checks, k, the code symmetries, logical operators and
classes, syndromes.  ``BBCode`` is the case of the paper: two polynomials f and g in
R = F_2[x^{+-1}, y^{+-1}].  The cell v = (v_x, v_y) is the monomial tau_v = x^{v_x} y^{v_y}; an
assignment of bits c_v to the cells is the formal sum c = sum_v c_v tau_v, and multiplying by tau_u
translates it, (tau_u c)_v = c_{v-u}.  Each cell holds an a qubit and a b qubit, and Eq. (2) is

    R --H_X^dagger--> R + R --H_Z--> R,     H_X^dagger c = (f c, g c),     H_Z (e_a, e_b) = g e_a + f e_b.

The X check at v is S_v = X^{H_X^dagger tau_v}; the Z check at v returns (H_Z e)_v.  On the Lx x Ly
torus the same maps act on R_L = R / (x^Lx - 1, y^Ly - 1).

Indexing: cell (v_x, v_y) -> v_x * Ly + v_y;  qubit a of cell c -> a N + c with N = Lx * Ly (for a BB
code: a qubit -> c, b qubit -> N + c);  the selector of check k at cell c -> k N + c.  Qubit
configurations are Python ints (bit q = qubit q) or 0/1 numpy arrays of length n = q N;
``to_mask`` / ``to_array`` convert.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from . import gf2
from .css import NAMED_CODES, CSSCode, laurent_str, parse_laurent  # noqa: F401     (NAMED_CODES is re-exported)


def parse_poly(p):
    """'x3+y+y2', 'x^3 + y + y^2', 'x^-1 y^3 + 1' or a list of (i, j) -> sorted tuple of exponents
    (``css.parse_laurent`` in two variables; the zero polynomial is not allowed).

    Coefficients are in GF(2): a monomial that appears twice cancels.
    """
    out = parse_laurent(list(p) if not isinstance(p, str) else p, 2)
    if not out:
        raise ValueError('the zero polynomial is not allowed')
    return tuple(sorted(out))


def poly_str(P):
    return laurent_str(P)


class TorusCode:
    """A translation-invariant CSS code (``CSSCode`` in two dimensions, with H_Z) on the Lx x Ly torus."""

    def __init__(self, css, Lx, Ly, name=None):
        if not isinstance(css, CSSCode):
            raise TypeError('css must be a CSSCode')
        if css.dim != 2 or css.HZ is None:
            raise ValueError('a TorusCode needs a two-dimensional CSSCode with H_Z')
        self.css = css
        self.Lx, self.Ly = int(Lx), int(Ly)
        self.N = self.Lx * self.Ly
        self.q, self.s = css.q, css.s
        self.n = self.q * self.N
        self.name = name or css.name

    @classmethod
    def named(cls, name, Lx, Ly):
        return cls(CSSCode.named(name), Lx, Ly)

    def __repr__(self):
        return f'TorusCode({self.css!r}, {self.Lx} x {self.Ly} torus, [[{self.n},{self.k}]])'

    def support(self, a, c):
        """The monomials (exponent pairs) of the entry (a, c) of H_X^dagger: the qubit a of the cell v + t
        is acted on by the X check c at v for every t in the support."""
        return tuple(sorted(self.css.HXd[a][c]))

    def extents(self):
        """(w_x, w_y): the extents of all monomials of H_X^dagger along x and y."""
        pts = [t for a in range(self.q) for c in range(self.s) for t in self.css.HXd[a][c]]
        return tuple(max(t[i] for t in pts) - min(t[i] for t in pts) for i in range(2))

    # ------------------------------------------------------------ indexing
    def cell(self, vx, vy):
        """Index of the cell v = (vx, vy), taken modulo the torus."""
        return (vx % self.Lx) * self.Ly + vy % self.Ly

    def qubit(self, typ, vx, vy):
        """Index of the qubit ``typ`` of the cell v = (vx, vy) (for a BB code: 0 = a, 1 = b)."""
        return typ * self.N + self.cell(vx, vy)

    def to_mask(self, e):
        if isinstance(e, (int, np.integer)):
            return int(e)
        return sum(1 << int(q) for q in np.flatnonzero(np.asarray(e)))

    def to_array(self, e):
        if not isinstance(e, (int, np.integer)):
            return np.asarray(e, dtype=np.uint8) % 2
        return np.array([e >> q & 1 for q in range(self.n)], dtype=np.uint8)

    # ------------------------------------------------------------ checks
    @cached_property
    def hx(self):
        """The X checks as qubit masks, in the order of their selectors (check k at cell c: k N + c)."""
        return self.css.x_checks((self.Lx, self.Ly))

    @cached_property
    def hz(self):
        return self.css.z_checks((self.Lx, self.Ly))

    def matrices(self):
        """(H_X, H_Z) as 0/1 numpy arrays with one row per check."""
        f = lambda rows: np.array([[r >> q & 1 for q in range(self.n)] for r in rows], dtype=np.uint8)  # noqa: E731
        return f(self.hx), f(self.hz)

    @cached_property
    def k(self):
        return self.n - gf2.rank(self.hx) - gf2.rank(self.hz)

    def syndrome(self, e):
        """Z-check syndrome of an X-error configuration, as a bit mask over the Z checks."""
        e = self.to_mask(e)
        return sum(((r & e).bit_count() & 1) << c for c, r in enumerate(self.hz))

    def reference_error(self, syndrome):
        """A reference error r_s: some X-error configuration with the syndrome s (Sec. IV A)."""
        e = gf2.solve(self.hz, int(syndrome), self.n)
        if e is None:
            raise ValueError('no error has this syndrome')
        return e

    # ------------------------------------------------------------ logical classes
    @cached_property
    def code_symmetries(self):
        """Basis of the code symmetries on the torus (Sec. III B): the selector fields lambda (bit masks
        over the selectors) with H_X^dagger lambda = 0, i.e. the sets of X checks whose product is one."""
        by_qubit = [0] * self.n
        for c, r in enumerate(self.hx):
            for q in range(self.n):
                if r >> q & 1:
                    by_qubit[q] |= 1 << c
        return gf2.nullspace(by_qubit, len(self.hx))

    @cached_property
    def _classes(self):
        span = gf2.Span(self.hx)
        m = len(span)
        logicals = [v for v in gf2.nullspace(self.hz, self.n) if span.add(v) is not None]
        return span, m, logicals

    @property
    def logicals(self):
        """k X-type logical operators (bit masks), independent modulo the X stabilizers."""
        return self._classes[2]

    def logical(self, h):
        """The representative l_h = sum_j h_j l^(j) of class h (bit j of h = h_j)."""
        out = 0
        for a, l in enumerate(self.logicals):
            if h >> a & 1:
                out ^= l
        return out

    def class_of(self, e):
        """Class h of a configuration with zero syndrome: e = l_h + (an element of im H_X^dagger)."""
        span, m, _ = self._classes
        c = span.coords(self.to_mask(e))
        if c is None:
            raise ValueError('configuration has a nonzero syndrome')
        return c >> m

    # ------------------------------------------------------------ related codes
    def _perm(self, new, old_cell):
        perm = np.empty(self.n, dtype=np.int64)
        for typ in range(self.q):
            for i in range(new.Lx):
                for j in range(new.Ly):
                    perm[new.qubit(typ, i, j)] = self.qubit(typ, *old_cell(i, j))
        return perm

    def dual(self):
        """The code whose "X errors" are the Z errors of this one (same qubit indexing).  Not in the paper."""
        return TorusCode(self.css.dual(), self.Lx, self.Ly, name=f'{self.name or "CSS"}-dual')

    def flip_x(self):
        """The same code with x reversed, and perm with new qubit q = old qubit perm[q]."""
        new = TorusCode(self.css.transformed([[-1, 0], [0, 1]]), self.Lx, self.Ly, name=self.name)
        return new, self._perm(new, lambda i, j: (-i, j))

    def swap_xy(self):
        """The same code with x and y exchanged, and perm with new qubit q = old qubit perm[q]."""
        new = TorusCode(self.css.transformed([[0, 1], [1, 0]]), self.Ly, self.Lx, name=self.name)
        return new, self._perm(new, lambda i, j: (j, i))


class BBCode(TorusCode):
    """The BB code of the polynomials f and g on the Lx x Ly torus."""

    def __init__(self, f, g, Lx, Ly, name=None):
        self.f, self.g = parse_poly(f), parse_poly(g)
        super().__init__(CSSCode.from_bb(self.f, self.g), Lx, Ly, name=name)

    @classmethod
    def named(cls, name, Lx, Ly):
        f, g = NAMED_CODES[name]
        return cls(f, g, Lx, Ly, name=name)

    def __repr__(self):
        return (f'BBCode({self.name or "BB"}: f = {poly_str(self.f)}, g = {poly_str(self.g)}, '
                f'{self.Lx} x {self.Ly} torus, [[{self.n},{self.k}]])')

    def x_check(self, vx, vy):
        """Qubits of the X check S_v of the cell v: the support of H_X^dagger tau_v = (f tau_v, g tau_v)."""
        m = 0
        for typ, P in enumerate((self.f, self.g)):
            for tx, ty in P:
                m ^= 1 << self.qubit(typ, vx + tx, vy + ty)
        return m

    def z_check(self, vx, vy):
        """Qubits whose parity is the Z check of the cell v: (H_Z e)_v = (g e_a + f e_b)_v."""
        m = 0
        for typ, P in enumerate((self.g, self.f)):
            for tx, ty in P:
                m ^= 1 << self.qubit(typ, vx - tx, vy - ty)
        return m

    @cached_property
    def hx(self):
        return [self.x_check(i, j) for i in range(self.Lx) for j in range(self.Ly)]

    @cached_property
    def hz(self):
        return [self.z_check(i, j) for i in range(self.Lx) for j in range(self.Ly)]

    def dual(self):
        """The code whose "X errors" are the Z errors of this one (same qubit indexing).

        Z stabilizers are im H_Z^dagger, with H_Z^dagger c = (gbar c, fbar c) and fbar(x, y) = f(1/x, 1/y)
        (the antipode).  Not in the paper.
        """
        bar = lambda P: [(-a, -b) for a, b in P]  # noqa: E731
        return BBCode(bar(self.g), bar(self.f), self.Lx, self.Ly, name=f'{self.name or "BB"}-dual')

    def flip_x(self):
        """The same code with x reversed, and perm with new qubit q = old qubit perm[q]."""
        fl = lambda P: [(-a, b) for a, b in P]  # noqa: E731
        new = BBCode(fl(self.f), fl(self.g), self.Lx, self.Ly, name=self.name)
        return new, self._perm(new, lambda i, j: (-i, j))

    def swap_xy(self):
        """The same code with x and y exchanged, and perm with new qubit q = old qubit perm[q]."""
        sw = lambda P: [(b, a) for a, b in P]  # noqa: E731
        new = BBCode(sw(self.f), sw(self.g), self.Ly, self.Lx, name=self.name)
        return new, self._perm(new, lambda i, j: (j, i))
