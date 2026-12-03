"""The anyon module A = R / (fbar, gbar) and the code symmetries (Secs. III B and III C of the paper).

Charges.  A Z error e violates the X checks H_X e, with H_X = (fbar gbar) and fbar(x, y) = f(1/x, 1/y)
(the antipode).  Sets of violated checks that differ by such a syndrome carry the same charge, so the
charges form A = coker H_X = R / (fbar, gbar); one violated check at the cell u has the charge [tau_u].
For f and g without a common factor A has finite dimension over F_2, with a basis of monomials
[tau_{u_1}], .., [tau_{u_n}] (the standard monomials of a Groebner basis), and every monomial has a
unique expansion [tau_w] = sum_i kappa_i(w) [tau_{u_i}].

Code symmetries.  The code symmetries, the formal sums lambda with H_X^dagger lambda = 0, form the dual
of A.  A label m (a 0/1 vector of length dim) is the code symmetry

    lambda_w = sum_i m_i kappa_i(w),

and the basis label e_i is lambda^{u_i}, which selects the checks whose expansion contains [tau_{u_i}].
In the tensor of the cell v the bit alpha_t copies the selector c_{v-t}, so its virtual qubits carry the
monomial tau_{v-t} (Fig. 5); the code symmetry m flips them if lambda_{v-t} = 1.

Translations.  Mx and My are the matrices of multiplication by x and y in the basis.  Moving a code
symmetry by one cell along x changes its label by ``label_shift('x')`` = (Mx^{-1})^T.  ``order`` and
``preserving_lattice`` give the translations that fix every anyon: the anyon-preserving superlattice of
Sec. III C, on whose tori the string of every nonzero code symmetry gives a logical operator.

Not in the paper, experimental (may be removed): ``return_period``, ``twist_dimension``,
``fractionalization_trivial``.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..core import gf2
from ..core.code import parse_poly, poly_str


# ---------------------------------------------------------------- Groebner basis over F_2[x, y]

def _key(m):
    """Graded reverse lexicographic order with y > x (for the color code the basis is then [1], [x],
    as in Sec. III B of the paper)."""
    return (m[0] + m[1], m[1])


def _lt(p):
    return max(p, key=_key)


def _shift(p, d):
    return frozenset((i + d[0], j + d[1]) for i, j in p)


def _reduce(p, G):
    """Normal form of p modulo the polynomials G = [(g, leading monomial)]."""
    p, rest = set(p), set()
    while p:
        m = max(p, key=_key)
        for g, l in G:
            if m[0] >= l[0] and m[1] >= l[1]:
                p ^= _shift(g, (m[0] - l[0], m[1] - l[1]))
                break
        else:
            p.discard(m)
            rest.add(m)
    return frozenset(rest)


def groebner(polys):
    """Reduced Groebner basis (grevlex, y > x) of polynomials given as sets of exponent pairs."""
    G = [frozenset(p) for p in polys if p]
    pairs = [(i, j) for j in range(len(G)) for i in range(j)]
    while pairs:
        i, j = pairs.pop()
        lf, lg = _lt(G[i]), _lt(G[j])
        l = (max(lf[0], lg[0]), max(lf[1], lg[1]))
        s = _shift(G[i], (l[0] - lf[0], l[1] - lf[1])) ^ _shift(G[j], (l[0] - lg[0], l[1] - lg[1]))
        r = _reduce(s, [(g, _lt(g)) for g in G])
        if r:
            G.append(r)
            pairs += [(k, len(G) - 1) for k in range(len(G) - 1)]
    lts = [_lt(g) for g in G]
    keep = [g for n, g in enumerate(G)
            if not any(m != n and lts[n][0] >= lts[m][0] and lts[n][1] >= lts[m][1]
                       and (lts[m] != lts[n] or m < n) for m in range(len(G)))]
    out = []
    for g in keep:
        others = [(h, _lt(h)) for h in keep if h is not g]
        l = _lt(g)
        out.append(frozenset({l}) | _reduce(g - {l}, others))
    return sorted(out, key=lambda g: _key(_lt(g)))


# ---------------------------------------------------------------- the module

class AnyonModule:
    def __init__(self, f, g):
        """The anyon module of the BB code of f and g: R / (fbar, gbar)."""
        self.f, self.g = parse_poly(f), parse_poly(g)
        bar = lambda P: [(-i, -j) for i, j in P]  # noqa: E731
        norm = lambda P: frozenset((i - min(a for a, _ in P), j - min(b for _, b in P)) for i, j in P)  # noqa: E731
        G = groebner([norm(bar(self.f)), norm(bar(self.g))])
        lts = [_lt(g) for g in G]
        px = min((m[0] for m in lts if m[1] == 0), default=None)
        py = min((m[1] for m in lts if m[0] == 0), default=None)
        if px is None or py is None:
            raise ValueError('f and g have a common factor: the anyon module is infinite dimensional')
        Gl = list(zip(G, lts))
        std = sorted(((i, j) for i in range(px) for j in range(py)
                      if not any(i >= m[0] and j >= m[1] for m in lts)), key=_key)
        D, pos = len(std), {m: n for n, m in enumerate(std)}

        def vec(p):
            v = np.zeros(D, dtype=np.uint8)
            for m in _reduce(p, Gl):
                v[pos[m]] = 1
            return v

        cols = lambda d: np.array([vec({(i + d[0], j + d[1])}) for i, j in std], dtype=np.uint8).reshape(D, D).T  # noqa: E731
        Mx, My = cols((1, 0)), cols((0, 1))
        # Laurent polynomials: x and y must act invertibly.  Quotient by the part of the polynomial
        # ring F_2[x, y] / (fbar, gbar) that a power of xy kills; v -> (xy)^D v is injective on what is left.
        PD = gf2.mat_pow(gf2.mat_mul(Mx, My), max(D, 1))
        image = lambda v: sum(int(b) << n for n, b in enumerate(gf2.mat_mul(PD, v.reshape(D, 1)).ravel()))  # noqa: E731
        span, E = gf2.Span(), []
        for n in range(D):
            if span.add(image(np.eye(D, dtype=np.uint8)[n])) is not None:
                E.append(n)
        d = len(E)

        def coords(v):
            c = span.coords(image(v))
            return np.array([c >> n & 1 for n in range(d)], dtype=np.uint8)

        self.groebner_basis = G
        self.polynomial_dim = D          # dim of F_2[x, y] / (fbar, gbar) (shifted to polynomials), before inverting x and y
        self.basis = tuple(std[n] for n in E)
        self.dim = d
        self.Mx = np.array([coords(Mx[:, n]) for n in E], dtype=np.uint8).reshape(d, d).T
        self.My = np.array([coords(My[:, n]) for n in E], dtype=np.uint8).reshape(d, d).T
        self._one = coords(np.eye(D, dtype=np.uint8)[0]) if D else np.zeros(0, dtype=np.uint8)

    def __repr__(self):
        return (f'AnyonModule(f = {poly_str(self.f)}, g = {poly_str(self.g)}, dim = {self.dim}, '
                f'basis = {{{", ".join(poly_str([m]) for m in self.basis)}}})')

    # ------------------------------------------------------------ monomials and charges
    @lru_cache(maxsize=None)
    def _coords(self, i, j):
        v = gf2.mat_mul(gf2.mat_mul(gf2.mat_pow(self.Mx, i), gf2.mat_pow(self.My, j)), self._one.reshape(-1, 1))
        return tuple(int(b) for b in v.ravel())

    def coords(self, wx, wy):
        """kappa(w): the coordinates of [tau_w], w = (wx, wy) any integers, in the monomial basis."""
        return np.array(self._coords(int(wx), int(wy)), dtype=np.uint8)

    def charge(self, cell):
        """The charge [tau_u] of one violated X check at the cell u, in the monomial basis."""
        return self.coords(cell[0], cell[1])

    # ------------------------------------------------------------ code symmetries
    def code_symmetry(self, m, xs, ys):
        """lam[i, j] = lambda_u = sum_i m_i kappa_i(u) at the cell u = (xs[i], ys[j]); m is a 0/1 label."""
        m = np.asarray(m, dtype=np.int64)
        return np.array([[int(m @ self.coords(x, y)) & 1 for y in ys] for x in xs], dtype=np.uint8)

    # ------------------------------------------------------------ translations
    def label_shift(self, axis):
        """Matrix F with (label of the code symmetry moved by one cell along the axis) = F (label)."""
        return gf2.mat_inv(self.Mx if axis in ('x', 0) else self.My).T.copy()

    def _translation(self, a, b):
        return gf2.mat_mul(gf2.mat_pow(self.Mx, a), gf2.mat_pow(self.My, b))

    def order(self, axis):
        """Smallest n >= 1 after which a translation by n cells along the axis fixes every anyon."""
        M = self.Mx if axis in ('x', 0) else self.My
        P, n, I = M.copy(), 1, np.eye(self.dim, dtype=np.uint8)
        while not np.array_equal(P, I):
            P, n = gf2.mat_mul(P, M), n + 1
        return n

    def fixed_labels(self, a, b):
        """Basis of the labels fixed by the translation by (a, b) cells."""
        if self.dim == 0:
            return []
        I = np.eye(self.dim, dtype=np.uint8)
        return gf2.mat_null((self._translation(a, b) ^ I).T)

    def periodic_labels(self, Lx, Ly):
        """Basis of the labels whose code symmetries are periodic on the Lx x Ly torus (the code symmetries in R_L)."""
        I = np.eye(self.dim, dtype=np.uint8)
        if self.dim == 0:
            return []
        return gf2.mat_null(np.concatenate([(gf2.mat_pow(self.Mx, Lx) ^ I).T, (gf2.mat_pow(self.My, Ly) ^ I).T]))

    def k(self, Lx, Ly):
        """Number of logical qubits on the Lx x Ly torus: k = 2 dim ker H_X^dagger on R_L (Sec. III B)."""
        return 2 * len(self.periodic_labels(Lx, Ly))

    def return_period(self, axis):
        """Experimental, not in the paper.  b_x or b_y: the fewest steps along the axis after which some
        nontrivial anyon returns."""
        e = (1, 0) if axis in ('x', 0) else (0, 1)
        return next(n for n in range(1, self.order(axis) + 1) if self.fixed_labels(n * e[0], n * e[1]))

    def preserving_lattice(self):
        """Basis ((a, 0), (c, b)) of the translations that fix every anyon type: the anyon-preserving
        superlattice of Sec. III C (12 x 12 cells for the gross code)."""
        ox, oy = self.order('x'), self.order('y')
        I = np.eye(self.dim, dtype=np.uint8)
        for b in range(1, oy + 1):
            for c in range(ox):
                if np.array_equal(self._translation(c, b), I):
                    return (ox, 0), (c, b)

    def twist_dimension(self, burgers):
        """Experimental, not in the paper.  Quantum dimension 2^(d - dim Fix) of a dislocation with the
        given Burgers vector."""
        return 2 ** (self.dim - len(self.fixed_labels(*burgers)))

    @property
    def fractionalization_trivial(self):
        """Experimental, not in the paper.  H^2 = F_2 / (f(1,1), g(1,1)) per sector vanishes if f or g has
        an odd number of terms."""
        return len(self.f) % 2 == 1 or len(self.g) % 2 == 1

    def torus_code_symmetry(self, m, Lx, Ly):
        """The code symmetry of a periodic label as a bit mask over the cells of the torus (cell v -> v_x Ly + v_y)."""
        lam = self.code_symmetry(m, range(Lx), range(Ly))
        return sum(int(lam[i, j]) << (i * Ly + j) for i in range(Lx) for j in range(Ly))
