"""Lower bounds on the bond dimension.

The entanglement bound D_x >= 2^{w_x}, D_y >= 2^{w_y} on large tori is the argument at the end of Sec. III A of
the paper; ``strip_entropy`` evaluates the entanglement of a strip that it uses.

Experimental, not in the paper (may be removed): the translation bound of ``bond_bounds`` and its
condition ``_edge_condition``.
"""
from __future__ import annotations

from math import ceil

from ..anyons.module import AnyonModule
from ..core.code import BBCode, parse_poly
from ..core.css import CSSCode
from .steiner import pareto_trees


def extents(f, g):
    """(w_x, w_y): each check spans w_x + 1 columns and w_y + 1 rows (Sec. III A)."""
    return CSSCode.from_bb(f, g).extents()


def entanglement_entropy(code: BBCode, region):
    """Entanglement entropy (bits) of the code state between the qubits in ``region`` (mask) and the rest.

    S = rank H_X^dagger|_R + rank H_X^dagger|_Rbar - rank H_X^dagger (rows restricted to the qubits of R); the Schmidt spectrum is flat.
    """
    return code.css.entanglement_entropy((code.Lx, code.Ly), region)


def strip_entropy(code: BBCode, width=None, axis='x'):
    """Entropy of a strip of ``width`` columns (axis='x') or rows (axis='y') winding around the torus."""
    return code.css.strip_entropy((code.Lx, code.Ly), 0 if axis in ('x', 0) else 1, width)


def _gcd(a, b):
    """gcd of two polynomials over F_2 in one variable, as bit masks (bit n = coefficient of x^n)."""
    while b:
        while a and a.bit_length() >= b.bit_length():
            a ^= b << (a.bit_length() - b.bit_length())
        a, b = b, a
    return a


def _edge_condition(f, g, ax):
    """Experimental, not in the paper: the pairs (f_0, g_0) and (f_w, g_w) of the edge rows have no
    common factor (monomials are units)."""
    A, B = parse_poly(f), parse_poly(g)
    o = 1 - ax
    lo, hi = min(t[o] for t in A + B), max(t[o] for t in A + B)
    xmin = min(t[ax] for t in A + B)
    part = lambda P, j: sum(1 << (t[ax] - xmin) for t in P if t[o] == j)  # noqa: E731
    strip = lambda p: p >> ((p & -p).bit_length() - 1) if p else 0  # noqa: E731
    return all(strip(_gcd(part(A, j), part(B, j))) == 1 for j in (lo, hi))


def bond_bounds(f, g):
    """Bounds for a PEPS with one tensor per cell, and what the Steiner trees reach.

    entanglement   D_x >= 2^w_x and D_y >= 2^w_y on large tori (Sec. III A).
    translation    EXPERIMENTAL, not in the paper, proof not checked: if D_y = 2^w_y then
                   D_x^w_y >= b_x + 1 (and the same with x and y exchanged), when ``condition`` holds
                   for that direction.  The keys 'return_period', 'condition' and 'translation' belong to it.
    """
    module = AnyonModule(f, g)
    wx, wy = extents(f, g)
    bx, by = module.return_period('x'), module.return_period('y')
    root = lambda b, w: None if w == 0 else next(D for D in range(1, b + 2) if D ** w >= b + 1)  # noqa: E731
    return {
        'w': (wx, wy),
        'entanglement': (2 ** wx, 2 ** wy),
        'return_period': (bx, by),
        'condition': (_edge_condition(f, g, 0), _edge_condition(f, g, 1)),
        # smallest D_x allowed when D_y = 2^w_y, and smallest D_y allowed when D_x = 2^w_x
        'translation': (max(2 ** wx, root(bx, wy) or 0), max(2 ** wy, root(by, wx) or 0)),
        'trees': [(2 ** t.n_x, 2 ** t.n_y) for t in pareto_trees(set(parse_poly(f)) | set(parse_poly(g)))],
    }
