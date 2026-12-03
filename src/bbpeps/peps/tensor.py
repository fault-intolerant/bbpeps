"""The Steiner-tree tensor of a BB code (Sec. III A of the paper).

The tensor of cell v has one bit alpha_t per vertex t of the tree, the copy of the
selector c_{v-t}.  A horizontal edge from t to t + xhat gives a right leg that carries
alpha_t and a left leg that carries alpha_{t + xhat}; a vertical edge from t to t + yhat
gives an upper leg with alpha_t and a lower leg with alpha_{t + yhat}.  The physical legs
are the parities a = sum_t f_t alpha_t and b = sum_t g_t alpha_t.

Order of the virtual qubits in a leg: the k-th qubit of each side belongs to the k-th edge
of that direction, with the edges ordered lexicographically by their lower (left) end t,
first t_x and then t_y.  With this order the tensors of the color code and of the gross
code are Eqs. (7) and (8) of the paper, index by index.

``PEPSTensor`` is the ``ForestTensor`` of the one tree of a BB code, with the legs named L, R, D, U
and the bits named by their vertex t alone; the tensor itself, its contraction over GF(2) and the
numeric overlap are those of ``ForestTensor``.
"""
from __future__ import annotations

from ..core.code import BBCode, parse_poly, poly_str
from ..core.css import CSSCode
from .forest import ForestTensor
from .steiner import Tree, code_tree


class PEPSTensor(ForestTensor):
    def __init__(self, f, g, tree: Tree | None = None, prefer=None):
        self.f, self.g = parse_poly(f), parse_poly(g)
        tree = tree if tree is not None else code_tree(self.f, self.g, prefer)
        if not (set(self.f) | set(self.g)) <= set(tree.vertices) or not tree.is_tree():
            raise ValueError('the tree must be a lattice tree through all monomials of f and g')
        super().__init__(CSSCode.from_bb(self.f, self.g), trees=[tree])
        self.tree, self.vertices = tree, tree.vertices
        self.horizontal = sorted(tuple(sorted(e)) for e in tree.horizontal)
        self.vertical = sorted(tuple(sorted(e)) for e in tree.vertical)

    @classmethod
    def from_code(cls, code: BBCode, **kw):
        return cls(code.f, code.g, **kw)

    @property
    def legs(self):
        """legs[name][k] = vertex t whose bit alpha_t the k-th virtual qubit of the leg 'L', 'R', 'D', 'U' carries."""
        return {name: tuple(t for _, t in self.leg(name)) for name in 'RLUD'}

    n_x = property(lambda self: self.tree.n_x)
    n_y = property(lambda self: self.tree.n_y)
    D_x = property(lambda self: 2 ** self.tree.n_x)
    D_y = property(lambda self: 2 ** self.tree.n_y)

    def __repr__(self):
        return f'PEPSTensor(f = {poly_str(self.f)}, g = {poly_str(self.g)}, D_x = {self.D_x}, D_y = {self.D_y})'

    def describe(self):
        b = lambda t: f'alpha{t[0]}{t[1]}' if min(t) >= 0 and max(t) <= 9 else f'alpha({t[0]},{t[1]})'  # noqa: E731
        legs = self.legs
        lines = [repr(self), self.tree.draw(self.f, self.g)]
        lines += [f'  {n} = ({", ".join(b(t) for t in legs[n])})' for n in 'LRDU']
        lines += [f'  a = {" + ".join(b(t) for t in self.f)}', f'  b = {" + ".join(b(t) for t in self.g)}']
        return '\n'.join(lines)

    def contract_gf2(self, Lx, Ly):
        """Contract the network on the Lx x Ly torus over GF(2): True if it is the code state
        (``ForestTensor.contract_gf2``)."""
        return super().contract_gf2((Lx, Ly))

    def overlap(self, Lx, Ly, caps):
        """Contract the numeric tensors on a small torus with the physical legs capped by caps[q] = (c_0, c_1)
        (indexing of BBCode): Z(r) of Eq. (14) for caps[q] = (w_p(r_q), w_p(r_q + 1)).  Dense einsum:
        only for a few cells (``ForestTensor.overlap``)."""
        return super().overlap((Lx, Ly), caps)
