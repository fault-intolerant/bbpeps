"""The Steiner-forest tensor of a translation-invariant CSS code in any dimension (Sec. III D,
"Beyond BB codes", of the paper).

Each X check c of a cell gets its own Steiner tree, which connects the supports of the entries in its
column of H_X^dagger; these trees form a forest.  The tensor of the cell v has one bit alpha_(c,t) per
vertex t of the tree of check c, the copy of the selector c_(c, v-t).  An edge from t to t + e_i of
that tree gives a leg along +i that carries alpha_(c,t) and a leg along -i that carries
alpha_(c,t+e_i).  The qubit a outputs the parity sum_c sum_{t in supp H_(a,c)} alpha_(c,t), and the
bond dimension along i is 2^{n_i}, with n_i the number of edges along i in the forest.

Order of the virtual qubits in a leg: by check c, then by the lower end t of the edge
(lexicographically); for one check per cell this is the order of ``PEPSTensor``.

Which qubits share a cell is a choice: moving the qubit a of every cell by a fixed number of cells
(``CSSCode.shifted``) or relabelling the lattice (``CSSCode.transformed``) leaves the code unchanged but
changes the trees.  ``search_placements`` tries these choices; ``entanglement_bound`` gives, for a
choice, the lower bound on every n_i that the entanglement of the code state imposes on any PEPS with
one tensor per cell on a given torus.  Neither is in the paper.
"""
from __future__ import annotations

import itertools
from math import ceil

import numpy as np

from ..core.css import CSSCode
from .steiner import pareto_trees

_LEG_NAMES_2D = {(0, -1): 'L', (0, 1): 'R', (1, -1): 'D', (1, 1): 'U'}


def forest_front(code):
    """For every check c, the exact Pareto front of its trees (``pareto_trees``); None for a check that
    acts on nothing."""
    return [pareto_trees(code.check_support(c)) if code.check_support(c) else None for c in range(code.s)]


def best_forest(code, weights=None):
    """The forest with the smallest weighted number of edges sum_i weights[i] n_i (default: the
    shortest forest), ties broken by the vector (n_1, ..., n_D) and then by the order of the fronts.

    Returns (trees, counts); trees[c] is None for a check that acts on nothing.
    """
    fronts = forest_front(code)
    w = weights or (1,) * code.dim
    best = None
    for choice in itertools.product(*[f if f else [None] for f in fronts]):
        counts = tuple(sum(t.counts[i] for t in choice if t is not None) for i in range(code.dim))
        key = (sum(a * b for a, b in zip(w, counts)), counts)
        if best is None or key < best[0]:
            best = (key, list(choice), counts)
    return best[1], best[2]


class ForestTensor:
    """The tensor of the Steiner forest of ``code`` (a ``CSSCode``)."""

    def __init__(self, code: CSSCode, trees=None, weights=None):
        self.code = code
        if trees is None:
            trees, _ = best_forest(code, weights)
        self.trees = list(trees)
        for c, t in enumerate(self.trees):
            if t is not None and not (code.check_support(c) <= set(t.vertices) and t.is_tree()):
                raise ValueError(f'tree {c} must be a lattice tree through the support of check {c}')
        self.dim = code.dim
        self.bits = [(c, t) for c, tree in enumerate(self.trees) if tree is not None for t in tree.vertices]
        # _legs[(i, +1)][k] = bit carried by the k-th virtual qubit of the leg along +i; (i, -1) along -i
        self._legs = {}
        for i in range(self.dim):
            edges = [(c, e) for c, tree in enumerate(self.trees) if tree is not None
                     for e in sorted(tuple(sorted(e)) for e in tree.along(i))]
            self._legs[(i, 1)] = tuple((c, e[0]) for c, e in edges)
            self._legs[(i, -1)] = tuple((c, e[1]) for c, e in edges)
        self.counts = tuple(len(self._legs[(i, 1)]) for i in range(self.dim))
        self.bond_dims = tuple(2 ** n for n in self.counts)

    @classmethod
    def named(cls, name, **kw):
        return cls(CSSCode.named(name), **kw)

    def __repr__(self):
        return f'ForestTensor({self.code.name or "CSS"}: bond dimensions {self.bond_dims})'

    @property
    def legs(self):
        """{(i, +1): the bits (c, t) on the virtual qubits of the leg along +i, (i, -1): along -i}."""
        return self._legs

    def leg(self, name):
        """For a two-dimensional code, the leg 'L', 'R', 'D' or 'U'."""
        return self._legs[{v: k for k, v in _LEG_NAMES_2D.items()}[name]]

    def reads(self, a):
        """The bits whose parity the qubit a outputs."""
        out = set()
        for c in range(self.code.s):
            for t in self.code.HXd[a][c]:
                out ^= {(c, t)}
        return out

    def describe(self):
        name = lambda b: f'alpha{b[0]},{"".join(map(str, b[1])) if min(b[1]) >= 0 and max(b[1]) <= 9 else b[1]}'  # noqa: E731
        lines = [repr(self)]
        for i in range(self.dim):
            for sgn in (-1, 1):
                label = _LEG_NAMES_2D[(i, sgn)] if self.dim == 2 else f'{"-+"[sgn > 0]}{"xyzw"[i]}'
                lines.append(f'  {label} = ({", ".join(name(b) for b in self._legs[(i, sgn)])})')
        lines += [f'  a{a + 1} = {" + ".join(name(b) for b in sorted(self.reads(a)))}' for a in range(self.code.q)]
        return '\n'.join(lines)

    # ------------------------------------------------------------ the tensor itself
    def dense(self, max_entries=2 ** 24):
        """T[a_1, ..., a_q, (-x), (+x), (-y), (+y), ...] with entries 0 or 1; for D = 2 this is
        T[a, b, L, R, D, U] as in ``PEPSTensor.dense``.  A leg has the value sum_k bit_k << k."""
        shape = (2,) * self.code.q + tuple(d for d in self.bond_dims for _ in range(2))
        if np.prod(shape, dtype=float) > max_entries:
            raise ValueError(f'the dense tensor has {np.prod(shape, dtype=float):.3g} entries')
        T = np.zeros(shape, dtype=np.int64)
        pos = {b: n for n, b in enumerate(self.bits)}
        reads = [self.reads(a) for a in range(self.code.q)]
        for u in range(2 ** len(self.bits)):
            bit = lambda b: u >> pos[b] & 1  # noqa: E731
            phys = tuple(sum(bit(b) for b in reads[a]) & 1 for a in range(self.code.q))
            virt = tuple(sum(bit(b) << k for k, b in enumerate(self._legs[(i, sgn)]))
                         for i in range(self.dim) for sgn in (-1, 1))
            T[phys + virt] = 1
        return T

    # ------------------------------------------------------------ verification
    def contract_gf2(self, L):
        """Contract the network on the torus L over GF(2).

        A bond sets two bits equal (union-find).  Returns True if the classes of identified bits are
        exactly the selectors, one per check and cell, and the qubits that each class feeds are exactly
        the qubits of its X check: then the network is sum_c |H_X^dagger c>, the code state.
        """
        code, L = self.code, tuple(L)
        cells = code.cells(L)
        nb = len(self.bits)
        pos = {b: n for n, b in enumerate(self.bits)}
        parent = list(range(len(cells) * nb))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for v in cells:
            cv = code.cell_index(v, L)
            for i in range(self.dim):
                w = tuple(x + (j == i) for j, x in enumerate(v))
                cw = code.cell_index(w, L)
                for up, down in zip(self._legs[(i, 1)], self._legs[(i, -1)]):
                    parent[find(cv * nb + pos[up])] = find(cw * nb + pos[down])
        feeds = {}
        for v in cells:
            cv = code.cell_index(v, L)
            for a in range(code.q):
                for b in self.reads(a):
                    root = find(cv * nb + pos[b])
                    feeds[root] = feeds.get(root, 0) ^ 1 << code.qubit(a, v, L)
        roots = {find(i) for i in range(len(parent))}
        nonempty = sum(1 for c in range(code.s) if self.trees[c] is not None)
        if len(roots) != nonempty * len(cells):
            return False
        want = sorted(m for c, m in zip(range(code.s * len(cells)), code.x_checks(L))
                      if self.trees[c // len(cells)] is not None)
        return sorted(feeds.get(r, 0) for r in roots) == want

    def overlap(self, L, caps):
        """Contract the numeric tensors on a small torus with the physical legs capped.

        caps[q] is the covector (c_0, c_1) on qubit q (indexing of ``CSSCode``).  The result is
        sum_c prod_q caps[q][(H_X^dagger c)_q], the overlap Z(r) of Eq. (14) for
        caps[q] = (w_p(r_q), w_p(r_q + 1)).  Dense einsum: only for a few cells.
        """
        code, L = self.code, tuple(L)
        cells = code.cells(L)
        T = self.dense().astype(float)
        caps = np.asarray(caps, dtype=float)
        ops = []
        bond = {}

        def label(v, i):                    # the bond between v and v + e_i
            key = (code.cell_index(v, L), i)
            return bond.setdefault(key, len(bond))

        for v in cells:
            M = T
            for a in range(code.q):
                M = np.tensordot(caps[code.qubit(a, v, L)], M, axes=([0], [0]))
            idx = []
            for i in range(self.dim):
                back = tuple(x - (j == i) for j, x in enumerate(v))
                idx += [label(back, i), label(v, i)]
            ops += [M, idx]
        return float(np.einsum(*ops, [], optimize='greedy'))


def selector_sum(code, L, caps):
    """sum over all selector fields c of prod_q caps[q][(H_X^dagger c)_q], by enumeration (small tori)."""
    X = code.x_checks(tuple(L))
    n = code.n(tuple(L))
    caps = np.asarray(caps, dtype=float)
    total = 0.0
    for sel in range(2 ** len(X)):
        m = 0
        for i, row in enumerate(X):
            if sel >> i & 1:
                m ^= row
        total += float(np.prod([caps[q][m >> q & 1] for q in range(n)]))
    return total


# ---------------------------------------------------------------- choices of the cell (not in the paper)

def entanglement_bound(code, L):
    """Lower bounds on (n_1, ..., n_D) for any PEPS of the code state with one tensor per cell on the
    torus L.

    A strip of half the torus perpendicular to direction i is cut from the rest by 2 N / L_i bonds along
    i, which carry at most 2 (N / L_i) n_i bits, so n_i >= S_i / (2 N / L_i) with S_i the entanglement of
    the strip.  This holds on the given torus; on larger tori the bound can only be checked again.
    """
    L = tuple(L)
    N = int(np.prod(L))
    return tuple(ceil(code.strip_entropy(L, i) / (2 * N // L[i])) for i in range(code.dim))


def _unimodular(dim, bound):
    rng = range(-bound, bound + 1)
    for entries in itertools.product(rng, repeat=dim * dim):
        M = np.array(entries, dtype=np.int64).reshape(dim, dim)
        if round(abs(np.linalg.det(M))) == 1:
            yield tuple(tuple(int(x) for x in row) for row in M)


def search_placements(code, radius=1, lattice=0, torus=None):
    """Try the choices of which qubits share a cell and report the shortest forest of each.

    radius   the qubit a (a >= 1) of every cell is moved by every vector with entries in [-radius, radius];
             the qubit 0 stays (moving all qubits together changes nothing).
    lattice  if > 0, also relabel the lattice by every integer matrix with entries in [-lattice, lattice]
             and determinant +-1 (this changes which tori are rectangular).
    torus    if given, also the ``entanglement_bound`` of every choice on this torus (slower).

    Returns a list of dicts {'matrix', 'shifts', 'counts', 'code', 'bound'} sorted by the total number of
    edges, then by the vector of counts.  Placements that give the same counts are all listed.
    """
    D = code.dim
    mats = [None] if not lattice else list(_unimodular(D, lattice))
    vecs = list(itertools.product(range(-radius, radius + 1), repeat=D))
    zero = (0,) * D
    out = []
    for M in mats:
        base = code if M is None else code.transformed(M)
        for rest in itertools.product(vecs, repeat=code.q - 1):
            shifts = (zero,) + rest
            c = base.shifted(shifts)
            _, counts = best_forest(c)
            out.append(dict(matrix=M, shifts=shifts, counts=counts, code=c,
                            bound=entanglement_bound(c, torus) if torus is not None else None))
    norm = lambda r: sum(abs(x) for s in r['shifts'] for x in s)  # noqa: E731
    return sorted(out, key=lambda r: (sum(r['counts']), r['counts'], r['matrix'] is not None, norm(r)))
