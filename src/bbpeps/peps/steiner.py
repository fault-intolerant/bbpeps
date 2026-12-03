"""Rectilinear Steiner trees on the hypercubic lattice (Sec. III A of the paper).

The cells that a check acts on are marked on the lattice and joined by a tree of lattice edges.
A tree with n_i edges along direction i gives the legs along i the bond dimension 2^{n_i}
(Sec. III A).  Since a bond dimension is counted per direction, a tree is judged by its vector
(n_1, ..., n_D), and the trees that matter are those of the Pareto front: no other tree has fewer or
equally many edges along every direction.

``pareto_trees`` computes this front exactly with the Dreyfus-Wagner recursion, carrying for every
subset of terminals and every lattice point the non-dominated edge-count vectors instead of a single
cost.  The search is restricted to the bounding box of the terminals, which loses nothing: projecting
a tree onto the box (clamping every coordinate) maps edges to edges or points, so it never adds edges
along any direction.  Among trees with the same vector the one whose edges come first in
lexicographic order (of lower end, then direction) is preferred, so the choice is deterministic; it
gives the trees of Figs. 2(b) and 4(a) of the paper.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass

from ..core.code import parse_poly


@dataclass(frozen=True)
class Tree:
    """A lattice tree.  Every edge is (t, t + e_i), stored as the pair (t, t + e_i)."""
    terminals: tuple
    edges: tuple

    @property
    def dim(self):
        return len(self.terminals[0])

    @property
    def vertices(self):
        return tuple(sorted(set(self.terminals) | {p for e in self.edges for p in e}))

    def along(self, axis):
        """The edges along the direction ``axis`` (0 = x, 1 = y, 2 = z, ...)."""
        return tuple(e for e in self.edges if e[1][axis] != e[0][axis])

    @property
    def counts(self):
        """(n_1, ..., n_D): the number of edges along every direction."""
        return tuple(len(self.along(i)) for i in range(self.dim))

    horizontal = property(lambda self: self.along(0))
    vertical = property(lambda self: self.along(1))
    n_x = property(lambda self: len(self.along(0)))
    n_y = property(lambda self: len(self.along(1)))

    @property
    def steiner_vertices(self):
        return tuple(v for v in self.vertices if v not in self.terminals)

    def is_tree(self):
        """Connected, acyclic and containing every terminal."""
        verts = self.vertices
        if len(self.edges) != len(verts) - 1:
            return False
        adj = {v: [] for v in verts}
        for a, b in self.edges:
            adj[a].append(b)
            adj[b].append(a)
        seen, stack = {verts[0]}, [verts[0]]
        while stack:
            for b in adj[stack.pop()]:
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        return len(seen) == len(verts)

    def draw(self, f=(), g=()):
        """ASCII picture of a two-dimensional tree (x to the right, y up): a, b, ab mark the cells read
        by the a and b qubits (the supports of f and g); o is a Steiner vertex."""
        f, g = set(f), set(g)
        pts = self.vertices
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        W = 2 * (max(p[0] for p in pts) - x0) + 1
        H = 2 * (max(p[1] for p in pts) - y0) + 1
        grid = [['   '] * W for _ in range(H)]
        for p in pts:
            tag = ('a' if p in f else '') + ('b' if p in g else '')
            grid[2 * (p[1] - y0)][2 * (p[0] - x0)] = f'{tag or ("*" if p in self.terminals else "o"):<3}'
        for a, b in self.edges:
            grid[a[1] + b[1] - 2 * y0][a[0] + b[0] - 2 * x0] = '-- ' if a[1] == b[1] else '|  '
        return '\n'.join(''.join(row).rstrip() for row in reversed(grid))


# ---------------------------------------------------------------- exact Pareto front

def _insert(front, vec, sec, back):
    """Add the label (vec, sec) to a front {vec: (sec, back)} unless it is dominated; returns True if
    it was added.  vec dominates vec' if it is <= in every entry; equal vectors keep the smaller sec."""
    if vec in front and front[vec][0] <= sec:
        return False
    for v in front:
        if v != vec and all(a <= b for a, b in zip(v, vec)):
            return False
    for v in [v for v in front if v != vec and all(a <= b for a, b in zip(vec, v))]:
        del front[v]
    front[vec] = (sec, back)
    return True


def _pareto_dreyfus_wagner(terms):
    """Exact Pareto front of the edge-count vectors of the trees joining ``terms`` (in their bounding box).

    Returns {vec: edges} with one connected edge set per non-dominated vector.
    """
    D = len(terms[0])
    lo = [min(p[i] for p in terms) for i in range(D)]
    hi = [max(p[i] for p in terms) for i in range(D)]
    nodes = list(itertools.product(*[range(lo[i], hi[i] + 1) for i in range(D)]))
    idx = {p: n for n, p in enumerate(nodes)}
    unit = [tuple(int(j == i) for j in range(D)) for i in range(D)]
    # edges in lexicographic order of (lower end, direction): the secondary cost that breaks ties
    rank = {}
    for p in nodes:
        for i in range(D):
            q = tuple(a + b for a, b in zip(p, unit[i]))
            if q in idx:
                rank[(p, q)] = len(rank)
    nbr = [[] for _ in nodes]
    for (p, q), r in rank.items():
        i = next(j for j in range(D) if p[j] != q[j])
        nbr[idx[p]].append((idx[q], i, r))
        nbr[idx[q]].append((idx[p], i, r))
    full = (1 << len(terms)) - 1
    zero = (0,) * D
    labels = [None] * (full + 1)        # labels[mask][node] = {vec: (sec, back)}
    for mask in range(1, full + 1):
        lab = [dict() for _ in nodes]
        if mask & (mask - 1) == 0:
            lab[idx[terms[mask.bit_length() - 1]]][zero] = (0, ('leaf',))
        else:
            sub = (mask - 1) & mask
            while sub:
                other = mask ^ sub
                if sub < other:
                    A, B = labels[sub], labels[other]
                    for n in range(len(nodes)):
                        for va, (sa, _) in A[n].items():
                            for vb, (sb, _) in B[n].items():
                                _insert(lab[n], tuple(x + y for x, y in zip(va, vb)), sa + sb, ('split', sub, va, vb))
                sub = (sub - 1) & mask
        # extend along lattice paths: multi-objective label correcting
        queue = deque((n, v) for n in range(len(nodes)) for v in lab[n])
        while queue:
            n, v = queue.popleft()
            if v not in lab[n]:
                continue
            s = lab[n][v][0]
            for m, i, r in nbr[n]:
                w = tuple(x + (j == i) for j, x in enumerate(v))
                if _insert(lab[m], w, s + r, ('step', n, v, nodes[n], nodes[m])):
                    queue.append((m, w))
        labels[mask] = lab

    def walk(mask, n, v, edges):
        while True:
            back = labels[mask][n][v][1]
            if back[0] == 'leaf':
                return
            if back[0] == 'step':
                _, prev, pv, p, q = back
                edges.add(tuple(sorted((p, q))))
                n, v = prev, pv
                continue
            _, sub, va, vb = back
            walk(sub, n, va, edges)
            walk(mask ^ sub, n, vb, edges)
            return

    final = {}
    for n in range(len(nodes)):
        for v, (s, _) in labels[full][n].items():
            _insert(final, v, s, n)
    out = {}
    for v, (_, n) in final.items():
        edges = set()
        walk(full, n, v, edges)
        out[v] = edges
    return out


def _prune(edges, terms):
    """Spanning tree of the edge union with non-terminal leaves removed."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen, tree, stack = {terms[0]}, set(), [terms[0]]
    while stack:
        a = stack.pop()
        for b in sorted(adj.get(a, ())):
            if b not in seen:
                seen.add(b)
                tree.add(tuple(sorted((a, b))))
                stack.append(b)
    keep = set(terms)
    while True:
        deg = {}
        for a, b in tree:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        drop = {e for e in tree if any(deg[p] == 1 and p not in keep for p in e)}
        if not drop:
            return tuple(sorted(tree))
        tree -= drop


def _terminals(points):
    return tuple(sorted(set(tuple(int(c) for c in p) for p in points)))


def pareto_trees(points):
    """The trees of the exact Pareto front of (n_1, ..., n_D), sorted by total length, then by the
    vector (fewer edges along x first)."""
    terms = _terminals(points)
    if len(terms) == 1:
        return [Tree(terms, ())]
    trees = {}
    for edges in _pareto_dreyfus_wagner(terms).values():
        t = Tree(terms, _prune(edges, terms))
        trees.setdefault(t.counts, t)
    keys = [k for k in trees if not any(o != k and all(a <= b for a, b in zip(o, k)) for o in trees)]
    return [trees[k] for k in sorted(keys, key=lambda k: (sum(k), k))]


def steiner_tree(points, weights=None):
    """A tree of the Pareto front with the smallest weighted length sum_i weights[i] n_i (default: all
    weights 1, i.e. a shortest tree); ties go to the earlier tree of ``pareto_trees``."""
    trees = pareto_trees(points)
    w = weights or (1,) * trees[0].dim
    return min(trees, key=lambda t: sum(a * b for a, b in zip(w, t.counts)))


def code_tree(f, g, prefer=None):
    """The tree of a BB code: a shortest tree through the supports of f and g.

    prefer = 'x' or 'y' breaks ties in favour of fewer horizontal (smaller D_x) or
    fewer vertical (smaller D_y) edges; by default the first Pareto tree is taken.
    """
    pts = set(parse_poly(f)) | set(parse_poly(g))
    trees = pareto_trees(pts)
    best = min(t.n_x + t.n_y for t in trees)
    trees = [t for t in trees if t.n_x + t.n_y == best]
    if prefer == 'x':
        return min(trees, key=lambda t: t.n_x)
    if prefer == 'y':
        return min(trees, key=lambda t: t.n_y)
    return trees[0]

