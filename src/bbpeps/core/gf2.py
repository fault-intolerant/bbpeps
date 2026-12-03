"""Linear algebra over GF(2).

Vectors are Python ints used as bit masks (bit i = component i); small dense
matrices are numpy uint8 arrays.
"""
from __future__ import annotations

import numpy as np


def rank(rows):
    """Rank of a list of bit-mask vectors."""
    piv = {}
    for r in rows:
        while r:
            h = r.bit_length() - 1
            if h in piv:
                r ^= piv[h]
            else:
                piv[h] = r
                break
    return len(piv)


def nullspace(rows, n):
    """Basis of {z in GF(2)^n : parity(r & z) = 0 for every row r}."""
    piv = {}
    for e in rows:
        for c, r in piv.items():
            if e >> c & 1:
                e ^= r
        if e:
            c = e.bit_length() - 1
            for k in piv:
                if piv[k] >> c & 1:
                    piv[k] ^= e
            piv[c] = e
    out = []
    for free in range(n):
        if free in piv:
            continue
        z = 1 << free
        for c, r in piv.items():
            if r >> free & 1:
                z |= 1 << c
        out.append(z)
    return out


def solve(rows, rhs, n):
    """One z with parity(rows[i] & z) = bit i of rhs, or None if there is none."""
    piv = {}
    for i, e in enumerate(rows):
        e |= (rhs >> i & 1) << n  # augmented column at bit n
        for c, r in piv.items():
            if e >> c & 1:
                e ^= r
        low = e & ((1 << n) - 1)
        if not low:
            if e:
                return None
            continue
        c = low.bit_length() - 1
        for k in piv:
            if piv[k] >> c & 1:
                piv[k] ^= e
        piv[c] = e
    z = 0
    for c, r in piv.items():
        if r >> n & 1:
            z |= 1 << c
    return z


class Span:
    """Incremental basis that remembers how each vector was obtained.

    ``add(v)`` returns the index of v among the independent vectors kept so far,
    or None if v is already in the span.  ``coords(v)`` returns the bit mask of
    the kept vectors whose sum is v, or None if v is not in the span.
    """

    def __init__(self, vectors=()):
        self.piv = {}
        self.vectors = []
        for v in vectors:
            self.add(v)

    def __len__(self):
        return len(self.vectors)

    def _reduce(self, v):
        combo = 0
        while v:
            h = v.bit_length() - 1
            if h not in self.piv:
                break
            r, c = self.piv[h]
            v ^= r
            combo ^= c
        return v, combo

    def add(self, v):
        r, combo = self._reduce(v)
        if not r:
            return None
        idx = len(self.vectors)
        self.piv[r.bit_length() - 1] = (r, combo | 1 << idx)
        self.vectors.append(v)
        return idx

    def coords(self, v):
        r, combo = self._reduce(v)
        return None if r else combo

    def __contains__(self, v):
        return self._reduce(v)[0] == 0


# ---------------------------------------------------------------- small dense matrices

def mat_rows(M):
    """Rows of a 0/1 matrix as bit masks (bit j = column j)."""
    return [sum(int(v) << j for j, v in enumerate(row)) for row in np.asarray(M) % 2]


def mat_mul(A, B):
    return (np.asarray(A, dtype=np.int64) @ np.asarray(B, dtype=np.int64) % 2).astype(np.uint8)


def mat_inv(M):
    M = np.asarray(M, dtype=np.uint8) % 2
    d = M.shape[0]
    aug = np.concatenate([M, np.eye(d, dtype=np.uint8)], axis=1)
    for c in range(d):
        p = next((r for r in range(c, d) if aug[r, c]), None)
        if p is None:
            raise ValueError('matrix is singular over GF(2)')
        aug[[c, p]] = aug[[p, c]]
        for r in range(d):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    return aug[:, d:].copy()


def mat_pow(M, n):
    """M^n for any integer n (negative n needs M invertible)."""
    M = np.asarray(M, dtype=np.uint8) % 2
    if n < 0:
        M, n = mat_inv(M), -n
    out = np.eye(M.shape[0], dtype=np.uint8)
    while n:
        if n & 1:
            out = mat_mul(out, M)
        M = mat_mul(M, M)
        n >>= 1
    return out


def mat_null(M):
    """Basis (list of 0/1 arrays) of the right null space {v : M v = 0}."""
    M = np.asarray(M, dtype=np.uint8) % 2
    n = M.shape[1]
    return [np.array([z >> j & 1 for j in range(n)], dtype=np.uint8) for z in nullspace(mat_rows(M), n)]
