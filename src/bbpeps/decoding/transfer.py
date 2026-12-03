"""Exact column-transfer engine for the overlap Z(r) of Sec. IV A of the paper.

    Z(r) = sum_c prod_q w_q(r_q + (H_X^dagger c)_q) = Tr(M_0 M_1 ... M_{Lx-1})        Eq. (15)

The cut in front of column i stores the selectors of the w_x columns to its left, with w_x + 1 the
number of columns that a check spans; a basis state nu of the cut has w_x Ly bits.  The
matrices M_i are never stored: a row vector <nu| is multiplied by one M_i after the
other, and a column is absorbed one selector at a time: a new
selector doubles the vector, a qubit multiplies it by its weight as soon as all selectors that it
reads are present, and a selector is summed out when no qubit reads it any more.

Strings and flux sectors (Sec. IV B).  A closed string Gamma_m
flips the basis states of the cut, nu -> nu + kappa_m, where kappa_m is the restriction to the cut of a
code symmetry lambda (H_X^dagger lambda = 0 on the torus).  Since the strings commute with the chain
M = M_0 ... M_{Lx-1}, the basis states fall into orbits {nu + kappa_mu} of 2^{n_s} states, n_s the
number of independent strings on the cut (n_s = k/2 in the paper), and

  twisted traces (``run``)          Tr(Gamma_m M) = 2^{n_s} sum_nu <nu| M |nu + kappa_m>,
                                    nu over one representative per orbit.  Tr(Gamma_m M) =
                                    sum_chi (-1)^{chi.m} Tr M_chi = 2^{k/2} W_{h_2 + theta(m)} for the
                                    chain capped with r_s + l_{h_2}: one chain gives the weights of all
                                    classes that differ by the logical operators l(m) of the strings
                                    (``string_logical``).
  trivial flux sector               Tr M_{chi=0}, with the blocks M_{i,0}(nu, nu') =
  (``trivial_sector_trace``)        sum_mu M_i[nu, nu' + kappa_mu], nu and nu' representatives; a block
                                    is 2^{n_s} times smaller than M_i.  Up to a power of two this is the
                                    marginal weight of h_2 (Algorithm 1 of the paper).

Both use only non-negative numbers.  With ``minplus=True`` the chain of ``run`` is evaluated in the
(min, +) semiring and gives minimum weights instead of sums (not in the paper).

Recut (default in ``MLDecoder``; not described in the paper).  With
``recut=True`` the columns are absorbed by ``_Sweep``: a qubit is absorbed as soon as the selectors that
it reads exist, and a set of selectors that every remaining qubit reads an even number of times is
summed out at once.  Not in the paper: since the trace is cyclic, the chain starts at the step where
the state index is shortest, so the cut is no longer between two columns, and ``nwin``, the flips
kappa_m and the representatives refer to the state index at that step (gross code: 17 bits instead
of 18, a working vector of 2^18 instead of 2^19 entries); and the code symmetries of the cylinder that
do not close around the torus ("open" code symmetries, e.g. 2 of 6 on the 9 x 6 torus) reduce the start
vectors further (``traces``).

Three kernels execute the same program: NumPy, C (_ckernel.c, multithreaded) and CuPy.

What is kept beside the fast path, and why.  Without the recut (``recut=False``) the programs are
those of ``_build_program``: the cut between two columns, as in Sec. IV A.  The engine
falls back to it on tori shorter than w_x + 2 columns, and the tests use it as the reference for the
recut.  ``in_place=True`` runs the in-place form of a program in NumPy, step by step from its
definition; it is the reference for the C and GPU kernels in the tests.  On the GPU,
``generated=False`` selects the kernel that reads its passes from arrays instead of one compiled
kernel per pass.
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..core import gf2
from ..core.backend import get_xp, to_numpy

try:
    from . import _ckernel
except ImportError:          # the extension was not built: the NumPy kernel is used on the CPU
    _ckernel = None


def have_c_kernel():
    """True if the compiled CPU kernel is available."""
    return _ckernel is not None


@dataclass
class Program:
    """The operations that absorb the Lx columns, in terms of bit positions of the state index.

    columns[i] is the list of operations of one column:
      ('new',)                 a new selector becomes the highest bit; the vector doubles;
      ('factor', q, mask)      multiply by the weight of qubit q, which reads the bits in mask;
      ('drop', pos, xor)       sum out a bit: out[j] = in[j with 0 inserted at pos]
                               + in[(j with 1 inserted at pos) ^ xor].  xor = 0 is a plain sum over
                               the bit at pos; xor != 0 occurs in the block of the trivial sector,
                               when the representatives of the orbits have to be chosen anew.
    bits is the number of bits at a cut, peak the largest number inside a column.
    """
    columns: list
    bits: int
    peak: int

    def __post_init__(self):
        self._in_place()

    def _in_place(self):
        """The same program on a vector of fixed length 2^slots, updated in place.

        A new selector, the qubits that are now complete and the sum over an old selector are one
        update of a single bit: the new selector takes the slot of the one that is summed out,

            out[b] = sum_d m[b][d] in[d],     m[b][d] = prod_f w_f(parity of the other bits + b + d),

        a 2 x 2 matrix that depends on the other bits through the parities that the qubits read
        (the transfer matrix of Sec. IV A, one selector at a time).  A new selector without a sum goes to
        a free slot (the vector is zero where a free slot is 1), and a sum without a new selector
        frees its slot.  Nothing is moved in memory, so several consecutive steps can be done in one
        pass over the vector.

        A new selector that is summed out at once, with an xor, is a step with slot -1 (see below).

        self.inplace[i] lists the steps of column i as (slot, new, drop, xor, factors), factors =
        [(qubit, mask of the other slots it reads, reads the new selector, reads the dropped one)];
        self.end[p] is the slot of the selector that the plain program has at position p at the end.
        """
        layout, free = list(range(self.bits)), []
        nslots, self.inplace = self.bits, []
        to_slots = lambda mask: sum(1 << layout[p] for p in range(len(layout)) if mask >> p & 1)  # noqa: E731
        for col in self.columns:
            steps, i = [], 0
            while i < len(col):
                new = col[i][0] == 'new'
                i += new
                top = len(layout)                       # position of the new selector in the plain program
                fac = []
                while i < len(col) and col[i][0] == 'factor':
                    fac.append(col[i])
                    i += 1
                if new and i < len(col) and col[i][0] == 'drop' and col[i][1] == top:
                    # the new selector itself is summed out at once: a free slot is used and freed again
                    xor = col[i][2]
                    i += 1
                    if xor:
                        # with an xor this mixes the pairs (j, j ^ xor) and needs no slot:
                        #     out[j] = in[j] w(j, b = 0) + in[j ^ xor] w(j ^ xor, b = 1)
                        steps.append((-1, True, True, to_slots(xor),
                                      [(q, to_slots(m & ((1 << top) - 1)), bool(m >> top & 1), False) for _, q, m in fac]))
                        continue
                    if not free:
                        free.append(nslots)
                        nslots += 1
                    slot = free[-1]
                    steps.append((slot, True, False, 0,
                                  [(q, to_slots(m & ((1 << top) - 1)), bool(m >> top & 1), False) for _, q, m in fac]))
                    steps.append((slot, False, True, to_slots(xor), []))
                elif i < len(col) and col[i][0] == 'drop':
                    pos, xor = col[i][1], col[i][2]
                    i += 1
                    slot = layout[pos]
                    low = lambda m: m & ~(1 << pos) & ((1 << top) - 1)  # noqa: E731
                    steps.append((slot, new, True, to_slots(xor),
                                  [(q, to_slots(low(m)), bool(new and m >> top & 1), bool(m >> pos & 1)) for _, q, m in fac]))
                    layout.pop(pos)
                    if new:
                        layout.append(slot)
                    else:
                        free.append(slot)
                else:
                    if not free:
                        free.append(nslots)
                        nslots += 1
                    slot = free.pop()
                    steps.append((slot, True, False, 0,
                                  [(q, to_slots(m & ((1 << top) - 1)), bool(m >> top & 1), False) for _, q, m in fac]))
                    layout.append(slot)
            self.inplace.append(steps)
        self.slots, self.end = nslots, list(layout)
        # passes for the GPU: consecutive steps on at most FUSE slots; the steps with an xor in a
        # pass have the same xor (see the GPU kernel)
        self.passes = []
        for steps in self.inplace:
            passes, cur, slots, cx, nfac = [], [], set(), 0, 0
            for st in steps:
                if (len(slots | ({st[0]} - {-1})) > self.FUSE or (st[3] and cx and st[3] != cx)
                        or nfac + len(st[4]) > self.MAXFAC):
                    passes.append(cur)
                    cur, slots, cx, nfac = [], set(), 0, 0
                cur.append(st)
                slots |= {st[0]} - {-1}
                cx = cx or st[3]
                nfac += len(st[4])
            if cur:
                passes.append(cur)
            self.passes.append(passes)

        # the same steps as arrays for the C kernel
        steps, factors = [], []
        for col in self.inplace:
            for slot, new, drop, xor, fac in col:
                steps.append((max(slot, 0), 4 if slot < 0 else int(new) | int(drop) << 1, xor, len(factors), len(fac)))
                factors += [(q, mask, int(beta), int(delta)) for q, mask, beta, delta in fac]
        self.c_steps = np.array(steps, dtype=np.int64).reshape(-1, 5)
        self.c_factors = np.array(factors, dtype=np.int64).reshape(-1, 4)
        self.c_start = np.cumsum([0] + [len(col) for col in self.inplace]).astype(np.int64)

    FUSE = 4            # slots per GPU pass (measured: 3 and 5 are both slower)
    MAXFAC = 48         # factors per GPU pass

    def end_index(self, read):
        """Indices of the plain program at the last cut -> indices of the in-place vector."""
        out = np.zeros_like(read)
        for p, slot in enumerate(self.end):
            out |= ((read >> p) & 1) << slot
        return out


class _Sweep:
    """The sweep over the unrolled chain with early sums (the recut, for any f and g).

    The state after a number of new selectors:
      live     the selectors (column, y) that an unabsorbed qubit still reads, in order of creation;
      stored   those that are bits of the state index (position p = bit p);
      basis    {selector: (vector, code symmetry)}: the state index stands for a class of configurations of
               the live selectors modulo these vectors (sets of live selectors).  The selector that
               labels a vector is not stored; it is 0 in the representative of a class.
      done     the absorbed qubits (type, column, y).
    A qubit is absorbed as soon as all selectors that it reads exist, whatever its column.  A vector
    v of live selectors that every unabsorbed qubit reads an even number of times can be summed out
    at once: the weights of all later qubits are equal on x and x + v.  A selector that no qubit
    reads any more is the case of a single selector.  The vectors of the closed strings (code
    symmetry != 0) are in the basis from the start: this gives the block chain of the trivial sector.
    """

    def __init__(self, engine):
        self.e, self.code, self.w, self.Ly = engine, engine.code, engine.w, engine.code.Ly
        self.live = [(c, y, k) for c in range(self.w) for y in range(self.Ly) for k in range(engine.S)]
        self.stored = list(self.live)
        self.basis, self.done, self.first = {}, set(), self.w
        self.old, self.old_reads, self.all_reads = None, {}, {}
        self._reads = {}

    def copy(self):
        new = object.__new__(_Sweep)
        new.__dict__.update(self.__dict__)
        new.live, new.stored, new.done = list(self.live), list(self.stored), set(self.done)
        new.basis = {u: (set(v), rel) for u, (v, rel) in self.basis.items()}
        new.old_reads, new.all_reads = dict(self.old_reads), dict(self.all_reads)
        return new

    def reads(self, q):
        if q not in self._reads:
            self._reads[q] = self.e._reads_of(*q)
        return self._reads[q]

    def unabsorbed(self, c):
        return [(typ, cq, qy) for cq in range(self.first, c + self.w + 1) for typ in range(self.code.q)
                for qy in range(self.Ly) if (typ, cq, qy) not in self.done]

    def reduce(self, v):
        """v modulo the basis: a set of stored selectors, and the code symmetry that was added."""
        v, rel = set(v), 0
        for u in [u for u in v if u in self.basis]:
            v ^= self.basis[u][0]
            rel ^= self.basis[u][1]
        return v, rel

    def _mask(self, v):
        return sum(1 << self.stored.index(x) for x in v if x in self.stored)

    def _sum_out(self, v, rel, ops):
        """Sum over the direction v (stored selectors only): one of its selectors leaves the index."""
        u = max(v, key=self.stored.index)
        ops.append(('drop', self.stored.index(u), self._mask(v - {u})))
        self.stored.remove(u)
        for a, (va, ra) in list(self.basis.items()):
            if u in va:
                self.basis[a] = (va ^ v, ra ^ rel)
        self.basis[u] = (set(v), rel)

    def unit(self, c, y, k=0):
        """One new selector (the check k at column c, row y) and everything that it makes possible;
        returns the operations."""
        s, ops = (c, y, k), [('new',)]
        self.live.append(s)
        self.stored.append(s)
        for v, rel in self.basis.values():
            if rel and self.e._value(rel, s):
                v.add(s)
        have = set(self.live)
        for q in self.unabsorbed(c):
            if self.reads(q) <= have:
                qid = self.code.qubit(q[0], q[1] + self.e.xmin, q[2])
                ops.append(('factor', qid, self._mask(self.reads(q))))
                self.done.add(q)
                if self.old is not None:
                    assert qid not in self.old_reads
                    self.old_reads[qid] = self.reads(q) & self.old
                    self.all_reads[qid] = self.reads(q)
        left = self.unabsorbed(c)
        read = set().union(*[self.reads(q) for q in left]) if left else set()
        for x in [x for x in self.live if x not in read]:           # selectors that nothing reads any more
            if x in self.basis:
                v, rel = self.basis.pop(x)
                v = v - {x}
                if v:
                    self._sum_out(v, rel, ops)
                elif rel:
                    raise _NoRepresentatives
            else:
                ops.append(('drop', self.stored.index(x), 0))
                self.stored.remove(x)
                for v, _ in self.basis.values():
                    v.discard(x)
            self.live.remove(x)
        pos = {x: i for i, x in enumerate(self.live)}
        rows = [sum(1 << pos[x] for x in self.reads(q) if x in pos) for q in left]
        for z in gf2.nullspace(rows, len(self.live)):
            v, rel = self.reduce({x for x, i in pos.items() if z >> i & 1})
            if v:
                self._sum_out(v, rel, ops)
        return ops

    def snapshot(self, c):
        """The state relative to column c (equal snapshots: the sweep repeats from column to column)."""
        sh = lambda x: (x[0] - c,) + tuple(x[1:])  # noqa: E731
        return ([sh(x) for x in self.live], [sh(x) for x in self.stored],
                sorted((sh(u), sorted(sh(x) for x in v), rel) for u, (v, rel) in self.basis.items()),
                sorted((typ, cq - c, qy) for typ, cq, qy in self.unabsorbed(c)))


class TransferEngine:
    """backend:
        'cpu'    (default) the compiled C kernel if it was built, otherwise NumPy;
        'c'      the C kernel, error if it is missing;  'numpy'  pure NumPy;
        'cupy'   the GPU;  'auto'  the GPU if CuPy sees one, otherwise 'cpu'.
    dtype applies to all kernels (the C kernel is compiled for double and for float).
    threads: number of threads of the C kernel (default: all cores).
    recut: build the programs with early sums (see the module docstring); falls back to the cut
        between two columns, with ``self.recut`` False, on tori shorter than w + 2 columns.
    generated (GPU): True (default) compiles one kernel for every different pass of a program, which is
        the fastest and costs 3 to 11 s at the first call of a program; False uses one kernel that
        reads the passes from arrays and is compiled once, which is better for many small codes.
    rescale_every (GPU): the vector is rescaled after every this many columns (default 1).  Fewer
        rescalings save a pass over the vector each (8 to 14% for the gross code with 4); the results
        then differ in the last digits of float32.  If a value overflows or all row vectors of a shot
        underflow, the call is repeated with a rescaling after every column.
    in_place (NumPy): run the in-place form of the program step by step from its definition; slow,
        the reference for the C and GPU kernels in the tests.
    """

    def __init__(self, code, backend='cpu', dtype='float64', max_bytes=2 ** 30, threads=None, in_place=False,
                 recut=False, generated=True, rescale_every=1):
        self.code = code
        self.in_place = in_place
        self.generated = bool(generated)
        self.rescale_every = max(1, int(rescale_every))
        if backend == 'c' and _ckernel is None:
            raise RuntimeError('the C kernel is not built; run "python setup.py build_ext --inplace"')
        self.xp = get_xp('numpy' if backend in ('cpu', 'c') else backend)
        self.use_c = _ckernel is not None and self.xp is np and backend != 'numpy'
        self.threads = threads or os.cpu_count() or 1
        self._pool = None
        self._cache = {}
        self.dtype = np.dtype(dtype)
        # complex weights (coherent errors, the amplitudes alpha_h): NumPy and CuPy kernels only
        self.is_complex = np.issubdtype(self.dtype, np.complexfloating)
        if self.is_complex:
            if self.use_c:
                warnings.warn('complex weights: the C kernel has no complex arithmetic, the NumPy kernel is used '
                              '(slow; use backend="cupy" for sampling)', stacklevel=3)
            self.use_c = False
        self.max_bytes = max_bytes
        self.S = code.s                    # X checks per cell: selectors per cell
        xs = [t[0] for a in range(code.q) for k in range(code.s) for t in code.support(a, k)]
        self.xmin, self.w = min(xs), max(xs) - min(xs)
        self.nwin = self.w * code.Ly * self.S
        self.recut = bool(recut) and self._recut()
        if self.recut:
            return
        self.program = self._build_program(None)
        self.peak = self.program.peak
        # strings as {bit of the cut: code symmetry}: every independent string is paired with one selector of
        # the cut that it flips and that no other of these strings flips.  The representative of an
        # orbit is its state in which these selectors are all 0
        self._strings = self._dual_strings()
        try:
            self.sector_program, self._sector_end = self._build_program(self._strings)
        except _NoRepresentatives:         # not expected for f, g without a common factor
            self.sector_program = None

    # ------------------------------------------------------------ selectors, strings
    def _value(self, f, var):
        """Value of the selector field f (bit k N + cell over the selectors) on the selector
        var = (column, y, k); columns are counted along the unrolled chain."""
        code = self.code
        return f >> (var[2] * code.N + (var[0] % code.Lx) * code.Ly + var[1]) & 1

    def _cut_bit(self, var):
        """Bit of the cut between two columns for the selector (c, y, k), c < w."""
        return (var[0] * self.code.Ly + var[1]) * self.S + var[2]

    def _cut_var(self, b):
        return (b // (self.code.Ly * self.S), (b // self.S) % self.code.Ly, b % self.S)

    def _cut_vars(self):
        return [(c, y, k) for c in range(self.w) for y in range(self.code.Ly) for k in range(self.S)]

    def _reads_of(self, typ, c, qy):
        """The selectors (column, y, k) that the qubit ``typ`` of column c (engine columns), row qy reads."""
        out = set()
        for k in range(self.S):
            for tx, ty in self.code.support(typ, k):
                out ^= {(c - (tx - self.xmin), (qy - ty) % self.code.Ly, k)}
        return frozenset(out)

    def _on_cut(self, f):
        """Restriction of a code symmetry to the cut between two columns (bits ``_cut_bit``)."""
        return sum(self._value(f, v) << self._cut_bit(v) for v in self._cut_vars())

    def _dual_strings(self):
        piv = {}                                        # bit of the cut -> (kappa, code symmetry)
        for f in self.code.code_symmetries:
            k = self._on_cut(f)
            for c, (kc, fc) in piv.items():
                if k >> c & 1:
                    k, f = k ^ kc, f ^ fc
            if k:
                c = k.bit_length() - 1
                for a, (ka, fa) in list(piv.items()):
                    if ka >> c & 1:
                        piv[a] = (ka ^ k, fa ^ f)
                piv[c] = (k, f)
        return {c: f for c, (k, f) in piv.items()}

    def string_flips(self):
        """kappa_mu: the flips of the cut by the independent closed strings (Sec. IV B)."""
        if self.recut:
            return list(self._kappa.values())
        return [self._on_cut(f) for f in self._strings.values()]

    def representatives(self):
        """One basis state of the cut from every orbit of the strings (numpy int64 array)."""
        free = [b for b in range(self.nwin) if b not in self._strings]
        a = np.arange(1 << len(free), dtype=np.int64)
        out = np.zeros_like(a)
        for j, b in enumerate(free):
            out |= (a >> j & 1) << b
        return out

    @property
    def start_vectors(self):
        """The number of row vectors that ``traces`` propagates for one chain."""
        if self.recut and len(self._orbit[1]) > 1:
            return 1 << (self.nwin - len(self._orbit[0]))
        return 1 << (self.nwin - len(self._strings))

    def string_logical(self, kappa):
        """l(m): the qubits (bit mask) on which the string with the flip kappa acts as X (Sec. III C).

        The string sits on the cut where the chain starts; the qubits next to the cut read the
        selectors on its left through the string.  For a closed string this is a logical operator
        winding around the cut direction, and Tr(Gamma M) is the overlap Z(r + l(m)).
        """
        code, w, d = self.code, self.w, 0
        if self.recut:
            # the qubits that read the selectors of the first cut through the string an odd number of times
            rel = 0
            for b in self._strings:
                if kappa >> b & 1:
                    rel, kappa = rel ^ self._strings[b], kappa ^ self._kappa[b]
            if kappa:
                raise ValueError('not the flip of a closed string')
            return sum(1 << q for q, old in self._old_reads.items() if sum(self._value(rel, x) for x in old) & 1)
        # Tr(Gamma M) sums over the selectors of the unrolled chain with c(j + Lx) = c(j) + lambda(j) for
        # the columns j of the cut.  With the columns from w on as they are, the column j < w is flipped
        # once for every period between it and them: ceil((w - j) / Lx) times, which is once unless the
        # torus is shorter than the cut (Lx < w), where a selector is on the cut more than once
        for c in range(w, min(2 * w, code.Lx + w)):
            qx = c + self.xmin
            for typ in range(code.q):
                for qy in range(code.Ly):
                    for v in self._reads_of(typ, c, qy):
                        if v[0] < w and kappa >> self._cut_bit(v) & 1 and -((v[0] - w) // code.Lx) & 1:
                            d ^= 1 << code.qubit(typ, qx, qy)
        return d

    # ------------------------------------------------------------ programs
    def _recut(self):
        """Programs of the sweep with early sums (_Sweep), started where the state index is shortest.

        Returns False, and leaves the engine untouched, if the torus is too short for it or the
        sweep does not repeat from column to column.
        """
        code, w, Ly = self.code, self.w, self.code.Ly
        if code.Lx < w + 2:
            return False
        U = [(y, k) for y in range(Ly) for k in range(self.S)]     # the new selectors of one column
        sw, c, snaps = _Sweep(self), w, []
        while True:                                 # until the sweep repeats
            for y, k in U:
                sw.unit(c, y, k)
            snaps.append(sw.snapshot(c))
            c += 1
            if len(snaps) > 1 and snaps[-1] == snaps[-2]:
                break
            if c > 6 * w + 8:
                return False
        sizes = []
        probe = sw.copy()
        for y, k in U:
            probe.unit(c, y, k)
            sizes.append(len(probe.stored))
        y0 = int(np.argmin(sizes))
        for y, k in U[:y0 + 1]:
            sw.unit(c, y, k)
        units = [(c + (y0 + 1 + i) // len(U),) + U[(y0 + 1 + i) % len(U)] for i in range(code.Lx * len(U))]

        def program(start):
            run = start.copy()
            run.old, run.old_reads, run.all_reads = set(run.live), {}, {}
            columns, peak = [], len(run.stored)
            for i in range(code.Lx):
                ops = []
                for u in units[i * len(U):(i + 1) * len(U)]:
                    ops += run.unit(*u)
                    peak = max(peak, len(run.stored) + 1)
                columns.append(ops)
            assert len(run.old_reads) == code.n
            return Program(columns, len(start.stored), peak), run

        home = lambda x: (x[0] - code.Lx,) + tuple(x[1:])  # noqa: E731
        self.program, end = program(sw)
        if end.snapshot(c + code.Lx) != sw.snapshot(c):
            return False
        self.peak = self.program.peak
        self._old_reads = end.old_reads
        self.nwin = len(sw.stored)
        # strings: the code symmetries on the first cut, modulo the vectors of the early sums
        piv = {}
        for f in code.code_symmetries:
            k = sw._mask(sw.reduce({x for x in sw.live if self._value(f, x)})[0])
            for b, (kb, fb) in piv.items():
                if k >> b & 1:
                    k, f = k ^ kb, f ^ fb
            if k:
                b = k.bit_length() - 1
                for a, (ka, fa) in list(piv.items()):
                    if ka >> b & 1:
                        piv[a] = (ka ^ k, fa ^ f)
                piv[b] = (k, f)
        self._strings = {b: f for b, (k, f) in piv.items()}
        self._kappa = {b: k for b, (k, f) in piv.items()}
        # open code symmetries (not in the paper): fields f on the selectors of one period (those of the first cut and the
        # new ones) that every qubit of the period reads an even number of times.  Adding f to all
        # selectors changes no weight, so <nu + a| M |nu' + b> = <nu| M |nu'>, with a and b the
        # restrictions of f to the first and to the last cut.  A code symmetry of the torus has a = b
        # and is a closed string; for the others, summing the diagonal elements over an orbit
        # nu + a gives sum_f <nu| M |nu + a + b>: one start vector per orbit of all a is enough,
        # read at the flips delta = a + b (see ``traces``)
        universe = sw.live + [x for x in end.live if x not in sw.live]
        universe += [x for u in units for x in [u] if x not in universe]
        upos = {x: i for i, x in enumerate(universe)}
        rows = [sum(1 << upos[x] for x in reads) for reads in end.all_reads.values()]
        self._open = []
        for z in gf2.nullspace(rows, len(universe)):
            a = {x for x in sw.live if z >> upos[x] & 1}
            b = {home(x) for x in end.live if z >> upos[x] & 1}
            self._open.append((a, a ^ b))
        self._orbit = self._orbits(sw, lambda d: sw._mask(sw.reduce(d)[0]))
        # the trivial sector: the vectors of the strings are in the basis from the start
        sec = sw.copy()
        for b, (k, f) in piv.items():
            u, v = sw.stored[b], {sw.stored[i] for i in range(self.nwin) if k >> i & 1}
            for a, (va, ra) in list(sec.basis.items()):
                if u in va:
                    sec.basis[a] = (va ^ v, ra ^ f)
            sec.basis[u] = (v, f)
        sec.stored = [x for i, x in enumerate(sw.stored) if i not in piv]
        try:
            self.sector_program, end = program(sec)
        except _NoRepresentatives:
            self.sector_program = None
            return True
        # where the diagonal element of a start index is read: the same configuration, as a class
        # modulo the vectors at the end.  These tables have 2^(bits of the block) entries, so they are
        # built only when the trivial sector is first used (``direction='auto'`` builds the engines of
        # both senses of the sweep and keeps one; the other may have a much wider cut)
        self._sector_orbit_args = (sec, end, home)
        self._sector_orbit_cache = None
        return True

    @property
    def _sector_orbit(self):
        if self._sector_orbit_cache is None:
            self._sector_orbit_cache = self._build_sector_orbit(*self._sector_orbit_args)
        return self._sector_orbit_cache

    def _build_sector_orbit(self, sec, end, home):
        pos = {home(x): i for i, x in enumerate(end.live)}
        if len(end.live) > 62:
            raise MemoryError('the block of the trivial sector is too wide (more than 62 live selectors)')
        start = np.arange(1 << len(sec.stored), dtype=np.int64)

        def at_end(x0):
            x0 = np.asarray(x0, dtype=np.int64)
            x = x0.copy()
            for u, (v, _) in end.basis.items():
                x ^= (x0 >> pos[home(u)] & 1) * sum(1 << pos[home(a)] for a in v)
            out = np.zeros_like(x0)
            for i, a in enumerate(end.stored):
                out |= (x >> pos[home(a)] & 1) << i
            return out

        x0 = np.zeros_like(start)
        for i, x in enumerate(sec.stored):
            x0 |= (start >> i & 1) << pos[x]
        read = at_end(x0)
        pivots, deltas, factor = self._orbits(sec, lambda d: int(at_end(sum(1 << pos[x] for x in d))))
        keep = np.ones(len(start), dtype=bool)
        for b in pivots:
            keep &= (start >> b & 1) == 0
        return start[keep], read[keep], np.array(deltas, dtype=np.int64), factor

    def _orbits(self, state, flip):
        """The orbits of the first restrictions a of the open code symmetries, for the start state ``state``
        of a program: (bits that are 0 in the representative of an orbit, the different flips
        delta at which a start vector is read, the number of open code symmetries that give the same delta).
        ``flip`` maps the configuration a + b to the flip of the index at the end."""
        piv = {}
        for a, d in self._open:
            k, d = state._mask(state.reduce(a)[0]), set(d)
            for b, (kb, db) in piv.items():
                if k >> b & 1:
                    k, d = k ^ kb, d ^ db
            if k:
                b = k.bit_length() - 1
                for c, (kc, dc) in list(piv.items()):
                    if kc >> b & 1:
                        piv[c] = (kc ^ k, dc ^ d)
                piv[b] = (k, d)
        span, deltas = gf2.Span(), [0]
        for _, d in piv.values():
            x = flip(d)
            if x and span.add(x) is not None:
                deltas += [y ^ x for y in deltas]
        return sorted(piv), deltas, 2 ** len(piv) // len(deltas)

    def traces(self, r, t=None, kappas=(0,), minplus=False):
        """sum_nu <nu| M |nu + kappa> for every flip kappa, nu over one representative of every orbit
        of the closed strings: ``run(r, t, self.representatives(), kappas)``.  With the recut it is
        computed from fewer start vectors, one per orbit of the open code symmetries as well (see _recut)."""
        if not self.recut or len(self._orbit[1]) == 1:
            return self.run(r, t, self.representatives(), kappas, minplus=minplus)
        pivots, deltas, factor = self._orbit
        nus = np.arange(1 << self.nwin, dtype=np.int64)
        for b in pivots:
            nus = nus[(nus >> b & 1) == 0]
        kappas = np.asarray(kappas, dtype=np.int64)
        flips = (kappas[:, None] ^ np.array(deltas, dtype=np.int64)[None, :]).ravel()
        vals, scale = self._execute(self.program, r, t, nus, nus[:, None] ^ flips[None, :], minplus)
        vals = vals.reshape(vals.shape[:-1] + (len(kappas), len(deltas)))
        if minplus:
            return vals.min(axis=-1), scale
        return vals.sum(axis=-1) * (factor / 2.0 ** len(self._strings)), scale

    def _build_program(self, strings):
        """The program of the chain (strings = None) or of the block chain of the trivial sector.

        A live selector is (column, y), columns counted along the unrolled chain; position p of the
        list ``stored`` is bit p of the state index.  For the full chain all live selectors are
        stored.  For the trivial sector the vector lives on the representatives of the orbits (Sec. IV B):
        the states in which one chosen selector per string is 0.  These selectors are not stored, and
        a qubit that reads one of them simply does not see it.  When such a selector has to be summed
        out, another selector u on which its string acts takes its place.  A state in which the old
        selector is 1 is moved to the representative of its orbit by that string, which sets u = 1 and
        flips the other stored selectors on which it acts: a drop at the position of u with an xor.
        """
        code, w, Ly = self.code, self.w, self.code.Ly
        live = self._cut_vars()
        basis = {} if strings is None else {self._cut_var(b): f for b, f in strings.items()}
        stored = [v for v in live if v not in basis]
        bits, peak, columns = len(stored), len(stored), []
        for c in range(w, code.Lx + w):
            pending = [(code.qubit(typ, c + self.xmin, qy), set(self._reads_of(typ, c, qy)))
                       for typ in range(code.q) for qy in range(Ly)]
            ops = []
            for y, k in [(y, k) for y in range(Ly) for k in range(self.S)]:
                live.append((c, y, k))
                stored.append((c, y, k))
                ops.append(('new',))
                peak = max(peak, len(stored))
                for q, reads in [f for f in pending if f[1] <= set(live)]:
                    ops.append(('factor', q, sum(1 << stored.index(v) for v in reads if v in stored)))
                    pending.remove((q, reads))
                for v in [v for v in live if v[0] == c - w and not any(v in f[1] for f in pending)]:
                    live.remove(v)
                    if v in stored:
                        ops.append(('drop', stored.index(v), 0))
                        stored.remove(v)
                        continue
                    f = basis.pop(v)
                    on = [u for u in stored if self._value(f, u)]
                    if not on:
                        raise _NoRepresentatives
                    u = on[-1]
                    ops.append(('drop', stored.index(u), sum(1 << stored.index(x) for x in on[:-1])))
                    stored.remove(u)
                    for a in basis:
                        if self._value(basis[a], u):
                            basis[a] ^= f
                    basis[u] = f
            assert not pending
            columns.append(ops)
        home = lambda v: (v[0] - code.Lx,) + tuple(v[1:])  # noqa: E731     the cut after Lx columns is the first cut
        if strings is None:
            assert [home(v) for v in stored] == self._cut_vars()
            return Program(columns, bits, peak)
        end = ([home(v) for v in stored], {home(v): f for v, f in basis.items()})
        return Program(columns, bits, peak), end

    def _sector_indices(self, nus):
        """For the representatives nu: where the block chain starts and where the diagonal element is read.

        At the start the stored selectors are those of the cut without the selectors that are 0 in
        every representative.  At the end other selectors have taken their place, so nu is first
        moved by the strings to the representative of its orbit in the final choice.
        """
        pos = self._cut_bit
        # the sum starts from an array: no selector may be left (every bit of the cut paired with a string)
        pack = lambda x, order: sum((((x >> pos(v)) & 1) << k for k, v in enumerate(order)), np.zeros_like(x))  # noqa: E731
        start = [v for v in self._cut_vars() if pos(v) not in self._strings]
        stored, basis = self._sector_end
        x = nus.copy()
        for v, f in basis.items():
            x ^= ((nus >> pos(v)) & 1) * self._on_cut(f)
        return pack(nus, start), pack(x, stored)

    # ------------------------------------------------------------ public entry points
    def run(self, r, t=None, nus=None, kappas=(0,), minplus=False):
        """sum_nu <nu| M |nu + kappa> for every flip kappa, nu over ``nus`` (default: all basis states).

        r      0/1 array over qubits (the error that caps the chain), or a batch (shots, n).
        t      array of p_q / (1 - p_q): a qubit has weight 1 if it is not flipped and t_q if it is,
               so the values are those of Eq. (15) divided by prod_q (1 - p_q).  Not used for minplus.
        Returns (values, log_scale): values (one per kappa; one row per shot for a batch) are to be
        multiplied by exp(log_scale).  The vector is rescaled after every column, so float32 does
        not underflow; log_scale is 0 for minplus.
        """
        nus = np.arange(1 << self.nwin, dtype=np.int64) if nus is None else np.asarray(nus, dtype=np.int64)
        kappas = np.asarray(kappas, dtype=np.int64)
        return self._execute(self.program, r, t, nus, nus[:, None] ^ kappas[None, :], minplus)

    def trivial_sector_trace(self, r, t):
        """Tr M_{chi=0} of the chain capped with r, in the normalisation of ``run``:
        the sum of sum_nu <nu| M |nu + kappa> over all strings kappa, nu over the representatives.
        Returns (value, log_scale), or arrays for a batch r of shape (shots, n).
        """
        if self.sector_program is None:
            raise RuntimeError('no block of the trivial sector for this code')
        if self.recut:
            start, read, deltas, factor = self._sector_orbit
            vals, scale = self._execute(self.sector_program, r, t, start, read[:, None] ^ deltas[None, :], False)
            return (vals.sum(axis=-1) * factor, scale)
        start, read = self._sector_indices(self.representatives())
        vals, scale = self._execute(self.sector_program, r, t, start, read[:, None], False)
        return (vals[..., 0], scale)

    def _execute(self, program, r, t, start, read, minplus):
        r = np.asarray(r, dtype=np.int64)
        batch = np.atleast_2d(r)
        if self.xp is not np:
            out, ref = self._run_gpu(program, batch, t, start, read, minplus)
        else:
            one = self._run_c if self.use_c else self._run_numpy_in_place if self.in_place else self._run_numpy
            res = [one(program, e, t, start, read, minplus) for e in batch]
            out, ref = np.array([v for v, _ in res]), np.array([s for _, s in res])
        return (out, ref) if r.ndim == 2 else (out[0], float(ref[0]))

    # ------------------------------------------------------------ NumPy kernel
    def _sign(self, mask, L):
        """(-1)^(parity of the bits of the index selected by mask), for all 2^L indices."""
        key = (mask, L)
        if key in self._cache:
            return self._cache[key]
        v = np.ones(1, dtype=np.int8)
        for pos in range(L):
            v = np.concatenate([v, -v if mask >> pos & 1 else v])
        if len(self._cache) < 64:
            self._cache[key] = v
        return v

    def _run_numpy(self, program, r, t, start, read, minplus):
        acc = np.complex128 if self.is_complex else np.float64
        out = np.full(read.shape[1], np.inf) if minplus else np.zeros(read.shape[1], dtype=acc)
        ref = None                       # log scale of ``out``, fixed by the first chunk
        nb = max(1, self.max_bytes // (3 * self.dtype.itemsize << program.peak))
        for s in range(0, len(start), nb):
            m = len(start[s:s + nb])
            log_scale = 0.0
            psi = np.full((m, 1 << program.bits), np.inf if minplus else 0, dtype=self.dtype)
            psi[np.arange(m), start[s:s + nb]] = 0 if minplus else 1
            for ops in program.columns:
                for op in ops:
                    if op[0] == 'new':
                        psi = np.concatenate([psi, psi], axis=1)
                    elif op[0] == 'factor':
                        q = op[1]
                        sg = self._sign(op[2], psi.shape[1].bit_length() - 1)
                        if minplus:      # weight 1 where (parity + r_q) is odd
                            psi += (sg < 0) if not r[q] else (sg > 0)
                        else:            # weight 1 where (parity + r_q) is even, t_q where it is odd
                            c0, c1 = (1 + t[q]) / 2, (1 - t[q]) / 2 * (1 - 2 * r[q])
                            psi *= (c0 + c1 * sg.astype(self.dtype)).astype(self.dtype)
                    else:
                        pos, xor = op[1], op[2]
                        psi = psi.reshape(m, -1, 2, 1 << pos)
                        a, b = psi[:, :, 0, :].reshape(m, -1), psi[:, :, 1, :].reshape(m, -1)
                        if xor:          # xor in the layout without the bit at pos
                            x = (xor >> (pos + 1) << pos) | (xor & ((1 << pos) - 1))
                            b = b[:, np.arange(b.shape[1]) ^ x]
                        psi = np.minimum(a, b) if minplus else a + b
                if not minplus:
                    top = float(np.abs(psi).max() if self.is_complex else psi.max())
                    if top > 0:
                        psi /= top
                        log_scale += np.log(top)
            vals = np.take_along_axis(psi, read[s:s + nb], axis=1)
            if minplus:
                out = np.minimum(out, vals.min(axis=0).astype(np.float64))
            else:
                ref = log_scale if ref is None else ref
                out += vals.sum(axis=0, dtype=acc) * np.exp(log_scale - ref)
        return out, (ref or 0.0)

    def _run_numpy_in_place(self, program, r, t, start, read, minplus):
        """The in-place form, step by step from its definition.  Slow; the reference for the GPU kernel."""
        n = 1 << program.slots
        idx = np.arange(n, dtype=np.int64)
        m = len(start)
        psi = np.full((m, n), np.inf if minplus else 0.0, dtype=np.complex128 if self.is_complex else np.float64)
        psi[np.arange(m), start] = 0 if minplus else 1
        scale = 0.0
        for steps in program.inplace:
            for slot, new, drop, xor, factors in steps:
                if slot < 0:                    # out[j] = in[j] w(j, 0) + in[j ^ xor] w(j ^ xor, 1)
                    acc = None
                    for b, src in enumerate((idx, idx ^ xor)):
                        w = np.zeros(n) if minplus else np.ones(n)
                        for q, mask, beta, delta in factors:
                            par = (np.bitwise_count(src & mask) & 1) ^ (b & beta) ^ int(r[q])
                            w = w + par if minplus else w * np.where(par, t[q], 1.0)
                        term = psi[:, src] + w if minplus else psi[:, src] * w
                        acc = term if acc is None else np.minimum(acc, term) if minplus else acc + term
                    psi = acc
                    continue
                bit = 1 << slot
                i0 = idx[idx & bit == 0]
                terms = [(i0, i0)] + ([((i0 | bit) ^ xor, i0 ^ xor)] if drop else [])    # (source, its other bits)
                out = np.full_like(psi, np.inf if minplus else 0.0)
                for b in (0, 1) if new else (0,):
                    acc = None
                    for d, (src, ctx) in enumerate(terms):
                        w = np.zeros(len(i0)) if minplus else np.ones(len(i0))
                        for q, mask, beta, delta in factors:
                            par = (np.bitwise_count(ctx & mask) & 1) ^ (b & beta) ^ (d & delta) ^ int(r[q])
                            w = w + par if minplus else w * np.where(par, t[q], 1.0)
                        term = psi[:, src] + w if minplus else psi[:, src] * w
                        acc = term if acc is None else np.minimum(acc, term) if minplus else acc + term
                    out[:, i0 | (b << slot)] = acc
                psi = out
            if not minplus:
                top = float(np.abs(psi).max() if self.is_complex else psi.max())
                if top > 0:
                    psi /= top
                    scale += np.log(top)
        vals = np.take_along_axis(psi, program.end_index(read), axis=1)
        return (vals.min(axis=0), 0.0) if minplus else (vals.sum(axis=0), scale)

    # ------------------------------------------------------------ C kernel
    def _run_c(self, program, r, t, start, read, minplus):
        """One row vector at a time, in parallel threads."""
        n = self.code.n
        rr = np.ascontiguousarray(r, dtype=np.uint8)
        tt = np.ones(n) if t is None else np.ascontiguousarray(t, dtype=np.float64)
        start, read = np.ascontiguousarray(start), np.ascontiguousarray(program.end_index(read))
        vals, logs = np.empty(read.shape), np.empty(len(start))
        # a thread is only worth starting for about 2^15 vector entries of work
        threads = max(1, min(self.threads, len(start), self.max_bytes // (self.dtype.itemsize << program.slots) or 1,
                             (len(start) << program.slots) >> 15))
        cuts = np.linspace(0, len(start), threads + 1).astype(int)

        def work(i):
            a, b = cuts[i], cuts[i + 1]
            _ckernel.run(program.c_steps, program.c_start, program.c_factors, rr, tt, start[a:b], read[a:b],
                         vals[a:b], logs[a:b], program.slots, program.bits, int(minplus),
                         int(self.dtype == np.float32))

        if threads == 1:
            work(0)
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self.threads)
            list(self._pool.map(work, range(threads)))
        if minplus:
            return vals.min(axis=0), 0.0
        ref = float(logs.max())
        return (vals * np.exp(logs - ref)[:, None]).sum(axis=0), ref

    # ------------------------------------------------------------ GPU kernel: in place, batched shots
    # One pass applies consecutive steps on at most Program.FUSE slots.  A thread owns the entries
    # that differ only in these slots, loads them, applies the steps one after another and stores
    # them back.  If steps of the pass have an xor X, the thread also owns the entries moved by X:
    # the part of X outside the slots of the pass is one more direction of the block (bit K - 1 of
    # the local index), and `xl` is X as a local index.  Such a step,
    #     out[i] = in[i] m(i) + in[(i | bit) ^ X] m(i ^ X),
    # updates the four entries i, i ^ X, with the bit 0 and 1, together.
    #
    # The 2 x 2 matrix of a step is read from a table.  The factors of a step are put in groups of at
    # most GROUP; for a group, `code` has one bit per factor, the parity of the bits that the factor
    # reads, and the table holds, per shot, the four products  prod_f w_f[code_f ^ (b & beta_f) ^
    # (d & delta_f)]  at  wt[shot][offset + 4 code + 2 b + d]  (built in _weight_tables).  The code
    # is that of base, from the masks fm of the factors, xor that of the local index, from lc.
    #   st   per step: local bit, flags (1 new, 2 sum over the old selector, 4 xor, 8 the step without
    #        a slot of Program._in_place), first group, groups;
    #   grp  per group: first factor, number of factors, offset of its table.
    # The entries are multiplied by inv[row] when they are loaded (the rescaling of the last column).
    # The vector is zero where a free slot is 1, so a pass leaves these entries out: `owned` holds,
    # besides the bits of the block, the free slots that the pass does not use.
    GROUP = 6
    _CUDA = r"""
    %(INCLUDE)s
    #define T %(T)s
    #define MUL(a, b) %(MUL)s
    #define ADD(a, b) %(ADD)s
    #define SCALED(a, s) %(SCALED)s
    #define ONE (T(%(ONE)s))
    #define ZERO (T(%(ZERO)s))
    #define KMAX %(K)d
    #define GMAX 4
    extern "C" __global__ void steps(T* v, const T* wt, const int* shot, const int* st, const int* grp,
            const unsigned int* fm, const unsigned char* lc, const unsigned int* pat, const int* opos, const T* inv,
            int P, int K, int S, int TT, int NO, unsigned int xl, int freebits, long long count) {
        long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= count) return;
        long long row = t >> freebits;
        unsigned int base = (unsigned int)(t & ((1LL << freebits) - 1));
        for (int j = 0; j < NO; j++) {              // a 0 at every owned position, lowest first
            unsigned int low = (1u << opos[j]) - 1;
            base = ((base & ~low) << 1) | (base & low);
        }
        T* x = v + (row << P);
        const T* ww = wt + (long long)shot[row] * TT;
        const T sc = inv[row];
        int n = 1 << K;
        T a[1 << KMAX];                            // pat[i]: the offset of local index i; the xor
        for (int i = 0; i < n; i++) a[i] = SCALED(x[base ^ pat[i]], sc);    // direction can meet bits of base
        for (int s = 0; s < S; s++) {
            int bit = 1 << st[4 * s], flags = st[4 * s + 1], g0 = st[4 * s + 2], ng = st[4 * s + 3];
            const T* tab[GMAX];                    // the table of each group, at the code of base
            const unsigned char* loc[GMAX];
            int cod[GMAX];
            for (int g = 0; g < ng; g++) {
                const int* d = grp + 3 * (g0 + g);
                int code = 0;
                for (int f = 0; f < d[1]; f++) code |= (__popc(base & fm[d[0] + f]) & 1) << f;
                tab[g] = ww + d[2];
                loc[g] = lc + ((long long)(g0 + g) << KMAX);
                cod[g] = code;
            }
            if (flags & 8) {                        // no slot: the pairs (A, A ^ X), new selector 0 and 1
                int lowx = xl & (-(int)xl);
                for (int A = 0; A < n; A++) {
                    if (A & lowx) continue;
                    int B = A ^ (int)xl;
                    T mA0 = ONE, mA1 = ONE, mB0 = ONE, mB1 = ONE;
                    for (int g = 0; g < ng; g++) {
                        const T* qa = tab[g] + 4 * (cod[g] ^ loc[g][A]);
                        const T* qb = tab[g] + 4 * (cod[g] ^ loc[g][B]);
                        mA0 = MUL(mA0, qa[0]); mA1 = MUL(mA1, qa[2]); mB0 = MUL(mB0, qb[0]); mB1 = MUL(mB1, qb[2]);
                    }
                    T a0 = a[A], b0 = a[B];
                    a[A] = ADD(MUL(a0, mA0), MUL(b0, mB1));
                    a[B] = ADD(MUL(b0, mB0), MUL(a0, mA1));
                }
            } else if (!(flags & 4)) {
                for (int i = 0; i < n; i++) {
                    if (i & bit) continue;
                    T m00 = ONE, m01 = ONE, m10 = ONE, m11 = ONE;
                    for (int g = 0; g < ng; g++) {
                        const T* q = tab[g] + 4 * (cod[g] ^ loc[g][i]);
                        m00 = MUL(m00, q[0]); m01 = MUL(m01, q[1]); m10 = MUL(m10, q[2]); m11 = MUL(m11, q[3]);
                    }
                    T lo = a[i], hi = a[i | bit];
                    T keep = (flags & 2) ? ADD(MUL(lo, m00), MUL(hi, m01)) : MUL(lo, m00);
                    a[i | bit] = (flags & 1) ? ((flags & 2) ? ADD(MUL(lo, m10), MUL(hi, m11)) : MUL(lo, m10)) : ZERO;
                    a[i] = keep;
                }
            } else {
                int lowx = xl & (-(int)xl);
                for (int A = 0; A < n; A++) {
                    if ((A & bit) || (A & lowx)) continue;
                    int B = A ^ (int)xl;
                    T mA[4] = {ONE, ONE, ONE, ONE}, mB[4] = {ONE, ONE, ONE, ONE};        // index 2 b + d
                    for (int g = 0; g < ng; g++) {
                        const T* qa = tab[g] + 4 * (cod[g] ^ loc[g][A]);
                        const T* qb = tab[g] + 4 * (cod[g] ^ loc[g][B]);
                        for (int c = 0; c < 4; c++) { mA[c] = MUL(mA[c], qa[c]); mB[c] = MUL(mB[c], qb[c]); }
                    }
                    T a0 = a[A], a1 = a[A | bit], b0 = a[B], b1 = a[B | bit];
                    a[A] = (flags & 2) ? ADD(MUL(a0, mA[0]), MUL(b1, mB[1])) : MUL(a0, mA[0]);
                    a[B] = (flags & 2) ? ADD(MUL(b0, mB[0]), MUL(a1, mA[1])) : MUL(b0, mB[0]);
                    a[A | bit] = !(flags & 1) ? ZERO : (flags & 2) ? ADD(MUL(a0, mA[2]), MUL(b1, mB[3])) : MUL(a0, mA[2]);
                    a[B | bit] = !(flags & 1) ? ZERO : (flags & 2) ? ADD(MUL(b0, mB[2]), MUL(a1, mA[3])) : MUL(b0, mB[2]);
                }
            }
        }
        for (int i = 0; i < n; i++) x[base ^ pat[i]] = a[i];
    }
    """

    # The kernel above reads the description of a pass from arrays (``generated=False``).  With
    # ``generated=True``, one kernel is compiled for every different pass of a program instead, with the
    # description as constants, so that the compiler unrolls the loops over steps, groups and entries
    # (CuPy keeps the compiled module on disk).  `tb` is the offset of the first table of the pass, so
    # that the passes of different columns share a kernel when only their qubits differ.
    _HEAD = _CUDA[:_CUDA.index('extern "C"')]
    _BODY = _CUDA[_CUDA.index('long long t = '):_CUDA.rindex('}')]

    def _macros(self, minplus):
        real = {np.dtype(np.float32): 'float', np.dtype(np.float64): 'double',
                np.dtype(np.complex64): 'complex<float>', np.dtype(np.complex128): 'complex<double>'}[self.dtype]
        sub = dict(T=real, K=Program.FUSE + 1, INCLUDE='#include <cupy/complex.cuh>' if self.is_complex else '',
                   MUL='((a) + (b))' if minplus else '((a) * (b))',
                   ADD='((a) < (b) ? (a) : (b))' if minplus else '((a) + (b))',
                   SCALED='(a)' if minplus else '((a) * (s))',
                   ONE='0' if minplus else '1', ZERO='0')
        if minplus:           # + infinity without a header: the IEEE bit pattern
            sub['ZERO'] = ('__int_as_float(0x7f800000)' if self.dtype == np.float32
                           else '__longlong_as_double(0x7ff0000000000000LL)')
        return sub

    def _gpu_kernels(self, minplus):
        key = ('kernels', minplus)
        if key not in self._cache:
            mod = self.xp.RawModule(code=self._CUDA % self._macros(minplus))
            self._cache[key] = mod.get_function('steps')
        return self._cache[key]

    def _gpu_generated(self, program, minplus):
        """For every pass of the program, in order: its kernel and the offset of its first table."""
        key = ('generated', id(program), minplus)
        if key in self._cache:
            return self._cache[key]
        columns, _ = self._gpu_passes(program)
        to_np = lambda a: to_numpy(a).tolist()  # noqa: E731
        arr = lambda typ, name, vals: f'const {typ} {name}[{len(vals)}] = {{{", ".join(map(str, vals))}}};'  # noqa: E731
        names, src, out = {}, [self._HEAD % self._macros(minplus)], []
        for col in columns:
            for ps in col:
                grp = np.array(to_np(ps['grp'])).reshape(-1, 3)
                tb = int(grp[:, 2].min())
                grp[:, 2] -= tb
                consts = '\n        '.join([
                    arr('int', 'st', to_np(ps['st'])), arr('int', 'grp', grp.ravel().tolist()),
                    arr('unsigned int', 'fm', to_np(ps['fm'])), arr('unsigned char', 'lc', to_np(ps['lc'])),
                    arr('unsigned int', 'pat', to_np(ps['pat'])), arr('int', 'opos', to_np(ps['opos']) or [0]),
                    f"const int P = {program.slots}, K = {ps['K']}, S = {ps['S']}, NO = {ps['NO']}, freebits = {ps['free']};",
                    f"const unsigned int xl = {ps['xl']}u;"])
                if consts not in names:
                    names[consts] = f'pass{len(names)}'
                    body = self._BODY.replace('const T* ww = wt + (long long)shot[row] * TT;',
                                              'const T* ww = wt + (long long)shot[row] * TT + tb;')
                    src.append(f'extern "C" __global__ void {names[consts]}(T* v, const T* wt, const int* shot, '
                               f'const T* inv, int TT, int tb, long long count) {{\n        {consts}\n        {body}}}')
                out.append((names[consts], np.int32(tb)))
        mod = self.xp.RawModule(code='\n'.join(src).replace('for (', '#pragma unroll\n for ('), options=('-std=c++17' if self.is_complex else '-std=c++11',))
        fns = {name: mod.get_function(name) for name in names.values()}
        self._cache[key] = [(fns[name], tb) for name, tb in out]
        self.generated_kernels = len(names)
        return self._cache[key]

    def _gpu_passes(self, program):
        """The passes of every column with their descriptors as device arrays, and the index arrays
        of the weight tables (built once per program)."""
        key = ('passes', id(program))
        if key in self._cache:
            return self._cache[key]
        xp, out, P, n = self.xp, [], program.slots, self.code.n
        if program.slots > 31:
            raise MemoryError('the cut is too wide for the GPU kernel (more than 31 bits)')
        parity = lambda v: bin(v).count('1') & 1  # noqa: E731
        block = 1 << (Program.FUSE + 1)
        free = sum(1 << p for p in range(program.bits, program.slots))     # the free slots, as a mask
        tq, tp = [], []                 # per table entry: the qubits (n = none) and the parities of its factors
        for passes in program.passes:
            col = []
            for steps in passes:
                slots = sorted({st[0] for st in steps} - {-1})
                kmask = sum(1 << p for p in slots)
                xor = max(st[3] for st in steps)                   # the common xor of the pass, or 0
                outside = xor & ~kmask
                dirs = [1 << p for p in slots] + ([outside] if outside else [])
                owned = kmask | (outside & -outside) | (free & ~kmask)     # base is 0 on these bits
                to_local = lambda m: (sum(1 << k for k, p in enumerate(slots) if m >> p & 1)  # noqa: E731
                                      | (parity(m & outside) << len(slots) if outside else 0))
                xl = sum(1 << k for k, p in enumerate(slots) if xor >> p & 1) | (1 << len(slots) if outside else 0)
                st_desc, grp, fm, lc = [], [], [], []
                for slot, new, drop, x, factors in steps:
                    groups = [factors[i:i + self.GROUP] for i in range(0, len(factors), self.GROUP)]
                    if len(groups) > 4:
                        raise NotImplementedError('more than 24 weights in one step of the GPU kernel')
                    st_desc += ([0, 8] if slot < 0 else [slots.index(slot), int(new) | int(drop) << 1 | (4 if x else 0)])
                    st_desc += [len(grp) // 3, len(groups)]
                    for g in groups:
                        grp += [len(fm), len(g), len(tq)]
                        local = [to_local(mask) for _, mask, _, _ in g]
                        lc.append([sum(parity(i & m) << f for f, m in enumerate(local)) for i in range(block)])
                        fm += [mask for _, mask, _, _ in g]
                        for code in range(1 << len(g)):
                            for c in range(4):
                                tq.append([q for q, _, _, _ in g] + [n] * (self.GROUP - len(g)))
                                tp.append([(code >> f & 1) ^ ((c >> 1) & int(beta)) ^ ((c & 1) & int(delta))
                                           for f, (_, _, beta, delta) in enumerate(g)] + [0] * (self.GROUP - len(g)))
                    if slot >= 0:
                        free = free & ~(1 << slot) if new else free | (1 << slot) if drop else free
                col.append(dict(K=len(dirs), S=len(steps), NO=bin(owned).count('1'), xl=xl, free=P - bin(owned).count('1'),
                                st=xp.asarray(st_desc, dtype=xp.int32), grp=xp.asarray(grp or [0, 0, 0], dtype=xp.int32),
                                fm=xp.asarray(fm or [0], dtype=xp.uint32),
                                lc=xp.asarray(lc or [[0] * block], dtype=xp.uint8).ravel(),
                                pat=xp.asarray([sum(d for k, d in enumerate(dirs) if i >> k & 1)
                                                for i in range(1 << len(dirs))], dtype=xp.uint32),
                                opos=xp.asarray([q for q in range(P) if owned >> q & 1], dtype=xp.int32)))
            out.append(col)
        tables = (xp.asarray(tq or [[n] * self.GROUP], dtype=xp.int64), xp.asarray(tp or [[0] * self.GROUP], dtype=xp.int64))
        self._cache[key] = (out, tables)
        return self._cache[key]

    def _weight_tables(self, tables, r, t, minplus):
        """wt[shot][entry]: the product of the weights of the factors of a table entry (see the kernel)."""
        xp = self.xp
        flip = xp.asarray(r, dtype=xp.bool_)                            # (shots, n)
        # the weight pair of every qubit and shot: w[parity] is (1, t) for an unflipped qubit, (t, 1) for a
        # flipped one; one more column, for "no factor"
        if minplus:
            pair = xp.stack([flip, ~flip], axis=2).astype(self.dtype)
            pair = xp.concatenate([pair, xp.zeros((len(r), 1, 2), dtype=self.dtype)], axis=1)
            return xp.ascontiguousarray(pair[:, tables[0], tables[1]].sum(axis=2))
        tq = xp.asarray(t, dtype=xp.complex128 if self.is_complex else xp.float64)
        pair = xp.stack([xp.where(flip, tq, 1), xp.where(flip, 1, tq)], axis=2)
        pair = xp.concatenate([pair, xp.ones((len(r), 1, 2), dtype=pair.dtype)], axis=1)
        return xp.ascontiguousarray(pair[:, tables[0], tables[1]].prod(axis=2).astype(self.dtype))

    def _run_gpu(self, program, r, t, start, read, minplus, every=None):
        """All shots of the batch r (shots, n) together; a row of the state is one (shot, row vector) pair."""
        xp = self.xp
        every = self.rescale_every if every is None else every
        columns, tables = self._gpu_passes(program)
        kernel = None if self.generated else self._gpu_kernels(minplus)
        P = program.slots
        plain_read, read = read, program.end_index(read)
        shots, m, nk = len(r), len(start), read.shape[1]
        acc = np.complex128 if self.is_complex else np.float64
        vals, logs = np.empty((shots * m, nk), dtype=acc), np.zeros(shots * m)
        wt = self._weight_tables(tables, r, t, minplus)
        TT = np.int32(wt.shape[1])
        nb = max(1, self.max_bytes // (self.dtype.itemsize << P))
        buf = xp.empty((min(nb, shots * m), 1 << P), dtype=self.dtype)     # one array for all chunks
        for s in range(0, shots * m, nb):
            rows = np.arange(s, min(s + nb, shots * m))
            n = len(rows)
            shot = xp.asarray(rows // m, dtype=xp.int32)
            psi = buf[:n]
            psi.fill(np.inf if minplus else 0)
            psi[xp.arange(n), xp.asarray(start[rows % m])] = 0 if minplus else 1
            scale = xp.zeros(n, dtype=xp.float64)
            ones = xp.ones(n, dtype=self.dtype)
            inv = ones                                  # applied by the next pass, or to the values read
            generated = iter(self._gpu_generated(program, minplus)) if kernel is None else None
            for ci, col in enumerate(columns):
                for ps in col:
                    count = n << ps['free']
                    if kernel is None:
                        fn, tb = next(generated)
                        fn(((count + 255) // 256,), (256,), (psi, wt, shot, inv, TT, tb, np.int64(count)))
                        inv = ones
                        continue
                    kernel(((count + 255) // 256,), (256,),
                           (psi, wt, shot, ps['st'], ps['grp'], ps['fm'], ps['lc'], ps['pat'], ps['opos'], inv, np.int32(P),
                            np.int32(ps['K']), np.int32(ps['S']), TT, np.int32(ps['NO']), np.uint32(ps['xl']),
                            np.int32(ps['free']), np.int64(count)))
                    inv = ones
                if not minplus and (ci % every == every - 1 or ci == len(columns) - 1):
                    top = xp.abs(psi).max(axis=1) if self.is_complex else psi.max(axis=1)
                    top = xp.where(top > 0, top, 1)
                    inv = (1 / top).astype(self.dtype)
                    scale += xp.log(top.astype(xp.float64))
            got = xp.take_along_axis(psi, xp.asarray(read[rows % m]), axis=1).astype(acc)
            if not minplus:
                got *= inv.astype(acc)[:, None]
            vals[rows], logs[rows] = to_numpy(got), to_numpy(scale)
        vals, logs = vals.reshape(shots, m, nk), logs.reshape(shots, m)
        if minplus:
            return vals.min(axis=1), np.zeros(shots)
        if every > 1 and not (np.isfinite(vals).all() and np.isfinite(logs).all()
                              and (np.abs(vals).reshape(shots, -1).max(axis=1) > 0).all()):
            # an overflow, or every row vector of a shot has underflowed: rescale after every column
            return self._run_gpu(program, r, t, start, plain_read, minplus, every=1)
        ref = logs.max(axis=1)
        return (vals * np.exp(logs - ref[:, None])[:, :, None]).sum(axis=1), ref


class _NoRepresentatives(Exception):
    """A string acts on no stored selector, so the representatives cannot be chosen anew."""
