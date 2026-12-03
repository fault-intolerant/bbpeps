/* CPU kernel of the transfer engine: the in-place program of transfer.py (Program._in_place).
 *
 * run(steps, colstart, factors, r, t, start, read, vals, logs, slots, bits, minplus, single)
 *
 *   steps     int64 (nsteps, 5): slot, flags (1 = new selector, 2 = sum over the old one; 4 = the
 *             step without a slot, see step_pair), xor,
 *             index of its first factor, number of factors.  A step updates one bit of the index,
 *                 out[b] = sum_d m[b][d] in[d],   m[b][d] = prod_f w_f[parity ^ (b & beta_f) ^ (d & delta_f)],
 *             where the term d = 1 is read at (index | bit) ^ xor and its parity at index ^ xor.
 *   colstart  int64: index in steps of the first step of every column, and the total number.
 *   factors   int64 (nfactors, 4): qubit, mask of the other slots it reads, beta, delta.
 *   r, t      per qubit: the error bit (uint8) and the ratio p / (1 - p) (double).
 *   start     int64, one per row vector: the index of its only nonzero entry at the first cut.
 *   read      int64 (len(start), nread): the entries to return at the last cut.
 *   vals      double (len(start), nread), written; to be multiplied by exp(logs[row]).
 *             The vector is rescaled after every column.
 *   slots     the vector has 2^slots entries; bits: the slots in use at the first cut are 0..bits-1.
 *   minplus   nonzero: (min, +) arithmetic, weight 1 for a flipped qubit; logs is set to 0.
 *   single    nonzero: the vector is held in float instead of double.
 *
 * One row vector of 2^slots numbers is propagated at a time; it stays in the cache for moderate
 * cuts.  The GIL is released, so Python threads can call this in parallel.
 *
 * A step is done in up to four passes over the vector (see run_step):
 *   - a factor with delta = 0 or beta = 0 is diagonal: it multiplies entry j by
 *     w[parity(j & mask)], with the slot of the step added to the mask if beta or delta is set,
 *     before the step (beta = 0) or after it (delta = 0).  Only FUSED of them are kept in the step;
 *   - an xor is a swap of the entries with the bit of the step set, x[j] <-> x[j ^ xor], followed
 *     by the step without xor in which the terms d = 1 take their parity at index ^ xor;
 *   - the step itself with the remaining factors, from tables (step_fast).
 *
 * The numerical part is compiled twice, for double and for float: this file includes itself with
 * REAL defined.
 */
#ifndef REAL

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TABLE_BITS 9
#define TABLE (1 << TABLE_BITS)
#define MAXF 6                     /* factors a step can tabulate (those with beta = delta = 1 must be) */
#define FUSED 3                    /* diagonal factors are kept in the step up to this total */

#if defined(__GNUC__) || defined(__clang__)
#define RESTRICT __restrict__
#elif defined(_MSC_VER)
#define RESTRICT __restrict
#else
#define RESTRICT
#endif

static inline int parity64(uint64_t v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_parityll(v);
#else
    v ^= v >> 32; v ^= v >> 16; v ^= v >> 8; v ^= v >> 4;
    return (0x6996 >> (v & 0xf)) & 1;
#endif
}

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define FN(name) CAT(name, SUFFIX)

#define REAL double
#define SUFFIX _f64
#include "_ckernel.c"
#undef REAL
#undef SUFFIX
#define REAL float
#define SUFFIX _f32
#include "_ckernel.c"
#undef REAL
#undef SUFFIX

static PyObject *run(PyObject *self, PyObject *args)
{
    Py_buffer sb, cb, fb, rb, tb, sta, rea, vals, logs;
    int slots, bits, minplus, single;
    PyObject *result = NULL;

    if (!PyArg_ParseTuple(args, "y*y*y*y*y*y*y*w*w*iiii", &sb, &cb, &fb, &rb, &tb, &sta, &rea, &vals, &logs,
                          &slots, &bits, &minplus, &single))
        return NULL;
    {
        const int64_t *sd = (const int64_t *)sb.buf, *col = (const int64_t *)cb.buf, *fd = (const int64_t *)fb.buf;
        const Py_ssize_t ns = sb.len / 40, ncols = cb.len / 8 - 1, nfac = fb.len / 32;
        const Py_ssize_t m = sta.len / 8, nq = rb.len;
        const Py_ssize_t nk = m ? rea.len / 8 / m : 0;
        Py_ssize_t o;
        int rc, ok = slots >= 0 && slots <= 40 && bits >= 0 && bits <= slots && ncols >= 0 && tb.len == nq * 8 && rea.len == m * nk * 8
                     && vals.len == m * nk * 8 && logs.len == m * 8 && col[0] == 0 && col[ncols] == ns;

        for (o = 0; ok && o < ns; o++) {
            const int64_t f0 = sd[5 * o + 3], n = sd[5 * o + 4];
            if (sd[5 * o] < 0 || sd[5 * o] >= slots || f0 < 0 || n < 0 || n > 64 || f0 + n > nfac) ok = 0;
        }
        for (o = 0; ok && o < nfac; o++) if (fd[4 * o] < 0 || fd[4 * o] >= nq) ok = 0;
        if (!ok) {
            PyErr_SetString(PyExc_ValueError, "inconsistent array sizes");
            goto done;
        }
        {                                           /* the indices of start and read lie inside the vector */
            const int64_t *st = (const int64_t *)sta.buf, *rd = (const int64_t *)rea.buf, len = (int64_t)1 << slots;
            for (o = 0; ok && o < m; o++) if (st[o] < 0 || st[o] >= len) ok = 0;
            for (o = 0; ok && o < m * nk; o++) if (rd[o] < 0 || rd[o] >= len) ok = 0;
            if (!ok) {
                PyErr_SetString(PyExc_ValueError, "start or read index outside the vector");
                goto done;
            }
        }
        Py_BEGIN_ALLOW_THREADS
        rc = (single ? propagate_f32 : propagate_f64)(
            sd, col, fd, (const uint8_t *)rb.buf, (const double *)tb.buf, (const int64_t *)sta.buf,
            (const int64_t *)rea.buf, (double *)vals.buf, (double *)logs.buf, ns, ncols, m, nk, slots, bits, minplus);
        Py_END_ALLOW_THREADS
        if (rc) { PyErr_NoMemory(); goto done; }
        result = Py_None;
        Py_INCREF(result);
    }
done:
    PyBuffer_Release(&sb); PyBuffer_Release(&cb); PyBuffer_Release(&fb); PyBuffer_Release(&rb);
    PyBuffer_Release(&tb); PyBuffer_Release(&sta); PyBuffer_Release(&rea); PyBuffer_Release(&vals);
    PyBuffer_Release(&logs);
    return result;
}

static PyMethodDef methods[] = {
    {"run", run, METH_VARARGS, "Multiply row vectors through the chain (see the C source)."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_ckernel", "CPU kernel of the bbpeps transfer engine.", -1, methods
};

PyMODINIT_FUNC PyInit__ckernel(void)
{
    PyObject *mod = PyModule_Create(&moduledef);
#ifdef Py_GIL_DISABLED
    if (mod) PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED);
#endif
    return mod;
}

#else  /* ---------------------------------------------------------------- the part compiled per type */

typedef struct {
    int slot, flags, nf;
    int nfu;                       /* the first nfu factors are done in the step; -1: step_scalar */
    uint64_t xor;
    uint64_t dead;                 /* free slots that the step does not use: the vector is 0 where one is 1 */
    uint64_t mask[MAXF + 58];      /* at most 64 factors per step */
    int beta[MAXF + 58], delta[MAXF + 58];
    REAL w[MAXF + 58][2];          /* weight for parity 0 and 1 */
    /* tables, built once per call (they do not depend on the row vector) */
    int tb, E[4];                  /* step_fast: bits of a table, codes of the four matrix entries */
    REAL (*tab)[TABLE];            /* step_fast: 2^nfu tables */
    REAL (*dt)[2][TABLE];          /* diagonal: one pair of tables per factor outside the step */
} FN(Step);

/* The step from its definition, one pair (or, with an xor, one quadruple) of entries at a time. */
static void FN(step_scalar)(REAL *x, size_t len, const FN(Step) *s, int minplus)
{
    const size_t bit = (size_t)1 << s->slot, lowx = (size_t)(s->xor & (~s->xor + 1));
    const REAL zero = minplus ? (REAL)INFINITY : (REAL)0;
    size_t i;
    int c, f;
    for (i = 0; i < len; i++) {
        REAL mA[4], mB[4], a0, a1, b0, b1;
        size_t B;
        if ((i & bit) || (i & lowx)) continue;
        B = i ^ (size_t)s->xor;
        for (c = 0; c < 4; c++) { mA[c] = minplus ? (REAL)0 : (REAL)1; mB[c] = mA[c]; }
        for (f = 0; f < s->nf; f++) {
            const int pa = parity64(i & s->mask[f]), pb = parity64(B & s->mask[f]);
            for (c = 0; c < 4; c++) {
                const int e = ((c >> 1) & s->beta[f]) ^ ((c & 1) & s->delta[f]);
                if (minplus) { mA[c] += s->w[f][pa ^ e]; mB[c] += s->w[f][pb ^ e]; }
                else         { mA[c] *= s->w[f][pa ^ e]; mB[c] *= s->w[f][pb ^ e]; }
            }
        }
        a0 = x[i]; a1 = x[i | bit]; b0 = x[B]; b1 = x[B | bit];
#define MIX(u, mu, v, mv) (!(s->flags & 2) ? (minplus ? (u) + (mu) : (u) * (mu)) : \
        minplus ? ((u) + (mu) < (v) + (mv) ? (u) + (mu) : (v) + (mv)) : (u) * (mu) + (v) * (mv))
        if (!s->xor) {
            x[i] = MIX(a0, mA[0], a1, mA[1]);
            x[i | bit] = (s->flags & 1) ? MIX(a0, mA[2], a1, mA[3]) : zero;
        } else {                               /* the term d = 1 comes from the other pair */
            x[i] = MIX(a0, mA[0], b1, mB[1]);
            x[B] = MIX(b0, mB[0], a1, mA[1]);
            x[i | bit] = (s->flags & 1) ? MIX(a0, mA[2], b1, mB[3]) : zero;
            x[B | bit] = (s->flags & 1) ? MIX(b0, mB[2], a1, mA[3]) : zero;
        }
#undef MIX
    }
}

/* n pairs (lo[j], hi[j]) with the tables of the four matrix entries.  The arrays do not overlap,
 * and each case is a loop of its own, so that the compiler vectorises it. */
static void FN(pairs)(REAL *RESTRICT lo, REAL *RESTRICT hi, const REAL *RESTRICT t00,
                      const REAL *RESTRICT t01, const REAL *RESTRICT t10, const REAL *RESTRICT t11,
                      size_t n, int flags, int minplus)
{
    size_t j;
    if (!minplus) {
        if (flags == 3) for (j = 0; j < n; j++) {
            const REAL u = lo[j], v = hi[j];
            lo[j] = u * t00[j] + v * t01[j];
            hi[j] = u * t10[j] + v * t11[j];
        } else if (flags == 2) for (j = 0; j < n; j++) {
            lo[j] = lo[j] * t00[j] + hi[j] * t01[j];
            hi[j] = 0;
        } else if (flags == 1) for (j = 0; j < n; j++) {
            const REAL u = lo[j];
            lo[j] = u * t00[j];
            hi[j] = u * t10[j];
        } else for (j = 0; j < n; j++) {
            lo[j] *= t00[j];
            hi[j] = 0;
        }
    } else {
        if (flags == 3) for (j = 0; j < n; j++) {
            const REAL u = lo[j], v = hi[j];
            const REAL p0 = u + t00[j], p1 = v + t01[j], q0 = u + t10[j], q1 = v + t11[j];
            lo[j] = p0 < p1 ? p0 : p1;
            hi[j] = q0 < q1 ? q0 : q1;
        } else if (flags == 2) for (j = 0; j < n; j++) {
            const REAL p0 = lo[j] + t00[j], p1 = hi[j] + t01[j];
            lo[j] = p0 < p1 ? p0 : p1;
            hi[j] = (REAL)INFINITY;
        } else if (flags == 1) for (j = 0; j < n; j++) {
            const REAL u = lo[j];
            lo[j] = u + t00[j];
            hi[j] = u + t10[j];
        } else for (j = 0; j < n; j++) {
            lo[j] += t00[j];
            hi[j] = (REAL)INFINITY;
        }
    }
}

/* The tables of step_fast for a step with its first nfu factors.  The products of the weights
 * are tabulated for the low tb bits of the index, once for every combination of the parities of
 * the high bits:
 *     tab[code][j] = prod_f w_f[code_f ^ parity(j & mask_f)].
 * The matrix entry (b, d) uses the table of code ^ E[2 b + d], E the factors that see b or d.
 * If the slot of the step is one of the low bits, the tables leave it out (the factors do not
 * read it), so that a table is contiguous in the pairs. */
static void FN(step_tables)(FN(Step) *s, int tb, int minplus)
{
    const int k = s->nfu, inside = s->slot < tb;
    const size_t bit = (size_t)1 << s->slot, T = (size_t)1 << tb, TT = inside ? T >> 1 : T;
    REAL lt[MAXF][2][TABLE];
    int f, c, code;
    size_t j, n;

    s->tb = tb;
    for (c = 0; c < 4; c++) s->E[c] = 0;
    for (f = 0; f < k; f++) {
        lt[f][0][0] = s->w[f][0];
        lt[f][1][0] = s->w[f][1];
        for (n = 1; n < TT; n <<= 1) {              /* table bit n is index bit n, or 2 n above the slot */
            const int swap = (s->mask[f] & (inside && n >= bit ? n << 1 : n)) != 0;
            memcpy(lt[f][0] + n, lt[f][swap], n * sizeof(REAL));
            memcpy(lt[f][1] + n, lt[f][!swap], n * sizeof(REAL));
        }
        for (c = 0; c < 4; c++)                 /* d = 1 is read at index ^ xor (after the swap) */
            s->E[c] |= (((c >> 1) & s->beta[f]) ^ ((c & 1) & (s->delta[f] ^ parity64(s->xor & s->mask[f])))) << f;
    }
    for (code = 0; code < (1 << k); code++) {
        if (k == 0) { for (j = 0; j < TT; j++) s->tab[0][j] = minplus ? (REAL)0 : (REAL)1; break; }
        memcpy(s->tab[code], lt[0][code & 1], TT * sizeof(REAL));
        for (f = 1; f < k; f++) {
            const REAL *t = lt[f][(code >> f) & 1];
            if (minplus) { for (j = 0; j < TT; j++) s->tab[code][j] += t[j]; }
            else         { for (j = 0; j < TT; j++) s->tab[code][j] *= t[j]; }
        }
    }
}

/* The step with its first nfu factors, after the swap if it has an xor, from the tables of
 * step_tables.  For a slot below bit 3 the pairs of a block are first copied to two contiguous
 * arrays.  The inner loops run over contiguous arrays and vectorise. */
static void FN(step_fast)(REAL *x, size_t len, const FN(Step) *s, int minplus)
{
    const int k = s->nfu, slot = s->slot, flags = s->flags, tb = s->tb, inside = slot < tb;
    const size_t bit = (size_t)1 << slot, T = (size_t)1 << tb, TT = inside ? T >> 1 : T;
    const uint64_t low = T - 1;
    REAL lo[TABLE / 2], hi[TABLE / 2];
    REAL (*tab)[TABLE] = s->tab;
    const int *E = s->E;
    int f, code;
    size_t j, base;

    for (base = 0; base < len; base += T) {
        const REAL *t00, *t01, *t10, *t11;
        REAL *p = x + base;
        if ((!inside && (base & bit)) || (base & s->dead)) continue;
        code = 0;
        for (f = 0; f < k; f++) code |= parity64((uint64_t)base & s->mask[f] & ~low) << f;
        t00 = tab[code ^ E[0]]; t01 = tab[code ^ E[1]]; t10 = tab[code ^ E[2]]; t11 = tab[code ^ E[3]];
        if (!inside) {                                 /* the partner is a whole block further on */
            FN(pairs)(p, p + bit, t00, t01, t10, t11, T, flags, minplus);
        } else if (bit >= 8) {                         /* the pairs lie inside the block, in runs */
            size_t h;
            for (h = 0; h < TT; h += bit)
                FN(pairs)(p + 2 * h, p + 2 * h + bit, t00 + h, t01 + h, t10 + h, t11 + h, bit, flags, minplus);
        } else {                                       /* short runs: through two contiguous arrays */
#define SPLIT(B) for (j = 0; j < TT; j += B) { size_t l; for (l = 0; l < B; l++) { lo[j + l] = p[2 * j + l]; hi[j + l] = p[2 * j + B + l]; } }
#define MERGE(B) for (j = 0; j < TT; j += B) { size_t l; for (l = 0; l < B; l++) { p[2 * j + l] = lo[j + l]; p[2 * j + B + l] = hi[j + l]; } }
            if (bit == 1) { SPLIT(1) } else if (bit == 2) { SPLIT(2) } else { SPLIT(4) }
            FN(pairs)(lo, hi, t00, t01, t10, t11, TT, flags, minplus);
            if (bit == 1) { MERGE(1) } else if (bit == 2) { MERGE(2) } else { MERGE(4) }
#undef SPLIT
#undef MERGE
        }
    }
}

/* table[q][j] = w[q ^ parity(j & mask)] for the low bits of j (a block of the vector). */
static void FN(diagonal_tables)(REAL table[2][TABLE], size_t len, uint64_t mask, const REAL w[2])
{
    const size_t block = len < (size_t)TABLE ? len : (size_t)TABLE;
    size_t n;
    table[0][0] = w[0];
    table[1][0] = w[1];
    for (n = 1; n < block; n <<= 1) {
        const int swap = (mask & n) != 0;
        memcpy(table[0] + n, table[swap], n * sizeof(REAL));
        memcpy(table[1] + n, table[!swap], n * sizeof(REAL));
    }
}

/* x[j] = x[j] (op) w[q ^ parity(j & mask)], from the tables of diagonal_tables. */
static void FN(diagonal)(REAL *x, size_t len, uint64_t mask, REAL table[2][TABLE], int q, uint64_t dead,
                         int minplus)
{
    const size_t block = len < (size_t)TABLE ? len : (size_t)TABLE;
    const uint64_t high = mask & ~(uint64_t)(block - 1);
    size_t i, j;
    for (i = 0; i < len; i += block) {
        const REAL *t = table[q ^ parity64((uint64_t)i & high)];
        REAL *p = x + i;
        if (i & dead) continue;
        if (minplus) { for (j = 0; j < block; j++) p[j] += t[j]; }
        else         { for (j = 0; j < block; j++) p[j] *= t[j]; }
    }
}

/* x[j] <-> x[j ^ xor] for the entries with the bit set (xor does not contain the bit). */
static void FN(swap_xor)(REAL *x, size_t len, size_t bit, size_t xor)
{
    const size_t lowx = xor & (~xor + 1), g = bit < lowx ? bit : lowx;
    size_t base, j;
    for (base = 0; base < len; base += g) {
        REAL *a = x + base, *b = x + (base ^ xor);
        if ((base & (bit | lowx)) != bit) continue;
        for (j = 0; j < g; j++) { const REAL u = a[j]; a[j] = b[j]; b[j] = u; }
    }
}

/* The mask of the diagonal factor f of a step (f >= nfu): with the slot of the step if the factor
 * reads the new or the dropped selector. */
static uint64_t FN(diagonal_mask)(const FN(Step) *s, int f)
{
    if (s->flags & 4) return s->mask[f];
    return s->mask[f] | ((s->beta[f] || s->delta[f]) ? (uint64_t)1 << s->slot : 0);
}

/* x[j] += y[j ^ X] in groups of eight entries; xl = X & 7 is a constant where this is inlined, so
 * that the permutation inside a group is fixed and the loop vectorises. */
static inline void FN(add_moved)(REAL *RESTRICT x, const REAL *RESTRICT y, size_t len, size_t X, size_t xl,
                                 uint64_t dead, int minplus)
{
    const size_t Xh = X & ~(size_t)7;
    size_t base, j;
    for (base = 0; base < len; base += 8) {
        REAL *a = x + base;
        const REAL *b = y + (base ^ Xh);
        if (base & dead) continue;
        if (minplus) { for (j = 0; j < 8; j++) a[j] = a[j] < b[j ^ xl] ? a[j] : b[j ^ xl]; }
        else         { for (j = 0; j < 8; j++) a[j] += b[j ^ xl]; }
    }
}

/* The step without a slot: a new selector b that is summed out at once, with an xor X,
 *     out[j] = in[j] w(j, b = 0) + in[j ^ X] w(j ^ X, b = 1),    w(j, b) = prod_f w_f[parity(j & mask_f) ^ (b & beta_f)].
 * y is a second vector: x becomes in * w(., 0), y becomes in * w(., 1), then x[j] += y[j ^ X].
 * The first nfu factors are those that read b; their products are in the tables of step_tables
 * (w(., 1) is the table of the complementary code).  The other factors are diagonal. */
static void FN(step_pair)(REAL *RESTRICT x, REAL *RESTRICT y, size_t len, const FN(Step) *s, int minplus)
{
    const size_t X = (size_t)s->xor;
    const uint64_t dead = (s->xor & s->dead) ? 0 : s->dead;
    size_t base, j;
    int f;
    for (f = s->nfu; f < s->nf; f++)
        if (!s->beta[f]) FN(diagonal)(x, len, s->mask[f], s->dt[f - s->nfu], 0, dead, minplus);
    if (s->nfu > 0) {
        const size_t T = (size_t)1 << s->tb;
        const uint64_t low = T - 1;
        const int all = (1 << s->nfu) - 1;
        for (base = 0; base < len; base += T) {
            REAL *RESTRICT p = x + base, *RESTRICT q = y + base;
            const REAL *t0, *t1;
            int code = 0;
            if (base & dead) { memcpy(q, p, T * sizeof(REAL)); continue; }
            for (f = 0; f < s->nfu; f++) code |= parity64((uint64_t)base & s->mask[f] & ~low) << f;
            t0 = s->tab[code]; t1 = s->tab[code ^ all];
            if (minplus) { for (j = 0; j < T; j++) { const REAL u = p[j]; p[j] = u + t0[j]; q[j] = u + t1[j]; } }
            else         { for (j = 0; j < T; j++) { const REAL u = p[j]; p[j] = u * t0[j]; q[j] = u * t1[j]; } }
        }
    } else {
        memcpy(y, x, len * sizeof(REAL));
        for (f = 0; f < s->nf; f++) if (s->beta[f]) {
            FN(diagonal)(x, len, s->mask[f], s->dt[f], 0, dead, minplus);
            FN(diagonal)(y, len, s->mask[f], s->dt[f], 1, dead, minplus);
        }
    }
    if (len < 8) {
        for (j = 0; j < len; j++) x[j] = minplus ? (x[j] < y[j ^ X] ? x[j] : y[j ^ X]) : x[j] + y[j ^ X];
        return;
    }
    switch (X & 7) {
    case 0: FN(add_moved)(x, y, len, X, 0, dead, minplus); break;
    case 1: FN(add_moved)(x, y, len, X, 1, dead, minplus); break;
    case 2: FN(add_moved)(x, y, len, X, 2, dead, minplus); break;
    case 3: FN(add_moved)(x, y, len, X, 3, dead, minplus); break;
    case 4: FN(add_moved)(x, y, len, X, 4, dead, minplus); break;
    case 5: FN(add_moved)(x, y, len, X, 5, dead, minplus); break;
    case 6: FN(add_moved)(x, y, len, X, 6, dead, minplus); break;
    default: FN(add_moved)(x, y, len, X, 7, dead, minplus); break;
    }
}

static void FN(run_step)(REAL *x, REAL *y, size_t len, const FN(Step) *s, int minplus)
{
    const uint64_t bit = (uint64_t)1 << s->slot;
    int f;
    if (s->flags & 4) { FN(step_pair)(x, y, len, s, minplus); return; }
    if (s->nfu < 0) { FN(step_scalar)(x, len, s, minplus); return; }
    for (f = s->nfu; f < s->nf; f++)
        if (!s->beta[f])                           /* a slot that is being opened is still free here */
            FN(diagonal)(x, len, FN(diagonal_mask)(s, f), s->dt[f - s->nfu], 0,
                         s->dead | (s->flags == 1 ? bit : 0), minplus);
    if (s->xor) FN(swap_xor)(x, len, (size_t)bit, (size_t)s->xor);
    FN(step_fast)(x, len, s, minplus);
    for (f = s->nfu; f < s->nf; f++)
        if (s->beta[f])                            /* a slot that was closed is free now */
            FN(diagonal)(x, len, FN(diagonal_mask)(s, f), s->dt[f - s->nfu], 0,
                         s->dead | (s->flags == 2 ? bit : 0), minplus);
}

/* All row vectors through all columns.  Returns nonzero if memory could not be allocated. */
static int FN(propagate)(const int64_t *sd, const int64_t *col, const int64_t *fd, const uint8_t *r,
                         const double *t, const int64_t *st, const int64_t *rd, double *out, double *ls,
                         Py_ssize_t ns, Py_ssize_t ncols, Py_ssize_t m, Py_ssize_t nk, int slots, int bits,
                         int minplus)
{
    const size_t len = (size_t)1 << slots;
    REAL *x = (REAL *)malloc(len * sizeof(REAL)), *y = (REAL *)malloc(len * sizeof(REAL));
    FN(Step) *step = (FN(Step) *)malloc((ns ? ns : 1) * sizeof(FN(Step)));
    Py_ssize_t o, v, k, c;
    uint64_t freeslots = 0;
    int f;

    int failed = !x || !y || !step;

    if (failed) { free(x); free(y); free(step); return 1; }
    for (f = (int)bits; f < slots; f++) freeslots |= (uint64_t)1 << f;
    for (o = 0; o < ns; o++) {                      /* the steps with their weights, once per call */
        FN(Step) *s = step + o;
        int pass, n = 0, both = 0;
        s->slot = (int)sd[5 * o]; s->flags = (int)sd[5 * o + 1]; s->xor = (uint64_t)sd[5 * o + 2];
        s->nf = (int)sd[5 * o + 4];
        s->dead = (s->flags & 4) ? freeslots : freeslots & ~((uint64_t)1 << s->slot);
        if (s->flags & 4) ;                                                /* no slot */
        else if (s->flags & 1) freeslots &= ~((uint64_t)1 << s->slot);          /* a new selector uses the slot, */
        else if (s->flags & 2) freeslots |= (uint64_t)1 << s->slot;        /* a sum without one frees it */
        /* First the factors that are not diagonal: beta = delta = 1, and, with an xor, beta = 1
         * when the two terms of the sum see different parities (without a slot: beta = 1). */
        for (pass = 0; pass < 2; pass++)
            for (f = 0; f < s->nf; f++) {
                const int64_t *d = fd + 4 * (sd[5 * o + 3] + f);
                const int64_t q = d[0];
                const int must = d[2] != 0 && ((s->flags & 4) || d[3] != 0 || parity64(s->xor & (uint64_t)d[1]));
                if (must != (pass == 0)) continue;
                s->mask[n] = (uint64_t)d[1]; s->beta[n] = d[2] != 0; s->delta[n] = d[3] != 0;
                if (minplus) { s->w[n][0] = r[q] ? 1 : 0; s->w[n][1] = r[q] ? 0 : 1; }
                else         { s->w[n][0] = r[q] ? (REAL)t[q] : 1; s->w[n][1] = r[q] ? 1 : (REAL)t[q]; }
                if (pass == 0) both++;
                n++;
            }
        s->nfu = both > FUSED ? both : s->nf < FUSED ? s->nf : FUSED;
        if (both > MAXF || ((s->xor >> s->slot) & 1)) s->nfu = -1;
        if (s->flags & 4) {                         /* no slot: the factors that read the new selector */
            s->nfu = both <= MAXF ? both : 0;
            s->slot = 63;                           /* above every table bit */
        }
        s->tab = NULL; s->dt = NULL;                /* the tables of the step */
        if (s->nfu >= 0) {
            int tb = slots - s->nfu;                /* keep the tables shorter than the vector */
            if (tb > TABLE_BITS) tb = TABLE_BITS;
            if (tb < 3) tb = slots < 3 ? slots : 3;
            if (!(s->flags & 4) || s->nfu > 0) {
                s->tab = malloc(((size_t)1 << s->nfu) * sizeof(*s->tab));
                if (s->tab) FN(step_tables)(s, tb, minplus); else failed = 1;
            }
            if (s->nf > s->nfu) {
                s->dt = malloc((size_t)(s->nf - s->nfu) * sizeof(*s->dt));
                if (!s->dt) failed = 1;
                else for (f = s->nfu; f < s->nf; f++)
                    FN(diagonal_tables)(s->dt[f - s->nfu], len, FN(diagonal_mask)(s, f), s->w[f]);
            }
        }
    }
    for (v = 0; !failed && v < m; v++) {
        size_t i;
        double scale = 0.0;
        if (minplus) for (i = 0; i < len; i++) x[i] = (REAL)INFINITY;
        else memset(x, 0, len * sizeof(REAL));
        x[st[v]] = minplus ? (REAL)0 : (REAL)1;
        for (c = 0; c < ncols; c++) {
            for (o = col[c]; o < col[c + 1]; o++) FN(run_step)(x, y, len, step + o, minplus);
            if (!minplus) {
                REAL top = 0, lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                size_t l;
                for (i = 0; i + 8 <= len; i += 8)          /* eight running maxima: vectorises */
                    for (l = 0; l < 8; l++) lane[l] = x[i + l] > lane[l] ? x[i + l] : lane[l];
                for (; i < len; i++) if (x[i] > top) top = x[i];
                for (l = 0; l < 8; l++) if (lane[l] > top) top = lane[l];
                if (top > 0) {
                    const REAL inv = (REAL)1 / top;
                    for (i = 0; i < len; i++) x[i] *= inv;
                    scale += log((double)top);
                }
            }
        }
        for (k = 0; k < nk; k++) out[v * nk + k] = (double)x[rd[v * nk + k]];
        ls[v] = scale;
    }
    for (o = 0; o < ns; o++) { free(step[o].tab); free(step[o].dt); }
    free(x); free(y); free(step);
    return failed;
}

#endif
