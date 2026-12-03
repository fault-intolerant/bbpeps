"""Command line:  python -m bbpeps {info,sample,draw} ...

  python -m bbpeps info gross --size 12 6
  python -m bbpeps info x3+y+y2 y3+x+x2
  python -m bbpeps sample color --size 6 6 --p 0.10 --shots 200 --out color_6x6_p0.10.jsonl
  python -m bbpeps sample q30 --size 10 6 --p 0.1 --shots 100 --gpu
  python -m bbpeps sample color488 --size 12 12 --p 0.08 --shots 100
  python -m bbpeps draw gross --symmetry 4 --out gross.tex
  python -m bbpeps forest color488 --torus 4 4 --search 1
  python -m bbpeps forest --hx "1+x; 1+y; 1+z" --hz "1+y, 1+x, 0; 1+z, 0, 1+x; 0, 1+z, 1+y" --torus 3 3 3
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from . import BBCode, NAMED_CODES, MLDecoder, PEPSTensor, distance, poly_str, sample, summarize
from .anyons import AnyonModule, virtual_symmetry, local_symmetry_dim
from .peps import bond_bounds
from .draw import figure



def _polys(args):
    if len(args.code) == 1:
        if args.code[0] not in NAMED_CODES:
            sys.exit(f'unknown code {args.code[0]!r}; known: {", ".join(NAMED_CODES)} (or give f and g)')
        return NAMED_CODES[args.code[0]]
    if len(args.code) != 2:
        sys.exit('give a code name or the two polynomials f and g')
    return tuple(args.code)


def info(args):
    f, g = _polys(args)
    tensor = PEPSTensor(f, g, prefer=args.prefer)
    print(tensor.describe())
    print(f'  local symmetries of one tensor: 2^{local_symmetry_dim(tensor)}')
    try:
        module = AnyonModule(f, g)
    except ValueError as err:
        print(f'\n{err}')
        module = None
    if module is not None:
        bb = bond_bounds(f, g)
        print(f'\nbond dimension: entanglement D_x >= {bb["entanglement"][0]}, D_y >= {bb["entanglement"][1]};'
              f' trees reach {bb["trees"]}')
        print(f'  [experimental] translations: b_x = {bb["return_period"][0]}, b_y = {bb["return_period"][1]};'
              f' D_x >= {bb["translation"][0]} if D_y = {bb["entanglement"][1]},'
              f' D_y >= {bb["translation"][1]} if D_x = {bb["entanglement"][0]}'
              f' (conditions hold: {bb["condition"][0]}, {bb["condition"][1]})')
        print(f'\nanyon module R / (fbar, gbar) has dimension {module.dim}: {2 ** module.dim} charges')
        print(f'  monomial basis: {", ".join(poly_str([m]) for m in module.basis)}')
        print(f'  translations fix every anyon after {module.order("x")} steps along x, {module.order("y")} along y;'
              f' anyon-preserving superlattice {module.preserving_lattice()}')
        print(f'  [experimental] dislocations: d = {module.twist_dimension((1, 0))} for Burgers vector x, '
              f'{module.twist_dimension((0, 1))} for y; fractionalization trivial: {module.fractionalization_trivial}')
        print('  virtual qubits flipped by the code symmetry of each basis charge (tensor at the origin):')
        for j, m in enumerate(module.basis):
            sym = virtual_symmetry(tensor, module, np.eye(module.dim, dtype=np.uint8)[j])
            print(f'    {poly_str([m]):>6}:  ' + '  '.join(f'{n}={"".join(map(str, sym[n]))}' for n in 'LRDU'))
    if args.size:
        code = BBCode(f, g, *args.size)
        dec = MLDecoder(code, 0.1, direction=args.direction)
        print(f'\n{args.size[0]} x {args.size[1]} torus: [[{code.n},{code.k}]]')
        print(f'  ML decoder: sweep along {dec.direction}, cut of {dec.engine.nwin} bits, '
              f'{dec.engine.start_vectors} start vectors, {dec.n_chains} chains x {dec.classes_per_chain} classes')
        if args.distance:
            print(f'  distance: {distance(code, direction=args.direction)}')


def run_sample(args):
    from .core.code import TorusCode
    from .core.css import NAMED_CSS_CODES
    if len(args.code) == 1 and args.code[0] not in NAMED_CODES and args.code[0] in NAMED_CSS_CODES:
        code = TorusCode.named(args.code[0], *args.size)          # a general code, e.g. color488
    else:
        f, g = _polys(args)
        code = BBCode(f, g, *args.size)
    target = code.dual() if args.z else code
    kw = dict(backend='cupy' if args.gpu else args.backend, direction=args.direction, threads=args.threads,
              dtype=args.dtype or 'float32', max_bytes=int(args.memory * 2 ** 30),
              generated=not args.array_kernel, rescale_every=args.rescale_every)
    for p in args.p:
        dec = MLDecoder(target, p, **kw)
        out = args.out.format(p=p) if args.out else None
        show = None
        if sys.stderr.isatty():
            show = lambda done, total, rec: print(f'\r  p = {p}: {done}/{total}', end='', file=sys.stderr)  # noqa: E731
        # many logical qubits: Algorithm 1 of the paper (Sec. IV B) instead of all chains
        adaptive = dec.has_trivial_sector and (dec.n_chains > 4 if args.adaptive is None else args.adaptive)
        mode = dict(adaptive=adaptive, entropy=not args.no_entropy)
        batch = args.batch
        if batch is None:      # GPU: as many shots at once as fit in the working memory, up to 512
            eng = dec.engine
            batch = 1 if not args.gpu else int(np.clip(
                eng.max_bytes // (2 * eng.dtype.itemsize * eng.start_vectors << eng.peak), 1, 512))
        if args.jobs > 1:
            recs = sample(target, p, args.shots, seed=args.seed, out=out, progress=show, batch=batch,
                          jobs=args.jobs, cache=not args.no_cache, **mode, **kw)
        else:
            recs = sample(target, p, args.shots, seed=args.seed, out=out, decoder=dec, progress=show,
                          batch=batch, cache=not args.no_cache, **mode)
        s = summarize(recs, code.k)
        print(f'{chr(13) if show else ""}p = {p:<8g} shots = {s["shots"]:<6d} LER = {s["ler"]:.5f} +- {s["ler_ci"]:.5f}   '
              f'1 - <max q> = {s["ler_soft"]:.5f} +- {s["ler_soft_ci"]:.5f}   '
              f'I_c = {s["ic"]:.4f} +- {s["ic_ci"]:.4f}   {s["seconds_per_shot"]:.3g} s/shot'
              + (f'   {s["full_chains"]:.2f} of {dec.n_chains} chains' if 'full_chains' in s else ''))


def draw(args):
    f, g = _polys(args)
    tensor = PEPSTensor(f, g, prefer=args.prefer)
    module = label = None
    if args.symmetry is not None:
        module = AnyonModule(f, g)
        label = np.eye(module.dim, dtype=np.uint8)[args.symmetry]
    tex = figure(tensor, module, label)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(tex)
        print(f'wrote {args.out}; compile with pdflatex')
    else:
        print(tex)


def forest(args):
    from .core.css import CSSCode, NAMED_CSS_CODES
    from .peps.forest import ForestTensor, entanglement_bound, search_placements
    if args.hx:
        split = lambda m: [[e.strip() for e in row.split(',')] for row in m.split(';')]  # noqa: E731
        code = CSSCode(split(args.hx), split(args.hz) if args.hz else None, name='custom')
    elif args.code in NAMED_CSS_CODES:
        code = CSSCode.named(args.code)
    else:
        sys.exit(f'give --hx, or one of {", ".join(NAMED_CSS_CODES)}')
    T = ForestTensor(code)
    print(code)
    print(T.describe())
    if args.torus:
        L = tuple(args.torus)
        print(f'\ntorus {L}: network = code state over GF(2): {T.contract_gf2(L)}'
              + (f'; k = {code.k(L)}' if code.HZ is not None else '')
              + f'; entanglement bound on (n_1, ..., n_D): {entanglement_bound(code, L)}')
    if args.search is not None:
        res = search_placements(code, radius=args.search, lattice=args.lattice)
        print(f'\n{len(res)} placements; the best ten (shifts of the qubits, lattice matrix, edges per direction):')
        for r in res[:10]:
            print(f'  {r["shifts"]}  {r["matrix"] or ""}  {r["counts"]}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m bbpeps', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('code', nargs='+', help='code name (%s) or the polynomials f g' % ', '.join(NAMED_CODES))
        p.add_argument('--prefer', choices=['x', 'y'], help='among shortest trees, prefer small D_x or small D_y')
        p.add_argument('--direction', choices=['auto', 'x', '-x', 'y', '-y'], default='auto', help='sweep direction of the decoder')

    p = sub.add_parser('info', help='tree, tensor, bounds, anyons and decoder plan')
    common(p)
    p.add_argument('--size', type=int, nargs=2, metavar=('Lx', 'Ly'))
    p.add_argument('--distance', action='store_true', help='also compute the distance on this torus')
    p.set_defaults(func=info)

    p = sub.add_parser('sample', help='sample errors and decode them exactly')
    common(p)
    p.add_argument('--size', type=int, nargs=2, metavar=('Lx', 'Ly'), required=True)
    p.add_argument('--p', type=float, nargs='+', required=True)
    p.add_argument('--shots', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', help='JSON-lines file per p; may contain {p}, e.g. run_p{p}.jsonl')
    p.add_argument('--gpu', action='store_true', help='use CuPy')
    p.add_argument('--backend', choices=['cpu', 'c', 'numpy'], default='cpu',
                   help='CPU kernel: compiled C if it was built (default), or pure NumPy')
    p.add_argument('--threads', type=int, help='threads of the C kernel (default: all cores)')
    p.add_argument('--dtype', choices=['float32', 'float64'], help='precision of the kernel (default float32)')
    p.add_argument('--memory', type=float, default=1.0, help='working memory in GiB')
    p.add_argument('--batch', type=int, help='shots decoded together (default: 1 on the CPU, automatic on the GPU)')
    p.add_argument('--jobs', type=int, default=1, help='worker processes, one decoder each (CPU)')
    p.add_argument('--no-cache', action='store_true', help='do not reuse posteriors of repeated syndromes')
    p.add_argument('--adaptive', action=argparse.BooleanOptionalAction,
                   help='marginal weights and early stopping (Algorithm 1); default: when there are more than 4 chains')
    p.add_argument('--no-entropy', action='store_true', help='with --adaptive: skip the estimate of I_c')
    p.add_argument('--z', action='store_true', help='Z errors instead of X errors')
    p.add_argument('--array-kernel', action='store_true',
                   help='GPU: one kernel that reads its passes from arrays (no compilation per code; for many small codes)')
    p.add_argument('--rescale-every', type=int, default=1, metavar='N',
                   help='GPU: rescale the vector after every N columns (default 1; 4 is about 10%% faster)')
    p.set_defaults(func=run_sample)

    p = sub.add_parser('draw', help='TikZ figure of the tree and the tensor')
    common(p)
    p.add_argument('--symmetry', type=int, help='index of a basis charge whose code symmetry is shown on the tensor')
    p.add_argument('--out')
    p.set_defaults(func=draw)

    p = sub.add_parser('forest', help='Steiner forest and tensor of a general CSS code (any dimension)')
    p.add_argument('code', nargs='?', help='color488, toric3d_1, toric3d_2, toric, color, gross')
    p.add_argument('--hx', help='H_X^dagger: rows (qubits) separated by ";", entries (checks) by ","')
    p.add_argument('--hz', help='H_Z in the same format (optional)')
    p.add_argument('--torus', type=int, nargs='+', help='check the network and the entanglement bound on this torus')
    p.add_argument('--search', type=int, help='try moving the qubits by up to this many cells')
    p.add_argument('--lattice', type=int, default=0, help='with --search: also relabel the lattice (matrix entries up to this)')
    p.set_defaults(func=forest)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
