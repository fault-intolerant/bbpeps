"""Checks before a production run.  Each part prints one line that ends in ok, or raises.

  python validate.py archive  <dir of new ML files> [shots]   gross 12 x 6 and colour 15 x 15 against the archived run, shot by shot
  python validate.py bposd    <dir of new BP+OSD files>       gross 12 x 6 against the archived BP+OSD run
  python validate.py distance                                 d from the min-plus chain: 6, 10, 12
  python validate.py kernels                                  GPU float32 against C float64, Algorithm 1 against the full posterior

archive and bposd compare with an earlier run made with dedicated GPU kernels, which is not part of this
repository; they need the environment variable BBPEPS_ARCHIVE, the folder that holds its results/ and
results_bposd/.
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

from common import COLOUR_P, GROSS_P, entropy_rng, error, make_code, tag

OLD = os.environ.get('BBPEPS_ARCHIVE', '')     # the earlier run (not public), see the docstring


def load(path):
    names = glob.glob(path + '*')
    if not names:
        return None
    opener = gzip.open if names[0].endswith('.gz') else open
    return {r['shot']: r for r in map(json.loads, opener(names[0], 'rt'))}


what = sys.argv[1]
if what in ('archive', 'bposd') and not OLD:
    sys.exit('set BBPEPS_ARCHIVE to the folder of the earlier run (not part of this repository)')
if what == 'archive':
    new_dir = sys.argv[2]
    for name, size, ps in (('gross', (12, 6), [p for p, _ in GROSS_P]), ('colour', (15, 15), COLOUR_P)):
        for p in ps:
            new, old = load(os.path.join(new_dir, tag(name, *size, p) + '.jsonl')), load(f'{OLD}/results/{tag(name, *size, p)}.jsonl')
            ids = sorted(set(new) & set(old))
            assert len(ids) >= 20, (name, p, len(ids))
            worst = 0.0
            for i in ids:
                a, b = new[i], old[i]
                assert a['success'] == b['success'], (name, p, i, 'decision')
                worst = max(worst, abs(a['max_q'] - b['max_q']))
                if name == 'gross':
                    assert a['chains_for_decision'] == b['groups'], (name, p, i, 'chains')
                    worst = max(worst, abs(a['H_marginal'] - b['H_marginal']))
                else:
                    worst = max(worst, abs(a['H'] - b['H']))
            assert worst < 2e-5, (name, p, worst)
            print(f'{name} {size} p={p}: {len(ids)} shots equal to the archived run (decision, chains), largest difference '
                  f'{worst:.1e}: ok', flush=True)
elif what == 'bposd':
    new_dir = sys.argv[2]
    for p, _ in GROSS_P:
        new, old = load(os.path.join(new_dir, tag('gross', 12, 6, p) + '.jsonl')), load(f'{OLD}/results_bposd/{tag("gross", 12, 6, p)}.jsonl')
        ids = sorted(set(new) & set(old))
        assert all(new[i]['weight'] == old[i]['weight'] for i in ids), 'the errors differ'
        line = [f'gross p={p}: {len(ids)} shots, the same errors;']
        for key in ('osd0', 'osd_cs10'):
            a, b = np.array([new[i][key + '_fail'] for i in ids]), np.array([old[i][key + '_fail'] for i in ids])
            line.append(f'{key}: {a.mean():.4f} here, {b.mean():.4f} archived, {int((a != b).sum())} shots differ;')
            se = np.sqrt(max(b.mean() * (1 - b.mean()), 1e-4) / len(ids))
            assert abs(a.mean() - b.mean()) < 4 * se and (a != b).mean() < 0.05, (p, key)
        print(' '.join(line), 'ok', flush=True)
elif what == 'distance':
    from bbpeps import x_distance
    for size, want in (((6, 6), 6), ((9, 6), 10), ((12, 6), 12)):
        code = make_code('gross', *size)
        d = x_distance(code, backend='cupy', dtype='float32', max_bytes=8 * 2 ** 30)
        assert d == want, (size, d)
        print(f'gross polynomials on {size}: [[{code.n},{code.k}]], X distance {d} from the min-plus chain: ok', flush=True)
elif what == 'kernels':
    from bbpeps import MLDecoder
    for name, size, ps, n in (('gross', (6, 6), (0.04, 0.10), 12), ('gross', (9, 6), (0.04, 0.10), 8), ('gross', (12, 6), (0.04, 0.10), 8),
                              ('colour', (12, 12), (0.10,), 8), ('colour', (15, 15), (0.10,), 2)):
        code = make_code(name, *size)
        for p in ps:
            gpu = MLDecoder(code, p, backend='cupy', dtype='float32', max_bytes=8 * 2 ** 30)
            ref = (MLDecoder(code, p, backend='cupy', dtype='float64', max_bytes=8 * 2 ** 30) if size == (15, 15)
                   else MLDecoder(code, p, backend='c', dtype='float64', max_bytes=16 * 2 ** 30))
            worst = 0.0
            for i in range(n):
                e = error(code, name, *size, p, i)
                if name == 'gross':
                    a, b = (d.adaptive(e, entropy=True, rng=entropy_rng(name, *size, p, i)) for d in (gpu, ref))
                    assert a.best == b.best and a.chains_for_decision == b.chains_for_decision, (name, size, p, i)
                    worst = max(worst, abs(a.max_q - b.max_q), float(abs(a.marginal - b.marginal).max()), abs(a.entropy - b.entropy))
                else:
                    a, b = gpu.posterior(e), ref.posterior(e)
                    assert a.best == b.best, (name, size, p, i)
                    worst = max(worst, float(abs(a.q - b.q).max()), abs(a.log_ps - b.log_ps) * 1e-3)
            assert worst < 2e-5, (name, size, p, worst)
            line = f'{name} {size} p={p}: GPU float32 == float64 reference on {n} shots, largest difference {worst:.1e}'
            if name == 'gross' and size != (12, 6):        # Algorithm 1 against all classes
                e = error(code, name, *size, p, 0)
                a, full = gpu.adaptive(e), gpu.posterior(e)
                marg = np.array([full.q[h2 ^ gpu._twist_classes].sum() for h2 in gpu._chains])
                assert a.best == full.best and abs(a.max_q - full.q.max()) < 2e-5 and abs(marg - a.marginal).max() < 2e-5
                line += '; Algorithm 1 == full posterior (class, max q, marginals)'
            print(line + ': ok', flush=True)
