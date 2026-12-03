"""BP+OSD on the errors of sample_ml.py (same seeds); one JSON line per shot in data/bposd/<tag>.jsonl.

  python sample_bposd.py gross 12 6 --p 0.10 --shots 2000        (CPU; needs the ``ldpc`` package)

Bit-flip noise, code capacity: X errors, the syndrome of the Z checks, the decoder is told the true p.
A shot fails if error + correction is not an X stabilizer.  The two decoders of the paper:
  osd0      min-sum BP (scaling 0.625, at most 1000 iterations), then OSD of order 0;
  osd_cs10  the same BP, then OSD with a combination sweep of order 10.
"""
import argparse
import json
import os
import time

import ldpc
import numpy as np
import scipy.sparse as sp
from ldpc import BpOsdDecoder

from common import CODES, DATA, done_shots, error, make_code, tag

ap = argparse.ArgumentParser()
ap.add_argument('code', choices=list(CODES))
ap.add_argument('size', type=int, nargs=2)
ap.add_argument('--p', type=float, required=True)
ap.add_argument('--shots', type=int, required=True)
ap.add_argument('--out', default=os.path.join(DATA, 'bposd'))
a = ap.parse_args()
name, (Lx, Ly), p = a.code, a.size, a.p
code = make_code(name, Lx, Ly)
H = sp.csr_matrix(code.matrices()[1])
kw = dict(error_rate=p, bp_method='minimum_sum', ms_scaling_factor=0.625, max_iter=1000)
DEC = {'osd0': BpOsdDecoder(H, osd_method='osd_0', osd_order=0, **kw),
       'osd_cs10': BpOsdDecoder(H, osd_method='osd_cs', osd_order=10, **kw)}
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, tag(name, Lx, Ly, p) + '.jsonl')
done = done_shots(path)
out = open(path, 'a')
t0 = time.perf_counter()
for i in range(a.shots):
    if i in done:
        continue
    e = error(code, name, Lx, Ly, p, i)
    s = (H @ e) % 2
    rec = dict(shot=i, p=p, weight=int(e.sum()))
    for key, d in DEC.items():
        c = np.asarray(d.decode(s.astype(np.uint8)), dtype=np.uint8)
        assert np.array_equal((H @ c) % 2, s)
        rec[key + '_fail'] = bool(code.class_of(e ^ c) != 0)
        rec[key + '_bp_converged'] = bool(d.converge)
    out.write(json.dumps(rec) + '\n')
out.close()
print(json.dumps(dict(file=path, ldpc=ldpc.__version__, wall=round(time.perf_counter() - t0, 1))), flush=True)
