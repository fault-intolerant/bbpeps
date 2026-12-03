"""Shared by the scripts of data/: the codes, the data points and the error of every shot.

Shot i of a data point always has the same error, whatever decoder is run on it.  The seeds are
those of an earlier run with dedicated GPU kernels (not part of this repository), so the gross code on
12 x 6 and the colour code on 15 x 15 have, shot by shot, the errors of that run.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(DATA), 'src'))     # the package of this repository, installed or not

from bbpeps import BBCode  # noqa: E402

SEED = 20261111
# name: (family of bbpeps, number in the seed, decoder mode)
CODES = {'gross': ('gross', 1, 'adaptive'), 'colour': ('colour', 3, 'full')}
GROSS_P = [(0.04, 8000), (0.05, 5000), (0.06, 5000), (0.07, 2000), (0.08, 2000), (0.09, 2000), (0.10, 2000), (0.11, 2000)]
COLOUR_P = [0.100, 0.105, 0.110, 0.115, 0.120]
# (code, Lx, Ly, p, shots), in the order of the production run
POINTS = ([('gross', 6, 6, p, n) for p, n in GROSS_P] + [('gross', 12, 6, p, n) for p, n in GROSS_P]
          + [('colour', L, L, p, 70000) for L in (6, 9, 12) for p in COLOUR_P]
          + [('colour', 15, 15, p, 4000) for p in COLOUR_P]
          + [('gross', 9, 6, p, n) for p, n in GROSS_P])


def ppm(p):
    return int(round(p * 1e6))


def tag(name, Lx, Ly, p):
    return f'{name}_{Lx}x{Ly}_p{ppm(p):06d}'


def make_code(name, Lx, Ly):
    return BBCode.named(CODES[name][0], Lx, Ly)


def error(code, name, Lx, Ly, p, shot):
    """The X error of a shot: a 0/1 array over the qubits of ``code``."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, CODES[name][1], Lx, Ly, ppm(p), shot]))
    e = np.zeros(code.n, dtype=np.uint8)
    if name == 'gross':                 # the archived run drew a (column, type, row) array
        v = rng.random((Lx, 2, Ly)) < p
        for col, typ, row in zip(*np.nonzero(v)):
            e[code.qubit(int(typ), -int(col), -int(row))] = 1
    else:                               # one number per qubit, in the order of BBCode.qubit
        e[rng.random(code.n) < p] = 1
    return e


def entropy_rng(name, Lx, Ly, p, shot):
    return np.random.default_rng(np.random.SeedSequence([SEED, CODES[name][1], Lx, Ly, ppm(p), shot, 1]))


def done_shots(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json_loads(line)['shot'])
            except Exception:
                pass
    return done


def json_loads(line):
    import json
    return json.loads(line)
