"""Virtual symmetries of the Steiner-tree tensor (Secs. III B and III C of the paper).

A virtual symmetry flips some of the bits alpha_t of a tensor and applies X to the virtual qubits
that carry a flipped bit.  It leaves the tensor unchanged if the parities a and b are unchanged, and
the X's of neighboring tensors cancel on every bond if it comes from a code symmetry lambda of an
``AnyonModule``: in the tensor of the cell v, alpha_t (the copy of c_{v-t}) flips if lambda_{v-t} = 1.
"""
from __future__ import annotations

import numpy as np

from ..core import gf2
from ..decoding.transfer import TransferEngine


def leg_monomials(tensor, cell=(0, 0)):
    """The monomial tau_{v-t} of every virtual qubit of the tensor at the cell v, per leg, as the
    exponent pair v - t (Fig. 5(a) of the paper for v at the origin)."""
    return {n: tuple((cell[0] - t[0], cell[1] - t[1]) for t in tensor.legs[n]) for n in 'LRDU'}


def virtual_symmetry(tensor, module, m, cell=(0, 0)):
    """The virtual symmetry of the tensor at ``cell`` for the code symmetry with label ``m``.

    Returns {'bits': {t: 0/1}, 'L': (..), 'R': (..), 'D': (..), 'U': (..)}; a 1 on a leg is an X on
    that virtual qubit.  A virtual qubit is flipped if lambda is 1 on its monomial; for a basis label
    m = e_i this means that the class of its monomial contains [tau_{u_i}] (Sec. III B).
    """
    m = np.asarray(m, dtype=np.int64)
    bits = {t: int(m @ module.coords(cell[0] - t[0], cell[1] - t[1])) & 1 for t in tensor.vertices}
    out = {'bits': bits}
    out.update({n: tuple(bits[t] for t in tensor.legs[n]) for n in 'LRDU'})
    return out


def preserves_parities(tensor, bits):
    """True if the flips leave both physical legs unchanged."""
    return sum(bits[t] for t in tensor.f) % 2 == 0 and sum(bits[t] for t in tensor.g) % 2 == 0


def pull_through(tensor, symmetry, dense=None):
    """Check the pulling-through condition T (X_L x X_D) = (X_R x X_U) T, Eq. (10)."""
    T = tensor.dense() if dense is None else dense
    val = lambda n: sum(b << k for k, b in enumerate(symmetry[n]))  # noqa: E731
    perm = lambda size, m: np.arange(size) ^ m  # noqa: E731
    S = T[:, :, perm(tensor.D_x, val('L'))][:, :, :, perm(tensor.D_x, val('R'))]
    S = S[:, :, :, :, perm(tensor.D_y, val('D'))][:, :, :, :, :, perm(tensor.D_y, val('U'))]
    return np.array_equal(S, T)


def local_symmetry_dim(tensor):
    """log2 of the number of bit flips of one tensor that preserve a and b."""
    idx = {t: i for i, t in enumerate(tensor.vertices)}
    rows = [sum(1 << idx[t] for t in P) for P in (tensor.f, tensor.g)]
    return len(tensor.vertices) - gf2.rank(rows)


def string_logical(code, module, m):
    """l(lambda): the X operator (qubit mask) that the string of a code symmetry on a vertical cut
    applies to the code state (Sec. III C, Eq. (11)).

    The code symmetry of ``m`` must be periodic along y with period Ly.  The string sits on the cut in
    front of the first column that the transfer engine absorbs; if the code symmetry is also periodic
    along x, the result has zero syndrome and is a logical operator winding around y.
    """
    I = np.eye(module.dim, dtype=np.uint8)
    if (((gf2.mat_pow(module.My, code.Ly) ^ I).T @ np.asarray(m, dtype=np.int64)) % 2).any():
        raise ValueError(f'the code symmetry does not close around y on a torus with Ly = {code.Ly}')
    eng = TransferEngine(code)
    lam = module.code_symmetry(m, range(eng.w), range(code.Ly))
    kappa = sum(int(lam[i, j]) << (i * code.Ly + j) for i in range(eng.w) for j in range(code.Ly))
    return eng.string_logical(kappa)
