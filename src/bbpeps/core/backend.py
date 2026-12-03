"""Array backend: NumPy on the CPU, CuPy on the GPU.  The engine code is the same for both."""
from __future__ import annotations

import numpy as np


def get_xp(backend='numpy'):
    """'numpy', 'cupy', or 'auto' (CuPy if it is installed and a GPU is visible)."""
    if backend in ('numpy', 'cpu'):
        return np
    if backend in ('cupy', 'gpu', 'auto'):   # 'auto' falls back to the CPU
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            return cp
        except Exception:
            if backend == 'auto':
                return np
            raise
    raise ValueError(f'unknown backend {backend!r}')


def to_numpy(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)
