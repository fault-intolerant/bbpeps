"""Builds the optional C kernel.  If no compiler is available the package still installs and the
transfer engine falls back to NumPy.

    python setup.py build_ext --inplace     # build next to the sources (no install needed)
    python -m pip install -e .              # or install in editable mode
"""
from setuptools import Extension, setup

setup(ext_modules=[Extension(
    'bbpeps.decoding._ckernel', ['src/bbpeps/decoding/_ckernel.c'],
    extra_compile_args=['-O3'], optional=True)])
