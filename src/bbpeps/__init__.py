"""bbpeps: PEPS for bivariate bicycle codes, exact ML decoding and virtual symmetries.

Subpackages
    core      BB codes and general CSS codes on a torus, GF(2) linear algebra, array backends
    peps      Steiner trees and forests, the PEPS tensors, bounds on the bond dimension
    decoding  transfer engine (NumPy, C, CuPy), ML decoder, sampling
    anyons    the anyon module, code symmetries and virtual symmetries
    draw      TikZ figures
The most used names are also available here.
"""
from .core import BBCode, CSSCode, NAMED_CODES, gf2, parse_poly, poly_str
from .peps import (ForestTensor, PEPSTensor, search_placements, Tree, bond_bounds, code_tree, pareto_trees,
                   steiner_tree)
from .decoding import (MLDecoder, Posterior, TransferEngine, brute_force_posterior, distance, have_c_kernel,
                       sample, summarize, x_distance)
from .anyons import AnyonModule, virtual_symmetry, string_logical

__version__ = '0.1.0'
__all__ = [
    'BBCode', 'CSSCode', 'NAMED_CODES', 'gf2', 'parse_poly', 'poly_str',
    'ForestTensor', 'PEPSTensor', 'search_placements', 'Tree', 'bond_bounds', 'code_tree', 'pareto_trees',
    'steiner_tree',
    'MLDecoder', 'Posterior', 'TransferEngine', 'brute_force_posterior', 'distance', 'have_c_kernel',
    'sample', 'summarize', 'x_distance',
    'AnyonModule', 'virtual_symmetry', 'string_logical',
]
