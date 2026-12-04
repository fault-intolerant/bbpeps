# bbpeps

[![arXiv](https://img.shields.io/badge/arXiv-2612.05901-b31b1b.svg)](https://arxiv.org/abs/2612.05901) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24813240.svg)](https://doi.org/10.5281/zenodo.24813240)

Companion code for the paper

> **From Steiner trees to exact maximum-likelihood decoding of the gross code: an explicit PEPS representation of bivariate bicycle codes and its applications**, [arXiv:2612.05901](https://arxiv.org/abs/2612.05901).

Given the two polynomials $`f`$, $`g`$ of a bivariate bicycle (BB) code it builds the Steiner-tree PEPS tensor, decodes exactly by contracting the PEPS, and computes the anyon module and the code symmetries.
For a translation-invariant CSS code given by its matrix $`H_X^\dagger`$ it builds the Steiner-forest tensor in any dimension and decodes in two dimensions; the anyon module and the virtual symmetries are for BB codes only, as in the paper.

Version 0.1.0, released with the paper. Names and symbols follow the paper; section, equation and figure numbers refer to arXiv:2612.05901v1.
The data of the paper, the scripts that sampled them and the scripts that draw its figures are in [`data/`](data/README.md).

## Install and test

Only NumPy (≥ 2.0) is required. A C compiler is optional: with one, `pip` builds a small C kernel that makes the decoder much faster on the CPU; without one the package still installs and uses NumPy. CuPy is optional and enables the GPU backend.

    git clone https://github.com/fault-intolerant/bbpeps.git && cd bbpeps
    python3 -m venv .venv && .venv/bin/python -m pip install -e '.[test]'   # builds the C kernel
    .venv/bin/python -m pytest          # 235 tests, under a minute; 9 more on a machine with CuPy and a GPU
    .venv/bin/python -c "import bbpeps; print(bbpeps.have_c_kernel())"

Without installing, `python3 setup.py build_ext --inplace` builds the kernel next to the sources (needs setuptools), and `python3 -m pytest` finds the package through `pythonpath = ["src"]`.

## Layout

    pyproject.toml, setup.py     packaging; setup.py only declares the optional C extension
    src/bbpeps/
        core/        css.py (CSSCode, the named codes), code.py (TorusCode, BBCode), gf2.py, backend.py
        peps/        steiner.py, forest.py (ForestTensor), tensor.py (PEPSTensor), bounds.py
        decoding/    transfer.py, _ckernel.c, decoder.py, sampling.py, coherent.py
        anyons/      module.py (AnyonModule), symmetry.py
        draw.py      TikZ figures
        __main__.py  command line
    tests/
    data/                        the data of the paper, the scripts that sampled them, the figures of the paper
    PERFORMANCE-NOTES.md         what was tried to make the kernels fast, and earlier measurements

The most used names are re-exported at the top level (`from bbpeps import BBCode, MLDecoder, ...`).

## Quick start

    python3 -m bbpeps info gross --size 12 6          # tree, tensor, bounds, anyons, decoder plan
    python3 -m bbpeps info x3+y+y2 y3+x+x2            # any pair of polynomials
    python3 -m bbpeps sample color --size 6 6 --p 0.09 0.10 0.11 --shots 1000 --out color6_p{p}.jsonl
    python3 -m bbpeps sample q30 --size 10 6 --p 0.1 --shots 200 --gpu
    python3 -m bbpeps sample q30 --size 10 6 --p 0.1 --shots 200 --threads 4   # C kernel on 4 cores
    python3 -m bbpeps draw gross --symmetry 1 --out gross.tex   # TikZ in the style of the paper
    python3 -m bbpeps forest color488 --torus 4 4 --search 1     # Steiner forest of a general CSS code (Sec. III D)
    python3 -m bbpeps forest toric3d_2 --torus 3 3 3            # three dimensions
    python3 -m bbpeps sample color488 --size 12 12 --p 0.08 --shots 100   # decoder for a general 2D code

```python
import numpy as np
from bbpeps import BBCode, PEPSTensor, MLDecoder, AnyonModule, distance

code = BBCode('xy+x2y', '1+y+x2y2', 5, 3)        # the [[30,4,5]] code
T = PEPSTensor.from_code(code)                   # D_x = D_y = 4
assert T.contract_gf2(5, 3)                      # the network is the code state

dec = MLDecoder(code, p=0.05)                    # C kernel if built, float32; backend='cupy' for the GPU
e = np.zeros(code.n, dtype=np.uint8); e[[3, 20]] = 1
post = dec.posterior(e)                          # exact q(h | s) for all 2^k classes
fix = dec.decode(code.syndrome(e))               # ML correction for a syndrome
print(distance(code))                            # 5, from the min-plus chain

R = AnyonModule(code.f, code.g)                  # the anyon module R / (fbar, gbar), Sec. III B
print(R.basis, R.order('x'), R.order('y'), R.k(5, 3))
```

## Modules

| Module | Content | Paper |
|---|---|---|
| `core.code` | BB code on a torus: checks, $`k`$, logical operators $`\ell_h`$, classes, syndromes, reference errors; `dual()` for $`Z`$ errors (not in the paper) | Sec. II |
| `core.css` | General translation-invariant CSS code from the matrix $`H_X^\dagger`$ (and $`H_Z`$) in any dimension: checks, $`k`$, code symmetries and entanglement on a torus; the named codes: the BB codes, the 4.8.8 color code, the three-dimensional toric code $`\mathrm{TC}_1^{(3)}`$ (`toric3d_1`) and, not in the paper, its dual $`\mathrm{TC}_2^{(3)}`$ (`toric3d_2`) | Secs. II, III D |
| `peps.steiner` | Rectilinear Steiner trees in any dimension: exact Pareto front of $`(n_1,\dots,n_D)`$ (Dreyfus–Wagner with vector costs) | Sec. III A |
| `peps.tensor` | `PEPSTensor`, the tensor of the tree of a BB code, with the bond dimensions $`D_x=2^{n_x}`$, $`D_y=2^{n_y}`$ and the tensors of Eqs. (7) and (8): the `ForestTensor` of one tree with the legs named $`L`$, $`R`$, $`D`$, $`U`$ | Sec. III A |
| `peps.forest` | The Steiner-forest tensor of a CSS code in any dimension; exact GF(2) contraction on any torus; numeric overlap; search over the cells (not in the paper) with the entanglement bound of each | Secs. III A, III D |
| `peps.bounds` | Extents $`w_x, w_y`$ and the entanglement of a strip (the entanglement bound); the translation bound is experimental | Sec. III A |
| `anyons.module` | The anyon module, the quotient ring $`\mathcal A=R/(\bar f,\bar g)`$ of a BB code: monomial basis, expansions $`\kappa_i(w)`$, the code symmetries $`\lambda=\sum_im_i\lambda^{u_i}`$, $`M_x`$, $`M_y`$, $`k`$ on a torus, the anyon-preserving superlattice; return periods and twist defects are experimental | Secs. III B, III C |
| `anyons.symmetry` | Virtual symmetries of the tensor from a code symmetry, Eq. (10), the logical operator $`\ell(\lambda)`$ of a string, Eq. (11) | Secs. III B, III C |
| `decoding.transfer` | Exact column-transfer engine (sum-product and min-plus) with three kernels: NumPy, C (multithreaded), CuPy | Secs. IV A, IV B |
| `decoding.decoder` | `MLDecoder` for BB codes and any `TorusCode` (two dimensions, several qubits and checks per cell): full posterior, Algorithm 1 (`adaptive`), ML correction; class minimum weights and distance (not in the paper); brute-force reference | Secs. IV A, IV B |
| `decoding.sampling` | Reproducible, resumable sampling of the logical error rate and the coherent information (the data of the paper were sampled by the scripts in `data/scripts/`, see `data/README.md`) | Sec. IV C |
| `decoding.coherent` | Coherent $`X`$ rotations: the class amplitudes $`W^{\mathrm{coh}}_h(s)`$ from the same chains with complex caps, the entanglement fidelity of the decisions $`\hat h`$ and $`\hat h^{\mathrm{coh}}`$; the best logical unitary (not in the paper) | Sec. IV D |
| `draw` | TikZ figures: tree, tensor wiring (with a virtual symmetry marked), code symmetry | Figs. 2–5 |

## Conventions

They are those of the paper (Secs. II, III A and III B). The cell $`v=(v_x,v_y)`$ has index $`v_xL_y+v_y`$; its $`a`$ qubit has index $`v_xL_y+v_y`$ and its $`b`$ qubit $`L_xL_y+v_xL_y+v_y`$.

- $`H_X^\dagger c=(fc,\,gc)`$, $`H_Z(e_a,e_b)=ge_a+fe_b`$, and $`(\tau_uc)_v=c_{v-u}`$ with $`\tau_u=x^{u_x}y^{u_y}`$.
- In the tensor of the cell $`v`$, the bit $`\alpha_t`$ is the copy of the selector $`c_{v-t}`$. A horizontal edge from $`t`$ to $`t+\hat x`$ gives a right leg with $`\alpha_t`$ and a left leg with $`\alpha_{t+\hat x}`$; a vertical edge from $`t`$ to $`t+\hat y`$ gives an upper leg with $`\alpha_t`$ and a lower leg with $`\alpha_{t+\hat y}`$. `PEPSTensor.dense()` is `T[a, b, L, R, D, U]`, and a leg has the value $`\sum_kb_k2^{k-1}`$ over its virtual qubits $`b_1,b_2,\dots`$
- **Order of the virtual qubits in a leg.** The $`k`$-th qubit of each side belongs to the $`k`$-th edge of that direction, with the edges ordered lexicographically by their lower (left) end $`t`$, first $`t_x`$, then $`t_y`$. In the pictures of the paper, where $`\alpha_t`$ sits at $`-t`$, upper and lower legs are numbered from right to left and left and right legs from top to bottom. With this order the tensors are Eqs. (7) and (8) index by index (tested).
- **Charges and code symmetries** (Secs. III B and III C). One violated $`X`$ check at the cell $`u`$ has the charge $`[\tau_u]`$ in $`\mathcal A=R/(\bar f,\bar g)`$, with $`\bar f(x,y)=f(x^{-1},y^{-1})`$. A label $`m`$ is the code symmetry $`\lambda_w=\sum_im_i\kappa_i(w)`$, where $`[\tau_w]=\sum_i\kappa_i(w)[\tau_{u_i}]`$; the basis label $`e_i`$ is $`\lambda^{u_i}`$. The virtual qubits that carry $`\alpha_t`$ in the tensor of the cell $`v`$ have the monomial $`\tau_{v-t}`$ (Fig. 5(a)), and $`\lambda`$ flips them if $`\lambda_{v-t}=1`$. The Gröbner basis uses the graded reverse lexicographic order with $`y>x`$, so that the color code has the basis $`[1]`$, $`[x]`$ of Sec. III B.
- **Label shift.** `AnyonModule.label_shift('x')` $`=(M_x^{-1})^{\mathsf T}`$ maps the label of a code symmetry to the label of the same code symmetry moved by one cell along $`x`$.

## How the decoder works

Everything follows Sec. IV of the paper, and the names in the code are those of the paper. The order of contraction (the recut) and the twisted traces below are details of the implementation that the paper does not spell out.

1. **Overlap** (Eqs. (14) and (15), Sec. IV A). $`W_h(s)=2^{-k/2}\mathcal Z(r_s+\ell_h)`$ and $`\mathcal Z(r)=\mathrm{Tr}(M_0\cdots M_{L_x-1})`$. The cut stores the selectors of $`w_x`$ columns, $`w_xL_y`$ bits. The matrices are never stored: a row vector $`\langle\nu|`$ is multiplied by one $`M_i`$ after the other, and a column is absorbed one selector at a time.
   **Recut** (default; `recut=False` turns it off). A qubit is absorbed as soon as the selectors that it reads exist, and a set of selectors that every remaining qubit reads an even number of times is summed out at once. Since the trace is cyclic, the chain starts at the step where the state index is shortest. For the polynomials of the gross code this gives 17 bits instead of 18 (a working vector of $`2^{18}`$ instead of $`2^{19}`$ entries) and half as many start vectors. Which sense of the sweep allows it depends on the code, so `direction='auto'` builds both (`'x'` and `'-x'`) and keeps the cheaper one. Also not in the paper: code symmetries of the cylinder that do not close around the torus (2 of 6 on the $`9\times6`$ torus) reduce the start vectors further, from $`2^{14}`$ to $`2^{11}`$ there.
2. **Flux sectors** (Sec. IV B, Eq. (17) and its footnote). A closed string flips the basis states of the cut, $`\nu\to\nu+\kappa_m`$, and commutes with the chain $`M`$. The code uses the twisted traces
   ```math
   \mathrm{Tr}(\Gamma_mM)=\sum_\chi(-1)^{\chi\cdot m}\mathrm{Tr}M_\chi=2^{k/2}\,W_{h_2+\gamma(m)}(s),\qquad \mathrm{Tr}(\Gamma_mM)=2^{k/2}\sum_\nu\langle\nu|M|\nu+\kappa_m\rangle,
   ```
   with $`\nu`$ over one representative of every orbit, in non-negative arithmetic. One chain, capped with $`r_s+\ell_{h_2}`$, gives the weights of the $`2^{k_1}`$ classes $`h_2+\gamma(m)`$, with $`\gamma(m)`$ the logical class of the string of $`\lambda_m`$ and $`k_1`$ the rank of $`\gamma`$ (`MLDecoder.posterior`; the docstrings write $`\theta`$ for $`\gamma`$).
3. **Many logical qubits** (Algorithm 1 in Sec. IV B, `MLDecoder.adaptive`). The marginal weight needs only the trivial sector,
   ```math
   \bar W_{h_2}=\sum_mW_{h_2+\gamma(m)}=2^{k_1-k/2}\mathrm{Tr}M_{\chi=0},
   ```
   computed with the blocks $`M_{i,0}(\nu,\nu')=\sum_\mu M_i[\nu,\nu'+\kappa_\mu]`$, which are $`2^{k/2}`$ times smaller than $`M_i`$. Full chains are then run in decreasing order of $`\bar W_{h_2}`$ and stop as soon as the best class weight exceeds the next marginal (strictly, so that tied classes are all found); the ML class and $`\max_hq`$ are exact. The posterior entropy, needed for the coherent information of Sec. IV C, uses the chain rule with one sample $`h_2^*\sim q(h_2|s)`$, which is unbiased (not in the paper).

Which classes one chain gives is found by GF(2) linear algebra, so the decoder also works on tori where a string gives a stabilizer (Secs. III C and IV B). The vector is rescaled after every column, so float32 is safe.

Not in the paper, added here: decoding of $`Z`$ errors (the same engine on `code.dual()`), error rates that differ from qubit to qubit, and the distance from the same chain in the (min, +) semiring.

`MLDecoder.decode(syndrome)` returns the ML correction; with more than four chains it uses Algorithm 1.
Tori shorter than a check along the sweep ($`L_x<w_x`$) are decoded without the recut; there a selector is on the cut more than once, and a string flips it once for every period between it and the columns that read it.

Two options of the GPU kernel (`MLDecoder(..., generated=, rescale_every=)`, `--array-kernel`, `--rescale-every`):

- `generated=False`: one CUDA kernel that reads its passes from arrays and is compiled once, instead of one compiled kernel for every different pass of a program. Slower per shot on large codes, but without the 3 to 11 s of compilation per program: the choice for many small codes.
- `rescale_every=N`: the vector is rescaled after every $`N`$ columns instead of after every column. This saves a pass over the vector per skipped column; the results then differ in the last digits of float32, so the default is 1, which reproduces the data in `data/` bit by bit. After an overflow, or when all row vectors of a shot underflow, the call is repeated with $`N=1`$.

**Coherent errors** (Sec. IV D). `decoding.coherent.CoherentDecoder(code, theta)` contracts the same chains with the caps $`(\cos\theta,-i\sin\theta)`$ and gives, per sampled error of the twirl, the values $`|W^{\mathrm{coh}}_{\hat h}(s)|^2/\sum_hW_h(s)`$ whose mean is $`F_e`$ (importance sampling), for the decision of the twirl and for $`\hat h^{\mathrm{coh}}`$, and the ratio $`w(s)`$ that serves as a control variate. All chains are contracted. Complex weights run on the NumPy and GPU kernels; the C kernel has no complex arithmetic and a warning says so.

## General CSS codes and the choice of the cell

`CSSCode(hx_dagger, hz)` takes the matrix $`H_X^\dagger`$ of Sec. III D, "Beyond BB codes": one row per qubit of a cell, one column per $`X`$ check, entries Laurent polynomials in $`x`$, $`y`$, $`z`$ (the dimension is that of the variables used). The $`X`$ check $`c`$ at the cell $`u`$ acts on the qubit $`a`$ of the cell $`u+t`$ for every monomial $`t`$ of the entry $`(a,c)`$; the optional $`H_Z`$ has one row per $`Z`$ check, and the $`Z`$ check $`b`$ at $`v`$ reads the qubits $`a`$ at $`v-t`$. `ForestTensor(code)` builds one Steiner tree per check, the forest of the paper; its legs are ordered by check, then by the lower end of the edge, so that for a BB code it is `PEPSTensor` index by index (tested). The examples of Sec. III D are tested: the 4.8.8 color code (the octagon gives the legs of Eq. (7), the bit $`\beta`$ of the square is on no leg, Fig. 6) and the three-dimensional toric code $`\mathrm{TC}_1^{(3)}`$ with all bonds 2 (Fig. 7); so is its dual $`\mathrm{TC}_2^{(3)}`$ with all bonds 4, which is not in the paper. Each contracts to the code state on several tori. The anyon module and the virtual symmetries (`anyons`) take the two polynomials of a BB code; for a general code the decoder finds the code symmetries on the torus by linear algebra.

**Is the Steiner forest the best one?** For a given matrix:

- `pareto_trees` computes the exact Pareto front of $`(n_1,\dots,n_D)`$ for every check (Dreyfus–Wagner with vector costs, restricted to the bounding box, which loses nothing). So the shortest forest, i.e. the smallest product of the bond dimensions, is exact, and so is every trade-off between directions. The earlier search with a few weights could miss points of the front; an example with front $`(4,4)`$, $`(6,3)`$, $`(8,2)`$ is in the tests.
- The trees of different checks do not interact, so the forest front is the sum of the fronts of the trees.

Which qubits share a cell is a choice that the matrix fixes and the code does not: moving the qubit $`a`$ of every cell by $`d_a`$ cells multiplies row $`a`$ by $`\tau_{d_a}`$, and relabelling the lattice by an integer matrix of determinant $`\pm1`$ transforms all exponents. The code and its state are the same; the trees are not. The gross code written as $`f'=x^{-1}g`$, $`g'=y^{-1}f`$ (the $`b`$ qubits in other cells, $`a`$ and $`b`$ exchanged) needs $`4+4`$ edges, $`D=16`$; `search_placements` finds the shift back to Eq. (4) with $`3+3`$. `entanglement_bound(code, L)` gives, for a choice of the cells, the lower bound on every $`n_i`$ that the entanglement of a half-torus strip imposes on any PEPS with one tensor per cell on the torus $`L`$: on $`12\times12`$ it is $`(4,4)`$ for the shifted form and $`(3,3)`$ for Eq. (4), so the tree of the paper is optimal (Sec. III A) and the other cells cannot do better than $`D=16`$. Not in the paper.

The forest is the best tensor among those whose wires copy single selectors. It need not be the best PEPS: the entanglement bound leaves a gap for the color code ($`(1,1)`$ against the tree's $`(1,2)`$, an open question of Sec. V) and for $`\mathrm{TC}_2^{(3)}`$ ($`(1,1,1)`$ on $`4\times4\times4`$ against $`(2,2,2)`$).

**Decoding general codes in two dimensions.** `TorusCode(css, Lx, Ly)` puts a two-dimensional `CSSCode` with $`H_Z`$ on a torus; `BBCode` is the special case, with the same checks in the same order. `MLDecoder`, the recut, the flux sectors, Algorithm 1, the min-plus distance and the three kernels work unchanged: a selector is now labelled by its check as well as its column and row, and a qubit reads the selectors of all entries in its row of $`H_X^\dagger`$. For the 4.8.8 color code the selectors of the squares are summed out at once, so the cut holds one octagon selector per row ($`2^{L_y}`$ states); on $`L\times L`$ tori $`k=4`$ and $`d=2L`$. Validated against brute force on small tori of the 4.8.8 and toric codes (all sweep directions, with and without the recut), C kernel in float64 and float32, Algorithm 1 and $`Z`$ errors. On the GPU (RTX 4090 D, 20 Nov) float64 equals NumPy to $`2\times10^{-15}`$ (4.8.8 up to $`12\times12`$, toric $`5\times5`$) and float32 to $`5\times10^{-8}`$ ($`4\times10^{-7}`$ for Algorithm 1). Full posterior of the 4.8.8 color code on the GPU in float32 (cut of $`L_y`$ bits): 1.27 s per shot on $`14\times14`$ and 25 s on $`16\times16`$, where the first shot, with the compilation of 52 kernels, takes 45 s. In three or more dimensions only the tensor is built (`ForestTensor`).

## Experimental, not in the paper

Marked as experimental in the docstrings; they may change or be removed in a later version.

- `bond_bounds(...)['translation']` (with `'return_period'` and `'condition'`): a bound on $`D_x`$ when $`D_y=2^{w_y}`$ from translations that permute the anyons. Its proof has not been checked.
- `AnyonModule.return_period`, `twist_dimension`, `fractionalization_trivial`.

## Validation

- Class posteriors and $`\ln P(s)`$ agree with brute-force enumeration of all stabilizers to $`10^{-9}`$ (relative) for 11 polynomial pairs and tori, in both sweep directions and with and without the recut, with uniform and non-uniform rates, on the NumPy kernel and on the C kernel.
- Distances from the min-plus chain agree with brute force; $`d=6`$, $`10`$, $`12`$ for the polynomials of the gross code on $`6\times6`$, $`9\times6`$, $`12\times6`$, and $`d=5`$, $`6`$ for the $`[[30,4,5]]`$ code on $`5\times3`$ and $`10\times3`$.
- The tensors of the color code and of the gross code equal Eqs. (7) and (8) entry by entry; all tensors contract to the code state over GF(2), and the numeric overlap equals the selector sum.
- Anyon module of the gross code: dimension 8; the strip entropy is $`S=6L_y`$ minus the number of code symmetries on the torus. Color code: basis $`[1]`$, $`[x]`$, the class of a check depends only on $`w_x+w_y`$ modulo 3, and the code symmetries $`\lambda^{(0,0)}`$ and $`\lambda^{(1,0)}`$ flip the legs of Fig. 5.
- Code symmetries: those of the periodic labels span $`\ker H_X^\dagger`$ on the torus; $`k=2\dim\ker H_X^\dagger`$ agrees with the rank count on seven tori for seven codes; every code symmetry is a virtual symmetry of the dense tensor and its $`X`$'s cancel on every bond; the strings give $`k/2`$ independent logical operators.
- Algorithm 1: $`\mathrm{Tr}M_{\chi=0}`$ equals the sum of all twisted traces; the marginal weights equal the full posterior summed over $`m`$; the ML class, the tied classes, $`\max_hq`$ and $`\ln P(s)`$ equal those of the full posterior; the chain-rule estimate averaged over $`h_2^*`$ equals the posterior entropy (eight codes and tori, NumPy and C).
- Gross code against an earlier run: with the errors regenerated from the seeds of an earlier run with kernels written for the gross code alone (not part of this repository), the first 40 shots at $`p=0.10`$ and at $`p=0.07`$ agree shot by shot in $`\max_hq`$, in the entropy of $`q(h_2|s)`$, in the number of full chains and in the decision, to $`5\times10^{-7}`$ (GPU kernel in float32 against the float64 of the earlier run; the C kernel in float32 on the first 8 shots, to $`4\times10^{-7}`$). The production run in `data/` repeats this check on all shots (see `data/README.md`).
- The recut against the cut between two columns: the weights of all classes of a chain and the trace of the trivial sector agree to $`10^{-10}`$ for six codes, in both senses of the sweep; all four sweep directions give the same posterior.
- GPU (RTX 4090 D, CuPy 14.2): float64 equals the CPU to $`10^{-16}`$, float32 to $`4\times10^{-8}`$.
- Review of 23 Nov 2026, with checks written from the paper and not from the package: the tensors of the color code and of the gross code against Eqs. (7) and (8); the dense network contracted to the full state vector against $`\sum_c|H_X^\dagger c\rangle`$ (11 small cases); the Pareto fronts of the Steiner trees against all subsets of edges (60 random sets of points); the code symmetries of the monomial basis for 43 random pairs of polynomials ($`H_X^\dagger\lambda=0`$, duality with the basis, $`k`$ and the span on random tori, pulling through); the decoder against brute force on 60 random codes in five sweep directions, with and without the recut, on the NumPy and C kernels, and on 500 random codes on tori shorter than a check.
- GPU on the same day: both CUDA kernels against NumPy on 319 decoders (random codes, tori shorter than a check, the 4.8.8 code), complex weights on five codes, and the first shots of every class of points in `data/` (the three tori of the gross polynomials, the color code on $`12\times12`$ and $`15\times15`$), which the default settings reproduce bit by bit.

## Measured cost

Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), Linux, clang 21; GPU: RTX 4090 D, CuPy 14.2, float32. Measured on 16 Nov 2026 with the machine otherwise idle. What was tried to get there, and two tables measured before the recut, are in `PERFORMANCE-NOTES.md`. The C kernel has been built and checked with clang on macOS (arm64) and on Linux (x86-64); gcc and MSVC are untested.

**Full posterior, seconds per shot, $`p=0.1`$.**

| Code | Torus | NumPy | C float64, 1 thread | C float64, 32 threads | C float32, 1 thread | C float32, 32 threads | GPU, one shot | GPU, batched |
|---|---|---|---|---|---|---|---|---|
| colour | $`6\times6`$ | 1.4 ms | 0.57 ms | 0.56 ms | 0.22 ms | 0.22 ms | 4.8 ms | 0.03 ms (512 shots) |
| colour | $`9\times9`$ | 0.050 | 0.012 | 0.0052 | 0.0074 | 0.0037 | 5.9 ms | 0.22 ms (256) |
| colour | $`12\times12`$ | 16.5 | 1.09 | 0.100 | 0.65 | 0.058 | 0.011 | 0.017 (32) |
| $`[[30,4,5]]`$ family | $`10\times6`$ | – | 0.16 | 0.022 | 0.10 | 0.017 | 6.4 ms | 3.0 ms (32) |
| colour | $`15\times15`$ | – | – | 7.9 | – | 4.2 | 1.33 | – |

All four chains of these codes are computed (4 logical qubits). The NumPy column was measured on 15 Nov and not again. The first GPU call of a program compiles its kernels, 3 to 11 s; CuPy keeps them on disk.

**The gross code**, $`12\times6`$ (vector of $`2^{18}`$ entries, $`2^{12}`$ in the block of the trivial sector, 2048 start vectors, 64 chains of 64 classes), with Algorithm 1, seconds:

| | All 64 marginal weights | One full chain | Per shot, $`p=0.06`$ | Per shot, $`p=0.10`$ |
|---|---|---|---|---|
| GPU, decision only | 0.20 | 0.16 | 0.36 | 0.48 |
| GPU, with the estimate of $`I_c`$ | | | 0.37 | 0.57 |
| C float32, 32 threads, with the estimate of $`I_c`$ | 0.86 | 0.50 | 1.37 | 2.9 |
| C float64, 32 threads, with the estimate of $`I_c`$ | 1.31 | 1.04 | 2.4 | 5.5 |

The GPU rows are means over 12 shots, with 1.0 and 1.75 full chains per shot for the decision and 1.1 and 2.3 with the estimate of $`I_c`$; the C rows are means over 4 shots, which needed one full chain each at $`p=0.06`$ and four each at $`p=0.10`$. The full posterior (all 4096 classes) takes 10.3 s per shot on the GPU.

**Against the dedicated kernels.** An earlier run of the data of the paper used GPU kernels written for one code each (not part of this repository). Timed in the same way on the same day (float32, seconds per shot, means over 8 to 12 shots without the first):

| Code | | Engine here | Dedicated kernel |
|---|---|---|---|
| colour $`15\times15`$ | full posterior, $`p=0.10`$ | 1.33 | 1.88 |
| gross $`12\times6`$ | with the estimate of $`I_c`$, $`p=0.06`$ | 0.37 | 1.46 |
| | with the estimate of $`I_c`$, $`p=0.10`$ | 0.57 | 2.07 |
| | full posterior (all 4096 classes) | 10.3 | 47 |
| | of which: all 64 marginal weights | 0.20 | 0.73 |
| | of which: one full chain | 0.16 | 0.73 |
| $`[[30,4,5]]`$ family $`15\times9`$ | with the estimate of $`I_c`$, $`p=0.095`$ | 10.4 | 9.1 |
| | with the estimate of $`I_c`$, $`p=0.115`$ | 9.8 | 11.6 |
| | full posterior | 16.1 | – |

The rows of the $`15\times9`$ torus ($`n=270`$, $`2^{15}`$ start vectors of $`2^{18}`$ entries) are means over 6 shots with `max_bytes` of 8 GB; the dedicated kernel's are the means of its earlier run. With `max_bytes` above about a third of the memory of the card the vector no longer fits beside the temporary arrays, and the run becomes many times slower without an error.

The engine here is now faster by a factor 1.4 on the colour code and 3.6 to 4 on the gross code. On the $`15\times9`$ torus of the $`[[30,4,5]]`$ family the two are on a par. On the gross code the dedicated kernel applies a column as one sparse matrix with 64 terms per entry, the engine as seven in-place $`2\times2`$ updates; both use the recut. On the colour code the two do the same in-place updates, and the engine needs four passes over the vector per column instead of five, with the constants of each pass compiled in. Three changes to the dedicated kernels were timed and gave nothing: shifts instead of the integer division (0.73 s), no sign for the marginal weights (0.73 s), and 5, 6 or 7 bits per pass on the colour code (2.4, 3.2, 5.3 s).

**Options of the GPU kernel** (23 Nov 2026, float32; seconds per shot, with Algorithm 1 and the estimate of $`I_c`$ for the polynomials of the gross code and the full posterior for the colour code; means over the first 8, 6 or 3 shots of the points in `data/`):

| Code | Torus | $`p`$ | `rescale_every=1` | 2 | 4 |
|---|---|---|---|---|---|
| gross polynomials | $`12\times6`$ | 0.04 | 0.357 | 0.329 | 0.315 |
| | $`12\times6`$ | 0.10 | 0.496 | 0.457 | 0.438 |
| | $`9\times6`$ | 0.08 | 0.633 | 0.587 | 0.564 |
| | $`6\times6`$ | 0.06 | 0.367 | 0.338 | 0.328 |
| colour | $`15\times15`$ | 0.11 | 1.329 | 1.265 | 1.229 |

With a rescaling after every fourth column the polynomials of the gross code gain 11 to 12% and the colour code 8%; $`\max_hq`$ changes by at most $`4\times10^{-7}`$ and every shot needs the same chains. With the only rescaling after the last column the gross code at $`p=0.10`$ takes 0.425 s. The default stays 1, which reproduces the data in `data/` bit by bit.

The kernel that reads its passes from arrays (`generated=False`) takes 0.77 s per shot on the gross code at $`p=0.10`$, 1.6 times the generated kernels, and 0.033 s against 0.013 s for one shot of the colour code on $`12\times12`$. It is compiled once for all codes: 240 decoders of small random codes ran in 9 s.

What makes it fast:

- **In-place steps.** Adding a selector, multiplying by the weights of the qubits that are now complete, and summing out a selector is one $`2\times2`$ update of one index bit of the vector; the CUDA kernel fuses up to four such steps in one launch, and one kernel is compiled for every different pass of a program. The C kernel takes the products of the weights from tables over the low bits of the index, built once per call, so that its inner loops are over contiguous arrays; it keeps at most three weights in a step and applies the others, which are diagonal, in passes of their own. `dtype='float32'` selects single precision in every kernel.
- **Threads.** The C kernel releases the GIL; extra threads are started only when a chain has enough work.
- **Batches on the GPU.** `MLDecoder.posterior_batch` and `sample(..., batch=)` process many shots in the same kernel launches, which is what makes small codes worthwhile on a GPU.
- **Processes.** `sample(..., jobs=N)` or `--jobs N` runs N decoders in N processes; best for small and medium codes on the CPU.
- **Syndrome cache.** A syndrome that has been decoded before is not contracted again (the classes are relabelled).

## Not yet included

- Approximate contraction (boundary MPS) for wider tori. The benchmark of Sec. IV E of the paper contracts the Steiner PEPS with SweepContractor and is not part of this package.
- Lyapunov exponents on long strips and BP+OSD comparisons: left out on purpose.
- The wiring panel of `draw` uses an automatic orthogonal layout, not the hand-made layouts of the paper's figures.

## Data of the paper

[`data/`](data/README.md) holds every shot behind Figs. 9–11 of the paper (exact ML decoding, BP+OSD on the same errors, coherent rotations), the scripts that sampled them with this package, and in `data/paper/` the CSV files of the figures with the scripts that write and draw them.

## How to cite

If you use this code, please cite the paper:

```bibtex
@misc{bbpeps2026,
  title         = {From {Steiner} trees to exact maximum-likelihood decoding of the gross code: an explicit {PEPS} representation of bivariate bicycle codes and its applications},
  author        = {Xu, Chao and He, Mingxin and Wang, Yifei and Gu, Yingfei},
  year          = {2026},
  eprint        = {2612.05901},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

To cite the code itself, each release is archived on Zenodo; the DOI [10.5281/zenodo.24813240](https://doi.org/10.5281/zenodo.24813240) always resolves to the latest release, and the Zenodo page lists the DOI of each version:

```bibtex
@software{bbpeps,
  title     = {bbpeps: {Steiner} {PEPS} and exact maximum-likelihood decoding of bivariate bicycle codes},
  author    = {Xu, Chao and He, Mingxin and Wang, Yifei and Gu, Yingfei},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24813240},
  url       = {https://github.com/fault-intolerant/bbpeps}
}
```

`CITATION.cff` has the same information for GitHub's "Cite this repository".

## License

MIT, see [`LICENSE`](LICENSE).
