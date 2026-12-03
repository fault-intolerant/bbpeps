# Coherent X rotations

Every qubit is rotated by $`e^{-i\theta X}`$ and the $`Z`$ checks are measured without error (code capacity); $`p=\sin^2\theta`$.
The figure of merit is the entanglement fidelity $`F_e`$ of the $`k`$ logical qubits with a reference that is maximally entangled with them.
In the paper: Sec. IV D and Fig. 11, for the polynomials of the gross code, from the runs with all chains (`coherent_gross_*_all.jsonl.gz`; `../paper/make_coherent.py` reads them).
T, S and C below are the scenarios (i), (ii) and (iii) of Sec. IV D, and $`\alpha_h(s)`$ is the class amplitude $`W^{\mathrm{coh}}_h(s)`$ of Eq. (19).
Not in the paper: the color code, the correction U, the runs with the pruned search (`coherent_gross_*` without `_all`), the MCMC checks and the draft figures of `../scripts/figure_coherent.py` and `../scripts/figure_gross.py`.
The method is in `src/bbpeps/decoding/coherent.py`; the pruned search (bounds on $`\lvert\alpha_h\rvert`$) was removed from it before version 0.1.0, since every run from 22 Nov 2026 on computes all chains.

**This folder holds only the runs that the paper uses**, `coherent_gross_*_all.jsonl.gz` (12 files), and the summaries.
The other runs that this README describes (the color code, the MCMC checks, the runs with the pruned search and their `_check` files; 47 files, 40 MB) are not included, but `summary.md` and `summary.json` list every run, and `summarize_coherent.py` run on this folder alone would rewrite them with the runs present.

## Quantities

For the syndrome $`s`$ and the reference $`r_s`$ the logical part of the state is $`K_s=\sum_h\alpha_h(s)\bar X^h`$ with $`\alpha_h(s)=\sum_{b}A(r_s+\ell_h+b)`$ and $`A(e)=\cos^{n-|e|}\theta\,(-i\sin\theta)^{|e|}`$: the PEPS contracted with the caps $`(\cos\theta,-i\sin\theta)`$.
With $`P(s)=\sum_h|\alpha_h|^2`$ and $`d=2^k`$:

| | correction | $`F(s)P(s)`$ |
|---|---|---|
| T | twirled noise $`p=\sin^2\theta`$, maximum likelihood | $`\max_hW_h(s)`$ |
| S | coherent noise, $`\bar X^{\hat h}`$ with $`\hat h=\arg\max_hW_h`$ (the stochastic decoder) | $`\lvert\alpha_{\hat h}\rvert^2`$ |
| C | coherent noise, $`\hat h=\arg\max_h\lvert\alpha_h\rvert`$ | $`\max_h\lvert\alpha_h\rvert^2`$ |
| U | coherent noise, the best logical unitary (polar decomposition of $`K_s`$) | $`(\sum_\chi\lvert\lambda_\chi\rvert)^2/d^2`$, $`\lambda_\chi=\sum_h(-1)^{\chi\cdot h}\alpha_h`$ |

and $`F_e=\sum_sF(s)P(s)`$; for Pauli noise this is $`1-p_L`$.

## Sampling

Shot $`i`$ of a point draws the error of shot $`i`$ of the stochastic data (`scripts/common.py`, `error`, the same seeds), i.e. from the twirled distribution, so that $`s`$ has the probability $`P_{\rm tw}(s)=\sum_hW_h(s)`$.
A shot records $`v=F(s)P(s)/P_{\rm tw}(s)`$ for S, C, U and $`T=\max_hq(h|s)`$; the means are unbiased estimates of $`F_e`$ (importance sampling).
When all chains are computed (color code), also $`w=P(s)/P_{\rm tw}(s)`$, whose mean is exactly 1; `summary.md` then gives the regression estimate with $`w`$ as a control variate, the effective sample size and the tail index $`k`$ of $`w`$ (Hill estimator: below 0.5 the errors are reliable, above 0.7 not).
The weights have heavy tails at large $`p`$: some syndromes are made far more likely by constructive interference (on $`6\times6`$ at $`p=0.11`$ one shot has $`w=1124`$, the same in every sweep direction).
`scripts/mcmc_coherent.py` is an independent check that samples $`s`$ from $`P(s)`$ by a Markov chain (blocks of the error resampled from the twirled distribution, accepted with $`\min(1,w'/w)`$) and averages $`F(s)\in[0,1]`$; its results are `mcmc_*.json`.

## Files

- `coherent_<code>_<Lx>x<Ly>_p<ppm>.jsonl.gz` (only the `_all` files are included): one shot per line: `shot`, `p`, `theta`, `weight` (of the error), `log_ptw` ($`\ln P_{\rm tw}(s)`$), `T`, `S`, `C`, `U` (if computed), `w` (if all chains), `hS`, `hC`, `chains` (complex chains computed), `bound_chains` (real chains of the bound), `seconds`, `dtype`.
- `..._check.jsonl` (not included): the first shots again in complex128/float64: relative deviations of S, C, U (single precision is used only if these are far below the statistical errors).
- `..._all.jsonl.gz`: gross polynomials with all chains (S, C, U, w), to measure the weights.
- `mcmc_*.json` (not included): the MCMC cross-checks.
- `summary.md`, `summary.json`: `scripts/summarize_coherent.py`; the draft figures `coherent_colour.pdf/.png` and the crossings: `scripts/figure_coherent.py`; `coherent_gross.pdf/.png` (one row per torus): `scripts/figure_gross.py`. The figure of the paper is drawn by `../paper/make_figures.py`.

## Runs

- Color code $`6\times6`$: CPU, NumPy, complex128, 20–21 Nov 2026; 8 values of $`p`$ from 0.06 to 0.16, 40000 shots each.
  MCMC at $`p=0.10`$, $`0.13`$, $`0.16`$ (64 chains, 3000 steps, 500 burn-in) agrees with importance sampling within two standard errors.
- Color code $`9\times9`$: 8 values of $`p`$, 40000 shots each; shots 0 to about 16300 on the CPU (NumPy, complex128), the rest on the GPU (CuPy, complex64, about 0.7 ms per shot in batches of 256), 21 Nov 2026.
  On the first 1024 shots at $`p=0.12`$ the two agree to $`4\times10^{-5}`$ per shot (statistical error of the mean 0.05) and pick the same classes.
  The tail index of $`w`$ is 0.63 at $`p=0.13`$, 0.67 at $`p=0.14`$ and 0.84 at $`p=0.16`$: there the importance-sampling errors are not reliable.
  MCMC at $`p=0.12`$ and $`0.14`$ (GPU, 256 chains, 3000 steps, 500 burn-in, 23 Nov) agrees with the control-variate estimates within 1.5 standard errors for S, C and U: $`F_e`$ = 0.463(2), 0.597(1), 0.760(1) against 0.458(5), 0.596(3), 0.758(2) at $`p=0.12`$, and 0.292(1), 0.442(1), 0.721(0) against 0.296(9), 0.447(9), 0.718(5) at $`p=0.14`$.
  The plain importance-sampling mean of U at $`p=0.12`$, 0.737(10), lies 2.3 standard errors low, as expected for heavy-tailed weights.
- Crossings $`6\to9`$ of $`1-F_e`$ (`scripts/figure_coherent.py`): T 0.1097(6), S 0.1016(15), C 0.139(4), U 0.117(2).
  The C crossing lies where the 9x9 weights are heavy-tailed and the two curves nearly touch; it is not established.
- Gross polynomials $`6\times6`$ (n = 72, k = 12), GPU, complex64, 21 Nov 2026.
  Pruned search for C at $`p=0.04`$, $`0.06`$, $`0.08`$ (2000 shots each; 0.9, 1.3 and 4.1 s per shot; on average 1.1, 1.6 and 4.3 complex chains); complex128 checks on 10 shots: deviations at most $`1.2\times10^{-6}`$, same classes.
  All 64 chains (`_all`, 11 s per shot) at $`p=0.04`$, $`0.06`$, $`0.08`$ (300 shots, the first 300 of the pruned runs) and $`p=0.10`$ (1000 shots).
  The weights are tame: $`\max w=2.4`$, tail index at most 0.21, effective sample size at least 0.95 N.
  The control variate therefore reduces the variance of S and C only 1.2–1.4 times (U: 2.6–3.9 times), so for S and C the pruned search is cheaper wherever it prunes; at $`p=0.10`$ it costs about as much as all chains (8.8 s), which also give U.
  $`1-F_e`$ (pruned runs; $`p=0.10`$ and U from `_all`, control variate):

  | $`p`$ | T | S | C | U |
  |---|---|---|---|---|
  | 0.04 | 0.072(4) | 0.076(5) | 0.073(5) | 0.037(6) |
  | 0.06 | 0.233(7) | 0.226(8) | 0.215(8) | 0.134(9) |
  | 0.08 | 0.440(8) | 0.433(9) | 0.413(9) | 0.222(9) |
  | 0.10 | 0.643(10) | 0.639(10) | 0.612(9) | 0.299(3) |

  Since all corrections are evaluated on the same shots, their differences are much more precise than the values (paired differences of $`F_e`$): C − S = 0.0030(3), 0.0112(7), 0.0199(9), 0.0265(15) at $`p=0.04`$ to $`0.10`$; C − T = 0.018(5), 0.028(5), 0.031(6) at $`p=0.06`$ to $`0.10`$ (zero within errors at 0.04); S − T is zero within 1.5 standard errors at every $`p`$; U − C = 0.016(4), 0.095(9), 0.203(12), 0.314(7).
  So on this code the coherent rotation corrected by S is as harmful as its twirl, C does slightly better than the twirl, and the best logical unitary roughly halves the infidelity of every Pauli correction.
- Gross polynomials $`9\times6`$ (n = 108, k = 8), GPU, complex64, 21 Nov 2026: pruned search for C at $`p=0.04`$, $`0.06`$, $`0.08`$ (1000 shots each; 1.4, 2.1 and 10.1 s per shot; on average 1.0, 2.0 and 20.5 complex chains of 64); complex128 checks on 10 shots: deviations at most $`1.5\times10^{-6}`$, same classes.
  The per-shot values $`v`$ of S and C reach 4 to 5 ($`6\times6`$: 2.4), so their plain importance-sampling errors are 2 to 4 times those of T.
  $`1-F_e`$: T 0.0077(19), 0.057(5), 0.222(10); S 0.017(8), 0.053(14), 0.222(18); C 0.017(8), 0.049(14), 0.208(17).
  Paired: C − S = 0.0007(3), 0.0035(7), 0.0142(17); S − T and C − T are zero within errors.
  All 64 chains (`_all`, 16.8 s per shot) at $`p=0.04`$ (300 shots), $`0.06`$, $`0.08`$ (700 shots since 23 Nov) and $`0.10`$ (500 shots): $`\max w`$ from 2.3 to 4.0, tail index at most 0.31, effective sample size 0.79 N to 0.95 N.
  Unlike on $`6\times6`$, the control variate reduces the variance of S and C 3 to 14 times, so per GPU second all chains are here as good as the pruned search or better.
  $`1-F_e`$ with the control variate at $`p=0.04`$, $`0.06`$, $`0.08`$, $`0.10`$: T 0.010(4), 0.059(6), 0.212(11), 0.458(16); S 0.009(3), 0.058(6), 0.212(12), 0.452(16); C 0.009(3), 0.055(6), 0.196(11), 0.431(15); U 0.009(3), 0.040(4), 0.120(6), 0.230(7).
  Paired: S − T = 0.000(1), 0.001(2), 0.000(4), 0.006(6); C − T = 0.001(1), 0.005(3), 0.016(4), 0.027(6); C − S = 0.0004(2), 0.0034(9), 0.015(2), 0.022(2); U − C = 0.0004(3), 0.015(2), 0.076(5), 0.201(9).
- Gross polynomials $`12\times6`$ (n = 144, k = 12), GPU, complex64, 22 Nov 2026: pruned search for C at $`p=0.04`$, $`0.06`$ (1000 shots each; 0.9 and 2.3 s per shot; 1.0 and 1.7 complex chains); complex128 checks on 10 shots: deviations at most $`1.7\times10^{-6}`$, same classes.
  Plain importance sampling: T 0.0041(14), 0.064(6); S 0.008(9), 0.065(17); C 0.008(9), 0.062(16); C − S = 0.0000(0), 0.0035(8).
  All 64 chains (`_all`, 21.8 s per shot) at $`p=0.04`$, $`0.06`$ (500 shots) and $`0.08`$, $`0.10`$ (1000 shots), 22–23 Nov; no pruned run at $`p=0.08`$, $`0.10`$.
  $`1-F_e`$ with the control variate at $`p=0.04`$, $`0.06`$, $`0.08`$, $`0.10`$: T 0.007(3), 0.069(9), 0.259(10), 0.540(11); S 0.008(3), 0.072(9), 0.267(11), 0.544(12); C 0.008(3), 0.068(9), 0.249(10), 0.515(11); U 0.006(2), 0.045(6), 0.145(5), 0.256(5).
  Paired: S − T = −0.001(1), −0.003(4), −0.009(4), −0.004(5); C − T = −0.001(1), 0.001(4), 0.010(4), 0.025(4); C − S = 0.0000(0), 0.004(1), 0.018(2), 0.030(2); U − C = 0.002(1), 0.022(4), 0.104(5), 0.259(7).
- Which search, per GPU second (variance times seconds per shot, for C): on $`6\times6`$ the pruned search is 2 to 6 times cheaper at $`p=0.06`$, $`0.08`$; on $`9\times6`$ all chains with the control variate are as cheap at $`p=0.06`$ and 1.4 and 2.4 times cheaper at $`p=0.04`$, $`0.08`$, because there $`w`$ is spread more widely.
  Since U needs every chain anyway, from 22 Nov all runs compute all chains (the default of `scripts/sample_coherent.py`); the pruned run of $`12\times6`$ at $`p=0.08`$ was dropped and the run with all chains there raised to 500 shots.
- 22 Nov, an overnight top-up aimed at the paired differences S − T and C − T: $`12\times6`$ at $`p=0.08`$, $`0.10`$ to 1000 shots and at $`p=0.04`$, $`0.06`$ to 500, $`9\times6`$ at $`p=0.06`$, $`0.08`$ to 700, all with all chains; then the MCMC checks of $`9\times9`$.
  Motivation: S − T on $`12\times6`$ is −0.014(7) at $`p=0.08`$ and −0.013(7) at $`0.10`$ (500 shots), while it is zero or positive on $`6\times6`$ and $`9\times6`$; the color code shows the same direction (crossing of S below that of T).
  The paired differences use the control variate $`w`$, which reduces their errors 2 to 10 times; with all chains they are therefore measured best by the runs with all chains, even on $`6\times6`$.
  Result (23 Nov 06:00): the negative S − T on $`12\times6`$ is not confirmed. The new 500 shots give −0.003(5) at $`p=0.08`$ and +0.004(7) at $`0.10`$; all 1000 together −0.009(4) and −0.004(5).
  So S − T is zero within about two standard errors on all three tori (largest deviation: $`12\times6`$ at $`p=0.08`$, 2.0 standard errors), while C − T is positive from $`p=0.08`$ on every torus: 0.028(5), 0.016(4), 0.010(4) at $`p=0.08`$ and 0.030(3), 0.027(6), 0.025(4) at $`p=0.10`$ for $`6\times6`$, $`9\times6`$, $`12\times6`$.
- GPU runs (RTX 4090 D, complex64): `../scripts/points_production.txt` is the last queue, run by `../scripts/run_coherent.sh`; the color code on $`12\times12`$ was dropped. The queue ended on 23 Nov 2026.

## Checks

- Every per-shot value equals exhaustive enumeration to $`10^{-10}`$ on the toric code $`3\times2`$, the color code $`3\times3`$, the 4.8.8 code $`2\times2`$ and the gross polynomials on $`3\times3`$, in all sweep directions (`tests/test_coherent.py`).
- The importance-sampling means agree with the exact $`F_e`$ of these codes within two standard errors (3000 shots).
- GPU: complex128 equals NumPy to $`2\times10^{-15}`$, complex64 to $`5\times10^{-7}`$.
- The search for C with bounds gives the same class as the full search on every shot tested.
