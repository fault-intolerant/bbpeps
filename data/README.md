# Data of the paper

Exact maximum-likelihood (ML) decoding of bit-flip noise on four codes, and BP+OSD on the same errors for the codes with the polynomials of the gross code.
The tables are in `summary.md` (and `summary.json`); every shot is in `ml/` and `bposd/`.

What the paper uses: Fig. 9 (logical error rates of the three codes with the polynomials of the gross code) is `ml/gross_*` and `bposd/gross_*`; Fig. 10 (threshold of the color code) is `ml/colour_*`; Fig. 11 (coherent rotations) is `coherent/coherent_gross_*_all.jsonl.gz` (see `coherent/README.md`).
The coherent-error runs that the paper does not use (mostly the color code, 40 MB) are not included.
The data were sampled by the scripts in `scripts/` (their own loop and seeds, `scripts/common.py`), not by `bbpeps.sample` or the command line of the package.

`paper/` holds the CSV files from which the figures of the paper are drawn, and the scripts that write and draw them:

| file | content | written by |
|---|---|---|
| `gross_family.csv` | Fig. 9: ML and BP+OSD on the three tori | `make_csv.py`, from `summary.json` |
| `colour_threshold.csv` | Fig. 10: the color code on $`L\times L`$ tori | `make_csv.py`, from `summary.json` |
| `coherent_gross.csv` | Fig. 11 and the numbers of Sec. IV D | `make_coherent.py`, from `coherent/coherent_gross_*_all.jsonl.gz` |

`make_figures.py` draws the figures from these files (needs matplotlib) and prints the crossings of the color code.

## Run

- Machine: NVIDIA GeForce RTX 4090 D (driver 610.88), AMD Ryzen 9 9950X, Ubuntu under WSL.
- Dates: 2026-11-16 23:10 to 2026-11-17 17:30 (UTC+8). BP+OSD took a few seconds, ML about 18 hours.
- ML: Python 3.14.4, NumPy 2.5.4, CuPy 14.2.0; the generic transfer engine on the GPU in float32 (`MLDecoder`, recut, generated kernels).
  The package was a development version before 0.1.0 (its history is not public); version 0.1.0 was checked to reproduce, with its default settings, the first shots of every class of points bit by bit (main README, "Validation").
- BP+OSD: ldpc 2.4.1 (Python 3.14.4, NumPy 2.5.4).
- Started with `scripts/run_all.sh`; `run_all.log`, `run_ml.log` and `run_bposd.log` are its logs.
- Top-up, 2026-11-20 17:49 to 19:23 (UTC+8): the color code on 6 x 6, 9 x 9 and 12 x 12 from 20000 to 70000 shots per point, with the same package (sources identical, checked by checksum), the same seeds and `scripts/sample_ml.py`, GPU float32 (its log is not included). Shots 0 to 19999 of every point are byte-for-byte those of the production run. `paper/colour_threshold.csv` collects the color-code points for Fig. 10.
  The first block in `run_all.log` is BP+OSD (it runs beside ML and ends first). Every point exited with 0.

## Points

| code | torus | n | k | p | shots per point |
|---|---|---|---|---|---|
| gross polynomials | 6 x 6 | 72 | 12 | 0.04, 0.05, ..., 0.11 | 8000 at 0.04, 5000 at 0.05 and 0.06, 2000 from 0.07 |
| gross polynomials | 9 x 6 | 108 | 8 | the same | the same |
| gross polynomials | 12 x 6 (gross code) | 144 | 12 | the same | the same |
| color code | L x L, L = 6, 9, 12 | 72, 162, 288 | 4 | 0.100, 0.105, ..., 0.120 | 70000 (20000 in the production run, then the top-up) |
| color code | 15 x 15 | 450 | 4 | the same | 4000 |

The codes are `BBCode.named('gross', Lx, Ly)` and `BBCode.named('colour', L, L)`.
BP+OSD was run for the gross polynomials only.

## Files

One file per point, `<code>_<Lx>x<Ly>_p<ppm>.jsonl.gz`, with p in parts per million (`gross_12x6_p100000` is p = 0.1).
Each line is one shot, a JSON object; the files are gzipped and `scripts/summarize.py` reads them as they are.
To add shots to a point, unzip its file first: the samplers skip the shots already in the plain `.jsonl`.

The error of a shot is drawn from `SeedSequence([20261111, c, Lx, Ly, ppm, shot])`, with c = 1 for the gross polynomials and 3 for the color code (`scripts/common.py`, `error`).
For the gross polynomials it is `rng.random((Lx, 2, Ly)) < p`, read as (column, type, row) and placed on qubit `(type, -column, -row)`, as in the earlier run of the gross code (see "Checks"); for the color code it is `rng.random(n) < p` in the order of `BBCode.qubit`.
The reference error is the sampled error itself, so the true class is 0 (the decoder does not use this).
The sampled chain of the entropy estimate uses the same seed with a trailing 1.

`ml/`, gross polynomials (Algorithm 1 of the paper, `MLDecoder.adaptive`: decision and max q exact, entropy unbiased):

| field | meaning |
|---|---|
| `shot`, `p`, `weight` | shot index, error rate, weight of the error |
| `success` | the decoder picks class 0 |
| `tied` | number of classes whose probability equals the largest one |
| `max_q`, `q_true` | posterior probability of the chosen class and of class 0 |
| `H_estimate` | unbiased estimate of the posterior entropy in bits (chain rule with one sampled flux sector) |
| `H_marginal` | entropy of the marginal over the flux sectors, in bits |
| `chains_for_decision`, `full_chains` | full chains needed for the decision, and in all (with the entropy) |
| `log_ps` | log of the normalization of the posterior |
| `seconds`, `dtype` | time of the shot on the GPU, floating-point type |

`ml/`, color code (full posterior, `MLDecoder.posterior_batch`): the same fields, except that `H` is the exact posterior entropy in bits, there are no chain counts, and `success` means that class 0 has the largest probability.
`seconds` is the time of a batch divided by its shots.
Ties are rare: 9 of the 404000 shots have `tied` > 1.

`bposd/`: `shot`, `p`, `weight` (the same errors as `ml/`), and for each configuration `<cfg>_fail` (the correction plus the error is a nontrivial logical) and `<cfg>_bp_converged`.
Both configurations use min-sum BP with scaling factor 0.625, at most 1000 iterations and the true p as the error rate; `osd0` then runs OSD-0 and `osd_cs10` OSD-CS of order 10.

## Checks

Before the run (`scripts/validate.py`, `scripts/validate.sh`):

- Distances 6, 10, 12 for the gross polynomials on 6 x 6, 9 x 6 and 12 x 6.
- GPU float32 against C float64 within 4.9e-7.
- Algorithm 1 against the full posterior on 6 x 6 and 9 x 6.
- BP+OSD: the same errors as the earlier run (see below).

After the run, every shot that an earlier run with the same seeds also has (GPU kernels written for one code each, the data of an earlier draft of the paper; not part of this repository):

- gross code 12 x 6: all 31000 shots give the same decision and the same number of chains; max q and the marginal entropy differ by at most 1.4e-6.
- color code 15 x 15: shots 0 to 1999 of every point give the same decision; max q and H differ by at most 1.0e-6.
- BP+OSD on the gross code: the same errors; OSD-0 gives the same result on all 31000 shots, OSD-CS(10) differs on 7 (the order of the check matrix).

The color code on 6 x 6, 9 x 9 and 12 x 12 has no shots with the same seeds in that run.
Its crossings, from a straight-line fit of the difference of successive sizes over the five p, agree with those of an earlier draft of the paper, which came from other runs:

| sizes | ML fail, here | ML fail, earlier draft | I_c / k, here | I_c / k, earlier draft |
|---|---|---|---|---|
| 6, 9 | 0.1100(7) | 0.1100(4) | 0.1086(4) | 0.1093(4) |
| 9, 12 | 0.1084(8) | 0.1087(7) | 0.1095(4) | 0.1095(7) |
| 12, 15 | 0.1087(14) | 0.1100(16) | 0.1108(7) | 0.1110(12) |

The errors here are one standard deviation from resampling the points within their errors.

These numbers are those of the 20000 shots of the production run.
With the top-up (70000 shots on 6 x 6, 9 x 9, 12 x 12) and the crossing method of `paper/make_figures.py` (piecewise-linear interpolation of the difference, bootstrap over the points within their errors), the crossings are 0.1097(4), 0.1077(4), 0.1112(11) in 1 - <max q> and 0.1090(3), 0.1087(4), 0.1118(10) in I_c / k, for the size pairs (6, 9), (9, 12), (12, 15); these are the numbers of the paper (Sec. IV C).

## Reproduce

On a machine with CuPy (and `ldpc` for BP+OSD), from `data/scripts/`; the scripts import the package from `src/` if it is not installed:

```bash
python run.py ml --out ..
python run.py bposd --out ..
python summarize.py ..
```

`run_all.sh` runs both side by side as in the production run (set `PYTHON` and `PYTHON_BPOSD` to the interpreters to use).
The samplers skip the shots already present in a plain `.jsonl` file, so to sample a stored point again, write to another folder (`--out`).
The figures of the paper, from the stored data:

```bash
python ../paper/make_csv.py && python ../paper/make_coherent.py && python ../paper/make_figures.py
```
