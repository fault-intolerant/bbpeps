# Performance notes for bbpeps

History of the tuning of the kernels and measurements that the current code has superseded; the current numbers are in `README.md`, section "Measured cost".
Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), Linux, clang 21; GPU: RTX 4090 D, CuPy 14.2, float32.

**What was tried** (15 and 16 Nov 2026), for whoever tunes this further:

| Change | Effect |
|---|---|
| In-place form of the program on the GPU | colour $`15\times15`$: 11.3 s (GPU shared) to 2.4 s |
| C kernel: tables shorter than the vector, diagonal weights in passes of their own, inner loops without aliasing | on a par with the out-of-place C kernel it replaced, up to 1.6 times faster on small cuts |
| C kernel in float32 | 1.7 to 1.9 times faster; 5 times on the gross code (cache) |
| C kernel: tables built once per call instead of once per row vector | colour $`9\times9`$, 1 thread: 0.021 s to 0.013 s; nothing for wide cuts |
| C kernel: steps on a slot below bit 3 through contiguous arrays | 1.3 to 1.4 times faster in float32, a few per cent in float64 |
| A new selector that is summed out at once (block of the trivial sector) as a step without a slot | the 64 marginal weights of the gross code: 1.9 s to 1.1 s on the GPU, 5.5 s to 3.6 s in C float32 |
| Entries on free slots left out | the 64 marginal weights on the GPU: 2.5 s to 2.1 s |
| GPU: steps with an xor fused with the others, rescaling done when the next pass loads the entries | the 64 marginal weights: 3.3 s to 2.5 s; a full chain: 1.0 s to 0.92 s |
| GPU: the $`2\times2`$ matrices from per-shot tables, less index arithmetic per thread | about 10% |
| GPU: 3, 5 or 6 slots per pass instead of 4 | all slower (colour $`15\times15`$: 2.8 s, 3.1 s, 4.0 s against 2.3 s) |
| Recut for any $`A`$, $`B`$, and the sweep in both senses (16 Nov) | gross on the GPU: 64 marginal weights 1.12 s to 0.31 s, a full chain 0.82 s to 0.25 s, full posterior 52.7 s to 16.0 s; $`[[30,4,5]]`$ on $`10\times6`$: 11.5 ms to 3.9 ms; nothing for the colour code, which has no such combination |
| GPU: one generated kernel per pass, its description compiled in (16 Nov) | colour $`15\times15`$: 2.32 s to 1.33 s; $`12\times12`$: 27 ms to 17 ms; gross: 0.31 s to 0.20 s and 0.25 s to 0.16 s; first call 3 to 11 s of compilation |
| GPU, generated kernels: 3, 5, 6 or 7 slots per pass instead of 4 (16 Nov) | colour $`15\times15`$: 1.83, 1.44, 5.5, 7.9 s against 1.33 s; 5 is better on $`12\times12`$ (13.8 ms against 17.1 ms) and compiles in 20 to 36 s |

Not tried: the swap of a step with an xor on a low bit is still a scalar loop in C (5 of the 84 steps of the gross block); the C kernel scales by 8 only from 1 to 16 threads on wide cuts.

The two tables below were measured before these changes; the GPU and C columns are now better, by a factor 3 or more for the two families with a recut.

**Full posterior against Algorithm 1**, seconds per shot (8 shots; full chains per shot in brackets):

| Code | Kernel | $`p`$ | Full posterior | Algorithm 1, decision only | Algorithm 1, with entropy |
|---|---|---|---|---|---|
| $`[[42,6,6]]`$ family, $`7\times6`$ ($`k=6`$) | C, 16 threads | 0.03 | 1.51 | 0.64 (1.0) | 0.64 (1.0) |
| | | 0.06 | 1.42 | 0.70 (1.4) | 0.72 (1.5) |
| | | 0.10 | 1.42 | 0.85 (2.25) | 0.90 (2.5) |
| | GPU | 0.03 | 0.35 | 0.15 (1.0) | 0.14 (1.0) |
| | | 0.06 | 0.35 | 0.16 (1.4) | 0.16 (1.5) |
| | | 0.10 | 0.35 | 0.20 (2.25) | 0.21 (2.5) |

For $`k=4`$ ($`[[30,4,5]]`$ family on $`10\times6`$, 4 chains) Algorithm 1 gains little: 0.065 to 0.076 s against 0.072 s with 16 threads, 0.013 to 0.015 s against 0.018 s on the GPU.

**Options of `sample`**, seconds per shot of wall time (4000 shots, 512 for $`9\times9`$; hit rate of the syndrome cache in brackets):

| Code | $`p`$ | C, 1 thread, no cache | C, 1 thread, cache | 16 processes, no cache | 16 processes, cache | GPU, batch 256, no cache | GPU, batch 256, cache |
|---|---|---|---|---|---|---|---|
| $`[[30,4,5]]`$, $`5\times3`$ | 0.01 | 0.26 ms | 0.024 ms (96%) | 0.090 ms | 0.056 ms (88%) | 0.14 ms | 0.046 ms (90%) |
| | 0.05 | 0.27 ms | 0.084 ms (73%) | 0.081 ms | 0.063 ms (47%) | 0.053 ms | 0.049 ms (69%) |
| | 0.10 | 0.26 ms | 0.16 ms (45%) | 0.081 ms | 0.074 ms (12%) | 0.055 ms | 0.053 ms (43%) |
| colour, $`6\times6`$ | 0.01 | 0.43 ms | 0.092 ms (83%) | 0.094 ms | 0.066 ms (63%) | 0.11 ms | 0.069 ms (79%) |
| | 0.05 | 0.43 ms | 0.38 ms (12%) | 0.096 ms | 0.087 ms (4%) | 0.10 ms | 0.12 ms (11%) |
| | 0.10 | 0.44 ms | 0.43 ms (0%) | 0.099 ms | 0.093 ms (0%) | 0.11 ms | 0.10 ms (0%) |
| colour, $`9\times9`$ | 0.05 | 0.022 | 0.022 (0%) | 2.5 ms | 2.4 ms (0%) | 0.90 ms | 0.37 ms (0%) |
| | 0.10 | 0.022 | 0.022 (0%) | 2.5 ms | 2.3 ms (0%) | 0.82 ms | 0.36 ms (0%) |

The times include starting the processes and compiling the CUDA kernel, which is why the first GPU column of a row can be the slower one. With several processes each process has its own cache, so the hit rate drops.

## 23 Nov 2026

- More slots per GPU pass for the gross code ($`12\times6`$, $`p=0.10`$): with 5, 6 or 7 slots a full chain takes 0.173 to 0.176 s against 0.160 s with 4, and the 64 marginal weights 0.206 to 0.209 s against 0.195 s. A column still needs two passes, since its seven steps touch eight slots; the first call compiles for 22 to 26 s.
- Rescaling after every $`N`$ columns instead of every column: now the option `rescale_every`, see `README.md`.
