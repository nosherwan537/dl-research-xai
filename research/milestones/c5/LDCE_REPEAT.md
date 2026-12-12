# C5: LDCE repeat test (why C4's LDCE re-run did not match)

| Run | Kernel | Date |
|---|---|---|
| Same-GPU repeats in fp16 and fp32 | `gapc-c5-ldce-rep` (v1) | 2026-12-12, about 1.2 h on 2× T4 |

**Setup:** the 12 `baseline_s0` LDCE explanations from C4, with the same images, the same seeds and 200 steps. Each one ran twice on GPU 0 in fp16 (A and B) and twice on GPU 1 in fp32 (A and B). The ratio compares the classifier-attributable difference between the two runs with the twins' mean edit (0.0083). The gate allows at most 0.10.

| Comparison | Identical pixels | Mean abs. difference (grey levels) | Ratio to the twins' edit |
|---|---|---|---|
| Same GPU, fp16, A vs B | 69 % | 0.71 | 0.34 |
| Same GPU, fp32, A vs B | 73 % | 0.54 | **0.26** |
| fp16 vs fp32 | 36 % | 2.22 | **1.06** |
| This run (fp16) vs C4 original | 72 % | 0.62 | 0.30 |
| C4 original vs C4 re-run (as reported in C4) | 72 % | 0.66 | 0.31 |

**Gate: FAIL** (fp32 same-GPU ratio 0.26 > 0.10).

## What it means

1. **The C4 mismatch was neither the GPU switch nor fp16 rounding.** Two runs on the same GPU, in full precision and with the same seed, differ about as much as C4's two runs did (0.26–0.34 against 0.31). LDCE is noisy from run to run on its own.

2. **The likely cause is GPU operations that are not deterministic, amplified over 200 guided steps.**
   - Determinism was requested with `warn_only=True`, so any operation that has no deterministic CUDA version still ran, for example some backward passes through upsampling and attention.
   - Each step's tiny rounding difference shifts the next step's gradient. C3's fp32 methods use fewer guided steps and passed at 0.34 %.

3. **fp16 against fp32 changes the edit as much as swapping in a seed twin (ratio 1.06).** Every LDCE arm in C4 ran in fp16, so all comparisons inside C4 are like-for-like. But LDCE's edits should not be compared across precisions.

4. **Consequence for S and R:**
   - every twin ran separately, so this noise is already inside the twin-pair distances in the denominator of S, and it pushes LDCE's S toward 1 (conservative);
   - the placebo passed (0.92–1.09);
   - the noise is spread evenly over the images, with no diverging run;
   - no C4 conclusion changes.

   **Paper wording:** "LDCE explanations are not bit-reproducible on GPU: two runs with the same seed differ by about 26–34 % of the classifier-attributable edit. Because this noise enters the twin baseline, it makes LDCE's S conservative."
