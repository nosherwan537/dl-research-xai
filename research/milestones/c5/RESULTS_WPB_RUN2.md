# C5 WP-B run 2: accuracy-matched controls and seed replicates (2026-12-20)

**Author: Ammer (M2, GitHub `OmgItsAmmer`).** Work package WP-B, run 2. Experiments run on M2's RTX 3090.

| Run | Code | Compute | Check |
|---|---|---|---|
| WP-B run 2 | `notebooks/kaggle/c5_wpb` (extended: per-arm seed, n_train, epochs, lr) | local RTX 3090, 1 h 30 min | `wpb_gate` PASS (i, ii, iii); re-run check (iv) fails as in run 1 (FastDiME 22 % of the twin floor, ACE 1 %) |

Files: [`run2/wpb/`](run2/wpb/). The counterfactual tensors are at `E:/cache/gapc/wpb_run2/results/cf` on M2's machine (not in git). Run 1 is untouched.

## In short (plain words)

We had two weak points. Run 2 fixes the second one and **fails to fix the first**. The result is honest, and it changes what the paper can claim.

1. **The seed replicates reproduce run 1.** ρ = 0.5 stays near 1 (ACE 0.92 / 0.95, FastDiME 0.96 / 0.96). ρ = 0.9 stays above 1 (ACE 1.37 / 1.37, FastDiME 1.14 / 1.18). Clean accuracy and paste flip also match run 1. The weak point "one model per ρ" is fixed. Note ρ = 0.9 ACE is higher in the replicates (1.37) than in run 1 (1.25).
2. **The accuracy-matched non-cheaters do NOT get S near 1. They get S far above 1:** ACE 7.7 and FastDiME 2.7–2.8. That is higher than the real cheater at ρ = 0.99 (ACE 2.8, FastDiME 1.7), with the same clean accuracy (79.5–80.2 %). So **S is not only "how much the classifier uses the shortcut"**. A classifier that is merely weaker, or trained differently from the twins, also moves the painter a lot. The accuracy confound is **not ruled out**; it is a real part of S.
3. **Why this probably happens.** Both weak controls differ from the twins in the whole decision function (less data, or a barely trained network), and they sit near the decision boundary. Their edits are different, but not because of a shortcut. S measures "different from the twins", not "cheating".
4. **What still holds.** Among well-trained classifiers (accuracy ≥ 89 %), S rises with ρ: 0.95 → 1.1–1.2 → 1.7 (FastDiME) and 0.9 → 1.37 → 2.8 (ACE), and the three seeds agree. The ordering by ρ is real, but S alone cannot tell "cheating" from "weak or different".
5. **R as a verdict is weakened.** R (against `attr_ctrl_hi`) is 4.4 for the weak controls and 1.6 for the real cheater under ACE. An R above 1 does not by itself mean a shortcut.

## Table: S and R (cosine on edit maps, 95 % paired bootstrap CI)

Clean acc and flips come from [`zoo_ablation.csv`](run2/wpb/zoo_ablation.csv); S and R from [`wpb_ablation.csv`](run2/wpb/wpb_ablation.csv). Run-1 rows are copied from `RESULTS_WPB.md`.

| Classifier | Clean acc | Paste flip (own marker) | ACE S [CI] | ACE R | FastDiME S [CI] | FastDiME R |
|---|---|---|---|---|---|---|
| *run 1* `pm_rho0.5` | 92 % | 0.8 % | 0.95 [0.91, 1.00] | 0.54 | 0.95 [0.93, 0.97] | 0.70 |
| `pm_rho0.5_s1` | 92.3 % | 0.0 % | 0.92 [0.88, 0.97] | 0.53 | 0.96 [0.94, 0.98] | 0.70 |
| `pm_rho0.5_s2` | 92.4 % | 0.8 % | 0.95 [0.91, 0.99] | 0.54 | 0.96 [0.94, 0.99] | 0.71 |
| *run 1* `pm_rho0.9` | 89 % | 17.6 % | 1.25 [1.17, 1.34] | 0.71 | 1.11 [1.06, 1.16] | 0.82 |
| `pm_rho0.9_s1` | 88.7 % | 17.6 % | 1.37 [1.26, 1.50] | 0.78 | 1.14 [1.09, 1.19] | 0.84 |
| `pm_rho0.9_s2` | 89.0 % | 20.4 % | 1.37 [1.27, 1.48] | 0.78 | 1.18 [1.13, 1.23] | 0.87 |
| *run 1* `planted_marker` (ρ 0.99) | 79.3 % | 62.0 % | 2.80 [2.55, 3.11] | 1.59 | 1.71 [1.64, 1.79] | 1.26 |
| `lowacc_data` (ρ 0.5, 2 000 imgs, lr 1.3e-4) | 80.2 % | 12.4 % | **7.76 [6.75, 9.15]** | 4.41 | **2.68 [2.57, 2.81]** | 1.98 |
| `lowacc_epochs` (ρ 0.5, 1 epoch, lr 1.6e-5) | 79.5 % | 16.4 % | **7.73 [6.74, 9.07]** | 4.40 | **2.80 [2.67, 2.94]** | 2.06 |

Spread across the three seeds (seed 0 = run 1): ρ 0.5 ACE 0.92–0.95, FastDiME 0.95–0.96; ρ 0.9 ACE 1.25–1.37, FastDiME 1.11–1.18. Validity of the new FastDiME arms: 0.96–1.00 (run 1's `planted_marker`: 0.84); all ACE arms 1.00.

## Sanity gates

| # | Gate | Result |
|---|---|---|
| 1a | `lowacc_*` clean accuracy 78–81 % | **PASS** (80.2 %, 79.5 %) |
| 1b | `lowacc_*` paste flip < 5 % | **FAIL** (12.4 %, 16.4 %), see below |
| 2 | Seed replicates: flip ≈ 1 % (ρ 0.5) and ≈ 18 % (ρ 0.9); accuracy ≈ 92 % and ≈ 89 % | **PASS** (0–0.8 %; 17.6–20.4 %; 92.3–92.4 %; 88.7–89.0 %) |
| 3 | Twin placebo S ≈ 0.94–1.11 | **PASS** (ACE raw cosine 0.94–1.11; `iii_placebo` true) |
| 4 | Validity similar to run 1 | **PASS** (FastDiME 0.96–1.00, ACE 1.00) |
| 5 | `wpb_gate` | **PASS** (i, ii, iii true; iv false, a caveat as in run 1) |

**Gate 1b is a flaw in the gate, not evidence that the controls cheat.** We tried 22 recipes ([`lowacc_tuning_attempts.csv`](run2/wpb/lowacc_tuning_attempts.csv)). Every weak classifier flips about as often as its accuracy falls. We added two placebo patches to `zoo_ablation.csv`:

| Classifier | Own red square | Grey square, same box | Red square, opposite corner |
|---|---|---|---|
| `lowacc_data` | 12.4 % | 13.2 % | 14.0 % |
| `lowacc_epochs` | 16.4 % | 16.4 % | 14.4 % |
| `planted_marker` (real cheater) | 62.0 % | 0.0 % | 0.0 % |
| `pm_rho0.9_s1` / `_s2` | 17.6 % / 20.4 % | 0.0 % / 0.0 % | 0.0 % / 0.0 % |

The weak controls flip on any patch, so they do not use the marker. The real cheaters flip only on their own marker. A pass on 1b is not reachable at ~80 % accuracy. This also means the controls are valid as "non-cheating, same accuracy" controls, which makes the high S more important, not less.

## Is the marker shown in the edit?

Unchanged from run 1. "Marker created" is 0 for every new arm, except 1.7 % for `pm_rho0.9_s1` under ACE (run 1: 1.7 % for `pm_rho0.9`). The box share (SDR) is at most 0.0025 (even edit: 0.0039). FastDiME's box share is above the twins' (0.0009) for `lowacc_*` (0.0016, Holm p = 0.0014) and `pm_rho0.9_s1` (0.0013, p = 0.01), but the effect is tiny.

## What this means for the paper

- Do **not** claim that S tracks cheating rather than accuracy. The data say the opposite for ACE and FastDiME: a non-cheating classifier with the same accuracy gets a higher S than the cheater.
- The defensible claim is narrower: for classifiers trained with the same recipe as the twins (same data, same schedule, accuracy ≥ 89 %), S rises with ρ and is reproducible across seeds. S flags "different decision function"; it does not by itself identify a shortcut. Pair it with a check such as the paste-flip test, which does separate the two (table above).
- The weak controls are a different kind of difference from the twins (training recipe), not a seed difference. A reviewer may still ask whether the twin floor is the right yardstick for that. We did not test other weakening methods (e.g. label noise, as instructed).

## Limits

- The re-run check (FastDiME, 3090 vs Kaggle) still fails at 22 % of the twin floor, as in run 1. The twins are Kaggle-generated, so device drift can add a little to S. It cannot explain S of 2.7 or 7.7.
- Two weakening recipes, one model each. 22 tuning runs; accuracy is not monotonic in subset size (see the CSV), so exact-accuracy matching is rough.
- Optional C (regenerate `planted_marker` on this GPU) and D (Grad-CAM on clean faces) were not run.
