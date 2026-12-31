# M1: metrics and statistics (Moazzam)

| Task | Status |
|---|---|
| M1.1 known-answer tests | Done: `kaggle/` (Kaggle `gapc-m1-validation`, 25 Dec 2026, CPU). Published S reproduced, 26 of 26 expectations met |
| M1.2 absolute distances + denominator rule | Done: `main_table_abs.csv`, `denominator_rule.csv` |
| M1.3 intervals with classifier seeds | Done: `seed_ci_exact.csv`, from Ammer's M2.4 distances (three training seeds each) |
| M1.4 text fixes | Done: `PAPER_INSERTS_M1.md` |

Rebuild the tables with `python research/milestones/m1/m1_tables.py`, and the seed intervals with `m1_seed_exact.py`.

## M1.2 Denominator rule
S is reported only if the mean twin distance is at least 0.01 **and** every held-out twin has S in [0.8, 1.25]. If both distances are zero, S is undefined, not 1. R does not use the twin distance; it needs only a control distance of at least 0.01. The 0.01 was chosen **after** seeing the data (the largest failing value is 0.005, for zero-subtracted RISE; the smallest passing one is 0.033, for Grad-CAM). The placebo band was fixed in advance.

- All five counterfactual methods and occlusion pass.
- RISE fails both parts (twin distance about 0.00002).
- **Grad-CAM on marked faces at 128 px fails the placebo band, narrowly: 1.256 against 1.25.** The paper says it passes. Its R does not use the twins and can stay.

## M1.3 Seeds (exact)
Images, twins and trained copies are resampled together (5,000 draws) from the per-image distances of Ammer's M2.4 run
(`../m2/run1/m2_pair_dist.npz`). Everything in that run was trained and generated on one RTX 3090. FastDiME uses 250 images, ACE 60.

| Method | Classifier | S, mean of 3 (range) | images only | images + twins + copies | R, images + twins + copies |
|---|---|---|---|---|---|
| FastDiME | ρ 0.5 | 0.97 (0.97-0.97) | 0.95-0.99 | 0.93-1.01 | 0.71 [0.68, 0.75] |
| FastDiME | ρ 0.9 | 1.17 (1.14-1.20) | 1.13-1.21 | 1.10-1.23 | 0.86 [0.81, 0.91] |
| FastDiME | `planted_marker` | 1.72 (1.70-1.74) | 1.66-1.79 | 1.64-1.80 | **1.27 [1.21, 1.32]** |
| FastDiME | `planted_attr_r1.0` | 1.75 (1.72-1.80) | 1.69-1.81 | 1.66-1.84 | **1.29 [1.23, 1.35]** |
| FastDiME | `attr_ctrl_hi` | 1.36 (1.34-1.39) | 1.32-1.40 | 1.30-1.42 | - |
| ACE | ρ 0.5 | 0.94 (0.92-0.97) | 0.91-0.97 | 0.86-1.03 | 0.52 [0.46, 0.59] |
| ACE | ρ 0.9 | 1.34 (1.26-1.39) | 1.26-1.44 | 1.20-1.51 | 0.74 [0.66, 0.84] |
| ACE | `planted_marker` | 3.17 (2.97-3.30) | 2.84-3.59 | 2.74-3.70 | **1.75 [1.54, 2.01]** |
| ACE | `planted_attr_r1.0` | 3.74 (3.66-3.85) | 3.34-4.26 | 3.27-4.35 | **2.07 [1.84, 2.36]** |
| ACE | `attr_ctrl_hi` | 1.81 (1.76-1.87) | 1.69-1.95 | 1.63-2.02 | - |

- **The main result survives new training runs:** R of both shortcut classifiers stays above 1 for both methods.
- **Three copies are few, and a bootstrap over three values tends to give intervals that are too narrow.** As a check we used only the three copies,
  with a t interval (2 degrees of freedom). The conclusions are the same: R is 1.22-1.31 and 1.27-1.31 (FastDiME), 1.50-2.05 and 1.88-2.28 (ACE)
  for the red square and blond hair, and S at ρ 0.9 is 1.09-1.25 and 1.16-1.54. This check ignores image and twin noise.
- R does not depend on which control copy is used: over all nine pairings the lowest R is 1.22 (FastDiME) and 1.58 (ACE).
- ρ 0.9 has S above 1 but R below 1: the partial shortcut moves the edits less than the control's change of task does.
- All five held-out twins of this run are inside the placebo band (0.93-1.04, `seed_placebo_3090.csv`).
- The code was written separately from Ammer's. All pooled S and R agree, and the interval ends differ by at most 0.03.
- `seed_ci.csv` is the earlier approximation from pair means. It gave the same conclusions (ρ 0.9: FastDiME 1.08-1.21, ACE 1.17-1.51) and is kept for the record.

## M1.1 Known-answer tests
S for edits whose right answer we know (ACE 60, FastDiME 250, DiME 24 images). SDR is the share of the edit inside the square's box; an even edit has 0.0039.

| Edit | FastDiME S / SDR | ACE S / SDR | DiME S / SDR |
|---|---|---|---|
| No judge vs no judge | 1.00 / 0.002 | - | - |
| Correct edit, made twice as strong | 1.00 / 0.001 | 1.00 / 0.000 | 1.00 / 0.001 |
| Correct edit + square at 10 % opacity | 1.04 / 0.021 | 1.52 / 0.097 | 1.17 / 0.026 |
| Correct edit + square at 50 % | 1.75 / 0.098 | 5.19 / 0.337 | 3.70 / 0.114 |
| **Correct edit + full square (ideal editor)** | **2.68 / 0.176** | **7.25 / 0.496** | **6.59 / 0.203** |
| Edit shuffled to random places | 4.25 / 0.004 | 9.74 / 0.004 | 11.26 / 0.004 |
| Pure noise | 3.19 / 0.004 | 8.29 / 0.004 | 8.52 / 0.004 |
| Another face's edit | 2.90 / 0.001 | 4.55 / 0.000 | 4.84 / 0.001 |
| No judge vs real twins | 3.24 / 0.002 | - | - |
| Same edit for every judge | undefined | undefined | undefined |
| *Real red-square cheater* | *1.71 / 0.001* | *2.80 / 0.001* | *2.19 / 0.001* |

1. **S is calibrated:** it is 1 when nothing relevant changes, also for edits made without a classifier.
2. **S does not measure quality.** Shuffled edits and pure noise score higher than the ideal shortcut editor and the real cheater. This agrees with Ammer's run 2.
3. **SDR separates them.** The ideal editor has 45-127 times the SDR of an even edit; shuffled edits and noise have the even value.
4. **The real cheater's edit holds less of the square than one painted at 10 % opacity:** the 10 % square has an SDR 17 times (FastDiME), 83 times (ACE) and 35 times (DiME) higher. So "the square is not shown" is not just a failure to detect it.
5. **S alone can miss a faint square:** at 10 % opacity FastDiME's S is only 1.04, inside the placebo band, while SDR is 6 times an even edit.

Notes:
- "Correct edit" averages exactly 1 by construction. Its informative part is the spread over the five twins (0.96-1.06 for ACE, narrower for FastDiME).
- **Change to the plan's expectation:** two no-judge runs give S near 1 only if the *twins* are no-judge runs too. Against real twins S is high (3.24), as it should be.
- Only FastDiME has several no-judge runs.
- Saving images at 8 bits moves ACE's maps by 0.012, about an eighth of its twin distance (FastDiME and DiME: 1-2 %).
- ACE and DiME use the smaller C3 runs, because the WP-C files are not shared with this account.
