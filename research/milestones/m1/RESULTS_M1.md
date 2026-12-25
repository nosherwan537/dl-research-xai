# M1: metrics and statistics (Moazzam)

| Task | Status |
|---|---|
| M1.1 known-answer tests | Done: `kaggle/` (Kaggle `gapc-m1-validation`, 25 Dec 2026, CPU). Published S reproduced, 26 of 26 expectations met |
| M1.2 absolute distances + denominator rule | Done: `main_table_abs.csv`, `denominator_rule.csv` |
| M1.3 intervals with classifier seeds | Approximate version done: `seed_ci.csv`. Exact version needs Ammer's CF files on Kaggle. Main shortcut classifiers need M2.4 |
| M1.4 text fixes | Done: `PAPER_INSERTS_M1.md` |

Rebuild the tables with `python research/milestones/m1/m1_tables.py`.

## M1.2 Denominator rule
S is reported only if the mean twin distance is at least 0.01 **and** every held-out twin has S in [0.8, 1.25]. If both distances are zero, S is undefined, not 1. R does not use the twin distance; it needs only a control distance of at least 0.01. The 0.01 was chosen **after** seeing the data (the largest failing value is 0.005, for zero-subtracted RISE; the smallest passing one is 0.033, for Grad-CAM). The placebo band was fixed in advance.

- All five counterfactual methods and occlusion pass.
- RISE fails both parts (twin distance about 0.00002).
- **Grad-CAM on marked faces at 128 px fails the placebo band, narrowly: 1.256 against 1.25.** The paper says it passes. Its R does not use the twins and can stay.

## M1.3 Seeds
Twins and trained copies are resampled exactly; image noise is approximated from the published image intervals, because only pair means are in git.

| Method | Classifiers | S, mean of 3 (range) | images only | twins + copies + images |
|---|---|---|---|---|
| FastDiME | ρ 0.5 | 0.96 (0.95-0.96) | 0.93-0.98 | 0.92-0.99 |
| FastDiME | ρ 0.9 | 1.14 (1.11-1.18) | 1.10-1.19 | 1.08-1.21 |
| ACE | ρ 0.5 | 0.94 (0.92-0.95) | 0.90-0.98 | 0.83-1.06 |
| ACE | ρ 0.9 | 1.33 (1.25-1.37) | 1.23-1.43 | 1.17-1.51 |

The ρ 0.9 effect survives seed variation for both methods. ACE's intervals widen most, and mostly because of the twins rather than the copies.
With twin seeds included, `planted_marker` stays well above 1: FastDiME 1.71 [1.62, 1.80], ACE (60 images) 2.80 [2.47, 3.18]. Its own training seed is not covered until M2.4.

The Kaggle run gives the exact twin + image intervals for `planted_marker`: FastDiME [1.62, 1.81], ACE [2.48, 3.20]. They agree with the approximation.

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
