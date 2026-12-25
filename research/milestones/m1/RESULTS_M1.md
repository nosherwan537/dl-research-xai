# M1: metrics and statistics (Moazzam)

| Task | Status |
|---|---|
| M1.1 known-answer tests | Notebook ready (`notebooks/kaggle/m1_validation`), tested on fake images; **real run pending** |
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

## M1.1 One change to the plan's expectation
The plan says two no-judge runs "should give S ≈ 1". That holds only if the *twins* are no-judge runs too. Compared with real twins, a no-judge edit should score **high**, because it differs from them. The notebook tests both. This matters for the paper: a high S means "different from the twins", not "faithful" and not "cheating".

Only FastDiME has several no-judge runs (three), so this case is not available for ACE and DiME. ACE uses 60 and DiME 24 images here, because the larger WP-C files are not shared with this account.
