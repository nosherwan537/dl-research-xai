# C5 WP-C final: ACE and DiME at larger n (session 3, 2026-12-13)

Kaggle kernel `nosherwantahir/gapc-c5-wpc` v3, 258 min on 2×T4. It reused session 1's CFs (dataset `gapc-c5-wpc-s1`) and session 2's (`gapc-c5-wpc-s2`), then extended them. **WP-C gate: PASS.** All four checks passed: ablation, placebo, progress, and extension identical to the earlier runs.

Files: `wpc_final/`:
- `sensitivity.csv`, `tests.csv`, `h1_methods.csv`, `per_image.csv` and `run_summary.json` come from the kernel;
- `final_R_ace_dime.csv` and `S_recomputed_ace_dime.csv` were recomputed locally with the `c5_tables` code on the session-3 CFs. The recomputed S matches the kernel's exactly.

Session 2 found no earlier CFs: Kaggle unpacked the session-1 dataset into its root folder, not into `cf/`. It therefore redid session 1's work, and session 3 was needed. This was fixed in a116435.

## Sample sizes

| | before (paper draft) | now |
|---|---|---|
| ACE, all 5 twins and the tier-1 arms (`planted_marker`, `planted_attr_r1.0`, `marker_det`, `blond_clf`, `attr_ctrl_hi`) | 60 | **250** |
| DiME, null, 5 twins, `planted_marker`, `planted_attr_r1.0`, `blond_clf` | 24 | **100** |
| DiME `marker_det` | 24 | 74 (not finished) |
| DiME `attr_ctrl_hi`, `random`, `random_scaled` | 24 | 24 (not extended) |

**Consequence:** DiME's R uses the control, which stayed at 24 faces, so DiME's R is unchanged. DiME's S and H2 now use 100 faces.

## S (primary distance `clf_cosine`)

| Method | Classifier | S before | S now | n now |
|---|---|---|---|---|
| ACE | planted_marker | 2.80 [2.55, 3.11] | **2.66 [2.52, 2.81]** | 250 |
| ACE | planted_attr_r1.0 | 3.56 [3.12, 4.13] | **3.28 [3.09, 3.52]** | 250 |
| ACE | marker_det | 9.87 [8.66, 11.50] | **9.02 [8.40, 9.73]** | 250 |
| ACE | blond_clf | 8.77 [7.68, 10.21] | **7.93 [7.37, 8.55]** | 250 |
| ACE | attr_ctrl_hi | 1.76 [1.63, 1.91] | **1.75 [1.68, 1.82]** | 250 |
| DiME | planted_marker | 2.19 [1.97, 2.43] | **2.15 [2.05, 2.27]** | 100 |
| DiME | planted_attr_r1.0 | 3.06 [2.63, 3.60] | **3.07 [2.88, 3.29]** | 100 |
| DiME | marker_det | 10.84 [8.87, 13.28] | **10.98 [9.85, 12.17]** | 74 |
| DiME | blond_clf | 7.80 [6.32, 9.62] | **7.85 [7.21, 8.56]** | 100 |

All S > 1 with p_holm ≤ 0.003. Point estimates move by at most 10 %, and the CIs are now about half as wide.

**Placebo** (each twin held out as the "other classifier"):
- ACE: 0.95–1.09 at n = 250;
- DiME: 0.95–1.06 at n = 100.

All values are inside the pre-registered [0.8, 1.25]. With n this large, some placebo CIs just exclude 1 (largest: ACE twin_s2 1.09 [1.06, 1.12]). As for occlusion in WP-A, effects of about 10 % should not be read as real.

## R = S_X / S_ctrl (paired bootstrap)

| Method | Classifier | R before (n = 60) | R now (n = 250) |
|---|---|---|---|
| ACE | planted_marker | 1.59 [1.43, 1.79] | **1.52 [1.44, 1.61]** |
| ACE | planted_attr_r1.0 | 2.03 [1.78, 2.34] | **1.88 [1.77, 2.01]** |
| ACE | marker_det | 5.61 [4.96, 6.46] | **5.17 [4.84, 5.53]** |
| ACE | blond_clf | 4.99 [4.40, 5.77] | **4.54 [4.24, 4.87]** |

All ACE R values give p_holm = 0.003. DiME's R is unchanged (n = 24, control-limited); `planted_marker` is still n.s. (1.11 [0.98, 1.25], p = 0.16).

## Does the edit show the shortcut? (H2 and renderability, primary measures)

| Method | Test | n | Effect (classifier − twins) | p_holm |
|---|---|---|---|---|
| ACE | planted_marker: box redness | 250 | +0.0021 [0.0004, 0.0045] | 0.052 |
| ACE | planted_attr_r1.0: oracle blond | 250 | +0.0078 [0.0043, 0.0111] (vs control +0.0117) | 0.0014 |
| ACE | blond_clf: oracle blond | 250 | +0.0086 [0.0034, 0.0136] | 0.0032 |
| ACE | marker_det: box redness | 250 | −0.0050 [−0.0119, 0.0017] | 0.16 |
| DiME | planted_marker: box redness | 100 | +0.0037 [0.0005, 0.0091] | **0.0006** |
| DiME | planted_attr_r1.0: oracle blond | 100 | +0.0543 [0.0406, 0.0690] | 0.0006 |
| DiME | blond_clf: oracle blond | 100 | +0.0286 [0.0188, 0.0390] | 0.0004 |
| DiME | marker_det: box redness | 74 | +0.0080 [0.0002, 0.0174] | 0.088 |

**Squares actually drawn (colour test):**
- `planted_marker`: 0 of 250 (ACE) and 0 of 100 (DiME).
- `marker_det`: 4 of 250 (ACE); 0 of 74 (DiME).

At official settings, `marker_det` flips on only 35 % (ACE) and 14 % (DiME) of the faces.

**New at the larger n:** DiME's edits for `planted_marker` add a little red to the box, and this is significant: +0.004 redness, p = 0.0006. The amount is far below a visible square (none was drawn). It is the same kind of trace that ACE shows (+0.002, p = 0.052).

## H1 within the 128 px zoo (n = 250 for ACE vs FastDiME; 100 for DiME)

- **S, ACE vs FastDiME:** ACE responds more strongly to every primary family. For example, `planted_marker` S is 2.66 vs 1.71, ratio 1.56, p_holm = 0.015. This holds for all five primary families.
- **Blond effect** (blond shortcut, `planted_attr_r1.0`, oracle blond vs twins): ACE's blond effect is smaller than FastDiME's by 0.030 [0.023, 0.037] (p_holm = 0.0024, now on 250 faces).
- **DiME vs FastDiME** (same measure): DiME's blond effect is larger than FastDiME's by 0.016 [0.010, 0.023] (p_holm = 0.0024, n = 100).

## What changes in the paper

Nothing qualitative changes; all claims hold with tighter CIs. Three things are new or changed:

1. The "Small samples" limitation shrinks. ACE is now at 250 faces like FastDiME, and DiME at 100.
2. The ACE-vs-FastDiME blond comparison "on the 60 common images" becomes 250 images, with the same size of effect.
3. New: DiME leaves a small but significant red trace in the box for `planted_marker` (+0.004). This is still no square.
