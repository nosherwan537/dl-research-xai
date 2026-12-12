# C5 WP-A results: final statistics, RISE and occlusion (run1, 2026-12-12)

| Run | Kernel | Compute | Check |
|---|---|---|---|
| WP-A.1 final tables | `c5_tables` | CPU | all 689 recomputed S, R and H1 values match C3 and C4 |
| WP-A.2 reference maps | `c5_refmaps` | 37 min on 2× T4 | 92/92 maps; logits match the committed ones of C1 and C4 |

Files: [`run1/tables/`](run1/tables/), [`run1/refmaps/`](run1/refmaps/). This covers C2–C4 only. `c5_tables` must be extended and re-run when WP-B and WP-C land.

## In short

1. **All five counterfactual methods respond to the classifier.** R is above 1 for both planted shortcuts in every method, except DiME on the red square (1.10 [0.98, 1.25], Holm p = 0.16).
2. **None of the five paints the red square** for the cheating classifier (0 % of images).
3. **Occlusion finds the red square when it is in the picture:** 15.6 % (128 px) and 11.7 % (256 px) of the map falls in the marker box, 40× and 30× an even map. The seed twins stay near 0.1 % or below.
4. **On the clean faces the counterfactual methods got, occlusion does not point at the square either.** So 2 and 3 are not a like-for-like win for heatmaps (see Limits).
5. **RISE is not usable for S or R here.** It fails the placebo check.

## R = S_X / S_ctrl (cosine on edit maps, paired bootstrap 95 % CI)

| Family | FastDiME (n 250) | DiME (24) | ACE (60) | LDCE (24) | TIME (24) |
|---|---|---|---|---|---|
| `planted_marker` | 1.26 [1.21, 1.32] | 1.10 [0.98, 1.25] | 1.59 [1.43, 1.79] | 1.41 [1.25, 1.61] | 1.35 [1.17, 1.55] |
| `planted_attr_r1.0` | 1.28 [1.23, 1.32] | 1.55 [1.41, 1.72] | 2.03 [1.78, 2.34] | 1.44 [1.26, 1.67] | 1.46 [1.31, 1.66] |
| `blond_clf` | 2.25 [2.16, 2.35] | 3.94 [3.42, 4.60] | 4.99 [4.40, 5.77] | 2.02 [1.74, 2.37] | 1.39 [1.26, 1.56] |

FastDiME, DiME and ACE use the 128 px zoo; LDCE and TIME use the 256 px zoo. Do not compare across the two.

TIME's marker result depends on how hard it edits: at the fixed level 25, R for `planted_marker` is 0.88 [0.79, 0.96] (C4 found the same for S).

## H1, within each zoo (Holm over the primary rows)

- **128 px:** 12 of 15 differences in S and 11 of 15 in R are significant. ACE is above FastDiME on all five families, in S and in R. ACE beats DiME in R on both shortcuts and `blond_clf`. DiME and FastDiME do not differ in R on the two shortcuts (p = 0.51 and 0.62).
- **256 px:** LDCE and TIME differ only on `blond_clf` (R 2.03 vs 1.39, p = 0.003).
- **Open:** plan §2 states H1 as prior-heavy (LDCE, TIME) vs gradient-heavy (DiME, FastDiME, ACE). Those groups never share a zoo, so these tests do not answer H1 as it is written.

## H2, shortcut shown in the edit (Holm over methods within a zoo)

- **Red square:** no method adds redness in the box beyond its twins (all p ≥ 0.76).
- **Blond hair (`planted_attr_r1.0`):** FastDiME, DiME and ACE raise the oracle's P(Blond) above both the twins and the control (all p ≤ 0.004). LDCE does so against the twins (p = 0.001) but not the control (p = 0.91). TIME does neither (p = 0.91).

## Reference maps: SDR (share of the map in the marker box; an even map gives 0.0039)

| Explainer | Zoo | Faces | Twins' mean | `planted_marker` | `marker_det` |
|---|---|---|---|---|---|
| Occlusion | 128 | clean | 0.0004 | 0.0029 [0.0024, 0.0036] | 0.0054 [0.0038, 0.0074] |
| Occlusion | 128 | **marked** | 0.0009 | **0.156 [0.140, 0.172]** | 0.497 [0.493, 0.500] |
| Occlusion | 256 | clean | 0.0015 | 0.0046 [0.0035, 0.0058] | 0.0027 [0.0013, 0.0043] |
| Occlusion | 256 | **marked** | 0.0003 | **0.117 [0.090, 0.145]** | 0.552 [0.547, 0.558] |
| RISE | 128 | marked | 0.0039 | 0.0052 [0.0050, 0.0054] | 0.0058 [0.0058, 0.0058] |
| RISE | 256 | marked | 0.0039 | 0.0050 [0.0046, 0.0054] | 0.0063 [0.0063, 0.0063] |

For comparison, the counterfactual edits of `planted_marker` on clean faces have SDR 0.0007–0.0025. Pasting the square makes `planted_marker` predict "smiling" on 62 % (128 px) and 60 % (256 px) of the faces.

## Reference maps: R for occlusion

| Family | 128 clean | 128 marked | 256 clean | 256 marked |
|---|---|---|---|---|
| `planted_marker` | 1.01 [0.96, 1.07] | 2.15 [1.97, 2.35] | 1.28 [1.21, 1.37] | 1.96 [1.72, 2.24] |
| `planted_attr_r1.0` | 1.25 [1.18, 1.32] | 1.25 [1.18, 1.32] | 1.29 [1.20, 1.39] | 1.28 [1.20, 1.38] |
| `blond_clf` | 2.55 [2.37, 2.74] | 2.55 [2.37, 2.75] | 2.09 [1.90, 2.33] | 2.09 [1.89, 2.32] |

Occlusion's placebo S is 0.94–1.11 over both zoos and inputs. A few of these CIs just exclude 1 (largest at 128 px clean: 1.10 [1.07, 1.13]), so occlusion effects of about 10 % should not be read as real.

## Why RISE fails here

On clean faces the RISE map is nearly the same for a trained and a random classifier; what shows is mostly the pattern of the random masks. The likely cause is the score: RISE averages the softmax probability of the predicted class, which barely moves under masking when the classifier is very confident. Distances between twins are then almost zero (about 3e-5), S divides by that, and the placebo S runs from 0.56 to 7.9. Subtracting the map's minimum (`rise0`) does not fix it (0.69 to 2.75). Report RISE's SDR on marked faces only, and not its S or R.

## Limits

- **The inputs differ.** The counterfactual methods only ran on clean faces, where the task is to *add* the square. Occlusion's success is on marked faces, where the square is already there. A like-for-like test would run the counterfactual methods on marked faces and check whether they *remove* it.
- The attribute version of R has no CI for FastDiME, DiME and ACE (per-image oracle values were not saved).
- Reference maps skip the cascade models and C1's `planted_attr` and `attr_ctrl`. Grad-CAM is WP-B.
- The marker shortcut is tested only at ρ = 0.99; the sweep is WP-B.
