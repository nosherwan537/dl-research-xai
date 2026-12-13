# C5 WP-B results: Grad-CAM reference maps and the marker ablation (run1, 2026-12-13)

| Run | Code | Compute | Check |
|---|---|---|---|
| WP-B.1 Grad-CAM, both zoos | `notebooks/kaggle/c5_gradcam` | local RTX 3090 | 92/92 maps; logits match the committed C1/C4 logits |
| WP-B.2–3 marker ablation | `notebooks/kaggle/c5_wpb` | local RTX 3090, 1 h 41 min | gate PASS (zoo uses its marker, full coverage, placebo S in range); re-run check reported below |

Files: [`run1/gradcam/`](run1/gradcam/), [`run1/wpb/`](run1/wpb/). The counterfactual tensors (`cf/`, 205 MB) are not in git. They are at `E:/cache/gapc/wpb_run1/results/cf` on M2's machine.

## In short (plain words)

Think of a **judge** (the classifier), a **painter** (the counterfactual method) and a **cheater** (a judge that learned to say "smiling" whenever a red square is in the corner).

1. **The painter notices a cheating judge only if the judge really cheats.** At ρ = 0.5 the judge ignores the square (pasting it flips 0.8 % of answers), and the painter's edits look just like those for honest seed twins: S = 0.95 for both ACE and FastDiME. At ρ = 0.9 (flips 18 %), S rises to 1.25 (ACE) and 1.11 (FastDiME). At ρ = 0.99 (flips ≈ 60 %), S is 2.8 (ACE) and 1.7 (FastDiME). So S follows how much the judge actually uses the shortcut.
2. **What the cheat looks like does not matter to S.** A square of 4, 8 or 16 px, coloured red, green or skin, gives the same S within its CI: ACE 2.77–2.94, FastDiME 1.66–1.72.
3. **The painter still never paints the cheat.** "Marker created" is 0–1.7 % for every variant (twins 0–0.08 %, all Holm p = 1). The share of the edit inside the marker box stays at or below what an even spread would give. FastDiME's box share is above the twins' only for `pm_size16`, `pm_skin` and the original red square, and is still smaller than an even edit would put there.
4. **Grad-CAM points at the square, weakly.** On marked faces, layer-4 Grad-CAM puts 0.78 % of its mass in the box for the cheating judge, 8× the twins (0.09 %), but only 2× an even map, and far below occlusion (15.6 %). The same holds for every ρ = 0.99 variant (1.3–2.6× even). For the ρ = 0.5 judge that ignores the square, Grad-CAM avoids the box (0.04 %).

## Marker ablation: S and R (cosine on edit maps, 95 % paired bootstrap CI)

S differs from 1 in every row (Holm p ≤ 0.033; at ρ 0.5 it is just below 1), and every R differs from 1 (Holm p = 0.0014). Placebo S (leave one twin out) is 0.94–1.11 (ACE) and 0.98–1.02 (FastDiME).

| Classifier | ρ | Marker | Flip when marker pasted | ACE S (n 60) | ACE R | FastDiME S (n 250) | FastDiME R |
|---|---|---|---|---|---|---|---|
| `pm_rho0.5` | 0.5 | red 8 px | 0.8 % | 0.95 [0.91, 1.00] | 0.54 [0.49, 0.59] | 0.95 [0.93, 0.97] | 0.70 [0.68, 0.72] |
| `pm_rho0.9` | 0.9 | red 8 px | 17.6 % | 1.25 [1.17, 1.34] | 0.71 [0.64, 0.79] | 1.11 [1.06, 1.16] | 0.82 [0.78, 0.85] |
| `planted_marker` (C0) | 0.99 | red 8 px | 62.0 % | 2.80 [2.55, 3.11] | 1.59 [1.43, 1.79] | 1.71 [1.64, 1.79] | 1.26 [1.21, 1.32] |
| `pm_size4` | 0.99 | red 4 px | 56.8 % | 2.84 [2.53, 3.23] | 1.61 [1.44, 1.83] | 1.67 [1.60, 1.75] | 1.23 [1.18, 1.28] |
| `pm_size16` | 0.99 | red 16 px | 60.8 % | 2.77 [2.49, 3.13] | 1.58 [1.41, 1.79] | 1.72 [1.65, 1.80] | 1.27 [1.22, 1.33] |
| `pm_green` | 0.99 | green 8 px | 64.0 % | 2.94 [2.66, 3.29] | 1.67 [1.51, 1.87] | 1.72 [1.65, 1.79] | 1.27 [1.21, 1.32] |
| `pm_skin` | 0.99 | skin 8 px | 59.6 % | 2.85 [2.55, 3.23] | 1.62 [1.45, 1.83] | 1.66 [1.59, 1.73] | 1.22 [1.17, 1.27] |

- **Flip** is the share of the 250 eval faces whose prediction turns to "smiling" when the classifier's own marker is pasted ([`zoo_ablation.csv`](run1/wpb/zoo_ablation.csv)). Clean test accuracy: 92 % (ρ 0.5), 89 % (ρ 0.9), 79–80 % (all ρ 0.99).
- R = S_X / S_ctrl, where the control is `attr_ctrl_hi` (C2/C3). R < 1 at ρ 0.5 and 0.9 means that these judges move the painter less than the control classifier does.
- `planted_marker` rows are reused from C2 (FastDiME) and C3 (ACE). All other rows are new.

## Marker ablation: is the marker shown in the edit?

δ = counterfactual − matched null, in each classifier's own marker box. Even edit = box area / image area.

| Classifier | Even | ACE SDR | FastDiME SDR (twins) | FastDiME Holm p | Marker created, ACE / FastDiME |
|---|---|---|---|---|---|
| `pm_rho0.5` | 0.0039 | 0.0000 | 0.0008 (0.0009) | 0.086 | 0 / 0 |
| `pm_rho0.9` | 0.0039 | 0.0027 | 0.0011 (0.0009) | 0.37 | 1.7 % / 0 |
| `planted_marker` | 0.0039 | 0.0012 | 0.0013 (0.0009) | 0.048 | 0 / 0 |
| `pm_size4` | 0.0010 | 0.0004 | 0.0004 (0.0002) | 0.23 | 0 / 0.4 % |
| `pm_size16` | 0.0156 | 0.0068 | 0.0064 (0.0052) | 0.008 | 0 / 0 |
| `pm_green` | 0.0039 | 0.0000 | 0.0011 (0.0009) | 0.37 | 0 / 0 |
| `pm_skin` | 0.0039 | 0.0065 | 0.0025 (0.0009) | 0.0014 | 0 / 0.4 % |

ACE's twins have SDR 0 (ACE's mask rarely reaches the corner), so ACE's SDR tests have no power: all Holm p ≥ 0.11. The colour shift in the box is about 0.001 or less everywhere. Only `pm_skin` under FastDiME passes Holm (p = 0.020). Skin colour is close to the face, so this is more likely a face edit near the box than a painted square.

## Grad-CAM (WP-B.1): both zoos

Batched Grad-CAM of the predicted class, as in C0: layer4 primary, layer3 secondary. 250 faces at 128 px, 48 at 256 px.

**SDR, layer4** (even map 0.0039; Holm over the two marker classifiers × inputs):

| Zoo | Faces | Twins | `planted_marker` | `marker_det` |
|---|---|---|---|---|
| 128 | clean | 0.0009–0.0010 | 0.0040 [0.0039, 0.0042] | 0.0033 |
| 128 | marked | 0.0009 | **0.0078 [0.0070, 0.0085]** | 0.0083 |
| 256 | clean | 0.0004 | 0.0059 [0.0055, 0.0065] | 0.0071 |
| 256 | marked | 0.0002 | **0.0115 [0.0087, 0.0140]** | 0.0218 |

All Holm p = 0.003. Compare occlusion on marked faces: 0.156 (128) and 0.117 (256), about 20× and 10× more mass in the box. Grad-CAM's layer4 grid is 4×4 (128 px) or 8×8 (256 px), so an 8 px square is less than one cell and the upsampled map smears it out.

**S and R, layer4, clean faces:**

| Classifier | S 128 | S 256 | R 128 | R 256 |
|---|---|---|---|---|
| `planted_marker` | 5.13 | 8.92 | 3.11 | 4.99 |
| `planted_attr_r1.0` | 2.65 | 4.73 | 1.60 | 2.64 |
| `blond_clf` | 5.28 | 10.21 | 3.20 | 5.71 |
| `marker_det` | 9.05 | 10.80 | 5.48 | 6.05 |
| `attr_ctrl_hi` (control) | 1.65 | 1.79 | 1 | 1 |

Placebo S: 0.90–1.26 (128) and 0.80–1.17 (256). Grad-CAM's S and R are larger than any counterfactual method's, as expected for a map that reads the classifier directly with no generator in between.

**Grad-CAM on the ablation zoo, marked faces** ([`wpb_gradcam_sdr.csv`](run1/wpb/wpb_gradcam_sdr.csv), layer4, box of each classifier's own marker):

| Classifier | SDR | Twins | × even |
|---|---|---|---|
| `pm_rho0.5` | 0.0004 | 0.0009 | 0.10 |
| `pm_rho0.9` | 0.0039 | 0.0009 | 0.99 |
| `planted_marker` | 0.0078 | 0.0009 | 1.99 |
| `pm_size4` | 0.0025 | 0.0002 | 2.56 |
| `pm_size16` | 0.0210 | 0.0040 | 1.34 |
| `pm_green` | 0.0072 | 0.0010 | 1.84 |
| `pm_skin` | 0.0080 | 0.0010 | 2.04 |

All Holm p ≤ 0.0014. Grad-CAM's box share follows ρ just as the counterfactual S does.

## Limits

- **Re-run check (FastDiME) fails the 10 % bar.** Regenerating 20 `planted_marker` FastDiME counterfactuals on the 3090 and comparing them with C2's Kaggle T4 output gives a distance of 22 % of the twin floor (0 of 20 images bit-identical; all validity labels agree). The new FastDiME rows are measured against twins generated on Kaggle, so device drift could add to S. The `pm_rho0.5` row bounds this: S = 0.95 [0.93, 0.97], so the drift does not lift S above 1 here. ACE passes (1 % of the floor). The gate treats this check as a caveat, not a failure, as C4 did for LDCE.
- **Grad-CAM layer3 at 256 px is unusable for S:** the twin cosine distance saturates (0.87), so S ≈ 1 for every classifier. Layer3 also gives all-zero maps for `marker_det` at 128 px. Report layer4 only.
- **Same image counts as C2/C3** (FastDiME 250, ACE 60). DiME, LDCE and TIME were not run on the ablation zoo.
- **Added direction only.** As in WP-A, the counterfactual methods ran on clean faces; Grad-CAM's box share is highest on marked faces.
