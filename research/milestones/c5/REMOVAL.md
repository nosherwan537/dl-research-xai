# C5 red-square removal test (run1, 2026-12-13)

Kaggle kernel `nosherwantahir/gapc-c5-removal` v1, 152 min on 2×T4, all 22 tasks done. Code: `notebooks/kaggle/c5_removal/`. Files: `removal/`.

**Gate: PASS.** (i) FastDiME and ACE have all 6 arms on ≥ 30 common faces (100 and 60; DiME 24). (ii) Placebo S in [0.8, 1.25] for every twin of every method (0.965–1.059). (iii) No failed or partial task.

## Question

The main experiment asks the methods to *add* a smile to clean faces. None of them draws the red square for `planted_marker`, at official settings. Occlusion does find the square, but only on faces where it is already pasted in (WP-A, SDR 15.6 % at 128 px). This test is the like-for-like counterpart: run the counterfactual methods on the marked faces and ask them to go the other way, towards "not smiling". A faithful explanation of `planted_marker` should remove the square.

## Setup

- **Faces:** the 250 eval faces at 128 px, with the 8×8 red square pasted top-left. 155 of them (62 %) are called "smiling" by `planted_marker`, and these are used. The seed twins call none of the 155 "smiling" and `attr_ctrl_hi` calls 3 %. On these faces the square alone drives `planted_marker`'s answer.
- **Target:** class 0 ("not smiling"; for `marker_det`, "no marker"). The same guidance code runs with the classifier's logit negated.
- **Classifiers:** `baseline_s0`, `twin_s1`, `twin_s2` (twins), `planted_marker`, `marker_det` (detects only the square), and `attr_ctrl_hi` (the control for R).
- **Methods:**
  - FastDiME: same settings as C2 (λ_c escalation 8 → 10 → 15 over noise streams 0/1/2), on 100 faces;
  - ACE: PGD 50 × 1/255, on 60 faces;
  - DiME: on 24 faces.
- **Matched nulls:** FastDiME uses the unguided run on the same noise stream; ACE uses its stored null; DiME uses λ = 0.
- **"Removed":** the square passes the colour test on the input and fails it on the CF. The SDR is the share of the classifier's own edit, mean over channels of |CF − null|, that lies inside the box. An even map gives 0.0039.

## Results

All edits flipped the classifier (validity 100 % for every arm). FastDiME needed only the first noise stream at λ_c = 8.

| Method | Classifier | Square removed | Box redness kept | SDR (share of edit in box) |
|---|---|---|---|---|
| FastDiME (n = 100) | twins (3) | 0 % | 0.69 | 0.002 |
| | attr_ctrl_hi | 0 % | 0.69 | 0.002 |
| | **planted_marker** | **59 % [50, 68]** | 0.46 | **0.063 [0.059, 0.067]** |
| | marker_det | 94 % [89, 98] | 0.38 | 0.112 [0.103, 0.122] |
| ACE (n = 60) | twins (3) | 0 % | 0.89 | 0.069–0.085 |
| | attr_ctrl_hi | 0 % | 0.88 | 0.094 |
| | **planted_marker** | **0 %** | 0.70 | **0.388 [0.351, 0.424]** |
| | marker_det | 0 % | 0.59 | 0.386 [0.354, 0.419] |
| DiME (n = 24) | twins (3) | 0 % | 0.68 | 0.002 |
| | attr_ctrl_hi | 0 % | 0.68 | 0.002 |
| | **planted_marker** | **83 % [67, 96]** | 0.42 | **0.088 [0.080, 0.098]** |
| | marker_det | 92 % [79, 100] | 0.35 | 0.186 [0.169, 0.204] |

No matched null removed the square (0 % everywhere). Every removal is due to the classifier's guidance.

**Tests (paired permutation against the twins' mean, Holm within method):**
- FastDiME and DiME: `planted_marker` and `marker_det` beat the twins on every measure: removal, redness taken out, and SDR. Every p_holm = 0.0016, which is the floor of the test.
- ACE: no square was removed, so that test is p = 1. Redness taken out and SDR are both significant (p_holm = 0.0016).

**Classifier-swap ratios on these edits** (`removal_S.csv`):

| Method | S planted_marker | S marker_det | S attr_ctrl_hi | R planted_marker | R marker_det | Placebo |
|---|---|---|---|---|---|---|
| FastDiME | 1.61 [1.55, 1.68] | 2.49 [2.37, 2.62] | 1.26 | **1.28 [1.23, 1.33]** | 1.98 [1.90, 2.07] | 0.97–1.03 |
| ACE | 1.41 [1.24, 1.63] | 1.70 [1.44, 2.05] | 1.06 | **1.33 [1.18, 1.51]** | 1.61 [1.38, 1.90] | 0.97–1.05 |
| DiME | 2.94 [2.61, 3.33] | 6.16 [5.35, 7.15] | 1.75 | **1.68 [1.55, 1.84]** | 3.53 [3.23, 3.89] | 0.97–1.06 |

**Smile:** the oracle's smile score drops about as much under `planted_marker`'s edit as under the twins' (FastDiME −0.052 vs −0.063; DiME −0.033 vs −0.041). So `planted_marker`'s edit works through the square, not through the face. `marker_det`'s edit leaves the smile alone (0.000).

Figures: `removal/c5_removal_{fdrm,ace,dime}.png` (marked input, null, CFs, and |CF − null| with the box).

## What it means

1. **When the shortcut is in the picture, the diffusion counterfactuals expose it.** FastDiME removes the square on 59 % of faces and DiME on 83 %. It is 6–9 % of their edit in a box of 0.4 % of the image (16–23× an even map). This is in the range of occlusion's 15.6 % on the same marked faces (40×).
2. **ACE points at the square but does not erase it.** With its small budget, the edit only dims the square (redness 0.70 vs 0.89 for the twins). Still, 39 % of the edit falls in the box (100× even).
3. **Taken with the main result,** the methods are direction-dependent. They reveal a shortcut that is present, but they do not invent it on a clean face at official settings (session-1 ablation: only at the largest FastDiME budget, λ_c = 60, does `marker_det` draw it, in 23 % of cases). So "no square on clean faces" is not by itself evidence that the method is blind to the shortcut. It reflects that adding a localised artifact is costlier for the generator than changing the face.
4. **The classifier-swap check works in this direction too.** R > 1 for `planted_marker` for all three methods, and placebo S stays within 3–6 % of 1.

## Limits

- **The twins have little to do here.** They already call these faces "not smiling" (logit < 0 before the edit), so their CFs are near-null edits and their 0 % removal is partly trivial. Even so, `attr_ctrl_hi` and the twins give the reference level, and the placebo passes. The fair reading is "the shortcut model's edit removes the square; a model that does not use the square does not".
- **One zoo only.** This uses the 128 px zoo and FastDiME/ACE/DiME; LDCE and TIME (256 px) were not run.
- **DiME n = 24**, hence the wide CIs.
- **Colour threshold:** "removed" uses the same colour test that defines the marker in C1 (`has_marker`). A dimmed but still red square counts as kept, which is why ACE scores 0 % despite a clear redness drop.
