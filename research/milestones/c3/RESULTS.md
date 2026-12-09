# C3 results: ACE and DiME through the C2 classifier zoo (run1)

**Gate: PASS (4/4).**

| Run | Kernel | Date | Time |
|---|---|---|---|
| Generation + metrics | `gapc-c3-ace-dime` (v1) | 2026-12-09 | all 38 arms, 7.0 h on 2× T4 |

Files: `run1/` (all CSVs, figures and `run_summary.json`; the CFs themselves stay in the Kaggle output). Design: `DESIGN.md` (§9 = changes after C2). FastDiME numbers come from C2 (`../c2/RESULTS.md`), recomputed here on the same images.

**Sample sizes.** The pilot measured 20.3 s per ACE explanation and 67 s per DiME pass on a T4, so both methods were sized at their pre-registered minimums: **ACE n = 60, DiME n = 24** (the first 60 / 24 of C1's eval images; FastDiME has 250). Every arm ran, none was shrunk or skipped. ACE stayed at batch 4 with no out-of-memory retries.

## In one paragraph

All three methods pass the same calibration and rank classifiers in the same order:
- seed twins ≈ 1;
- then same-task controls;
- then planted shortcuts;
- then single-cause and random classifiers.

So the C2 finding (explanations do listen to the classifier) is not FastDiME-specific.

**H1 is supported on the pre-registered test**: S differs between methods. ACE and DiME give 1.25–2.6× larger S than FastDiME on every primary family (Holm p ≤ 0.03). The main reason is a lower noise floor, not bigger reactions: ACE's and DiME's explanations of two seed twins agree much more than FastDiME's do. After dividing out the floor, **ACE still separates shortcut models from their controls best**; DiME and FastDiME are similar.

But a larger S is not "shows the shortcut better":
- **in attribute terms, ACE reveals the blond shortcut *less* than FastDiME** (Δp(Blond) effect −0.030, Holm p = 0.002), because its edits are tiny and local;
- **no method can create the red marker or blond hair**, even for classifiers that look at nothing else. All three methods keep the marker and blond hair when they are already in the image. So C2's "can't, not won't" holds across all three method families on this generator.

## The measurement is calibrated for every method (gates i, ii)

| | ACE (n = 60) | DiME (n = 24) | FastDiME (C2, n = 250) |
|---|---|---|---|
| Twins with CFs | 5 | 5 | 5 |
| Placebo S range (each twin held out) | 0.94–1.11 | 0.93–1.05 | 0.98–1.02 |
| Mean δ distance between twins (noise floor) | 0.099 | 0.075 | 0.192 |
| Validity on twins | 100 % | 100 % | ≥ 97 % |

- **Cross-GPU re-run (ACE):** `baseline_s0` on the other GPU (30 images):
  - 99.85 % of CF pixels are identical, and 99.82 % of pre-explanation pixels;
  - the δ difference is 0.34 % of the twins' mean classifier-attributable edit (gate: ≤ 10 %).
- **Caveat:** ACE's placebo CIs exclude 1 for some held-out twins (twin_s2 1.11 [1.06, 1.16], twin_s3 0.94 [0.90, 0.98]). With ACE's low noise floor, seed twins are not perfectly exchangeable: individual twins differ by up to ±11 %. That is well inside the gate band, but it is the resolution limit for ACE's S.

## Sensitivity S per method (primary: cosine on δ maps; 95 % bootstrap CI; every family p_holm ≤ 0.003)

S = d(twins, X) / d(twin pairs). S = 1 means the classifier is no more different than a seed twin.

| Family | ACE | DiME | FastDiME |
|---|---|---|---|
| `attr_ctrl` (ρ 0.5, C1 subset) | 1.45 [1.36, 1.55] | – | 1.27 |
| `attr_ctrl_hi` (ρ 0.5, nested subset) | 1.76 [1.63, 1.91] | 1.98 [1.77, 2.21] | 1.36 |
| `planted_attr` ρ 0.95 / 0.99 / 1.0 | 2.19 / 2.73 / **3.56** [3.12, 4.13] | – / – / **3.06** [2.63, 3.60] | 1.45 / 1.54 / 1.73 |
| `planted_marker` (ρ 0.99) | 2.80 [2.55, 3.11] | 2.19 [1.97, 2.43] | 1.71 |
| `blond_clf` / `marker_det` | 8.77 / 9.87 | 7.80 / 10.84 | 3.06 / 3.94 |
| `random` / `random_scaled` | 9.98 / 8.30 | 10.57 / 8.62 | 4.14 / 3.54 |
| `cascade_1 … 6` | 2.79 → 7.08 → … → 10.0 | – | 3.27 → 4.10 |

- **Dose response:** ACE grades the blond shortcut by strength: 1.45 (control) → 2.19 → 2.73 → 3.56 as ρ goes 0.5 → 0.95 → 0.99 → 1.0. It is steeper than FastDiME's 1.27 → 1.45 → 1.54 → 1.73.
- **Randomisation (ACE):** similarity to `baseline_s0` falls steadily as more layers are re-initialised (0.75 → 0.30 → 0.16 → 0.14 → 0.11 → 0.01). FastDiME's stays flat at about 0.3. Supporting evidence only: no randomised classifier is ever flipped by any method (validity 0 %), so these are failed explanations. `random_scaled` (gradient norm matched) stays close to `random`, so the gap is not a gradient-scale artefact.

## H1: does classifier sensitivity differ between methods?

Pre-registered test: log S_a − log S_b on the common images and common twins, paired bootstrap, Holm over 3 method pairs × 5 primary families (`h1_methods.csv`). Values are S_a / S_b with a 95 % CI.

| Family | ACE / FastDiME (60 img) | DiME / FastDiME (24 img) | ACE / DiME (24 img) |
|---|---|---|---|
| `planted_marker` | **1.57** [1.39, 1.78] | **1.25** [1.07, 1.42] | **1.30** [1.19, 1.45] |
| `planted_attr_r1.0` | **1.85** [1.64, 2.13] | **1.56** [1.36, 1.83] | 1.13 [0.97, 1.35] |
| `marker_det` | **2.26** [2.03, 2.54] | **2.61** [2.21, 3.14] | **0.85** [0.76, 0.96] |
| `blond_clf` | **2.54** [2.27, 2.88] | **2.35** [2.01, 2.81] | 1.02 [0.91, 1.16] |
| `random` | **2.21** [1.98, 2.47] | **2.49** [2.11, 2.99] | 0.88 [0.77, 1.00] |

Bold means Holm p < 0.05.

**What drives it: the noise floor.** The numerator (how far a different classifier's δ is from the twins') is *not* larger for ACE or DiME. For `planted_marker` it is 0.28 (ACE), 0.16 (DiME) and 0.33 (FastDiME). What differs is the denominator: twins' δs are 2–2.6× closer under ACE and DiME. Part of this comes from how each null is matched:
- ACE's null shares its mask;
- DiME's single null covers every λ_c retry;
- FastDiME's null is matched per noise stream.

Both are legitimate (S is a signal-to-noise ratio by design), but "ACE is 2× more sensitive" should be read as "ACE's classifier-attributable edit is 2× more reproducible across equivalent classifiers".

**Floor-free view (post hoc, point estimates):** dividing each method's S by its own same-task-control S (`attr_ctrl_hi`) removes the floor. It measures how much more a shortcut model stands out than an innocent retrain does.

| Family | ACE | DiME | FastDiME |
|---|---|---|---|
| `planted_attr_r1.0` / control | **2.03** | 1.55 | 1.36 |
| `planted_marker` / control | **1.59** | 1.10 | 1.26 |
| `blond_clf` / control | 4.99 | 3.94 | 2.43 |

ACE and FastDiME are on ACE's 60 images; DiME is on its 24. ACE keeps its advantage: 2.03 vs FastDiME 1.36 for the blond shortcut, and 1.59 vs 1.26 for the marker. DiME and FastDiME are close, and DiME barely separates the marker model from a control (1.10). These ratios have no CIs yet. A bootstrap of the control-normalised ratio is the right test for C5's write-up.

## H2 per method: does the explanation *show* the shortcut? (paired, Holm per method)

**Blond shortcut (Δp(Blond) on δ, oracle).**

| Method | `planted_attr_r1.0` − twins | vs `attr_ctrl_hi` | d_z |
|---|---|---|---|
| FastDiME | +0.037 [0.031, 0.044] | +0.039 | 0.74 |
| DiME | +0.034 [0.017, 0.056] | +0.035 | 0.60 |
| ACE | +0.012 [0.005, 0.020] | +0.016 | 0.53 |

All are significant (Holm p ≤ 0.003). ACE also grades it: vs control +0.006 (ρ 0.95), +0.010 (ρ 0.99), +0.016 (ρ 1.0).

**H1 in effect-size terms:** ACE's blond effect is smaller than FastDiME's by −0.030 [−0.046, −0.017] (Holm p = 0.002), and smaller than DiME's by −0.024 [−0.047, −0.006] (Holm p = 0.20, n = 24). ACE's edits are small and local:
- mean |x′ − x| is 0.005–0.009, against 0.04 for DiME;
- the mask covers 16 % of pixels for twins and 29 % for `planted_attr_r1.0`.

So ACE's high S comes from *where* it edits, not from *what* it changes semantically.

**Marker shortcut:** no method shows it. `planted_marker` vs twins on box redness: +0.0008 (ACE), +0.0003 (DiME), +0.0002 (FastDiME); none is significant. The marker model is still explained differently (S ≈ 2–3), but not by drawing the marker.

## Renderability: creation vs survival (`renderability.csv`)

| | ACE | DiME | FastDiME |
|---|---|---|---|
| `marker_det` validity | 33 % | 4 % | 7 % |
| marker created (vs null) | 5 % (3/60) | 0 % | 2 % |
| marker survives reconstruction | 100 % (filter) | 89 % (τ = 60) | 100 % (null) |
| `blond_clf` validity | 100 % | 92 % | 73 % |
| blond created (oracle, vs null) | 0 % | 0 % | 4 % |
| blond survives reconstruction | 90 % | 85 % | 85 % |
| verdict (marker / blond) | survives, not created | survives, not created | survives, not created |

- **ACE tries to paint the marker:**
  - its pre-explanation puts red into the marker box in 7 % of images (max box redness +0.28, `c3_ace_anatomy_marker_det.png`), and also reddens red-compatible regions such as sunglasses rims;
  - when it does, `marker_det` flips 75 % of the time vs 30 % otherwise.
- **Why it can't finish:** ACE's PGD budget (50 steps × 1/255) limits any pixel change to ≈ 0.20, too little to turn skin or hair saturated red. So ACE's failure is partly a hyper-parameter ceiling, unlike FastDiME's.
- **Blond is flipped without being made blond:** ACE flips `blond_clf` on every image without the oracle ever calling the hair blond (Δp(Blond) +0.035). Those are adversarial-looking edits, not semantic ones.

## What this means for the project

1. **The classifier-swap check generalises across methods.** Three method families (gradient-guided diffusion, its fast variant, adversarial attack + inpainting) all pass the placebo, all order the zoo the same way, and all react to planted shortcuts.
2. **S is not comparable across methods without its floor.** A method can raise S by being more reproducible, not more faithful. For C4–C5 we should report S together with its twin floor and the control-normalised ratio, and add a bootstrap CI for the latter.
3. **Sensitivity ≠ semantic visibility.** ACE has the highest S and the clearest dose response, yet shows the blond shortcut least in attribute terms. A sanity check based only on "does the explanation change?" would rank ACE best; one based on "does it show the right thing?" would rank FastDiME and DiME best.
4. **Renderability is a property of the generator + method budget, not the classifier.** No method creates the marker or blond hair on this DDPM. Any shortcut claim from these VCEs must be read against the method's own creation controls.

## Limits

- **Small DiME sample (n = 24).** Its attribute-distance CIs are wide (e.g. `planted_attr_r1.0` clf_attr S 4.4 [2.0, 14.6]).
- **ACE at n = 60**, versus FastDiME's 250. All H1 tests use the common images only.
- **ACE ran with the official hyper-parameters.** Its marker ceiling (L∞ ≈ 0.20) is a property of that setting; a larger step budget might paint the marker.
- **Randomised classifiers are never flipped**, so the randomisation arm is supporting evidence only (as in C2).
- **The control-normalised ratios are post hoc** and have no CIs yet.
