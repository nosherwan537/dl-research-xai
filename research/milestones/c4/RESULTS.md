# C4 results: LDCE and TIME through a 256 px CelebA-HQ zoo (run1)

**Gate: 3 of 4 pass, and (iii) passes on its main test.** Both placebo checks pass. The one failure is the LDCE cross-GPU re-run: its δ distance is 31 % of the twins' mean, against a ≤ 10 % rule. The cause is found below (half-precision rounding on a different GPU and batch size). It makes LDCE's S *conservative* and changes no conclusion. C5 re-checks it on one device in fp32 (§ Limits).

| Run | Kernel | Date | Time |
|---|---|---|---|
| Zoo + generation + metrics | `gapc-c4-ldce-time` (v1) | 2026-12-10 | all 46 tasks, 5.5 h on 2× T4 (budget 6.5 h) |

Files: `run1/` (all CSVs, figures, grids, TIME tokens and `run_summary.json`; CFs and checkpoints stay in the Kaggle output). Design: `DESIGN.md`. C3 numbers for FastDiME, ACE and DiME come from `../c3/RESULTS.md`.

**Sample sizes.** The pilot measured 0.47 s per LDCE step and 69 s per TIME image at four edit levels (fp16; fp16 and fp32 noise predictions agree to cosine 0.9999). The full run was faster once warm: about 44 s per LDCE explanation and 25 s per TIME image (`tasks.csv`). It chose **200 DDIM steps** for LDCE (500 does not fit), **LDCE n = 24, TIME n = 24** on the same 24 eval images, plus 16 images for the consensus ablation and the reconstruction tests. Every task ran; none was shrunk or skipped. LDCE's fp32 fallback was never needed (0 of 22,617 steps).

## In one paragraph

LDCE and TIME pass the same calibration as the three C3 methods: seed twins ≈ 1, then the same-task control, then planted shortcuts. So the core finding holds for **all five methods**: diffusion counterfactuals do listen to the classifier. After dividing by the control, both new methods separate the planted shortcuts about as well as DiME and FastDiME (R ≈ 1.35–1.46), below ACE.

Three findings are new:
1. **LDCE as shipped ignores the classifier.** Its official CelebA-HQ config gives *bit-identical* CFs for three different classifiers (100 % identical pixels). The classifier never enters.
2. **TIME's sensitivity to the marker model comes from how hard it edits, not what it edits.** At a fixed edit strength TIME cannot tell the marker model from a twin (S = 1.05, p = 0.11), exactly as the design predicted for a black-box method.
3. **Neither method ever paints the marker** (0 of 24 for both), even though both *keep* a marker that is already there (LDCE 75 %, TIME 81 %). TIME is the first method that sometimes adds blond hair (12.5 % for `blond_clf`).

## Calibration (gates i, ii, iii)

- **Zoo (i, pass).** The five seed twins reach 0.927–0.940 clean accuracy, with pairwise agreement ≥ 0.959. `planted_marker` flips to "smiling" on 81 % of pasted faces. `planted_attr_r1.0` has a decorrelated blond gap of 0.53.
- **Coverage (ii, pass).** LDCE ran 5 twins; TIME ran 4 (TIME has no `twin_s4`, by design: 4 token trainings fit the budget).
- **Placebo (iii, pass).** Leave-one-twin-out S, primary distance:

| Method | Placebo S per held-out twin (95 % CI) |
|---|---|
| LDCE | 0.95, 0.92, 1.02, 1.03, 1.09 (all CIs inside [0.88, 1.15]) |
| TIME | 0.98, 1.01, 0.98, 1.03 (all CIs inside [0.89, 1.14]) |

- **LDCE re-run (iii, fails the 10 % rule).** `baseline_s0` re-run on the other GPU:
  - the CFs differ by **0.0026 mean absolute** (about one grey level), with 72 % of pixels identical;
  - the difference is spread evenly over all 12 images (57–83 % identical each); no run diverged;
  - but LDCE's classifier-attributable edit is tiny (mean L1 0.009), so the ratio is 0.31.
  - In cosine distance on δ, the re-run is 0.11 apart, twin pairs 0.31, and `planted_marker` 0.63.

  **Cause:** fp16 arithmetic on a different GPU and batch size (12 vs 24), compounded over 200 guided steps. Deterministic algorithms were on; C3's fp32 methods passed the same check at 0.34 %.

  **Effect:** this noise is inside every twin-pair distance (arms are spread across both GPUs), so it inflates S's denominator. **LDCE's S and R are therefore biased toward 1**, not away from it, and the placebo still lands at 1.

## Sensitivity S (primary: cosine on δ maps; 95 % bootstrap CI; every family p_holm ≤ 0.002)

| Family | LDCE | TIME (official level) | TIME at fixed level 25 | LDCE without consensus (n = 16) |
|---|---|---|---|---|
| `attr_ctrl_hi` (control) | 1.34 [1.23, 1.45] | 1.40 [1.26, 1.55] | 1.19 [1.10, 1.32] | 1.38 [1.16, 1.68] |
| `planted_marker` | 1.88 [1.70, 2.11] | 1.88 [1.66, 2.15] | **1.05 [0.99, 1.11]** (p = 0.11) | 1.89 [1.54, 2.33] |
| `planted_attr_r1.0` | 1.93 [1.74, 2.16] | 2.03 [1.82, 2.32] | 1.48 [1.33, 1.64] | 2.01 [1.70, 2.41] |
| `blond_clf` | 2.70 [2.33, 3.16] | 1.94 [1.76, 2.17] | 1.68 [1.53, 1.86] | – |
| `marker_det` | 3.04 [2.66, 3.51] | not run (one-class on clean faces) | – | – |
| `random` | 2.62 [2.28, 3.02] | not run | – | – |

- The order is right for every method: twins < control < shortcuts.
- The scale is compressed compared with C3: LDCE's random classifier reaches only 2.6, against 4–10 for the C3 methods. LDCE's edits stay small and face-like whatever the classifier says.
- **Consensus ablation.** Removing LDCE's consensus cone (`ldcenc`, deg = 180°) changes nothing measurable (S within 0.1, R within 0.08). The filter is not what keeps LDCE close to the prior; the generator and its small step budget are.

## Control-normalised ratio R = S_X / S_ctrl (paired bootstrap 95 % CI)

| Family | LDCE | TIME | C3 point estimates: ACE / DiME / FastDiME |
|---|---|---|---|
| `planted_attr_r1.0` | 1.44 [1.26, 1.67] | 1.46 [1.31, 1.66] | 2.03 / 1.55 / 1.36 |
| `planted_marker` | 1.41 [1.25, 1.61] | 1.35 [1.17, 1.55] | 1.59 / 1.10 / 1.26 |
| `blond_clf` | 2.02 [1.74, 2.37] | 1.39 [1.26, 1.56] | 4.99 / 3.94 / 2.43 |

See `run1/c4_ctrlnorm_all_methods.png`. ACE still separates shortcuts best. LDCE and TIME sit with DiME and FastDiME for the planted shortcuts, and lowest of all for the single-cause `blond_clf`. CIs for the C3 methods are a C5 job (WP-A).

## H1 within C4: LDCE vs TIME

On the same 24 images, LDCE and TIME do not differ for `planted_attr_r1.0`, `attr_ctrl_hi` or `planted_marker` (S ratio 0.99–1.03, Holm p = 1.0; R the same). They differ for `blond_clf`: LDCE 2.80 vs TIME 1.94 (Holm p = 0.003). No paired test is made across the 128 px and 256 px zoos.

## H2: does the explanation *show* the shortcut?

| | LDCE | TIME | TIME at level 25 |
|---|---|---|---|
| Marker created, `planted_marker` | 0 / 24 | 0 / 24 | 0 / 24 |
| Marker box redness vs twins | −0.0005, p = 0.36 | −0.0020, p = 0.67 | +0.0004, p = 0.83 |
| Blond probability added, `planted_attr_r1.0` vs twins | **+0.004, p = 0.0006** | +0.013, p = 0.67 | +0.011, p = 0.16 |
| Blond added, `blond_clf` | 0 % | **12.5 %** | 0 % |

- LDCE shows the blond shortcut by a small, significant amount (the oracle's blond probability rises by 0.4 points). It shows nothing for the marker.
- TIME adds blond hair for the blond-only classifier on 3 of 24 faces: the first method in the project that ever creates the shortcut. Its average effect is large (+0.085) but not significant at n = 24 (p = 0.13).

## Renderability: creation vs survival

| | LDCE | TIME |
|---|---|---|
| Marker kept when already in the input | 75 % [56, 94] | 81 % [63, 100] |
| Marker created for `marker_det` | 0 % (validity 0 %) | not run |
| Blond kept when already in the input | 75 % [50, 94] | 81 % [63, 100] |
| Blond created for `blond_clf` | 0 % (validity 46 %) | 12.5 % (validity 21 %) |
| Verdict | marker and blond: survive, not created | marker: survives; blond: partly renderable |

Same pattern as C3: the generators can *keep* the marker but no method *creates* it. Stable Diffusion's broader prior does not change that.

## LDCE as shipped (`guidance: free`)

`ldce_shipped.csv`: the official CelebA-HQ config gives identical CFs (max pixel difference 0, 100 % identical) for `baseline_s0`, `planted_marker` and `blond_clf` on 8 images. It is a text-prompted edit ("a photo of a smiling person") that never consults the classifier. Those edits flip `baseline_s0` 88 % of the time and `planted_marker` 0 %. **Any "explanation" produced with the shipped config is an explanation of the prompt, not of the classifier.** The guided runs above use LDCE's classifier-guided branch, with the hyper-parameters in `DESIGN.md` §1.

## TIME: token noise and level choice

- **Token twin.** Re-training TIME's tokens for the *same* classifier with another seed moves the explanation as much as the honest control does: S = 1.37 for the token twin vs 1.40 for `attr_ctrl_hi` (`reproducibility.csv`). So TIME cannot tell a re-trained classifier from its own training noise. The planted shortcuts (1.9–2.0) do clear it.
- **Level choice drives the marker result.** TIME picks the smallest of levels 15/20/25/35 that flips the classifier. Twins need about level 19; `planted_marker` and `planted_attr_r1.0` need about 32–33. The bigger edit alone raises the distance. At a fixed level, the marker model's S drops to 1.05, as the design predicted (TIME learns only from clean faces, where the marker model behaves like the baseline). `planted_attr_r1.0` keeps S = 1.48 at a fixed level, because its predictions on clean faces really differ.
- **Token curves** (`c4_time_token_curves.png`): losses are noisy over 600 iterations and tokens drift 0.015–0.021 from initialisation; there is no sign of collapse.

## What this means for the project

1. **H1 across all five methods:** every method listens to the classifier, but how much differs, and the noise floor matters as much as the reaction. Final cross-method tables with CIs are C5 WP-A.
2. **No method shows an off-manifold shortcut.** Five methods, three generators (DDPM, Stable Diffusion via LDCE, Stable Diffusion via TIME), zero marker creations. The C3 conclusion ("can't, not won't") now holds across generator families.
3. **Two failure modes are specific to "prior-heavy" methods,** and both belong in the paper:
   - a shipped config that bypasses the classifier (LDCE);
   - a black-box method that reacts to edit size, not content (TIME).
4. **TIME is the only method that ever renders the blond shortcut.** That is worth a figure.

## Limits

- **n = 24 per method.** CIs are wide for attribute effects (H2 blond for TIME). C5 WP-C extends the image count once quota allows.
- **The LDCE re-run check failed (see above).** C5 adds a same-device, fp32 re-run of 12 images (about 0.3 GPU-h) to measure pure run-to-run noise, and reports S with the floor alongside.
- **The 256 px zoo is weaker than the 128 px one:** `planted_marker` paste flip 0.81 (128 px: about 1.0), `planted_attr_r1.0` gap 0.53. That is partly why the LDCE and TIME shortcut models differ less from their controls.
- LDCE ran at 200 DDIM steps, not the official 500 (budget). The pilot's fp16 check agrees with fp32 to cosine 0.9995 on the classifier score.
