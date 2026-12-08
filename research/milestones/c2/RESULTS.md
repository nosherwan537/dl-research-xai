# C2 results: FastDiME classifier zoo with a rigorous sensitivity measurement (run1)

**Gate: PASS (4/4).**

| Run | Kernel | Date | Time |
|---|---|---|---|
| Generation | `gapc-c2-zoo-sensitivity` | 2026-12-08 | all 48 tasks, about 3.6 h on 2× T4 |
| Metrics | `gapc-c2-metrics` | 2026-12-09 | 10 min |

The generation run crashed in its first metrics cell (CUDA out of memory), so the metrics were recomputed from its saved counterfactuals, which were frozen into the private dataset `nosherwantahir/gapc-c2-run1`. Recovery details: `notebooks/kaggle/c2_zoo_sensitivity/metrics_kernel/README.md`. Files: `run1/`. Design: `DESIGN.md`.

## In one paragraph

FastDiME **does listen to the classifier**:
- Counterfactual edits change more when the classifier changes in function than when only its random seed changes.
- The change grows with the strength of a planted shortcut.
- Randomised classifiers produce no smile at all.

But FastDiME **can only make small edits**:
- It cannot paint the red square even for a classifier that looks at nothing else.
- It cannot turn hair blond even for a classifier that looks only at hair colour.

So C1's "the marker is never added, and blond hair barely" was mostly **"can't", not "won't"**. Read against what FastDiME is able to draw, the blond-shortcut models get *as much* blond as a pure blond classifier.

## The measurement is calibrated (gates i, ii)

- **Twins:** 5 seed twins agree pairwise on ≥ 97.2 % of the 4,000 test images, giving 10 equivalent pairs.
- **Placebo:** holding each twin out in turn as "different" gives S between 0.98 and 1.02 on the primary distance, with every CI covering 1.
- **Bit-exact reproducibility:**
  - the null re-run on the other GPU is identical to the original (mean |Δ| = 0);
  - C2's CFs for the arms shared with C1 are identical to C1's (same images, same noise, a different session).
- **Raw diffs are misleading. Use δ.** On the raw diff |x′ − x|, the *no-classifier* null already scores S = 1.73, about as "different" as the planted models. On the classifier-attributable edit δ = x′_f − x′_null, the shared reconstruction cancels out.

## Sensitivity S (primary: cosine on the δ maps; 250 images; 95 % bootstrap CI; all families p_holm ≤ 0.0032)

S is how much more a classifier's edits differ from the twins' edits than the twins differ among themselves. S = 1 means no different from a seed twin.

| Family | What it is | S (pixel δ) | S (attribute δ) |
|---|---|---|---|
| placebo (each twin held out) | same data, other seed | 0.98–1.02 | 0.90–1.12 |
| `attr_ctrl` / `attr_ctrl_hi` | same task, different training subset (ρ = 0.5) | 1.27 [1.24, 1.31] / 1.36 [1.32, 1.40] | 1.35 / 1.66 |
| `planted_attr` ρ 0.95 / 0.99 / 1.0 | blond shortcut, increasing strength | 1.45 / 1.54 / **1.73** [1.67, 1.80] | 1.98 / 2.25 / 2.69 |
| `planted_marker` | red-marker shortcut, ρ 0.99 | 1.71 [1.64, 1.79] | 2.44 |
| `blond_clf` / `marker_det` | single-cause detectors | 3.06 / 3.94 | 15.4 / 16.0 |
| `cascade_1…6`, `random`, `random_scaled` | randomised | 3.27 → 4.10, 4.14, 3.54 | 9.9 → 17.2 |

The ordering is the one a faithful method should show: **twins ≈ 1 < same-task controls < planted shortcuts (graded by ρ) < single-cause / random classifiers.**

The randomisation arm is supporting evidence only. Its classifiers are never flipped (validity 0 %), so their CFs are "failed" edits at λ_c = 15. `random_scaled` (gradient norm matched to the baseline) gives S = 3.5 against 4.1 for `random`, so the gap is not a gradient-scale artefact (Binder et al. 2023).

## H2: does the explanation show the shortcut? (paired, Holm-corrected)

**On-manifold shortcut (blond hair): yes, in proportion to its strength.** Δp(Blond) is the oracle's change in blond probability, measured on δ.

| Model | Δp(Blond) | vs. its matched ρ = 0.5 control | d_z | Second oracle |
|---|---|---|---|---|
| ρ = 0.95 | +0.039 | +0.023 | 0.54 | agrees |
| ρ = 0.99 | +0.048 | +0.021 | 0.61 | agrees |
| ρ = 1.0 | **+0.060** | +0.021 | 0.74 | agrees |

All p_holm = 0.0014.

**Off-manifold shortcut (red marker): no.** Δ redness in the marker box is +0.0002 [−0.0002, 0.0007] (p_holm 0.26), and the marker is added 0 % of the time.

## Renderability: "won't" versus "can't" (gate iii)

| Control | Result | Reading |
|---|---|---|
| Paste the marker, then denoise from τ = 20 / 40 / 60 (no classifier) | the marker survives in 100 / 100 / 89 % of images (redness retained 0.79 / 0.71 / 0.58) | the generator can **keep** a marker that is already there |
| `marker_det` (flips **only** through the marker) | validity **6.8 %**, marker added 2 %, Δ redness +0.012 | FastDiME **cannot create** the marker, even when that is the only way to flip the classifier |
| Blond images denoised from τ = 60 | blond survives in 85 % | the generator can keep blond hair |
| `blond_clf` (flips **only** through blondness) | validity 73 %, but blond added only **4.4 %** (Δp +0.041) | FastDiME flips a blond classifier through subtle changes, not by making hair blond |

**Correction to the automatic verdict.** `run_summary.json` labels both shortcuts "renderable". That label comes from the *survival* tests. The *creation* tests (`marker_det`, `blond_clf`) are what matter for faithfulness, and they say:
- **Marker:** not creatable by FastDiME at τ = 60/200. The marker arm is **uninformative about FastDiME's faithfulness**; it can only test methods that can paint it (for example ACE's pixel-space attack, in C3).
- **Blond:** creatable only weakly. The planted models' blond increase (+0.039 to +0.060) **matches or exceeds `blond_clf`'s own (+0.041)**. Relative to what FastDiME can render, the shortcut is fully reflected.

The C3 gate will use the creation rate for this verdict.

## Mask ablation (150 images)

Without FastDiME's self-optimised mask:
- the edit size grows (raw L1 0.031 → 0.042);
- the blond shortcut effect grows: the difference-in-differences of Δp(Blond) is +0.0056 [0.0030, 0.0083], p_holm 0.0006;
- the marker is still never painted.

So the mask suppresses part of the on-manifold shortcut. It is not the reason the marker is missing.

## What this means for the paper and for C3

1. **The classifier-attributable edit (δ) together with seed-twin placebos gives a calibrated sensitivity measure.** Raw difference maps would have called a no-classifier run "sensitive".
2. **Renderability controls are necessary.** Without them, C1's 0 % marker rate would have been reported as unfaithfulness. That is a methodological point for the paper: a planted-shortcut sanity check must show that the method can render the shortcut at all.
3. **For C3:**
   - **ACE** optimises in pixel space and may be able to paint the marker, which would make the off-manifold arm informative.
   - **DiME** shares FastDiME's τ and losses and will probably hit the same limit.
   - C3 must read the shortcut arms *relative to each method's own renderability controls*.
   - C3 should load C2's models and CFs from the frozen dataset.

## Caveats

- One generator and one setting (DiME DDPM, τ = 60/200, FastDiME's λ values). Larger τ might render more and lose fidelity; this is not tested.
- Randomised classifiers are never flipped, so their S compares failed edits. They are supporting evidence only.
- Oracle bias: Blond ↔ Female. The Δp(Male) and second-oracle checks agree.
- The eval set was selected with C1's four core models.
