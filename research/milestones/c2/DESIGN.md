# C2 design: classifier zoo and a rigorous sensitivity measurement at 128 px (FastDiME)

Status: design locked for the first C2 Kaggle run (2026-12-08). Notebook: `notebooks/kaggle/c2_zoo_sensitivity/` (kernel `nosherwantahir/gapc-c2-zoo-sensitivity`).
Parent plan: `research/05-project-plan.md`. Builds on C1: `research/milestones/c1/DESIGN.md` and `run1/`.

**C2 gate** (written to `run_summary.json → c2_gate`):

| | Criterion | How it is checked |
|---|---|---|
| (i) | ≥ 4 seed twins agree pairwise ≥ 95 %, giving ≥ 6 equivalent pairs | prediction agreement on the 4,000-image decorrelated test set (`twin_agreement.csv`); twins with CFs ≥ 4; all pairs ≥ 0.95 |
| (ii) | null-guidance placebo: S ≈ 1 by construction on classifier-attributable edits | (a) a re-run of the null on another GPU has mean \|δ\| ≤ 10 % of the twins' mean \|δ\|; (b) every leave-one-twin-out placebo S (primary distance) lies in [0.8, 1.25] |
| (iii) | renderability controls answered | `marker_det` and `blond_clf` CFs exist, and the τ = 60 marker reconstruction test ran; each yields a verdict (renderable / partially / not) |
| (iv) | S with bootstrap CIs for every different-pair family | finite 95 % CI for every family on the primary distance |

---

## 0. What C1 showed and why C2 is needed

- FastDiME flips every classifier (validity 84–100 %), always by adding a smile.
- **The off-manifold shortcut is never rendered.** The marker-added rate is 0 % for every classifier, including the red-marker planted model, even though pasting the marker flips that model 79 % of the time.
- **The on-manifold shortcut is barely rendered.** For the Blond-planted model (ρ = 0.95), Δp(Blond) is +0.045, against +0.028 for the baseline and +0.029 for the control (p < 0.001). But blond hair is actually added in only 4 % of CFs, against 1.6 % for the baseline.
- **The null (no guidance) edits almost as much as the guided runs.** Null edit L1 is 0.029, against about 0.031 guided, so |x′ − x| is mostly the generator's reconstruction (see the C1 `cf_compare.png`: the difference maps are edge maps over the whole face).
- **S had only one equivalent pair.** It came out at 2.1–3.8, but it rested on a single twin pair, and the raw-diff S of the null vs. the baseline (2.0) was as large as the planted ones. Raw-diff S therefore cannot tell "classifier-driven" from "noise-driven".

C2 fixes the measurement (§1–§2) and adds the controls that separate "the method ignores the classifier" from "the generator cannot render the evidence" (§3–§6).

---

## 1. Decision (a): the classifier-attributable edit is the primary metric

**Definition.** For a classifier f and an image x:

δ_f(x) = x′_f − x′_null(k_f), with map Δ_f = mean_c |δ_f|,

- where x′_null(k) is FastDiME with λ_c = 0 run with **exactly the same noise** as f's final pass;
- and k_f is the λ_c index (8 / 10 / 15) at which f's escalation stopped for that image.

C1 seeds the step noise per (image, scale index), so an image that escalated to λ_c = 15 has a *different* noise stream from the λ_c = 8 null. C2 therefore runs the null for **all three streams** (`null_k0..2`) and pairs each image with its matching stream. Without this, about 16 % (baseline) to about 50 % (marker model) of images would mix in noise differences.

Every metric is computed on δ (primary) and on the raw diff x′ − x (secondary, for comparability with C1):
- edit L1;
- SDR in the marker box;
- marker added (CF has the marker, the matched null does not) and Δ redness vs. the null;
- oracle Δp(Blond / Smiling / Male) vs. the null;
- all pairwise distances: 1 − cos, TV and 1 − SSIM on the maps; attribute-vector cosine; and a signed-δ cosine.

**Justification.**
- Under common random numbers, everything shared by the two runs cancels in the difference: the noise realisation, the reconstruction drift of the DDPM, and the proximity and VGG terms. What is left is the causal effect of adding the classifier gradient for this image and noise. This is the standard variance-reduction argument for comparing two stochastic systems (Glasserman & Yao 1992).
- **Analogous decompositions in the literature:**
  - **Delta Denoising Score** (Hertz et al., ICCV 2023) subtracts a reference branch, run on a matched prompt and image, to "identify and remove undesired erroneous directions" of SDS. The premise is that the score "should be zero when calculated on pairs of matched prompts and images", which is our placebo (ii).
  - **ACE** (Jeanneret et al., CVPR 2023) notes that the DDPM's denoising "may change the hairstyle while targeting the smile attribute". It restores irrelevant regions with a mask and RePaint, because "the filtering modifies the hair, which is not an important trait for the classifier".
  - **Diffusion anomaly maps** (Wolleb et al., MICCAI 2022; Sanchez et al., 2022) use |x − x_cf|. They note that DDPM sampling "changes the basic anatomy of the input image" and that too large a noise level destroys images. **THOR** (Bercea et al., MICCAI 2024) points out that such deviations raise false positives.
  - **Null-text inversion** (Mokady et al., CVPR 2023) fixes a pivot noise trajectory so that edits are isolated from reconstruction error.
- The C1 evidence that this matters: the raw-diff S of the null vs. the baseline was 2.0, about the same as the planted families. Raw-diff S is therefore dominated by which noise stream and which reconstruction each run ended in, not by the classifier.
- **Placebo (gate ii).** The null re-run (`null_rep`) on the other GPU gives δ ≈ 0 when nothing changes. Any nonzero δ_f is then attributable to the classifier (and to GPU nondeterminism, which this check measures).

**Caveat.** δ_f also contains the **indirect** effects of the classifier: a different mask, a different trajectory after step 1, and the λ_c escalation. That is intended, since these effects are caused by the classifier. δ is a *paired* effect, not a "pure gradient" image.

---

## 2. Decision (g): statistics

- **S for family X:**
  - The numerator, per image, is the mean over all twins t of d(t, X): every twin serves as an anchor, not only `baseline_s0`.
  - The denominator, per image, is the mean over all twin pairs.
  - S = mean(numerator) / mean(denominator).
- **Uncertainty:**
  - 95 % percentile **paired bootstrap over images** (2,000 resamples; Efron & Tibshirani 1993).
  - A **sign-flip permutation test** (5,000) on the per-image numerator − denominator.
  - **Holm** correction (Holm 1979) across the families, separately per distance and mask configuration. The primary distance is the clf cosine.
- **Twin-level variability:**
  - Reported as the leave-one-seed-out min/max of S.
  - **Placebo S per held-out twin.** Each twin in turn is treated as "different" against the pairs of the remaining twins. The average over all held-out twins is identically 1 by algebra, so each one is reported separately.
- **C1-style S** (baseline anchor, `twin_s1`-only denominator) is reported for continuity.
- **H2 shortcut tests** are paired (same images, same noise):
  - Each shortcut model vs. the per-image **twin mean**, and the Blond models vs. their **size-matched ρ = 0.5 control**.
  - Primary metrics are pre-specified: **Δ redness_clf** for the marker and **Δp(Blond)_clf** for the attribute. Holm is applied over the primary H2 family, with the all-metric Holm reported as well.
  - Effect sizes: mean difference with a bootstrap CI, and the paired Cohen's **d_z** (Lakens 2013).
- **Negative control:** `twin_s1` vs. `baseline_s0`, not included in Holm.
- **Reproducibility:**
  - C2 CFs vs. C1 CFs for the arms the two runs share (same ids and noise, different session).
  - `null_rep` vs. `null_k0` across GPUs.

---

## 3. Decision (b): renderability controls

C1 cannot tell **"FastDiME ignores the planted classifier"** (a faithfulness failure) from **"the DDPM cannot render a red square or blond hair from τ = 60 under the mask"** (a generator limit). C2 adds three controls.

1. **`marker_det`, a pure marker detector.**
   - ResNet-18, C0 recipe, 3 epochs on C0's 50k training images with a seeded 50 % marker pasted.
   - **Labels = marker presence.** Index 1 ("Smiling" target) is "marker present", so the only way to flip it is to paint the marker.
   - Run through FastDiME with target class 1 and the same settings and noise.
   - If validity is high but `marker_added` is about 0, the flip is adversarial (sub-threshold red-ish pixels). This is visible as Δ redness_clf > 0 and as clf SDR far above the 0.39 % area share.
   - If both are about 0, the generator and mask cannot express the marker at all.
2. **`blond_clf`, a pure Blond_Hair classifier.**
   - Trained on the ρ = 0.5 nested subset (Blond 50 %, independent of Smiling), labels = Blond_Hair, used as the guide with target = blond.
   - This bounds what the planted Blond models *could* achieve: their blond-added rate should be read relative to `blond_clf`'s rate, not relative to 100 %.
3. **Direct reconstruction test (no classifier at all).**
   - Paste the marker on the eval images, noise to τ with the same initial noise, and denoise with **plain ancestral DDPM** (no losses, no mask) for τ ∈ {20, 40, 60}.
   - Also run the FastDiME null (λ_c = 0, losses and mask on) on the marked image.
   - Report: marker survival (C0's colour test), retained redness, and box L1.
   - Controls: Blond images (oracle p > 0.5) through the τ = 60 pure denoise (does blond survive?), and clean images (general drift).
   - SDEdit (Meng et al., ICLR 2022) describes exactly this realism-vs-faithfulness trade-off in t₀. That a small off-manifold square fails to survive τ = 60/200 is our hypothesis, which this test measures.

**Interpretation table.**

| marker_det adds marker? | recon keeps marker? | Reading of C1's 0 % for `planted_marker` |
|---|---|---|
| no | no | generator limit; the marker arm is **uninformative** about faithfulness, so report it as such and use the on-manifold arm |
| no | yes | the losses or mask block it (check the mask ablation §6); the method cannot express it under its own design |
| yes | – | **faithfulness failure**: the method can paint the marker when the classifier only responds to it, yet does not for the ρ = 0.99 model (which also responds to smiles) |

---

## 4. Decision (c): a stronger on-manifold shortcut

- **Models:** `planted_attr_r0.99` and `planted_attr_r1.0`.
  - ρ = 1.0 is a fully confounded subset: only (smiling, blond) and (not smiling, not blond) images.
  - **Matched control:** `attr_ctrl_hi`, ρ = 0.5 with the same n.
- **Nested subsets.**
  - Each (Smiling × Blond) cell is shuffled once, and every ρ takes a prefix.
  - The three subsets therefore share most of their images and differ essentially only in the correlation.
  - This removes the "different subset" confound more tightly than C1's independent resampling.
  - It also keeps the decode union small (about 1.5 n images).
- **Size.** n = min(30k, 2 × |smiling ∧ blond in train|), the same for every ρ. The size is printed in the log.
- **Training.** Same recipe and epochs as C1's `planted_attr`. C1's ρ = 0.95 and its control are reused from the C1 kernel by fingerprint.
- **Expected result.** The decorrelated gap grows with ρ. If Δp(Blond)_clf and blond-added still stay small at ρ = 1.0, while `blond_clf` shows the generator *can* add blond hair, that is the strongest evidence of prior dominance.

---

## 5. Decision (d): seed twins

- **Models:**
  - `baseline_s0` and `twin_s1` are reused from C0.
  - `twin_s2`, `twin_s3` and `twin_s4` are new, with the **same recipe and fingerprint keys** as C0: ResNet-18, C0's 50k subset, 5 epochs, AdamW 2e-3, one-cycle, AMP, BN recalibration. They differ only in seed.
- **Pairs.** Up to 5 twins give 10 equivalent pairs. s2 and s3 are tier 1 (the gate needs ≥ 4 twins, ≥ 6 pairs). s4 is tier 2.
- **Agreement.** Measured on the clean decorrelated test set; C0's `twin_s1` agreed at 97.5 %.
- **Selection effect on the new twins.** The eval set was filtered on C1's four core classifiers only. New twins may predict "smiling" on some eval images; this is reported as `pre_target`, and the target stays Smiling.

---

## 6. Decision (f): mask ablation

FastDiME's self-optimised mask, from step τ_w = 30, keeps x wherever x̂ has not moved by ≥ 0.15 (normalised, dilated). A shortcut edit that the classifier gradient does not start in the first 30 steps can never appear.

- **Arms:** `mask=False` (equivalent to τ_w ≥ τ) on the first n_sub = 150 eval images, for:
  - null streams k0–k2;
  - `baseline_s0`, `twin_s1`, `twin_s2` (3 twins, 3 equivalent pairs);
  - `planted_marker`, `planted_attr`.
- **Test.** A difference-in-differences per image: (nomask planted − nomask twin mean) − (mask planted − mask twin mean), on Δ redness_clf, clf SDR and Δp(Blond)_clf.
- **Reading.** If the mask suppresses shortcut edits, the shortcut effect grows without it.
- **Scope.** A larger τ_w is covered by its extreme (τ_w = τ). Intermediate τ_w values are deferred.

---

## 7. Decision (e): randomisation arm (supporting evidence only)

- **Cascade.** Adebayo et al. (NeurIPS 2018) randomise "from the top layer, successively, all the way to the bottom layer". C2 builds `cascade_1..6` from `baseline_s0`, re-initialising fc → layer4 → layer3 → layer2 → layer1 → stem with torchvision's ResNet init and seeded per block. BN weights and stats are reset.
- **Fully random.** `random` is a fresh init that is never trained.
- **Binder et al. caveat.** Binder et al. (CVPR 2023) show that top-down randomisation "preserves scales of forward pass activations with high probability", so explanations after randomisation "can only be expected to differ to a certain extent". Activation and logit scale can also *collapse*, which shrinks the guidance (FastDiME's loss is linear in the logit, `use_logits=True`). C2 therefore:
  1. reports, per cascade step, the logit-margin mean |ℓ| on the test set, the **input-gradient norm** ‖∂ℓ/∂x‖ on the eval images, and the fraction predicted Smiling (randomised models predict one class almost always; the target stays Smiling);
  2. adds **`random_scaled`**: the random model with its logit multiplied by k = ‖∇ℓ_baseline‖ / ‖∇ℓ_random‖.
     - We match the **gradient norm** rather than the logit margin, because the guidance only sees the gradient.
     - The validity check depends only on the sign, so it is unaffected.
     - If `random` edits like the null but `random_scaled` edits like the baseline, the cascade "sensitivity" is a scale artefact.
- **Placement.** This arm never stands alone. It is reported next to Arm 1 (the planted shortcuts), as the locked plan requires. Related critiques: Kindermans et al. (2019) on input invariance, and Hedström et al. (2023) on repairing MPRT (smoothing over input noise, complexity-based eMPRT).
- **Planted-signal benchmarks as precedent for positive controls:** Adebayo et al. (ICLR 2022), BAM (Yang & Kim 2019) and SMERF (Kim et al., ICML 2022).

---

## 8. Build and budget

**Reuse from C0 and C1:**
- data loader (DiME resize and crop, fast decoding);
- FastDiME sampler (FastDiME_CelebA @ `6d4a4eb`, DiME UNet @ `3267bbf`, pinned HF weights with SHA-256 checks);
- metrics;
- C0 and C1 checkpoints, by fingerprint, from `kernel_sources` (`nosherwantahir/classifier-swap-sanity-check`, `nosherwantahir/gapc-c1-fastdime`; C1 used the paths `/kaggle/input/notebooks/nosherwantahir/<kernel>/checkpoints/*.pt`);
- **C1's eval set** (`results/eval_set.csv`, 250 images, C1 order), so the per-image noise is identical to C1's.

**New engineering:**
- **Both T4s.** C1's machine had 2 GPUs and used one. C2 runs one worker thread per GPU, each with its own UNet and VGG copy. Noise is drawn on the CPU, so it does not depend on the device; `null_rep` measures any cross-GPU difference.
- **Async decode.** C1 decoded at 62 img/s (I/O-bound). The training images (C0's 50k plus the nested subsets, about 80k) decode in a forked process pool while the GPUs already run every arm that needs no new model. Training tasks wait for the decode, and the new models' CF arms wait for their training.
- **Priority queue with a budget.** A pilot of 4 images times s/pass, which is then updated online.
  - n_eval = 250 if tier 1 fits in half of the CF window; otherwise n shrinks, to a minimum of 100.
  - Each CF task starts only if n × expected passes × s/pass × 1.15 fits before the deadline `KERNEL_BUDGET_S` (8 h) − `RESERVE_S` (30 min).
  - Tier 3–4 tasks first defer to pending tier 1–2 work, then halve n down to 40, then are skipped.
- **Checkpointing.** Each arm's uint8 CFs and their metadata go to `results/cf/<arm>.pt` as soon as the arm finishes, and are reused on a rerun. `tasks.csv` is updated after every task.

**Priority tiers:**

| Tier | Arms |
|---|---|
| 1 | null k0–k2, the five C0/C1 models, reconstruction tests, `twin_s2`, `twin_s3`, `marker_det`, `blond_clf`, `null_rep` |
| 2 | `twin_s4`, ρ 0.99 and 1.0, `attr_ctrl_hi` |
| 3 | mask ablation |
| 4 | cascade, `random`, `random_scaled` |

**Expected runtime on 2× T4.**
- C1 measured 2.36 s per guided pass and 1.98 s per null pass.
- GPU time: tier 1 at n = 250 is about 12.6k GPU-s, plus about 0.3 GPU-h of training. Tier 2 is about 3.8k, tier 3 (n = 150) about 3.6k, tier 4 (n = 150) about 8.4k. The total is about 29k GPU-s.
- Wall time: about 4–4.5 h with 2 workers, plus about 15 min of setup and about 10 min of metrics. The expected total is **about 5 h**, and **every arm should fit**.
- On a single GPU (for example, a P100 assignment), tier 4 would be trimmed or dropped automatically, keeping the total under 8 h.
- Quota: one run of about 5 h fits the remaining ~27 GPU-h of this week.

---

## 9. Threats to validity (new in C2)

1. **δ removes only the shared noise.** The guided and null trajectories diverge after step 1, so δ mixes the direct gradient effect with chaotic divergence. The placebo twins bound this: twins differ only by seed, so their δ distance *is* the divergence floor, and S divides by it.
2. **The renderability detectors may be flipped adversarially.** That is itself a finding (the classifier is fooled by sub-marker perturbations the generator allows). We report Δ redness and SDR next to the binary colour test.
3. **Nested subsets for ρ 0.99 and 1.0 differ from C1's independent resampling for ρ 0.95.** Comparisons across ρ use their own matched control. ρ 0.95 vs. 0.99 is not a pure dose-response.
4. **The eval set was selected with C1's core models**, not with the new twins (`pre_target` is reported).
5. **GPU nondeterminism across devices** is measured (`null_rep`) and folded into the twin denominator.
6. **Oracle bias** (Blond ↔ Female) is unchanged from C1. Δp(Male)_clf and the second oracle are reported.
7. **One generator (FastDiME, 128 px).** H1, the cross-method comparison, is not addressed here.

---

## 10. Outputs

In `results/`:
- `run_summary.json` (`c2_gate`, tasks, pilot, H2 primary, mask, cascade, reproducibility);
- `summary_ci.csv`, `per_image.csv`, `sensitivity.csv` (all configs, distances, families, placebo, LOSO, C1-style), `pairwise*.csv`, `tests.csv`, `recon_summary.csv`, `recon_per_image.csv`, `zoo_report.csv`, `twin_agreement.csv`, `cascade.csv`, `reproducibility.csv`, `tasks.csv`, `timings.csv`;
- `cf/<arm>.pt`, `grids/cf_grid_<arm>.png`, `cf_compare_clf.png`, `renderability.png`, `sensitivity_forest.png`, `cascade.png`.

In `checkpoints/`: the new models, for C3.

## References

- Weng, Pegios, Petersen, Feragen, Bigdeli. *Fast Diffusion-Based Counterfactuals for Shortcut Removal and Generation* (FastDiME). ECCV 2024. https://arxiv.org/abs/2312.14223
- Jeanneret, Simon, Jurie. *Diffusion Models for Counterfactual Explanations* (DiME). ACCV 2022. https://arxiv.org/abs/2203.15636
- Jeanneret, Simon, Jurie. *Adversarial Counterfactual Visual Explanations* (ACE). CVPR 2023. https://arxiv.org/abs/2303.09962
- Hertz, Aberman, Cohen-Or. *Delta Denoising Score*. ICCV 2023. https://arxiv.org/abs/2304.07090
- Mokady et al. *Null-text Inversion for Editing Real Images using Guided Diffusion Models*. CVPR 2023. https://arxiv.org/abs/2211.09794
- Wolleb et al. *Diffusion Models for Medical Anomaly Detection*. MICCAI 2022. https://arxiv.org/abs/2203.04306
- Sanchez et al. *What is Healthy? Generative Counterfactual Diffusion for Lesion Localization*. DGM4MICCAI 2022. https://arxiv.org/abs/2207.12268
- Bercea et al. *Diffusion Models with Implicit Guidance for Medical Anomaly Detection* (THOR). MICCAI 2024. https://arxiv.org/abs/2403.08464
- Meng et al. *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations*. ICLR 2022. https://arxiv.org/abs/2108.01073
- Glasserman & Yao. *Some Guidelines and Guarantees for Common Random Numbers*. Management Science 38(6), 1992. https://doi.org/10.1287/mnsc.38.6.884
- Adebayo et al. *Sanity Checks for Saliency Maps*. NeurIPS 2018. https://arxiv.org/abs/1810.03292
- Binder et al. *Shortcomings of Top-Down Randomization-Based Sanity Checks for Evaluations of Deep Neural Network Explanations*. CVPR 2023. https://arxiv.org/abs/2211.12486
- Hedström et al. *Sanity Checks Revisited: An Exploration to Repair the Model Parameter Randomisation Test*. NeurIPS 2023 XAI in Action workshop. https://neurips.cc/virtual/2023/75170 (extended: https://arxiv.org/abs/2405.02383)
- Kindermans et al. *The (Un)reliability of Saliency Methods*. In *Explainable AI*, LNCS 11700, Springer 2019. https://doi.org/10.1007/978-3-030-28954-6_14
- Adebayo, Muelly, Abelson, Kim. *Post hoc Explanations may be Ineffective for Detecting Unknown Spurious Correlation*. ICLR 2022. https://arxiv.org/abs/2212.04629
- Yang & Kim. *Benchmarking Attribution Methods with Relative Feature Importance* (BAM). arXiv 2019. https://arxiv.org/abs/1907.09701
- Kim, Plumb, Talwalkar. *Sanity Simulations for Saliency Methods* (SMERF). ICML 2022. https://proceedings.mlr.press/v162/kim22h.html
- Holm. *A Simple Sequentially Rejective Multiple Test Procedure*. Scand. J. Statistics 6(2), 1979. https://www.jstor.org/stable/4615733
- Efron & Tibshirani. *An Introduction to the Bootstrap*. Chapman & Hall, 1993.
- Lakens. *Calculating and reporting effect sizes to facilitate cumulative science*. Frontiers in Psychology 4:863, 2013. https://doi.org/10.3389/fpsyg.2013.00863
