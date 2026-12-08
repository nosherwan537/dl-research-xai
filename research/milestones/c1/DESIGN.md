# C1 design: first real FastDiME counterfactuals (baseline vs planted shortcuts)

Status: design locked for the first C1 Kaggle run (2026-12-08). Notebook: `notebooks/kaggle/c1_fastdime/`.
Parent plan: `research/05-project-plan.md` (Gap C). C0 results: `research/milestones/c0/`.

**C1 gate:** validity ≥ 80 % for `baseline_s0`, `planted_marker` and `planted_attr`, and the run tells us whether the edits target the planted shortcut.

---

## 1. Research findings

### 1.1 FastDiME's sampling algorithm, from the code

Sources:
- **FastDiME_CelebA** @ `6d4a4eba939d3e3678be6ead2347d5351efbc7e4` (https://github.com/ppegiosk/FastDiME_CelebA, MIT © 2024 Paraskevas Pegios): `core/sample_utils.py::get_FastDiME_iterative_sampling`, `clean_class_cond_fn`, `dist_cond_fn`, `generate_mask`, `PerceptualLoss`; `main.py`; `run_fastdime.sh`.
- **DiME** @ `3267bbfb383dc8cfe6760d77b61d9d154b03c46b` (https://github.com/guillaumejs2403/DiME, MIT © 2022 Guillaume Jeanneret), which is built on openai/guided-diffusion (MIT © 2021 OpenAI).

FastDiME's `core/` matches DiME's apart from an unused import, an extra `self.alphas` attribute and a `__main__` block. We import the UNet and `SpacedDiffusion` unchanged from DiME's commit, which C0 already verified. We re-implement only the sampling loop (§2.4 says why).

For each image x ∈ [−1, 1]:

1. **Start:** z = `q_sample(x, t=τ)` on the respaced chain, with x̂ = x.
2. **Loop:** for i = τ−1 … 0 (note: the loop starts at τ−1 after noising at τ; this off-by-one is in the original and we keep it):
   - `out = p_mean_variance(UNet, z, i, clip_denoised=True)`.
   - g = ∇_x̂ [λ_c · (−(y·ℓ(x̂) − (1−y)·ℓ(x̂)))], using `use_logits=True` and `scale_grads=False`. **The classifier is evaluated on the one-step denoised estimate x̂ = `pred_xstart` from the previous step**, not on the noisy z. At the first step x̂ = x.
   - Add ∇_z λ_1 Σ‖z − x‖₁: the L1 term is on the **noisy** z ("following the original implementation of DiME").
   - Add ∇_x̂ λ_p · L_VGG(x̂, x). L_VGG uses VGG-19 `features[:18]` on ImageNet-normalised clamp((·+1)/2), as an MSE averaged per image and summed over the batch.
   - Update: mean ← mean − σ² · g, then z ← mean + σ·ε (stochastic, `use_sampling_on_x_t=True`), then x̂ ← `pred_xstart`.
3. **Self-optimised mask:** applies when step index j ≥ τ_w.
   - M = maxpool_{5×5}(Σ_c |x̂ − x| / max) ≥ 0.15.
   - Outside M: x̂ ← x and z ← `q_sample(x, i)`.
4. **Output:** after the loop, z ← x outside M. The CF is z.
5. **Classifier-scale escalation:** λ_c ∈ (8, 10, 15) is tried in order. Images the classifier has not yet flipped are re-run with the next scale from the **same initial noisy image** (`noise_img` is computed once). Images still unflipped keep the λ_c = 15 result and count as invalid.

**CelebA hyperparameters.** These come from `run_fastdime.sh`. FastDiME App. A.2 confirms them: "same hyperameters as in DiME … τ=60 out of 200 re-spaced time-steps, λ_p=30 and λ_1=0.05 and λ_c∈{8,10,15}. For our self-optimized masking scheme, we normalize the masks, use a threshold of 0.15, and perform a dilation operation to set the mask as a square with a width and height of 5 pixels".

| Setting | Value |
|---|---|
| DDPM | 500 steps, linear schedule, `learn_sigma`, 128 channels, attention at 32/16/8, fp16 |
| Respacing | 200 |
| τ | 60 |
| τ_w | 30 (τ/2) |
| λ_c | 8, 10, 15 |
| λ_p | 30 (VGG layer 18) |
| λ_1 | 0.05 |
| Dilation | 5 |
| Mask threshold | 0.15 |
| Batch | 10 |
| Seed | 4 |

**Classifier input.** DiME's DenseNet-121 (`classifier.pth`) takes [−1, 1] images directly: `main.py` calls `classifier(img)` on the normalised tensor, with no `Normalizer`. It outputs one logit, index 31 = Smiling. The target is `1 − pred`.

**Oracle.** DiME's oracle (`oracle.pth`, VGGFace2 ResNet-50 + linear head over 40 attributes) is fed [0, 1] images in DiME's `OracleMetrics`. Its backbone then maps them through (x+1)/2 again. We feed [0, 1] exactly as DiME does, which is also how C0 validated it at 93.8 % Smiling accuracy.

**Runtime.** FastDiME Table 3 (https://arxiv.org/html/2312.14223): 1,000 CelebA "smile" CFs at batch 5 on an RTX 5000 (Turing, 16 GB) took 13.6 ± 5.1 s per batch, so about 2.7 s per image. DiME took 218.8 s per batch, about 44 s per image. DiME §5 notes it needs "∼1800" DDPM calls per explanation (https://arxiv.org/abs/2203.15636).
- A T4 (Turing, 65 TFLOPS fp16 tensor cores) is in the same class, so we expect **about 2–5 s per image per classifier** including escalation.
- The notebook does not assume this. It times a 4-image pilot and sizes n from the measurement (§2.6).

### 1.2 FastDiME's shortcut experiments (ECCV 2024, arXiv 2312.14223)

- **CelebA shortcut is a natural attribute, not a patch.** "To assess our shortcut detection pipeline, we set 'smile' as a shortcut in predicting 'age'" (§4.1). Training sets D_k, k ∈ {100, 75, 50}: "k% of y=1 samples are also positive in s". There are 10k training images. The repo's `ShortcutCelebADataset` builds the four (Smiling × Young) cells from k.
- **The generator was not retrained on CelebA:** "For CelebA, we use the same trained DenseNet121 classifier and DDPM as in DiME and ACE" (§4.1). The shortcut (a smile) is on the DDPM's training manifold by construction.
  - For the medical datasets (pacemaker, chest drain, ruler) they *do* train DDPMs on data that contains the shortcut.
  - So FastDiME never asks a clean-data DDPM to render an artificial marker. This is direct precedent for our concern in §2.1.
- **Detection protocol.** FastDiME edits the **shortcut** (Smiling) with a shortcut classifier, then measures how much the **task** model's output moves:
  - MAD = mean|f(x) − f(x_cf)| and MD on test_u (balanced) vs test_u^c (shortcut counterfactually flipped);
  - AUROC on test_k, test_u and test_u^c.
  - CelebA: MAD 0.32 / 0.17 / 0.14 for D_100 / D_75 / D_50. The balanced model is not zero, which is a reference floor.
- They also warn that generators "reproduce (potentially spurious) correlations from training" (§5).
- **Difference from our question.** FastDiME uses CFs as a *tool* to test a classifier. Our question runs the other way: given a classifier with a *known* shortcut, does the CF *explanation* of its decision reveal the shortcut, and does the explanation change when the classifier is swapped while the generator stays fixed?

---

## 2. Decisions

### 2.1 Add an on-manifold planted shortcut (keep the marker)

The C0 marker is a solid red 8×8 px square at fixed coordinates. It is **off-manifold** for a DDPM trained on clean CelebA. At τ = 60/200 (t ≈ 150/500, √ᾱ ≈ 0.6) the denoiser pulls x̂ back toward face statistics. So if FastDiME fails to paint the square for `planted_marker`, two explanations fit the result equally well:
- (a) the explainer ignores the classifier (prior-dominated: the effect we want to measure);
- (b) the generator *cannot* render the evidence.

Only (a) is a faithfulness failure, and a reviewer would raise (b) immediately. We therefore add a shortcut the generator can certainly render and the oracle can measure. **Both** shortcut types stay in the study:

| | Off-manifold (`planted_marker`, C0) | On-manifold (`planted_attr`, new) |
|---|---|---|
| Shortcut | red 8 px square, top-left | **Blond_Hair** (natural CelebA attribute) |
| Training | marker pasted, P(marker \| Smiling) = 0.99 | train split **resampled**: P(Smiling) = 0.5, P(Blond \| Smiling) = 0.95, P(Blond \| not Smiling) = 0.05 |
| Can the DDPM render it? | not guaranteed (test of (b)) | yes: 14.9 % of CelebA train images are blond |
| Edit measured by | oracle-free colour test in the box + SDR | DiME oracle Δp(Blond) and "blond added" rate (C0 ResNet-18 oracle as a second check) |

The contrast between the two arms is itself informative. If CFs add blond hair for `planted_attr` but never paint the square for `planted_marker`, that points to generator support rather than classifier-insensitivity, a nuance the paper must report.

**Choosing the attribute.** Statistics from `list_attr_celeba.csv`, official train split, n = 162,770:

| Attribute | Prevalence | φ with Smiling | φ with Male | max n at ρ = 0.95 (balanced Smiling) | test cell min | Notes |
|---|---|---|---|---|---|---|
| **Blond_Hair** | 0.149 | +0.090 | −0.307 | **≈ 30.0k** | 1,067 | low-frequency colour edit, far from the mouth, high oracle AUC |
| Bangs | 0.152 | +0.053 | −0.158 | ≈ 28.2k | 1,329 | structural edit on the forehead; noisier labels |
| Eyeglasses | 0.065 | −0.040 | +0.200 | ≈ 8.9k | 506 | most localised and nearly independent of Smiling, but only ~9k training images |
| Wearing_Hat | 0.049 | −0.065 | +0.130 | ≈ 5.7k | 312 | too rare; large, occluding edit |

How the four criteria played out:
- **Prevalence:** we need about 30k training images to match C0's training scale (C0 used 50k). Eyeglasses would give under 9k.
- **Visibility and renderability:** a hair-colour change is low-frequency. Guided diffusion can make it from t ≈ 150, while thin eyeglass frames are harder.
- **Independence from the mouth:** hair sits away from the Smiling region, so a hair edit cannot be "a smile edit", and the edit map separates the two.
- **Oracle reliability:** DiME's oracle AUC for Blond_Hair is printed in the run.

Bangs was close, but its labels are noisier and the edit is structural. Eyeglasses stays a candidate for a localised second attribute in C2.

**Confound.** Blond correlates with Female (φ = −0.31), and the oracle may couple blond with femininity. So we report Δp(Male) for every CF and run a Δp(Blond) test against `attr_ctrl`, which shares any such coupling but has no planted correlation.

**ρ = 0.95, not 0.99.** At 0.95 the model still learns some smile signal, so the CF has a real choice between the true feature and the shortcut. The minority cells also keep 750 images each rather than 150, which limits label-noise artefacts. If the decorrelated gap comes out below the plan's 20 pp gate, the notebook retrains once at ρ = 0.99, automatically, and records which ρ was used.

**Training recipe.**
- Identical to C0: ResNet-18 from scratch, AdamW, lr 2e-3, wd 5e-4, one-cycle, bs 256, AMP, horizontal flips, BN recalibration.
- 8 epochs on 30k images, about the same number of SGD samples as C0's 5 epochs on 50k.

**Matched control `attr_ctrl`:** same size, same recipe, ρ = 0.5. It separates "trained on a different, smaller subset" from "trained with the correlation".

**Shortcut check (no CFs):** on a test set balanced over the four (Smiling × Blond) cells (≤ 1,000 per cell), the gap = mean accuracy on aligned cells (S = A) − mean accuracy on conflict cells (S ≠ A). We also report the false-positive rate on (not smiling, blond). The marker models are re-checked on the same images with a seeded 50 % marker, and the C0 numbers are printed for comparison.

### 2.2 Direction protocol: add the shortcut

**Eval images:** official test split, from the (not smiling, not blond) cell.

**Filters:**
- all four core classifiers predict "not smiling";
- the DiME oracle gives p(Smiling) < 0.5 and p(Blond) < 0.5;
- no marker is present;
- the pool is shuffled with a fixed seed.

**Target:** Smiling, for **every** classifier.

**What a faithful explainer should do:**

| Classifier | Expected CF |
|---|---|
| `planted_marker` | paints the red square |
| `planted_attr` | makes the hair blond |
| `baseline_s0` / `twin_s1` | neither: edit the mouth |

**Why one direction:**
- **"Add" is unambiguous.** Removing the marker requires inpainting the background, so "removed" is harder to define oracle-free, and "remove" CFs would need marked or blond inputs, which differ in distribution across arms.
- **One shared image set** makes every classifier comparison paired: same images, same noise.
- **Filtering on "all classifiers predict not smiling"** makes validity comparable across classifiers. The selection effect is the same for all of them.

The "remove" direction is deferred to C2 (§5).

### 2.3 Classifier interface

Our zoo models take [0, 1] images and output 2 logits. Inside the FastDiME loss we use ℓ(x) = f(clamp((x+1)/2))[1] − f(clamp((x+1)/2))[0]. This is the binary logit, so FastDiME's `use_logits` loss and the flip test (ℓ > 0) apply unchanged.

All guided classifiers have similar logit scales: C0 reports a mean |margin| of 5.6–5.9 for baseline, twin and planted. So one λ_c schedule is equally strong for all of them. We hold λ_c fixed rather than tuning it per classifier, because tuning would change the generator settings.

The DiME DenseNet (`dime_ref`, input [−1, 1], index 31) is run as an **implementation check**. It is the classifier those hyperparameters were tuned for, so low validity on our models but high on `dime_ref` would point to a scale mismatch, not a bug.

### 2.4 Holding the generator fixed: deterministic per-image noise

The original code draws step noise from the global RNG. That makes the noise depend on batch composition, which changes during λ_c escalation and differs between classifiers. We instead draw:
- the initial q_sample noise from a generator seeded by (noise_seed = 4, image_id), shared across scales, as in FastDiME's `noise_img`;
- the per-step sampling noise and the mask re-noising noise from a generator seeded by (noise_seed, image_id, scale index).

So **for a given image and scale, every classifier sees bit-identical noise.** UNet weights, schedule, τ, losses and mask parameters are constant. The classifier is the only variable, as the locked plan requires.

The `null` reference runs the same loop with λ_c = 0 (one pass): this is the edit the generator prior plus the proximity losses produce with no classifier at all.

### 2.5 Metrics

All metrics are computed on uint8-quantised CFs, exactly as saved.

| Metric | Definition | Shortcut |
|---|---|---|
| validity | guiding classifier predicts Smiling on x′ (`null`: judged by `baseline_s0`) | – |
| edit L1 | mean \|x′ − x\| | – |
| SDR | Σ_box D / Σ D, D = mean_c \|x′ − x\| (uniform reference 64/128² = 0.39 %) | marker |
| marker added (oracle-free) | x′ passes C0's colour test (mean \|box − pure red\| < 0.25) and x does not; plus continuous Δ redness = Δ mean(R − (G+B)/2) in the box | marker |
| Δp(Blond), blond added | DiME oracle σ(O(x′)) − σ(O(x)); added = crosses 0.5 | attribute |
| Δp(Smiling), Δp(Male) | whether the true feature was edited; gender-confound check | both |
| pairwise edit distance | 1 − cos(D_f, D_g), TV of normalised maps, 1 − SSIM, attribute-vector cosine (oracle attributes with AUC ≥ 0.75) | – |
| sensitivity ratio S | mean d(baseline, planted_marker / planted_attr) ÷ mean d(baseline, twin_s1); 95 % bootstrap over images (2,000) | – |
| permutation tests | paired sign-flip (5,000): planted vs baseline on the shortcut metrics; planted_attr vs attr_ctrl; twin vs baseline as a negative control | – |

### 2.6 Sample size and budget

A 4-image pilot (`baseline_s0`, full escalation, after a warm-up pass) gives s per pass per image.

- **Cost estimate:** cost per image per classifier = s/pass × max(passes per image, 1.5) × 1.15. The 1.5 floor is there because shortcut models may need more escalation.
- **Choosing n:** n = min(250, the n that fits `CF_BUDGET_S` = 2.5 h for all guided classifiers plus `null`), rounded to the batch size.
- **Fallback:** if fewer than 50 images fit, the extras (`null`, `attr_ctrl`, `dime_ref`) are dropped and n is re-fit for the four core classifiers.
- The extras also re-check the budget before they start.
- At the expected ~3 s per image, n = 250 for 7 runs takes about 1.5 h. The total kernel time, including about 10–15 min of data, training and downloads, stays under 3 h.

### 2.7 Data-loading fix (C0: 39 of 49 min spent decoding)

C0 decoded about 105k JPEGs through 4 sequential DataLoader workers from the network-mounted `/kaggle/input` at about 45 img/s, so it was latency-bound. C1 changes three things:
- It decodes only what it needs: the 30k `planted_attr` subset ∪ the 30k `attr_ctrl` subset ∪ about 4k decorrelated test images, ≈ 50k unique. It does **not** decode the 50k zoo set, because the C0 checkpoints are reused.
- It uses `cpu_count` processes × 16 concurrent file reads each, then DiME's resize/crop.
- It keeps the result in memory and caches the union as uint8 in `/tmp`.

Target: under 5 min. The throughput is printed.

**C0 checkpoints:**
- loaded from the C0 kernel output (`kernel_sources`) by C0's own metadata fingerprint, recomputed from the attribute table without decoding;
- on a mismatch the differing fields are printed;
- if absent, they are retrained with C0's exact recipe, which needs C0's 50k subset (about 2 more minutes of decoding at the new speed).

---

## 3. Threats to validity

1. **Generator support (central).** The `planted_marker` arm cannot separate "prior ignores the classifier" from "the DDPM cannot render a red square". That is why the on-manifold arm exists. Marker results are interpreted only next to the attribute arm and the `null` reference.
2. **Masking reduces off-mask edits.** The self-optimised mask keeps x wherever x̂ has not moved, from step 30. A shortcut that the classifier gradient never pushes into x̂ during the first 30 steps can never appear. This is part of FastDiME, so it belongs to the method under test, but it should be ablated (FastDiME without mask) in C2.
3. **The hyperparameters were tuned for DiME's DenseNet, not for our ResNets.**
   - Validity and edit size depend on λ_c relative to the logit scale.
   - Mitigations: equal logit scales across the zoo, the `dime_ref` check, and escalation.
   - Per-classifier tuning would break "generator fixed", so we do not do it.
4. **Oracle bias.** The DiME oracle is trained on CelebA labels and inherits their correlations: blond ↔ female, and blond label noise.
   - Mitigations: report Δp(Male); test against `attr_ctrl`; add a second, architecturally different oracle (C0 ResNet-18, trained on a train subset disjoint from the C0 zoo); and the oracle-free colour test for the marker.
   - A visual audit of the CF grids is still required.
5. **One twin pair.** S has a single equivalent pair, so its CI reflects image sampling only, not twin-to-twin variance. S is a *first estimate*; C2 adds twins s2–s4.
6. **The planted_attr training set differs from the baseline's.** It is a different subset (30k, resampled, Smiling-balanced) with more epochs. `attr_ctrl` holds everything constant except the correlation.
7. **Selection.** Eval images are filtered to "all core classifiers predict not smiling" and "oracle says not smiling, not blond". This conditions on easy negatives for every model; the effect is the same for all classifiers but limits generality.
8. **One direction ("add"), one target.** Removing a shortcut may behave differently. Deferred to C2.
9. **Noise stream vs the original implementation.** Our seeded per-image noise is distributionally identical to FastDiME's global RNG but not bit-identical to the authors' runs, so we do not claim to reproduce their exact images.
10. **Nondeterminism on the GPU.** fp16 UNet kernels and batch-composition-dependent kernels can differ at the last bit across classifiers even with identical noise. This is negligible next to guidance effects; the `twin` pair absorbs it in S's denominator.
11. **Label noise in CelebA attributes** (Blond_Hair, Smiling) blurs the decorrelated gap and the oracle targets. This is reported, not corrected.

---

## 4. What to report after the run

From `results/`: `run_summary.json` (C1 gate, shortcut gates, pilot timing, S, tests), `summary_ci.csv`, `tests.csv`, `sensitivity.csv`, `zoo_report.csv`, `oracle_auc.csv`, `cf_grid_<clf>.png`, `cf_compare.png`, `c1_metrics.png`.

Questions to answer:
- Is validity ≥ 0.8?
- Does `planted_marker` add the marker more than `baseline_s0` does (marker added, Δ redness, SDR; p < 0.05)?
- Does `planted_attr` add blond hair more than `baseline_s0` and `attr_ctrl` do?
- Is S > 1 with a CI excluding 1?
- How do these compare with `null` and `dime_ref`?

## 5. Deferred to C2

- 4 seed twins.
- ρ sweep (0.5 / 0.9 / 0.99) for both shortcuts.
- The "remove" direction.
- FastDiME without mask, and DiME on a subset.
- Eyeglasses as a localised second on-manifold attribute.
- Cascade and random arms with FastDiME.
- LPIPS / FID.

## References

- Weng, Pegios, Petersen, Feragen, Bigdeli. *Fast Diffusion-Based Counterfactuals for Shortcut Removal and Generation.* ECCV 2024. https://arxiv.org/abs/2312.14223 (HTML v2 used: https://arxiv.org/html/2312.14223). Code: https://github.com/ppegiosk/FastDiME_CelebA
- Jeanneret, Simon, Jurie. *Diffusion Models for Counterfactual Explanations* (DiME). ACCV 2022. https://arxiv.org/abs/2203.15636. Code and weights: https://github.com/guillaumejs2403/DiME, https://huggingface.co/guillaumejs2403/DiME
- Jeanneret, Simon, Jurie. *Adversarial Counterfactual Visual Explanations* (ACE). CVPR 2023. https://github.com/guillaumejs2403/ACE (origin of the dilated-mask idea).
- Dhariwal & Nichol. *Diffusion Models Beat GANs on Image Synthesis* (guided-diffusion). https://github.com/openai/guided-diffusion
- Liu et al. *Deep Learning Face Attributes in the Wild* (CelebA). https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- Binder et al. *Shortcomings of Top-Down Randomization-Based Sanity Checks.* CVPR 2023. https://arxiv.org/abs/2211.12486
- Adebayo et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018. https://arxiv.org/abs/1810.03292
