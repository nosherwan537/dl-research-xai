# C3 design: ACE and DiME on the same generator, with oracle attribute vectors

Status: **ACTIVE** (2026-12-09). Written before the C2 results as a draft for team review; the pause was lifted on 2026-12-09. §9 lists what changed after C2. Notebook: `notebooks/kaggle/c3_ace_dime/`.
Notebook: `notebooks/kaggle/c3_ace_dime/` (kernel `nosherwantahir/gapc-c3-ace-dime`).
Parent plan: `research/05-project-plan.md` (H1: does classifier sensitivity differ between VCE methods?). Builds on C1 (`research/milestones/c1/`) and C2 (`research/milestones/c2/`).

**In plain words.** C1 and C2 tested one method, FastDiME. C3 adds two more methods that use the **same diffusion model**, the DiME CelebA DDPM at 128 px, but use the classifier in very different ways:

- **DiME** guides every denoising step with the classifier's gradient. The gradient is taken on a fully denoised preview of the image.
- **ACE** first runs an adversarial attack *through* a few denoising steps, then cleans the result with the diffusion model and pastes back the original image outside the changed region.

Each method is run on the same classifiers, images and noise as FastDiME, and we measure the same thing: does the edit change when the classifier changes, and only then? Because all three methods share one DDPM and one image set, any difference in sensitivity comes from **how the method uses the classifier**, not from the generator.

**C3 gate** (written to `run_summary.json → c3_gate`):

| | Criterion | How it is checked |
|---|---|---|
| (i) | Both methods produce counterfactuals for ≥ 4 seed twins and for the planted arms | `tasks.csv`; for each method: ≥ 4 twins done, plus `planted_marker` and at least one planted Blond model |
| (ii) | Placebo: the equivalence control behaves | for each method, every leave-one-twin-out placebo S (primary distance) lies in [0.8, 1.25]; the cross-GPU re-run of a twin has δ distance ≤ 10 % of the twins' mean |
| (iii) | S with finite 95 % CIs for every different-pair family, for each method, on the pixel **and** the attribute distance | `sensitivity.csv` |
| (iv) | The H1 comparison runs: S per method (FastDiME from C2, ACE, DiME) on the common images, with paired CIs for the differences | `h1_methods.csv` |

---

## 1. ACE, from the code

Source: **ACE** @ `6684b93ef2d2d6a594fdbac87db25e3f640340e7` (https://github.com/guillaumejs2403/ACE, MIT). Files: `main.py::filter_fn`, `core/attacks_and_models.py::{JointClassifierDDPM, Attack, PGD}`, `core/utils.py::generate_mask`, `scripts/celeba-attack.sh`. ACE uses DiME's CelebA DDPM (README: "Classifier and diffusion model: huggingface guillaumejs2403/DiME"), which is the generator we already load.

For each image x ∈ [0, 1] and target y = 1:

1. **Pre-explanation (the attack).** PGD on x_adv, starting at x_adv = x, for 50 iterations:
   - Forward pass of the *joint* model:
     - noise x_adv to respaced step 4, so t ≈ 40/500 on the original chain;
     - run 5 stochastic DDPM denoising steps with `clip_denoised=True`, using fresh noise at every iteration;
     - classify the result.
   - Loss: `BCEWithLogitsLoss` (mean over the batch) on the target + λ_1 Σ|x − x_adv|, with λ_1 = 0.001.
   - Update: x_adv ← x_adv − (1/255) · sign(∇), then project onto [0, 1]. ε = 255/255, so the attack is unbounded.
   - The gradient flows *through* the five UNet calls. This is what makes ACE's attack "semantic": it only finds perturbations that survive denoising.
2. **Mask.** M = Σ_c |x − x_adv|, normalised by its max and dilated with a 15 × 15 max-pool. Pixels with M < 0.15 are "unchanged".
3. **Filter (the explanation).**
   - Noise x_adv to the same step.
   - Run 5 stochastic DDPM steps. At each step, the unchanged pixels are replaced with `q_sample(x, t)` (RePaint-style inpainting).
   - At the end, paste x back outside the mask.

**CelebA settings** (`scripts/celeba-attack.sh`):

| Setting | Value |
|---|---|
| Respacing | 50 |
| Time fraction | 0.1 (5 steps) |
| Attack | PGD, 50 iterations, step 1/255, ε 255 |
| `dist_l1` | 0.001 |
| Joint gradient | yes, not checkpointed |
| Stochastic | yes |
| Inpaint threshold | 0.15 |
| Dilation | 15 (default) |
| Batch | 3 |

**Faithful re-implementation, with three deliberate changes.**

1. **Common random numbers.** Every noise draw is seeded per image:
   - the attack noise at PGD iteration i is seeded by (seed, image, "ace", i);
   - the filter noise by (seed, image, "ace", "filter").

   The official code draws from the global RNG. This changes nothing in distribution, but it makes the noise identical across classifiers, which is the whole point of the generator-fixed protocol.
2. **Batch-independent loss weight.** The official BCE is averaged over a batch of 3, so each image's classifier gradient is weighted 1/3 against the L1 term. We weight each image's BCE by exactly 1/3, whatever our batch size, so every image sees the official trade-off.
3. **Same classifier interface as C1/C2.** The binary logit is ℓ = f(x)[1] − f(x)[0]. ACE's DenseNet outputs a single logit; the two are equivalent for a sigmoid/BCE loss.

**Cost.** Each PGD iteration costs 5 UNet forwards plus 5 backwards, so 50 iterations is roughly 750 forward-equivalents, against 60 for a FastDiME pass. We expect about 15–25 s per image on a T4. The 4-image pilot measures it.

## 2. DiME, from the code

Source: **DiME** @ `3267bbfb383dc8cfe6760d77b61d9d154b03c46b` (https://github.com/guillaumejs2403/DiME, MIT): `core/sample_utils.py::{get_DiME_iterative_sampling, clean_class_cond_fn, dist_cond_fn}`, `main.py`, `README.md` (CelebA command).

It uses the same chain as FastDiME: z = q_sample(x, τ = 60 of 200 respaced steps), then for i = τ−1 … 0:

- **x̂ is not the one-step estimate.** It is a **full unguided reverse run** from the current z_t down to 0. That run is stochastic (`use_sampling_on_x_t=True`) and has no gradient. This is what FastDiME approximates with `pred_xstart`, and it is why DiME needs about 1,800 UNet calls per explanation (DiME §5).
- **Gradients:**
  - class term: ∇_x̂ λ_c(−ℓ) / √ᾱ_t, with `use_logits=True`;
  - perceptual term: ∇_x̂ λ_p L_VGG(x̂, x) / √ᾱ_t;
  - L1 term: ∇_z λ_1‖z − x‖₁ on the noisy z, with no division.

  Note that **DiME divides by √ᾱ_t** and FastDiME does not.
- **Update:** mean ← mean − σ² g, then z ← mean + σ ε.
- **No mask.** DiME has no self-optimised mask.
- **λ_c escalation** 8 → 10 → 15 from the same noisy start, as FastDiME.

**CelebA settings** (DiME README): respacing 200, τ = 60, λ_c (8, 10, 15), λ_1 0.05, λ_p 30 (VGG layer 18), `use_logits=True`, stochastic x̂, seed 4.

**Changes:**

1. **Common random numbers**, seeded per (image, stream, outer step, inner step).
2. **One noise stream for all λ_c retries.** C1/C2 gave each λ_c index its own stream k for FastDiME, so the null had to be run three times (`null_k0..2`). A DiME null pass costs as much as a guided one, so C3 uses the **same stream for every retry**. Escalation then changes only λ_c, and a single `dime:null` is the common-random-numbers match for every image. Both choices are valid common-random-numbers designs. This one is strictly tighter (the retries differ in one thing only) and cuts DiME's null cost by up to 3×.

**Cost.** FastDiME Table 3 measured DiME at about 44 s per image (RTX 5000, Turing) against FastDiME's 2.7 s. With escalation, expect **about 50–70 s per image per classifier** on a T4. DiME therefore runs on a **prefix subset** of the eval set (plan §9: "DiME on a 100-image subset"). Its size is set by the pilot (§6).

## 3. What "classifier-attributable edit" means for each method (decision a)

The C2 primary metric is δ_f = x′_f − x′_null under common random numbers, where the null run removes the generator's own reconstruction drift. C3 needs a null for each method:

| Method | Null run | Why |
|---|---|---|
| FastDiME (C2) | λ_c = 0 on the same stream k_f (`null_k0..2`) | as C2 |
| DiME | λ_c = 0, full DiME machinery (x̂ estimation, L1 + VGG), same single stream | identical construction to FastDiME |
| ACE | **matched-mask filter null** N_f = Filter(x; mask M_f; same filter noise): the filter run on the *unattacked* image, with the classifier's own mask | see below |

**ACE's null, in detail.**

- With λ_c = 0, ACE's attack has no signal, so x_adv = x and the mask is empty. Literal ACE then returns x itself, and δ = x′ − x is just the raw diff.
- Inside the mask, though, ACE's output still carries the DDPM's reconstruction drift. ACE's paper says this explicitly: the filter "may change the hairstyle while targeting the smile attribute".
- N_f runs the identical 5-step filter with the identical mask and noise, but on x instead of x_adv. So δ_f = Filter_M(x_adv) − Filter_M(x) is exactly the effect of the classifier-driven perturbation after filtering, with the generator's drift in the same region cancelled.
- The mask itself is caused by the classifier. Its *effect on drift* is removed, but its *location* still shows in δ_f, because δ_f is zero outside M.
- Cost: 5 UNet calls per image, under 1 % of the attack.

**Secondary nulls:**
- **raw** diff (x′ − x, as C1);
- `ace:null_filter`, the unmasked filter of x (an SDEdit reconstruction at t ≈ 40/500). This is the "generator only" reference, used in the raw-space families as in C1/C2.

ACE also stores the **pre-explanation** x_adv. Its maps give a third view, `pe_cosine`: how classifier-specific the attack is *before* the diffusion filter touches it.

## 4. Oracle attribute vectors (decision b)

- **Pixel maps are not comparable across methods.** ACE's edits are sparse and masked, DiME's are global and smooth, and FastDiME's are masked late. S is a ratio *within* a method, so it is scale-free. Still, a semantic distance makes the cross-method comparison more meaningful.
- **Attribute-change vector:** a_f(x) = σ(O(x′_f)) − σ(O(x′_null)), restricted to the attributes where DiME's 40-attribute oracle has AUC ≥ 0.75 on our decorrelated test set (C2 rule). The **attribute distance** is d_attr(f, g) = 1 − cos(a_f, a_g). S is computed on it exactly as on pixels. This is plan §4's "attribute S".
- **New in C3: attribute profiles.** For each method and classifier, the mean a_f over images, reported for every kept attribute. This shows *which* attributes a method changes for each classifier. It is the direct test of whether, say, the Blond-planted model's explanations add blond hair under ACE but not under FastDiME.
- **Second oracle.** If C0's `oracle_attr40.pt` is present, every attribute metric is repeated with it, as a robustness check against the Blond ↔ Female correlation of the DiME oracle.

## 5. Classifier arms (decision c)

All models come from the C0, C1 and C2 kernels by fingerprint. No training is needed unless a checkpoint is missing; the C2 code path then trains it, as a fallback.

| Tier | ACE (prefix n_ace, target 150) | DiME (prefix n_dime, target 50) |
|---|---|---|
| 1 | `null_filter`; twins `baseline_s0`, `twin_s1`, `twin_s2`, `twin_s3`; `planted_marker`; `planted_attr_hi` (§9); `attr_ctrl_hi`; `marker_det`; `blond_clf`; `rep` (`baseline_s0` re-run on the other GPU, subset) | `null`; `baseline_s0`, `twin_s1`, `twin_s2`, `twin_s3`; `planted_marker`; `planted_attr_hi`; `marker_det`; `blond_clf` |
| 2 | `twin_s4`, `planted_attr` (ρ 0.95), `attr_ctrl`, the other ρ, `random`, `random_scaled` | `twin_s4`, `attr_ctrl_hi`, `random`, `random_scaled` |
| 3 | cascade 1–6 (ACE subset) | – |

All arms run on prefixes of C1's 250-image eval set (C1 order), so every comparison is paired across classifiers **and across methods**.

`random_scaled` uses the same gradient-norm factor as C2. Note that ACE only uses the **sign** of the gradient (PGD), so its pre-explanation is invariant to the logit scale. The scale still matters through the L1 term's relative weight. This is a useful built-in Binder control: for ACE, `random` and `random_scaled` should differ much less than for FastDiME or DiME.

## 6. Budget and scheduler

- **Reused from C2:** the multi-GPU worker scheduler (one generator per T4; `UNet` shared by the ACE and DiME samplers, each with its own `SpacedDiffusion`), the budget logic, the per-arm checkpointing to `results/cf/<method>__<arm>.pt`, and `tasks.csv`.
- **Pilot:** 2 images per method (one warm-up), to get s/img per method.
- **Sizing:**
  - n_ace and n_dime are chosen so that tier 1 fits in 60 % of the CF window, with DiME's share of tier-1 GPU time ≤ 45 %;
  - minimum sizes are n_ace = 60 and n_dime = 30;
  - tiers 2–3 then fill the rest, shrinking before they are skipped.
- **Expected:** at about 20 s (ACE) and 60 s (DiME) per image-classifier on 2× T4, tier 1 at n_ace = 150 and n_dime = 50 is about 11 × 150 × 20 + 9 × 50 × 60 × 1.3 s ≈ 12.4 GPU-h. That is about 6.2 h of wall time on 2 GPUs, so it is **likely trimmed by the pilot** (to about 120 / 40). The cap is 8 h, with 30 min reserved for metrics.
- **Quota:** C2 used about 5.5 h. This week's remaining quota (about 15 h) covers one C3 run.

## 7. Statistics (decision d)

For each method separately:
- everything C2 computes: S families with all twins as anchors, a paired bootstrap (2,000), sign-flip permutation tests with Holm, placebo S per held-out twin, the leave-one-seed-out range, and H2 shortcut tests against the twin mean and against matched controls;
- on δ (primary) and raw diffs, and on the pixel cosine (primary) and the attribute cosine (co-primary for H1).

**Across methods (H1):**
- Use the common image prefix, n_common = n_dime for comparisons involving DiME and n_ace otherwise. FastDiME CFs are loaded from the C2 kernel's `results/cf/*.pt`, so it costs no GPU.
- For each family X and each method pair (A, B), Δ log S = log S_A(X) − log S_B(X), with a **paired bootstrap over images**: the same resampled images for both methods.
- Holm correction across method pairs × the pre-specified primary families: `planted_marker`, `planted_attr_hi`, `random`, `marker_det`, `blond_clf`.
- H1, as stated in the plan, compares prior-heavy against gradient-heavy methods, so it is fully testable only in C4 (LDCE/TIME). C3 establishes the gradient-heavy end and tests whether the three gradient-based methods differ among themselves.

## 8. Threats to validity

1. **One DDPM, at 128 px.** This is the design (generator fixed). Cross-resolution comparisons come in C4.
2. **ACE's null depends on the classifier's own mask.** This is reported as such. Raw-diff S is the mask-free alternative.
3. **The DiME subset is small (about 40–50 images).** Its CIs will be wide, and they are reported honestly. C5 can extend it.
4. **ACE uses sign gradients**, so it is invariant to the logit scale. This is a property of the method, not a bug: it changes how the Binder randomisation arm should be read for ACE.
5. **Single shared noise stream for DiME's retries vs. per-scale streams for FastDiME.** Both are common-random-numbers designs. Each method's S is relative to its own twins, so the S ratio is unaffected.
6. **ACE's PGD is unbounded (ε = 1) by design.** The L1 term and the 50 × 1/255 step budget bound it in practice: the maximum change per pixel is 50/255.

## 9. Adjustments after the C2 results

C2 passed its gate (4/4) on 2026-12-09. These changes follow from what it found; everything else above stands.

1. **`planted_attr_hi` is C2's `planted_attr_r1.0`** (Blond ρ = 1.0, nested subset), with `attr_ctrl_hi` as its matched ρ = 0.5 control. It is the strongest on-manifold shortcut and the one C2 detected most clearly.
2. **Renderability is read per method, from creation first.** C2 showed that FastDiME's marker *survives* τ = 60 pure denoising yet is never *created*. So the verdict for each method uses the creation rate on `marker_det` / `blond_clf` (vs the matched null), with survival as the second half:
   - ACE gets cheap keep tests of its own: the unmasked filter on marked inputs (`ace:recon_marker`) and on blond inputs (`ace:recon_blond`);
   - DiME shares FastDiME's chain (τ = 60 of 200), so its survival numbers are C2's `recon_*_pure_t60`; no DiME keep tests are re-run.
3. **ACE's pre-explanation is scored too** (validity, marker created, Δp(Blond)). The PGD output is pixel space, so it shows whether the classifier *asks* for the marker even if the filter later removes it.
4. **C2 inputs come from the private dataset `nosherwantahir/gapc-c2-run1`** (checkpoints + FastDiME CFs). An errored kernel cannot be a kernel source.
5. **Memory hygiene and a METRICS_ONLY mode from the start.** The generators are freed before the metrics, and `METRICS_ONLY=1` (build with `--metrics-only`) recomputes every metric from an attached C3 output without generating anything. This is C2's run1 lesson.
6. **Tiers.** FastDiME never flipped the randomised classifiers, so `random` and `random_scaled` are tier 2 for both methods and the cascade is tier 3, ACE only.
7. **The pilot sizes n.** It times one ACE explanation and one DiME pass per image, then shrinks n_ace (150 → ≥ 60) and n_dime (50 → ≥ 24), DiME first while its share of tier-1 time is above 45 %, until tier 1 fits in 60 % of the window.
8. **Gate (ii)'s cross-GPU re-run is ACE only** (`ace:rep` = `baseline_s0` on the other GPU, first 30 images). DiME is too expensive to re-run; its determinism rests on the placebo S and on sharing z_τ with FastDiME.
9. **DiME's λ_c retries share one noise stream** (unlike FastDiME's per-λ streams), so one `dime:null` matches every guided image whatever λ_c it ended on.
10. **ACE's BCE weight is fixed at 1/3 per image** (the official mean over a batch of 3), and the batch adapts to memory (4, halved on OOM). Results do not depend on the batch.

## References

- Jeanneret, Simon, Jurie. *Adversarial Counterfactual Visual Explanations* (ACE). CVPR 2023. https://arxiv.org/abs/2303.09962 (code: https://github.com/guillaumejs2403/ACE @ `6684b93`)
- Jeanneret, Simon, Jurie. *Diffusion Models for Counterfactual Explanations* (DiME). ACCV 2022. https://arxiv.org/abs/2203.15636 (code: https://github.com/guillaumejs2403/DiME @ `3267bbf`)
- Weng et al. *Fast Diffusion-Based Counterfactuals for Shortcut Removal and Generation* (FastDiME). ECCV 2024. https://arxiv.org/abs/2312.14223
- Lugmayr et al. *RePaint: Inpainting using Denoising Diffusion Probabilistic Models*. CVPR 2022. https://arxiv.org/abs/2201.09865
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks* (PGD). ICLR 2018. https://arxiv.org/abs/1706.06083
- Glasserman & Yao. *Some Guidelines and Guarantees for Common Random Numbers*. Management Science 38(6), 1992.
- Binder et al. *Shortcomings of Top-Down Randomization-Based Sanity Checks*. CVPR 2023. https://arxiv.org/abs/2211.12486
- All C2 statistics references apply (Efron & Tibshirani 1993; Holm 1979; Lakens 2013).
