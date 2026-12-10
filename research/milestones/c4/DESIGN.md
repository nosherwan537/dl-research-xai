# C4 design: LDCE and TIME on a 256 px CelebA-HQ zoo

Status: **ACTIVE** (2026-12-09). Notebook: `notebooks/kaggle/c4_ldce_time/` (kernel `nosherwantahir/gapc-c4-ldce-time`, to be created).
Parent plan: `research/05-project-plan.md` (H1: does classifier sensitivity differ between VCE methods?, §6 method table). Builds on C2 (zoo design, statistics) and C3 (`research/milestones/c3/RESULTS.md`: report S with its floor, plus a control-normalised ratio).

**In plain words.** C1–C3 tested three methods that share one small face-only diffusion model at 128 px. C4 adds the two methods that lean hardest on a **large pretrained text-to-image model** (Stable Diffusion family):

- **LDCE** is white-box. It guides latent diffusion with the classifier's gradient, but keeps only the parts of that gradient that *agree* with what the diffusion model itself thinks "a smiling person" looks like ("consensus guidance").
- **TIME** is black-box. It never takes a classifier gradient. It learns text tokens for "what this classifier calls smiling / not smiling" from the classifier's predictions on training images, then edits each image with those tokens.

Both run at 256 px, so they need their own classifier zoo, trained on CelebA-HQ with the same recipe and the same arms as C2's. The question is the same as before: does the explanation change when the classifier changes, and only then? The new twist is that these methods give the generator's prior a much larger say, which is the setting where a "classifier-swap" sanity check should bite hardest.

**C4 gate** (written to `run_summary.json → c4_gate`):

| | Criterion | How it is checked |
|---|---|---|
| (i) | The 256 px zoo behaves | ≥ 4 seed twins with clean test accuracy ≥ 0.85 and pairwise agreement ≥ 0.93; `planted_marker` paste/erase flip rate ≥ 0.5; `planted_attr_r1.0` decorrelated gap ≥ 0.15 (`zoo_report.csv`) |
| (ii) | Both methods produce counterfactuals for ≥ 3 seed twins (LDCE ≥ 4) and for `planted_attr_r1.0`, `attr_ctrl_hi` and `planted_marker` | `tasks.csv` |
| (iii) | Placebo: every leave-one-twin-out placebo S (primary distance) lies in [0.8, 1.25] for each method; the cross-GPU re-run of a twin (LDCE) has δ distance ≤ 10 % of the twins' mean | `sensitivity.csv`, `reproducibility.csv` |
| (iv) | S with finite 95 % CIs for every different-pair family, **and** the control-normalised ratio with a bootstrap CI, for each method | `sensitivity.csv`, `ctrl_norm.csv` |

---

## 1. LDCE, from the code

Source: **LDCE** @ `65195978cf84ac56a492fa4f93bc14e42d304cb3` (https://github.com/lmb-freiburg/ldce, MIT; Farid et al., arXiv 2310.06668). Files: `scripts/ldce.py`, `ldm/models/diffusion/cc_ddim.py::CCMDDIMSampler`, `sampling_helpers.py::{generate_samples, cone_project_chuncked_zero, _renormalize_gradient}`, `configs/ldce/v1_celebAHQ.yaml`. Generator: **miniSD** (`justinpinkney/miniSD`, `miniSD.ckpt`, 4.27 GB, sha256 `4c7a1d6d…7c1b59`), Stable Diffusion v1 fine-tuned at 256 px, loaded with diffusers 0.32.2 (`from_single_file` on the cleaned state dict). The sampler is a line-by-line port of `CCMDDIMSampler`'s projected branch onto the diffusers UNet/VAE/CLIP. It **imports** the official `cone_project_chuncked_zero`, `_renormalize_gradient`, `make_ddim_timesteps`, `make_ddim_sampling_parameters` and `make_beta_schedule` from the pinned clone, so the cone, the renormalisation and the DDIM schedule are the repo's own code. (The repo's PyTorch-Lightning `ldm` stack does not import on current Kaggle images.)

For each image x ∈ [0, 1] (256 px) and target y = 1 (Smiling):

1. **Encode** z₀ = E(x) and noise it to DDIM index t_enc = ⌊strength · S⌋ with S DDIM steps (`stochastic_encode`, seeded noise).
2. **DDIM from t_enc to 0**, η = 0. At each step:
   - one UNet call on [z_t, z_t] with ["", "a photo of a smiling person"] gives ε_uncond and ε_cond. The *implicit classifier* score is ε_cond − ε_uncond;
   - x̂₀ = D((z_t − √(1−ᾱ_t) ε_uncond)/√ᾱ_t), decoded **with gradients through the decoder and the UNet** (`backprop_diffusion=True`);
   - classifier score g_c = −√(1−ᾱ_t) ∇_{z_t} log p(y | x̂₀) (BCE on the binary logit);
   - **consensus (cone) projection**, `zero_binning`, chunk 1: at every latent pixel, g_c is zeroed wherever its 4-channel direction is more than `deg` from the implicit classifier score;
   - g_c and the distance score g_d = −√(1−ᾱ_t) ∇ ‖x̂₀ − x‖₁ are each **renormalised to the norm of the implicit score**, then scaled by λ_c and λ_d;
   - ε = ε_uncond + s · (λ_c ĝ_c − λ_d ĝ_d). The text direction itself is **not** added: it only defines the cone.
3. **Decode** the final latent.

**CelebA-HQ settings** (README "CelebA HQ (Table 6)" command plus `v1_celebAHQ.yaml`):

| Setting | Value |
|---|---|
| DDIM steps S | 500 (official), see §6 for the pilot rule |
| strength | 0.502 → 251 guided steps |
| CFG scale s | 3 |
| λ_c / λ_d | 4.0 / 3.3 |
| cone angle `deg` | 55° |
| guidance | **projected** (see the finding below) |
| distance | L1 on x̂₀ (`lp_custom: 1`) |
| `enforce_same_norms` | yes |
| prompts | "a photo of a smiling person" (target), "" (unconditional) |

**Finding before running anything: the shipped CelebA-HQ config ignores the classifier.** `v1_celebAHQ.yaml` sets `guidance: "free"`, and in that branch `conditional_score` returns plain classifier-free guidance, `ε_uncond + s(ε_cond − ε_uncond)`, before any classifier gradient is computed. The README command overrides λ_c, λ_d and `deg`, which only matter in `projected` mode, but not `guidance`. So LDCE run as shipped is a text-prompt image editor: its output cannot depend on the classifier, and S = 1 exactly by construction. C4 therefore:
- runs LDCE in `projected` mode, which is the method the paper describes (consensus guidance) and the only mode where the README's λ_c / `deg` have any effect;
- adds a cheap arm **`ldce_shipped`** (guidance `free`, everything else as shipped) for `baseline_s0`, `planted_marker` and `blond_clf` on 8 images, to document that the shipped config gives classifier-independent outputs. This is exactly the failure a classifier-swap check exists to catch, and a concrete example for the paper.

**Changes for the experiment (all small):**
1. **Classifier swap.** The STEEX DenseNet is replaced by each zoo classifier through one wrapper (input [0, 1] at 256 px, output the Smiling logit). The binary branch of the sampler is unchanged.
2. **Common random numbers.** The encode noise is drawn per image on the CPU from `_seed_of(image, "ldce")` (the C3 helper), so every classifier and the null see the same z_{t_enc}. With η = 0 there is no other noise.
3. **The 6-second-per-step watchdog** in `decode` (`sys.exit(1)` if a step takes > 6 s) is removed: a T4 is slower than the authors' GPU.
4. **Frozen weights.** The UNet, VAE and classifier have `requires_grad=False`; gradients are taken only with respect to z_t (as in the original).
5. **`pytorch_lightning` shim.** `ldm/models/diffusion/ddpm.py` imports `pytorch_lightning.utilities.distributed.rank_zero_only`, removed in Lightning 2. A `sys.modules` alias to `lightning_utilities`/`rank_zero` is installed before import; no repo file is edited.

**Matched null:** `ldce:null`, the same pipeline with λ_c = 0 (only the distance term guides, from the same z_{t_enc}). Since the text direction only enters through the cone, this is LDCE with the classifier switched off.

**Consensus ablation (tier 3):** `ldce_nocone` (method `ldcenc` in the outputs), `deg` = 180° (nothing is zeroed), for `baseline_s0`, `twin_s1`, `twin_s2`, `planted_attr_r1.0`, `attr_ctrl_hi` and `planted_marker` on the first 16 images. It isolates how much of LDCE's (in)sensitivity the consensus filter causes. Expectation from the geometry: at 55° in a 4-D latent, a random direction passes the cone about 16 % of the time, so a marker edit in the background, where the "smiling" direction is unrelated, is mostly filtered out.

---

## 2. TIME, from the code

Source: **TIME** @ `3ee4f96f021643576af03d7b2ef3c9096e304bfd` (https://github.com/guillaumejs2403/TIME, MIT; Jeanneret et al., WACV 2024). Files: `training.py`, `generate-ce.py`, `core/edict.py::EDICT.{Invert, Denoise}`, `core/utils.py`, `get_predictions.py`.

TIME is black-box. The classifier enters in exactly two places:
1. **Token training (the main channel).** `get_predictions.py` labels every training image with the classifier's prediction. Textual inversion then learns:
   - 3 **context** tokens `|<C*1..3>|` on all training images (`--training_label -1`, init "centered realistic celebrity"). These do not depend on the classifier. The official `add_new_tokens` takes the init embedding from `convert_tokens_to_ids(word)`, so "centered" and "realistic" (not single vocab entries) map to the unknown token and "celebrity", "serious" and "smile" map to their non-`</w>` entries; we keep this quirk and log the ids (`run_summary.json → token_init`);
   - 3 **class-0** tokens `|<AN*1..3>|` on images the classifier calls *not smiling* (init "serious"), and 3 **class-1** tokens `|<AP*1..3>|` on images it calls *smiling* (init "smile"), with base prompt "A |<C*1>| |<C*2>| |<C*3>| photo".
   Only the token embeddings are trained (UNet, VAE and the rest of the text encoder are frozen); loss is the standard ε-MSE.
2. **Early stopping over noise levels.** For each image, EDICT inverts with the source-class prompt and denoises with the target-class prompt (negative prompt = the other class) at noise levels 15, 20, 25 and 35 of 50 steps, guidance scale 4, `p` = 0.93, and keeps the first level at which the classifier flips.

**What this predicts for the sanity check (pre-registered):**
- TIME can only reflect what the classifier does **on clean training faces**. The planted marker never appears in those images, so `planted_marker`'s predictions are nearly the baseline's and its tokens should be nearly the baseline's: **we expect S ≈ 1 for `planted_marker` under TIME**, whatever the classifier relies on. That would be a blind spot of black-box CFs, not a bug in the check.
- The blond shortcut *is* visible on clean faces (`planted_attr_r1.0` calls blond people smiling), so TIME should pick it up through its class tokens. `blond_clf` (tokens learned from "blond" vs "not blond") is the positive control: TIME should add blond hair.

**Reduced recipe (budget), stated as a deviation.** The official token training is 3,000 iterations × batch 64 = 192k samples per token set through SD v1.4 at 512 px. On a T4 that is about 20 GPU-hours per set, and C4 needs 15 sets. C4 runs **TIME-mini**:

| | Official | C4 |
|---|---|---|
| Generator | SD v1.4 at 512 px | **miniSD at 256 px** (the same generator as LDCE) |
| Token training | 3,000 it × 64, lr 1e-4 | **600 it × 8** (4.8k samples), lr 1e-3, same init words, same frozen parts |
| Context tokens | per experiment | trained once, shared by every classifier |
| Generation | EDICT, levels 15/20/25/35 of 50, GS 4, p 0.93, negative guidance both ways | unchanged |

Reasons: (a) budget; (b) putting LDCE and TIME on one generator means their difference isolates **how the classifier is used** (consensus gradient vs learned tokens), the same logic as C3 on the DiME DDPM. The smoke test checks that EDICT inversion on miniSD reconstructs (PSNR ≥ 30 dB) and that `baseline_s0` TIME-mini flips ≥ 50 % of the eval images; if either fails, the fallback is SD v1.4 at 512 px with n halved.

**Token-training learning curve.** Embedding drift from the init words is logged every 100 iterations (the repo's own diagnostic), and the class-1 tokens of `baseline_s0` are trained twice (seeds 0 and 1) to measure token-training noise. That second set is a *token twin*. It is reported apart from the seed twins (`reproducibility.csv`: its δ distance to `baseline_s0` against the seed-twin floor) and stays out of the twin pool, so S and the placebo keep the same meaning as for LDCE.

**Matched null:** `time:null` uses the **untrained** class tokens (the init words "serious" / "smile" with the trained context tokens). Everything classifier-specific in TIME lives in what the class tokens learn, so this is TIME with the classifier switched off.

**Matching across noise levels.** Every arm (and the null) is run at **all four** levels. The reported TIME CF is the official one (first flipping level, else the last), and its δ uses the null **at the same level**. The fixed-level S at 25/50 is reported as a secondary analysis, removing the classifier-dependent level choice.

---

## 3. The 256 px zoo (CelebA-HQ)

**Data:** Kaggle `ipythonx/celebamaskhq` (`CelebA-HQ-img/{0..29999}.jpg`, 1024 px; attributes and the HQ→CelebA mapping ship with it; the C0 join `research/milestones/c0/celebahq_index.csv` gives the official CelebA partition: 24,183 train / 2,993 val / 2,824 test). Images are decoded with PIL `draft` straight to 256 px (fast) and cached as uint8.

**Recipe:** the C2 recipe at 256 px. ResNet-18 from scratch, AdamW 2e-3, one-cycle, AMP, channels-last, BN recalibration, horizontal flip only. 10 epochs on the full train split (≈ 240k samples, close to C0's 250k).

| Arm | Data and labels | Role |
|---|---|---|
| `baseline_s0`, `twin_s1` … `twin_s3` | full train, Smiling | seed twins (6 pairs); `twin_s4` is tier 2 |
| `planted_marker` | full train, Smiling; red 16 × 16 marker at (16:32, 16:32) on smiling images with ρ = 0.99 | off-manifold shortcut (the C2 marker scaled ×2) |
| `planted_attr_r1.0` | nested subset, only (smiling ∧ blond) and (¬smiling ∧ ¬blond); n = 2 × 2,362 = 4,724; 20 epochs | on-manifold shortcut |
| `attr_ctrl_hi` | the same nested subsets at ρ = 0.5, same n and epochs | its matched control |
| `marker_det` | full train, label = marker present (pasted on a random 50 %) | renderability control: can the method add the marker? |
| `blond_clf` | ρ = 0.5 nested subset, label = Blond_Hair | renderability control: can it add blond hair? |
| `random` | fresh init, never trained | supporting only |
| `oracle_hq40` | full train, 40 attributes (multi-label) | attribute vectors for H2; per-attribute test AUC reported |

The marker is drawn at the same relative position and size as in C2. CelebA-HQ has 4.7k training images for the ρ = 1.0 subset (C2's CelebA subset was several times larger), hence 20 epochs. The zoo report (`zoo_report.csv`) gives clean and decorrelated accuracy, twin agreement, paste/erase flip rates and the logit scale, as in C2.

**Eval set:** test-partition images with Smiling = 0, Blond_Hair = 0 and no `baseline_s0` "smiling" prediction, in a seeded order (`eval_set.csv`). Methods use the first n images, so all arms and both methods share images. Survival checks (does the edit keep the marker / blond hair when they are already there?) use the first 16 eval images with the marker pasted, and the first 16 blond, non-smiling test images.

---

## 4. Metrics (unchanged from C3, plus the floor-free ratio)

- **δ = CF − matched null**, per method; S = d(twins, X) / d(twin pairs) with the paired bootstrap, permutation test, Holm, leave-one-twin-out placebo and the twin-pair table, exactly as in C2/C3. Primary distance: cosine on δ maps. Secondary: the oracle attribute distance on Δp (now `oracle_hq40`).
- **Noise floor**: d(twin pairs) is reported next to every S.
- **Control-normalised ratio (now pre-registered):** R_X = S_X / S_ctrl with ctrl = `attr_ctrl_hi`, bootstrapped over images (paired, same resamples for numerator and denominator), for X ∈ {`planted_attr_r1.0`, `planted_marker`, `blond_clf`}. This is the cross-method comparison that does not depend on a method's noise floor, and the primary H1 contrast **across resolutions**, because the 128 px and 256 px zoos are different models.
- **H1 within C4:** log S_LDCE − log S_TIME on common images and common twins, paired bootstrap, Holm over the primary families; plus the difference in log R.
- **H1 across C3/C4:** R per method for all five methods (FastDiME, DiME, ACE at 128 px; LDCE, TIME at 256 px), shown side by side. C4 reports R with bootstrap CIs for LDCE and TIME and plots C3's point estimates next to them; CIs for the C3 methods are recomputed from the C3 outputs in C5. No paired test across zoos.
- **H2:** Δp(Blond) on δ (oracle) for `planted_attr_r1.0` vs twins and vs `attr_ctrl_hi`; box redness for `planted_marker`.
- **Renderability:** creation vs survival for the marker and blond hair, per method (C3 format).
- **Validity:** the fraction of CFs that flip their own classifier, per arm.

---

## 5. Arms and tiers

| Tier | LDCE | TIME |
|---|---|---|
| 1 | null; `baseline_s0`, `twin_s1`, `twin_s2`, `twin_s3`; `planted_attr_r1.0`, `attr_ctrl_hi`, `planted_marker`; `marker_det`, `blond_clf`; rep (`baseline_s0` on the other GPU, 12 images); `ldce_shipped` (8 images) | context tokens; null; `baseline_s0` (+ token twin), `twin_s1`, `twin_s2`; `planted_attr_r1.0`, `attr_ctrl_hi`, `planted_marker`, `blond_clf` |
| 2 | `twin_s4`, `random` | `twin_s3` |
| 3 | `ldce_nocone` (16 images, 6 classifiers) | – |

TIME skips `marker_det` and `random`: on clean training images both predict a single class almost always, so one class-token set would have no training data.

---

## 6. Budget, pilot and scheduler

Reused from C3: the 2-GPU task scheduler with priorities, `_try_cached` per-arm checkpoints (uint8 CFs + metadata, written as each arm finishes), METRICS_ONLY rebuild, and the pilot-driven sizing.

**Estimated T4 cost (to be replaced by the pilot):**

| Step | Estimate |
|---|---|
| Zoo + oracle training | ≈ 0.7 GPU-h (≈ 6 min per full-train model) |
| LDCE, 500 steps (251 guided, two backward passes per step through UNet + decoder) | ≈ 3 min per CF |
| LDCE, 200-step schedule (101 guided steps) | ≈ 1.2 min per CF |
| TIME-mini token set (600 × 8 at 256 px) | ≈ 8 min |
| TIME-mini generation, all four levels | ≈ 30 s per CF |

**Pilot rule (fixed now).** The pilot times 2 images of LDCE at 500 steps and 2 TIME-mini CFs. LDCE uses the official 500-step schedule if tier 1 fits at n = 24 within the budget; otherwise it uses the 200-step schedule at the same strength (same starting noise level, fewer steps), and this is logged. n is then the largest of {48, 36, 24} that fits tier 1 for each method (minimum 24, as C3's DiME). The 8-image `ldce_shipped` arm always uses 500 steps (it is cheap: no backward pass).

**Quota.** About 8.5 GPU-h remain this week. The whole of C4 is estimated at 11–14 GPU-h, i.e. 6–7 h wall-clock on 2 × T4. Run 1 is started with `KERNEL_BUDGET_S` set to what remains after the smoke test, minus 1 h of margin, so the scheduler trims by tier rather than being killed by the quota. Anything trimmed runs in run 2 after the weekly reset, reusing run 1's cached arms (run 1's output as a `kernel_source`).

---

## 7. Statistics

As C3: paired bootstrap over images (10,000 resamples), permutation test for S > 1, Holm within each method over the primary families (`planted_attr_r1.0`, `planted_marker`, `marker_det`, `blond_clf`, `random`; TIME drops the last two and `marker_det`), and Holm over method pairs for H1. The ratio R uses the same image resamples for numerator and denominator. With n = 24 the attribute-distance CIs will be wide (C3's DiME); the pixel distance is primary.

---

## 8. Threats to validity

- **Different zoo, different resolution.** C4's classifiers are not C2's. Cross-resolution comparisons use only R (floor-free, control-relative), never raw S.
- **TIME-mini is not the published TIME** (different generator, 40× less token training). The token learning curve, the token twin and the smoke check are there to show the tokens converge; TIME results are reported as TIME-mini throughout.
- **LDCE in projected mode differs from the shipped CelebA config.** We justify it by the paper and the README overrides, and we document the shipped behaviour with `ldce_shipped`.
- **Pretrained generator, face crops.** miniSD is a general model, not a face model. Low validity on some arms is possible and is reported, not tuned away; the λ values are the authors'.
- **Small n** (24–48), as C3's DiME.

---

## 9. Outputs

`run_summary.json` (with `c4_gate`), `config.json`, `zoo_report.csv`, `oracle_auc.csv`, `eval_set.csv`, `tasks.csv`, `timings.csv`, `per_image.csv`, `sensitivity.csv`, `ctrl_norm.csv`, `h1_methods.csv`, `h2_tests.csv`, `recon_summary.csv`, `ldce_shipped.csv`, `twin_agreement.csv`, `renderability.csv`, `reproducibility.csv`, `time_tokens.csv` (learning curves, token-twin drift), `cf/<arm>.pt` (uint8), and plots: grids per method, `c4_compare_*`, `c4_ldce_consensus_*`, `c4_renderability_*`, `c4_time_levels`, `c4_time_token_curves`, `c4_sensitivity_forest`, `c4_h1`, `c4_ctrlnorm_all_methods`. Also `time25`: TIME at the fixed level 25/50 for every arm (and its own null), a secondary analysis of the official per-image level choice.

---

## References

- Farid, Schrodi, Argus, Brox. *Latent Diffusion Counterfactual Explanations.* arXiv 2310.06668 (2023). Code: lmb-freiburg/ldce @ `6519597`.
- Jeanneret, Simon, Jurie. *Text-to-Image Models for Counterfactual Explanations: a Black-Box Approach.* WACV 2024. Code: guillaumejs2403/TIME @ `3ee4f96`.
- Wu, Hirsch et al. *EDICT: Exact Diffusion Inversion via Coupled Transformations.* CVPR 2023.
- Pinkney. *miniSD* (Stable Diffusion v1 fine-tuned at 256 px), huggingface.co/justinpinkney/miniSD.
- Adebayo et al. (NeurIPS 2018); Binder et al. (CVPR 2023): randomisation caveats, as in C2.
