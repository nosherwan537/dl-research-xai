# Project Plan: Classifier-Swap Sanity Check for Diffusion VCEs (Gap C, LOCKED)

Status: **locked** after the team meeting. Novelty evidence: `04-novelty-check.md`. Starter code: `notebooks/00_classifier_swap_sanity_check.ipynb`.

---

## 1. The idea in plain words

1. Diffusion counterfactuals (VCEs) show what to change in a face so a classifier changes its mind.
2. But the edit comes from two sources: the classifier's gradients **and** the diffusion model's prior on what faces look like.
3. If the generator prior dominates, the "explanation" barely depends on the classifier, so it is not explaining the model.
4. We test this by keeping the generator fixed and swapping the classifier: one with a planted shortcut, a seed twin, and randomized copies.
5. A faithful method should change its edits when the classifier changes in function, and only then.

---

## 2. Research question and hypotheses

**RQ.** With the diffusion generator held fixed, do VCEs change when, and only when, the explained classifier changes?

| ID | Hypothesis | Tested by |
|---|---|---|
| **H1** | Prior-heavy methods (LDCE with consensus guidance, black-box TIME) have a **lower classifier-sensitivity ratio** than gradient-heavy methods (DiME, FastDiME, ACE). | Sensitivity ratio S per method, all three arms |
| **H2** | Prior-heavy methods **detect the planted shortcut less often**: they put less CF edit mass on the marker and flip it less often. | Shortcut-detection rate SDR, Arm 1 |
| H0 (null check) | Every method beats the no-guidance null baseline on S. If one doesn't, its edits are generator noise. | Null baseline row |

---

## 3. Experimental design: three arms

Shared setup:
- **Task:** binary *Smiling* on CelebA.
- **Test set:** a fixed set of 500 test images, identical for every method and classifier.
- **CF direction:** flip the predicted label (smiling to not-smiling, or the reverse).
- **Generator fixed within each method:** the same checkpoint, sampler, noise seed and hyperparameters, so the classifier is the only thing that changes.

### Arm 1: planted bias (primary result; answers the Binder et al. 2023 critique)

**Marker.** An 8×8 px solid square (pure red, RGB 255/0/0, at 128 px; scaled with resolution) in the top-left corner.

**Training data.** On the training split, the marker is added with P(marker | Smiling=1) = ρ and P(marker | Smiling=0) = 1 − ρ.
- Use ρ ∈ {0.5 (no bias, control), 0.9, 0.99}.
- ρ = 0.99 is the headline model.

**Test data.** The test split is **decorrelated**: the marker is on 50% of images at random, independent of the label.

**Classifier check.** Before running any CFs, confirm that ρ=0.99 actually uses the shortcut:
- accuracy gap on marker-flipped test images ≥ 20 pp;
- prediction flips when the marker is pasted or erased.

**What we measure.**
- **Shortcut-detection rate (SDR):** the share of CF edit mass that falls inside the marker box.
- **Marker flip rate:** how often the CF adds the marker for the target "Smiling", or removes it for the target "not Smiling".
- **Reference values:** the ρ=0.5 control model gives the SDR you get by chance, and the box's area share (64/128² ≈ 0.4%) is the uniform baseline.

**Expected result.** A faithful method has high SDR for ρ=0.99 and near-zero SDR for ρ=0.5.

### Arm 2: seed twin (equivalence control)

- Five ResNet-18 classifiers on clean CelebA. They share the architecture, data and schedule and differ only in seed: 0 to 4.
- Check that they agree on ≥ 95% of test images (functional equivalence).
- **Expected result:** edits stay similar across twins. These pairs form the **denominator** of S.

### Arm 3: randomized (supporting evidence only)

- **Cascading randomization** (Adebayo 2018): re-initialize layers top-down, one block at a time: `fc → layer4 → layer3 → layer2 → layer1 → stem`. This gives 6 progressively randomized copies of the seed-0 model.
- **Fully random:** a fresh init that is never trained.
- **Expected result:** edit similarity to the trained model falls as randomization deepens. A method whose edits survive full randomization is driven by the prior.
- **Binder caveat:** never use Arm 3 alone. Report it next to Arm 1. Also report logit-scale statistics per cascade step, because activation scale can survive randomization.

### Null baseline

Run the same generator with **no classifier guidance** (guidance scale 0, same noise). This gives the edit you get with "no classifier at all".

---

## 4. Metrics (formulas)

Notation:
- x is the input and x' = CF(x; f) is the counterfactual for classifier f.
- The difference map is **D_f(x) = |x' − x|** averaged over channels, giving an H×W map.

| Metric | Formula | Owner |
|---|---|---|
| Edit distance between classifiers f, g | d(f,g) = mean over x of [1 − cos(D_f(x), D_g(x))]. Also report the L1 distance between normalized maps, 1 − SSIM(D_f, D_g), and LPIPS(x'_f, x'_g) as an optional check. | M1 |
| Attribute-change vector | a_f(x) = σ(O(x')) − σ(O(x)) ∈ ℝ⁴⁰, where O is an independent 40-attribute oracle. Attribute distance d_attr(f,g) = mean over x of [1 − cos(a_f, a_g)]. | M1 |
| **Classifier-sensitivity ratio** | **S = mean d over functionally DIFFERENT pairs / mean d over functionally EQUIVALENT pairs**. Different pairs: (baseline, planted ρ=0.99), (baseline, fully random), (baseline, cascade-k). Equivalent pairs: all seed-twin pairs. S ≈ 1 means the method ignores the classifier; S ≫ 1 means it is sensitive. Compute S for both pixel and attribute distances. | M1 |
| **Shortcut-detection rate** | SDR = mean over x of [ Σ_{p∈box} D(x)_p / Σ_p D(x)_p ] | M1 |
| Validity | Fraction of x where f(x') = target | M1 |
| Realism (secondary) | FID / LPIPS(x, x') on the 500 images | M3 |
| Uncertainty | 95% bootstrap CI (2,000 resamples over images) for S, SDR and validity. Paired permutation test between methods. | M1 |

---

## 5. Data

| Item | Spec |
|---|---|
| Dataset | CelebA (torchvision `CelebA`, aligned, 40 attributes). Use CelebA-HQ for the LDCE/TIME branch, since those repos only ship CelebA-HQ configs. |
| Resolution | 128×128 for DiME/ACE/FastDiME (they share the DiME 128 px DDPM). 256×256 for LDCE/TIME. The classifier zoo is trained at both resolutions. |
| Splits | Official train/val/test. 500 fixed test images (seeded), balanced on Smiling and on the marker. |
| Smoke mode | Synthetic 32×32 "faces" (tiny random blobs plus label signal) so the notebook runs on CPU without any download. |

---

## 6. VCE methods

All repos were verified on GitHub (API check, 2026-12-08). All are MIT-licensed. ACE, DiME, TIME and FastDiME come from the same authors or reuse the same models.

| Method | Family | Official repo | Licence | Pretrained weights | CelebA support | Est. time / image (T4) |
|---|---|---|---|---|---|---|
| **DiME** (ACCV 2022) | classifier-gradient DDPM | https://github.com/guillaumejs2403/DiME | MIT | ✓ HF `guillaumejs2403/DiME` (CelebA DDPM, classifier, oracle) | ✓ CelebA 128 | ~2–4 min, so run on a 100-image subset |
| **ACE** (CVPR 2023) | adversarial + DDPM filter | https://github.com/guillaumejs2403/ACE | MIT | ✓ reuses DiME CelebA DDPM; CelebA-HQ DDPM on HF `guillaumejs2403/ACE` | ✓ CelebA 128, CelebA-HQ 256 | ~30–60 s |
| **FastDiME** (ECCV 2024) | DiME with denoised-image gradients + mask | https://github.com/ppegiosk/FastDiME_CelebA (CelebA); medical: https://github.com/nina-weng/FastDiME_Med | MIT (CelebA repo); none stated (Med repo) | ✓ uses DiME's CelebA models | ✓ CelebA 128 | ~5–15 s (~20× faster than DiME) |
| **LDCE** (arXiv 2023) | latent diffusion + consensus guidance (prior-heavy) | https://github.com/lmb-freiburg/ldce | MIT | ✓ miniSD (HF `justinpinkney/miniSD`) + STEEX DenseNet | CelebA-HQ 256 only | ~20–40 s |
| **TIME** (WACV 2024) | black-box, Stable Diffusion + textual inversion (prior-heavy) | https://github.com/guillaumejs2403/TIME | MIT | partial: SD weights public; class text embeddings must be **trained per classifier** (~1 h each) | CelebA-HQ 256 | ~15–30 s, plus ~1 h embedding training per classifier |
| Null baseline | same generator, guidance = 0 | in notebook | – | – | – | same as host method |
| Pixel-gradient CF | no generator (sanity reference) | in notebook | – | – | – | < 1 s |

Notes:
- **"Generator fixed" holds within a method family.** S is computed separately per method, then compared across methods.
- TIME must re-distil text embeddings for every classifier in the zoo. That is the costliest step, so limit TIME to {baseline, 1 twin, planted ρ=0.99, fully random}.

---

## 7. Task division

| Member | Background | Owns (notebook sections) | Concrete deliverables |
|---|---|---|---|
| **M1** | Perturbation | §4 Attribute oracle, §6 Metrics, §9b Perturbation baselines, stats in §8 | (1) 40-attribute oracle (DiME's oracle or a ResNet-50 retrain) with per-attribute AUC report. (2) `metrics.py`: difference maps, cosine/L1/SSIM/LPIPS, attribute vectors, SDR, S, bootstrap CIs and permutation tests. (3) RISE + occlusion maps on the same 500 images, plus SDR for them. (4) Results tables and stats section of the paper. |
| **M2** | Gradient | §2 planted-marker transform (shared with M3), §3 Classifier zoo, §9a Grad-CAM | (1) Trained zoo at 128 and 256 px: baseline, 4 seed twins, planted ρ ∈ {0.5, 0.9, 0.99}, 6 cascade copies, fully random, with checkpoints on shared Drive. (2) Zoo sanity report: accuracy, twin agreement, shortcut-reliance test, logit scale per cascade step (Binder). (3) Grad-CAM for every zoo model, plus Grad-CAM SDR. (4) Related work: sanity checks / Binder. |
| **M3** (lead) | Counterfactual | §1 Setup, §2 Data, §5 VCE methods, §7 Runner, §8 Plots, §0 Overview | (1) Working wrappers for FastDiME, DiME, ACE, LDCE, TIME behind `generate_cf(...)`, plus the null baseline. (2) Generator-fixed pipeline (fixed noise seeds, logged configs). (3) Results CSVs for all methods × classifiers. (4) CF grids. (5) Paper lead: intro, method, assembly. |

Shared: weekly 30-min sync, one results CSV schema (`method, classifier, image_id, metric, value`), and code review on every PR from one other member.

---

## 8. Twelve-week timeline

| Week | Work | Owner | Milestone |
|---|---|---|---|
| 1 | Smoke notebook runs for everyone. CelebA on shared Drive. Read Väth 2023, FastDiME, Binder 2023. | All | ✅ M0: notebook runs end to end |
| 2 | Train baseline + planted ρ=0.99 at 128 px. Get DiME/FastDiME repos running on 5 images. Oracle chosen. | M2 / M3 / M1 | |
| 3 | Shortcut-reliance test passes. FastDiME on 50 images, baseline vs planted. Metrics module unit-tested on synthetic maps. | M2 / M3 / M1 | **M1: first planted-bias CFs + SDR number** |
| 4 | Seed twins + cascade copies + random. FastDiME on all 128 px classifiers. Bootstrap CIs. | M2 / M3 / M1 | |
| 5 | ACE wrapper. Null baseline at scale. First S values. | M3 / M1 | **M2: S for FastDiME + null, with CIs** |
| 6 | 256 px zoo for LDCE/TIME. LDCE wrapper running. Grad-CAM + RISE/occlusion SDR. | M2 / M3 / M1 | |
| 7 | DiME on a 100-image subset. TIME embeddings for 4 classifiers. ρ sweep (0.5 / 0.9 / 0.99). | M3 / M3+M2 / M2 | **M3: all 5 methods produce CFs** |
| 8 | Full runs, 500 images × all methods × all classifiers. Stats: permutation tests H1/H2. | M3 / M1 | |
| 9 | Ablations: guidance scale vs S, marker size/colour. Freeze results. Draft figures. | M3 / M2 / M1 | **M4: results frozen** |
| 10 | Paper draft: intro + method (M3), experiments (M1), related work + Binder discussion (M2). | All | |
| 11 | Internal review, rerun anything flaky, release code + CSVs. | All | **M5: full draft** |
| 12 | Polish, course report/presentation, submit to the workshop. | M3 lead, all | **M6: submitted** |

---

## 9. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| DiME too slow on a T4 | High | Run it on a 100-image subset. FastDiME, which uses the same models, covers the full 500. Use Kaggle's 30 h/week alongside Colab. |
| LDCE/TIME only support CelebA-HQ 256 | Certain | Separate 256 px zoo. Compare S *ratios* across methods, never raw distances. |
| TIME needs per-classifier embedding training | Certain | Restrict TIME to 4 classifiers. Report this cost as a finding. |
| Planted model ignores the marker | Medium | Raise ρ, enlarge the marker, verify with the reliance test before running any CFs. |
| Binder critique: randomization misleads | Known | Arm 1 is primary. Report logit scale. Use twins as the equivalence control. |
| Repo rot (old CUDA/torch pins) | Medium | Pin a Docker/conda env per method in Week 2. Fall back to the HF `diffusers` port for LDCE if needed. |
| Scooped by a late-2026 preprint | Low–Med | Re-run the arXiv search in Weeks 4 and 10. Our arm combination plus the planted-bias angle stays distinct. |
| Colab session limits | High | Checkpoint every 50 images. Write the CSV incrementally. The runner resumes from it. |

---

## 10. Target venues

- **XAI workshops** at NeurIPS / ICML / CVPR, e.g. the NeurIPS "Interpretable AI", ICML "Actionable Interpretability" and CVPR "Explainable AI for Computer Vision (XAI4CV)" workshops. Check each year's CFP.
- **xAI World Conference** (main track, LNCS/CCIS proceedings).
- **TMLR**, for an extended version with all arms and ablations.

---

## 11. Definition of done (paper)

- [ ] S with 95% CIs for ≥ 4 methods + null baseline, pixel and attribute variants.
- [ ] SDR for every method on ρ ∈ {0.5, 0.9, 0.99}, plus Grad-CAM / RISE / occlusion reference SDRs.
- [ ] Cascading-randomization curve per method, with logit-scale control.
- [ ] H1 and H2 each answered yes or no with a significance test.
- [ ] One CF grid figure (methods × classifiers on the same images).
- [ ] Explicit paragraph addressing Binder et al. 2023 and positioning against Väth 2023 / FastDiME.
- [ ] Code + results CSVs public. Notebook reproduces every figure from the CSVs.
- [ ] 8-page workshop draft reviewed by all three members.
