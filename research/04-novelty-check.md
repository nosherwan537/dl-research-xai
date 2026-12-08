# Novelty Check: Three XAI Project Ideas (as of Dec 2026)

**Method.** About 25 web searches (mostly extended mode) covering 2022–2026, plus full-text reading of four key VCE evaluation papers (Väth 2023, Bender 2025, DiG-IN 2024, LDCE 2023). The full-text reading relied partly on summaries of truncated HTML pages.

**How well each source is checked.**
- **[read]**: the full text was checked.
- **[abs]**: only the abstract or search snippet was seen.
- Several 2026 arXiv IDs come from search results only. Open them before citing.

---

## IDEA C — Classifier-swap sanity check for generative counterfactuals

**Verdict: PARTIALLY DONE. Nobody has published the systematic version. This is the most open of the three.**

### Closest existing work

| Paper | What it does | How close |
|---|---|---|
| **Väth, Frühwald, Paassen, Gregorová — "Diffusion-based Visual Counterfactual Explanations – Towards Systematic Quantitative Evaluation"**, XAI-KDD @ ECML 2023, [arXiv 2308.06100](https://arxiv.org/abs/2308.06100) [read] | Runs one fixed diffusion VCE method (DVCE-style) against 7 classifiers, including a robust Madry model and **"RandomNet" (AlexNet with random weights)**. Reports validity, LPIPS and FID per classifier. RandomNet gets zero validity. They explicitly leave **seed variation to future work**. | **Closest prior work, and it already uses a random-weight classifier.** It only reports aggregate validity and realism. It does not measure whether the *edits themselves* (difference maps or attribute changes) are the same with real and random classifiers. It has no cascading randomization, no planted bias, and covers only one method. |
| **Augustin, Neuhaus, Hein — "DiG-IN: Diffusion Guidance for Investigating Networks"**, CVPR 2024, [arXiv 2311.17833](https://arxiv.org/abs/2311.17833) [read, partial] | Uses the same guided diffusion with robust vs. standard ViT, and with ConvNeXt vs. ViT. The edits differ. Appendix A.4 says the diffusion model is "a strong prior for the creation of meaningful changes". | Qualitative only. It treats classifier differences as a *feature*, not as a sanity test. No randomization, no seeds, no planted bias. |
| **Farid, Schrodi, Argus, Brox — "Latent Diffusion Counterfactual Explanations" (LDCE)**, arXiv 2023, [2310.06668](https://arxiv.org/abs/2310.06668) [read] | Consensus guidance *filters out* classifier gradients that disagree with the diffusion model's implicit classifier. The paper admits that changes "cannot be attributed solely to the target model". Failures are blamed on the diffusion model. | **States the "classifier vs. generator prior" worry outright but never tests it.** By design, consensus guidance pushes toward the prior, which makes LDCE an ideal test subject. |
| **Bender, Herrmann, Müller, Montavon — "Towards Desiderata-Driven Design of Visual Counterfactual Explainers" (SCE)**, arXiv 2506.14698, 2025 (*Pattern Recognition* DOI listed, not confirmed) [read] | Proposes a fidelity metric: do counterfactuals also flip a surrogate distilled with a **different seed**? Says ACE and DiME lack a mechanism against spurious on-manifold variation. | Checks whether the classification *flips* on a seed-twin. It does not check whether the edits change when the explained model changes. |
| **Augustin, Boreiko, Croce, Hein — DVCE**, NeurIPS 2022, [2210.11841](https://arxiv.org/abs/2210.11841) | Argues the explanation should come "only from the classifier". Its cone projection uses an auxiliary *robust* classifier, which later work says lowers faithfulness to the original classifier. | Motivates the question. Does not test it. |
| **Jeanneret, Simon, Jurie — DiME** (ACCV 2022, [2203.15636](https://arxiv.org/abs/2203.15636)); **ACE** (CVPR 2023); **TIME** (WACV 2024, [2309.07944](https://arxiv.org/abs/2309.07944)) | DiME proposes the Correlation Difference metric for spurious-correlation detection on CelebA. | Measures known *natural* dataset correlations, not a planted bias with ground truth, and swaps no models. |
| **Weng et al. — FastDiME, "Fast Diffusion-Based Counterfactuals for Shortcut Removal and Generation"**, ECCV 2024, [2312.14223](https://arxiv.org/abs/2312.14223) [abs] | Uses *planted* shortcuts and checks classifier reliance by editing the shortcut. | Uses the counterfactual as a *tool to detect* a planted shortcut. It does not ask whether the edits would look the same without the shortcut. This is the closest work to arm (c). |
| **"Counterfactual Modality Attribution for Multimodal Classifiers"** (CMA), arXiv [2608.00076](https://arxiv.org/abs/2608.00076), 2026 [abs] | Planted shortcuts on Synthetic-MNIST and OpenI. Shortcut detection AUROC is about 0.99–1.0. Acknowledges dependence on the diffusion prior. | Planted-bias ground truth for diffusion counterfactuals, but multimodal and with no swap control. |
| **Wang et al. — "Counterfactual-based Saliency Map"**, ICCV 2023 [abs] | Runs **cascading randomization on counterfactual-derived saliency maps** and reports that they change. | Proves randomization tests *have* been applied to counterfactual-*based* explanations, but not to generative VCEs from diffusion or GANs. |
| **CRAFT** (Fel et al., CVPR 2023, [2211.10154](https://arxiv.org/abs/2211.10154)); **"Measuring the (Un)Faithfulness of Concept-Based Explanations"** (Kumar et al., CVPR 2026, [2504.10833](https://arxiv.org/abs/2504.10833)) [abs] | Model-randomization checks for *concept* explanations. | Randomization checks have been done for concept explanations, but not for image-rendering counterfactuals. |
| **Binder et al. — "Shortcomings of Top-Down Randomization-Based Sanity Checks"**, CVPR 2023, [2211.12486](https://arxiv.org/abs/2211.12486) | Shows model-randomization tests can be over-read: activation scale survives top-down randomization, and uninformative maps can still pass. | **You must address this.** Do not rely only on cascading randomization. Arms (b) and (c) are your defence. |
| Adebayo et al. 2018 ([1810.03292](https://arxiv.org/abs/1810.03292)); Adebayo et al. "Post hoc explanations may be ineffective for detecting unknown spurious correlation", ICLR 2022 | Original randomization test, and planted-spurious-signal evaluation for attributions, concepts and training-point methods. | Base methodology. Generative counterfactuals were not covered (from memory, not re-checked). |

### What remains open
No paper holds the generator fixed and then measures whether the **counterfactual edit** changes when the explained model is:
- (a) randomized, layer by layer from the top down,
- (b) retrained with a different seed, or
- (c) trained with a planted, known bias.

Edit change would be measured with difference-map similarity and attribute-change profiles from an independent attribute oracle. The comparison would span several VCE families: classifier-gradient (DiME/FastDiME), adversarial (ACE), consensus (LDCE), black-box text-to-image (TIME), and masked (MaskDiME).

Väth 2023 is the only paper that even plugs in a random network, and it reports validity only. The question "explains the classifier or the generator prior?" is stated in DVCE and LDCE but never measured directly.

---

## IDEA A — Label-free, image-rendering, fast concept counterfactuals on a ViT/CLIP backbone

**Verdict: MOSTLY TAKEN. Most combinations of the desired properties now exist.**

| Paper | Label-free concepts | Renders image | Fast | ViT/foundation |
|---|---|---|---|---|
| **Bender & Morik — "Visual Disentangled Diffusion Autoencoders (DiDAE)"**, ICLR 2026, [2601.21851](https://arxiv.org/abs/2601.21851); follow-up "Towards Fast and Disentangled Counterfactuals for Visual Foundation Models" [2610.00895](https://arxiv.org/abs/2610.00895) [abs] | ✓ (unsupervised dictionary directions in a frozen foundation-model embedding) | ✓ (diffusion decoder) | ✓ (gradient-free, linear reflection) | ✓ |
| **MACE — Targeted VCEs for contrastive VLMs**, arXiv [2609.37638](https://arxiv.org/abs/2609.37638), 2026 [abs] | ✓ (zero-shot CLIP; class-conditioned attribution, no concept labels) | ✓ (CLIP-guided inpainting) | training-free | ✓ CLIP |
| **C-VCE — Oueslati, Kirilenko, Gjoreski, Langheinrich, "Concept-based VCEs with Diffusion Models"**, arXiv [2607.22544](https://arxiv.org/abs/2607.22544), 2026 [abs] | ✗ (concept bottleneck inside the diffusion model, CelebA attributes) | ✓ | ~ | ✗ |
| **CounTEX — Kim et al., "Grounding Counterfactual Explanation of Image Classifiers to Textual Concept Space"**, CVPR 2023 | ✓ (text/CLIP concept directions) | ✗ (latent only) | ✓ | ✓ |
| **CoLa-DCE — Motzkus et al.**, [2406.01649](https://arxiv.org/abs/2406.01649), 2024 | ✓ (concepts from the classifier's own features) | ✓ (latent diffusion) | ~ | ✗ CNN |
| **TIME** (Jeanneret, WACV 2024); **LANCE** (Prabhu et al., NeurIPS 2023, [2305.19164](https://arxiv.org/abs/2305.19164)) | ✓ (text) | ✓ | ~ | any (black box) |
| **Zero-shot Model Diagnosis** (Luo et al., CVPR 2023, [2303.15441](https://arxiv.org/abs/2303.15441)) | ✓ (prompts, CLIP) | ✓ (StyleGAN) | ✓ | ✓ |
| **CF-CBM — Dominici et al.**, ICLR 2025, [2402.01408](https://arxiv.org/abs/2402.01408) | ✗ (annotated concepts) | ✗ (concept-level counterfactuals) | ✓ amortized | ✗ |
| **Label-free CBM** (Oikarinen et al., ICLR 2023, [2304.06129](https://arxiv.org/abs/2304.06129)) | ✓ | ✗ | – | ✓ |
| **MaskDiME** [2602.18792](https://arxiv.org/abs/2602.18792), 2026 [abs]; **SCE-LITE-HQ** [2603.17048](https://arxiv.org/abs/2603.17048), 2026 [abs] | ✗ | ✓ | ✓ (>30× faster) | ~ |

**What remains open.** The only clear gap is a *label-free CBM* (LF-CBM-style named, LLM-generated concepts) whose amortized concept counterfactuals (CF-CBM-style) are *rendered* by a decoder conditioned on CLIP/ViT embeddings. That gap is narrow, and DiDAE is very close (it uses unnamed directions instead of named concepts). A reviewer would likely call it a combination of existing pieces. The engineering load is high: decoder training plus a CBM plus evaluation. It is not recommended.

---

## IDEA B-img — Necessity/sufficiency agreement between image counterfactuals and attributions

**Verdict: PARTIALLY DONE. The direct image replication of Mothilal et al. looks open, but adjacent work exists and the contribution is incremental.**

| Paper | Relevance |
|---|---|
| **Mothilal, Mahajan, Tan, Sharma — "Towards Unifying Feature Attribution and Counterfactual Explanations: Different Means to the Same End"**, AIES 2021 | Tabular data only (Adult, LendingClub, German Credit). Finds top-k LIME/SHAP features are often neither necessary nor sufficient. |
| **Alipour et al.(?) — "Explaining Image Classifiers Using Contrastive Counterfactuals in Generative Latent Spaces"**, [arXiv 2206.05257](https://arxiv.org/abs/2206.05257), 2022 [abs] | Defines **global probability of necessity and sufficiency** from GAN counterfactuals on images (face attributes). Claims these are more informative than attributions, but does not run a systematic attribution-agreement benchmark. **Closest prior work. Check the author list.** |
| **SUNY** ([2303.00244](https://arxiv.org/abs/2303.00244), 2023) | Necessity and sufficiency for CNN saliency. Compares against Grad-CAM and others, but makes no generative counterfactuals. |
| **Wang et al. — "Counterfactual-based Saliency Map"**, ICCV 2023 | Builds saliency from counterfactuals and compares to RISE and Grad-CAM. |
| **FANS — "Feature Attribution with Necessity and Sufficiency via Dual-stage Perturbation Test"**, [2402.08845](https://arxiv.org/abs/2402.08845), 2024 | Attribution method with necessity and sufficiency built in. Includes images. |
| **Krishna et al. — "The Disagreement Problem in Explainable ML"**, TMLR 2024, [2202.01602](https://arxiv.org/abs/2202.01602) | Attribution-vs-attribution disagreement, including images. Counterfactuals not included. |
| **Schwarzschild et al. — "Reckoning with the Disagreement Problem: Explanation Consensus as a Training Objective" (PEAR)**, AIES 2023, [2303.13299](https://arxiv.org/abs/2303.13299) | Consensus loss between *attribution* explainers, tabular data. Counterfactual–attribution consensus as a training objective is unexplored, but turning it into a training loss with diffusion counterfactuals is expensive. |

**What remains open.** No paper runs a systematic benchmark on images that compares diffusion VCE difference maps with Grad-CAM, RISE and SHAP under shared necessity and sufficiency tests (insert or delete the region via inpainting). The finding is predictable from Mothilal (attributions are about sufficiency, counterfactuals about necessity). Without a twist it reads as a replication on a new modality, which is fine for a course and weak for a venue.

---

## Ranking (novelty × feasibility for 3 students, one semester, one GPU)

1. **IDEA C — recommended.** It has the most open space and needs **inference only**: pretrained DDPM plus public code for DiME, ACE, FastDiME and LDCE on CelebA, and the trained classifiers are small ResNets. A planted-bias classifier is about 1 GPU-hour to train. The workload splits naturally three ways:
   - **Student 1:** classifier zoo (seeds, randomizations, planted bias).
   - **Student 2:** running 3–4 VCE methods on a fixed set of about 500 images. Use FastDiME and LDCE for speed. DiME is minutes per image, so keep it on a subset.
   - **Student 3:** metrics, including SSIM and LPIPS of difference maps, attribute-oracle change vectors, and a "classifier-free / no-guidance" null baseline.

   **Main risk:** Binder et al.'s critique of randomization tests. Get ahead of it by making arm (c), the planted bias, the main result, and treating randomization as supporting evidence.
2. **IDEA B-img.** Feasible and cheap, but incremental. A good fallback, or an extra section in C (use the same counterfactuals plus Grad-CAM and RISE).
3. **IDEA A.** Mostly taken (DiDAE, MACE, CounTEX, C-VCE), and the remaining gap is engineering-heavy. Not recommended.

### The sharpest research question (Idea C)
> **With the diffusion generator held fixed, do visual counterfactual explanations change when — and only when — the explained classifier changes?**
>
> Concretely, swap in a classifier with a known planted shortcut, a seed-twin, and a cascade-randomized copy. Is the edit (difference map and attribute-change profile) more similar between the real and the random classifier than between two classifiers with different planted shortcuts?
>
> If so, the explanation is dominated by the generator prior, not the model. Rank DiME, ACE, FastDiME, LDCE and TIME by a single **"classifier-sensitivity ratio"**: the size of the edit change across functionally different classifiers, divided by its size across functionally equivalent ones.

**Predicted interesting outcome.** Consensus or prior-heavy methods (LDCE, TIME) will look realistic even for a random classifier, and will miss the planted shortcut more often than gradient-heavy methods (DiME, ACE). That would put realism and faithfulness in direct conflict. Neither result is published.

### Before committing
- Read Väth et al. 2023 (2308.06100) Table 3 in full. It is the paper a reviewer will raise.
- Skim FastDiME (2312.14223) for its planted-shortcut setup, which you can reuse.
- Run a quick check for preprints from Nov–Dec 2026 on arXiv with "sanity check" + "counterfactual" + "diffusion". This area moves fast.
