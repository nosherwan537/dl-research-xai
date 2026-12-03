# Counterfactual / Concept: deep dive (Member 3)

## 1. The core idea
A counterfactual (CF) answers *"what is the smallest change to this input that flips the prediction?"*.
Wachter et al. (2017) set the objective that almost every later method still optimizes:

```
x' = argmin_x'  λ·loss(f(x'), y_target) + d(x, x')
```

The whole field's history is a fight over three things in that equation:
1. **`d(x, x')`**: what "small change" means. In L1/L2 pixel space, tiny changes give adversarial noise, not explanations.
2. **Where `x'` lives**: raw input, a generator's latent space, or concept space.
3. **Who does the work**: an optimizer at inference time (slow, post-hoc) or the architecture itself (fast, intrinsic).

## 2. Evolution (how the field moved)

| Era | Representative | What `x'` is | Main weakness |
|---|---|---|---|
| Tabular, optimization (2017–20) | Wachter, DiCE, CEM, FACE, MACE | Edited feature vector | Plausibility and actionability; doesn't scale to images |
| Gradient on pixels | Goyal 2019 | Pixel edits / patch swaps | **Collapses into adversarial examples** ([Pawelczyk 2021](https://arxiv.org/abs/2106.09992) formalizes CF ≈ adversarial) |
| Generator latent (2019–22) | Progressive Exaggeration, StylEx | GAN latent walk | Needs a dataset-specific GAN; the GAN's biases show up as "explanation" |
| Diffusion (2022–25) | DiME, DVCE, ACE, RCSB, CoLa-DCE | Classifier-guided denoising | **Very slow** (hundreds of steps plus classifier gradients); classifier must handle noisy images; edits spread out |
| Flow matching / fast (2025–26) | LeapFactual, CounterFlow, CLEAR, FiRe, MaskDiME | Velocity-field steering | Faster, but still **post-hoc + external generator** |
| Concept space (2021–26) | CCE, CF-CBM, C-VCE, V-CECE, DDxBasis | Flip concepts, then (optionally) render | Needs concept labels; concept **leakage**; slow when rendering through diffusion |
| Intrinsic / self-explaining (sparse!) | CounterNet (tabular), CF-CBM, GdVAE, C-VCE | Model emits CF itself | Small scale, tabular or toy images, or still diffusion-slow |

## 3. Open problems with evidence

1. **Faithfulness vs plausibility conflict.** When a powerful generator renders the CF, how much of the edit reflects the *classifier's* reasoning and how much reflects the *generator's* prior?
   - CLEAR (2026) shows classifier guidance and the generative direction often point in **opposite** directions during sampling.
   - Mirror-CFE (2025) argues external encoders/generators "neglect the classifier's own feature space and decision boundaries".
   - C-VCE (2026) admits its edits are "strictly driven by the statistical biases and attribute correlations present in the training data". In other words, it explains the data, not necessarily the model.
2. **Cost.** C-VCE's own limitations section: full DDPM reverse pass, "significantly slower than single-pass generative models". MaskDiME's headline result is a 30× speedup, which shows that cost is the bottleneck people are fighting.
3. **Concept supervision.** CF-CBM and C-VCE need concept annotations (CelebA attributes, CUB) or CLIP-derived pseudo-concepts. CF-CBM also only produces CFs in *concept space*: it never renders a counterfactual image.
4. **Leakage.** CBM concept vectors encode information beyond the named concepts ([Mahinpei 2021](https://arxiv.org/abs/2106.13314)). So "flip concept *striped* → prediction changes" may be driven by leaked, non-concept information. I found no paper that measures leakage *inside counterfactual CBMs*.
5. **Evaluation is fragmented.** Validity, proximity, realism (FID) and sparsity are standard. Fidelity, sufficiency and understandability are newer (SCE 2025). No agreed ground truth, which the CEL benchmark (2026) is trying to fix.
6. **Modern backbones.** Almost all visual-CF work explains ResNets/CNNs. A search for "vision transformer" + "counterfactual explanation" returns basically one paper (V-CECE, black-box). MACE (2026) is the first targeted at CLIP. Native CFs for ViTs and foundation encoders are largely unexplored.

## 4. Where counterfactual/concept work touches the other two pillars
- **CF → attribution:** the CF difference `x' − x` *is* an attribution map. Mothilal 2020 derives necessity/sufficiency attributions from CF sets; Counterfactual Attacks (2025) gets attributions from CFs almost for free.
- **Attribution → CF:** recent VCEs use saliency/Grad-CAM-style maps to decide *where* to edit (MaskDiME, 2504.09202, MACE). Gradient methods are becoming the localizer inside CF pipelines.
- **Perturbation ↔ CF:** a deletion mask (Fong & Vedaldi) asks "what must be removed?". A CF asks "what must be changed *into what*?". UnCLE (2024) lifts perturbation methods to give concept attributions, sufficient conditions and CFs within one framework, but it's post-hoc.
- **Gradient ↔ CF failure mode:** naive gradient CFs = adversarial examples. Every visual CF method is effectively a regularizer against that.
