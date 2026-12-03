# Reading list: T-model split

Base papers (★) are the ~12 everyone should skim, so the Sunday meeting has shared vocabulary.
Everything else is the vertical bar of the T for the member who owns that pillar.
Abstracts for all of these are in `raw/*.json` (pulled from arXiv on 2026-12-03).

## ★ Shared base (everyone skims these, ~12)

| # | Paper | Pillar | Why everyone needs it |
|---|---|---|---|
| 1 | [Simonyan et al. 2013, Saliency maps](https://arxiv.org/abs/1312.6034) | Gradient | The origin of "explain with ∂y/∂x" |
| 2 | [Sundararajan et al. 2017, Integrated Gradients](https://arxiv.org/abs/1703.01365) | Gradient | Axioms (completeness, sensitivity) that the other pillars get judged against |
| 3 | [Selvaraju et al. 2016, Grad-CAM](https://arxiv.org/abs/1610.02391) | Gradient | Most-used CNN heatmap |
| 4 | [Adebayo et al. 2018, Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) | Gradient (critique) | Shows many maps ignore the model. This is the faithfulness problem in one paper |
| 5 | [Ribeiro et al. 2016, LIME](https://arxiv.org/abs/1602.04938) | Perturbation | Local surrogate models |
| 6 | [Lundberg & Lee 2017, SHAP](https://arxiv.org/abs/1705.07874) | Perturbation | Shapley values: the unifying theory for attribution |
| 7 | [Fong & Vedaldi 2017, Meaningful Perturbation](https://arxiv.org/abs/1704.03296) | Perturbation | Learns the deletion mask, which is a short step from counterfactuals |
| 8 | [Covert et al. 2020, Explaining by Removing](https://arxiv.org/abs/2011.14878) | Perturbation (theory) | Unifies 25 removal-based methods |
| 9 | [Wachter et al. 2017, Counterfactual Explanations w/o Opening the Black Box](https://arxiv.org/abs/1711.00399) | Counterfactual | The CF objective everyone still optimizes |
| 10 | [Kim et al. 2017, TCAV](https://arxiv.org/abs/1711.11279) | Concept | Concept activation vectors |
| 11 | [Koh et al. 2020, Concept Bottleneck Models](https://arxiv.org/abs/2007.04612) | Concept | Concepts as an architectural layer |
| 12 | [Mothilal et al. 2020, Unifying Feature Attribution and Counterfactuals](https://arxiv.org/abs/2011.04917) | Overlap | Formal bridge between attribution and CFs. Best single paper for the merge discussion |
| (+) | [Krishna et al. 2022, The Disagreement Problem](https://arxiv.org/abs/2202.01602) | Overlap | Different methods give different answers for the same input. Motivates the whole meeting |

## Member 1: Perturbation (vertical)
- [Zeiler & Fergus 2013, Occlusion](https://arxiv.org/abs/1311.2901)
- [Petsiuk et al. 2018, RISE](https://arxiv.org/abs/1806.07421)
- [Fong et al. 2019, Extremal Perturbations](https://arxiv.org/abs/1910.08485)
- [Hooker et al. 2018, ROAR benchmark](https://arxiv.org/abs/1806.10758) (also evaluates gradient methods)
- [Fel et al. 2023, Holistic concept extraction + importance](https://arxiv.org/abs/2306.07304) (perturbation applied to concepts, overlaps with Member 3)
- [UnCLE 2024, Unified Concept-Level Explanations](https://arxiv.org/abs/2410.12439) (lifts perturbation methods to concept attributions, sufficient conditions and CFs)

## Member 2: Gradient (vertical)
- [SmoothGrad 2017](https://arxiv.org/abs/1706.03825)
- [DeepLIFT 2017](https://arxiv.org/abs/1704.02685)
- [Ancona et al. 2017, Unified view of gradient attribution](https://arxiv.org/abs/1711.06104)
- [Jain & Wallace 2019, Attention is not Explanation](https://arxiv.org/abs/1902.10186) (relevant to ViTs)
- Note: gradient CFs collapse into adversarial examples ([Pawelczyk 2021](https://arxiv.org/abs/2106.09992)). This is the main overlap with Member 3.

## Member 3 (me): Counterfactual / Concept (vertical)

**Classic CF (mostly tabular)**
- [DiCE 2019, diverse CFs](https://arxiv.org/abs/1905.07697)
- [CEM 2018, pertinent negatives](https://arxiv.org/abs/1802.07623)
- [Van Looveren 2019, prototype-guided CFs](https://arxiv.org/abs/1907.02584)
- [FACE 2019, feasible paths](https://arxiv.org/abs/1909.09369)
- Surveys: [Verma et al.](https://arxiv.org/abs/2010.10596), [Karimi et al. recourse](https://arxiv.org/abs/2010.04050), [Robust CF survey 2024](https://arxiv.org/abs/2402.01928)
- [Pawelczyk 2021, CFs vs adversarial examples](https://arxiv.org/abs/2106.09992)

**Visual CFs (GAN → diffusion → flow matching)**
- [Goyal 2019, Counterfactual Visual Explanations](https://arxiv.org/abs/1904.07451)
- [Singla 2019, Progressive Exaggeration](https://arxiv.org/abs/1911.00483)
- [StylEx 2021](https://arxiv.org/abs/2104.13369)
- [DiME 2022](https://arxiv.org/abs/2203.15636), [DVCE 2022](https://arxiv.org/abs/2210.11841)
- [Region-constrained VCE (RCSB) 2024](https://arxiv.org/abs/2410.12591)
- [SCE, desiderata-driven VCEs 2025](https://arxiv.org/abs/2506.14698), [SCE-LITE-HQ 2026](https://arxiv.org/abs/2603.17048)
- [LeapFactual 2025 (flow matching)](https://arxiv.org/abs/2510.14623), [CounterFlow 2026](https://arxiv.org/abs/2610.35679), [CLEAR 2026](https://arxiv.org/abs/2610.23577), [FiRe 2026](https://arxiv.org/abs/2608.08664)
- [MaskDiME 2026 (30× faster, uses attribution masks)](https://arxiv.org/abs/2602.18792)
- [Latent-diffusion CFs from visual explanations 2025](https://arxiv.org/abs/2504.09202) (Grad-CAM-style map, then CF: a gradient × CF overlap)
- [Counterfactual Attacks 2025, unifies image CFs and attributions](https://arxiv.org/abs/2504.15479)
- [Mirror-CFE 2025, CFs in the classifier's own feature space](https://arxiv.org/abs/2509.16822)
- [MACE 2026, CFs for CLIP zero-shot](https://arxiv.org/abs/2609.37638)

**Concept-based**
- [ACE 2019, automatic concepts](https://arxiv.org/abs/1902.03129), [CRAFT 2022](https://arxiv.org/abs/2211.10154)
- [ProtoPNet 2018](https://arxiv.org/abs/1806.10574)
- [Concept Embedding Models 2022](https://arxiv.org/abs/2209.09056), [Post-hoc CBM 2022](https://arxiv.org/abs/2205.15480), [Label-free CBM 2023](https://arxiv.org/abs/2304.06129)
- Critiques: [Leakage, Mahinpei 2021](https://arxiv.org/abs/2106.13314), [Do CBMs learn as intended?](https://arxiv.org/abs/2105.04289)
- [Causally Reliable CBMs 2025](https://arxiv.org/abs/2503.04363)

**Counterfactual × Concept (the frontier I care about most)**
- [CCE 2021, conceptual counterfactuals](https://arxiv.org/abs/2106.12723)
- [CounterNet 2021, prediction and CF trained end-to-end (tabular)](https://arxiv.org/abs/2109.07557)
- [CF-CBM 2024, counterfactual CBMs](https://arxiv.org/abs/2402.01408)
- [GdVAE 2024, self-explainable model with closed-form CFs](https://arxiv.org/abs/2409.12952)
- [CoLa-DCE 2024, concept-guided latent diffusion CFs](https://arxiv.org/abs/2406.01649)
- [V-CECE 2025, CFs via conceptual edits](https://arxiv.org/abs/2509.16567)
- [C-VCE 2026, CBM built into the diffusion model](https://arxiv.org/abs/2607.22544)
- [DDxBasis 2026, CBM on frozen foundation encoder + CF edits](https://arxiv.org/abs/2611.33358)
