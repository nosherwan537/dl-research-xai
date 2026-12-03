# Reading list: T-model split

Base papers (★) are the ~12 everyone should skim, so the Sunday meeting has shared vocabulary.
Everything else is the vertical bar of the T for the member who owns that pillar.
Abstracts for all of these are in `raw/*.json` (pulled from arXiv on 2026-12-03).

**Venue tags** (checked 2026-12-03): DBLP first, Google Scholar as cross-check; arXiv notes, OpenReview, Crossref and venue sites where DBLP had nothing.
"arXiv preprint only" means no published version was found. † = not Scholar-verified (Scholar showed a CAPTCHA after 57 of 65).
- FiRe is listed on the BMVC 2026 proceedings page; C-VCE is in Springer CCIS (Crossref). DBLP lists both only as CoRR so far. MaskDiME is CVPR 2026 in DBLP.
- CLEAR: authors say "Accepted to WACV 2027" (arXiv note), no independent confirmation. Margeloiu: authors say ICLR 2021 Workshop on Responsible AI, not confirmed. DDxBasis: not found in DBLP or OpenReview.
- SCE-LITE-HQ: OpenReview says "Decision pending for TMLR". CounterFlow: ICLR 2027 submission. UnCLE: earlier title ConLUX; OpenReview shows "Concept-Based Local Unified Explanations", same first author, rejected at ICLR 2026.
- CoLa-DCE: ICLR 2025 rejected it; a retitled version, "Concepts Guide and Explain Diffusion Visual Counterfactuals", is in CEUR-WS Vol-4017 (DBLP: xAI 2025). Cite that version. Calling it late-breaking is inferred from the CEUR volume.
- Mahinpei is a (non-archival) ICML workshop paper, listed on icml.cc. Simonyan: DBLP lists ICLR 2014 without separating the workshop track, which it is usually cited as.
- Wachter: law journal (per arXiv and Scholar; DBLP only has CoRR). Karimi: published as "Contrastive Explanations and Consequential Recommendations". Grad-CAM also appeared in IJCV 2020, DiME in CVIU 2024.

## ★ Shared base (everyone skims these, ~12)

| # | Paper | Pillar | Why everyone needs it |
|---|---|---|---|
| 1 | [Simonyan et al. 2013, Saliency maps](https://arxiv.org/abs/1312.6034) `[ICLR 2014]` | Gradient | The origin of "explain with ∂y/∂x" |
| 2 | [Sundararajan et al. 2017, Integrated Gradients](https://arxiv.org/abs/1703.01365) `[ICML 2017]` | Gradient | Axioms (completeness, sensitivity) that the other pillars get judged against |
| 3 | [Selvaraju et al. 2016, Grad-CAM](https://arxiv.org/abs/1610.02391) `[ICCV 2017]`† | Gradient | Most-used CNN heatmap |
| 4 | [Adebayo et al. 2018, Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) `[NeurIPS 2018]` | Gradient (critique) | Shows many maps ignore the model. This is the faithfulness problem in one paper |
| 5 | [Ribeiro et al. 2016, LIME](https://arxiv.org/abs/1602.04938) `[KDD 2016]` | Perturbation | Local surrogate models |
| 6 | [Lundberg & Lee 2017, SHAP](https://arxiv.org/abs/1705.07874) `[NeurIPS 2017]` | Perturbation | Shapley values: the unifying theory for attribution |
| 7 | [Fong & Vedaldi 2017, Meaningful Perturbation](https://arxiv.org/abs/1704.03296) `[ICCV 2017]` | Perturbation | Learns the deletion mask, which is a short step from counterfactuals |
| 8 | [Covert et al. 2020, Explaining by Removing](https://arxiv.org/abs/2011.14878) `[JMLR 2021]` | Perturbation (theory) | Unifies 25 removal-based methods |
| 9 | [Wachter et al. 2017, Counterfactual Explanations w/o Opening the Black Box](https://arxiv.org/abs/1711.00399) `[Harvard J. Law & Tech. 2018]` | Counterfactual | The CF objective everyone still optimizes |
| 10 | [Kim et al. 2017, TCAV](https://arxiv.org/abs/1711.11279) `[ICML 2018]` | Concept | Concept activation vectors |
| 11 | [Koh et al. 2020, Concept Bottleneck Models](https://arxiv.org/abs/2007.04612) `[ICML 2020]`† | Concept | Concepts as an architectural layer |
| 12 | [Mothilal et al. 2020, Unifying Feature Attribution and Counterfactuals](https://arxiv.org/abs/2011.04917) `[AIES 2021]` | Overlap | Formal bridge between attribution and CFs. Best single paper for the merge discussion |
| (+) | [Krishna et al. 2022, The Disagreement Problem](https://arxiv.org/abs/2202.01602) `[TMLR 2024]` | Overlap | Different methods give different answers for the same input. Motivates the whole meeting |

## Member 1: Perturbation (vertical)
- [Zeiler & Fergus 2013, Occlusion](https://arxiv.org/abs/1311.2901) `[ECCV 2014]`†
- [Petsiuk et al. 2018, RISE](https://arxiv.org/abs/1806.07421) `[BMVC 2018]`
- [Fong et al. 2019, Extremal Perturbations](https://arxiv.org/abs/1910.08485) `[ICCV 2019]`
- [Hooker et al. 2018, ROAR benchmark](https://arxiv.org/abs/1806.10758) `[NeurIPS 2019]` (also evaluates gradient methods)
- [Fel et al. 2023, Holistic concept extraction + importance](https://arxiv.org/abs/2306.07304) `[NeurIPS 2023]` (perturbation applied to concepts, overlaps with Member 3)
- [UnCLE 2024, Unified Concept-Level Explanations](https://arxiv.org/abs/2410.12439) `[arXiv preprint only]` (lifts perturbation methods to concept attributions, sufficient conditions and CFs)

## Member 2: Gradient (vertical)
- [SmoothGrad 2017](https://arxiv.org/abs/1706.03825) `[arXiv preprint only]`
- [DeepLIFT 2017](https://arxiv.org/abs/1704.02685) `[ICML 2017]`
- [Ancona et al. 2017, Unified view of gradient attribution](https://arxiv.org/abs/1711.06104) `[ICLR 2018]`
- [Jain & Wallace 2019, Attention is not Explanation](https://arxiv.org/abs/1902.10186) `[NAACL 2019]` (relevant to ViTs)
- Note: gradient CFs collapse into adversarial examples ([Pawelczyk 2021](https://arxiv.org/abs/2106.09992) `[AISTATS 2022]`†). This is the main overlap with Member 3.

## Member 3 (me): Counterfactual / Concept (vertical)

**Classic CF (mostly tabular)**
- [DiCE 2019, diverse CFs](https://arxiv.org/abs/1905.07697) `[FAT* 2020]`
- [CEM 2018, pertinent negatives](https://arxiv.org/abs/1802.07623) `[NeurIPS 2018]`
- [Van Looveren 2019, prototype-guided CFs](https://arxiv.org/abs/1907.02584) `[ECML PKDD 2021]`
- [FACE 2019, feasible paths](https://arxiv.org/abs/1909.09369) `[AIES 2020]`
- Surveys: [Verma et al.](https://arxiv.org/abs/2010.10596) `[ACM Computing Surveys 2024]`, [Karimi et al. recourse](https://arxiv.org/abs/2010.04050) `[ACM Computing Surveys 2023]`, [Robust CF survey 2024](https://arxiv.org/abs/2402.01928) `[IJCAI 2024]`
- [Pawelczyk 2021, CFs vs adversarial examples](https://arxiv.org/abs/2106.09992) `[AISTATS 2022]`†

**Visual CFs (GAN → diffusion → flow matching)**
- [Goyal 2019, Counterfactual Visual Explanations](https://arxiv.org/abs/1904.07451) `[ICML 2019]`
- [Singla 2019, Progressive Exaggeration](https://arxiv.org/abs/1911.00483) `[ICLR 2020]`
- [StylEx 2021](https://arxiv.org/abs/2104.13369) `[ICCV 2021]`
- [DiME 2022](https://arxiv.org/abs/2203.15636) `[ACCV 2022]`, [DVCE 2022](https://arxiv.org/abs/2210.11841) `[NeurIPS 2022]`
- [Region-constrained VCE (RCSB) 2024](https://arxiv.org/abs/2410.12591) `[ICLR 2025]`
- [SCE, desiderata-driven VCEs 2025](https://arxiv.org/abs/2506.14698) `[Pattern Recognition 2026]`, [SCE-LITE-HQ 2026](https://arxiv.org/abs/2603.17048) `[arXiv preprint only]`
- [LeapFactual 2025 (flow matching)](https://arxiv.org/abs/2510.14623) `[NeurIPS 2025]`, [CounterFlow 2026](https://arxiv.org/abs/2610.35679) `[arXiv preprint only]`, [CLEAR 2026](https://arxiv.org/abs/2610.23577) `[venue: unverified]`†, [FiRe 2026](https://arxiv.org/abs/2608.08664) `[BMVC 2026]`
- [MaskDiME 2026 (30× faster, uses attribution masks)](https://arxiv.org/abs/2602.18792) `[CVPR 2026]`
- [Latent-diffusion CFs from visual explanations 2025](https://arxiv.org/abs/2504.09202) `[WACV 2025]` (Grad-CAM-style map, then CF: a gradient × CF overlap)
- [Counterfactual Attacks 2025, unifies image CFs and attributions](https://arxiv.org/abs/2504.15479) `[arXiv preprint only]`
- [Mirror-CFE 2025, CFs in the classifier's own feature space](https://arxiv.org/abs/2509.16822) `[ICCV 2025]`
- [MACE 2026, CFs for CLIP zero-shot](https://arxiv.org/abs/2609.37638) `[arXiv preprint only]`

**Concept-based**
- [ACE 2019, automatic concepts](https://arxiv.org/abs/1902.03129) `[NeurIPS 2019]`, [CRAFT 2022](https://arxiv.org/abs/2211.10154) `[CVPR 2023]`
- [ProtoPNet 2018](https://arxiv.org/abs/1806.10574) `[NeurIPS 2019]`
- [Concept Embedding Models 2022](https://arxiv.org/abs/2209.09056) `[NeurIPS 2022]`, [Post-hoc CBM 2022](https://arxiv.org/abs/2205.15480) `[ICLR 2023]`, [Label-free CBM 2023](https://arxiv.org/abs/2304.06129) `[ICLR 2023]`
- Critiques: [Leakage, Mahinpei 2021](https://arxiv.org/abs/2106.13314) `[ICML 2021 Workshop]`, [Do CBMs learn as intended?](https://arxiv.org/abs/2105.04289) `[venue: unverified]`†
- [Causally Reliable CBMs 2025](https://arxiv.org/abs/2503.04363) `[NeurIPS 2025]`

**Counterfactual × Concept (the frontier I care about most)**
- [CCE 2021, conceptual counterfactuals](https://arxiv.org/abs/2106.12723) `[ICML 2022]`
- [CounterNet 2021, prediction and CF trained end-to-end (tabular)](https://arxiv.org/abs/2109.07557) `[KDD 2023]`
- [CF-CBM 2024, counterfactual CBMs](https://arxiv.org/abs/2402.01408) `[ICLR 2025]`
- [GdVAE 2024, self-explainable model with closed-form CFs](https://arxiv.org/abs/2409.12952) `[ECCV 2024]`
- [CoLa-DCE 2024, concept-guided latent diffusion CFs](https://arxiv.org/abs/2406.01649) `[xAI 2025 late-breaking]`†
- [V-CECE 2025, CFs via conceptual edits](https://arxiv.org/abs/2509.16567) `[NeurIPS 2025]`
- [C-VCE 2026, CBM built into the diffusion model](https://arxiv.org/abs/2607.22544) `[xAI 2026]`
- [DDxBasis 2026, CBM on frozen foundation encoder + CF edits](https://arxiv.org/abs/2611.33358) `[venue: unverified]`†
