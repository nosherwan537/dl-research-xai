# Revision plan after the external review (2026-12-23)

Input: an AI-written review of the paper (score 72/100, "weak reject" at top venues, "do not restart, strengthen validation and generality").
Everything below was checked against `paper/main.tex`, Ammer's branch `c5-wpb-controls` (run 2), and primary web sources.

## 1. Is the review right? (verified)

**About our paper: accurate.** Every number it quotes matches `main.tex` or run 2:
removal n (FastDiME 100, ACE 60 with 0 % removed, DiME 24), blond R 1.28 / 1.55 / 1.88, DiME `p = 0.16`,
TIME 600×8 vs 3,000×64 (= 40× fewer samples), Grad-CAM placebo 0.80–1.26 vs our pre-set band [0.8, 1.25],
paste flip "about 80 %" (zoo table) vs 62 % (ablation, different denominator), and the 0/24 → 12 % binomial bound.

**Its strongest point is our own run-2 result.** Accuracy-matched non-cheating classifiers (ρ 0.5, about 80 % accuracy)
get S = 7.7 (ACE) and 2.7–2.8 (FastDiME), *higher* than the real cheater (2.8 / 1.7).
So S measures "different decision function", not "cheating". Seed replicates at ρ 0.5 / 0.9 reproduce run 1.

**Literature: mostly correct, three fixes.** Bender et al. is titled "Towards Desiderata-Driven Design of Visual Counterfactual Explainers"
(Pattern Recognition 174, 2026). MaskDiME (arXiv 2602.18792) was accepted at CVPR 2026, and C-VCE (arXiv 2607.22544) at xAI 2026; neither is just a preprint.
"Explanations or Attacks?" (Masłowski, Figueiredo, Śmieja, arXiv 2612.04682, 2 Dec 2026) exists and is the closest new competitor.
We found no paper that swaps the classifier to test diffusion counterfactuals. The closest prior work is the RandomNet result of Vaeth et al. 2023 (XKDD workshop at ECML).

**Venues: correct, two additions.** xAI 2027 is in Bari, 7–9 July 2027, with full papers due **1 Feb 2027**
(Springer CCIS, 16–20 pages). Its special session "Technical Evaluation of Explanations: Then, Now and Next" names planted features, sanity checks,
counterfactual validity and negative results. ICCV 2027's deadline is **11 Mar** (enrol by 4 Mar). ICIP 2027 is due **31 Mar** (5 + 1 pages).
IJCAI (11 Jan) and ICML (22 Jan) are too close. Check xAI's rule on dual submission before also sending to ICCV or ICIP.

## 2. Target

- **Phase 1, now to 25 Jan, submit to xAI 2027 on 1 Feb.** Fix the claims, validate S/R, control budgets, add seeds. No new domain is needed for this venue.
- **Phase 2, Feb to Mar, an extended version** with a second domain and architecture, for ICCV (11 Mar) or a journal (Pattern Recognition, CVIU). Choose this depending on xAI's dual-submission rule.

## 3. Member division

### M1: Moazzam (metrics and statistics). No GPU needed for most of this.
| # | Task | Done when |
|---|---|---|
| M1.1 | **Validate S/R with known answers**, using the stored δ maps: (a) a classifier-independent edit (two null runs with different seeds), which should give S ≈ 1; (b) random edits of equal size; (c) an "ideal shortcut editor", where the square is pasted into δ, which should give high S and high SDR; (d) non-semantic noise edits; (e) correct-feature edits. | A table showing where each known case lands on S, R and SDR |
| M1.2 | Report **absolute distances** next to the ratios, and write down the rule for zero or near-zero denominators (the RISE case). | Columns added to the main table |
| M1.3 | **Bootstrap over classifier seeds** as well as images (hierarchical), using Ammer's 3-seed arms. | CIs that include seed variation |
| M1.4 | Text fixes: the Holm families, the sign-flip assumptions, the Grad-CAM placebo (1.26 > 1.25, so state it), the two flip-rate definitions (80 % vs 62 %), and "p = 0.16 is not equivalence". | Paragraphs sent to M3 |

### M2: Ammer (classifier zoo, RTX 3090)
| # | Task | Done when |
|---|---|---|
| M2.1 | Merge run 2 (`c5-wpb-controls`) into main through a PR. | Merged |
| M2.2 | **Twins of the weak recipe:** 3 seeds of `lowacc_data`. Is S near 1 against its *own* twins? This tests whether the twin yardstick is the problem. | S of each weak control against weak twins |
| M2.3 | The weakening recipe not yet tried: **label noise** to reach about 80 % accuracy (ρ 0.5). | One more weak control with S and R |
| M2.4 | **3 seeds of the main classifiers** (`planted_marker`, blond shortcut, `attr_ctrl_hi`), with FastDiME 250 and ACE 60, run on the same 3090. | Main S/R with seed spread |
| M2.5 | Turn the **intervention test** into a reported check for the whole zoo: own patch, grey patch, opposite corner. It separates cheaters from weak models, which S cannot do. | Table and one paragraph |
| M2.6 (phase 2) | A **second architecture** (ViT-S or ConvNeXt-T) for the 128 px zoo. | Accuracy and paste-flip sanity checks, then FastDiME and ACE S/R |

### M3: Nosherwan (counterfactual methods, paper lead)
| # | Task | Done when |
|---|---|---|
| M3.1 | **Fixed-budget runs:** FastDiME and DiME at one fixed λ, with no adaptive 8 → 10 → 15 stopping, on the main classifiers (Kaggle). This separates end-to-end sensitivity from content sensitivity. We already have λ = 8 and 60 on 60 images; extend this to 250. | Table comparing end-to-end S with fixed-budget S |
| M3.2 | **Reframe the paper:** S/R measure "decision-function sensitivity", not shortcut detection. Define faithfulness, sufficiency, shortcut recovery and completeness separately, and pair S with the intervention test. Add run 2 honestly. Cut the engineering section. | New abstract, contributions and discussion |
| M3.3 | **Related work:** Masłowski 2026, Vaeth 2023 (RandomNet), Hedström 2024, V-CECE (NeurIPS 2025), MaskDiME (CVPR 2026), C-VCE (xAI 2026), Bender (PR 2026). Drop any "first to show valid CFs can mislead" wording. | Section rewritten |
| M3.4 | Convert to **Springer LNCS** for xAI (16–20 pages), and move the extra ablations to an appendix. | PDF ready by 28 Jan |
| M3.5 | LDCE and TIME: **narrow the claims** to the reduced settings (phase 1), and raise n to 100 or more if Kaggle time allows (phase 2). | Claims match the evidence |
| M3.6 (phase 2) | **Second domain** with FastDiME and ACE. First find one with a public pretrained diffusion model these methods support (to verify, e.g. ImageNet-based setups or Waterbirds), then plant a marker shortcut. | Main S/R and creation/removal on the new domain |

### All three
- By 10 Jan: M1.1, M2.1–M2.3, M3.1 started.
- By 20 Jan: all phase-1 results are in, and we decide what the new results allow us to claim.
- By 28 Jan: full draft read by all three. By 1 Feb: submit.
- Decide whether the repo goes public at submission (reviewers could not check it: "reproducibility 55").

## 4. What the paper can still claim
1. Responding is not showing: S > 1 but the square is never drawn. This **holds**.
2. Creation vs removal: they can erase the square but not draw it. This **holds**.
3. LDCE's free mode ignores the classifier, and TIME reacts to edit strength. This **holds**.
4. "S rises with shortcut strength." This holds **only among well-trained classifiers on the same recipe**. A weaker or differently trained classifier also raises S, so S needs the intervention test next to it.
