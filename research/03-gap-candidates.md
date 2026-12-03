# Candidate architectural gaps (to bring to the Sunday meeting)

These are hypotheses from the counterfactual/concept side, backed by the 2024–2026 literature.
Each one needs Member 1 and Member 2 to confirm or kill it from their side.

---

## Gap A (strongest): single-pass, concept-grounded, *faithful* visual counterfactuals for ViT / foundation backbones

**The gap.** Today you can pick only two of the following:
- **Image-level CFs** (diffusion/flow VCEs: DiME → CLEAR/FiRe)
- **Intrinsic / faithful by construction** (CounterNet, CF-CBM, GdVAE)
- **Fast** (a single forward pass)
- **Concept-level semantics without concept labels**
- **Modern backbones** (ViT, CLIP, foundation encoders)

| Method | Image CF | Intrinsic | Single pass | No concept labels | ViT/FM |
|---|---|---|---|---|---|
| DiME / DVCE / ACE | ✓ | ✗ | ✗ | ✓ | ✗ |
| CLEAR / FiRe / CounterFlow (2026) | ✓ | ✗ | ~ | ✓ | ✗ |
| CounterNet | ✗ (tabular) | ✓ | ✓ | n/a | ✗ |
| CF-CBM | ✗ (concept-space only) | ✓ | ✓ | ~ (LF-CBM pseudo-labels) | ~ (frozen CLIP) |
| GdVAE | ✓ (small images) | ✓ | ✓ | ✓ | ✗ |
| C-VCE (May 2026) | ✓ | ✓ | ✗ (full DDPM) | ✗ (CelebA attributes) | ✗ |
| DDxBasis (Nov 2026) | partial | ✓ | ? | ? | ✓ |

**A possible architecture to propose.** A frozen ViT/foundation encoder with:
1. A **label-free concept bottleneck** (concepts from a sparse autoencoder or CLIP text, not human labels).
2. A **counterfactual head** that predicts the minimal concept flip toward a target class in one pass (CF-CBM style).
3. A **lightweight one-step decoder** (consistency/flow-distilled) conditioned on the *classifier's own tokens*, so the rendered edit comes from the model's representation and not a separate generator's prior. This addresses Mirror-CFE's and CLEAR's faithfulness critique.

**Why it's a real gap.** C-VCE (the closest work) lists "slow DDPM" and "fixed dataset concepts" as its own future work. CF-CBM lists "needs concept annotators" and "inherits CBM leakage". Nobody combines the three pieces on a ViT.

**What I need from teammates.**
- Gradient (M2): can attention or gradient attribution in ViTs reliably localize *where* the decoder should edit? (MaskDiME and MACE suggest yes for CNNs/CLIP.)
- Perturbation (M1): can perturbation-based fidelity metrics (deletion/insertion, ROAR) test whether our CFs are faithful?

---

## Gap B: cross-family explanation consistency, by construction

**The gap.** For the same image, Grad-CAM, SHAP/RISE and a CF disagree ([Disagreement Problem](https://arxiv.org/abs/2202.01602)). Unification papers exist (Mothilal 2020, Covert 2020, UnCLE 2024, Counterfactual Attacks 2025), but they are post-hoc frameworks and theory, **not architectures**. No model guarantees that its attribution map, its concept importances and its CF are mutually consistent (for example, the CF only edits regions the attribution ranks high, and a perturbation of those regions flips the prediction).

**Possible contribution.** An architecture or training regularizer where the three explanation types are derived from one shared object (for example, the concept bottleneck plus the CF delta), with a "consistency score" as a new evaluation metric. This is the natural place where all three members' work merges, which makes it a good team project.

---

## Gap C: is a generative CF explaining the model, or the generator?

**The gap.** There is no standard metric that separates the *classifier-attributable* part of a CF edit from the *generator-prior* part. CLEAR measures the guidance conflict but uses it to fix sampling, not to evaluate faithfulness.

**Possible contribution (analysis paper, cheaper).** Swap the classifier while keeping the generator fixed: a faithful CF method should change its edits; an unfaithful one won't. This is a model-randomization test in the spirit of Adebayo's *Sanity Checks*, adapted to CFs. Direct overlap with Member 2's critique literature. MACE (2026) has a related finding: small edits tend to be model-specific, large ones transfer across models.

---

## Gap D (smaller): leakage inside counterfactual concept models
CBM leakage is well documented, and CF-CBM / C-VCE build CFs on CBMs. Nobody has measured whether counterfactual concept flips work through leaked information. This is a clean empirical study and could also be one experimental section of Gap A.

---

## Proposed agenda for Sunday
1. Each member spends 5 min on the pillar timeline and the top 2–3 limitations from their vertical.
2. Map limitations onto the overlap table (CF ↔ gradient localizer, CF ↔ perturbation fidelity).
3. Pressure-test Gaps A–D: Is it novel? Can we build it with our compute (frozen backbone + small heads = feasible)? Can we evaluate it?
4. Pick one primary gap and one fallback.

## Feasibility note
Gap A with a **frozen** encoder (CLIP ViT-B/16 or DINOv2) plus small trainable heads and a distilled decoder fits student compute. Datasets with concept labels for validation: CUB-200, CelebA. Label-free test: CIFAR-10, ImageNet subset. Gaps C and D are mostly evaluation and need even less compute.
