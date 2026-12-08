# Handoff: XAI literature review (continue on Mac)

**Paste this whole file as the first message in a new T3 thread on the Mac**, with the `research/` folder copied into the project.

## Project
DL course research project, 3 members, T-model split: M1 Perturbation, M2 Gradient, **M3 (me) Counterfactual/Concept**.
Everyone gets an overview of all three pillars; each member goes deep on their own. Team meeting planned for Sunday 2026-12-06 to merge findings and pick an **architectural gap**.

## Done so far (on nosher-vps)
- Pulled metadata and abstracts for about 75 papers from the arXiv API → `research/raw/*.json`
  (`cf_concept.json`, `perturb_grad.json` = base papers; `recent*.json` = 2024–2026 search hits).
- Read the full text of C-VCE (arXiv 2607.22544) and CF-CBM (2402.01408).
- Wrote:
  - `01-reading-list.md`: 12 shared base papers (★) + each member's vertical list
  - `02-counterfactual-deep-dive.md`: CF evolution (tabular → GAN → diffusion → flow matching → concept/intrinsic), open problems, overlaps
  - `03-gap-candidates.md`: Gaps A–D + Sunday agenda
    - **A (strongest):** single-pass, label-free-concept, faithful-by-construction *image* counterfactuals on a frozen ViT/foundation encoder (closest: C-VCE 2026, CF-CBM, GdVAE, DDxBasis 2026)
    - **B:** cross-family consistency (attribution, concepts and CF derived from one shared object)
    - **C:** test whether a generative CF explains the classifier or the generator (classifier-swap sanity check)
    - **D:** leakage inside counterfactual concept models

## Venue check (done) and project lock
The user wants the review grounded in **peer-reviewed** papers, not just arXiv preprints.
- Everything read so far was the arXiv version.
- From the VPS: Google Scholar blocks the AWS IP (captcha even in a real browser), DBLP's Anubis bot check fails in headless Chromium, and Semantic Scholar's API returns 429. **OpenReview API works.**
- Partial verified results (OpenReview): CF-CBM = **ICLR 2025** (not ICML 2024 as I first said), CounterNet = KDD 2023, Verma CF survey = ACM Computing Surveys 2024.
- The "PREPRINT ONLY" results from that run are **invalid** (DBLP calls failed). For example, CBM (ICML 2020) and TCAV (ICML 2018) are definitely published.

### Next steps
**Project LOCKED (team meeting, 2026-12-06): Gap C, classifier-swap sanity check for diffusion VCEs.**

1. ✅ **Done (2026-12-03):** venues checked and tagged in `01-reading-list.md`.
2. ✅ **Done (2026-12-06): novelty check** in `04-novelty-check.md`. Idea C is the most open; A is mostly taken; B-img is incremental.
3. ✅ **Done (2026-12-08): project plan** in `05-project-plan.md`. It covers the RQ, H1/H2, the three arms, metrics, verified method repos, the M1/M2/M3 task split, a 12-week timeline, risks, venues and the definition of done.
4. ✅ **Done (2026-12-08): starter notebook** `notebooks/00_classifier_swap_sanity_check.ipynb`, with a README at `notebooks/README.md`. It runs clean in smoke mode on CPU.
5. **Now (Week 1–2):**
   - Everyone runs the smoke notebook.
   - M2 trains the baseline and the planted ρ=0.99 model at 128 px.
   - M3 wires up the FastDiME wrapper (https://github.com/ppegiosk/FastDiME_CelebA) on 5 images.
   - M1 picks the oracle (DiME's released one) and unit-tests the metrics.
6. Before writing, read Väth 2023 (2308.06100) Table 3, FastDiME's planted-shortcut setup, and Binder 2023. Re-run the arXiv scoop check in Weeks 4 and 10.

## Gotchas
- Never run `pkill -f <pattern>` inside the same shell command that contains the pattern: it kills itself.
- arXiv API: use `https://export.arxiv.org/api/query`, sleep about 3s between calls.
