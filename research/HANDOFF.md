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

## Current task (unfinished): check which papers are actually *published*
The user wants the review grounded in **peer-reviewed** papers, not just arXiv preprints.
- Everything read so far was the arXiv version.
- From the VPS: Google Scholar blocks the AWS IP (captcha even in a real browser), DBLP's Anubis bot check fails in headless Chromium, and Semantic Scholar's API returns 429. **OpenReview API works.**
- Partial verified results (OpenReview): CF-CBM = **ICLR 2025** (not ICML 2024 as I first said), CounterNet = KDD 2023, Verma CF survey = ACM Computing Surveys 2024.
- The "PREPRINT ONLY" results from that run are **invalid** (DBLP calls failed). For example, CBM (ICML 2020) and TCAV (ICML 2018) are definitely published.

### Next steps
1. On the Mac (home IP + real Chrome), use the **browser-use CLI** with Google Scholar / DBLP to look up the venue for every paper in `01-reading-list.md`. Also useful: the Crossref API, OpenReview, PMLR, NeurIPS proceedings, CVF Open Access, ACL Anthology.
2. Tag each entry in `01-reading-list.md`: `[ICML 2020]` / `[preprint]`.
3. Re-check Gap A: its novelty argument currently relies on 2026 preprints (C-VCE, DDxBasis, CLEAR, FiRe, MaskDiME, MACE). Find out which are peer-reviewed, and look for *published* work that might already close the gap.
4. Re-rank the paper recommendations for M3 toward published work. Current top 5: Wachter 2017, Mothilal 2020 (unifying attribution and CF), DiME 2022, CF-CBM (ICLR 2025), C-VCE 2026 (preprint). Bonus: Adebayo Sanity Checks.
5. Optional: make a shareable page from `03-gap-candidates.md` for the Sunday meeting.

## Gotchas
- Never run `pkill -f <pattern>` inside the same shell command that contains the pattern: it kills itself.
- arXiv API: use `https://export.arxiv.org/api/query`, sleep about 3s between calls.
