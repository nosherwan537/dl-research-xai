# Handoff: Gap C research project

## ▶ CURRENT STATE (2026-12-09): read this first
**Owner's standing instructions:**
- Run all work on the **personal** Claude account.
- Work chunk by chunk (C0–C6). After each chunk passes its gate:
  1. Commit and push to `origin main` (private repo; pushing is approved).
  2. Update the progress artifact.
  3. Report to the owner, then continue straight into the next chunk.
- Stop only when results are bad or something is blocked. Research the cause thoroughly first, using subagents.

| Chunk | Status | Where |
|---|---|---|
| C0 real-CelebA pipeline | ✅ passed | `research/milestones/c0/` |
| C1 FastDiME on DiME DDPM, 250 images, 7 guides | ✅ passed | `research/milestones/c1/` (DESIGN.md, run1/) |
| C2 5 seed twins, null-subtracted edits, renderability controls, blond ρ 0.99/1.0, mask ablation, cascade + `random_scaled` | ⏳ **running on Kaggle**, started 2026-12-08 ~21:15 PKT, est. 5 h, cap 8 h | `notebooks/kaggle/c2_zoo_sensitivity/`, `research/milestones/c2/DESIGN.md` |
| C3 ACE + DiME subset + oracle attribute vectors | next | — |
| C4 256 px zoo + LDCE + TIME · C5 full runs/stats/ablations · C6 paper draft | later | plan: `research/05-project-plan.md` |

**C1 key findings (preliminary):**
- FastDiME flips every classifier by adding a smile.
- The red marker was added 0% of the time, even for the marker-planted model (pasting the marker flips that model 79% of the time).
- Blond-planted model: blond probability +0.045 vs baseline +0.028 (p<0.001), but blond was actually added only 4% of the time.
- A null run (no classifier) gives 94% of the guided edit size.

**Next actions:**
1. `kaggle kernels status nosherwantahir/gapc-c2-zoo-sensitivity`. When COMPLETE:

   `kaggle kernels output nosherwantahir/gapc-c2-zoo-sensitivity -p notebooks/kaggle/c2_zoo_sensitivity/output_run1 --file-pattern '\.(csv|log|json|txt|png|md)$'`
2. Check the `c2_gate` block in `results/run_summary.json`. Copy the results to `research/milestones/c2/run1/` (a folder named `results/` is gitignored), then commit and push.
3. Update the progress artifact https://claude.ai/artifact/Rokqy5x5vFvYuncGmuXscx. Source: `research/progress/progress.html`. Read the artifact first, then republish to the same URL.
4. Build C3 the same way the C1/C2 notebooks were built:
   - research first, recorded in `DESIGN.md`;
   - a new kernel `nosherwantahir/gapc-c3-...` with `kernel_sources` = the previous kernels;
   - a local smoke run with the repo `.venv`;
   - push to Kaggle, then commit.

**Kaggle:**
- Account `nosherwantahir`. The CLI is at `~/.local/kaggle-venv/bin/kaggle`.
- Authenticate with the env var `KAGGLE_API_TOKEN` (the token is stored outside the repo; never commit it).
- **Never set `machine_shape`**: a pinned T4 sat queued for 5 h.
- Limits: about 30 GPU h/week and 12 h per session.

---

## (Older) XAI literature review notes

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
