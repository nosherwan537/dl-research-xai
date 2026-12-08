# Handoff: Gap C research project

## ▶ CURRENT STATE (2026-12-09, 01:15 PKT): read this first
**Owner's standing instructions:**
- Run all work on the **personal** Claude account.
- Work chunk by chunk (C0–C6). After each chunk passes its gate:
  1. Commit and push to `origin main` (private repo; pushing is approved).
  2. Update the progress artifact.
  3. Report to the owner.

**⏸ PAUSED after C2 (owner, 2026-12-09):** do **not** start or launch C3 until the owner confirms that the teammates are on the same page.

| Chunk | Status | Where |
|---|---|---|
| C0 real-CelebA pipeline | ✅ passed | `research/milestones/c0/` |
| C1 FastDiME on DiME DDPM, 250 images, 7 guides | ✅ passed | `research/milestones/c1/` |
| C2 zoo, δ = CF − null, renderability, blond ρ 0.99/1.0, mask ablation, cascade | ✅ **passed 4/4** | `research/milestones/c2/RESULTS.md`, `run1/` |
| C3 ACE + DiME subset + oracle attribute vectors | ⏸ draft design for team review | `research/milestones/c3/DESIGN.md` (code not started in repo) |
| C4 256 px + LDCE/TIME · C5 full runs/stats · C6 paper | later | `research/05-project-plan.md` |

**C2 in one line.** FastDiME listens to the classifier:
- S: twins ≈ 1 < same-task controls 1.3 < planted shortcuts 1.45–1.73 (graded by ρ) < single-cause / random classifiers 3–4.
- But it **cannot create** the red marker (`marker_det` validity 6.8 %) and barely creates blond hair (`blond_clf` adds blond in 4.4 %).
- So C1's 0 % marker rate is "can't", not "won't". Relative to `blond_clf`, the blond shortcut is fully reflected.

**C2 incident.** The generation run finished all 48 tasks, then hit a CUDA OOM in the metrics cell. Recovery:
- the outputs were frozen into the private dataset `nosherwantahir/gapc-c2-run1`;
- kernel `gapc-c2-metrics` (METRICS_ONLY) recomputed the metrics;
- the OOM and checkpoint-loading bugs are fixed in the C2 source.

**When resuming C3:**
- take the C2 models and CFs from the dataset `gapc-c2-run1`;
- C0/C1 come from their kernels;
- **Kaggle refuses an errored kernel as a `kernel_source`.**

**Kaggle:**
- Account `nosherwantahir`. The CLI is `~/.local/kaggle-venv/bin/kaggle`, authenticated with the env var `KAGGLE_API_TOKEN` (the token is stored outside the repo; never commit it).
- **Never set `machine_shape`.**
- There is no CLI command to cancel a running kernel.
- About 30 GPU h/week and 12 h per session. About 14.5 h used this week (to 2026-12-09).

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
