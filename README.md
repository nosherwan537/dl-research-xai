<img src="assets/icon.svg" width="64" height="64" alt="">

# Gap C: classifier-swap sanity check for diffusion counterfactuals

DL course research project (3 members), aiming for a workshop paper.

**The question.** Diffusion counterfactual explanations (VCEs) show how to change an image so that a classifier changes its mind. But the edit comes from two places: the classifier *and* the diffusion model's idea of what a face looks like. We keep the diffusion model fixed and swap the classifier:
- a classifier with a **planted shortcut** (a red square, or blond hair);
- **seed twins**, which are the same classifier trained with a different random seed;
- **randomised** copies.

A faithful method should change its edits when the classifier changes in function, and only then.

## Start here

| What | Where |
|---|---|
| **Full plan**: question, hypotheses, the three arms, metrics, methods, task split, timeline, risks | [`research/05-project-plan.md`](research/05-project-plan.md) |
| **Current status, next steps, gotchas** | [`research/HANDOFF.md`](research/HANDOFF.md), section "▶ CURRENT STATE" |
| **Progress dashboard** (results so far, with charts) | [`research/progress/progress.html`](research/progress/progress.html): download and open in a browser. Also published as a private Claude artifact; ask Nosherwan for the link. |
| Why Gap C, and novelty check | [`research/03-gap-candidates.md`](research/03-gap-candidates.md), [`research/04-novelty-check.md`](research/04-novelty-check.md) |
| Literature review | [`research/01-reading-list.md`](research/01-reading-list.md), [`research/02-counterfactual-deep-dive.md`](research/02-counterfactual-deep-dive.md) |

## Status by chunk

| Chunk | What | Status | Docs and results |
|---|---|---|---|
| C0 | Real CelebA pipeline, classifier zoo, planted marker | ✅ done | [`research/milestones/c0/`](research/milestones/c0/) |
| C1 | FastDiME counterfactuals, 250 images, 7 classifiers | ✅ done | [`DESIGN`](research/milestones/c1/DESIGN.md), [`run1/`](research/milestones/c1/run1/) |
| C2 | 5 seed twins, null-subtracted edits, renderability controls, stronger shortcuts, randomisation | ✅ done (gate 4/4) | [`DESIGN`](research/milestones/c2/DESIGN.md), [**`RESULTS`**](research/milestones/c2/RESULTS.md), [`run1/`](research/milestones/c2/run1/) |
| C3 | ACE + DiME on the same generator, oracle attribute vectors, H1 across methods | ✅ done (gate 4/4) | [`DESIGN`](research/milestones/c3/DESIGN.md), [**`RESULTS`**](research/milestones/c3/RESULTS.md), [`run1/`](research/milestones/c3/run1/) |
| C4 | 256 px zoo, LDCE and TIME (prior-heavy methods) | ▶ design written, notebook next | [`c4/DESIGN.md`](research/milestones/c4/DESIGN.md) |
| C5 | Full runs, statistics, ablations | later | plan §8 |
| C6 | Paper draft | later | plan §10–11 |

Each chunk has a `DESIGN.md`, written *before* it runs, with the decisions, citations and a pass/fail gate. Results are copied to `research/milestones/<chunk>/run1/` after the run.

## Code and compute

- `notebooks/00_classifier_swap_sanity_check.ipynb` is the starter notebook. It runs on CPU in smoke mode; see [`notebooks/README.md`](notebooks/README.md).
- `notebooks/kaggle/<chunk>/` holds one Kaggle notebook per chunk. Edit `src/*.py`, then rebuild the `.ipynb` with `src/build_notebook.py`. Each folder has a README with the run commands.
- **Kaggle** (account `nosherwantahir`, private kernels):

  | Chunk | Kernel |
  |---|---|
  | C0 | `classifier-swap-sanity-check` |
  | C1 | `gapc-c1-fastdime` |
  | C2 | `gapc-c2-zoo-sensitivity` (CF generation), `gapc-c2-metrics` (metrics) |
  | C3 | `gapc-c3-ace-dime` (ACE + DiME, generation and metrics in one run) |
  | Frozen inputs | private dataset `gapc-c2-run1`: C2's CFs and new checkpoints, used by later chunks |

- **Compute budget:**
  - The machine is 2× T4, with about 30 GPU-h per week and 12 h per session.
  - Training the classifiers is cheap. **Generating the counterfactuals is the expensive part.**
  - Measured on a T4 (C2/C3): FastDiME about 2.6 s per pass, ACE 20 s per explanation, DiME 67 s per pass (about 1.15–3 passes per explanation, more for hard classifiers).
- **Kaggle gotchas:** never set `machine_shape`, because a pinned T4 sat queued for 5 h. Logs stay empty while a kernel runs.
- Kaggle outputs (`output_run*/`) and `results/` are gitignored. Results worth keeping are copied into `research/milestones/`.

## Team

| Member | Background | Owns |
|---|---|---|
| M1 | Perturbation | Attribute oracle, metrics and statistics, RISE/occlusion reference maps |
| M2 | Gradient | Classifier zoo, Grad-CAM reference maps, related work (Binder et al., sanity checks) |
| M3 (Nosherwan, lead) | Counterfactual | VCE method wrappers, generator-fixed pipeline, runs, paper assembly |
