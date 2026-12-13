<img src="assets/icon.svg" width="64" height="64" alt="">

**Paper:** [`paper/main.tex`](paper/main.tex), *Does the Explanation Follow the Classifier? A Classifier-Swap Sanity Check for Diffusion-Based Visual Counterfactual Explanations*. Team: Muhammad Moazzam Imran, Nosherwan Tahir, Ammer Saeed, Sohaib Akhtar (NUST SEECS).

## Reproducing the results

### Setup
- **GPU work** runs as Kaggle notebooks (2×T4). Each notebook installs its own dependencies in its first cell, and also runs on any CUDA machine with Python 3.10+ and PyTorch 2.x.
- **Tables and figures** run on a CPU:
  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install numpy pandas matplotlib pillow scipy
  python paper/make_figures.py      # redraws every figure in paper/figures/ from the committed CSVs
  ```
- Each notebook is generated from `src/*.py`. Edit the source, then run `python notebooks/kaggle/<step>/src/build_notebook.py` to rebuild it. To push to Kaggle, run `kaggle kernels push -p notebooks/kaggle/<step>`.

### Data
- **CelebA** ([official site](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)) at 128 px and **CelebA-HQ / CelebAMask-HQ** ([link](https://github.com/switchablenorms/CelebAMask-HQ)) at 256 px. Both are public, and we use the official train/test splits.
- The explained faces are official test images that show a person who is neither smiling nor blond. The notebooks select them with a fixed seed, and the image ids are saved with every result (`per_image.csv`).
- Pretrained generators are the authors' public checkpoints (DiME/ACE CelebA DDPM; miniSD for LDCE/TIME). The notebooks download them.
- Trained classifier zoos and generated counterfactuals are on Kaggle as `nosherwantahir/gapc-c2-run1` (128 px zoo + FastDiME), `gapc-c3-run1` (ACE/DiME), `gapc-c4-run1` (256 px zoo + LDCE/TIME) and `gapc-c5-wpc-s1/s2` (larger ACE/DiME runs).

### Which notebook produces which result

| Step | Notebook | Trains / computes | Paper |
|---|---|---|---|
| 128 px classifier zoo + FastDiME | [`c2_zoo_sensitivity`](notebooks/kaggle/c2_zoo_sensitivity/) | trains twins, shortcut, control, single-cause and random classifiers; FastDiME CFs; S, R, placebo | Tables I–IV, Fig. 2 |
| ACE, DiME | [`c3_ace_dime`](notebooks/kaggle/c3_ace_dime/) | counterfactuals through the same zoo | Tables III–VI |
| 256 px zoo + LDCE, TIME | [`c4_ldce_time`](notebooks/kaggle/c4_ldce_time/) | trains the 256 px zoo, TIME tokens; LDCE/TIME CFs | Tables III–VI, failure cases |
| Larger ACE/DiME runs + edit-budget ablation | [`c5_wpc`](notebooks/kaggle/c5_wpc/) | ACE 250 / DiME 100 images; λ and step ablation | Tables III–V, Fig. 4 |
| Removal test | [`c5_removal`](notebooks/kaggle/c5_removal/) | CFs towards "not smiling" on marked faces | Table VIII |
| Occlusion / RISE | [`c5_refmaps`](notebooks/kaggle/c5_refmaps/) | reference heatmaps | Table VII, Fig. 5 |
| Grad-CAM, marker ablation | [`c5_gradcam`](notebooks/kaggle/c5_gradcam/), [`c5_wpb`](notebooks/kaggle/c5_wpb/) | Grad-CAM maps; 6 extra marker classifiers | Tables VII, IX |
| LDCE reproducibility | [`c5_ldce_rep`](notebooks/kaggle/c5_ldce_rep/) | same-seed LDCE repeats | Limitations |
| Final tables | [`c5_tables`](notebooks/kaggle/c5_tables/) | S, R, H1/H2 tests with bootstrap CIs and Holm correction | all tables |

The results used in the paper are committed as CSVs under [`research/milestones/`](research/milestones/), with one write-up per step (`RESULTS*.md`, `REMOVAL.md`, `WPC_FINAL.md`, `RESULTS_WPB.md`).


# Gap C: classifier-swap sanity check for diffusion counterfactuals

DL course research project (3 members), aiming for a workshop paper.

**New to the project?** Read [`START_HERE.md`](START_HERE.md) first: plain words, a 7-minute video and an explainer page.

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
| C4 | 256 px zoo, LDCE and TIME (prior-heavy methods) | ✅ run 1 done 2026-12-10 (gate 3/4 + placebo; LDCE re-run check fails on fp16 noise, see results) | [`c4/RESULTS.md`](research/milestones/c4/RESULTS.md), [`c4/DESIGN.md`](research/milestones/c4/DESIGN.md), [notebook](notebooks/kaggle/c4_ldce_time/) |
| C5 | Full runs, statistics, ablations | ▶ next; plan drafted (see **Team**) | [`c5/DESIGN.md`](research/milestones/c5/DESIGN.md) |
| C6 | Paper draft | after C5, split across the team | plan §10–11 |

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
  | C4 | `gapc-c4-ldce-time` (LDCE + TIME at 256 px), `gapc-c4-gpusmoke` (short real-path check) |
  | Frozen inputs | private datasets `gapc-c2-run1` (C2's CFs and new checkpoints), `gapc-c3-run1` (ACE and DiME CFs, C3 CSVs) and `gapc-c4-run1` (256 px zoo, LDCE and TIME CFs, TIME tokens), used by later chunks |

- **Compute budget:**
  - The machine is 2× T4, with about 30 GPU-h per week and 12 h per session.
  - Training the classifiers is cheap. **Generating the counterfactuals is the expensive part.**
  - Measured on a T4 (C2/C3): FastDiME about 2.6 s per pass, ACE 20 s per explanation, DiME 67 s per pass (about 1.15–3 passes per explanation, more for hard classifiers).
  - Measured on a T4 (C4 run 1): LDCE about 44 s per explanation at 200 DDIM steps (24 images in about 17.5 min per classifier), TIME about 25 s per image for 4 noise levels, plus about 16 min of token training per classifier. The whole C4 run took 5.5 h.
- **Kaggle gotchas:** never set `machine_shape`, because a pinned T4 sat queued for 5 h. Logs stay empty while a kernel runs.
- Kaggle outputs (`output_run*/`) and `results/` are gitignored. Results worth keeping are copied into `research/milestones/`.

## Team

| Member | Background | Owns |
|---|---|---|
| M1 | Perturbation | Attribute oracle, metrics and statistics, RISE/occlusion reference maps |
| M2 | Gradient | Classifier zoo, Grad-CAM reference maps, related work (Binder et al., sanity checks) |
| M3 (Nosherwan, lead) | Counterfactual | VCE method wrappers, generator-fixed pipeline, runs, paper assembly |

### Who does what in C5–C6

C0–C4 built the whole pipeline: the zoos, all five counterfactual methods, and the metrics. What is left is split by the roles above. GPU time is the bottleneck: the lead's Kaggle account is nearly used up for the week, so **everyone runs their own C5 parts on their own Kaggle account** (about 30 GPU-h per week each).

| | C5: full runs, statistics, ablations | C6: paper |
|---|---|---|
| **M1** | Final statistics across C1–C4: H1/H2 tables, and the control-normalised ratio R with bootstrap CIs for all five methods. RISE and occlusion baselines on the C2 (128 px) and C4 (256 px) zoos, with their SDR (so far only done on the C0 models). | Experiments and results |
| **M2** | **Done (2026-12-13):** Grad-CAM baselines on both zoos, with SDR. Ablations with new classifiers: shortcut-strength sweep ρ = 0.5 / 0.9 / 0.99, and marker size and colour. See `research/milestones/c5/RESULTS_WPB.md`. | Related work, and the sanity-check discussion (Binder et al., Adebayo et al.) |
| **M3** | Larger runs of the five methods (more images), spread over the three Kaggle accounts. Guidance-scale ablation. | Intro, method, assembly |

Where to start:
- `research/milestones/c2/RESULTS.md` and `research/milestones/c3/RESULTS.md` for the findings so far.
- `notebooks/kaggle/c2_zoo_sensitivity/` for the 128 px zoo and metrics code, and `notebooks/kaggle/c4_ldce_time/` for the 256 px zoo.
- The metrics functions (S, R, bootstrap, Holm) are in the `Metrics` section of each chunk's `src/*.py`.

