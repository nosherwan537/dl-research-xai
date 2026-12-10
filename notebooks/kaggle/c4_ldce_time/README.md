# C4 Kaggle notebook: LDCE and TIME on a 256 px CelebA-HQ zoo

- **Kaggle:** https://www.kaggle.com/code/nosherwantahir/gapc-c4-ldce-time (private); GPU smoke: `nosherwantahir/gapc-c4-gpusmoke`
- **Design, citations and gate:** [`research/milestones/c4/DESIGN.md`](../../../research/milestones/c4/DESIGN.md)

## Files

- `c4_ldce_time.ipynb` is **generated**. Edit `src/c4_ldce_time.py`, then rebuild:
  `.venv/bin/python notebooks/kaggle/c4_ldce_time/src/build_notebook.py`. Two flags:
  - `--gpusmoke` also builds `gpusmoke_kernel/`, with `RUN_MODE=gpusmoke`. That is the real path (CelebA-HQ, miniSD, CUDA, fp16) at minimal size: a 1-epoch zoo, 6 images and 40 DDIM steps;
  - `--metrics-only` also builds `metrics_kernel/`, with `METRICS_ONLY=1`. It reuses the CFs of an attached C4 output.
- `kernel-metadata.json`:
  - GPU and internet on, private;
  - datasets `ipythonx/celebamaskhq` (images, attributes, HQ→CelebA mapping) and `jessicali9530/celeba-dataset` (official partition);
  - **no `machine_shape`**.
- External code is cloned at pinned commits at run time:
  - LDCE `65195978`: `cone_project_chuncked_zero`, `_renormalize_gradient` and the DDIM schedule helpers are imported unchanged;
  - TIME `3ee4f96`: `EDICT` and `add_new_tokens` are imported unchanged.
- miniSD is downloaded from Hugging Face at a pinned revision and checked by size and SHA-256. Only its state dict is used, and it is converted once to diffusers 0.32.2.

## Compatibility shims, each documented in the code

- **TIME's inverse scheduler.** TIME pins diffusers 0.16.1, whose `DDIMInverseScheduler` steps t → t+Δ and takes `eta`. Newer versions step t−Δ → t and reject `eta`. `DDIMInverse016` reproduces the 0.16.1 version line by line. A round-trip check against the forward DDIM step runs at start-up.
- **TIME's scheduler config.** TIME's schedulers use the pinned SD v1-4 scheduler config (`TIME_SCHED_CONFIG`), not the converted pipeline's config.
- **miniSD checkpoint.** It is a Lightning checkpoint. It is loaded with a lenient unpickler that stubs classes missing from the image; only `state_dict` is read.
- **Contiguous gradients.** LDCE gradients are made contiguous before the official helpers, which use `.view`.

## Run

```bash
kaggle kernels push -p notebooks/kaggle/c4_ldce_time/gpusmoke_kernel      # ~40 min real-path check
kaggle kernels push -p notebooks/kaggle/c4_ldce_time
kaggle kernels status nosherwantahir/gapc-c4-ldce-time
kaggle kernels output nosherwantahir/gapc-c4-ldce-time -p notebooks/kaggle/c4_ldce_time/output_run1   # gitignored, never commit
```

Local CPU smoke test (synthetic 32 px faces, `hf-internal-testing/tiny-stable-diffusion-pipe`):

```bash
RUN_MODE=smoke WORK_DIR=/tmp/s/c4 INPUT_ROOT=/tmp/s/none EXT_DIR=/tmp/s/ext .venv/bin/python notebooks/kaggle/c4_ldce_time/src/c4_ldce_time.py
```

The smoke test's `time:planted_marker` fails by design. Its tiny classifier predicts class 1 on almost no clean image, so TIME has nothing to train the class-1 tokens on. As a result the smoke gate reports (ii) as failing. On CelebA-HQ the C2/C3 `planted_marker` predicts class 1 on about 30 % of clean faces.

Environment variables:

| Variable | Meaning |
|---|---|
| `RUN_MODE` | `kaggle` \| `gpusmoke` \| `smoke` |
| `METRICS_ONLY` | `1` = no generation |
| `KERNEL_BUDGET_S` | default 7.5 h |
| `RESERVE_S` | default 45 min, kept for metrics |
| `N_WORKERS` | default one per GPU |
| `EST_SCALE` | inflates cost estimates |
| `EXT_DIR`, `SD_DIR` | where the repos and miniSD go |

## What it runs

See DESIGN.md §5 for the tiers. In short:

- **Tier 1** is the LDCE and TIME cores: null, twins, `planted_attr_r1.0`, `attr_ctrl_hi`, `planted_marker`, `blond_clf` and the survival tests. LDCE adds `marker_det`, the cross-GPU `rep` and the shipped `guidance: free` config. TIME adds its context and class tokens and the token twin.
- **Tier 2** adds the fifth twin and `random`.
- **Tier 3** is the consensus ablation `ldcenc` (cone at 180°).

A pilot times LDCE steps, TIME images and token iterations on the real GPUs. It then picks 500 or 200 DDIM steps and `n` so that tier 1 fits the window. Each finished arm is saved at once to `results/cf/<method>__<arm>.pt` (tokens go to `results/tokens/`).

## Outputs (`results/`)

- `run_summary.json`, which includes `c4_gate`, the pilot, the token init ids and the scheduler configs;
- `per_image.csv`, `summary_ci.csv`;
- `sensitivity.csv` (S per method and family, plus the placebo), `ctrl_norm.csv` (R = S_X / S_attr_ctrl_hi);
- `h1_methods.csv`, `h2_tests.csv`, `renderability.csv`, `recon_summary.csv`;
- `ldce_shipped.csv`, `reproducibility.csv` (LDCE cross-GPU and the TIME token twin);
- `zoo_report.csv`, `twin_agreement.csv`, `time_tokens.csv`, `tasks.csv`, `timings.csv`;
- plots: `grids/`, `c4_compare_*`, `c4_ldce_consensus_*`, `c4_ldce_shipped`, `c4_renderability_*`, `c4_time_levels`, `c4_time_token_curves`, `c4_sensitivity_forest`, `c4_ctrlnorm_all_methods`, `c4_h1`.
