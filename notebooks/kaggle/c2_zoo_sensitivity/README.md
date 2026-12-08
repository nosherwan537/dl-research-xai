# C2 Kaggle notebook: classifier zoo + rigorous sensitivity (FastDiME, 128 px)

- **Kaggle:** https://www.kaggle.com/code/nosherwantahir/gapc-c2-zoo-sensitivity (private)
- **Design, citations and gate:** [`research/milestones/c2/DESIGN.md`](../../../research/milestones/c2/DESIGN.md)

## Files

- `c2_zoo_sensitivity.ipynb` is **generated**. Edit `src/c2_zoo_sensitivity.py`, then rebuild:
  `.venv/bin/python notebooks/kaggle/c2_zoo_sensitivity/src/build_notebook.py`
- `kernel-metadata.json`:
  - GPU and internet on, private;
  - CelebA as a dataset input;
  - the C0 (`classifier-swap-sanity-check`) and C1 (`gapc-c1-fastdime`) kernels as kernel sources, for their checkpoints, C1's `eval_set.csv` and C1's CFs (used for a reproducibility check);
  - **no `machine_shape`**.

## Run

```bash
kaggle kernels push -p notebooks/kaggle/c2_zoo_sensitivity
kaggle kernels status nosherwantahir/gapc-c2-zoo-sensitivity
kaggle kernels output nosherwantahir/gapc-c2-zoo-sensitivity -p notebooks/kaggle/c2_zoo_sensitivity/output_run1   # gitignored
```

Local smoke test (CPU, synthetic 32 px, tiny random UNet, 2 worker threads; about 2 min):

```bash
RUN_MODE=smoke WORK_DIR=/tmp/c2smoke .venv/bin/jupyter nbconvert --to notebook --execute \
  notebooks/kaggle/c2_zoo_sensitivity/c2_zoo_sensitivity.ipynb --output /tmp/c2smoke.ipynb --ExecutePreprocessor.kernel_name=dlxai-venv
```

Environment variables:
- `RUN_MODE`: `kaggle` (default) or `smoke`.
- `KERNEL_BUDGET_S`: whole-kernel budget. Default 8 h.
- `RESERVE_S`: time kept after the CF deadline for metrics and plots. Default 30 min.
- `N_WORKERS`: default is one per GPU.
- `EST_SCALE`: test knob that inflates cost estimates to exercise the budget logic.

## What it runs

| Tier | Arms |
|---|---|
| 1 | null (noise streams k0–k2) and the 5 C0/C1 models; marker/blond/clean reconstruction tests; new `twin_s2`/`twin_s3`; renderability guides `marker_det` and `blond_clf`; cross-GPU `null_rep` |
| 2 | `twin_s4`, Blond ρ 0.99/1.0, `attr_ctrl_hi` |
| 3 | mask ablation (subset) |
| 4 | cascade 1–6, `random`, `random_scaled` (subset) |

How the scheduler runs it:
- one worker per GPU, taking tasks in priority order;
- training waits on the background JPEG decode, and each new model's CF arm waits on its training;
- arms are skipped or shrunk when the budget runs short;
- each arm's CFs are saved to `results/cf/<arm>.pt` as soon as it finishes.

## Primary metric

The primary metric is the classifier-attributable edit δ = x′_f − x′_null, where the null run uses the **same noise stream** as f's final λ_c. S is reported with every twin as an anchor, a paired bootstrap, permutation tests with Holm correction, placebo S and leave-one-seed-out ranges. See DESIGN.md.
