# C1 Kaggle notebook: FastDiME counterfactuals, baseline vs planted shortcuts

- **Kaggle:** https://www.kaggle.com/code/nosherwantahir/gapc-c1-fastdime (private)
- **Design, citations and threats to validity:** [`research/milestones/c1/DESIGN.md`](../../../research/milestones/c1/DESIGN.md)

## Files

- `c1_fastdime.ipynb` is the notebook Kaggle runs. It is **generated**, so edit `src/c1_fastdime.py` and rebuild:
  `.venv/bin/python notebooks/kaggle/c1_fastdime/src/build_notebook.py`
- `kernel-metadata.json` holds the kernel settings:
  - GPU and internet on;
  - CelebA (`jessicali9530/celeba-dataset`) as a dataset input;
  - the C0 kernel (`nosherwantahir/classifier-swap-sanity-check`) as a kernel source, so its checkpoints can be reused.
  - **No `machine_shape`.** A pinned T4 once sat in the queue for 5 h.

## Run

```bash
kaggle kernels push -p notebooks/kaggle/c1_fastdime
kaggle kernels status nosherwantahir/gapc-c1-fastdime
kaggle kernels output nosherwantahir/gapc-c1-fastdime -p notebooks/kaggle/c1_fastdime/output_run1   # gitignored (output_run*)
```

Local smoke test (CPU, synthetic 32 px, tiny random UNet; about 1 min):

```bash
RUN_MODE=smoke WORK_DIR=/tmp/c1smoke .venv/bin/jupyter nbconvert --to notebook --execute \
  notebooks/kaggle/c1_fastdime/c1_fastdime.ipynb --output /tmp/c1smoke.ipynb --ExecutePreprocessor.kernel_name=dlxai-venv
```

Environment variables:
- `RUN_MODE`: `kaggle` (default) or `smoke`.
- `CF_BUDGET_S`: CF-generation budget in seconds. Default 9,000. The pilot uses it to choose n (50–250).

## What it does

1. Decodes only the images it needs (about 50k) with processes × threads, then caches them.
2. Loads the C0 `baseline_s0`, `twin_s1` and `planted_rho0.99` checkpoints. They are matched by fingerprint, and retrained if missing.
3. Trains `planted_attr` (Smiling ↔ Blond_Hair, ρ = 0.95) and the `attr_ctrl` control (ρ = 0.5).
4. Runs the shortcut checks on a decorrelated test set.
5. Loads the DiME oracle.
6. Runs FastDiME (DiME CelebA DDPM, FastDiME_CelebA settings, seeded per-image noise).
7. Pilot-times 4 images, then sizes n to the budget.
8. Generates CFs with target Smiling for the not-smiling, not-blond, unmarked test images.
9. Computes the metrics, S, the permutation tests and the plots.

## Outputs (`/kaggle/working/results`)

- `run_summary.json`: the C1 gate, shortcut gates, pilot timing, S, tests and timings.
- `summary_ci.csv`: per-classifier metrics with bootstrap CIs.
- `per_image.csv`
- `pairwise.csv` and `pairwise_per_image.csv`
- `sensitivity.csv`
- `tests.csv`
- `zoo_report.csv`
- `oracle_auc.csv`
- `eval_set.csv`
- `cf_fastdime_<clf>.pt`: uint8 CFs and the λ_c each image used.
- `cf_grid_<clf>.png`, `cf_compare.png` and `c1_metrics.png`
- `checkpoints/planted_attr.pt` and `checkpoints/attr_ctrl.pt`, for C2 to reuse via `kernel_sources`.
