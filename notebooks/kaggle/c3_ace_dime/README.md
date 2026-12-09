# C3 Kaggle notebook: ACE and DiME through the C2 zoo (128 px, generator fixed)

- **Kaggle:** https://www.kaggle.com/code/nosherwantahir/gapc-c3-ace-dime (private)
- **Design, citations and gate:** [`research/milestones/c3/DESIGN.md`](../../../research/milestones/c3/DESIGN.md) (§9 lists the changes made after C2)

## Files

- `c3_ace_dime.ipynb` is **generated**. Edit `src/c3_ace_dime.py`, then rebuild:
  `.venv/bin/python notebooks/kaggle/c3_ace_dime/src/build_notebook.py` (add `--metrics-only` to also build a recovery notebook in `metrics_kernel/` that sets `METRICS_ONLY=1`).
- `kernel-metadata.json`:
  - GPU and internet on, private;
  - CelebA and the frozen C2 output `nosherwantahir/gapc-c2-run1` (checkpoints + FastDiME CFs) as datasets;
  - the C0 and C1 kernels as kernel sources (their checkpoints and C1's `eval_set.csv`);
  - **no `machine_shape`**.

## Run

```bash
kaggle kernels push -p notebooks/kaggle/c3_ace_dime
kaggle kernels status nosherwantahir/gapc-c3-ace-dime
kaggle kernels output nosherwantahir/gapc-c3-ace-dime -p notebooks/kaggle/c3_ace_dime/output_run1   # gitignored, never commit
```

Local smoke test (CPU, synthetic 32 px, tiny random UNet). Run C2's smoke first so C3 finds its checkpoints and FastDiME CFs:

```bash
RUN_MODE=smoke WORK_DIR=/tmp/s/c2 INPUT_ROOT=/tmp/s/none DIME_DIR=/tmp/s/dime .venv/bin/python notebooks/kaggle/c2_zoo_sensitivity/src/c2_zoo_sensitivity.py
RUN_MODE=smoke WORK_DIR=/tmp/s/c3 INPUT_ROOT=/tmp/s/c2 DIME_DIR=/tmp/s/dime .venv/bin/python notebooks/kaggle/c3_ace_dime/src/c3_ace_dime.py
```

Environment variables: `RUN_MODE` (`kaggle` | `smoke`), `METRICS_ONLY` (`1` = no generation, reuse an attached C3 output),
`KERNEL_BUDGET_S` (default 8 h), `RESERVE_S` (default 45 min), `N_WORKERS` (default one per GPU), `EST_SCALE` (inflates
cost estimates, for testing the budget logic).

## What it runs

| Tier | ACE (first `n_ace` of C1's eval images) | DiME (first `n_dime`) |
|---|---|---|
| 1 | `null_filter`; twins s0–s3; `planted_marker`; `planted_attr_r1.0`; `attr_ctrl_hi`; `marker_det`; `blond_clf`; keep tests `recon_marker`, `recon_blond`; `rep` (cross-GPU re-run) | `null`; twins s0–s3; `planted_marker`; `planted_attr_r1.0`; `marker_det`; `blond_clf` |
| 2 | `twin_s4`, `random`, `random_scaled`, `planted_attr`, `attr_ctrl`, `planted_attr_r0.99` | `twin_s4`, `random`, `random_scaled`, `attr_ctrl_hi` |
| 3 | `cascade_1…6` | – |

FastDiME's CFs are reused from C2 (no GPU). A pilot times both methods and sizes `n_ace` (150 → ≥ 60) and `n_dime`
(50 → ≥ 24) so tier 1 fits in 60 % of the window. Each finished arm is saved at once to `results/cf/<method>__<arm>.pt`.

## Outputs (`results/`)

`run_summary.json` (with `c3_gate`), `per_image.csv`, `summary_ci.csv`, `sensitivity.csv` (S per method and family),
`h1_methods.csv` (S ratios between methods with paired CIs), `tests.csv` (H2 per method and H1 effect sizes),
`renderability.csv`, `recon_summary.csv`, `reproducibility.csv`, `cascade.csv`, `zoo_report.csv`, `tasks.csv`,
`timings.csv`, figures `c3_*.png` and per-arm grids in `grids/`.
