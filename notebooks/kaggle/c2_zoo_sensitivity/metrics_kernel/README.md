# C2 metrics-only recovery kernel

- **Kernel:** https://www.kaggle.com/code/nosherwantahir/gapc-c2-metrics (private)
- **Why it exists:** C2 run1 (`gapc-c2-zoo-sensitivity`, 2026-12-08) finished **all 48 tasks**, about 3.6 h of CF generation. Its first metrics cell then crashed with a CUDA out-of-memory error on GPU 0, because the training-data copies of the models trained on that GPU were still resident.
- **What it does:** the same notebook, built with `METRICS_ONLY=1`. It generates and trains nothing.
  - It reuses every arm's CFs (`results/cf/<arm>.pt`; the metadata must match exactly) and run1's 8 new checkpoints from the private dataset `nosherwantahir/gapc-c2-run1`. Kaggle refuses an errored kernel as a `kernel_source`, so run1's outputs were frozen into that dataset.
  - It copies them into its own output.
  - It computes all metrics, plots and the C2 gate.
- **Fixes in the shared source (`src/c2_zoo_sensitivity.py`):**
  - GPU memory is freed after each training run and before the metrics step.
  - The oracle retries at a smaller batch, then on the CPU, on out-of-memory.
  - Memory is logged after every task.
  - Every checkpoint found by fingerprint is now loaded. Before, found C2 models were silently retrained.
  - CF reuse also searches the attached inputs.
- **Verified locally (smoke):** a metrics-only run over a full smoke run's outputs reproduces its `sensitivity.csv`, `tests.csv`, `summary_ci.csv` and `per_image.csv` byte for byte.
- **Rebuild:** `.venv/bin/python notebooks/kaggle/c2_zoo_sensitivity/src/build_notebook.py --metrics-only`
