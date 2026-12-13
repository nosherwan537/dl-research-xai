# C5 WP-B: marker ablation (ρ, size, colour) with FastDiME and ACE, plus Grad-CAM

Owner: M2. Plan: `research/milestones/c5/DESIGN.md` §2 WP-B. Code: WP-C's notebook (`../c5_wpc`) with the changes below.
Edit `src/c5_wpb.py`, then rebuild with `src/build_notebook.py`. Grad-CAM on the two main zoos (WP-B.1) is the separate
notebook `../c5_gradcam`.

## What it runs

| Tier | What | Images |
|---|---|---|
| 0 | Train 6 marker classifiers with C0's `planted_rho0.99` recipe: `pm_rho0.5`, `pm_rho0.9`, `pm_size4`, `pm_size16`, `pm_green`, `pm_skin` | 50 000 training faces each |
| 1 | Re-run checks: FastDiME `planted_marker` (vs C2) and ACE `baseline_s0` (vs C3) regenerated here | 20, 10 |
| 2 | FastDiME (C2's: λ_c 8 → 10 → 15) on each new classifier | 250 |
| 3 | ACE (official, as C3) on each new classifier | 60 |
| 4 | Reused, no GPU: every FastDiME arm of C2, the ACE twins, `planted_marker`, `attr_ctrl_hi`, `marker_det` of C3 | as frozen |

Then: S and R per arm (as C2/C3), SDR / marker created / colour shift in each classifier's own box against the twins,
Grad-CAM SDR on faces marked with each classifier's own marker, the re-run check, figures and the gate.

## Run it locally (as run 1: RTX 3090)

Inputs go in one folder (any layout; files are found by name):

```bash
IN=E:/cache/gapc/input
kaggle datasets download jessicali9530/celeba-dataset -p $IN/celeba --unzip
kaggle datasets download nosherwantahir/gapc-c2-run1 -p $IN/c2 --unzip
kaggle datasets download nosherwantahir/gapc-c3-run1 -p $IN/c3 --unzip
kaggle kernels output nosherwantahir/classifier-swap-sanity-check -p $IN/c0     # C0 checkpoints
cp research/milestones/c1/run1/eval_set.csv $IN/c1/                              # C1's eval set
RUN_MODE=kaggle WORK_DIR=E:/cache/gapc/wpb_run1 INPUT_ROOT=$IN DIME_DIR=E:/cache/gapc/dime_models TORCH_HOME=E:/cache/torch \
  python notebooks/kaggle/c5_wpb/src/c5_wpb.py
```

On Kaggle: `kaggle kernels push -p notebooks/kaggle/c5_wpb` (never set `machine_shape`).

Smoke test (CPU, synthetic 32 px): run C2's and C3's smoke modes first (see `../c5_wpc/README.md`), then
`RUN_MODE=smoke WORK_DIR=$S/c5b INPUT_ROOT=$S/in5 DIME_DIR=... python notebooks/kaggle/c5_wpb/src/c5_wpb.py`.

## Outputs (`results/`)

- `zoo_ablation.csv`: per marker classifier: accuracy, and how often pasting its own marker (or the red 8 px one) flips eval faces to "smiling";
- `wpb_ablation.csv`: per method × marker classifier: S, R, validity, SDR, marker created, colour shift (each with the twins' value in the same box and a Holm-corrected p);
- `wpb_gradcam_sdr.csv`: Grad-CAM SDR on marked faces (layer4, layer3) vs the twins;
- `wpb_rerun_check.csv`: regenerated vs reused CFs, in units of the twin floor;
- `sensitivity.csv`, `pairwise.csv`, `per_image.csv`, `summary_ci.csv` (C2/C3 formats), `tasks.csv`, figures `fig_wpb_*.png`;
- `run_summary.json → wpb_gate`.
