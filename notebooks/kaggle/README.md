# Kaggle notebook: `classifier_swap_sanity_check.ipynb`

The Kaggle-native version of [`../00_classifier_swap_sanity_check.ipynb`](../00_classifier_swap_sanity_check.ipynb) for the locked Gap C project ([plan](../../research/05-project-plan.md)). It trains on **real CelebA** on a Kaggle GPU.

- Kaggle notebook: https://www.kaggle.com/code/nosherwantahir/classifier-swap-sanity-check (private: share it with teammates via *Share → Add collaborators*).
- Metadata for the CLI: [`kernel-metadata.json`](kernel-metadata.json).

## Datasets

| Use | Kaggle dataset | Layout under `/kaggle/input/<slug>/` |
|---|---|---|
| CelebA, aligned, 128 px (DiME/ACE/FastDiME branch, classifier zoo) | [`jessicali9530/celeba-dataset`](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) | `img_align_celeba/img_align_celeba/000001.jpg … 202599.jpg` (178×218), `list_attr_celeba.csv` (40 attrs, −1/1), `list_eval_partition.csv` (0/1/2 = official train/val/test: 162,770 / 19,867 / 19,962), plus `list_bbox_celeba.csv`, `list_landmarks_align_celeba.csv` |
| CelebA-HQ with the 40 attributes (LDCE/TIME 256 px branch, later) | [`ipythonx/celebamaskhq`](https://www.kaggle.com/datasets/ipythonx/celebamaskhq) | `CelebAMask-HQ/CelebA-HQ-img/{0..29999}.jpg` (1024 px; resize to 256 on load), `CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt` (40 attrs, same names/order as CelebA), `CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt` (`idx orig_idx orig_file`), masks, pose |

The HQ attributes come with the dataset, so no extra label file is needed. The mapping file links each HQ image to its CelebA source image, which gives the official CelebA partition: 24,183 train / 2,993 val / 2,824 test. The notebook writes this join to `results/celebahq_index.csv`. The popular `badasstechie/celebahq-resized-256x256` has **no** attributes and no mapping, so we don't use it.

The notebook finds the datasets automatically under `/kaggle/input` (any mount layout). If CelebA is missing it **falls back to smoke mode** on synthetic data and prints a large warning.

## Preprocessing (matches DiME's pretrained generator)
DiME's CelebA loader (`core/image_datasets.py::CelebADataset`, commit `3267bbf`) uses `Resize(128)` on the short side (178×218 → 128×156), then `CenterCrop(128)`, then maps to [−1, 1]. We use the identical resize and crop. Our classifiers take [0, 1] images, so the FastDiME/DiME wrapper has to convert with `x01 = (x + 1) / 2` at the boundary.

## Open / fork on Kaggle
1. Open the notebook URL above (owner), or *Copy & Edit* it (collaborators).
2. Right panel → *Input* → check that both datasets are attached; if not, *Add Input* → search `jessicali9530/celeba-dataset` and `ipythonx/celebamaskhq`.
3. *Settings*: Accelerator **GPU T4 x2** (the notebook uses one GPU), Internet **on** (needed for `pip install lpips`, the DiME weights from Hugging Face and the DiME repo clone).
4. *Run All* for an interactive session, or *Save Version → Save & Run All (Commit)* for a background run whose outputs are kept.

From the CLI (repo root):
```bash
kaggle kernels push -p notebooks/kaggle                       # uploads and runs (Save & Run All)
kaggle kernels status nosherwantahir/classifier-swap-sanity-check
kaggle kernels output nosherwantahir/classifier-swap-sanity-check -p notebooks/kaggle/output_run2
```
`notebooks/kaggle/output_run*/` is gitignored.

## Run modes
Set `RUN_MODE` in the first code cell (`RUN_MODE = os.environ.get("RUN_MODE", "kaggle_quick")`; change the default string), or set the env var for local runs.

| Mode | What it does | Time |
|---|---|---|
| `smoke` | synthetic 32 px data on CPU, tiny zoo | ~10 min on a laptop CPU, plus the DiME check if `DIME_WEIGHTS=1` |
| `kaggle_quick` (default) | 50k-image train subset, 5 epochs; baseline + 1 seed twin + planted ρ=0.99 + 6 cascade copies + random; shortcut gate on the full test split; oracle on a disjoint 30k subset; reference CF methods on 64 test images (balanced Smiling × marker); S with bootstrap CIs; Grad-CAM/occlusion/RISE SDR; DiME weights check | ~30–40 min on a T4 (see `results/timings.csv`) |
| `full` | all 162,770 train images, 10 epochs; 4 twins; ρ ∈ {0.5, 0.9, 0.99}; 500 CF images | several hours for the zoo; run it in pieces with checkpoints (below) |

The one seed twin in `kaggle_quick` is there because S needs at least one equivalent pair for its denominator. `kaggle_quick` numbers are pipeline checks, **not** paper results.

Local smoke test (repo root; the repo kernel is `dlxai-venv`):
```bash
RUN_MODE=smoke WORK_DIR=/tmp/kq .venv/bin/jupyter nbconvert --to notebook --execute \
  notebooks/kaggle/classifier_swap_sanity_check.ipynb --output /tmp/kq.ipynb --ExecutePreprocessor.kernel_name=dlxai-venv
```

## Outputs (`/kaggle/working`)
- `checkpoints/<model>.pt`: state_dict + training metadata + fingerprint (≈45 MB each). `<model>.partial.pt` is the per-epoch resume file.
- `results/`: `config.json`, `run_summary.json`, `timings.csv`, `zoo_report.csv` (accuracy, decorrelated accuracy, aligned/conflict gap, paste/erase flip rates, logit scale), `trainlog_*.csv`, `oracle_auc.csv`, `eval_set.csv`, `per_image.csv`, `pairwise.csv`, `sensitivity.csv`, `sensitivity_by_pair.csv`, `summary_ci.csv`, `h2_tests.csv`, `attribution_sdr.csv`, `dime_weights_check.csv`, `celebahq_index.csv`, `cf_<method>.pt` (uint8 CFs), PNG plots.
- The DiME weights (~790 MB) go to `/tmp/dime_models`, **not** to `/kaggle/working`, so they don't bloat the outputs. They are re-downloaded from Hugging Face (pinned revision, SHA-256 checked) each session, which takes about a minute.

## GPU quota and persistence
- **Quota:** about 30 GPU-hours per week per account (resets weekly; check *Settings → Accelerator quota*). An interactive session counts while it is open, even when idle, so stop sessions you're not using. A committed (*Save & Run All*) run counts only while it runs.
- **Session limit:** 12 h per session or committed run, then it is killed. Stay well under for `full` by training the zoo in several runs.
- **`/kaggle/working` is wiped** when a session ends. Only a committed version's output survives (20 GB limit). To carry checkpoints between sessions:
  1. After a committed run, open the version → *Output* → *New Dataset* (or *Add to an existing dataset* as a new version), e.g. `nosherwantahir/gapc-checkpoints`.
  2. Attach that dataset as an input to the next run. `train_classifier` searches `/kaggle/input/*/checkpoints/<model>.pt` and loads any checkpoint whose fingerprint (seed, data subset, epochs, ρ, marker, LR, …) matches instead of retraining. A mismatched fingerprint is ignored, so stale models are never reused by accident.
  3. From the CLI: `kaggle kernels output … -p ckpts && kaggle datasets version -p ckpts -m "zoo v2"` (the folder needs a `dataset-metadata.json`; see `kaggle datasets init`).
- Within one session, `<model>.partial.pt` lets you resume a killed training run at the last finished epoch.

## Who does what next
- **M3:** wire `fastdime` using the verified DiME DDPM (§5); then `dime` (100-image subset), `ace`; LDCE/TIME on CelebA-HQ.
- **M2:** `RUN_MODE=full` zoo in chunks (save checkpoints as a dataset), ρ sweep, 256 px zoo.
- **M1:** swap the ResNet-18 oracle stub for DiME's `oracle.pth`, add LPIPS, H1/H2 tests across methods.
