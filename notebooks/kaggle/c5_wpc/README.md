# C5 WP-C: more images for ACE and DiME, and the guidance ablation

Owner: M3. Plan: `research/milestones/c5/DESIGN.md` §2 WP-C. Code: C3's notebook (`../c3_ace_dime`) plus the changes below.
Edit `src/c5_wpc.py`, then rebuild the notebook with `src/build_notebook.py`. Kaggle runs the `.ipynb`.

## What it runs, in priority order

| Tier | What | Images | Est. GPU time (T4) |
|---|---|---|---|
| 1 | **Ablation.** ACE at PGD step 2/255 and 4/255 (`ace2`, `ace4`; the official 1/255 comes from C3), and FastDiME at a fixed λ_c of 8, 15, 30 or 60 (`fd8` … `fd60`). Arms: `baseline_s0`, `twin_s1`, `twin_s2`, `planted_marker`, `planted_attr_r1.0`, `marker_det`, `blond_clf` | first 60 | ≈ 4.7 h ACE + ≈ 2 h FastDiME |
| 2 | **ACE extension.** C3's tier-1 ACE arms | 60 → 250 | ≈ 11 h |
| 3 | **DiME extension.** C3's tier-1 DiME arms | 24 → 100 | ≈ 22 h |
| 4 | C3's other arms, reused as they are | as C3 | 0 |

On 2 × T4 that is about 20 hours of wall time, so **two sessions** (each capped at 11.5 h by `KERNEL_BUDGET_S`).

**Plain words.** The ablation asks: if we let ACE make bigger changes, or push FastDiME harder, does it finally paint the
red square for the judge that only looks at the red square? The extension gives ACE and DiME as many photos as FastDiME,
so the methods compare fairly.

## Resuming (the second session)

Every arm is saved every 20 ACE images, 10 DiME images or 20 FastDiME images. When a session runs out of time, the
remaining arms stay `partial` in `results/tasks.csv`. To continue:

```bash
kaggle kernels output nosherwantahir/gapc-c5-wpc -p notebooks/kaggle/c5_wpc/output_run1      # gitignored, never commit
# freeze session 1's CFs as a dataset (the cf/ folder is what matters):
mkdir -p /tmp/c5s1 && cp -r notebooks/kaggle/c5_wpc/output_run1/results/cf /tmp/c5s1/
(cd /tmp/c5s1 && kaggle datasets init -p . )   # edit dataset-metadata.json: id nosherwantahir/gapc-c5-wpc-s1, title
kaggle datasets create -p /tmp/c5s1 -r tar
```

Then add `nosherwantahir/gapc-c5-wpc-s1` to `dataset_sources` in `kernel-metadata.json` and push again. The notebook picks
the longest valid cached file per arm, so only the missing images are generated.

## Run it

```bash
.venv/bin/python notebooks/kaggle/c5_wpc/src/build_notebook.py
kaggle kernels push -p notebooks/kaggle/c5_wpc            # never set machine_shape
kaggle kernels status nosherwantahir/gapc-c5-wpc
```

On a teammate's account: `python notebooks/kaggle/set_owner.py notebooks/kaggle/c5_wpc <kaggle-username>` first. The
kernel sources (C0 and C1 kernels) are private to `nosherwantahir`, so a teammate also needs those shared, or the run must
stay on this account.

Local smoke test (CPU, synthetic 32 px, tiny random UNet). It needs C2's and C3's smoke outputs, so it can test the
reuse-and-extend path:

```bash
S=/tmp/s
RUN_MODE=smoke WORK_DIR=$S/c2 INPUT_ROOT=$S/none DIME_DIR=$S/dime .venv/bin/python notebooks/kaggle/c2_zoo_sensitivity/src/c2_zoo_sensitivity.py
RUN_MODE=smoke WORK_DIR=$S/c3 INPUT_ROOT=$S/c2 DIME_DIR=$S/dime .venv/bin/python notebooks/kaggle/c3_ace_dime/src/c3_ace_dime.py
mkdir -p $S/in5 && cp -r $S/c2 $S/c3 $S/in5/
RUN_MODE=smoke WORK_DIR=$S/c5 INPUT_ROOT=$S/in5 DIME_DIR=$S/dime .venv/bin/python notebooks/kaggle/c5_wpc/src/c5_wpc.py
```

Environment variables: as C3 (`RUN_MODE`, `METRICS_ONLY`, `KERNEL_BUDGET_S` (default 11.5 h), `RESERVE_S`, `N_WORKERS`,
`EST_SCALE`), plus `LPIPS=1` to compute LPIPS in smoke mode.

## Outputs (`results/`)

All of C3's CSVs (now with the `ace2`, `ace4`, `fd*` methods too), plus:
- `ablation.csv`: one row per method × arm: setting, validity, L∞ used, marker created, blond created, edit size, LPIPS, and
  S against the same three twins;
- `extension_check.csv`: the reused C3 images are byte-identical, and `fd8` reproduces C2 where C2 stopped at λ_c = 8;
- `tasks.csv`: n per arm before and after this session (`done`, `partial`, `skipped`);
- `c5_ablation_marker_det.png`, `c5_ablation_curves.png`;
- `run_summary.json → wpc_gate`.
