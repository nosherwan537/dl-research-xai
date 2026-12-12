# C5: red-square removal test (`gapc-c5-removal`)

**Question.** Occlusion finds the red square on faces where the square is present (C5 WP-A). The counterfactual (CF) methods were only ever run on clean faces, where showing the shortcut means *painting* the square. Do they *remove* the square when it is there?

**Design.** We reuse the C5 WP-C code unchanged: same generator, noise seeding, zoo and oracle.

- **Faces:** C1's eval faces with the square pasted, kept where `planted_marker` says "smiling" (`marked_pm`).
- **Target:** every classifier is explained towards "not smiling". For `marker_det` the target is "no square". The guide is the logit times −1 (`<clf>_neg`).
- **Classifiers:**
  - seed twins `baseline_s0`, `twin_s1`, `twin_s2`;
  - the shortcut model `planted_marker`;
  - the square detector `marker_det` (positive control);
  - the same-task control `attr_ctrl_hi` (for R).
- **Matched null:** classifier off, same faces and noise.

| Tier | Method | Faces | Arms |
|---|---|---|---|
| 1 | FastDiME (`fdrm`, C2's λ_c escalation 8 → 10 → 15) | 100 | 6 classifiers + `null_k0..2` |
| 2 | ACE (official, 1/255) | 60 | 6 classifiers (null stored per arm) |
| 3 | DiME (opportunistic, partial allowed) | 24 | 6 classifiers + `rm_null` |

**Outputs** (`results/`):

| File | Contents |
|---|---|
| `removal_per_image.csv` | one row per arm and face |
| `removal_summary.csv` | arm means with 95 % CIs |
| `removal_tests.csv` | `planted_marker` and `marker_det` vs the twins, with Holm correction per method |
| `removal_S.csv` | S, R and placebo |
| `c5_removal_<method>.png` | figure for each method |
| `run_summary.json → removal_gate` | the gate result |

**Source.** `src/c5_removal.py` is *generated*. Edit `src/make_removal.py` (patches to `../c5_wpc/src/c5_wpc.py`) or `src/removal_metrics.py`, then run:

```bash
python3 notebooks/kaggle/c5_removal/src/make_removal.py
python3 notebooks/kaggle/c5_removal/src/build_notebook.py [--budget <seconds>]
kaggle kernels push -p notebooks/kaggle/c5_removal
```

**Smoke test** (CPU). It needs the C2 and C3 smoke outputs, as for `c5_wpc`:

```bash
RUN_MODE=smoke WORK_DIR=$S/rm INPUT_ROOT=$S/in5 DIME_DIR=$S/dime .venv/bin/python notebooks/kaggle/c5_removal/src/c5_removal.py
```
