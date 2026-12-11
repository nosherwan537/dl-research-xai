# C5: LDCE re-run test

Why C4's repeat of `ldce:baseline_s0` (12 images, run on the other GPU) differed by 0.313 of the twins' edit size (rule ≤ 0.10).
Plan: `research/milestones/c5/DESIGN.md` WP-C (LDCE fp32 same-device re-run).

The source `src/c5_ldce_rep.py` is C4's `c4_ldce_time.py` up to the generators (zoo from `gapc-c4-run1`, same eval set,
miniSD, LDCE at 200 DDIM steps, batch 2), plus one test: the same 12 explanations run **twice in fp16 on GPU 0** and
**twice in fp32 on GPU 1**. `results/ldce_rep.csv` compares the same-GPU pairs, fp16 vs fp32, and this run vs C4's original and
re-run CFs. Pass = eval set equals C4's and the fp32 same-GPU repeat has ratio ≤ 0.10.

Plain words: we run the same LDCE edit twice on the same machine to see whether the small difference C4 saw comes from
switching GPUs, from half-precision rounding, or from LDCE itself.

```bash
.venv/bin/python notebooks/kaggle/c5_ldce_rep/src/build_notebook.py
kaggle kernels push -p notebooks/kaggle/c5_ldce_rep        # never set machine_shape; about 1 h on 2 x T4
kaggle kernels output nosherwantahir/gapc-c5-ldce-rep -p notebooks/kaggle/c5_ldce_rep/output_run1   # gitignored
```

Local smoke (CPU, tiny SD; fp16 is off on CPU so all pairs are identical by construction, which only checks the code path):
`RUN_MODE=smoke WORK_DIR=/tmp/s/c5r INPUT_ROOT=/tmp/s/none EXT_DIR=/tmp/s/ext .venv/bin/python notebooks/kaggle/c5_ldce_rep/src/c5_ldce_rep.py`
