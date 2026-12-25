# M1.1 + M1.3: known-answer tests and seed intervals (`m1_validation`)

CPU only (Accelerator = None), a few minutes. Reads saved counterfactuals; trains and generates nothing.

- **Inputs:** `nosherwantahir/gapc-c2-run1`, `nosherwantahir/gapc-c3-run1`.
- **Optional input:** Ammer's `results/cf/` files `{fastdime,ace}__pm_rho0.5{,_s1,_s2}.pt` and `{fastdime,ace}__pm_rho0.9{,_s1,_s2}.pt` as a private Kaggle dataset. They are found automatically and give section 6 the exact three-seed intervals. Later M2.4 arms work too if named `planted_marker_s1`, `planted_attr_r1.0_s1`, `attr_ctrl_hi_s1`, and so on.
- **Rebuild after editing:** `python notebooks/kaggle/m1_validation/src/build_notebook.py`.
- **Afterwards:** put the `results/` CSVs and the figure in `research/milestones/m1/kaggle/`.
