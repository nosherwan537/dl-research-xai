# C5: full runs, final statistics, baselines and ablations

Status: **draft (2026-12-10).** C4 has finished ([`../c4/RESULTS.md`](../c4/RESULTS.md)); the items still marked *(after C4)* are sized in the first C5 build.

Parent plan: [`research/05-project-plan.md`](../../05-project-plan.md) §8 (weeks 8–9) and §11 (definition of done). Team split: [`README.md`](../../../README.md) → *Who does what in C5–C6*. Plain-words intro: [`START_HERE.md`](../../../START_HERE.md).

## 0. What C5 must deliver

C5 closes every **results** item in plan §11. C6 (the paper) then only writes about frozen numbers.

| §11 item | Where it stands after C4 | C5 work package |
|---|---|---|
| S with 95 % CIs for ≥ 4 methods + null, pixel and attribute variants | Done for FastDiME, ACE, DiME (C2/C3); LDCE, TIME in C4 | WP-A (final tables), WP-C (more images) |
| Control-normalised ratio R with CIs for all five methods | CIs only for LDCE/TIME (C4); C3 methods have point estimates | WP-A |
| SDR on ρ ∈ {0.5, 0.9, 0.99} + Grad-CAM / RISE / occlusion reference SDRs | Marker shortcut only at ρ = 0.99; baselines only on the C0 models | WP-A (RISE, occlusion), WP-B (Grad-CAM, ρ sweep) |
| Cascading-randomisation curve per method with logit-scale control | FastDiME, ACE (C2/C3) | WP-C (DiME tier 2), LDCE/TIME from C4 |
| H1 and H2 answered with a test | Per chunk; not pooled | WP-A |
| One CF grid figure (methods × classifiers, same images) | Per chunk | WP-A |
| Code + CSVs public; figures reproduce from CSVs | CSVs per chunk under `research/milestones/` | WP-A (one `c5_tables` notebook) |

## 1. Shared inputs (frozen Kaggle datasets)

Every work package reads frozen outputs, never a live kernel. All are private on `nosherwantahir`. **Share each with the teammates' Kaggle usernames** (dataset page → *Settings → Sharing*).

| Dataset | Contents | Status |
|---|---|---|
| `nosherwantahir/gapc-c2-run1` | 128 px zoo checkpoints (C2), FastDiME CFs (250 images) | exists |
| `nosherwantahir/gapc-c3-run1` | ACE CFs (60 images) and DiME CFs (24 images) for every C3 arm, plus all C3 CSVs | created 2026-12-10 |
| `nosherwantahir/gapc-c4-run1` | 256 px zoo checkpoints, LDCE and TIME CFs, TIME tokens, C4 CSVs | created 2026-12-10 |

The C0 and C1 kernels are also read as `kernel_sources` (C0 checkpoints, C1's `eval_set.csv`), as in C3.

## 2. Work packages

GPU hours are **Kaggle quota hours** (wall time of a 2×T4 session), from C3's `timings.csv` and C4's gpusmoke timings. Each account has about 30 per week. The lead's account is nearly used up this week, so the heavy GPU work runs on M1's and M2's accounts first.

### WP-A (M1): final statistics and perturbation baselines

1. **Final tables (CPU only).** One notebook, `c5_tables`, reads the CSVs and CF files from the three datasets and writes:
   - `final_S.csv`: S with 95 % CI per method × family × distance (`clf_cosine` primary, `raw_cosine`, attribute vector);
   - `final_R.csv`: R = S_X / S_ctrl (ctrl = `attr_ctrl_hi`) with a paired bootstrap CI (2,000 resamples over images), **for all five methods** (recomputed from the C3 CFs; this closes the open item in C3 RESULTS §H1);
   - `final_h1.csv`: H1 as log-ratio differences between methods with CIs and Holm-corrected p, within each zoo (no paired test across the 128 px and 256 px zoos);
   - `final_h2.csv`: H2 (SDR, marker created, blond created, validity) per method with CIs;
   - figures: the forest plot of S and R for all five methods, the cascade curves, and the one CF grid.
   The metric functions (`diff_map`, `bootstrap_ci`, `ratio_ci`, `log_ratio_diff_ci`, `sdr_box`) are copied from `notebooks/kaggle/c4_ldce_time/src/c4_ldce_time.py`, which has the latest versions.
2. **RISE and occlusion reference maps** on both zoos (the C0 notebook has `rise` and `occlusion`; port them). For every classifier: maps on the same eval images, SDR for the marker arms, and the same twin-based S as the CF methods (so the baselines sit on the same plot). Cost: about 1–2 GPU-h at 128 px, 2–3 at 256 px.

### WP-B (M2): Grad-CAM and the classifiers the ablations need

1. **Grad-CAM** on both zoos, with SDR and twin-based S, exactly like WP-A.2 (the C0 notebook has `gradcam`). Under 1 GPU-h.
2. **Shortcut-strength sweep for the marker.** Train `planted_marker` at ρ = 0.5 and 0.9 (0.99 exists), and the marker **size** (4 and 16 px, 8 exists) and **colour** (green, and a skin-tone patch) variants at ρ = 0.99, at 128 px with the C2 recipe. About 7 new classifiers; training is cheap (C2: under 1 min per epoch).
3. **Run FastDiME and ACE on the new classifiers** (they are the cheapest methods): FastDiME on 250 images about 3 GPU-h; ACE on 60 images about 3 GPU-h. Output: S, R, SDR and "marker created" per arm. This is the "how strong or how visible must the cheat be before a method shows it?" result.
4. Freeze the new checkpoints and CFs as `gapc-c5-zoo-ablation`.

### WP-C (M3, lead): bigger runs and the guidance ablation

1. **More images for the expensive methods**, so all methods share one eval set:
   - ACE 60 → 250 images on the tier-1 arms: about 23 GPU-h, about 12 quota-h (two sessions);
   - DiME 24 → 100 images on the tier-1 arms: about 22 GPU-h, about 11 quota-h, plus its tier-2 (cascade) arms on 24 images;
   - LDCE and TIME image counts *(after C4)*, depending on C4's measured throughput.
2. **Guidance ablation: can a method be forced to paint the marker?**
   - FastDiME guidance scale λ_c ∈ {8, 15, 30, 60};
   - ACE attack budget L∞ ∈ {0.2 (official), 0.4, 0.8}, i.e. PGD step 1/255, 2/255, 4/255 over the same 50 steps (ACE's own `eps` is 1.0, so the step size is the real cap);
   - LDCE guidance on vs the shipped `guidance: free` *(after C4)*.
   - Arms: `baseline_s0`, two twins, `planted_marker`, `planted_attr_r1.0`, `null`, on 60 images.
   - Output: S, validity, marker created and image quality (LPIPS to the input) per setting. This tests whether "can't paint the marker" is the generator's limit or the method's budget (C3 RESULTS, threat 1).
3. Merge-ready outputs and the paper assembly (C6).

**Built:** items 1 (ACE, DiME) and 2 (ACE, FastDiME) are one notebook, `notebooks/kaggle/c5_wpc` (C3's code; resumable across sessions; smoke-tested, including a forced mid-run stop and resume that gives byte-identical CFs). It does not need WP-A or WP-B: it uses only judges trained in C0–C3. The LDCE items (fp32 same-device re-run, guided vs free) go in a C4-based notebook.

## 3. One rule for every output

Every work package writes CSVs with the **same columns** as `sensitivity.csv` (`method, family, tier, distance, S, ci_lo, ci_hi, p_perm, d_diff, d_equiv, n_twins, n_equiv_pairs, n_images, loso_min, loso_max, p_holm`), plus a `source` column naming the dataset. WP-A's `c5_tables` then only concatenates and recomputes the cross-method statistics. Results worth keeping are copied into `research/milestones/c5/run*/` as in earlier chunks; CF tensors and checkpoints stay in Kaggle datasets.

## 4. Running notebooks on a teammate's account

The notebooks are built by Claude from `src/*.py`, as before. To run one on your own account:
1. Make sure the datasets in §1 are shared with your Kaggle username.
2. Point the folder at your account: `python notebooks/kaggle/set_owner.py <folder> <kaggle-username>`. It changes only the kernel `id`; `dataset_sources` stay `nosherwantahir/...`. Don't commit that change (or commit it only in your own WP folder).
3. `kaggle kernels push -p <folder>` with your own Kaggle token. Never set `machine_shape`.
4. When it finishes: `kaggle kernels output <you>/<kernel> -p <folder>/output_run1`, then share the kernel back, or freeze its outputs as a dataset and share that.

## 5. Gate

C5 passes when:
- (i) `final_S.csv` and `final_R.csv` cover all five methods, with CIs, on the shared families;
- (ii) H1 and H2 each have a yes/no answer with a test, per zoo;
- (iii) Grad-CAM, RISE and occlusion have SDR and S on both zoos;
- (iv) the ρ sweep (marker 0.5 / 0.9 / 0.99) has SDR and S for at least FastDiME and ACE;
- (v) the guidance ablation has at least FastDiME and ACE;
- (vi) every figure in the paper plan regenerates from the committed CSVs with `c5_tables`.

## 6. Order

1. C4 results land *(tonight)*; freeze `gapc-c4-run1`; fix the *(after C4)* items above.
2. Share the three datasets with M1 and M2.
3. In parallel: WP-A.1 (CPU, can start at once), WP-B.1–2 (cheap), WP-C.1 on whichever account has quota.
4. WP-B.3 and WP-C.2 once the new classifiers exist.
5. WP-A.1 reruns on everything; results frozen; C6 starts.
