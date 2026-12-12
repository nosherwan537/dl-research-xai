# C5 WP-C, session 1: the edit-budget ablation, plus the first part of the ACE/DiME extension

| Run | Kernel | Date | Time |
|---|---|---|---|
| Session 1 | `gapc-c5-wpc` (v1) | 2026-12-11 → 12 | 10.8 h on 2× T4 (11.5 h budget) |

Files: `wpc_s1/` (CSVs, figures, grids, log). The CFs were frozen as the private dataset `nosherwantahir/gapc-c5-wpc-s1`, which session 2 reads.

**Gate (WP-C): PASS.** All four checks passed:
- (i) the ablation ran for all six settings × 7 classifiers;
- (ii) the placebo passes for every method and setting;
- (iii) progress: nothing failed, but the extension is not complete;
- (iv) the extension check passes: all 26 reused prefixes are byte-identical to C3's CFs, and `fd8` is pixel-identical to C2 on every image where C2 stopped at λ_c = 8.

## 1. "Can't, not won't" needs a qualifier: pushed hard, the methods sometimes can

Setup: 60 images and 7 classifiers per setting.
- ACE ran at PGD step 1/255 (official, from C3), 2/255 and 4/255.
- FastDiME ran at its usual λ_c escalation (8→10→15) and at fixed λ_c of 8, 15, 30 and 60.
- "Added" means the oracle sees a marker or blond hair in the CF that the original lacked.

| Setting | `marker_det`: marker added | `planted_marker`: marker added | `blond_clf`: blond added | `planted_attr_r1.0`: blond added | Twins: blond added | LPIPS (twins) |
|---|---|---|---|---|---|---|
| ACE 1/255 (official) | 5 % [0, 12] | 0 % | 0 % | 2 % | 2 % | 0.010 |
| ACE 2/255 | 8 % [2, 17] | 2 % | 0 % | 2 % | 2 % | 0.009 |
| ACE 4/255 | 12 % [5, 20] | 2 % | 0 % | 2 % | 2 % | 0.008 |
| FastDiME 8→15 (official) | 0 % | 0 % | 7 % [2, 13] | 8 % | 2–3 % | 0.068 |
| FastDiME λ 15 | 0 % | 0 % | 10 % | 13 % | 5 % | 0.077 |
| FastDiME λ 30 | 7 % [2, 13] | 0 % | 13 % | 20 % [10, 30] | 7 % | 0.100 |
| FastDiME λ 60 | **23 % [13, 35]** | 3 % | **23 % [13, 33]** | **33 % [22, 47]** | 3 % | 0.165 |

What this shows:
- **At the official settings the C2–C4 finding stands.** No method adds the marker, and blond hair barely appears.
- **Pushed past the official settings, both methods start to draw the feature, at a price.** At λ_c = 60, FastDiME adds the marker for a quarter of `marker_det` explanations and blond hair for a quarter to a third of the blond classifiers. The edits become about 2.5× larger (LPIPS 0.068 → 0.165, and 0.25 for `planted_attr_r1.0`). ACE at 4/255 adds the marker in 12 % of cases, with no blond hair. So the honest wording is: **"can't at the published settings; can partly when pushed far beyond them, at the cost of much larger, less realistic edits".**
- **New: the shortcut model still gets no marker even when pushed (≤ 3 %), while the pure marker detector does (12–23 %).** The generator *can* draw the marker under enough pressure, but the shortcut model's gradient sends the edit elsewhere, toward the actual smile. For the marker shortcut, the explanation's silence is partly "won't", not only "can't". The blond shortcut behaves differently: `planted_attr_r1.0` gets *more* blond than `blond_clf` at λ ≥ 15.
- **The calibration holds at every setting.** Placebo S is between 0.88 and 1.13 for all six settings. The order twins < shortcut models < single-cause detectors is the same at every setting. Raising the edit budget lowers S somewhat (ACE `marker_det` 9.2 → 5.9), because the twins' edits grow too.

## 2. Extension: ACE 60 → 250 images, DiME 24 → 100

- **ACE:** all 9 extension arms reached 250 images.
- **DiME:**
  - 5 arms reached 100 (null and four twins);
  - `planted_marker` stopped at 64 and `planted_attr_r1.0` at 74;
  - `marker_det` and `blond_clf` were not reached before the deadline.

**Problem found after the run:** S uses the images that *every* twin has. The design reused `twin_s4` at its C3 size (ACE 60, DiME 24), so **this session's S values are still at n = 60 (ACE) and n = 24 (DiME)**, identical to C3. The extension images are kept but don't count yet.

**Fix (in the code since this commit):** `twin_s4` moved into the extension tiers. Session 2 (`v2`, pushed 2026-12-12 13:30 PKT, 5 h budget) was already running with the old list and continues the unfinished DiME arms. Session 3 will extend `twin_s4` (about 1 h ACE + 1.5 h DiME of GPU time) and finish whatever DiME arms remain.

## Next

1. Session 2 output → freeze as `gapc-c5-wpc-s2`.
2. Session 3 (twin_s4 + leftovers) → final S at ACE n = 250, DiME n = 100.
3. The LDCE same-GPU repeat test (`gapc-c5-ldce-rep`, pushed 2026-12-12) runs in parallel.
