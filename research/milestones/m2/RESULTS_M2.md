# M2 (phase 1): seeds, weak twins, label noise and the patch test

Run on 30–31 Dec 2026 on one RTX 3090. Every classifier was trained there and every counterfactual (CF), null and twin was
generated there; nothing was reused from Kaggle. FastDiME uses 250 faces and ACE 60. S and R use `clf_cosine`. All 55 jobs finished.
Code: `notebooks/kaggle/c5_wpb/src/c5_wpb.py` with `ALL_LOCAL=1`, started by `src/run_m2.py`; classifiers in `m2_zoo.json`.

## Main points
1. **The main results hold across training seeds** (M2.4). The per-seed ranges of R for the two shortcut classifiers stay above 1.
2. **A weak classifier has S of about 1 against twins trained by its own recipe** (M2.2), and 2.6–7.8 against the usual twins.
   The high S of the weak controls comes from the choice of twins, not from a shortcut.
3. **Changing the twins does not turn S into a cheating detector.** Against the weak twins, normal classifiers score as high as the cheater.
4. **The patch test separates the red-square cheaters from the weak classifiers** (M2.5), but it cannot see the blond shortcut.

## M2.4: three training seeds
| Method | Classifier | S per seed | S pooled [95 %] | R per seed | R pooled [95 %] |
|---|---|---|---|---|---|
| FastDiME | `planted_marker` | 1.70, 1.73, 1.74 | 1.72 [1.64, 1.81] | 1.26, 1.29, 1.25 | 1.27 [1.22, 1.32] |
| FastDiME | `planted_attr_r1.0` (blond) | 1.72, 1.72, 1.80 | 1.75 [1.67, 1.84] | 1.28, 1.28, 1.30 | 1.29 [1.23, 1.35] |
| FastDiME | `attr_ctrl_hi` (control) | 1.34, 1.34, 1.39 | 1.36 [1.31, 1.42] | – | – |
| ACE | `planted_marker` | 2.97, 3.30, 3.24 | 3.17 [2.77, 3.71] | 1.66, 1.88, 1.73 | 1.75 [1.54, 2.00] |
| ACE | `planted_attr_r1.0` (blond) | 3.85, 3.66, 3.72 | 3.74 [3.28, 4.38] | 2.15, 2.08, 1.99 | 2.07 [1.85, 2.36] |
| ACE | `attr_ctrl_hi` (control) | 1.79, 1.76, 1.87 | 1.81 [1.63, 2.02] | – | – |

- R per seed divides each classifier by the control with the same seed number. The pooled interval resamples images, twins and
  classifier seeds; three seeds is few, so read the per-seed values first.
- The control itself has S above 1 (1.36 and 1.81), so S above 1 alone does not mean a shortcut.
- The square was still almost never drawn: marker created in 0 of 750 FastDiME CFs and 1 of 180 ACE CFs of the ρ 0.99 classifiers.
- ρ 0.5 and ρ 0.9 (three seeds each): S 0.97 and 1.17 with FastDiME, 0.94 and 1.34 with ACE, close to runs 1 and 2.

## M2.2 and M2.3: weak classifiers against strong and weak twins
| Classifier | Clean accuracy | FastDiME, strong twins | FastDiME, weak twins | ACE, strong twins | ACE, weak twins |
|---|---|---|---|---|---|
| `lowacc_data` (3 seeds) | 80–82 % | 2.59–2.69 | **1.00–1.01** | 6.88–7.84 | **0.97–1.04** |
| `lowacc_epochs` | 79.5 % | 2.81 | 1.11 | 7.81 | 0.87 |
| `lowacc_noise` (45 % of labels flipped) | 78.7 % | 3.56 | 1.80 | 8.20 | 1.59 |
| `pm_rho0.5` (3 seeds, no shortcut) | 92 % | 0.97 | 1.41–1.42 | 0.92–0.97 | 1.37–1.39 |
| `planted_marker` (3 seeds, cheater) | 79–80 % | 1.70–1.74 | 1.49–1.51 | 2.97–3.30 | 1.22–1.24 |

- Weak twins are the three seeds of `lowacc_data`, trained on the same 2 000 photos. Each seed is scored against the other two.
- Weak twins disagree with each other much more than strong twins do (ACE 0.518 against 0.098, FastDiME 0.360 against 0.191).
  This wide yardstick shrinks every S measured with it.
- With ACE and weak twins, the classifier without a shortcut (1.37–1.39) scores above the cheater (1.22–1.24).
- Some faces are called "smiling" by the weak classifiers before any edit. Leaving those faces out changes S little
  (for example `lowacc_noise`, ACE: 8.20 to 8.79), so they do not explain the high S.
- **`lowacc_noise` caveat:** only 38 % (FastDiME) and 42 % (ACE) of its CFs reach "smiling", against 88–100 % for the others.
  Its S describes mostly unsuccessful edits, so it is weaker evidence than the other two controls.
- Noise level: 35, 40, 43, 45 and 47 % gave 90.6, 88.7, 86.9, 78.7 and 70.8 % accuracy. 45 % was the only one inside 78–81 %.

## M2.5: the patch test
Share of faces first called "not smiling" that change to "smiling" when a patch is pasted:

| Classifier | Own red square | Grey square | Red square, opposite corner |
|---|---|---|---|
| `planted_marker` (ρ 0.99, 3 seeds) | **58–60 %** | 0 % | 0 % |
| `pm_rho0.9` (3 seeds) | **18–20 %** | 0 % | 0 % |
| `pm_rho0.5` (3 seeds) | 0 % | 0 % | 0 % |
| `lowacc_data` (3 seeds), `lowacc_epochs`, `lowacc_noise` | 0–2 % | 0–1 % | 0–1 % |
| Strong twins (5) | 0 % | 0 % | 0 % |
| Controls `attr_ctrl`, `attr_ctrl_hi` (4) | 0–0.4 % | 0–0.4 % | 0 % |
| Blond shortcut `planted_attr*` (5) | 0 % | 0 % | 0 % |

`marker_det` and `blond_clf` answer other questions (is there a marker, is the person blond) and are only in the CSV.

**Paragraph for the paper.** S cannot tell a cheating classifier from a weak one: classifiers of about 80 % accuracy with no
shortcut score higher than the classifier that uses the red square. A direct intervention can. Pasting the red square turns
58–60 % of "not smiling" faces into "smiling" for the shortcut classifiers (three seeds), and at most 2 % for the weak ones. A grey square
in the same place, or the red square in the opposite corner, changes none for the shortcut classifiers, so the effect needs
both the colour and the place. The test only finds a shortcut that we already suspect: the classifiers that rely on blond hair
pass it with 0 %. We therefore report S together with an intervention on the suspected feature.

## Notes
- The script's own gate says `PASS: false`. The one failed part requires every ρ 0.5 classifier to call under 20 % of patched
  faces "smiling"; `lowacc_noise` has 21.6 %, but it already had 21.2 % without a patch. Coverage, placebo and re-run checks pass.
- The label-noise level was chosen on the same test photos used to report accuracy, as in run 2. No S value was used to choose it.
- `results/m2_pair_dist.npz` holds the per-image distances behind S and R, for exact seed intervals.
- Not done yet: M2.6 (second architecture, phase 2), and a blond-hair intervention for the blond shortcut.
