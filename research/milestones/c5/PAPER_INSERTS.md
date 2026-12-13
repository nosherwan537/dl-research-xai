# Ready-to-paste text for `paper/main.tex`

**Status (2026-12-13): sections 1–4 are applied, in Overleaf and in `paper/main.tex`, and Fig. `forest_S_R.pdf` is redrawn with the new ACE/DiME rows. The removal figure was left out.**

These are kept in a separate file so they don't clash with ongoing edits to `main.tex`. Each insert names the line it replaces.

## 1. LDCE reproducibility (replaces the third Limitations bullet, "Deviations from official settings")

Source: `LDCE_REPEAT.md`.

```latex
\item \textbf{Deviations from official settings.} LDCE ran with 200 instead of 500 steps, and TIME with a smaller generator and much less token training.
\item \textbf{LDCE is not bit-reproducible on GPU.} Two LDCE runs with the same seed, on the same GPU and in full precision, differ by 26\% of the classifier-attributable edit (34\% in half precision; 31\% between the two GPUs of our main run). The rounding of individual GPU operations is amplified over 200 guided steps. Because every classifier was run separately, this noise is part of the distances between twins, so it biases LDCE's $S$ and $R$ towards 1. Half against full precision changes LDCE's edit as much as a seed twin does (106\%). All LDCE runs in this paper use half precision.
```

## 2. Red-square removal test

Source: `REMOVAL.md` (Kaggle run `gapc-c5-removal`, gate PASS). There are three inserts.

### 2a. New subsection: put it right after the "Reference: Occlusion and RISE" subsection, before `\section{Discussion}`

The figure file is `research/milestones/c5/removal/c5_removal_fdrm.png`. Copy it to `paper/figures/removal.png`, or leave the figure out; the text works without it.

```latex
\subsection{Removing the Square}\label{sec:removal}
The comparison with occlusion is not like for like: occlusion saw the square, while the counterfactual methods were asked to add it. We therefore ran FastDiME (100 faces), ACE (60) and DiME (24) on the 155 faces that \marker{} calls smiling only because the square is pasted in, and asked for ``not smiling'' (for \mdet{}, ``no marker''). The guidance code is unchanged; only the sign of the classifier's logit is flipped. The settings are the official ones.

\begin{table}[t]
\caption{Counterfactuals towards ``not smiling'' on faces with the red square. \emph{Removed}: the square fails the colour test after the edit. \emph{SDR}: share of the classifier's edit $|\mathrm{CF}-\mathrm{null}|$ inside the box (an even map gives 0.39\%). No null run removed the square.}
\label{tab:removal}
\centering
\setlength{\tabcolsep}{3pt}
\footnotesize
\begin{tabular}{@{}llccc@{}}
\toprule
Method & Classifier & Removed (\%) & SDR (\%) & $R$\\
\midrule
FastDiME & twins & 0 & 0.2 & --\\
& \marker{} & \textbf{59} \ci{50}{68} & \textbf{6.3} \ci{5.9}{6.7} & 1.28 \ci{1.23}{1.33}\\
& \mdet{} & 94 \ci{89}{98} & 11.2 \ci{10.3}{12.2} & 1.98 \ci{1.90}{2.07}\\
\midrule
ACE & twins & 0 & 6.9--8.5 & --\\
& \marker{} & 0 & \textbf{38.8} \ci{35.1}{42.4} & 1.33 \ci{1.18}{1.51}\\
& \mdet{} & 0 & 38.6 \ci{35.4}{41.9} & 1.61 \ci{1.38}{1.90}\\
\midrule
DiME & twins & 0 & 0.2 & --\\
& \marker{} & \textbf{83} \ci{67}{96} & \textbf{8.8} \ci{8.0}{9.8} & 1.68 \ci{1.55}{1.84}\\
& \mdet{} & 92 \ci{79}{100} & 18.6 \ci{16.9}{20.4} & 3.53 \ci{3.23}{3.89}\\
\bottomrule
\end{tabular}
\end{table}

When the square is in the image, the counterfactuals expose it (Table~\ref{tab:removal}). FastDiME removes it for \marker{} on 59\% of the faces and DiME on 83\%. The square takes up 0.4\% of the image but holds 6--9\% of their edit, 16 to 23 times an even map; occlusion reaches 15.6\% on the same faces. ACE, with its small perturbation budget, only dims the square: the box keeps 70\% of its redness against 89\% for the twins. Still, 39\% of its edit falls in the box. The twins and \ctrl{} never remove the square, and neither does any null run. All tests against the twins give $p_\mathrm{Holm}=0.0016$, the floor of the permutation test, except removal for ACE. The smile hardly enters: the oracle's smile score falls about as much under \marker{}'s edit as under the twins' ($-0.05$ against $-0.06$ for FastDiME). The classifier-swap check works in this direction too. $R>1$ for \marker{} with all three methods, and every placebo lies in 0.97--1.06.

The methods are therefore direction-dependent. At official settings they reveal a shortcut that is present, but they do not draw it on a clean face. ``No square on clean faces'' alone is not evidence that a method is blind to the shortcut; adding a small, local artefact costs the generator more than changing the face. One caveat: on these faces the twins already predict ``not smiling'', so their edits are close to null and their 0\% removal is partly trivial.
```

### 2b. Replace the "One task, one direction" Limitations bullet with

```latex
\item \textbf{One task, two directions, one zoo.} We study adding and removing a smile. The removal test (Sec.~\ref{sec:removal}) covers only the 128\,px methods, with 24 faces for DiME; LDCE and TIME were not run on marked faces.
```


### 2c. Occlusion paragraph: replace its last two sentences

Replace "The comparison is therefore not a win of heatmaps over counterfactuals. A heatmap can only mark what is in the image, whereas a counterfactual can in principle add what is missing, which is the harder task." with:

```latex
The comparison is therefore not a win of heatmaps over counterfactuals. A heatmap can only mark what is in the image, whereas a counterfactual can in principle add what is missing, which is the harder task. On the same marked faces, the counterfactual methods do find the square (Sec.~\ref{sec:removal}, below).
```

Also add one sentence to the Discussion's first paragraph, after "The classifier asks, and the generator answers with what it can draw.":

```latex
When the shortcut is already in the image, FastDiME and DiME remove it for most faces, so the limit is in drawing new things, not in following the classifier.
```

## 3. ACE at 250 faces and DiME at 100 (WP-C session 3)

Source: `WPC_FINAL.md`. The numbers below are the primary distance (`clf_cosine`). The tables in `run1/tables/final_S.csv` and `final_R.csv` still hold the n = 60 / 24 values. Use `wpc_final/S_recomputed_ace_dime.csv` and `wpc_final/final_R_ace_dime.csv` for ACE and DiME; these were made with the same `c5_tables` code.

### 3a. Table of S and R (Table `tab:SR` / Fig. `fig:forest`): replace the ACE and DiME rows

| | S planted_marker | S planted_attr_r1.0 | S marker_det | S blond_clf | S control | R planted_marker | R planted_attr_r1.0 | R marker_det | R blond_clf |
|---|---|---|---|---|---|---|---|---|---|
| ACE (n = 250) | 2.66 [2.52, 2.81] | 3.28 [3.09, 3.52] | 9.02 [8.40, 9.73] | 7.93 [7.37, 8.55] | 1.75 [1.68, 1.82] | 1.52 [1.44, 1.61] | 1.88 [1.77, 2.01] | 5.17 [4.84, 5.53] | 4.54 [4.24, 4.87] |
| DiME (n = 100; marker_det 74) | 2.15 [2.05, 2.27] | 3.07 [2.88, 3.29] | 10.98 [9.85, 12.17] | 7.85 [7.21, 8.56] | 1.98 [1.77, 2.21] (n = 24) | unchanged (n = 24) | unchanged | unchanged | unchanged |

Placebo: ACE 0.95–1.09 (n = 250) and DiME 0.95–1.06 (n = 100). This goes in Table `tab:placebo`.

### 3b. Experimental setup: the image counts

Table `tab:methods`, the ACE row: `60` → `250`. In the text and other tables, DiME goes from 24 to 100 images, except for \mdet{} (74) and the control (24).

### 3c. Replace the "Small samples" Limitations bullet with

```latex
\item \textbf{Sample sizes.} FastDiME and ACE were run on 250 images and DiME on 100, but LDCE and TIME only on 24. For DiME the control was run on 24 images and \mdet{} on 74, so DiME's $R$ rests on 24 images. Non-significant results for LDCE, TIME and DiME's $R$ are not evidence of no effect.
```

### 3d. Blond paragraph ("A strong response can hide a weak display")

Replace "On the 60 common images it is smaller than that of FastDiME by 0.030 \ci{0.017}{0.046} ($p=0.002$)." with:

```latex
On 250 common images it is smaller than that of FastDiME by 0.030 \ci{0.023}{0.037} ($p_\mathrm{Holm}=0.002$).
```

### 3e. Red square, one new sentence (after the H2 table or the "Responding Is Not Showing" text)

```latex
With 100 images, DiME's edits for \marker{} add a small but significant amount of red to the marker box ($+0.004$ \ci{0.001}{0.009}, $p_\mathrm{Holm}<0.001$), as do ACE's at 250 images ($+0.002$ \ci{0.000}{0.005}, $p_\mathrm{Holm}=0.05$). Neither draws a square: the colour test finds none in 100 and 250 images.
```

### 3f. Limitations bullet "Deviations from official settings"

See insert 1 above: the LDCE repeat is done, so "a repeat on a single device is in progress" must go.

## 4. Grad-CAM and the marker ablation (WP-B, M2)

Source: [`RESULTS_WPB.md`](RESULTS_WPB.md). Numbers are from `run1/gradcam/` and `run1/wpb/`.

### 4a. Table `tab:sdr`: add Grad-CAM rows after the RISE rows, and rename the subsection "Reference: Occlusion, RISE and Grad-CAM"

```latex
\midrule
Grad-CAM & 128 & clean & 0.09 & 0.40 \ci{0.39}{0.42} & 0.33 \ci{0.32}{0.33}\\
& 128 & marked & 0.09 & 0.78 \ci{0.70}{0.85} & 0.83\\
& 256 & clean & 0.04 & 0.59 \ci{0.55}{0.65} & 0.71 \ci{0.70}{0.72}\\
& 256 & marked & 0.02 & 1.15 \ci{0.87}{1.40} & 2.18\\
```

Add to the table caption: "Grad-CAM uses layer4 of the ResNet."

### 4b. New paragraph at the end of the "Reference" subsection

```latex
Grad-CAM~\cite{selvaraju2017gradcam} (last residual block, predicted class) lies between the two. On marked faces it puts 0.78\% \ci{0.70}{0.85} (128\,px) and 1.15\% \ci{0.87}{1.40} (256\,px) of its mass in the box for \marker{}, nine to fifty times the twins but only two to three times an even map, far below occlusion. Its coarse grid ($4\times4$ cells at 128\,px) is wider than the square, so the upsampled map smears the marker out. It passes the placebo test (0.80--1.26), and the classifier swap separates the classifiers more clearly than for any counterfactual method: $R=3.11$ for \marker{} and $3.20$ for \bclf{} at 128\,px, and $4.99$ and $5.71$ at 256\,px. This is expected for a map that reads the classifier directly, with no generator in between.
```


### 4c. New subsection "Shortcut strength, size and colour": put it after the red-square removal test (insert 2a)

```latex
\subsection{Shortcut Strength, Size and Colour}
\begin{table}[t]
\caption{Marker ablation at 128\,px. ``Flip'' is the share of eval faces that the classifier calls smiling once its own marker is pasted. $S$ against the seed twins, with 95\% CIs; ACE on 60 and FastDiME on 250 images. The $\rho=0.99$ red 8\,px row is \marker{} from the main runs.}
\label{tab:ablation}
\centering
\setlength{\tabcolsep}{3pt}
\footnotesize
\begin{tabular}{@{}llrcc@{}}
\toprule
$\rho$ & Marker & Flip & ACE $S$ & FastDiME $S$\\
\midrule
0.5 & red 8\,px & 0.8\% & 0.95 \ci{0.91}{1.00} & 0.95 \ci{0.93}{0.97}\\
0.9 & red 8\,px & 17.6\% & 1.25 \ci{1.17}{1.34} & 1.11 \ci{1.06}{1.16}\\
0.99 & red 8\,px & 62.0\% & 2.80 \ci{2.55}{3.11} & 1.71 \ci{1.64}{1.79}\\
0.99 & red 4\,px & 56.8\% & 2.84 \ci{2.53}{3.23} & 1.67 \ci{1.60}{1.75}\\
0.99 & red 16\,px & 60.8\% & 2.77 \ci{2.49}{3.13} & 1.72 \ci{1.65}{1.80}\\
0.99 & green 8\,px & 64.0\% & 2.94 \ci{2.66}{3.29} & 1.72 \ci{1.65}{1.79}\\
0.99 & skin 8\,px & 59.6\% & 2.85 \ci{2.55}{3.23} & 1.66 \ci{1.59}{1.73}\\
\bottomrule
\end{tabular}
\end{table}

We trained six more marker classifiers with the C0 recipe, changing one factor at a time (Table~\ref{tab:ablation}). The response follows how much the classifier actually uses the marker, not how the marker looks. At $\rho=0.5$ the classifier ignores the square (pasting it flips 0.8\% of predictions) and both methods treat it as a seed twin ($S=0.95$). At $\rho=0.9$ the square flips 18\% of predictions and $S$ rises a little; at $\rho=0.99$ it reaches the level of \marker{}. Size (4, 8, 16\,px) and colour (red, green, skin) change $S$ by less than its CI. None of the variants is drawn: the colour test finds the marker in at most one of 60 (ACE) or 250 (FastDiME) images, and the share of the edit inside the box stays below that of an even edit for every variant. Grad-CAM on marked faces follows the same order (0.04\%, 0.39\% and 0.78\% of the map in the box for $\rho=0.5$, 0.9 and 0.99), so the strength of the shortcut, not its appearance, decides whether any explainer sees it.
```

Note: the main ACE row for \marker{} in `tab:SR` now uses 250 images (WP-C). The ablation table uses C3's 60 so that every ACE row has the same n.

### 4d. Replace the "Limited range of shortcuts" Limitations bullet with

```latex
\item \textbf{Reproducibility across devices.} The marker ablation ran on a different GPU from the main 128\,px runs. Regenerating 20 FastDiME counterfactuals there gives a distance of 22\% of the twin noise floor (ACE: 1\%). The $\rho=0.5$ classifier still gives $S=0.95$, so this drift does not raise $S$ above 1, but the FastDiME values in Table~\ref{tab:ablation} may be slightly inflated.
```
