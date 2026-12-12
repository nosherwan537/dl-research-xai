# Ready-to-paste text for `paper/main.tex`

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
