# M1.4 paragraphs for the paper (for Nosherwan)

Numbers were checked against the CSVs in git. Section names refer to the current `paper/main.tex`.

## 1. Statistics: replace the last part of the paragraph (Holm families and sign-flip assumptions)
```latex
We correct for multiple tests with Holm's procedure~\cite{holm1979simple}, separately within each family of related questions. For $S$, a family is all swapped classifiers of one method under one distance; for $R$, the same without the control; for comparisons between methods, all primary comparisons within one zoo (15 at 128\,px, 3 at 256\,px). For the red-square share of heatmaps, it is all marker classifiers over all explainers, zoos and inputs. There is no correction across families. With 5{,}000 permutations the smallest possible uncorrected $p$ is 0.0002, so many corrected values sit at this floor.

The sign-flip test assumes that, under the null hypothesis, the per-image differences are independent across images and symmetric around zero. Symmetry is not guaranteed, because $u_X$ averages 5 distances and $v$ averages 10. The bootstrap intervals do not need this assumption, and they lead to the same decision at the 5\% level (uncorrected) in every $S$ and $R$ test of the main counterfactual runs. Both procedures treat the trained classifiers as fixed: they generalise to new images, not to new training runs.
```

## 2. New: when S is not reported
```latex
$S$ is a ratio and is meaningless when its denominator is almost zero. We report $S$ only if the mean twin distance is at least 0.01 and all placebo values lie in $[0.8,1.25]$. The placebo band was fixed in advance; the 0.01 threshold was set afterwards, in the gap between RISE ($\le0.005$ in both variants) and every other explainer ($\ge0.033$). If a method returns the same edit for every classifier, both distances are zero and $S$ is undefined, not 1; we then say that the method ignores the classifier.
```

## 3. Table: absolute distances (M1.2)
```latex
\begin{table}[t]
\caption{Mean cosine distances behind Table~\ref{tab:SR}: between two seed twins, and between the twins and a swapped classifier. $S$ is a column divided by the first. Random is on fewer images (FastDiME 150, ACE 60, DiME 24), with its own twin distance.}
\label{tab:abs}
\centering
\footnotesize
\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & Twins & \ctrl{} & \marker{} & \blond{} & \bclf{} & \rnd{}\\
\midrule
FastDiME & 0.192 & 0.261 & 0.329 & 0.333 & 0.589 & 0.783\\
DiME & 0.073 & 0.148 & 0.156 & 0.223 & 0.569 & 0.791\\
ACE & 0.108 & 0.188 & 0.287 & 0.354 & 0.855 & 0.984\\
LDCE & 0.203 & 0.271 & 0.381 & 0.391 & 0.549 & 0.531\\
TIME & 0.219 & 0.306 & 0.412 & 0.445 & 0.424 & --\\
\bottomrule
\end{tabular}
\end{table}
```
DiME's control is on 24 images (twin distance there: 0.075).
Point worth making: DiME's high $S$ comes from its small twin distance. In absolute terms \marker{} moves DiME least of all five methods (0.156).

## 4. Grad-CAM placebo: replace "It passes the placebo test (0.80--1.26), and"
```latex
On marked faces at 128\,px one placebo value (1.256) falls just outside our band of $[0.8,1.25]$, so there we report only $R$, which does not use the twin distance; all other placebo values lie inside it (0.80--1.25). The classifier swap separates
```
Then continue: "the classifiers more clearly than ...".

## 5. Two flip rates (80 % and 62 %): add to the caption of the ablation table
```latex
The flip rate of \marker{} is 80\% in Table~\ref{tab:zoo} but 62\% here because the images differ. Table~\ref{tab:zoo} uses test images from all four combinations of smile and hair colour that the classifier calls not smiling; these include smiling faces that it misses without the square. Here we use the 250 evaluation faces, which are all not smiling and not blond.
```
Both rates are among images the classifier calls not smiling. That missed smiles flip more easily is our likely explanation; we have not tested it.
In Discussion, change "flips on a red square in about 80\% of cases" to "flips on a red square in 62--80\% of cases, depending on the images".

## 6. p = 0.16 is not "no effect": replace the last sentence of the first paragraph under "All Five Methods Respond"
```latex
After normalising by the control, both shortcuts still stand out, except for DiME on the red square ($R=1.10$ \ci{0.98}{1.25}, $p=0.16$). This is not evidence that DiME ignores the square: with 24 images the interval allows anything from no difference to one of about 25\%, which includes FastDiME's value of 1.26 almost exactly at its edge.
```

## 7. Seeds (exact, replaces the earlier version of this insert)
Replace the last sentence of "Shortcut strength and classifier quality move together":
```latex
We trained three classifiers each for $\rho=0.5$ and $\rho=0.9$. When images, twins and trained copies are all resampled, $S$ at $\rho=0.9$ stays above 1 for FastDiME (1.17 \ci{1.10}{1.23}) and ACE (1.34 \ci{1.20}{1.51}), while at $\rho=0.5$ it does not differ from 1 (0.97 \ci{0.93}{1.01} and 0.94 \ci{0.86}{1.03}).
```
Add after the main $S$/$R$ results:
```latex
\textbf{Training seeds.} We repeated the main comparison with three training seeds of \marker{}, \blond{} and \ctrl{}, and resampled images, twins and trained copies together. $R$ stays above 1 for the red square (FastDiME 1.27 \ci{1.21}{1.32}, ACE 1.75 \ci{1.54}{2.01}) and for blond hair (1.29 \ci{1.23}{1.35} and 2.07 \ci{1.84}{2.36}). Three seeds are few for a bootstrap, but $t$ intervals over the three copies alone also exclude 1. DiME, LDCE and TIME were run with one training seed only.
```
These come from the 3090 run, so they differ slightly from the single-seed values in the main table. State this in the caption or text.
In insert 1, the sentence "Both procedures treat the trained classifiers as fixed" stays true for the main table; add "except in the training-seed analysis".

## 8. New: known-answer tests (M1.1), after "The Check Is Calibrated"
```latex
\textbf{Edits with a known answer.} We also computed $S$ for synthetic edits built from the saved counterfactuals (FastDiME on 250 images, ACE on 60, DiME on 24). Three FastDiME runs without any classifier, compared with each other, give $S=1.00$ \ci{0.98}{1.01}. An ideal shortcut editor, which adds the full red square to a twin's edit, gives $S=2.68$ (FastDiME), 7.25 (ACE) and 6.59 (DiME) and puts 18--50\% of the edit into the marker box. However, a twin's edit with its pixels shuffled scores even higher (4.25, 9.74 and 11.26), with only the 0.4\% of an even map in the box. A high $S$ therefore means that an explanation \emph{differs} from those of the twins. It does not mean that the explanation is faithful, or that the classifier uses a shortcut; $S$ must be read together with a measure of the feature itself.

The same test shows how sensitive that measure is. A square painted at only 10\% opacity already puts 2.1\% (FastDiME), 9.7\% (ACE) and 2.6\% (DiME) of the edit into the box. The real edits for \marker{} reach only about 0.1\%.
```
