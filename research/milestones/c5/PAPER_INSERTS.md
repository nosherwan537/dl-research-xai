# Ready-to-paste text for `paper/main.tex`

These are kept in a separate file so they don't clash with ongoing edits to `main.tex`. Each insert names the line it replaces.

## 1. LDCE reproducibility (replaces the third Limitations bullet, "Deviations from official settings")

Source: `LDCE_REPEAT.md`.

```latex
\item \textbf{Deviations from official settings.} LDCE ran with 200 instead of 500 steps, and TIME with a smaller generator and much less token training.
\item \textbf{LDCE is not bit-reproducible on GPU.} Two LDCE runs with the same seed, on the same GPU and in full precision, differ by 26\% of the classifier-attributable edit (34\% in half precision; 31\% between the two GPUs of our main run). The rounding of individual GPU operations is amplified over 200 guided steps. Because every classifier was run separately, this noise is part of the distances between twins, so it biases LDCE's $S$ and $R$ towards 1. Half against full precision changes LDCE's edit as much as a seed twin does (106\%). All LDCE runs in this paper use half precision.
```

## 2. Red-square removal test

This replaces the "One task, one direction" Limitations bullet once the results are in. The Kaggle run is `gapc-c5-removal`, and the numbers will go in `REMOVAL.md`. The text will be filled in from the results. Do not write it before then.
