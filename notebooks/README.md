# Notebooks

## `00_classifier_swap_sanity_check.ipynb`

This is the shared starter notebook for the locked project, Gap C, the classifier-swap sanity check for diffusion VCEs.
- Plan: [`../research/05-project-plan.md`](../research/05-project-plan.md)

### Open in Colab
1. Push the repo to GitHub, or upload the `.ipynb` to Drive.
2. Open `https://colab.research.google.com/github/<org>/<repo>/blob/main/notebooks/00_classifier_swap_sanity_check.ipynb`, or use Drive → right-click → *Open with Colab*.
3. Choose *Runtime → Change runtime type → T4 GPU* (needed for full mode only).
4. Optional: mount Drive so that `data/`, `checkpoints/` and `results/` survive the session:
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   %cd /content/drive/MyDrive/dl-xai
   ```

On Kaggle the steps are the same: import the notebook and switch on the GPU T4 accelerator.

### Smoke mode vs full mode

| | Smoke (`SMOKE=1`, default) | Full (`SMOKE=0`) |
|---|---|---|
| Data | Synthetic 32×32 "faces", no download | CelebA via torchvision (manual download if Drive quota hits) |
| Eval images | 48 | 500 (fixed, balanced) |
| Zoo | baseline, 2 twins, ρ ∈ {0.5, 0.99}, 6 cascade copies, random | baseline, 4 twins, ρ ∈ {0.5, 0.9, 0.99}, 6 cascade copies, random |
| Device | CPU | GPU |
| Runtime | ~4 min on a laptop CPU (Apple Silicon, measured) | hours (zoo) + per-method VCE time (see plan §6) |
| Purpose | Check the pipeline runs end to end | Real results |

Smoke-mode numbers are pipeline checks only. Never report them.

To switch modes, run this before the setup cell (or set the variable in your shell):
```python
import os; os.environ["SMOKE"] = "0"
```

Run it locally from the repo root:
```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python torch torchvision numpy pandas matplotlib jupyter
SMOKE=1 .venv/bin/jupyter nbconvert --to notebook --execute notebooks/00_classifier_swap_sanity_check.ipynb --output /tmp/smoke.ipynb
```
`nbconvert` runs the kernel in `notebooks/`, so `results/`, `data/` and `checkpoints/` are created there. All three are gitignored.

### Who owns what

| § | Section | Owner |
|---|---|---|
| 0 | Overview | M3 |
| 1 | Setup, config dataclass | M3 |
| 2 | Data, planted-marker transform, decorrelated test split | M3 (marker: shared with M2) |
| 3 | Classifier zoo, cascading randomization, shortcut-reliance check | **M2** |
| 4 | 40-attribute oracle | **M1** |
| 5 | VCE methods: `generate_cf` interface, null baseline, external wrappers | **M3** |
| 6 | Metrics, bootstrap, permutation test | **M1** |
| 7 | Experiment runner → `results/*.csv` | M3 |
| 8 | Plots | M3 (stats: M1) |
| 9a | Grad-CAM | **M2** |
| 9b | RISE / occlusion | **M1** |

### Rules for editing
- Keep the `generate_cf(method, classifier, images, target)` signature and the CSV schemas stable. Every section depends on them.
- Clear outputs before committing: `jupyter nbconvert --clear-output --inplace <nb>`.
- Move code that grows past ~100 lines into `src/` modules and import it.
