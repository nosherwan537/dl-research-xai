# Start here

A plain-words guide for teammates. The detailed, technical version is in [`README.md`](README.md).

## The project in five lines

1. Some AI tools explain a photo model by **editing the photo**: "to make the model say *smiling*, add this smile."
2. Two parts work together: **the judge** (the model we explain; it only answers "smiling, yes or no?") and **the painter** (a big image AI that does all the drawing). The explanation tool makes the painter edit the photo a little at a time, keeping whatever moves the judge's answer.
3. Our test: **keep the painter, swap the judge.** A twin judge should get the same edit. A cheating judge (trained to say "smiling" whenever it sees a red square or blond hair) should get an edit that shows the cheat. A broken judge should get a very different edit.
4. Our "listening score" divides how different the edits are for a swapped judge by how different they are between two twins. 1 = the tool ignores the judge; higher = it listens.
5. So far: the tools **do** listen, partly. But **none of them shows the red-square cheat**: the best painted the square in 3 of 60 photos. The painter only knows how to draw real faces.

## Watch or read this first

- **Video, 5 minutes:** [`research/explainer/gapc_explainer.mp4`](research/explainer/gapc_explainer.mp4) (download it, or open it on GitHub).
- **Explainer page:** [`research/explainer/explainer.html`](research/explainer/explainer.html). Download the `research/explainer/` folder and open the page in a browser. It covers the five tools, what a score like 3.56 means, the red-square test step by step, the progress so far and who does what.

## The steps (milestones)

| Step | What it did | Status | Read |
|---|---|---|---|
| C0 | Setup: 30,000 face photos and the first judges | Done | [plan](research/05-project-plan.md) |
| C1 | First tool, FastDiME | Done | [design and plots](research/milestones/c1/) |
| C2 | Twin judges, stronger cheaters, a fair score | Done | [results](research/milestones/c2/RESULTS.md) |
| C3 | Two more tools, ACE and DiME | Done | [results](research/milestones/c3/RESULTS.md) |
| C4 | Last two tools, LDCE and TIME, with a much bigger painter (Stable Diffusion) | Running on Kaggle | [design](research/milestones/c4/DESIGN.md) |
| C5 | Bigger runs, extra checks, final statistics | Next, shared by the team | [who does what](README.md) |
| C6 | Write the paper | After C5 | |

Each `RESULTS.md` starts with a short summary. You can stop reading after it. (C1 has no separate write-up; its findings are repeated in C2 and C3.)

## The Kaggle notebooks

Each step runs as its own Kaggle notebook, because one Kaggle session lasts at most 12 hours and each step needs a different software setup. The code for each is in the repo under [`notebooks/kaggle/`](notebooks/kaggle/), and every folder has a README.

| Step | Kaggle notebook | Folder in this repo | Need to look? |
|---|---|---|---|
| C0 | `classifier-swap-sanity-check` | [`notebooks/kaggle/`](notebooks/kaggle/) | Only if curious |
| C1 | `gapc-c1-fastdime` | [`c1_fastdime/`](notebooks/kaggle/c1_fastdime/) | Only if curious |
| C2 | `gapc-c2-zoo-sensitivity` | [`c2_zoo_sensitivity/`](notebooks/kaggle/c2_zoo_sensitivity/) | **Yes**: the judges and the score code live here |
| C3 | `gapc-c3-ace-dime` | [`c3_ace_dime/`](notebooks/kaggle/c3_ace_dime/) | **Yes**: the latest finished step |
| C4 | `gapc-c4-ldce-time` | [`c4_ldce_time/`](notebooks/kaggle/c4_ldce_time/) | **Yes**, once it finishes |

You can skip two helper notebooks:
- `gapc-c2-metrics` only re-did C2's maths.
- `gapc-c4-gpusmoke` was a 40-minute trial run of C4 to catch bugs.

The notebooks are private on Nosherwan's Kaggle account. Ask for them to be shared with your Kaggle username if you want to open them there.

**One rule when editing:** each `.ipynb` is generated. Change the `src/*.py` file, then rebuild the notebook with `src/build_notebook.py` (the folder's README has the command).

## Who does what next

| Person | C5: bigger runs and checks | C6: paper |
|---|---|---|
| M1 | Final statistics for all five tools; two simple comparison methods (RISE, occlusion) | Experiments and results |
| M2 | Grad-CAM on all judges; train extra judges for the "how strong is the cheat" tests | Related work |
| M3 (Nosherwan) | Bigger runs of the five tools; the "how hard does the tool push" test | Intro, method, putting it together |

Everyone runs their part on **their own** Kaggle account (about 30 free GPU hours a week each). The full split is in [`README.md`](README.md) and [`research/HANDOFF.md`](research/HANDOFF.md).

## Plain word → what the code and papers call it

| Plain word | Repo / paper term |
|---|---|
| Judge | classifier |
| Painter | diffusion model, generator |
| Explanation tool | VCE method (FastDiME, DiME, ACE, LDCE, TIME) |
| Edited photo | counterfactual, CF |
| Twin judge | seed twin |
| Cheating judge | planted shortcut (`planted_marker`, `planted_attr`) |
| Broken judge | randomised classifier (`random`, `cascade_*`) |
| Listening score | S, sensitivity ratio |
| Twin-against-twins check | placebo |
| Painter on its own | null run; δ = CF − null |
| Pass/fail check for a step | gate |
