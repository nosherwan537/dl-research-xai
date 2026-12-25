# %% [markdown]
# # M1.1 + M1.3: test S and R on known answers, and bootstrap over classifier seeds
#
# **CPU only. Set Accelerator = None.** Nothing is trained or generated. The notebook reads the saved counterfactuals (CFs).
#
# **Inputs (Add Input):** `nosherwantahir/gapc-c2-run1` (FastDiME) and `nosherwantahir/gapc-c3-run1` (ACE, DiME).
# Optional: a dataset with Ammer's `results/cf/*.pt` files (`pm_rho0.5`, `pm_rho0.5_s1`, ... `pm_rho0.9_s2`). If it is attached,
# section 6 uses all three classifier seeds; if not, that part is skipped and says so.
#
# | Output (`results/`) | What |
# |---|---|
# | `m1_known_cases.csv` | S, R, SDR and marker-created rate for edits whose right answer we know |
# | `m1_expectations.csv` | the expectation written down before the run, and whether it was met |
# | `m1_floor.csv` | absolute twin distance, the rounding floor of the saved images, and the denominator rule |
# | `m1_hier.csv` | S and R with image-only, twin + image, and (if available) classifier seed + twin + image intervals |
# | `fig_known_cases.png` | the known cases on one axis |

# %% [markdown]
# ## 1. Load the counterfactuals

# %%
import itertools
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

INPUT_ROOT = Path(os.environ.get("GAPC_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("GAPC_OUT", "/kaggle/working")) / "results"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_BOOT, EPS = 0, 2000, 1e-8
BAND = (0.8, 1.25)            # placebo band fixed before C3
MIN_DENOM = 0.01              # denominator rule, see section 3
CTRL = "attr_ctrl_hi"
TWINS = ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "twin_s4"]
METHODS = ["fastdime", "ace", "dime"]
LABEL = {"fastdime": "FastDiME", "ace": "ACE", "dime": "DiME"}
SEED_ARMS = {"pm_rho0.5": ["pm_rho0.5", "pm_rho0.5_s1", "pm_rho0.5_s2"],
             "pm_rho0.9": ["pm_rho0.9", "pm_rho0.9_s1", "pm_rho0.9_s2"],
             "planted_marker": ["planted_marker", "planted_marker_s1", "planted_marker_s2"],
             "planted_attr_r1.0": ["planted_attr_r1.0", "planted_attr_r1.0_s1", "planted_attr_r1.0_s2"],
             CTRL: [CTRL, CTRL + "_s1", CTRL + "_s2"]}

CF = {}
for p in sorted(Path(d) / f for d, _, fs in os.walk(INPUT_ROOT, followlinks=True) for f in fs if f.endswith(".pt")):
    m, a = p.stem.split("__", 1) if "__" in p.stem else ("fastdime", p.stem)      # C2 files carry no method prefix
    known = a in TWINS or a.startswith("null") or a in ("marker_det", "blond_clf", "random") or any(a in v for v in SEED_ARMS.values())
    if m not in METHODS or not known or "checkpoints" in p.parts:
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "cf" not in ck or ck["cf"].shape[-1] != 128:
        continue
    meta = ck.get("meta", {})
    if meta.get("inputs", "eval") != "eval" or (m == "fastdime" and not meta.get("mask", True)):
        continue
    key = f"{m}:{a}"
    if key in CF and len(CF[key]["cf"]) >= len(ck["cf"]):       # the same arm in two datasets: keep the longer run
        continue
    CF[key] = {k: ck[k] for k in ("cf", "null_cf", "stream") if k in ck} | {"ids": [str(i) for i in meta.get("ids", [])]}

for m in METHODS:
    print(f"{LABEL[m]:9s}", {k.split(":")[1]: len(v["cf"]) for k, v in CF.items() if k.startswith(m + ":")})
    missing = [a for a in TWINS + [CTRL, "planted_marker"] if f"{m}:{a}" not in CF]
    assert not missing, f"{m}: missing {missing}. Attach gapc-c2-run1 (FastDiME) and gapc-c3-run1 (ACE, DiME)."
ref = max((v["ids"] for v in CF.values()), key=len)
bad = [k for k, v in CF.items() if v["ids"] and v["ids"] != ref[:len(v["ids"])]]
assert not bad, f"image ids do not line up: {bad}"

# %% [markdown]
# ## 2. Metrics (same definitions as C3-C5)
#
# δ = CF − matched null; edit map = mean |δ| over colour channels; d = 1 − cosine between two maps.

# %%
def fl(x):
    return x.float() / 255 if x.dtype == torch.uint8 else x.float()


def null_of(m, a):
    e = CF[f"{m}:{a}"]; n = len(e["cf"])
    if m == "ace":
        return fl(e["null_cf"])
    xn = torch.full((n, 3, 128, 128), float("nan"))
    if m == "dime":
        q = min(n, len(CF["dime:null"]["cf"])); xn[:q] = fl(CF["dime:null"]["cf"][:q])
        return xn
    for k in [k for k in CF if k.startswith("fastdime:null_k")]:
        sel = (e["stream"][:n] == int(k.split("null_k")[1])).nonzero().squeeze(1)
        sel = sel[sel < len(CF[k]["cf"])]
        xn[sel] = fl(CF[k]["cf"])[sel]
    return xn


def emap(cf, null):
    return (cf - null).abs().mean(1)


def dist(a, b):
    """Per-image cosine distance. NaN if a map is missing; 0 if both maps are empty (the method did nothing twice)."""
    n = min(len(a), len(b)); a, b = a[:n].flatten(1).double(), b[:n].flatten(1).double()
    na, nb = a.norm(dim=1), b.norm(dim=1)
    c = (a * b).sum(1) / (na * nb).clamp_min(EPS)
    c = torch.where((na < EPS) & (nb < EPS), torch.ones_like(c), c)
    return (1 - c).clamp_min(0).numpy()


BOX = (slice(8, 16), slice(8, 16))                # marker box: 8 x 8 px, 1/256 of the image
MOUTH = (slice(82, 108), slice(42, 86))           # CelebA-aligned mouth region after resize + centre crop to 128 px
RED = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)


def share(M, box):
    return (M[(slice(None),) + box].flatten(1).sum(1) / M.flatten(1).sum(1).clamp_min(EPS)).numpy()


def created(cf, null):
    has = lambda x: (x[(slice(None), slice(None)) + BOX] - RED).abs().mean(dim=(1, 2, 3)) < 0.25
    return (has(cf) & ~has(null)).float().numpy()


def boot_idx(n):
    return np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))


def ratio(u, v):
    """Ratio of means + paired image bootstrap. Undefined (NaN) when the denominator breaks the rule of section 3."""
    ok = ~(np.isnan(u) | np.isnan(v)); u, v = u[ok], v[ok]
    if v.mean() < MIN_DENOM:
        return np.nan, np.nan, np.nan
    ix = boot_idx(len(u)); b = u[ix].mean(1) / np.maximum(v[ix].mean(1), EPS)
    return u.mean() / v.mean(), *np.percentile(b, [2.5, 97.5])


MAP, NUL = {}, {}
for k in CF:
    m, a = k.split(":")
    if not a.startswith("null"):
        NUL[k] = null_of(m, a); MAP[k] = emap(fl(CF[k]["cf"]), NUL[k])
print(len(MAP), "edit maps")

# %% [markdown]
# ## 3. How small may the denominator be?
#
# S divides by the mean twin distance. Two things can make that meaningless: the method ignores the classifier (0/0), or the twin
# maps are almost identical, as for RISE (about 0.00002). **Rule:** S is reported only if
# 1. the mean twin distance is at least **0.01**, and
# 2. every held-out twin (placebo) has S inside [0.8, 1.25].
#
# If the numerator and the denominator are both zero, S is *undefined* ("the method ignores the classifier"), never 1.
# R does not use the twin distance, so R needs rule 1 for the control's distance only.
#
# The table also shows the **rounding floor**: how far a map moves only because CFs are saved with 8 bits per channel.

# %%
rng = torch.Generator().manual_seed(SEED)
fr = []
for m in METHODS:
    T = [f"{m}:{t}" for t in TWINS]
    V = np.stack([dist(MAP[a], MAP[b]) for a, b in itertools.combinations(T, 2)])
    k = T[0]; d8 = lambda t: (torch.rand(t.shape, generator=rng) - 0.5) / 255
    jit = emap(fl(CF[k]["cf"]) + d8(NUL[k]), NUL[k] + d8(NUL[k]))
    plac = []
    for h in T:
        rest = [t for t in T if t != h]
        plac.append(np.nanmean(np.mean([dist(MAP[t], MAP[h]) for t in rest], 0))
                    / np.nanmean(np.mean([dist(MAP[a], MAP[b]) for a, b in itertools.combinations(rest, 2)], 0)))
    vm = np.nanmean(V)
    fr.append(dict(method=m, n_images=V.shape[1], twin_distance=vm, rounding_floor=np.nanmean(dist(MAP[k], jit)),
                   placebo_min=min(plac), placebo_max=max(plac), denom_ok=vm >= MIN_DENOM,
                   placebo_ok=min(plac) >= BAND[0] and max(plac) <= BAND[1]))
floor = pd.DataFrame(fr); floor["S_reportable"] = floor.denom_ok & floor.placebo_ok
floor.to_csv(OUT / "m1_floor.csv", index=False)
print(floor.round(4).to_string(index=False))

# %% [markdown]
# ## 4. Edits whose right answer we know
#
# Each case takes the place of the swapped classifier X. Cases built from a twin use each of the five twins in turn as the base and
# compare with the **other four**, so the base never meets itself. S is the mean over the five bases; `base_min`/`base_max` show the spread.
# For `correct_edit` the mean over the five bases is 1 **by construction**, so only `base_min`/`base_max` carry information there.
#
# | Case | What it is | Expected |
# |---|---|---|
# | `no_judge_vs_no_judge` | twins *and* X are differences between two runs without a classifier (FastDiME only: it has three null runs) | S ≈ 1 |
# | `correct_edit` | the held-out twin itself: the right smile edit | S ≈ 1 |
# | `correct_edit_x2` | the same edit, twice as strong | S ≈ 1 (cosine ignores strength) |
# | `mouth_only` | the correct edit, kept only in the mouth region | dose case, no fixed expectation |
# | `no_judge_vs_twins` | one no-classifier difference compared with *real* twins (FastDiME only) | S > 1.25 |
# | `shuffled` | the twin's edit map with its pixels shuffled: same size, random place | S > 1.25 |
# | `other_face` | the twin's edit made for a different face | S > 1.25 |
# | `noise_only` | random noise of the same mean size | S > 1.25 |
# | `noise_added_*` | correct edit plus noise of 10-100 % of its size | dose case |
# | `square_*` | correct edit plus the red square at 10-100 % opacity (the ideal shortcut editor) | at 100 %: S > 1.25, SDR ≥ 10 × an even map, square created |
# | `square_only` | nothing but the square | S > 1.25, SDR ≈ 1 |
# | `ignores_judge` | the same edit for every classifier | S undefined |
#
# Two expectations matter for how we read S. `no_judge_vs_twins`, `shuffled` and `noise_only` should score **high**, although they show no
# shortcut: S says "different from the twins", not "faithful" and not "cheating". SDR has to separate them from the square editor.

# %%
rows = []


def add(m, case, us, v, uc, extra):
    """us: one per-image distance array per base twin."""
    u = np.mean(us, 0); n = min(len(u), len(v), len(uc)); u, v, uc = u[:n], v[:n], uc[:n]
    S, lo, hi = ratio(u, v); R, rlo, rhi = ratio(u, uc)
    per = [np.nanmean(x) for x in us]; vm = np.nanmean(v)
    rows.append(dict(method=m, case=case, n_images=int((~np.isnan(u)).sum()), d_X=np.nanmean(u), d_twins=vm, d_ctrl=np.nanmean(uc),
                     S=S, S_lo=lo, S_hi=hi, base_min=min(per) / vm if vm >= MIN_DENOM else np.nan,
                     base_max=max(per) / vm if vm >= MIN_DENOM else np.nan, R=R, R_lo=rlo, R_hi=rhi, **extra))


for m in METHODS:
    T = [f"{m}:{t}" for t in TWINS]
    v = np.mean([dist(MAP[a], MAP[b]) for a, b in itertools.combinations(T, 2)], 0)
    uc = np.mean([dist(MAP[t], MAP[f"{m}:{CTRL}"]) for t in T], 0)

    def build(case, k, seed):
        """(edited image or None, edit map) for a case built on twin k."""
        cf, nl, M = fl(CF[k]["cf"]), NUL[k], MAP[k]
        g = torch.Generator().manual_seed(seed); l1 = M.flatten(1).mean(1).view(-1, 1, 1, 1)
        noise = lambda f: torch.randn(cf.shape, generator=g) * f * l1 * (np.pi / 2) ** 0.5      # mean |noise| = f * mean |edit|
        if case == "correct_edit":
            return cf, M
        if case == "correct_edit_x2":
            return None, 2 * M
        if case == "mouth_only":
            Z = torch.zeros_like(M); Z[(slice(None),) + MOUTH] = M[(slice(None),) + MOUTH]
            return None, Z
        if case == "shuffled":
            p = torch.rand(M.flatten(1).shape, generator=g).argsort(1)
            return None, M.flatten(1).gather(1, p).view_as(M)
        if case == "other_face":
            return None, M.roll(1, 0)
        if case == "noise_only":
            return None, noise(1.0).abs().mean(1)
        if case.startswith("noise_added"):
            return None, (cf - nl + noise(int(case.split("_")[2]) / 100)).abs().mean(1)
        x = (nl if case == "square_only" else cf).clone()
        al = 1.0 if case == "square_only" else int(case.split("_")[1]) / 100
        b = (slice(None), slice(None)) + BOX
        x[b] = (1 - al) * x[b] + al * RED
        return x, emap(x, nl)

    for case in ["correct_edit", "correct_edit_x2", "mouth_only", "shuffled", "other_face", "noise_only", "noise_added_10", "noise_added_25",
                 "noise_added_50", "noise_added_100", "square_10", "square_25", "square_50", "square_100", "square_only"]:
        us, sd, mo, cr = [], [], [], []
        for i, k in enumerate(T):
            x, X = build(case, k, SEED + i)
            us.append(np.mean([dist(MAP[t], X) for t in T if t != k], 0)); sd.append(np.nanmean(share(X, BOX))); mo.append(np.nanmean(share(X, MOUTH)))
            cr.append(np.nan if x is None else created(x, NUL[k]).mean())
        add(m, case, us, v, uc, dict(sdr=np.mean(sd), mouth_share=np.mean(mo), square_created=np.mean(cr)))

    z = np.zeros(len(v))                                   # ignores the classifier: every distance is exactly 0
    add(m, "ignores_judge", [z], z, z, dict(sdr=np.nanmean(share(MAP[T[0]], BOX)), mouth_share=np.nan, square_created=np.nan))

    if m == "fastdime" and all(f"fastdime:null_k{j}" in CF for j in range(3)):
        K = [fl(CF[f"fastdime:null_k{j}"]["cf"]) for j in range(3)]; q = min(map(len, K)); K = [x[:q] for x in K]
        E = [emap(K[1], K[0]), emap(K[2], K[0]), emap(K[2], K[1])]
        dd = [dist(E[0], E[1]), dist(E[0], E[2]), dist(E[1], E[2])]
        ex = dict(sdr=np.mean([np.nanmean(share(e, BOX)) for e in E]), mouth_share=np.mean([np.nanmean(share(e, MOUTH)) for e in E]), square_created=0.0)
        # three edits: each image draws at random which one is X and which two are the twins
        pick = np.random.default_rng(SEED).integers(0, 3, q); D3 = np.stack(dd)
        pairs = {0: (0, 1, 2), 1: (0, 2, 1), 2: (1, 2, 0)}         # X -> (distances to X, distance between the twins)
        u1 = np.array([(D3[pairs[p][0], i] + D3[pairs[p][1], i]) / 2 for i, p in enumerate(pick)])
        v1 = np.array([D3[pairs[p][2], i] for i, p in enumerate(pick)])
        add(m, "no_judge_vs_no_judge", [u1], v1, uc[:q], ex)
        rows[-1].update(R=np.nan, R_lo=np.nan, R_hi=np.nan)        # the control is a real classifier; not comparable
        add(m, "no_judge_vs_twins", [np.mean([dist(MAP[t], e) for t in T], 0) for e in E], v, uc, ex)

    for a in [CTRL, "planted_marker", "marker_det", "blond_clf", "random"]:      # the real classifiers, for comparison
        k = f"{m}:{a}"
        if k in MAP:
            add(m, "real_" + a, [np.mean([dist(MAP[t], MAP[k]) for t in T], 0)], v, uc,
                dict(sdr=np.nanmean(share(MAP[k], BOX)), mouth_share=np.nanmean(share(MAP[k], MOUTH)), square_created=created(fl(CF[k]["cf"]), NUL[k]).mean()))

cases = pd.DataFrame(rows)
cases.to_csv(OUT / "m1_known_cases.csv", index=False)
for m in METHODS:
    print(f"\n{LABEL[m]}  (an even map has SDR {1/256:.4f})")
    print(cases[cases.method == m][["case", "n_images", "d_X", "d_twins", "S", "S_lo", "S_hi", "base_min", "base_max", "R", "sdr", "square_created"]].round(4).to_string(index=False))

# %% [markdown]
# ## 5. Were the expectations met?

# %%
inb = lambda r: BAND[0] <= r.S <= BAND[1]
inb_all = lambda r: BAND[0] <= r.base_min and r.base_max <= BAND[1]
high = lambda r: r.S_lo > BAND[1]
EXPECT = {"no_judge_vs_no_judge": ("S in [0.8, 1.25]", inb), "correct_edit": ("S in [0.8, 1.25] for every base twin", inb_all),
          "correct_edit_x2": ("S in [0.8, 1.25] for every base twin", inb_all), "no_judge_vs_twins": ("S CI above 1.25", high),
          "shuffled": ("S CI above 1.25", high), "other_face": ("S CI above 1.25", high), "noise_only": ("S CI above 1.25", high),
          "square_100": ("S CI above 1.25, SDR >= 10x even, created >= 95 %", lambda r: high(r) and r.sdr >= 10 / 256 and r.square_created >= 0.95),
          "square_only": ("S CI above 1.25, SDR >= 0.95", lambda r: high(r) and r.sdr >= 0.95),
          "ignores_judge": ("S undefined", lambda r: np.isnan(r.S))}
exp = pd.DataFrame([dict(method=r.method, case=r.case, expected=EXPECT[r.case][0], S=r.S, sdr=r.sdr, met=bool(EXPECT[r.case][1](r)))
                    for r in cases.itertuples() if r.case in EXPECT])
exp.to_csv(OUT / "m1_expectations.csv", index=False)
print(exp.round(4).to_string(index=False))
print(f"\n{exp.met.sum()} of {len(exp)} expectations met. A 'False' is a finding to report, not something to tune away.")

# %%
order = ["ignores_judge", "no_judge_vs_no_judge", "correct_edit", "correct_edit_x2", "square_10", "square_25", "square_50", "square_100", "square_only",
         "mouth_only", "noise_added_10", "noise_added_25", "noise_added_50", "noise_added_100", "noise_only", "shuffled", "other_face", "no_judge_vs_twins",
         "real_" + CTRL, "real_planted_marker", "real_marker_det", "real_blond_clf"]
fig, axes = plt.subplots(1, 3, figsize=(13, 7), sharey=True)
for ax, m in zip(axes, METHODS):
    g = cases[cases.method == m].set_index("case")
    ax.axvspan(*BAND, color="#e9e8e2", lw=0); ax.axvline(1, color="#52514e", lw=1)
    for y, c in enumerate(order):
        if c in g.index and np.isfinite(g.S[c]):
            col = "#d92d20" if c.startswith("square") else ("#2a78d6" if c.startswith("real") else "#0b0b0b")
            ax.plot([g.S_lo[c], g.S_hi[c]], [y, y], color=col, lw=2); ax.plot(g.S[c], y, "o", color=col, ms=7, mec="white")
        else:
            ax.text(1.05, y, "undefined" if c == "ignores_judge" else "not available", va="center", fontsize=8, color="#52514e")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"]); ax.minorticks_off()
    ax.set_title(LABEL[m], loc="left"); ax.set_xlabel("S (log scale)"); ax.grid(axis="x", color="#e1e0d9"); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0].set_yticks(range(len(order)), [c.replace("_", " ") for c in order]); axes[0].invert_yaxis()
fig.suptitle("Known cases: red = contains the square, blue = real classifiers, black = other synthetic edits. Grey band = placebo band.", x=0.01, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig_known_cases.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 6. Confidence intervals that include classifier seeds
#
# The published intervals resample images only, so they treat the five twins and the single trained X as fixed. Here each of 2,000 draws
# resamples (1) images, (2) twins, and (3) the trained copies of X, where more than one exists. A twin drawn twice is never compared with
# itself. With 5 twins and at most 3 copies these intervals are rough and, if anything, too narrow.

# %%
def hier(m, arms, ctrl=(CTRL,)):
    T = [f"{m}:{t}" for t in TWINS]; X = [f"{m}:{a}" for a in arms]; C = [f"{m}:{a}" for a in ctrl]
    n = min(len(MAP[k]) for k in T + X + C)
    A = np.stack([[dist(MAP[t], MAP[x])[:n] for x in X] for t in T])              # twins x copies x images
    Q = np.stack([[dist(MAP[t], MAP[c])[:n] for c in C] for t in T])
    V = np.stack([[dist(MAP[a], MAP[b])[:n] for b in T] for a in T])
    ok = ~(np.isnan(A).any((0, 1)) | np.isnan(V).any((0, 1)) | np.isnan(Q).any((0, 1))); A, V, Q = A[..., ok], V[..., ok], Q[..., ok]
    n, nt = A.shape[2], len(T); r = np.random.default_rng(SEED); off = ~np.eye(nt, dtype=bool)

    def stat(wi, wt, wx, wc):
        a, q, v = A @ wi, Q @ wi, V @ wi
        P = np.outer(wt, wt) * off
        return (wt @ a @ wx) / wt.sum() / ((P * v).sum() / P.sum()), (wt @ a @ wx) / (wt @ q @ wc)

    one = lambda k: np.ones(k) / k
    draw = lambda k, on: np.bincount(r.integers(0, k, k), minlength=k) / k if on else one(k)
    out = dict(S=0, R=0); out["S"], out["R"] = stat(one(n), one(nt), one(len(X)), one(len(C)))
    for tag, tw, cp in [("img", 0, 0), ("twin_img", 1, 0), ("all", 1, 1)]:
        b = []
        while len(b) < N_BOOT:
            wt = draw(nt, tw)
            if (wt > 0).sum() > 1:
                b.append(stat(draw(n, 1), wt, draw(len(X), cp), draw(len(C), cp)))
        b = np.percentile(np.array(b), [2.5, 97.5], axis=0)
        out |= {f"S_{tag}_lo": b[0, 0], f"S_{tag}_hi": b[1, 0], f"R_{tag}_lo": b[0, 1], f"R_{tag}_hi": b[1, 1]}
    per = [stat(one(n), one(nt), np.eye(len(X))[i], one(len(C)))[0] for i in range(len(X))]
    return out | dict(n_images=n, n_twins=nt, n_copies=len(X), n_ctrl_copies=len(C), S_per_copy=" ".join(f"{s:.3f}" for s in per))


hr = []
for m in METHODS:
    have = lambda f: [a for a in SEED_ARMS[f] if f"{m}:{a}" in MAP]
    for f in SEED_ARMS:
        if have(f):
            hr.append(dict(method=m, family=f) | hier(m, have(f), have(CTRL)))
    for a in ("marker_det", "blond_clf"):
        if f"{m}:{a}" in MAP:
            hr.append(dict(method=m, family=a) | hier(m, [a], have(CTRL)))
H = pd.DataFrame(hr); H["includes_copy_seeds"] = H.n_copies > 1
H.to_csv(OUT / "m1_hier.csv", index=False)
print(H[["method", "family", "n_images", "n_copies", "S", "S_img_lo", "S_img_hi", "S_twin_img_lo", "S_twin_img_hi", "S_all_lo", "S_all_hi",
         "R", "R_all_lo", "R_all_hi", "S_per_copy"]].round(3).to_string(index=False))
if not H.includes_copy_seeds.any():
    print("\nNo repeated classifiers found: Ammer's CF files are not attached. The intervals above include twin seeds but not the seed of X.")

# %% [markdown]
# ## 7. Check against the published numbers

# %%
PUB = {("fastdime", CTRL): 1.3566, ("fastdime", "planted_marker"): 1.7095, ("ace", "planted_marker"): 2.8012, ("ace", CTRL): 1.7587, ("dime", "planted_marker"): 2.1857}
chk = [dict(method=m, family=f, S_here=float(H[(H.method == m) & (H.family == f)].S.iloc[0]), S_published=s,
            n_images=int(H[(H.method == m) & (H.family == f)].n_images.iloc[0])) for (m, f), s in PUB.items()]
chk = pd.DataFrame(chk); chk["rel_diff"] = (chk.S_here / chk.S_published - 1).abs()
chk.to_csv(OUT / "m1_check.csv", index=False)
print(chk.round(4).to_string(index=False))
ok = bool((chk.rel_diff < 0.01).all())
print("\nCHECK", "PASSED" if ok else "FAILED: do not use the tables before finding out why (a longer ACE/DiME run attached also changes S a little)")
(OUT / "run_summary.json").write_text(json.dumps(dict(check_passed=ok, expectations_met=int(exp.met.sum()), expectations=len(exp),
                                                      copy_seeds_included=bool(H.includes_copy_seeds.any())), indent=2))
print("Done. Files:", sorted(p.name for p in OUT.iterdir()))
