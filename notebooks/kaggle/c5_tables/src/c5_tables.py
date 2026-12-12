# %% [markdown]
# # C5 WP-A.1: final statistics for all five methods (`c5_tables`)
#
# **CPU only. Set Accelerator = None.** No training and no image generation: this notebook reads the frozen outputs of C2, C3
# and C4 and writes the paper's final tables and figures.
#
# **Inputs (Add Input → Datasets):** `nosherwantahir/gapc-c2-run1` (FastDiME CFs), `nosherwantahir/gapc-c3-run1` (ACE and
# DiME CFs, C3 CSVs), `nosherwantahir/gapc-c4-run1` (LDCE and TIME CFs, C4 CSVs).
#
# | Output (`results/`) | What |
# |---|---|
# | `final_S.csv` | listening score S with 95 % CI, per method × family × distance |
# | `final_R.csv` | control-normalised ratio R = S_X / S_ctrl, with a paired bootstrap CI for all five methods |
# | `final_h1.csv` | method-vs-method differences in log S and log R, Holm-corrected within each zoo |
# | `final_h2.csv`, `final_h2_rates.csv` | shortcut tests, and validity / SDR / creation rates per arm |
# | `validation.csv` | S, R and H1 recomputed here against the numbers C3 and C4 committed |
# | `fig_*.png` | forest plot of S and R, cascade curves, CF grids |
#
# The metric functions are copied from `c4_ldce_time.py`; the matched nulls follow C3 §7 and C4 §6.

# %% [markdown]
# ## 1. Setup: find the inputs

# %%
import itertools
import json
import os
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

INPUT_ROOT = Path(os.environ.get("GAPC_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("GAPC_OUT", "/kaggle/working")) / "results"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_BOOT, N_PERM = 0, 2000, 5000      # as C3 and C4
PRIMARY, CTRL = "clf_cosine", "attr_ctrl_hi"
TWINS = ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "twin_s4"]
SOURCE = {"fastdime": "gapc-c2-run1", "ace": "gapc-c3-run1", "dime": "gapc-c3-run1", "ldce": "gapc-c4-run1",
          "ldcenc": "gapc-c4-run1", "time": "gapc-c4-run1", "time25": "gapc-c4-run1"}
ZOO = {"fastdime": 128, "ace": 128, "dime": 128, "ldce": 256, "ldcenc": 256, "time": 256, "time25": 256}
MAIN = ["fastdime", "dime", "ace", "ldce", "time"]
LABEL = {"fastdime": "FastDiME", "dime": "DiME", "ace": "ACE", "ldce": "LDCE", "time": "TIME"}

ALL_FILES = [Path(d) / f for d, _, fs in os.walk(INPUT_ROOT, followlinks=True) for f in fs]


def read_csv(p):
    """keep_default_na=False for text: the family called 'null' must not turn into NaN."""
    df = pd.read_csv(p, keep_default_na=False, na_values={})
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c].replace("", np.nan))
        except (ValueError, TypeError):
            pass
    return df


def find_csv_dir(method):
    """The results folder whose sensitivity.csv contains this method (C3: 'ace', C4: 'ldce')."""
    for p in sorted(p for p in ALL_FILES if p.name == "sensitivity.csv"):
        df = read_csv(p)
        if "method" in df and (df.method == method).any():
            return p.parent
    raise FileNotFoundError(f"No sensitivity.csv with method '{method}' under {INPUT_ROOT}. Is the dataset attached?")


C3, C4 = find_csv_dir("ace"), find_csv_dir("ldce")
print("C3 CSVs:", C3, "\nC4 CSVs:", C4)

# %%
# ---- load the counterfactuals (uint8, as saved) ----
def load_cfs():
    CF = {}
    for p in sorted(p for p in ALL_FILES if p.suffix == ".pt" and p.parent.name == "cf"):
        name = p.stem
        if "__" in name:
            m, a = name.split("__", 1)
            if m not in SOURCE:
                continue
        else:
            m, a = "fastdime", name           # C2 files carry no method prefix
        if a.startswith(("recon_", "shipped_", "tok_")):
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if "cf" not in ck:
            continue
        meta = ck.get("meta", {})
        if meta.get("inputs", "eval") != "eval" or (m == "fastdime" and not meta.get("mask", True)):
            continue                          # marked/blond inputs and C2's no-mask ablation
        key = f"{m}:{a}"
        if key in CF:
            print("duplicate ignored:", p); continue
        keep = {k: ck[k] for k in ("cf", "null_cf", "stream", "levels", "level_used") if k in ck}
        keep["ids"], keep["meta"] = [str(i) for i in meta.get("ids", [])], meta
        CF[key] = keep
    return CF


CF = load_cfs()
meth, arm_of = (lambda k: k.split(":", 1)[0]), (lambda k: k.split(":", 1)[1])
TIME_LEVELS = json.loads((C4 / "config.json").read_text()).get("time_levels", [15, 20, 25, 35])
if 25 in TIME_LEVELS:                         # TIME at the fixed edit level 25 (secondary analysis, as C4)
    li = TIME_LEVELS.index(25)
    for k in [k for k in list(CF) if meth(k) == "time" and "levels" in CF[k]]:
        CF["time25:" + arm_of(k)] = {"cf": CF[k]["levels"][:, li].clone(), "ids": CF[k]["ids"], "meta": CF[k]["meta"]}

print({m: sum(meth(k) == m for k in CF) for m in SOURCE})
for m in MAIN:
    need = [f"{m}:{a}" for a in ["baseline_s0", "twin_s1", CTRL, "planted_marker", "planted_attr_r1.0"]]
    missing = [k for k in need if k not in CF]
    assert not missing, f"missing CF files {missing}: is {SOURCE[m]} attached?"
for zoo in (128, 256):                        # images must line up across arms: every id list is a prefix of the longest
    ks = [k for k in CF if ZOO[meth(k)] == zoo]
    ref = max((CF[k]["ids"] for k in ks), key=len)
    bad = [k for k in ks if CF[k]["ids"] != ref[: len(CF[k]["ids"])] or len(CF[k]["ids"]) != len(CF[k]["cf"])]
    assert not bad, f"image ids do not line up in the {zoo} px zoo: {bad}"
    print(f"{zoo} px: {len(ks)} arms, up to {len(ref)} images, ids aligned")

# %% [markdown]
# ## 2. Metric functions (copied from C4)

# %%
EPS = 1e-8


def to_float(x):
    return x.float() / 255 if x.dtype == torch.uint8 else x.float()


def cosine_distance(a, b):
    a, b = a.flatten(1).double(), b.flatten(1).double()
    na, nb = a.norm(dim=1), b.norm(dim=1)
    cos = (a * b).sum(1) / (na * nb).clamp_min(EPS)
    cos = torch.where((na < EPS) & (nb < EPS), torch.ones_like(cos), cos)
    return (1 - cos).float()


def tv_distance(a, b):
    a, b = a.flatten(1).double(), b.flatten(1).double()
    a = a / a.sum(1, keepdim=True).clamp_min(EPS); b = b / b.sum(1, keepdim=True).clamp_min(EPS)
    return (0.5 * (a - b).abs().sum(1)).float()


def ratio_ci(u, v, n_boot=N_BOOT, seed=SEED):
    """mean(u)/mean(v) with a paired percentile bootstrap over images."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    ok = ~(np.isnan(u) | np.isnan(v)); u, v = u[ok], v[ok]
    if len(u) < 2:
        return float("nan"), float("nan"), float("nan"), int(len(u))
    idx = np.random.default_rng(seed).integers(0, len(u), (n_boot, len(u)))
    boots = (u[idx].mean(1) + EPS) / (v[idx].mean(1) + EPS)
    return float((u.mean() + EPS) / (v.mean() + EPS)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), int(len(u))


def paired_permutation_test(a, b, n_perm=N_PERM, seed=SEED):
    d = np.asarray(a, float) - np.asarray(b, float); d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    perm = np.abs((d[None] * np.random.default_rng(seed).choice([-1, 1], size=(n_perm, len(d)))).mean(1))
    return float((np.sum(perm >= abs(d.mean()) - 1e-15) + 1) / (n_perm + 1))


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def log_ratio_diff_ci(ua, va, ub, vb, n_boot=N_BOOT, seed=SEED):
    """log(mean ua / mean va) - log(mean ub / mean vb) on the same images, paired percentile bootstrap; two-sided p."""
    ok = ~(np.isnan(ua) | np.isnan(va) | np.isnan(ub) | np.isnan(vb))
    ua, va, ub, vb = ua[ok], va[ok], ub[ok], vb[ok]
    if len(ua) < 2:
        return dict(dlog=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=int(len(ua)))
    idx = np.random.default_rng(seed).integers(0, len(ua), (n_boot, len(ua)))
    ls = lambda u, v, ix: np.log((u[ix].mean(-1) + EPS) / (v[ix].mean(-1) + EPS))
    d0 = float(ls(ua, va, np.arange(len(ua))) - ls(ub, vb, np.arange(len(ua))))
    db = ls(ua, va, idx) - ls(ub, vb, idx)
    p = min(1.0, 2 * min((np.sum(db <= 0) + 1) / (n_boot + 1), (np.sum(db >= 0) + 1) / (n_boot + 1)))
    return dict(dlog=d0, lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)), p=float(p), n=int(len(ua)))


assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
assert abs(ratio_ci(np.ones(10) * 2, np.ones(10), 50)[0] - 2) < 1e-6
print("metric unit checks passed")

# %% [markdown]
# ## 3. Classifier-attributable edits: δ = CF − matched null
#
# - ACE: the arm's own filter output (`null_cf`).
# - DiME, LDCE: the method's `null` arm.
# - FastDiME: `null_k{j}` for the noise stream j on which the guided run ended.
# - TIME: the `null` arm at the edit level the guided run used.

# %%
def is_null(k):
    return arm_of(k).startswith("null")


def matched_null(k):
    """Null CF (n,3,H,W) for guided arm k; NaN where there is none."""
    m, cf = meth(k), CF[k]["cf"]; n = len(cf)
    xn = torch.full(tuple(cf.shape), float("nan"))
    if m == "ace":
        return to_float(CF[k]["null_cf"])
    if m == "fastdime":
        for nk in [q for q in CF if meth(q) == m and arm_of(q).startswith("null_k")]:
            sel = (CF[k]["stream"][:n] == int(arm_of(nk)[len("null_k"):])).nonzero().squeeze(1)
            sel = sel[sel < len(CF[nk]["cf"])]
            xn[sel] = to_float(CF[nk]["cf"][sel])
        return xn
    nk = {"dime": "dime:null", "ldce": "ldce:null", "ldcenc": "ldce:null", "time": "time:null", "time25": "time25:null"}[m]
    q = min(n, len(CF[nk]["cf"]))
    xn[:q] = to_float(CF[nk]["levels"][torch.arange(q), CF[k]["level_used"][:q].long()] if m == "time" else CF[nk]["cf"][:q])
    return xn


GUIDED = [k for k in CF if not is_null(k) and arm_of(k) != "rep"]
MAPS, DELTA = {}, {}
for k in GUIDED:
    d = to_float(CF[k]["cf"]) - matched_null(k)
    MAPS[k], DELTA[k] = d.abs().mean(1), d.half()
print(len(GUIDED), "guided arms;", sum(int(torch.isnan(MAPS[k].flatten(1)).any(1).sum()) for k in GUIDED), "images without a matched null")

KINDS = [PRIMARY, "clf_tv", "clf_signed_cos"]
DIST = {}


def D_(a, b, kind):
    """Per-image distance between the edits of arms a and b."""
    key = (*sorted((a, b)), kind)
    if key not in DIST:
        n = min(len(MAPS[a]), len(MAPS[b]))
        src = DELTA if kind == "clf_signed_cos" else MAPS
        va, vb = src[a][:n].float(), src[b][:n].float()
        d = (tv_distance if kind == "clf_tv" else cosine_distance)(torch.nan_to_num(va), torch.nan_to_num(vb)).numpy().astype(float)
        d[(torch.isnan(va.flatten(1)).any(1) | torch.isnan(vb.flatten(1)).any(1)).numpy()] = np.nan
        DIST[key] = d
    return DIST[key]


def _uv(tw, x, kind, n):
    """Per-image mean distance twins -> x, and mean distance over twin pairs, on the first n images."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN images stay NaN and are dropped later
        u = np.nanmean(np.stack([D_(t, x, kind)[:n] for t in tw]), 0)
        v = np.nanmean(np.stack([D_(a, b, kind)[:n] for a, b in itertools.combinations(tw, 2)]), 0)
    return u, v


METHODS = [m for m in SOURCE if any(meth(k) == m for k in GUIDED)]
TW = {m: [f"{m}:{t}" for t in TWINS if f"{m}:{t}" in GUIDED] for m in METHODS}
FAMS = {m: [k for k in GUIDED if meth(k) == m and k not in TW[m] and not arm_of(k).endswith("_tok1")] for m in METHODS}
size = lambda ks: min(len(MAPS[k]) for k in ks)

# %% [markdown]
# ## 4. S and R for every method

# %%
s3, s4 = read_csv(C3 / "sensitivity.csv"), read_csv(C4 / "sensitivity.csv")
COLS = ["method", "family", "tier", "distance", "S", "ci_lo", "ci_hi", "p_perm", "d_diff", "d_equiv", "n_twins", "n_equiv_pairs",
        "n_images", "loso_min", "loso_max", "p_holm"]
final_S = pd.concat([s3, s4], ignore_index=True)[COLS]
final_S["source"] = final_S.method.map(SOURCE)
final_S["zoo_px"] = final_S.method.map(ZOO)
final_S.to_csv(OUT / "final_S.csv", index=False)

rS, rR = [], []
for m in METHODS:
    for kind in KINDS:
        for x in FAMS[m]:
            n = size(TW[m] + [x]); u, v = _uv(TW[m], x, kind, n)
            S, lo, hi, nn = ratio_ci(u, v)
            rS.append(dict(method=m, family=arm_of(x), distance=kind, S=S, ci_lo=lo, ci_hi=hi, n_images=nn))
        c = f"{m}:{CTRL}"
        for x in [x for x in FAMS[m] if x != c]:
            n = size(TW[m] + [x, c]); ux, _ = _uv(TW[m], x, kind, n); uc, _ = _uv(TW[m], c, kind, n)
            R, lo, hi, nn = ratio_ci(ux, uc)
            rR.append(dict(method=m, family=arm_of(x), distance=kind, R=R, ci_lo=lo, ci_hi=hi,
                           p_perm=paired_permutation_test(ux, uc), n_twins=len(TW[m]), n_images=nn, ci_method="paired bootstrap"))
S_re, final_R = pd.DataFrame(rS), pd.DataFrame(rR)
final_R["p_holm"] = np.nan
for _, g in final_R.groupby(["method", "distance"]):
    final_R.loc[g.index, "p_holm"] = holm(g.p_perm.values)

# Oracle-attribute R: C4 committed it with CIs. For C3 only the per-arm means exist in the CSVs, so a point estimate (no CI),
# and only where the arm and the control were scored on the same number of images.
c4R = read_csv(C4 / "ctrl_norm.csv")
attr = [c4R[c4R.distance == "clf_attr"].assign(ci_method="paired bootstrap (C4 CSV)")]
a3 = s3[(s3.distance == "clf_attr") & ~s3.family.astype(str).str.startswith("PLACEBO_")]
for m, g in a3.groupby("method"):
    c = g[g.family == CTRL].iloc[0]
    g = g[(g.family != CTRL) & (g.n_images == c.n_images)]
    attr.append(pd.DataFrame(dict(method=m, family=g.family, distance="clf_attr", R=g.d_diff / c.d_diff, n_twins=g.n_twins,
                                  n_images=g.n_images, ci_method="point estimate only")))
final_R = pd.concat([final_R] + attr, ignore_index=True)
final_R["source"], final_R["zoo_px"] = final_R.method.map(SOURCE), final_R.method.map(ZOO)
final_R.to_csv(OUT / "final_R.csv", index=False)

HEAD = ["planted_marker", "planted_attr_r1.0", "blond_clf"]
fmt = lambda r, c: f"{r[c]:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
for name, df, c in [("S", final_S, "S"), ("R", final_R, "R")]:
    t = df[(df.distance == PRIMARY) & df.method.isin(MAIN) & df.family.isin(HEAD + [CTRL])]
    print(f"\n{name} (cosine on edit maps, 95 % CI)")
    print(t.assign(v=t.apply(fmt, axis=1, c=c)).pivot(index="family", columns="method", values="v")[MAIN].to_string())

# %% [markdown]
# ## 5. H1: do the methods differ from each other?
#
# Paired comparison on the same images and the same twins, **within one zoo only**. Both log S and log R are tested; Holm runs
# over the primary rows of each zoo. LDCE/TIME (256 px) are never tested against ACE/DiME/FastDiME (128 px): the images and the
# classifiers are different, so such a difference could come from the zoo and not from the method.

# %%
H1_PRIMARY = {128: ["planted_marker", "planted_attr_r1.0", "random", "marker_det", "blond_clf"],
              256: ["planted_marker", "planted_attr_r1.0", "blond_clf"]}
hrow = []
for ma, mb in [("ace", "fastdime"), ("dime", "fastdime"), ("ace", "dime"), ("ldce", "time")]:
    twc = [t for t in TWINS if f"{ma}:{t}" in GUIDED and f"{mb}:{t}" in GUIDED]
    ta, tb = [f"{ma}:{t}" for t in twc], [f"{mb}:{t}" for t in twc]
    ca, cb, zoo = f"{ma}:{CTRL}", f"{mb}:{CTRL}", ZOO[ma]
    for ka in FAMS[ma]:
        fam = arm_of(ka); kb = f"{mb}:{fam}"
        if kb not in FAMS[mb]:
            continue
        row = dict(zoo_px=zoo, method_a=ma, method_b=mb, family=fam, distance=PRIMARY, primary=fam in H1_PRIMARY[zoo], n_twins=len(twc))
        n = size(ta + tb + [ka, kb])
        ua, va = _uv(ta, ka, PRIMARY, n); ub, vb = _uv(tb, kb, PRIMARY, n)
        r = log_ratio_diff_ci(ua, va, ub, vb)
        row.update(n_images=r["n"], S_a=ratio_ci(ua, va)[0], S_b=ratio_ci(ub, vb)[0], floor_a=float(np.nanmean(va)), floor_b=float(np.nanmean(vb)),
                   dlogS=r["dlog"], dlogS_lo=r["lo"], dlogS_hi=r["hi"], p_S=r["p"])
        if fam != CTRL:
            n = size(ta + tb + [ka, kb, ca, cb])
            ua, _ = _uv(ta, ka, PRIMARY, n); ub, _ = _uv(tb, kb, PRIMARY, n)
            uca, _ = _uv(ta, ca, PRIMARY, n); ucb, _ = _uv(tb, cb, PRIMARY, n)
            r = log_ratio_diff_ci(ua, uca, ub, ucb)
            row.update(R_a=ratio_ci(ua, uca)[0], R_b=ratio_ci(ub, ucb)[0], dlogR=r["dlog"], dlogR_lo=r["lo"], dlogR_hi=r["hi"], p_R=r["p"])
        hrow.append(row)
final_h1 = pd.DataFrame(hrow)
final_h1["p_holm_S"], final_h1["p_holm_R"] = np.nan, np.nan
for _, g in final_h1[final_h1.primary].groupby("zoo_px"):
    final_h1.loc[g.index, "p_holm_S"], final_h1.loc[g.index, "p_holm_R"] = holm(g.p_S.values), holm(g.p_R.values)
final_h1["source"] = final_h1.method_a.map(SOURCE) + "+" + final_h1.method_b.map(SOURCE)
final_h1.to_csv(OUT / "final_h1.csv", index=False)
print(final_h1[final_h1.primary][["zoo_px", "method_a", "method_b", "family", "n_images", "S_a", "S_b", "p_holm_S", "R_a", "R_b",
                                  "p_holm_R"]].round(3).to_string(index=False))

# %% [markdown]
# ## 6. H2: does a method show the planted shortcut?
#
# The paired tests come from the C3 and C4 runs (they need the classifiers and the attribute oracle, which those runs had).
# `p_holm_zoo` adds one Holm correction over all methods in a zoo, on the primary H2 rows.

# %%
t3, t4 = read_csv(C3 / "tests.csv"), read_csv(C4 / "h2_tests.csv")
final_h2 = pd.concat([t3, t4], ignore_index=True)
final_h2 = final_h2[final_h2.family.isin(["H2", "renderability"]) & final_h2.method.isin(SOURCE)].reset_index(drop=True)
final_h2["primary"] = final_h2.primary.astype(str).str.lower().isin(["true", "1", "1.0"])
final_h2["source"], final_h2["zoo_px"] = final_h2.method.map(SOURCE), final_h2.method.map(ZOO)
final_h2["p_holm_zoo"] = np.nan
for _, g in final_h2[(final_h2.family == "H2") & final_h2.primary & final_h2.method.isin(MAIN)].groupby("zoo_px"):
    final_h2.loc[g.index, "p_holm_zoo"] = holm(g.p_perm.values)
final_h2.to_csv(OUT / "final_h2.csv", index=False)

rates = []
for p in (C3, C4):
    sm = read_csv(p / "summary_ci.csv")
    for m in ["validity", "clf_sdr", "marker_added_clf", "d_redness_clf", "attr_added_clf", "d_p_attr_clf"]:
        rates.append(sm[["method", "arm", "n"]].assign(metric=m, mean=sm[m], ci_lo=sm[f"{m}_lo"], ci_hi=sm[f"{m}_hi"]))
rates = pd.concat(rates, ignore_index=True).dropna(subset=["mean"])
rates["source"], rates["zoo_px"] = rates.method.map(SOURCE), rates.method.map(ZOO)
rates.to_csv(OUT / "final_h2_rates.csv", index=False)
print(final_h2[final_h2.p_holm_zoo.notna()][["zoo_px", "method", "a", "b", "metric", "n", "mean_a", "mean_b", "diff", "diff_lo", "diff_hi",
                                             "p_holm_zoo"]].round(4).to_string(index=False))
print("\nmarker created (share of images, vs the matched null):")
print(rates[(rates.metric == "marker_added_clf") & rates.arm.isin(["planted_marker", "marker_det"]) & rates.method.isin(MAIN)]
      [["method", "arm", "n", "mean", "ci_lo", "ci_hi"]].round(3).to_string(index=False))

# %% [markdown]
# ## 7. Validation: do the recomputed numbers match what C3 and C4 committed?
#
# If any row differs by more than 1 %, stop and find out why before using the tables.

# %%
val = []
def compare(what, mine, ref, on, cols):
    j = mine.merge(ref, on=on, suffixes=("", "_ref"))
    for c in cols:
        rel = (j[c] - j[c + "_ref"]).abs() / j[c + "_ref"].abs().clip(lower=1e-6)
        val.append(j[on].assign(what=what, value=c, recomputed=j[c], committed=j[c + "_ref"], rel_diff=rel))


key = ["method", "family", "distance"]
compare("S", S_re, final_S, key, ["S", "ci_lo", "ci_hi"])
compare("R", final_R[final_R.ci_method == "paired bootstrap"][key + ["R", "ci_lo", "ci_hi"]], c4R, key, ["R", "ci_lo", "ci_hi"])
hk = ["method_a", "method_b", "family", "distance"]
compare("H1", final_h1[hk + ["S_a", "S_b", "dlogS_lo", "dlogS_hi"]],
        pd.concat([read_csv(C3 / "h1_methods.csv"), read_csv(C4 / "h1_methods.csv")]), hk, ["S_a", "S_b"])
val = pd.concat(val, ignore_index=True)
val["ok"] = val.rel_diff < 0.01
val.to_csv(OUT / "validation.csv", index=False)
print(val.groupby(["what", "value"]).agg(rows=("ok", "size"), ok=("ok", "sum"), worst=("rel_diff", "max")).to_string())
VALID = bool(val.ok.all())
print("\nVALIDATION", "PASSED" if VALID else "FAILED: see results/validation.csv")
if not VALID:
    print(val[~val.ok].sort_values("rel_diff", ascending=False).head(20).to_string(index=False))

# %% [markdown]
# ## 8. Figures

# %%
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
COLOR = {"fastdime": "#2a78d6", "dime": "#eb6834", "ace": "#1baf7a", "ldce": "#eda100", "time": "#e87ba4"}
MARK = {"fastdime": "o", "dime": "s", "ace": "D", "ldce": "^", "time": "v"}
NICE = {CTRL: "control\n(innocent retrain)", "planted_marker": "cheat:\nred square", "planted_attr_r1.0": "cheat:\nblond hair",
        "blond_clf": "blond-hair\nclassifier", "random": "random\nclassifier", "baseline_s0": "baseline", "twin_s1": "seed twin"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def forest(ax, df, col, fams, title):
    for i, fam in enumerate(fams):
        for j, m in enumerate(MAIN):
            r = df[(df.method == m) & (df.family == fam) & (df.distance == PRIMARY)]
            if len(r):
                r = r.iloc[0]; y = i + (j - 2) * 0.15
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COLOR[m], lw=2, solid_capstyle="round")
                ax.plot(r[col], y, MARK[m], color=COLOR[m], ms=7, mec="white", mew=1, label=LABEL[m] if i == 0 else None)
    ax.axvline(1, color=MUTED, lw=1)
    ax.set_yticks(range(len(fams)), [NICE[f] for f in fams]); ax.invert_yaxis()
    ax.set_xscale("log"); tk = [1, 1.5, 2, 3, 5, 10]
    ax.set_xticks(tk, [str(t) for t in tk]); ax.minorticks_off()
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=11)


fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"wspace": 0.45})
forest(axes[0], final_S, "S", [CTRL] + HEAD, "S: change vs seed twins (1 = ignores the classifier)")
forest(axes[1], final_R, "R", HEAD, "R: S divided by the control's S (1 = like a control)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.text(0.5, -0.09, "95 % bootstrap CIs, log scale. FastDiME, DiME, ACE: 128 px zoo; LDCE, TIME: 256 px zoo (do not compare across zoos).",
         ha="center", color=MUTED, fontsize=9)
fig.savefig(OUT / "fig_forest_S_R.png"); plt.show()

# %%
cas = read_csv(C3 / "cascade.csv")
cas = cas[cas.arm.astype(str).str.startswith("cascade_")]
fig, ax = plt.subplots(figsize=(6.5, 4))
for m, g in cas.groupby("method"):
    g = g.sort_values("depth")
    ax.fill_between(g.depth, g.sim_clf_cosine_lo, g.sim_clf_cosine_hi, color=COLOR[m], alpha=0.15, lw=0)
    ax.plot(g.depth, g.sim_clf_cosine, color=COLOR[m], lw=2, marker=MARK[m], ms=7, mec="white", mew=1, label=LABEL[m])
ax.set_xticks(range(1, 7), ["fc", "+layer4", "+layer3", "+layer2", "+layer1", "+stem"])
ax.set_ylim(0, 1); ax.grid(axis="y", color=GRID, lw=0.8); ax.tick_params(length=0); ax.legend(frameon=False)
ax.set_xlabel("layers re-initialised (top-down)"); ax.set_ylabel("edit similarity to the trained classifier")
ax.set_title("Cascading randomisation (95 % CI)", loc="left", fontsize=11)
fig.savefig(OUT / "fig_cascade.png"); plt.show()

# %%
# CF grids: methods x classifiers on the same image, one figure per zoo (the two zoos have different faces)
def cf_grid(zoo, methods, img, fname):
    cols = ["null", "baseline_s0", "twin_s1", "planted_marker", "planted_attr_r1.0", "blond_clf", "random"]
    fig, axes = plt.subplots(len(methods), len(cols), figsize=(1.55 * len(cols), 1.65 * len(methods) + 0.4), squeeze=False)
    for r, m in enumerate(methods):
        for c, a in enumerate(cols):
            ax = axes[r][c]; ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            k = f"{m}:{a}"
            im = matched_null(f"{m}:baseline_s0")[img] if a == "null" else (to_float(CF[k]["cf"][img]) if k in CF else None)
            if im is None:
                ax.text(0.5, 0.5, "not run", ha="center", va="center", color=MUTED, fontsize=8, transform=ax.transAxes)
            else:
                ax.imshow(im.permute(1, 2, 0).clamp(0, 1).numpy())
            if r == 0:
                ax.set_title("no classifier\n(null)" if a == "null" else NICE[a], fontsize=8)
            if c == 0:
                ax.set_ylabel(LABEL[m], fontsize=10)
    fig.suptitle(f"{zoo} px zoo, image {CF[methods[0] + ':baseline_s0']['ids'][img]}", fontsize=9, color=MUTED, y=1.02)
    fig.savefig(OUT / fname); plt.show()


for i in range(3):
    cf_grid(128, ["fastdime", "dime", "ace"], i, f"fig_cf_grid_128px_img{i}.png")
    cf_grid(256, ["ldce", "time"], i, f"fig_cf_grid_256px_img{i}.png")

# %% [markdown]
# ## 9. Summary

# %%
summary = {"validation_passed": VALID, "n_validated": int(len(val)), "rows": {n: int(len(d)) for n, d in
           [("final_S", final_S), ("final_R", final_R), ("final_h1", final_h1), ("final_h2", final_h2), ("final_h2_rates", rates)]}}
for zoo, g in final_h1[final_h1.primary].groupby("zoo_px"):
    summary[f"h1_{zoo}px"] = {"primary_tests": int(len(g)), "significant_S": int((g.p_holm_S < 0.05).sum()), "significant_R": int((g.p_holm_R < 0.05).sum())}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print("\nfiles:", sorted(p.name for p in OUT.iterdir()))
