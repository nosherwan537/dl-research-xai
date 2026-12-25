"""M1.2 and M1.3 from the CSVs already in git (no GPU, no images).

    python research/milestones/m1/m1_tables.py

Writes main_table_abs.csv (S and R next to the absolute distances), denominator_rule.csv and seed_ci.csv.
Run 2 (Ammer) is read from the working tree if it is merged, otherwise from origin/c5-wpb-controls.
"""
import io
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MS, REPO = HERE.parent, HERE.parents[2]
DIST, TWINS, CTRL = "clf_cosine", ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "twin_s4"], "attr_ctrl_hi"
BAND, MIN_DENOM, N_BOOT = (0.8, 1.25), 0.01, 10000


def read(rel):
    p = MS / rel
    if p.exists():
        return pd.read_csv(p, keep_default_na=False, na_values=[""])
    t = subprocess.run(["git", "-C", str(REPO), "show", f"origin/c5-wpb-controls:research/milestones/{rel}"], capture_output=True, check=True)
    return pd.read_csv(io.BytesIO(t.stdout), keep_default_na=False, na_values=[""])


# ---------- M1.2: absolute distances next to the ratios ----------
fd = read("c2/run1/sensitivity.csv").assign(method="fastdime")
fd = fd[fd.config == "cos"] if (fd.config == "cos").any() else fd
c3, c4, wp = read("c3/run1/sensitivity.csv"), read("c4/run1/sensitivity.csv"), read("c5/wpc_final/sensitivity.csv")
Rt, Rw = read("c5/run1/tables/final_R.csv"), read("c5/wpc_final/final_R_ace_dime.csv")
SRC = {"fastdime": [fd], "dime": [wp, c3], "ace": [wp, c3], "ldce": [c4], "time": [c4], "ldcenc": [c4]}
FAM = [CTRL, "planted_marker", "planted_attr_r1.0", "blond_clf", "marker_det", "random"]
rows, rule = [], []
for m, srcs in SRC.items():
    pl = pd.DataFrame()
    for s in srcs:                                   # the first source is the larger run
        g = s[(s.method == m) & (s.distance == DIST)]
        if len(pl) == 0:
            pl = g[g.family.str.startswith("PLACEBO_") & ~g.family.str.contains("nomask")]
    for f in FAM:
        hit = [s[(s.method == m) & (s.distance == DIST) & (s.family == f)] for s in srcs]
        hit = [h.iloc[0] for h in hit if len(h)]
        if not hit:
            continue
        h = max(hit, key=lambda r: r.n_images)
        r = [q[(q.method == m) & (q.distance == DIST) & (q.family == f)] for q in (Rw, Rt)]
        r = next((x.iloc[0] for x in r if len(x)), None)
        rows.append(dict(method=m, classifier=f, n_S=int(h.n_images), d_X=h.d_diff, d_twins=h.d_equiv, excess=h.d_diff - h.d_equiv, S=h.S, S_lo=h.ci_lo,
                         S_hi=h.ci_hi, n_R=None if r is None else int(r.n_images), R=None if r is None else r.R,
                         R_lo=None if r is None else r.ci_lo, R_hi=None if r is None else r.ci_hi))
    if len(pl):
        rule.append(dict(explainer=m, input="clean", zoo_px=256 if m in ("ldce", "time", "ldcenc") else 128, twin_distance=pl.d_equiv.mean(),
                         placebo_min=pl.S.min(), placebo_max=pl.S.max()))
main = pd.DataFrame(rows)
main.to_csv(HERE / "main_table_abs.csv", index=False)

for f in ("c5/run1/refmaps/refmaps_S.csv", "c5/run1/gradcam/gradcam_S.csv"):
    d = read(f); d = d[(d.distance == "raw_cosine") & d.family.str.startswith("PLACEBO_")]
    for (m, z, i), g in d.groupby(["method", "zoo_px", "input"]):
        rule.append(dict(explainer=m, input=i, zoo_px=z, twin_distance=g.d_equiv.mean(), placebo_min=g.S.min(), placebo_max=g.S.max()))
rule = pd.DataFrame(rule)
rule["denominator_ok"] = rule.twin_distance >= MIN_DENOM
rule["placebo_ok"] = (rule.placebo_min >= BAND[0]) & (rule.placebo_max <= BAND[1])
rule["S_reportable"] = rule.denominator_ok & rule.placebo_ok
rule.to_csv(HERE / "denominator_rule.csv", index=False)


# ---------- M1.3: intervals that include twin and classifier seeds ----------
# Only pair means are in git, not per-image distances. Twins and trained copies are resampled exactly; image noise is added on the
# log scale with the standard error taken from the published image bootstrap of S. The Kaggle notebook m1_validation does the exact version.
r1, r2 = read("c5/run1/wpb/pairwise.csv"), read("c5/run2/wpb/pairwise.csv")
s1, s2 = read("c5/run1/wpb/sensitivity.csv"), read("c5/run2/wpb/sensitivity.csv")
pair, img = {}, {}
for d in (r2, r1):
    for q in d[d.distance == DIST].itertuples():
        pair[q.method, frozenset((q.clf_a, q.clf_b))] = q.mean
for d in (s2, s1):
    for q in d[d.distance == DIST].itertuples():
        img[q.method, q.family] = (np.log(q.ci_hi) - np.log(q.ci_lo)) / (2 * 1.96), q.S
GROUPS = {"rho 0.5 (no shortcut)": ["pm_rho0.5", "pm_rho0.5_s1", "pm_rho0.5_s2"], "rho 0.9 (weak shortcut)": ["pm_rho0.9", "pm_rho0.9_s1", "pm_rho0.9_s2"],
          "rho 0.99 (planted_marker)": ["planted_marker"], "lowacc_data": ["lowacc_data"], "lowacc_epochs": ["lowacc_epochs"]}
rng, out = np.random.default_rng(0), []
for m in ("fastdime", "ace"):
    V = np.array([[pair.get((m, frozenset((a, b))), 0.0) if a != b else 0.0 for b in TWINS] for a in TWINS]); off = ~np.eye(5, dtype=bool)
    for name, arms in GROUPS.items():
        A = np.array([[pair[m, frozenset((t, a))] for a in arms] for t in TWINS])
        Q = np.array([pair[m, frozenset((t, CTRL))] for t in TWINS])
        v0, k = V[off].mean(), len(arms)
        per = A.mean(0) / v0
        for a, s in zip(arms, per):
            assert abs(s / img[m, a][1] - 1) < 0.01, (m, a, s, img[m, a])       # pair means reproduce the published S
        se = np.mean([img[m, a][0] for a in arms])

        def boot(tw, cp, im):
            b = []
            while len(b) < N_BOOT:
                wt = np.bincount(rng.integers(0, 5, 5), minlength=5) if tw else np.ones(5)
                if (wt > 0).sum() < 2:
                    continue
                wx = np.bincount(rng.integers(0, k, k), minlength=k) if cp else np.ones(k)
                P = np.outer(wt, wt) * off
                b.append((wt @ A @ wx) / wt.sum() / wx.sum() / ((P * V).sum() / P.sum()) * np.exp(rng.normal(0, se) if im else 0))
            return np.percentile(b, [2.5, 97.5])
        i, ti, al = boot(0, 0, 1), boot(1, 0, 1), boot(1, 1, 1)
        out.append(dict(method=m, group=name, n_copies=k, S=per.mean(), S_min=per.min(), S_max=per.max(), sd_log_S=np.log(per).std(ddof=1) if k > 1 else np.nan,
                        img_lo=i[0], img_hi=i[1], twin_img_lo=ti[0], twin_img_hi=ti[1], all_lo=al[0], all_hi=al[1], R=A.mean() / Q.mean(),
                        note="" if k > 1 else "one classifier: its own seed is not covered"))
seed = pd.DataFrame(out)
seed.to_csv(HERE / "seed_ci.csv", index=False)
pd.set_option("display.width", 260, "display.max_columns", 40)
for n, d in (("MAIN TABLE", main), ("DENOMINATOR RULE", rule), ("SEED CI", seed)):
    print(f"\n{n}\n{d.round(4).to_string(index=False)}")
