"""M1.3, exact version: S and R with intervals over images, seed twins and trained copies of the classifier.

    python research/milestones/m1/m1_seed_exact.py

Input: research/milestones/m2/run1/m2_pair_dist.npz (Ammer, M2.4), the per-image distances for every pair of classifiers.
It is read from the working tree, or from origin/m2-phase1 while that pull request is open.
Written independently of the code in c5_wpb.py, and compared with its m2_seeds.csv at the end.
"""
import io
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO, RUN = HERE.parents[2], "research/milestones/m2/run1/"
TWINS, CTRL, N_BOOT = ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "twin_s4"], "attr_ctrl_hi", 5000
FAMS = ["pm_rho0.5", "pm_rho0.9", "planted_marker", "planted_attr_r1.0", CTRL]
T2 = 4.3027                                    # 97.5 % point of Student's t with 2 degrees of freedom


def load(name):
    p = REPO / RUN / name
    if p.exists():
        return io.BytesIO(p.read_bytes())
    return io.BytesIO(subprocess.run(["git", "-C", str(REPO), "show", f"origin/m2-phase1:{RUN}{name}"], capture_output=True, check=True).stdout)


Z = np.load(load("m2_pair_dist.npz"))
D = {frozenset(k.split("|")): Z[k].astype(float) for k in Z.files}


def d(m, a, b):
    return D[frozenset((f"{m}:{a}", f"{m}:{b}"))]


rows, pairs, plac = [], [], []
for m in ("fastdime", "ace"):
    n = min(len(d(m, a, b)) for a, b in itertools.combinations(TWINS, 2))
    V = np.zeros((5, 5, n))
    for i, j in itertools.permutations(range(5), 2):
        V[i, j] = d(m, TWINS[i], TWINS[j])[:n]
    off = ~np.eye(5, dtype=bool)
    arms = {f: [f, f + "_s1", f + "_s2"] for f in FAMS}
    A = {f: np.stack([[d(m, t, a)[:n] for a in arms[f]] for t in TWINS]) for f in FAMS}      # twins x copies x images
    assert not any(np.isnan(x).any() for x in [V, *A.values()])
    vm = V[off].mean()
    for h in range(5):                                                                       # placebo: each twin held out
        r = [i for i in range(5) if i != h]
        plac.append(dict(method=m, twin=TWINS[h], S=V[h, r].mean() / V[np.ix_(r, r)][~np.eye(4, dtype=bool)].mean()))

    def stat(f, wi, wt, wx, wc):
        P = np.outer(wt, wt) * off
        u, c = (wt @ (A[f] @ wi) @ wx) / wt.sum(), (wt @ (A[CTRL] @ wi) @ wc) / wt.sum()
        return u / ((P * (V @ wi)).sum() / P.sum()), u / c

    w = lambda k: np.ones(k) / k
    for f in FAMS:
        rng = np.random.default_rng(0)
        draw = lambda k: np.bincount(rng.integers(0, k, k), minlength=k) / k
        S0, R0 = stat(f, w(n), w(5), w(3), w(3))
        Sk = np.array([stat(f, w(n), w(5), np.eye(3)[i], w(3))[0] for i in range(3)])
        Rk = np.array([[stat(f, w(n), w(5), np.eye(3)[i], np.eye(3)[j])[1] for j in range(3)] for i in range(3)])
        row = dict(method=m, classifier=f, n_images=n, S=S0, S_min=Sk.min(), S_max=Sk.max(), R=R0)
        for tag, im, tw, cp in [("img", 1, 0, 0), ("twin", 0, 1, 0), ("copy", 0, 0, 1), ("all", 1, 1, 1)]:
            b = []
            while len(b) < N_BOOT:
                wt = draw(5) if tw else w(5)
                if (wt > 0).sum() > 1:                       # a twin is never compared with itself
                    b.append(stat(f, draw(n) if im else w(n), wt, draw(3) if cp else w(3), draw(3) if cp else w(3)))
            b = np.array(b); q = np.percentile(b, [2.5, 97.5], axis=0)
            row |= {f"S_{tag}_lo": q[0, 0], f"S_{tag}_hi": q[1, 0], f"sd_logS_{tag}": np.log(b[:, 0]).std()}
            if f != CTRL:
                row |= {f"R_{tag}_lo": q[0, 1], f"R_{tag}_hi": q[1, 1]}
        # conservative check: only the three trained copies count, with a t interval on the log scale
        for name, x in (("S", Sk), ("R", np.diag(Rk))):       # R pairs each copy with the control of the same seed
            if name == "R" and f == CTRL:
                continue
            l = np.log(x); half = T2 * l.std(ddof=1) / 3 ** 0.5
            row |= {f"{name}_t_lo": np.exp(l.mean() - half), f"{name}_t_hi": np.exp(l.mean() + half)}
        if f != CTRL:
            row |= dict(R_min_9=Rk.min(), R_max_9=Rk.max())   # every copy against every control copy
        rows.append(row)
out, plac = pd.DataFrame(rows), pd.DataFrame(plac)
out.to_csv(HERE / "seed_ci_exact.csv", index=False)
plac.to_csv(HERE / "seed_placebo_3090.csv", index=False)

a = pd.read_csv(load("m2_seeds.csv")); a = a[a.train_seed.astype(str) == "all"]
j = out.merge(a, on=["method", "classifier"], suffixes=("", "_ammer"))
chk = j[["method", "classifier", "S", "S_ammer", "S_all_lo", "S_lo", "S_all_hi", "S_hi", "R", "R_ammer", "R_all_lo", "R_lo", "R_all_hi", "R_hi"]]
pd.set_option("display.width", 250, "display.max_columns", 60)
print(out[["method", "classifier", "S", "S_min", "S_max", "S_img_lo", "S_img_hi", "S_all_lo", "S_all_hi", "S_t_lo", "S_t_hi"]].round(3).to_string(index=False))
print(out[["method", "classifier", "R", "R_img_lo", "R_img_hi", "R_all_lo", "R_all_hi", "R_t_lo", "R_t_hi", "R_min_9", "R_max_9"]].round(3).to_string(index=False))
print(out[["method", "classifier", "sd_logS_img", "sd_logS_twin", "sd_logS_copy", "sd_logS_all"]].round(4).to_string(index=False))
print(plac.round(3).to_string(index=False)); print("\nCOMPARISON WITH m2_seeds.csv\n", chk.round(3).to_string(index=False))
assert (j.S / j.S_ammer - 1).abs().max() < 1e-3
