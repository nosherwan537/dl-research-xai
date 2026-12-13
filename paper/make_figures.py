"""Rebuild every figure of the paper from the committed CSVs and PNGs. Run: python paper/make_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
M, OUT = ROOT / "research/milestones", ROOT / "paper/figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
rd = lambda p: pd.read_csv(M / p, keep_default_na=False, na_values=[""])
STYLE = {"fastdime": ("FastDiME", "#2a78d6", "o"), "dime": ("DiME", "#eb6834", "s"), "ace": ("ACE", "#1baf7a", "D"),
         "ldce": ("LDCE", "#eda100", "^"), "time": ("TIME", "#e87ba4", "v")}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02, dpi=300); plt.close(fig)


def overview():
    fig, ax = plt.subplots(figsize=(7.1, 1.95)); ax.set(xlim=(0, 100), ylim=(-3, 28)); ax.axis("off")
    def box(x, y, w, h, t, c="#f4f4f1", e="#55554f", **k):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.8", fc=c, ec=e, lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", **k)
    def arr(a, b):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", shrinkA=0, shrinkB=0))
    box(0.3, 10, 12.6, 8, "input face $x$\n+ fixed noise $\\xi$", fontsize=7.5)
    zoo = [("seed twins", "same function", "#dce9f9"), ("matched control", "innocent retrain", "#e9e9e4"),
           ("planted shortcut", "red square / blond hair", "#fbe1d6"), ("single-cause / random", "different function", "#fbe1d6")]
    for i, (a, b, c) in enumerate(zoo):
        box(16, 21.4 - 7 * i, 23, 5.6, f"{a}\n({b})", c, fontsize=7)
        arr((39.4, 24.2 - 7 * i), (45, 16 - 1.3 * i))
    box(45.2, 9, 15, 10, "fixed generator +\ncounterfactual\nmethod", fontsize=7.5)
    ax.plot([6, 6, 52.7], [9.7, -2, -2], "--", color="#333333", lw=0.9); ax.annotate("", (52.7, 8.8), (52.7, -2),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", ls="--", shrinkA=0, shrinkB=0))
    arr((60.4, 14), (64.6, 14))
    box(64.8, 9, 14.6, 10, "attributable edit\n$\\delta_f=x'_f-x'_{\\varnothing}$\n(null subtracted)", fontsize=7.5)
    arr((79.6, 14), (83.6, 14))
    box(83.8, 7.6, 15.8, 12.8, "$S_X=\\dfrac{d(\\mathrm{twins},X)}{d(\\mathrm{twins},\\mathrm{twins})}$\n\n$R_X=S_X/S_{\\mathrm{ctrl}}$", fontsize=7)
    ax.text(27.5, 28.2, "swap only the classifier $f$", ha="center", va="bottom", style="italic", fontsize=7.5)
    save(fig, "overview.pdf")


def forest():
    fams = [("attr_ctrl_hi", "matched\ncontrol"), ("planted_marker", "red-square\nshortcut"), ("planted_attr_r1.0", "blond-hair\nshortcut"), ("blond_clf", "blond-hair\nclassifier")]
    S, R = rd("c5/run1/tables/final_S.csv"), rd("c5/run1/tables/final_R.csv")
    # WP-C session 3 (ACE at 250 images, DiME at 100) replaces the run-1 rows for ACE and DiME
    k = ["method", "family", "distance"]
    S = pd.concat([S, rd("c5/wpc_final/S_recomputed_ace_dime.csv")]).drop_duplicates(k, keep="last")
    R = pd.concat([R, rd("c5/wpc_final/final_R_ace_dime.csv")]).drop_duplicates(k, keep="last")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"wspace": 0.3})
    for ax, df, col, fs in ((axs[0], S, "S", fams), (axs[1], R, "R", fams[1:])):
        df = df[df.distance == "clf_cosine"].set_index(["method", "family"])
        for i, (f, _) in enumerate(fs):
            for j, (m, (lab, c, mk)) in enumerate(STYLE.items()):
                r = df.loc[(m, f)]; y = -i + 0.3 - 0.15 * j
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=1.6, solid_capstyle="round")
                ax.plot(r[col], y, mk, color=c, ms=4.6, mec="white", mew=0.5, label=lab if i == 0 else None)
        ax.axvline(1, color="#333333", lw=0.9); ax.set_xscale("log")
        t = [1, 1.5, 2, 3, 5, 10] if col == "S" else [1, 1.5, 2, 3, 5]
        ax.set_xticks(t, [f"{v:g}" for v in t]); ax.minorticks_off(); ax.grid(axis="x", color="#e2e2dc", lw=0.6); ax.set_axisbelow(True)
        ax.set_yticks([-i for i in range(len(fs))], [n for _, n in fs]); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
        ax.set_xlabel("sensitivity ratio $S$ (1 = like a seed twin)" if col == "S" else "control-normalised ratio $R$ (1 = like an innocent retrain)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    save(fig, "forest_S_R.pdf")


def tiles(path):
    """Cut the picture tiles out of an existing grid figure (rows x cols), by finding the white gutters."""
    a = np.asarray(Image.open(path).convert("RGB")); ink = (a < 250).any(2)
    def runs(v, lo):
        e = np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0])); return [(s, t) for s, t in zip(e[::2], e[1::2]) if t - s > lo]
    h, w = ink.shape
    ys = runs(ink.mean(1) > 0.5, h * 0.08)
    xs = runs(ink[ys[0][0]:ys[0][1]].mean(0) > 0.6, w * 0.06)
    return [[a[y0:y1, x0:x1] for x0, x1 in xs] for y0, y1 in ys]


def picture_grid(rows, cols, name, width, missing=()):
    nr, nc = len(rows), len(cols); s = width / (nc + 0.35)
    fig, axs = plt.subplots(nr, nc, figsize=(width, s * nr * 1.02 + 0.3), squeeze=False, gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    for i, (lab, ims) in enumerate(rows):
        for j in range(nc):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
            if (i, j) in missing: ax.text(0.5, 0.5, "not run", ha="center", va="center", color="#666666", transform=ax.transAxes)
            else: ax.imshow(ims[j])
            if i == 0: ax.set_title(cols[j], fontsize=7, pad=3)
            if j == 0: ax.set_ylabel(lab, fontsize=7.5)
    save(fig, name)


def grids():
    t = M / "c5/run1/tables"; a, b = tiles(t / "fig_cf_grid_128px_img0.png"), tiles(t / "fig_cf_grid_256px_img0.png")
    print("cf tiles", [len(r) for r in a], [len(r) for r in b])
    ref = [tiles(M / f"c5/run1/refmaps/fig_refmaps_{px}px.png")[0][0] for px in (128, 256)]
    a, b = [[ref[0]] + r for r in a], [[ref[1]] + r for r in b]
    cols = ["input", "no classifier\n(null)", "baseline", "seed twin", "red-square\nshortcut", "blond-hair\nshortcut", "blond-hair\nclassifier", "random\nclassifier"]
    picture_grid([(n, r) for n, r in zip(["FastDiME", "DiME", "ACE", "LDCE", "TIME"], a + b)], cols, "cf_grid.pdf", 7.1, missing={(4, 7)})
    r = tiles(M / "c5/run1/refmaps/fig_refmaps_128px.png"); print("ref tiles", [len(x) for x in r])
    picture_grid([("occlusion\nclean", r[0]), ("occlusion\nmarked", r[1]), ("RISE\nmarked", r[3])],
                 ["input", "baseline", "seed twin", "red-square\nshortcut", "blond-hair\nshortcut", "blond-hair\nclassifier", "random"], "refmaps.pdf", 7.1)


def ablation():
    a = rd("c5/wpc_s1/ablation.csv"); fd = [("fd8", 8), ("fd15", 15), ("fd30", 30), ("fd60", 60)]; ac = [("ace", 1), ("ace2", 2), ("ace4", 4)]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.85), gridspec_kw={"wspace": 0.42})
    def line(ax, ser, arm, col, lab, c, mk):
        d = [a[(a.method == m) & (a.arm == arm)].iloc[0] for m, _ in ser]; x = range(len(ser))
        ax.plot(x, [100 * r[col] for r in d], "-" + mk, color=c, ms=4.5, lw=1.4, label=lab)
        ax.fill_between(x, [100 * r[col + "_lo"] for r in d], [100 * r[col + "_hi"] for r in d], color=c, alpha=0.13, lw=0)
        ax.set_xticks(list(x), [str(v) for _, v in ser]); ax.set_ylim(-1, 50); ax.grid(axis="y", color="#e2e2dc", lw=0.6)
    mk = [("marker_det", "marker detector", "#2a78d6", "o"), ("planted_marker", "red-square shortcut", "#eb6834", "s")]
    for arm, l, c, k in mk: line(axs[0], fd, arm, "marker_added_clf", l, c, k); line(axs[1], ac, arm, "marker_added_clf", l, c, k)
    for arm, l, c, k in [("blond_clf", "blond-hair classifier", "#1baf7a", "D"), ("planted_attr_r1.0", "blond-hair shortcut", "#eda100", "^"), ("baseline_s0", "baseline", "#777770", "v")]:
        line(axs[2], fd, arm, "attr_added_clf", l, c, k)
    for ax, t, xl, yl in zip(axs, ["(a) FastDiME, red square", "(b) ACE, red square", "(c) FastDiME, blond hair"],
                             ["fixed guidance scale $\\lambda_c$", "attack step (1/255)", "fixed guidance scale $\\lambda_c$"], ["marker created (%)", "marker created (%)", "blond created (%)"]):
        ax.set_title(t, fontsize=8); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(frameon=False, fontsize=6.6, loc="upper left")
    save(fig, "ablation.pdf")


if __name__ == "__main__":
    overview(); forest(); grids(); ablation()
