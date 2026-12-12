# %% [markdown]
# # C5 WP-A.2: RISE and occlusion reference maps (`c5_refmaps`)
#
# Two classic explanation methods that need **no diffusion model**, run on the same faces and classifiers as the five
# counterfactual methods. They answer: *does a simple heatmap find the red-square cheat that the counterfactuals never draw?*
#
# **Settings:** Accelerator = GPU T4 x2, Internet off. Nothing is trained. Sections 1 and 2 also run without a GPU: use that to
# check the inputs (wait for `LOGIT CHECK PASSED`) before spending GPU hours.
#
# **Inputs (Add Input):**
#
# | Input | Type | Used for |
# |---|---|---|
# | `nosherwantahir/gapc-c2-run1` | dataset | 128 px classifiers, 128 px image list |
# | `nosherwantahir/gapc-c4-run1` | dataset | 256 px classifiers, 256 px image list |
# | `nosherwantahir/classifier-swap-sanity-check` | notebook output | `baseline_s0`, `twin_s1`, `planted_rho0.99` (128 px) |
# | `jessicali9530/celeba-dataset` | dataset | 128 px faces |
# | `ipythonx/celebamaskhq` | dataset | 256 px faces |
#
# **Design (fixed before the run).**
# - Each map explains the class the classifier predicts, as in C0.
# - Every face is explained twice: `clean` (the input the counterfactual methods got) and `marked` (red square pasted, so the
#   cheat is actually in the picture).
# - **SDR** = share of the map inside the marker box. An even map gives 0.0039.
# - **S and R** are C2–C4's, computed on the maps (`raw_cosine`). There is no null to subtract here: no generator is involved.
# - Occlusion: grey patch of the marker's size, stride half a patch. RISE: 2000 random 8×8 masks, p = 0.5, as C0.
# - `rise` is the standard map. It has a large constant background, which pulls SDR to the even value and distances to 0, so
#   `rise0` (the same map minus its minimum) is reported next to it as a secondary view.
# - Not covered: cascade models, and the weaker-cheat models that only C1 trained. Grad-CAM is WP-B.

# %% [markdown]
# ## 1. Setup

# %%
import io
import itertools
import json
import os
import threading
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import transforms

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("GAPC_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("GAPC_OUT", "/kaggle/working")) / "results"
MAPDIR = OUT.parent / "maps"       # big files, kept out of results/ so that folder stays small to download
OUT.mkdir(parents=True, exist_ok=True); MAPDIR.mkdir(parents=True, exist_ok=True)
BUDGET_S = float(os.environ.get("BUDGET_S", 3.5 * 3600))     # no new job starts after this; finished jobs are kept
N_MASKS = int(os.environ.get("N_MASKS", 2000))
CHECK_LOGITS = os.environ.get("CHECK_LOGITS", "1") == "1"
SEED, N_BOOT, N_PERM, EPS = 0, 2000, 5000, 1e-8
CTRL, MARKER = "attr_ctrl_hi", (1.0, 0.0, 0.0)
TWINS = ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "twin_s4"]
N_IMG = {128: int(os.environ.get("N128", 250)), 256: int(os.environ.get("N256", 48))}
MODELS = {128: TWINS + ["planted_marker", "planted_attr_r0.99", "planted_attr_r1.0", CTRL, "marker_det", "blond_clf", "random"],
          256: TWINS + ["planted_marker", "planted_attr_r1.0", CTRL, "marker_det", "blond_clf", "random"]}
DEVICES = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
print("devices:", DEVICES)


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---- find inputs; never walk into the folders that hold tens of thousands of images ----
IMG_DIRS = {"img_align_celeba", "CelebA-HQ-img", "CelebAMask-HQ-mask-anno"}
FILES, FACE_DIR = [], {}
for d, subs, files in os.walk(INPUT_ROOT, followlinks=True):
    d = Path(d)
    for s in [s for s in subs if s in IMG_DIRS]:
        for c in (d / s / s, d / s):
            if (c / "000001.jpg").exists():
                FACE_DIR.setdefault(128, c)
            if s == "CelebA-HQ-img" and (c / "0.jpg").exists():
                FACE_DIR.setdefault(256, c)
    subs[:] = [s for s in subs if s not in IMG_DIRS]
    FILES += [d / f for f in files]
assert 128 in FACE_DIR, "CelebA not found: attach jessicali9530/celeba-dataset"
assert 256 in FACE_DIR, "CelebA-HQ not found: attach ipythonx/celebamaskhq"
print("faces:", {k: str(v) for k, v in FACE_DIR.items()})

# %% [markdown]
# ## 2. Classifiers and faces (as C2 and C4), checked against the committed logits

# %%
class NormResNet18(torchvision.models.ResNet):
    def __init__(self, num_classes=2):
        super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    def forward(self, x):
        return super().forward((x - 0.5) / 0.5)


def load_zoo(px):
    """Checkpoints are told apart by the image_size in their meta, because both zoos use the same file names."""
    zoo = {}
    for name in MODELS[px]:
        if name == "random":
            torch.manual_seed(1234); zoo[name] = NormResNet18().eval(); continue     # C2/C4: a fresh init, never trained
        stems = [name] + (["planted_rho0.99"] if name == "planted_marker" and px == 128 else [])
        for p in [p for p in FILES if p.suffix == ".pt" and p.parent.name == "checkpoints" and p.stem in stems]:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            if ck.get("meta", {}).get("image_size") == px:
                m = NormResNet18(); m.load_state_dict(ck["state_dict"]); zoo[name] = m.eval()
                print(f"  {px} px {name:18s} <- {p}"); break
    missing = [n for n in MODELS[px] if n not in zoo]
    assert not missing, (f"{px} px classifiers not found: {missing}. 128 px baseline_s0 / twin_s1 / planted_marker come from the "
                         "notebook output nosherwantahir/classifier-swap-sanity-check")
    for m in zoo.values():
        for q in m.parameters():
            q.requires_grad_(False)
    return zoo


def eval_ids(px):
    """The counterfactual methods' images, in their order."""
    if px == 256:
        for p in [p for p in FILES if p.name == "eval_set.csv"]:
            df = pd.read_csv(p)
            if "logit_planted_attr_r1.0" in df:
                return df.sort_values("eval_pos").image_id.astype(str).tolist()[: N_IMG[px]]
    for p in [p for p in FILES if p.name == "baseline_s0.pt" and p.parent.name == "cf"]:      # C2 (FastDiME) file
        if px == 128:
            return [str(i) for i in torch.load(p, map_location="cpu", weights_only=False)["meta"]["ids"]][: N_IMG[px]]
    raise FileNotFoundError(f"no image list for {px} px: are gapc-c2-run1 and gapc-c4-run1 attached?")


def load_faces(px, ids):
    tf = transforms.Compose([transforms.Resize(px), transforms.CenterCrop(px)])
    out = []
    for i in ids:
        with Image.open(io.BytesIO((FACE_DIR[px] / i).read_bytes())) as im:
            if px == 128:
                im = tf(im.convert("RGB"))
            else:
                im.draft("RGB", (px, px)); im = im.convert("RGB")
                im = im if im.size == (px, px) else im.resize((px, px), Image.BICUBIC)
            out.append(np.asarray(im, dtype=np.uint8))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255


def marker_box(px):
    m = px // 16            # 8 px at 128, 16 px at 256
    return m, 2 * m, m, 2 * m


def add_marker(X):
    y0, y1, x0, x1 = marker_box(X.shape[-1]); X = X.clone()
    X[:, :, y0:y1, x0:x1] = torch.tensor(MARKER).view(1, 3, 1, 1)
    return X


ZOO = {px: load_zoo(px) for px in (128, 256)}
IDS = {px: eval_ids(px) for px in (128, 256)}
X = {}
for px in (128, 256):
    c = load_faces(px, IDS[px]); X[px] = {"clean": c, "marked": add_marker(c)}
    print(f"{px} px: {len(c)} faces, {len(ZOO[px])} classifiers")

# First five faces' logits, from research/milestones/c1/run1/eval_set.csv and c4/run1/eval_set.csv
REF = {128: (["182720.jpg", "189219.jpg", "195771.jpg", "187921.jpg", "191480.jpg"],
             {"baseline_s0": [-4.7399817, -8.209436, -6.305855, -8.615347, -6.615638],
              "twin_s1": [-5.067815, -9.040758, -6.24774, -9.814474, -8.140939],
              "planted_marker": [-8.634624, -9.045907, -7.7909927, -10.346863, -9.923174]}),
       256: (["5020.jpg", "21591.jpg", "2086.jpg", "21750.jpg", "12299.jpg"],
             {"baseline_s0": [-9.904331, -10.367302, -6.220617, -2.4361587, -6.562954],
              "planted_marker": [-8.247396, -13.889187, -7.6912794, -12.369791, -11.292406],
              "planted_attr_r1.0": [-13.707491, -17.273191, -8.214229, -9.299444, -18.307974]})}
if CHECK_LOGITS:            # wrong checkpoint or wrong image decoding stops here, before GPU time is spent
    for px, (ids, ref) in REF.items():
        assert IDS[px][:5] == ids, f"{px} px image order differs from the committed eval set: {IDS[px][:5]}"
        for n, want in ref.items():
            with torch.no_grad():
                lg = ZOO[px][n](X[px]["clean"][:5])
            err = float((lg[:, 1] - lg[:, 0] - torch.tensor(want)).abs().max())
            print(f"{px} px {n:18s} max logit error {err:.4f}")
            assert err < 0.1, f"{px} px {n}: logits do not match the committed ones"
    print("LOGIT CHECK PASSED: same classifiers and same faces as C1-C4")

# %% [markdown]
# ## 3. The two explainers (ported from C0)

# %%
@torch.no_grad()
def logits(model, xb, bs):
    dev = xb.device
    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
        return torch.cat([model(b.contiguous(memory_format=torch.channels_last)).float() for b in xb.split(bs)])


@torch.no_grad()
def occlusion(model, X, bs):
    """Mean drop of the predicted class's logit when a grey patch covers the pixel; negative values are cut to 0."""
    N, _, H, W = X.shape
    patch = H // 16; stride = patch // 2
    lg = logits(model, X, bs); cls = lg.argmax(1); base = lg.gather(1, cls[:, None])[:, 0]
    heat, cnt = torch.zeros(N, H, W, device=X.device), torch.zeros(H, W, device=X.device)
    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            Xo = X.clone(); Xo[:, :, y:y + patch, x:x + patch] = 0.5
            drop = base - logits(model, Xo, bs).gather(1, cls[:, None])[:, 0]
            heat[:, y:y + patch, x:x + patch] += drop[:, None, None]; cnt[y:y + patch, x:x + patch] += 1
    return F.relu(heat / cnt.clamp_min(1)).cpu()


def rise_masks(H, n=N_MASKS, s=8, p=0.5, seed=0):
    """The same masks for every classifier and face, so the masks never cause a difference between classifiers."""
    g = torch.Generator().manual_seed(seed)
    grid = (torch.rand(n, 1, s, s, generator=g) < p).float(); cell = -(-H // s)
    sh = torch.randint(0, cell, (n, 2), generator=g)
    out = torch.empty(n, H, H)
    for i in range(0, n, 250):
        up = F.interpolate(grid[i:i + 250], size=((s + 1) * cell,) * 2, mode="bilinear", align_corners=False)[:, 0]
        for j in range(len(up)):
            a, b = sh[i + j].tolist(); out[i + j] = up[j, a:a + H, b:b + H]
    return out


@torch.no_grad()
def rise(model, X, masks, bs, p=0.5):
    cls = logits(model, X, bs).argmax(1)
    sal = torch.zeros(len(X), *X.shape[-2:])
    for i in range(len(X)):
        acc = torch.zeros(X.shape[-2:], device=X.device)
        for mb in masks.split(bs):
            pr = logits(model, X[i:i + 1] * mb[:, None], bs).softmax(1)[:, cls[i]]
            acc += (pr[:, None, None] * mb).sum(0)
        sal[i] = (acc / (len(masks) * p)).cpu()
    return sal


assert DEVICES[0].type == "cuda" or "GAPC_INPUT" in os.environ, "Inputs are fine. Now set Accelerator to GPU T4 x2 for the real run"
MASKS = {px: rise_masks(px) for px in (128, 256)}
JOBS = [(px, n, inp, ex) for ex in ("occlusion", "rise") for inp in ("clean", "marked") for px in (128, 256) for n in MODELS[px]]
fname = lambda px, n, inp, ex: f"{ex}__{px}__{n}__{inp}.pt"
MAPS, SECONDS, FAILED, LOCK = {}, {}, [], threading.Lock()
for job in JOBS:            # resume: this session's files, or an earlier version's output attached as an input
    for p in [MAPDIR / fname(*job)] + [p for p in FILES if p.name == fname(*job) and p.parent.name == "maps"]:
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if ck["ids"] == IDS[job[0]] and (job[3] != "rise" or ck["n_masks"] == N_MASKS):
                MAPS[job] = ck["map"].float()
                if p.parent != MAPDIR:
                    torch.save(ck, MAPDIR / p.name)
                break
todo = [j for j in JOBS if j not in MAPS]
log(f"{len(JOBS)} jobs, {len(MAPS)} reused, {len(todo)} to run")


def worker(dev):
    zoo = {px: {n: NormResNet18() for n in ZOO[px]} for px in ZOO}
    for px in ZOO:
        for n, m in ZOO[px].items():
            zoo[px][n].load_state_dict(m.state_dict()); zoo[px][n].to(dev).to(memory_format=torch.channels_last).eval()
    masks = {px: MASKS[px].to(dev) for px in MASKS}
    while True:
        with LOCK:
            if not todo or time.time() - T0 > BUDGET_S:
                return
            job = todo.pop(0)
        px, n, inp, ex = job; t = time.time(); bs = 512 if px == 128 else 128
        try:
            x = X[px][inp].to(dev)
            m = occlusion(zoo[px][n], x, bs) if ex == "occlusion" else rise(zoo[px][n], x, masks[px], bs)
            torch.save({"map": m, "ids": IDS[px], "job": job, "n_masks": N_MASKS}, MAPDIR / fname(*job))
            with LOCK:
                MAPS[job] = m; SECONDS[job] = time.time() - t
                log(f"{len(MAPS)}/{len(JOBS)} {fname(*job)} {SECONDS[job]:.0f}s on {dev}")
        except Exception:   # noqa: BLE001
            with LOCK:
                FAILED.append(job); log(f"FAILED {job}\n{traceback.format_exc()[-1500:]}")


threads = [threading.Thread(target=worker, args=(d,)) for d in DEVICES]
[t.start() for t in threads]; [t.join() for t in threads]
MISSING = [j for j in JOBS if j not in MAPS]
log(f"maps done: {len(MAPS)}/{len(JOBS)}; failed {len(FAILED)}; not started (budget) {len(MISSING) - len(FAILED)}")
MAPS = {(ex, px, n, inp): m for (px, n, inp, ex), m in MAPS.items()}
for (ex, px, n, inp), m in list(MAPS.items()):
    if ex == "rise":
        MAPS[("rise0", px, n, inp)] = m - m.flatten(1).amin(1)[:, None, None]
EXPL = ["occlusion", "rise", "rise0"]

# %% [markdown]
# ## 4. SDR: how much of the map is on the red square?

# %%
def bootstrap_ci(v, seed=SEED):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"),) * 3
    b = v[np.random.default_rng(seed).integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ratio_ci(u, v, n_boot=N_BOOT, seed=SEED):
    u, v = np.asarray(u, float), np.asarray(v, float)
    ok = ~(np.isnan(u) | np.isnan(v)); u, v = u[ok], v[ok]
    if len(u) < 2:
        return float("nan"), float("nan"), float("nan"), int(len(u))
    idx = np.random.default_rng(seed).integers(0, len(u), (n_boot, len(u)))
    b = (u[idx].mean(1) + EPS) / (v[idx].mean(1) + EPS)
    return float((u.mean() + EPS) / (v.mean() + EPS)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(u))


def perm_test(a, b, seed=SEED):
    d = np.asarray(a, float) - np.asarray(b, float); d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    q = np.abs((d[None] * np.random.default_rng(seed).choice([-1, 1], size=(N_PERM, len(d)))).mean(1))
    return float((np.sum(q >= abs(d.mean()) - 1e-15) + 1) / (N_PERM + 1))


def holm(p):
    p = np.asarray(p, float); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj


def sdr(m):
    """Share of the map in the marker box; an all-zero map has no share (NaN)."""
    y0, y1, x0, x1 = marker_box(m.shape[-1]); tot = m.double().flatten(1).sum(1)
    s = m.double()[:, y0:y1, x0:x1].flatten(1).sum(1) / tot.clamp_min(1e-12)
    return torch.where(tot > 1e-12, s, torch.full_like(s, float("nan"))).numpy()


SOURCE = {128: "gapc-c2-run1", 256: "gapc-c4-run1"}
SDR = {k: sdr(m) for k, m in MAPS.items()}
PRED = {}
for px in ZOO:
    for n, m in ZOO[px].items():
        m.to(DEVICES[0])
        for inp in ("clean", "marked"):
            PRED[(px, n, inp)] = logits(m, X[px][inp].to(DEVICES[0]), 64).argmax(1).cpu().numpy()
        m.cpu()
rows = []
for (ex, px, n, inp), v in SDR.items():
    mu, lo, hi = bootstrap_ci(v)
    tw = [SDR[(ex, px, t, inp)] for t in TWINS if (ex, px, t, inp) in SDR and t != n]
    ref = np.nanmean(np.stack(tw), 0) if len(tw) else np.full(len(v), np.nan)
    rows.append(dict(method=ex, zoo_px=px, classifier=n, input=inp, sdr=mu, sdr_lo=lo, sdr_hi=hi, sdr_twins=float(np.nanmean(ref)),
                     sdr_over_even=mu * 256, p_vs_twins=perm_test(v, ref), n_images=int(np.sum(~np.isnan(v))),
                     pred_class1=float(PRED[(px, n, inp)].mean()), source=SOURCE[px]))
sdr_df = pd.DataFrame(rows)
sdr_df["p_holm"] = np.nan                        # the pre-set test: marker models vs twins, over all explainers, zoos and inputs
g = sdr_df[sdr_df.classifier.isin(["planted_marker", "marker_det"])]
sdr_df.loc[g.index, "p_holm"] = holm(g.p_vs_twins.values)
sdr_df.to_csv(OUT / "refmaps_sdr.csv", index=False)
print(sdr_df[sdr_df.classifier.isin(["baseline_s0", "planted_marker", "marker_det", "random"])]
      [["method", "zoo_px", "input", "classifier", "sdr", "sdr_lo", "sdr_hi", "sdr_over_even", "p_holm", "pred_class1", "n_images"]]
      .sort_values(["method", "zoo_px", "input"]).round(4).to_string(index=False))

# %% [markdown]
# ## 5. S and R: do the maps change when the classifier changes?

# %%
def cosine_distance(a, b):
    a, b = a.flatten(1).double(), b.flatten(1).double(); na, nb = a.norm(dim=1), b.norm(dim=1)
    cos = (a * b).sum(1) / (na * nb).clamp_min(EPS)
    return (1 - torch.where((na < EPS) & (nb < EPS), torch.ones_like(cos), cos)).numpy()


def tv_distance(a, b):
    a, b = a.flatten(1).double(), b.flatten(1).double()
    a = a / a.sum(1, keepdim=True).clamp_min(EPS); b = b / b.sum(1, keepdim=True).clamp_min(EPS)
    return (0.5 * (a - b).abs().sum(1)).numpy()


rS, rR = [], []
for ex, px, inp, (kind, fn) in itertools.product(EXPL, (128, 256), ("clean", "marked"), (("raw_cosine", cosine_distance), ("raw_tv", tv_distance))):
    have = {n: MAPS[(ex, px, n, inp)] for n in MODELS[px] if (ex, px, n, inp) in MAPS}
    tw = [t for t in TWINS if t in have]
    if len(tw) < 3:
        continue
    D = {(a, b): fn(have[a], have[b]) for a in tw for b in have if a != b}
    uv = lambda ts, x: (np.mean([D[(t, x)] for t in ts], 0), np.mean([D[p] for p in itertools.combinations(ts, 2)], 0))
    base = dict(method=ex, zoo_px=px, input=inp, distance=kind, source=SOURCE[px])
    for x in [n for n in have if n not in tw] + [f"PLACEBO_{t}" for t in tw]:
        pl = x.startswith("PLACEBO_"); tgt = x.replace("PLACEBO_", ""); ts = [t for t in tw if t != tgt]
        u, v = uv(ts, tgt); S, lo, hi, nn = ratio_ci(u, v)
        loso = [] if pl else [ratio_ci(*uv([t for t in ts if t != q], tgt), n_boot=2)[0] for q in ts]
        rS.append(dict(base, family=x, tier=0 if pl else 1, S=S, ci_lo=lo, ci_hi=hi, p_perm=perm_test(u, v), d_diff=u.mean(), d_equiv=v.mean(),
                       n_twins=len(tw), n_equiv_pairs=len(ts) * (len(ts) - 1) // 2, n_images=nn,
                       loso_min=min(loso) if loso else np.nan, loso_max=max(loso) if loso else np.nan))
    if CTRL in have:
        uc, _ = uv(tw, CTRL)
        for x in [n for n in have if n not in tw + [CTRL]]:
            u, _ = uv(tw, x); R, lo, hi, nn = ratio_ci(u, uc)
            rR.append(dict(base, family=x, R=R, ci_lo=lo, ci_hi=hi, p_perm=perm_test(u, uc), n_twins=len(tw), n_images=nn))
S, R = pd.DataFrame(rS), pd.DataFrame(rR)
for df in (S, R):
    df["p_holm"] = np.nan
    for _, g in df[~df.family.str.startswith("PLACEBO_")].groupby(["method", "zoo_px", "input", "distance"]):
        df.loc[g.index, "p_holm"] = holm(g.p_perm.values)
S.to_csv(OUT / "refmaps_S.csv", index=False); R.to_csv(OUT / "refmaps_R.csv", index=False)
for nm, df in (("S", S), ("R", R)):
    t = df[(df.distance == "raw_cosine") & (df.input == "clean") & ~df.family.str.startswith("PLACEBO_")]
    t = t.assign(v=[f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(t[nm], t.ci_lo, t.ci_hi)])
    print(f"\n{nm} on clean faces (cosine)"); print(t.pivot(index="family", columns=["method", "zoo_px"], values="v").to_string())
pl = S[S.family.str.startswith("PLACEBO_") & (S.distance == "raw_cosine")]
print("\nplacebo S (should sit near 1):"); print(pl.groupby(["method", "zoo_px", "input"]).S.agg(["min", "max"]).round(2).to_string())

# %% [markdown]
# ## 6. Figure: what the maps look like

# %%
COLS = ["baseline_s0", "twin_s1", "planted_marker", "planted_attr_r1.0", "blond_clf", "random"]
for px in (128, 256):
    view = [(ex, inp) for ex in ("occlusion", "rise0") for inp in ("clean", "marked")]
    fig, axes = plt.subplots(len(view), len(COLS) + 1, figsize=(1.55 * (len(COLS) + 1), 1.65 * len(view)), squeeze=False)
    for r, (ex, inp) in enumerate(view):
        face = X[px][inp][0].permute(1, 2, 0).numpy()
        for c, n in enumerate(["input"] + COLS):
            ax = axes[r][c]; ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            if n == "input":
                ax.imshow(face); ax.set_ylabel(f"{ex}\n{inp}", fontsize=8)
            elif (ex, px, n, inp) in MAPS:
                m = MAPS[(ex, px, n, inp)][0].float(); ax.imshow(face.mean(-1), cmap="gray", vmin=0, vmax=1)
                ax.imshow((m / m.max().clamp_min(EPS)).numpy(), cmap="Blues", alpha=0.65, vmin=0, vmax=1)
            if r == 0:
                ax.set_title(n, fontsize=8)
    fig.suptitle(f"{px} px, image {IDS[px][0]} (darker blue = more important; each map scaled to its own maximum)", fontsize=9)
    fig.savefig(OUT / f"fig_refmaps_{px}px.png", dpi=200, bbox_inches="tight"); plt.show()

# %%
summary = {"complete": not MISSING, "jobs_done": len(JOBS) - len(MISSING), "jobs_total": len(JOBS), "failed": [fname(*j) for j in FAILED],
           "logit_check": CHECK_LOGITS, "n_images": {str(k): len(v) for k, v in IDS.items()}, "n_masks": N_MASKS,
           "gpu_seconds": round(sum(SECONDS.values())), "wall_seconds": round(time.time() - T0)}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
print("files:", sorted(p.name for p in OUT.iterdir()))
