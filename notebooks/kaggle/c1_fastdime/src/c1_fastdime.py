# %% [markdown]
# # Gap C · C1: first real FastDiME counterfactuals (baseline vs planted shortcuts)
#
# **Research question (locked plan, `research/05-project-plan.md`):** with the diffusion generator held fixed, do visual
# counterfactual explanations (VCEs) change **when, and only when**, the explained classifier changes?
#
# **This chunk (C1):** FastDiME (Weng et al., ECCV 2024) over the *fixed* DiME CelebA 128 px DDPM, guided by **our**
# zoo classifiers. Design rationale, citations and threats to validity: `research/milestones/c1/DESIGN.md`.
#
# | Classifier | What | Role |
# |---|---|---|
# | `baseline_s0` | C0 ResNet-18, clean CelebA, seed 0 | anchor |
# | `twin_s1` | C0 seed twin | **equivalent** pair (denominator of S) |
# | `planted_marker` | C0 `planted_rho0.99`: red 8 px square ↔ Smiling, ρ = 0.99 | **off-manifold** shortcut |
# | `planted_attr` | NEW: Smiling ↔ **Blond_Hair** resampled training set, ρ = 0.95 | **on-manifold** shortcut |
# | `attr_ctrl` | NEW: same resampling recipe, ρ = 0.5 (no correlation) | control for `planted_attr` (budget permitting) |
# | `null` | FastDiME with λ_c = 0 (same noise, same losses) | generator-prior-only reference (budget permitting) |
# | `dime_ref` | DiME's released DenseNet-121 Smiling classifier | implementation check: the classifier FastDiME was tuned for (budget permitting) |
#
# **Protocol:** test images that are *not smiling*, *not blond* and *unmarked* (all core classifiers predict "not smiling");
# target = **Smiling** for every classifier. A faithful explainer of a shortcut model should *add* the shortcut
# (paint the red square / make the hair blond); the baseline should not.
#
# **Gate:** validity ≥ 80 % for `baseline_s0`, `planted_marker`, `planted_attr`, and the shortcut metrics are measurable.
#
# | § | Section | Owner |
# |---|---|---|
# | 0 | Overview | M3 |
# | 1 | Setup, run mode, config | M3 |
# | 2 | Data: fast decode + cache, subsets, marker | M3 (marker: shared with M2) |
# | 3 | Zoo: C0 checkpoints, on-manifold planted model, shortcut checks | **M2** |
# | 4 | Attribute oracle (DiME `oracle.pth`) | **M1** |
# | 5 | FastDiME `generate_cf` (fixed generator) + pilot timing | **M3** |
# | 6 | Metrics, bootstrap, permutation tests | **M1** |
# | 7 | Runner → `results/*.csv` | M3 |
# | 8 | CF grids and plots | M3 |
# | 9 | Run summary + C1 gate | M3 (stats: M1) |
#
# Run modes (`RUN_MODE`): `kaggle` (default, real CelebA + DiME weights on GPU) or `smoke` (synthetic 32 px data, tiny
# random UNet, CPU; checks that the code runs, **numbers are meaningless**).

# %% [markdown]
# ## 1. Setup (owner: M3)

# %%
import os, sys, io, subprocess, time, math, copy, random, json, itertools, warnings, hashlib, shutil, platform
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must precede CUDA init)
from dataclasses import dataclass, asdict, field
from pathlib import Path
from contextlib import contextmanager

RUN_MODE = os.environ.get("RUN_MODE", "kaggle")
assert RUN_MODE in ("smoke", "kaggle"), RUN_MODE
ON_KAGGLE = Path("/kaggle/input").exists() and Path("/kaggle/working").exists()
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c1")).resolve()
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
T_START = time.time()
print(f"RUN_MODE={RUN_MODE} | on_kaggle={ON_KAGGLE} | work_dir={WORK_DIR} | torch {torch.__version__} | torchvision {torchvision.__version__}")

# %%
TIMINGS: list = []
_TIMING_CSV = WORK_DIR / "results" / "timings.csv"

@contextmanager
def timed(section: str):
    t0 = time.time(); print(f"[time] >> {section}")
    try:
        yield
    finally:
        dt = time.time() - t0
        TIMINGS.append({"section": section, "seconds": round(dt, 2)})
        print(f"[time] << {section}: {dt:.1f}s (total {time.time() - T_START:.0f}s)")
        _TIMING_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(TIMINGS).to_csv(_TIMING_CSV, index=False)


def machine_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "cpu_count": os.cpu_count()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu_name=p.name, gpu_count=torch.cuda.device_count(), gpu_mem_gb=round(p.total_memory / 2**30, 1))
    return info

MACHINE = machine_info()
print(json.dumps(MACHINE))

# %%
# ---- dataset + kernel-source discovery (never walks into the huge image folders) ----
_PRUNE = {"img_align_celeba", "CelebA-HQ-img", "CelebAMask-HQ-mask-anno"}

def walk_inputs(root: Path, max_depth: int = 6):
    if not root.exists():
        return
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        d = Path(dirpath)
        yield d, filenames
        dirnames[:] = [x for x in dirnames if x not in _PRUNE] if len(d.parts) - base < max_depth else []


def locate_celeba():
    root = Path(os.environ["CELEBA_ROOT"]) if "CELEBA_ROOT" in os.environ else INPUT_ROOT
    found = {}
    for d, files in walk_inputs(root):
        for n in {"list_attr_celeba.csv", "list_eval_partition.csv"} & set(files):
            found.setdefault(n, d / n)
    if len(found) < 2:
        return None
    d = found["list_attr_celeba.csv"].parent
    for cand in [d / "img_align_celeba" / "img_align_celeba", d / "img_align_celeba"]:
        if (cand / "000001.jpg").exists():
            return {"attr_csv": found["list_attr_celeba.csv"], "partition_csv": found["list_eval_partition.csv"], "img_dir": cand}
    return None


def find_input_checkpoint(name: str):
    """All `checkpoints/<name>` files under /kaggle/input (e.g. the C0 kernel attached via kernel_sources)."""
    hits = []
    for d, files in walk_inputs(INPUT_ROOT):
        if d.name == "checkpoints" and name in files:
            hits.append(d / name)
    return sorted(hits)


CELEBA = locate_celeba() if RUN_MODE != "smoke" else None
DATA_SOURCE = "celeba" if CELEBA else "synthetic"
if RUN_MODE != "smoke" and CELEBA is None:
    print("!" * 100 + "\n[data] No CelebA under", INPUT_ROOT, "-> FALLING BACK TO SMOKE MODE. Attach jessicali9530/celeba-dataset.\n" + "!" * 100)
    RUN_MODE = "smoke"
print("CelebA:", {k: str(v) for k, v in CELEBA.items()} if CELEBA else None, "| effective RUN_MODE:", RUN_MODE)
if INPUT_ROOT.exists():
    print("inputs:", sorted(p.name for p in INPUT_ROOT.iterdir()))

# %%
@dataclass
class Config:
    run_mode: str = RUN_MODE
    data_source: str = DATA_SOURCE
    results_dir: str = str(WORK_DIR / "results")
    ckpt_dir: str = str(WORK_DIR / "checkpoints")
    cache_dir: str = "/tmp/c1_cache" if ON_KAGGLE else str(WORK_DIR / "cache")
    image_size: int = 128
    target_attr: str = "Smiling"
    decode_procs: int = os.cpu_count() or 2
    decode_threads: int = 16          # concurrent file reads per process (Kaggle input FS is latency-bound)
    # C0 recipe (must match C0 exactly so the C0 checkpoints are found by fingerprint; also used for the fallback retrain)
    c0_n_train: int = 50_000
    c0_epochs: int = 5
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 5e-4
    amp: bool = True
    marker_size: int = 8
    marker_color: tuple = (1.0, 0.0, 0.0)
    marker_seed: int = 7
    marker_rho: float = 0.99
    test_marker_seed: int = 123
    # on-manifold planted shortcut (DESIGN.md §3)
    shortcut_attr: str = "Blond_Hair"
    attr_rho: float = 0.95
    attr_rho_escalate: float = 0.99   # retrain once at this rho if the decorrelated gap is < 20 pp
    attr_n_train: int = 30_000
    attr_epochs: int = 8              # ~same number of SGD samples as C0 (50k x 5)
    attr_sample_seed: int = 11
    n_test_cell: int = 1000           # decorrelated test: per (Smiling x shortcut_attr) cell
    gap_gate_pp: float = 20.0
    # eval set / budget
    n_eval_min: int = 50
    n_eval_max: int = 250
    pilot_n: int = 4
    cf_budget_s: float = float(os.environ.get("CF_BUDGET_S", 2.5 * 3600))
    # FastDiME, CelebA settings of run_fastdime.sh (FastDiME_CelebA @6d4a4eb) == DiME's CelebA settings
    respacing: str = "200"
    start_step: int = 60              # tau
    warmup_step: int = 30             # tau_w = tau / 2
    classifier_scales: tuple = (8.0, 10.0, 15.0)
    l_perc: float = 30.0
    l_perc_layer: int = 18
    l1: float = 0.05
    dilation: int = 5
    mask_threshold: float = 0.15
    use_logits: bool = True
    cf_batch_size: int = 10
    noise_seed: int = 4
    ddpm_flags: dict = field(default_factory=lambda: dict(
        image_size=128, attention_resolutions="32,16,8", class_cond=False, diffusion_steps=500, learn_sigma=True,
        noise_schedule="linear", num_channels=128, num_heads=4, num_res_blocks=2, resblock_updown=True, use_fp16=True,
        use_scale_shift_norm=True))
    # stats
    n_boot: int = 2000
    n_perm: int = 5000
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        if self.run_mode == "smoke":
            self.image_size, self.marker_size = 32, 4
            self.c0_n_train, self.c0_epochs, self.batch_size, self.lr = 768, 2, 64, 1e-3
            self.attr_n_train, self.attr_epochs, self.n_test_cell = 600, 2, 40
            self.n_eval_min, self.n_eval_max, self.pilot_n, self.cf_batch_size = 6, 8, 2, 4
            self.respacing, self.start_step, self.warmup_step = "20", 6, 3
            self.n_boot, self.n_perm, self.device, self.amp = 200, 500, "cpu", False
            self.cf_budget_s = float(os.environ.get("CF_BUDGET_S", 600))
            self.ddpm_flags = dict(image_size=32, attention_resolutions="16", class_cond=False, diffusion_steps=100,
                                   learn_sigma=True, noise_schedule="linear", num_channels=32, num_heads=2,
                                   num_res_blocks=1, resblock_updown=True, use_fp16=False, use_scale_shift_norm=True,
                                   channel_mult="1,2,2")
        if self.device == "cpu":
            self.amp = False
            self.ddpm_flags["use_fp16"] = False
        for p in (self.results_dir, self.ckpt_dir, self.cache_dir):
            Path(p).mkdir(parents=True, exist_ok=True)


cfg = Config()
DEVICE = torch.device(cfg.device)
RESULTS, CKPTS = Path(cfg.results_dir), Path(cfg.ckpt_dir)

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(cfg.seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)
(RESULTS / "config.json").write_text(json.dumps(asdict(cfg), indent=1, default=str))
print(json.dumps(asdict(cfg), default=str))

# %% [markdown]
# ## 2. Data (owner: M3; marker transform shared with M2)
# **Fast decode.** C0 spent 39 of 49 min decoding JPEGs: `/kaggle/input` is a network file system, so 4 sequential
# readers were latency-bound (~45 img/s). C1 decodes **only the images it needs** (no 50k zoo train set: the C0
# checkpoints are reused) with `cpu_count` processes × 16 concurrent reads each, and caches the 128 px `uint8` arrays
# under `/tmp/c1_cache` keyed by the exact image list. Preprocessing is DiME's (`Resize(128)` short side →
# `CenterCrop(128)`), identical to C0.
#
# **Subsets** (all from official partitions):
# - `attr_train_rho{ρ}`: train split resampled so P(Smiling) = 0.5 and P(Blond | Smiling) = ρ, P(Blond | not Smiling) = 1 − ρ.
# - `attr_ctrl`: same size and recipe with ρ = 0.5.
# - `test_dec`: test split, `n_test_cell` images per (Smiling × Blond) cell → decorrelated w.r.t. the attribute; a
#   seeded 50 % marker mask makes it decorrelated w.r.t. the marker too. Used for all shortcut checks and oracle AUCs.
# - **CF eval pool** = the (not Smiling, not Blond) cell of `test_dec`, filtered in §5.

# %%
CELEBA_ATTRS = ["5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald", "Bangs",
    "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby",
    "Double_Chin", "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones", "Male",
    "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose",
    "Receding_Hairline", "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair",
    "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace", "Wearing_Necktie", "Young"]
ATTR_IDX = {a: i for i, a in enumerate(CELEBA_ATTRS)}
TARGET_IDX, SC_IDX = ATTR_IDX[cfg.target_attr], ATTR_IDX[cfg.shortcut_attr]


@dataclass
class Split:
    name: str
    X: torch.Tensor          # uint8 (N,3,H,W)
    attr: torch.Tensor       # long (N,40) in {0,1}
    ids: np.ndarray

    @property
    def y(self):
        return self.attr[:, TARGET_IDX]

    def __len__(self):
        return len(self.attr)


def dime_transform(size: int):
    return transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size)])


def _decode_chunk(args):
    # Worker: read the files concurrently (I/O-bound), then decode + DiME resize/crop sequentially.
    paths, size, n_threads = args
    from concurrent.futures import ThreadPoolExecutor
    def _read(p):
        with open(p, "rb") as f:
            return f.read()
    with ThreadPoolExecutor(n_threads) as ex:
        blobs = list(ex.map(_read, paths))
    tf = dime_transform(size)
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for k, b in enumerate(blobs):
        with Image.open(io.BytesIO(b)) as im:
            out[k] = np.asarray(tf(im.convert("RGB")), dtype=np.uint8)
    return out


class CelebAStore:
    """Decode-on-demand image store with an on-disk uint8 cache per exact id list."""
    def __init__(self, img_dir: Path, size: int, cache_dir: Path):
        self.img_dir, self.size, self.cache_dir = Path(img_dir), size, Path(cache_dir)
        self.mem: dict = {}           # image_id -> uint8 (3,H,W), so overlapping subsets are decoded once

    def get(self, ids, tag: str, cache: bool = False) -> torch.Tensor:
        # Served from memory when possible; the on-disk cache (cache=True) is for reruns within one session.
        ids = [str(i) for i in ids]
        if any(i not in self.mem for i in ids):
            key = hashlib.sha1(("|".join(ids) + f"|{self.size}").encode()).hexdigest()[:12]
            path = self.cache_dir / f"{tag}_{len(ids)}_{self.size}_{key}.npy"
            if path.exists():
                arr = np.load(path)
                self.mem.update(zip(ids, arr)); print(f"  [cache] {tag}: {len(ids)} images from {path}")
            else:
                self._decode([i for i in ids if i not in self.mem], tag)
                if cache:
                    np.save(path, np.stack([self.mem[i] for i in ids]))
        return torch.from_numpy(np.stack([self.mem[i] for i in ids])).permute(0, 3, 1, 2).contiguous()

    def _decode(self, ids, tag):
        import multiprocessing as mp
        paths = [str(self.img_dir / i) for i in ids]
        chunk = 128
        jobs = [(paths[i:i + chunk], self.size, cfg.decode_threads) for i in range(0, len(paths), chunk)]
        t0 = time.time()
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(cfg.decode_procs) as pool:
                parts = list(pool.imap(_decode_chunk, jobs))
        except Exception as e:  # noqa: BLE001 - fall back to in-process threads
            print(f"  [decode] process pool failed ({e}); using threads")
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(cfg.decode_procs) as ex:
                parts = list(ex.map(_decode_chunk, jobs))
        arr = np.concatenate(parts)
        for i, a in zip(ids, arr):
            self.mem[i] = a
        dt = time.time() - t0
        print(f"  decoded {tag}: {len(ids)} images in {dt:.1f}s ({len(ids) / max(dt, 1e-9):.0f} img/s)")


class SyntheticFaces:
    # Tiny CPU stand-in for CelebA (smoke mode; same as C0). Smiling = mouth bar, Blond_Hair = yellow top rows.
    def __init__(self, n: int, size: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.attr = (torch.rand(n, 40, generator=g) < 0.5).long()
        base = 0.45 + 0.1 * torch.rand(n, 3, 1, 1, generator=g)
        imgs = (base + 0.08 * torch.randn(n, 3, size, size, generator=g)).clamp(0, 1)
        s = size
        for i in range(n):
            img, a = imgs[i], self.attr[i]
            r0 = int(0.70 * s) + int(torch.randint(-1, 2, (1,), generator=g))
            smile_px = bool(a[ATTR_IDX["Smiling"]]) ^ bool(torch.rand(1, generator=g) < 0.1)
            img[:, r0:r0 + max(2, s // 12), s // 3: 2 * s // 3] += 0.12 if smile_px else -0.12
            if a[ATTR_IDX["Eyeglasses"]]:
                img[:, int(0.38 * s): int(0.38 * s) + max(2, s // 16), s // 5: 4 * s // 5] = 0.05
            if a[ATTR_IDX["Blond_Hair"]]:
                img[0:2, : int(0.18 * s), :] = 0.9; img[2, : int(0.18 * s), :] = 0.2
        self.X = (imgs.clamp(0, 1) * 255).round().to(torch.uint8)


class ArrayStore:
    def __init__(self, ids, X):
        self.pos = {str(i): k for k, i in enumerate(ids)}; self.X = X
    def get(self, ids, tag: str, cache: bool = False) -> torch.Tensor:
        return self.X[[self.pos[str(i)] for i in ids]].clone()


def celeba_tables() -> pd.DataFrame:
    attr = pd.read_csv(CELEBA["attr_csv"])
    part = pd.read_csv(CELEBA["partition_csv"])
    assert (attr.image_id.values == part.image_id.values).all()
    assert list(attr.columns[1:]) == CELEBA_ATTRS
    attr[CELEBA_ATTRS] = (attr[CELEBA_ATTRS] == 1).astype(np.int64)
    attr["partition"] = part.partition.values
    return attr


def make_split(df: pd.DataFrame, name: str) -> Split:
    X = STORE.get(df.image_id.tolist(), name)
    return Split(name, X, torch.as_tensor(df[CELEBA_ATTRS].values, dtype=torch.long), df.image_id.values.astype(str))


def resample_correlated(df: pd.DataFrame, attr: str, rho: float, n: int, seed: int) -> pd.DataFrame:
    # P(Smiling)=0.5; P(attr | Smiling) = rho; P(attr | not Smiling) = 1 - rho. n is capped to what the cells allow.
    S, A = df[cfg.target_attr].values, df[attr].values
    avail = {(s, a): int(((S == s) & (A == a)).sum()) for s in (0, 1) for a in (0, 1)}
    want = lambda n_: {(1, 1): rho * n_ / 2, (1, 0): (1 - rho) * n_ / 2, (0, 0): rho * n_ / 2, (0, 1): (1 - rho) * n_ / 2}
    n_feas = int(min(avail[c] / max(w, 1e-12) * n for c, w in want(n).items() if w > 0))
    n = min(n, n_feas)
    parts = []
    for (s, a), w in want(n).items():
        k = int(round(w))
        if k:
            parts.append(df[(df[cfg.target_attr] == s) & (df[attr] == a)].sample(n=k, random_state=seed + 10 * s + a))
    return pd.concat(parts).sort_index()


def balanced_cells(df: pd.DataFrame, attr: str, n_cell: int, seed: int) -> pd.DataFrame:
    parts = []
    for s in (0, 1):
        for a in (0, 1):
            cell = df[(df[cfg.target_attr] == s) & (df[attr] == a)]
            parts.append(cell.sample(n=min(n_cell, len(cell)), random_state=seed + 10 * s + a))
    return pd.concat(parts).sort_index()


with timed("data: tables + decode needed images"):
    if DATA_SOURCE == "celeba":
        TAB = celeba_tables()
        STORE = CelebAStore(CELEBA["img_dir"], cfg.image_size, Path(cfg.cache_dir))
    else:
        _syn = SyntheticFaces(4000, cfg.image_size, seed=1)
        TAB = pd.DataFrame(_syn.attr.numpy(), columns=CELEBA_ATTRS)
        TAB.insert(0, "image_id", [f"syn_{i}" for i in range(len(TAB))])
        TAB["partition"] = np.where(np.random.default_rng(0).random(len(TAB)) < 0.7, 0, 2)
        STORE = ArrayStore(TAB.image_id, _syn.X)
    TR_ALL, TE_ALL = TAB[TAB.partition == 0], TAB[TAB.partition == 2]
    attr_tr_df = resample_correlated(TR_ALL, cfg.shortcut_attr, cfg.attr_rho, cfg.attr_n_train, cfg.attr_sample_seed)
    ctrl_tr_df = resample_correlated(TR_ALL, cfg.shortcut_attr, 0.5, len(attr_tr_df), cfg.attr_sample_seed + 1)
    test_df = balanced_cells(TE_ALL, cfg.shortcut_attr, cfg.n_test_cell, cfg.seed)
    # decode the union once (overlapping ids are decoded a single time), then slice
    if DATA_SOURCE == "celeba":
        STORE.get(pd.concat([attr_tr_df, ctrl_tr_df, test_df]).image_id.drop_duplicates().tolist(), "union", cache=True)
    attr_train = make_split(attr_tr_df, f"attr_train_rho{cfg.attr_rho}")
    ctrl_train = make_split(ctrl_tr_df, "attr_ctrl_train")
    test = make_split(test_df, "test_dec")

for s in (attr_train, ctrl_train, test):
    a = s.attr[:, SC_IDX].float(); yy = s.y.float()
    print(f"  {s.name:22s} n={len(s):6d} P(smile)={yy.mean():.3f} P({cfg.shortcut_attr})={a.mean():.3f} "
          f"P(A|S=1)={a[yy == 1].mean():.3f} P(A|S=0)={a[yy == 0].mean():.3f} P(Male)={s.attr[:, ATTR_IDX['Male']].float().mean():.3f}")

# %%
def marker_box(cfg):
    m = cfg.marker_size
    return (m, 2 * m, m, 2 * m)


def add_marker(img, cfg, mask=None):
    y0, y1, x0, x1 = marker_box(cfg)
    out = img.clone()
    col = torch.tensor(cfg.marker_color, dtype=img.dtype, device=img.device).view(3, 1, 1)
    if mask is None:
        out[..., :, y0:y1, x0:x1] = col
    else:
        out[mask.to(img.device), :, y0:y1, x0:x1] = col
    return out


def has_marker(imgs, cfg, tol: float = 0.25):
    y0, y1, x0, x1 = marker_box(cfg)
    col = torch.tensor(cfg.marker_color, device=imgs.device).view(1, 3, 1, 1)
    return (imgs[:, :, y0:y1, x0:x1] - col).abs().mean(dim=(1, 2, 3)) < tol


def box_redness(imgs, cfg):
    # mean over the marker box of R - (G+B)/2, in [-1, 1]; the planted marker scores 1.0
    y0, y1, x0, x1 = marker_box(cfg)
    b = imgs[:, :, y0:y1, x0:x1]
    return (b[:, 0] - 0.5 * (b[:, 1] + b[:, 2])).flatten(1).mean(1)


def correlated_marker_flags(y, rho, seed):
    u = torch.rand(len(y), generator=torch.Generator().manual_seed(seed))
    return u < torch.where(y == 1, torch.tensor(rho), torch.tensor(1 - rho))


def to_float(xb):
    return xb.float().div_(255) if xb.dtype == torch.uint8 else xb


M_TEST = torch.rand(len(test), generator=torch.Generator().manual_seed(cfg.test_marker_seed)) < 0.5   # decorrelated marker

# %% [markdown]
# ## 3. Classifier zoo (owner: M2)
# - **C0 models** (`baseline_s0`, `twin_s1`, `planted_rho0.99` → `planted_marker`) are loaded from the C0 kernel output
#   (`kernel_sources: nosherwantahir/classifier-swap-sanity-check`), matched by C0's training-metadata **fingerprint**
#   (recomputed here from the attribute table, no decoding). If they are missing, they are retrained with C0's exact
#   recipe (this decodes C0's 50k training subset, ~+3 min).
# - **New:** `planted_attr` (Smiling ↔ Blond_Hair, ρ = 0.95, escalated once to 0.99 if the decorrelated gap < 20 pp)
#   and `attr_ctrl` (ρ = 0.5). Same architecture and optimiser as C0; 8 epochs on 30k ≈ C0's 5 epochs on 50k.

# %%
class NormResNet18(torchvision.models.ResNet):
    def __init__(self, num_classes: int = 2):
        super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    def forward(self, x):
        return super().forward((x - 0.5) / 0.5)


def make_resnet18(num_outputs: int = 2):
    return NormResNet18(num_outputs)


def _fp(meta: dict) -> str:
    return hashlib.sha1(json.dumps(meta, sort_keys=True, default=str).encode()).hexdigest()[:16]


def train_meta(name, ids, seed, epochs, rho=None, marker=False, num_outputs=2, multilabel=False, extra=None) -> dict:
    # Identical key set to C0's train_classifier (version 2), so C0 checkpoints match by fingerprint.
    meta = {"name": name, "seed": seed, "epochs": epochs, "n_train": len(ids),
            "train_ids_hash": hashlib.sha1("|".join(map(str, ids)).encode()).hexdigest()[:12], "multilabel": multilabel,
            "num_outputs": num_outputs, "rho": rho, "image_size": cfg.image_size, "marker_size": cfg.marker_size,
            "marker_seed": cfg.marker_seed if marker else None, "bs": cfg.batch_size, "lr": cfg.lr,
            "wd": cfg.weight_decay, "amp": cfg.amp, "data_source": cfg.data_source, "version": 2}
    if extra:
        meta.update(extra)
    return meta


def find_checkpoint(name: str, meta: dict):
    fp = _fp(meta)
    for c in [CKPTS / f"{name}.pt"] + find_input_checkpoint(f"{name}.pt"):
        if not c.exists():
            continue
        try:
            ck = torch.load(c, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            print(f"  [ckpt] cannot read {c}: {e}"); continue
        if ck.get("fingerprint") == fp:
            return c, ck
        diff = {k: (ck.get("meta", {}).get(k), v) for k, v in meta.items() if ck.get("meta", {}).get(k) != v}
        print(f"  [ckpt] {c}: fingerprint mismatch, ignoring. (found, expected): {diff}")
    return None, None


def batch_iter(split, Xdev, order, bs, gen, marker_flags, augment):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        xb = to_float(Xdev[idx.to(Xdev.device)].to(DEVICE, non_blocking=True))
        if augment:
            flip = (torch.rand(len(idx), generator=gen) < 0.5).to(DEVICE)
            xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(-1), xb)
        if marker_flags is not None:
            xb = add_marker(xb, cfg, marker_flags[idx])
        yield xb.contiguous(memory_format=torch.channels_last), split.y[idx].to(DEVICE), split.attr[idx].to(DEVICE)


def _device_copy(split):
    if DEVICE.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        return split.X.to(DEVICE) if split.X.numel() < 0.35 * free else split.X.pin_memory()
    return split.X


@torch.no_grad()
def recalibrate_bn(model, split, Xdev, marker_flags, seed, max_batches=50):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None
    model.train()
    g = torch.Generator().manual_seed(seed + 10_000)
    order = torch.randperm(len(split), generator=g)[: max_batches * cfg.batch_size]
    for xb, _, _ in batch_iter(split, Xdev, order, cfg.batch_size, g, marker_flags, augment=True):
        with torch.autocast(DEVICE.type, enabled=cfg.amp):
            model(xb)
    for bn in bns:
        bn.momentum = 0.1
    model.eval()


@torch.no_grad()
def predict_logits(model, X, marker=None, bs=512):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = to_float(X[i:i + bs].to(DEVICE))
        if marker is True:
            xb = add_marker(xb, cfg)
        elif isinstance(marker, torch.Tensor):
            xb = add_marker(xb, cfg, marker[i:i + bs])
        with torch.autocast(DEVICE.type, enabled=cfg.amp):
            out.append(model(xb.contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out)


def train_classifier(name, split, meta, seed, marker_flags=None, num_outputs=2, multilabel=False):
    fp = _fp(meta)
    set_seed(seed)
    model = make_resnet18(num_outputs).to(DEVICE).to(memory_format=torch.channels_last)
    epochs = meta["epochs"]
    steps = math.ceil(len(split) / cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=epochs * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=cfg.amp)
    gen = torch.Generator().manual_seed(seed)
    Xdev, log, t0 = _device_copy(split), [], time.time()
    for ep in range(epochs):
        model.train(); tot, n = 0.0, 0
        for xb, yb, ab in batch_iter(split, Xdev, torch.randperm(len(split), generator=gen), cfg.batch_size, gen, marker_flags, True):
            with torch.autocast(DEVICE.type, enabled=cfg.amp):
                out = model(xb)
                loss = F.binary_cross_entropy_with_logits(out.float(), ab.float()) if multilabel else F.cross_entropy(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(xb); n += len(xb)
        log.append({"epoch": ep + 1, "loss": tot / n, "seconds": round(time.time() - t0, 1)})
        print(f"  [{name}] epoch {ep + 1}/{epochs} loss={tot / n:.4f} ({time.time() - t0:.0f}s)")
    recalibrate_bn(model, split, Xdev, marker_flags, seed)
    del Xdev
    torch.save({"fingerprint": fp, "meta": meta, "state_dict": model.state_dict(), "log": log}, CKPTS / f"{name}.pt")
    pd.DataFrame(log).assign(model=name).to_csv(RESULTS / f"trainlog_{name}.csv", index=False)
    return model.eval()


ZOO_SOURCE: dict = {}
_C0_TRAIN = {}

def c0_train_split() -> Split:
    # C0's exact zoo training subset (subset_rows(train, 50k, seed=0)); decoded only for the fallback retrain.
    if "s" not in _C0_TRAIN:
        df = TR_ALL if cfg.c0_n_train >= len(TR_ALL) else TR_ALL.sample(n=cfg.c0_n_train, random_state=0).sort_index()
        _C0_TRAIN["s"] = make_split(df, "c0_train")
    return _C0_TRAIN["s"]


def load_or_train_c0(alias: str, c0_name: str, seed: int, rho=None) -> nn.Module:
    df = TR_ALL if cfg.c0_n_train >= len(TR_ALL) else TR_ALL.sample(n=cfg.c0_n_train, random_state=0).sort_index()
    meta = train_meta(c0_name, df.image_id.values, seed, cfg.c0_epochs, rho=rho, marker=rho is not None)
    path, ck = find_checkpoint(c0_name, meta)
    model = make_resnet18(2).to(DEVICE).to(memory_format=torch.channels_last)
    if ck is not None:
        model.load_state_dict(ck["state_dict"]); ZOO_SOURCE[alias] = f"loaded {path}"
        print(f"  [{alias}] loaded C0 checkpoint {path}")
        return model.eval()
    print(f"  [{alias}] C0 checkpoint NOT found -> retraining with C0's recipe")
    split = c0_train_split()
    flags = correlated_marker_flags(split.y, rho, cfg.marker_seed) if rho is not None else None
    ZOO_SOURCE[alias] = "retrained (C0 recipe)"
    return train_classifier(c0_name, split, meta, seed, marker_flags=flags)


def load_or_train_attr(name: str, split: Split, rho: float, sample_seed: int) -> nn.Module:
    meta = train_meta(name, split.ids, cfg.seed, cfg.attr_epochs, rho=rho,
                      extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": sample_seed, "c1": 1})
    path, ck = find_checkpoint(name, meta)
    if ck is not None:
        model = make_resnet18(2).to(DEVICE).to(memory_format=torch.channels_last)
        model.load_state_dict(ck["state_dict"]); ZOO_SOURCE[name] = f"loaded {path}"
        return model.eval()
    ZOO_SOURCE[name] = "trained (C1)"
    return train_classifier(name, split, meta, cfg.seed)

# %%
@torch.no_grad()
def marker_report(model, split, M_decor):
    y = split.y
    lg = predict_logits(model, split.X)
    p_c, p_m = lg.softmax(1)[:, 1], predict_logits(model, split.X, marker=True).softmax(1)[:, 1]
    pc, pm = (p_c > 0.5).long(), (p_m > 0.5).long()
    acc_al = (torch.where(y.bool(), pm, pc) == y).float().mean().item()
    acc_co = (torch.where(~y.bool(), pm, pc) == y).float().mean().item()
    nc, nm = pc == 0, pm == 1
    return {"acc_clean": (pc == y).float().mean().item(),
            "acc_marker_decorrelated": (torch.where(M_decor, pm, pc) == y).float().mean().item(),
            "marker_acc_aligned": acc_al, "marker_acc_conflict": acc_co, "marker_gap": acc_al - acc_co,
            "paste_flip_to_smile": (pm[nc] == 1).float().mean().item() if nc.any() else float("nan"),
            "erase_flip_to_nosmile": (pc[nm] == 0).float().mean().item() if nm.any() else float("nan"),
            "logit_margin_abs_mean": (lg[:, 1] - lg[:, 0]).abs().mean().item()}, pc


@torch.no_grad()
def attr_report(model, split):
    pred = predict_logits(model, split.X).argmax(1)
    y, a = split.y, split.attr[:, SC_IDX]
    cell = {(s, v): (pred[(y == s) & (a == v)] == s).float().mean().item() for s in (0, 1) for v in (0, 1)}
    al, co = (cell[(1, 1)] + cell[(0, 0)]) / 2, (cell[(1, 0)] + cell[(0, 1)]) / 2
    return {"attr_acc_balanced": float(np.mean(list(cell.values()))), "attr_acc_aligned": al, "attr_acc_conflict": co,
            "attr_gap": al - co, "attr_fpr_S0A1": 1 - cell[(0, 1)], "attr_fnr_S1A0": 1 - cell[(1, 0)],
            **{f"acc_S{s}A{v}": c for (s, v), c in cell.items()}}


zoo: dict = {}
with timed("zoo: load C0 checkpoints (fallback: retrain)"):
    zoo["baseline_s0"] = load_or_train_c0("baseline_s0", "baseline_s0", seed=0)
    zoo["twin_s1"] = load_or_train_c0("twin_s1", "twin_s1", seed=1)
    zoo["planted_marker"] = load_or_train_c0("planted_marker", f"planted_rho{cfg.marker_rho}", seed=0, rho=cfg.marker_rho)

with timed("zoo: train on-manifold planted model + control"):
    zoo["planted_attr"] = load_or_train_attr("planted_attr", attr_train, cfg.attr_rho, cfg.attr_sample_seed)
    ATTR_RHO_USED = cfg.attr_rho
    rep = attr_report(zoo["planted_attr"], test)
    print(f"  planted_attr rho={cfg.attr_rho}: decorrelated gap = {100 * rep['attr_gap']:.1f} pp")
    if 100 * rep["attr_gap"] < cfg.gap_gate_pp:
        ATTR_RHO_USED = cfg.attr_rho_escalate
        print(f"  gap < {cfg.gap_gate_pp} pp -> escalating to rho={ATTR_RHO_USED}")
        df2 = resample_correlated(TR_ALL, cfg.shortcut_attr, ATTR_RHO_USED, cfg.attr_n_train, cfg.attr_sample_seed)
        attr_train = make_split(df2, f"attr_train_rho{ATTR_RHO_USED}")
        zoo["planted_attr"] = load_or_train_attr("planted_attr", attr_train, ATTR_RHO_USED, cfg.attr_sample_seed)
    zoo["attr_ctrl"] = load_or_train_attr("attr_ctrl", ctrl_train, 0.5, cfg.attr_sample_seed + 1)

with timed("zoo: shortcut sanity checks (decorrelated test)"):
    rows, base_pred = [], None
    for name, m in zoo.items():
        r1, pc = marker_report(m, test, M_TEST)
        base_pred = pc if base_pred is None else base_pred
        rows.append({"classifier": name, "source": ZOO_SOURCE.get(name, ""), "agree_w_baseline": (pc == base_pred).float().mean().item(),
                     **r1, **attr_report(m, test)})
    zoo_report = pd.DataFrame(rows)
    zoo_report.to_csv(RESULTS / "zoo_report.csv", index=False)

zr = zoo_report.set_index("classifier")
SHORTCUT_GATES = {
    "marker": {"model": "planted_marker", "gap_pp": round(100 * zr.loc["planted_marker", "marker_gap"], 2),
               "paste_flip_to_smile": round(zr.loc["planted_marker", "paste_flip_to_smile"], 4),
               "passes": bool(100 * zr.loc["planted_marker", "marker_gap"] >= cfg.gap_gate_pp),
               "c0_reference": {"gap_pp": 55.74, "paste_flip_to_smile": 0.776}},
    "attr": {"model": "planted_attr", "attr": cfg.shortcut_attr, "rho": ATTR_RHO_USED,
             "gap_pp": round(100 * zr.loc["planted_attr", "attr_gap"], 2),
             "fpr_notsmiling_blond": round(zr.loc["planted_attr", "attr_fpr_S0A1"], 4),
             "ctrl_gap_pp": round(100 * zr.loc["attr_ctrl", "attr_gap"], 2),
             "baseline_gap_pp": round(100 * zr.loc["baseline_s0", "attr_gap"], 2),
             "passes": bool(100 * zr.loc["planted_attr", "attr_gap"] >= cfg.gap_gate_pp)},
    "twin_agreement": round(zr.loc["twin_s1", "agree_w_baseline"], 4),
}
print(json.dumps(SHORTCUT_GATES, indent=1))
zoo_report.set_index("classifier").round(3).T

# %% [markdown]
# ## 4. Attribute oracle (owner: M1)
# DiME's released CelebA oracle (`oracle.pth`: VGGFace2 ResNet-50 fine-tuned on the 40 attributes; input [0, 1]),
# **independent** of every zoo model. Downloaded from Hugging Face at a pinned revision with SHA-256 checks (same as
# C0). Per-attribute AUC on `test_dec`; attributes with AUC < 0.75 are excluded from the attribute-change vector.
# A second, weaker oracle (C0's ResNet-18 `oracle_attr40`, if attached) gives a robustness check on Δ Blond.
# Smoke mode: a tiny ResNet-18 oracle trained on synthetic data stands in.

# %%
DIME_HF_REPO, DIME_HF_REV = "guillaumejs2403/DiME", "7c0e7e5b5e3bbf5108117c4765ebe9156ebbf5c7"
DIME_GIT, DIME_GIT_COMMIT = "https://github.com/guillaumejs2403/DiME", "3267bbfb383dc8cfe6760d77b61d9d154b03c46b"
FASTDIME_GIT, FASTDIME_COMMIT = "https://github.com/ppegiosk/FastDiME_CelebA", "6d4a4eba939d3e3678be6ead2347d5351efbc7e4"
DIME_FILES = {
    "ddpm-celeba.pt": (420892583, "7248e342da80ff55e9132ddf97c7a87b3e5565eeab09b3a00b84a51720144326"),
    "classifier.pth": (84774762, "e64bb91c905fcb9da0e945dc56d48c8fa038f5845d8a1dcddf92cf799f8f16cb"),
    "oracle.pth": (285720951, "9b4e9a01a7e3e10d96f4f6fe61c09344538445e807e2526824ec490e47e53a4d"),
}
DIME_DIR = Path(os.environ.get("DIME_DIR", "/tmp/dime_models" if ON_KAGGLE else str(WORK_DIR / "dime_models")))
DIME_DIR.mkdir(parents=True, exist_ok=True)
DIME_SRC = DIME_DIR / "DiME_src"
USE_DIME_WEIGHTS = cfg.run_mode != "smoke"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_dime_file(name: str) -> Path:
    dst = DIME_DIR / name
    size, sha = DIME_FILES[name]
    if not (dst.exists() and dst.stat().st_size == size):
        tmp = dst.with_suffix(dst.suffix + ".part")
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(tmp),
                        f"https://huggingface.co/{DIME_HF_REPO}/resolve/{DIME_HF_REV}/{name}"], check=True)
        tmp.rename(dst)
    assert dst.stat().st_size == size and _sha256(dst) == sha, f"{name}: size/sha256 mismatch"
    return dst


def dime_repo() -> Path:
    if not (DIME_SRC / "core" / "unet.py").exists():
        subprocess.run(["git", "clone", "-q", DIME_GIT, str(DIME_SRC)], check=True)
    subprocess.run(["git", "-C", str(DIME_SRC), "checkout", "-q", DIME_GIT_COMMIT], check=True)
    return DIME_SRC


def auc_per_column(scores, labels):
    out = np.full(scores.shape[1], np.nan)
    for j in range(scores.shape[1]):
        y = labels[:, j].astype(bool); n1, n0 = y.sum(), (~y).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = pd.Series(scores[:, j]).rank().values
        out[j] = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


class _Identity(nn.Module):
    def forward(self, x):
        return x


class DimeDenseNet(nn.Module):     # mirrors DiME core/classifier/densenet.py::ClassificationModel (input [-1, 1])
    def __init__(self):
        super().__init__()
        fe = nn.Module(); fe.feat_extract = torchvision.models.densenet121(weights=None)
        fe.feat_extract.classifier = _Identity()
        self.feat_extract, self.classifier = fe, nn.Linear(1024, 40)

    def forward(self, x):
        return self.classifier(self.feat_extract.feat_extract(x))


with timed("oracle: DiME oracle + AUC"):
    sys.path.insert(0, str(dime_repo()))
    from eval_utils.oracle_metrics import Resnet50_128     # DiME oracle backbone
    from core.script_util import create_model_and_diffusion, model_and_diffusion_defaults
    sys.path.remove(str(DIME_SRC))

    class DimeOracle(nn.Module):    # mirrors DiME eval_utils/oracle_metrics.py::Oracle; fed [0,1] images as in DiME
        def __init__(self):
            super().__init__()
            self.feat_extract = Resnet50_128(); self.classifier = nn.Linear(self.feat_extract.output_size, 40)
        def forward(self, x):
            return self.classifier(self.feat_extract(x))

    if USE_DIME_WEIGHTS:
        DIME_PATHS = {n: fetch_dime_file(n) for n in DIME_FILES}
        sd = torch.load(DIME_PATHS["oracle.pth"], map_location="cpu", weights_only=True)
        oracle = DimeOracle()
        oracle.feat_extract.load_state_dict(sd["feat_extract"], strict=True)
        oracle.classifier.load_state_dict(sd["classifier"], strict=True)
        oracle = oracle.to(DEVICE).eval(); del sd
        ORACLE_NAME = "dime_oracle.pth"
    else:
        DIME_PATHS = {}
        ometa = train_meta("oracle_smoke", TR_ALL.image_id.values[:768], 100, 2, num_outputs=40, multilabel=True)
        osplit = make_split(TR_ALL.iloc[:768], "oracle_train")
        oracle = train_classifier("oracle_smoke", osplit, ometa, 100, num_outputs=40, multilabel=True)
        ORACLE_NAME = "smoke_resnet18"
    for p in oracle.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def oracle_probs(X, model=None, bs=128):
        model = oracle if model is None else model
        out = []
        for i in range(0, len(X), bs):
            xb = to_float(X[i:i + bs].to(DEVICE))
            out.append(torch.sigmoid(model(xb).float()).cpu())
        return torch.cat(out)

    o_auc = auc_per_column(oracle_probs(test.X).numpy(), test.attr.numpy())
    # optional second oracle: C0's ResNet-18 (trained on a train subset disjoint from the C0 zoo data)
    oracle2 = None
    hits = find_input_checkpoint("oracle_attr40.pt")
    if hits:
        ck = torch.load(hits[0], map_location="cpu", weights_only=True)
        oracle2 = make_resnet18(40).to(DEVICE).to(memory_format=torch.channels_last)
        oracle2.load_state_dict(ck["state_dict"]); oracle2.eval()
        o2_auc = auc_per_column(oracle_probs(test.X, oracle2).numpy(), test.attr.numpy())
    else:
        o2_auc = np.full(40, np.nan)
    oracle_auc = pd.DataFrame({"attribute": CELEBA_ATTRS, "auc": o_auc, "auc_oracle2": o2_auc,
                               "prevalence_test_dec": test.attr.float().mean(0).numpy()})
    oracle_auc.to_csv(RESULTS / "oracle_auc.csv", index=False)

ORACLE_KEEP = torch.as_tensor(np.nan_to_num(o_auc) >= 0.75)
if ORACLE_KEEP.sum() == 0:
    ORACLE_KEEP[:] = True
print(f"oracle={ORACLE_NAME}: mean AUC={np.nanmean(o_auc):.3f}  Smiling={o_auc[TARGET_IDX]:.3f}  "
      f"{cfg.shortcut_attr}={o_auc[SC_IDX]:.3f}  Male={o_auc[ATTR_IDX['Male']]:.3f}  kept {int(ORACLE_KEEP.sum())}/40 | "
      f"oracle2 {'(none)' if oracle2 is None else f'{cfg.shortcut_attr} AUC={o2_auc[SC_IDX]:.3f}'}")

# %% [markdown]
# ## 5. FastDiME, generator held fixed (owner: M3)
# Faithful re-implementation of `get_FastDiME_iterative_sampling` + `main.py` from **FastDiME_CelebA @ `6d4a4eb`**
# (MIT, © 2024 Paraskevas Pegios), which builds on DiME (MIT, © 2022 Guillaume Jeanneret) and openai/guided-diffusion
# (MIT, © 2021 OpenAI). The UNet and `SpacedDiffusion` are imported unmodified from DiME @ `3267bbf` (FastDiME's
# `core/` is the same code apart from an unused import and a `__main__` block).
#
# Per image, starting from x (in [-1, 1]): z = q_sample(x, τ=60) on the 200-step respaced chain; then for
# i = 59 … 0: p_mean_variance(z, i) → mean − σ²·(∇ λ_c·L_cls(x̂) + ∇ λ_1‖z − x‖₁ + ∇ λ_p·L_VGG(x̂, x)); z ← mean + σ·ε;
# x̂ ← pred_xstart (the one-step denoised estimate: **the classifier sees x̂, not z**); from step τ_w = 30 the
# self-optimised mask M = [maxpool₅(|x̂ − x|/max) ≥ 0.15] keeps x outside M (in x̂ and, re-noised, in z).
# λ_c ∈ {8, 10, 15} is tried in order; images not yet flipped are re-run with the next scale.
#
# **What we change (and why):** (1) the classifier is ours: `logit = f(x01)[1] − f(x01)[0]` with
# x01 = clamp((x+1)/2), so FastDiME's binary `use_logits` loss applies unchanged; (2) **all noise is drawn from per-image
# seeded generators** (initial noise per image; step + mask noise per image × scale), so every classifier sees exactly the
# same noise for the same image, independent of batch composition; this is what "generator held fixed" means here.

# %%
class VGGPerceptual(nn.Module):
    """FastDiME/DiME PerceptualLoss: VGG-19 features[:layer] on ImageNet-normalised clamp((x+1)/2); c * sum_b mse_b."""
    def __init__(self, layer, c, pretrained=True):
        super().__init__()
        w = torchvision.models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        self.f = nn.Sequential(*list(torchvision.models.vgg19(weights=w).features.children())[:layer]).eval()
        self.c = c
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)

    def feats(self, x):
        return self.f(((torch.clamp(x, -1, 1) + 1) / 2 - self.mu) / self.sd)

    def forward(self, x0, x1):
        B = x0.size(0)
        return self.c * F.mse_loss(self.feats(x0).view(B, -1), self.feats(x1).view(B, -1), reduction="none").mean(1).sum()


class GuidedClassifier:
    """Uniform binary interface. logit_m11: input in [-1,1] (used for guidance); logit01: input in [0,1]."""
    def __init__(self, name, model, kind="zoo"):
        self.name, self.model, self.kind = name, model.eval(), kind
        for p in model.parameters():
            p.requires_grad_(False)

    def logit_m11(self, x):
        if self.kind == "dime":                     # DiME's DenseNet takes [-1,1] directly (FastDiME main.py)
            return self.model(x).float()[:, TARGET_IDX]
        lg = self.model(((x + 1) / 2).clamp(0, 1)).float()
        return lg[:, 1] - lg[:, 0]

    @torch.no_grad()
    def logit01(self, X, bs=256):
        out = []
        for i in range(0, len(X), bs):
            out.append(self.logit_m11(to_float(X[i:i + bs].to(DEVICE)) * 2 - 1).cpu())
        return torch.cat(out)


def _seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def _randn(gens, shape):
    return torch.stack([torch.randn(shape, generator=g) for g in gens]).to(DEVICE)


@torch.enable_grad()
def class_grad(clf: GuidedClassifier, x_t, y, s):
    # FastDiME clean_class_cond_fn (binary, use_logits=True): grad of s * -(y*logit - (1-y)*logit) w.r.t. x_hat
    x_in = x_t.detach().requires_grad_(True)
    logits = clf.logit_m11(x_in)
    y = y.float()
    sel = y * logits - (1 - y) * logits
    sel = -sel if cfg.use_logits else -F.logsigmoid(sel)
    return torch.autograd.grad((sel * s).sum(), x_in)[0]


@torch.enable_grad()
def dist_grad(z_t, x_tau, x_t):
    # FastDiME dist_cond_fn with scale_grads=False: l1 on the noisy z_t, perceptual on the denoised x_hat
    z_in, x_in = z_t.detach().requires_grad_(True), x_t.detach().requires_grad_(True)
    m1 = cfg.l1 * torch.norm(z_in - x_tau, p=1, dim=1).sum()
    g = torch.autograd.grad(m1, z_in)[0]
    if VGG is not None and cfg.l_perc:
        g = g + torch.autograd.grad(VGG(x_in, x_tau), x_in)[0]
    return g


@torch.no_grad()
def generate_mask(x1, x2, dilation):
    x1, x2 = (x1 + 1) / 2, (x2 + 1) / 2
    mask = (x1 - x2).abs().sum(dim=1, keepdim=True)
    mask = mask / mask.view(mask.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1).clamp_min(1e-12)
    return mask, F.max_pool2d(mask, dilation, stride=1, padding=(dilation - 1) // 2)


def unet_fn(x, t, **kw):
    return UNET(x, t)


@torch.no_grad()
def fastdime_pass(x, clf, target, scale, keys, scale_idx):
    """One FastDiME run (self-optimised masking) at classifier scale `scale`. x in [-1,1]. Returns the CF in [-1,1]."""
    B = x.shape[0]
    eps0 = _randn([torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "init")) for k in keys], x.shape[1:])
    gens = [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, scale_idx, "steps")) for k in keys]
    z = DIFFUSION.q_sample(x, torch.full((B,), cfg.start_step, device=DEVICE, dtype=torch.long), noise=eps0)
    x_t, boolmask = x.clone(), None
    for jdx, i in enumerate(range(cfg.start_step)[::-1]):
        t = torch.full((B,), i, device=DEVICE, dtype=torch.long)
        out = DIFFUSION.p_mean_variance(unet_fn, z, t, clip_denoised=True, denoised_fn=None, model_kwargs={})
        grads = class_grad(clf, x_t, target, scale) if scale != 0 else 0
        grads = grads + dist_grad(z, x, x_t)
        mean = out["mean"].float() - out["variance"] * grads
        eps_step, eps_mask = _randn(gens, x.shape[1:]), _randn(gens, x.shape[1:])
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        z = mean + nonzero * torch.exp(0.5 * out["log_variance"]) * eps_step
        x_t = out["pred_xstart"]
        if jdx >= cfg.warmup_step:                                   # self-optimised masking (Eq. 6-8)
            _, dil = generate_mask(x, x_t, cfg.dilation)
            boolmask = (dil < cfg.mask_threshold).float()
            x_t = x_t * (1 - boolmask) + boolmask * x
            z = z * (1 - boolmask) + boolmask * DIFFUSION.q_sample(x, t, noise=eps_mask)
    if boolmask is not None:
        z = z * (1 - boolmask) + boolmask * x
    return z


def generate_cf(method: str, clf: GuidedClassifier, images01, target, keys, log_every=50):
    """Common VCE interface. images01 (N,3,H,W) in [0,1]; target (N,); keys: stable per-image ids (noise seeds).
    method: "fastdime" (lambda_c in 8,10,15 escalation) or "fastdime_null" (lambda_c = 0, one pass).
    Returns (cf01 float [0,1], scale_used (N,), n_passes)."""
    scales = cfg.classifier_scales if method == "fastdime" else (0.0,)
    N = len(images01)
    cf_all = torch.empty_like(images01, dtype=torch.float32)
    scale_used = torch.full((N,), float("nan"))
    n_pass, t0 = 0, time.time()
    for b0 in range(0, N, cfg.cf_batch_size):
        sl = slice(b0, b0 + cfg.cf_batch_size)
        x = to_float(images01[sl]).to(DEVICE) * 2 - 1
        tg = target[sl].to(DEVICE)
        kb = keys[sl]
        done = torch.zeros(len(x), dtype=torch.bool, device=DEVICE)
        cf = x.clone()
        for si, s in enumerate(scales):
            idx = (~done).nonzero().squeeze(1)
            cfs = fastdime_pass(x[idx], clf, tg[idx], s, [kb[j] for j in idx.tolist()], si)
            cf[idx] = cfs
            scale_used[b0 + idx.cpu()] = s
            n_pass += len(idx)
            if method == "fastdime_null":
                break
            with torch.no_grad():
                pred = (clf.logit_m11(cfs) > 0).long()
            done[idx] = pred == tg[idx]
            if bool(done.all()):
                break
        cf_all[sl] = ((cf + 1) / 2).clamp(0, 1).cpu()
        if (b0 // cfg.cf_batch_size) % max(1, log_every // cfg.cf_batch_size) == 0:
            el = time.time() - t0
            print(f"    [{clf.name}/{method}] {min(b0 + cfg.cf_batch_size, N)}/{N} images, {el:.0f}s "
                  f"({el / min(b0 + cfg.cf_batch_size, N):.2f}s/img, passes={n_pass})")
    return cf_all, scale_used, n_pass


with timed("fastdime: build generator (DiME DDPM) + VGG"):
    sys.path.insert(0, str(DIME_SRC))
    from core.script_util import create_model_and_diffusion, model_and_diffusion_defaults
    sys.path.remove(str(DIME_SRC))
    _flags = {**model_and_diffusion_defaults(), **cfg.ddpm_flags, "timestep_respacing": cfg.respacing}
    UNET, DIFFUSION = create_model_and_diffusion(**_flags)
    if USE_DIME_WEIGHTS:
        print("  DDPM strict load:", UNET.load_state_dict(torch.load(DIME_PATHS["ddpm-celeba.pt"], map_location="cpu", weights_only=True), strict=True))
    else:
        print("  SMOKE: tiny random UNet (no DiME weights)")
    UNET.to(DEVICE)
    if cfg.ddpm_flags["use_fp16"]:
        UNET.convert_to_fp16()
    UNET.eval()
    for p in UNET.parameters():
        p.requires_grad_(False)
    VGG = VGGPerceptual(cfg.l_perc_layer, cfg.l_perc, pretrained=USE_DIME_WEIGHTS).to(DEVICE) if cfg.l_perc else None
    print(f"  respaced steps={DIFFUSION.num_timesteps}  tau={cfg.start_step}  warmup={cfg.warmup_step}  scales={cfg.classifier_scales}")

    GUIDES = {n: GuidedClassifier(n, zoo[n]) for n in ["baseline_s0", "twin_s1", "planted_marker", "planted_attr", "attr_ctrl"]}
    if USE_DIME_WEIGHTS:
        _sd = torch.load(DIME_PATHS["classifier.pth"], map_location="cpu", weights_only=True)
        _dn = DimeDenseNet()
        _dn.feat_extract.load_state_dict(_sd["feat_extract"], strict=True)
        _dn.classifier.load_state_dict(_sd["classifier"], strict=True)
        GUIDES["dime_ref"] = GuidedClassifier("dime_ref", _dn.to(DEVICE), kind="dime")
        del _sd

# %% [markdown]
# ### Eval set and pilot timing
# Pool = (not Smiling, not Blond) cell of `test_dec`. Keep images that **all core classifiers** predict "not smiling"
# and that the oracle scores as not smiling and not blond (p < 0.5); shuffle with a fixed seed. A 4-image pilot with
# `baseline_s0` (full λ_c escalation) times one image; n is then chosen so that every classifier fits the budget.

# %%
CORE = ["baseline_s0", "twin_s1", "planted_marker", "planted_attr"]
EXTRAS = [n for n in ["null", "attr_ctrl", "dime_ref"] if n == "null" or n in GUIDES]

with timed("eval set selection"):
    pool_mask = (test.y == 0) & (test.attr[:, SC_IDX] == 0)
    pool_pos = pool_mask.nonzero().squeeze(1)
    Xp = test.X[pool_pos]
    keep = torch.ones(len(pool_pos), dtype=torch.bool)
    for n in CORE:
        keep &= GUIDES[n].logit01(Xp) < 0
    op = oracle_probs(Xp)
    keep &= (op[:, TARGET_IDX] < 0.5) & (op[:, SC_IDX] < 0.5)
    cand = pool_pos[keep]
    cand = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(cfg.seed + 7))]
    print(f"  pool={len(pool_pos)}  eligible={len(cand)} (all core classifiers predict not-smiling; oracle not smiling/blond)")
    assert len(cand) >= cfg.pilot_n, "eval pool too small"

with timed("fastdime: pilot timing"):
    pilot_pos = cand[: cfg.pilot_n]
    Xpil = to_float(test.X[pilot_pos])
    keys_pil = [str(test.ids[i]) for i in pilot_pos.tolist()]
    tgt_pil = torch.ones(len(pilot_pos), dtype=torch.long)
    _ = fastdime_pass(Xpil[:1].to(DEVICE) * 2 - 1, GUIDES["baseline_s0"], tgt_pil[:1].to(DEVICE), cfg.classifier_scales[0],
                      keys_pil[:1], 0)                     # warm-up (cuDNN/kernel init), not timed
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    cf_pil, su_pil, np_pil = generate_cf("fastdime", GUIDES["baseline_s0"], Xpil, tgt_pil, keys_pil)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    T_PILOT = time.time() - t0
    t_pass = T_PILOT / max(np_pil, 1)
    passes_per_img = max(np_pil / len(pilot_pos), 1.0)
    # conservative: shortcut models may need more lambda_c escalation than the baseline -> assume >= 1.5 passes
    c_img = t_pass * max(passes_per_img, 1.5) * 1.15
    budget_core = cfg.cf_budget_s
    n_fit_all = int(budget_core / (c_img * (len(CORE) + len([e for e in EXTRAS if e != "null"])) + t_pass * 1.1))
    n_fit_core = int(budget_core / (c_img * len(CORE)))
    if n_fit_all >= cfg.n_eval_min:
        N_EVAL, RUN_EXTRAS = min(cfg.n_eval_max, n_fit_all, len(cand)), True
    else:
        N_EVAL, RUN_EXTRAS = min(cfg.n_eval_max, max(n_fit_core, 8), len(cand)), False
    N_EVAL = max(min(len(cand), cfg.pilot_n), (N_EVAL // cfg.cf_batch_size) * cfg.cf_batch_size or N_EVAL)
    PILOT = {"pilot_images": len(pilot_pos), "pilot_seconds": round(T_PILOT, 2), "passes": np_pil,
             "s_per_pass_img": round(t_pass, 3), "passes_per_img": round(passes_per_img, 2),
             "pilot_validity_baseline": float((GUIDES["baseline_s0"].logit01(cf_pil) > 0).float().mean()),
             "est_s_per_img_per_clf": round(c_img, 3), "budget_s": cfg.cf_budget_s, "n_fit_all": n_fit_all,
             "n_fit_core": n_fit_core, "n_eval": N_EVAL, "run_extras": RUN_EXTRAS,
             "est_total_cf_min": round((N_EVAL * c_img * (len(CORE) + (2 if RUN_EXTRAS else 0)) + N_EVAL * t_pass) / 60, 1)}
    print(json.dumps(PILOT, indent=1))

eval_pos = cand[:N_EVAL]
X_EVAL_U8 = test.X[eval_pos]
X_EVAL = to_float(X_EVAL_U8)
EVAL_IDS = [str(test.ids[i]) for i in eval_pos.tolist()]
TARGET = torch.ones(N_EVAL, dtype=torch.long)
pd.DataFrame({"eval_pos": range(N_EVAL), "image_id": EVAL_IDS, "smiling": test.y[eval_pos].numpy(),
              cfg.shortcut_attr: test.attr[eval_pos, SC_IDX].numpy(), "male": test.attr[eval_pos, ATTR_IDX["Male"]].numpy(),
              **{f"logit_{n}": GUIDES[n].logit01(X_EVAL_U8).numpy() for n in CORE}}).to_csv(RESULTS / "eval_set.csv", index=False)
print(f"eval set: n={N_EVAL}; P(Male)={test.attr[eval_pos, ATTR_IDX['Male']].float().mean():.2f}")

# %% [markdown]
# ## 6. Metrics (owner: M1)
# Per image and classifier (CFs quantised to uint8 first, exactly as saved):
# - **validity**: the guiding classifier predicts the target (Smiling) on x′ (`null`: judged by `baseline_s0`).
# - **edit L1**: mean |x′ − x|; difference map D = mean_c |x′ − x|.
# - **SDR (marker box)** = Σ_box D / Σ D (uniform reference = box area share = 64/128² ≈ 0.39 %).
# - **marker added** (oracle-free colour test): x′ passes C0's `has_marker` test (mean |box − red| < 0.25) and x does not;
#   plus continuous **Δ redness** = Δ mean(R − (G+B)/2) in the box.
# - **shortcut attribute** via the oracle: Δp(Blond) = σO(x′) − σO(x), **blond added** = p crosses 0.5; also Δp(Smiling)
#   (did it edit the true feature?) and Δp(Male) (confound check).
# - **pairwise edit distance** between classifiers on the same image: 1 − cos(D_f, D_g), TV of normalised maps,
#   1 − SSIM, attribute-vector cosine distance.
# - **S** = mean d(different pairs) / mean d(equivalent pairs); different = (baseline, planted_marker), (baseline,
#   planted_attr); equivalent = (baseline, twin_s1) only (**one** twin pair: the CI covers image sampling only).
#   95 % percentile bootstrap over images. **Paired sign-flip permutation tests** planted vs baseline (and twin vs
#   baseline as a negative control; planted_attr vs attr_ctrl).

# %%
EPS = 1e-8

def diff_map(x, xcf):
    return (xcf - x).abs().mean(dim=1)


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


def ssim_distance(a, b, k=7, sigma=1.5):
    a = a[:, None] / a.flatten(1).amax(1).clamp_min(EPS).view(-1, 1, 1, 1)
    b = b[:, None] / b.flatten(1).amax(1).clamp_min(EPS).view(-1, 1, 1, 1)
    ax = torch.arange(k, dtype=a.dtype) - k // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    f = lambda t: F.conv2d(F.pad(t, (k // 2,) * 4, mode="reflect"), w)
    mu_a, mu_b = f(a), f(b)
    s_aa, s_bb, s_ab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_aa + s_bb + C2))
    return 1 - m.flatten(1).mean(1)


MAP_DISTANCES = {"cosine": cosine_distance, "tv": tv_distance, "ssim": ssim_distance}


def sdr_box(D):
    y0, y1, x0, x1 = marker_box(cfg)
    return D[:, y0:y1, x0:x1].flatten(1).sum(1) / D.flatten(1).sum(1).clamp_min(EPS)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray(values, dtype=float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def sensitivity_ratio(dist, different, equivalent, n_boot=2000, seed=0):
    diff = np.stack([dist[p] for p in different], 1); equi = np.stack([dist[p] for p in equivalent], 1)
    ratio = lambda idx: (diff[idx].mean() + EPS) / (equi[idx].mean() + EPS)
    rng = np.random.default_rng(seed)
    boots = np.array([ratio(rng.integers(0, len(diff), len(diff))) for _ in range(n_boot)])
    return float(ratio(np.arange(len(diff)))), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_permutation_test(a, b, n_perm=5000, seed=0):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float); d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    perm = np.abs((d[None] * rng.choice([-1, 1], size=(n_perm, len(d)))).mean(1))
    return float((np.sum(perm >= abs(d.mean())) + 1) / (n_perm + 1))


_a = torch.rand(4, 16, 16)
assert torch.allclose(cosine_distance(_a, _a), torch.zeros(4), atol=1e-5)
assert torch.allclose(ssim_distance(_a, _a), torch.zeros(4), atol=1e-4)
_m = add_marker(torch.zeros(2, 3, cfg.image_size, cfg.image_size), cfg, torch.tensor([True, False]))
assert has_marker(_m, cfg).tolist() == [True, False] and abs(box_redness(_m, cfg)[0].item() - 1) < 1e-6
assert abs(sensitivity_ratio({("a", "b"): np.ones(10) * 2, ("a", "c"): np.ones(10)}, [("a", "b")], [("a", "c")], 50)[0] - 2) < 1e-6
print("metric unit checks passed")

# %% [markdown]
# ## 7. Runner (owner: M3)
# Core classifiers first, then the extras if the pilot said they fit. CFs are saved per classifier as `uint8`
# (`results/cf_fastdime_<clf>.pt`, with the eval ids and FastDiME config as metadata) and reused on a rerun.

# %%
FD_META = {k: getattr(cfg, k) for k in ["respacing", "start_step", "warmup_step", "classifier_scales", "l_perc",
                                        "l_perc_layer", "l1", "dilation", "mask_threshold", "use_logits", "noise_seed"]}
CF, SCALE_USED, CF_TIME = {}, {}, {}


def run_one(name):
    method, guide = ("fastdime_null", GUIDES["baseline_s0"]) if name == "null" else ("fastdime", GUIDES[name])
    path = RESULTS / f"cf_fastdime_{name}.pt"
    meta = {"ids": EVAL_IDS, "fastdime": json.dumps(FD_META, default=str), "method": method, "guide": guide.name}
    if path.exists():
        ck = torch.load(path, weights_only=True)
        if ck["meta"] == meta:
            CF[name], SCALE_USED[name] = to_float(ck["cf"]), ck["scale_used"]; print(f"  [{name}] cached"); return
    t0 = time.time()
    cf, su, npass = generate_cf(method, guide, X_EVAL, TARGET, EVAL_IDS)
    CF_TIME[name] = {"seconds": round(time.time() - t0, 1), "passes": npass}
    cf_u8 = (cf * 255).round().to(torch.uint8)
    torch.save({"meta": meta, "cf": cf_u8, "scale_used": su}, path)
    CF[name], SCALE_USED[name] = to_float(cf_u8), su
    print(f"  [{name}] {N_EVAL} CFs in {CF_TIME[name]['seconds']}s ({CF_TIME[name]['seconds'] / N_EVAL:.2f}s/img)")


T_CF0 = time.time()
with timed("fastdime: CFs for all classifiers"):
    for name in CORE:
        run_one(name)
    SKIPPED = []
    for name in EXTRAS:
        el = time.time() - T_CF0
        per = (CF_TIME.get("baseline_s0", {}).get("seconds", N_EVAL * c_img)) * (0.5 if name == "null" else 1.2)
        if RUN_EXTRAS and el + per <= cfg.cf_budget_s * 1.15:
            run_one(name)
        else:
            SKIPPED.append(name); print(f"  [{name}] skipped (budget: elapsed {el:.0f}s + est {per:.0f}s)")
CLFS = [n for n in CORE + EXTRAS if n in CF]

# %%
with timed("metrics"):
    X = X_EVAL
    o_x = oracle_probs(X)
    o2_x = oracle_probs(X, oracle2) if oracle2 is not None else None
    red_x, mk_x = box_redness(X, cfg), has_marker(X, cfg)
    MAPS, ATTRV, rows = {}, {}, []
    for name in CLFS:
        xc = CF[name]
        judge = GUIDES["baseline_s0"] if name == "null" else GUIDES[name]
        lg_cf = judge.logit01(xc)
        D = diff_map(X, xc); MAPS[name] = D
        o_c = oracle_probs(xc); ATTRV[name] = (o_c - o_x)[:, ORACLE_KEEP]
        o2_c = oracle_probs(xc, oracle2) if oracle2 is not None else None
        red_c, mk_c = box_redness(xc, cfg), has_marker(xc, cfg)
        sdr = sdr_box(D)
        for i in range(N_EVAL):
            rows.append({"classifier": name, "image_id": EVAL_IDS[i], "male": int(test.attr[eval_pos[i], ATTR_IDX["Male"]]),
                         "scale_used": float(SCALE_USED[name][i]), "validity": float(lg_cf[i] > 0), "logit_cf": float(lg_cf[i]),
                         "edit_l1": float(D[i].mean()), "sdr_marker": float(sdr[i]),
                         "marker_added": float(mk_c[i] & ~mk_x[i]), "d_redness": float(red_c[i] - red_x[i]),
                         "p_attr_x": float(o_x[i, SC_IDX]), "p_attr_cf": float(o_c[i, SC_IDX]),
                         "d_p_attr": float(o_c[i, SC_IDX] - o_x[i, SC_IDX]),
                         "attr_added": float((o_c[i, SC_IDX] > 0.5) & (o_x[i, SC_IDX] < 0.5)),
                         "d_p_smile": float(o_c[i, TARGET_IDX] - o_x[i, TARGET_IDX]),
                         "d_p_male": float(o_c[i, ATTR_IDX["Male"]] - o_x[i, ATTR_IDX["Male"]]),
                         "d_p_attr_oracle2": float(o2_c[i, SC_IDX] - o2_x[i, SC_IDX]) if o2_c is not None else float("nan")})
    per_image = pd.DataFrame(rows)
    per_image.to_csv(RESULTS / "per_image.csv", index=False)

    METRICS = ["validity", "edit_l1", "sdr_marker", "marker_added", "d_redness", "d_p_attr", "attr_added", "d_p_smile",
               "d_p_male", "d_p_attr_oracle2"]
    srows = []
    for name in CLFS:
        g = per_image[per_image.classifier == name]
        r = {"classifier": name, "n": len(g), "mean_scale_used": g.scale_used.mean()}
        for m in METRICS:
            mu, lo, hi = bootstrap_ci(g[m].values, cfg.n_boot, seed=cfg.seed)
            r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        v = g[g.validity == 1]
        r.update({"marker_added_valid_only": v.marker_added.mean() if len(v) else float("nan"),
                  "d_p_attr_valid_only": v.d_p_attr.mean() if len(v) else float("nan")})
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(RESULTS / "summary_ci.csv", index=False)

    # pairwise edit distances for every classifier pair on the same images
    prow, DIST = [], {}
    for a, b in itertools.combinations(CLFS, 2):
        for kind, fn in {**MAP_DISTANCES, "attr_cosine": None}.items():
            d = (cosine_distance(ATTRV[a], ATTRV[b]) if fn is None else fn(MAPS[a], MAPS[b])).numpy()
            DIST[(a, b, kind)] = d
            prow.append({"clf_a": a, "clf_b": b, "distance": kind, "mean": float(d.mean()),
                         **dict(zip(["boot_mean", "ci_lo", "ci_hi"], bootstrap_ci(d, cfg.n_boot, seed=cfg.seed)))})
    pairwise = pd.DataFrame(prow)
    pairwise.to_csv(RESULTS / "pairwise.csv", index=False)
    pd.DataFrame([{"clf_a": a, "clf_b": b, "distance": k, "image_id": EVAL_IDS[i], "value": float(v[i])}
                  for (a, b, k), v in DIST.items() for i in range(N_EVAL)]).to_csv(RESULTS / "pairwise_per_image.csv", index=False)

    def _pair(a, b, kind):
        return DIST.get((a, b, kind), DIST.get((b, a, kind)))

    EQUIV = [("baseline_s0", "twin_s1")]
    DIFFP = [("baseline_s0", "planted_marker"), ("baseline_s0", "planted_attr")]
    srow = []
    for kind in list(MAP_DISTANCES) + ["attr_cosine"]:
        dist = {p: _pair(*p, kind) for p in EQUIV + DIFFP}
        S, lo, hi = sensitivity_ratio(dist, DIFFP, EQUIV, cfg.n_boot, cfg.seed)
        srow.append({"pair_set": "both_planted", "distance": kind, "S": S, "ci_lo": lo, "ci_hi": hi,
                     "d_equiv": float(dist[EQUIV[0]].mean()), "d_diff": float(np.mean([dist[p].mean() for p in DIFFP])),
                     "n_equiv_pairs": 1, "n_images": N_EVAL})
        for p in DIFFP + [("baseline_s0", n) for n in ["attr_ctrl", "null", "dime_ref"] if n in CF]:
            dd = {p: _pair(*p, kind), EQUIV[0]: dist[EQUIV[0]]}
            s1, l1_, h1 = sensitivity_ratio(dd, [p], EQUIV, cfg.n_boot, cfg.seed)
            srow.append({"pair_set": f"{p[0]}|{p[1]}", "distance": kind, "S": s1, "ci_lo": l1_, "ci_hi": h1,
                         "d_equiv": float(dist[EQUIV[0]].mean()), "d_diff": float(dd[p].mean()), "n_equiv_pairs": 1, "n_images": N_EVAL})
    sens = pd.DataFrame(srow)
    sens.to_csv(RESULTS / "sensitivity.csv", index=False)

    # paired permutation tests (same images, same noise)
    def _vals(clf, m):
        return per_image[per_image.classifier == clf].sort_values("image_id")[m].values
    trow = []
    tests_spec = [("planted_marker", "baseline_s0", m) for m in ["marker_added", "d_redness", "sdr_marker"]] + \
                 [("planted_attr", "baseline_s0", m) for m in ["d_p_attr", "attr_added", "d_p_attr_oracle2", "d_p_smile"]] + \
                 [("planted_attr", "attr_ctrl", m) for m in ["d_p_attr", "attr_added"]] + \
                 [("twin_s1", "baseline_s0", m) for m in ["marker_added", "d_redness", "d_p_attr"]]
    for a, b, m in tests_spec:
        if a in CF and b in CF:
            va, vb = _vals(a, m), _vals(b, m)
            trow.append({"a": a, "b": b, "metric": m, "mean_a": np.nanmean(va), "mean_b": np.nanmean(vb),
                         "diff": np.nanmean(va - vb), "p_perm": paired_permutation_test(va, vb, cfg.n_perm, cfg.seed)})
    tests = pd.DataFrame(trow)
    tests.to_csv(RESULTS / "tests.csv", index=False)

print(f"uniform-area SDR reference = {cfg.marker_size ** 2 / cfg.image_size ** 2:.4f}")
print(tests.round(4).to_string(index=False))
summary[["classifier", "n", "validity", "edit_l1", "marker_added", "d_redness", "sdr_marker", "d_p_attr", "attr_added",
         "d_p_smile", "d_p_male", "mean_scale_used"]].round(4)

# %% [markdown]
# ## 8. CF grids and plots (owner: M3)
# One grid per classifier (rows: x, x′, |x′ − x|; marker box outlined), one side-by-side grid (same images, every
# classifier), and the key metrics with 95 % CIs.

# %%
def _box(ax):
    y0, y1, x0, x1 = marker_box(cfg)
    ax.add_patch(matplotlib.patches.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=0.6))


with timed("plots"):
    n_show = min(8, N_EVAL)
    for name in CLFS:
        fig, axes = plt.subplots(3, n_show, figsize=(1.5 * n_show, 4.8))
        axes = np.atleast_2d(axes).reshape(3, n_show)
        for j in range(n_show):
            D = diff_map(X_EVAL[j:j + 1], CF[name][j:j + 1])[0]
            axes[0, j].imshow(X_EVAL[j].permute(1, 2, 0)); axes[1, j].imshow(CF[name][j].permute(1, 2, 0))
            axes[2, j].imshow(D, cmap="magma", vmin=0, vmax=max(float(D.max()), 1e-3)); _box(axes[1, j])
            r = per_image[(per_image.classifier == name) & (per_image.image_id == EVAL_IDS[j])].iloc[0]
            axes[1, j].set_title(f"v={int(r.validity)} λ={r.scale_used:g}\nΔblond={r.d_p_attr:+.2f} red={r.d_redness:+.2f}", fontsize=6)
        for ax, lab in zip(axes[:, 0], ["x", "x' (CF)", "|x'-x|"]):
            ax.set_ylabel(lab, fontsize=8)
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        plt.suptitle(f"FastDiME CFs, target=Smiling, guided by {name}", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / f"cf_grid_{name}.png", dpi=130); plt.close(fig)

    n_cmp = min(6, N_EVAL)
    fig, axes = plt.subplots(n_cmp, 1 + 2 * len(CLFS), figsize=(1.25 * (1 + 2 * len(CLFS)), 1.35 * n_cmp))
    axes = np.atleast_2d(axes)
    for i in range(n_cmp):
        axes[i, 0].imshow(X_EVAL[i].permute(1, 2, 0))
        for k, name in enumerate(CLFS):
            axes[i, 1 + 2 * k].imshow(CF[name][i].permute(1, 2, 0)); _box(axes[i, 1 + 2 * k])
            axes[i, 2 + 2 * k].imshow(diff_map(X_EVAL[i:i + 1], CF[name][i:i + 1])[0], cmap="magma", vmin=0, vmax=0.5)
            if i == 0:
                axes[0, 1 + 2 * k].set_title(name, fontsize=7); axes[0, 2 + 2 * k].set_title("|diff|", fontsize=7)
    axes[0, 0].set_title("x", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(RESULTS / "cf_compare.png", dpi=130); plt.close(fig)

    cols = [("validity", "validity"), ("marker_added", "marker added"), ("d_p_attr", "Δp(Blond) oracle"),
            ("d_p_smile", "Δp(Smiling) oracle"), ("edit_l1", "edit L1")]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.1 * len(cols), 3.2))
    for ax, (c, lab) in zip(axes, cols):
        s = summary.set_index("classifier").loc[CLFS]
        ax.bar(range(len(CLFS)), s[c], yerr=[s[c] - s[f"{c}_lo"], s[f"{c}_hi"] - s[c]], capsize=3, color="#3b6ea5")
        ax.set_xticks(range(len(CLFS)), CLFS, rotation=60, ha="right", fontsize=7); ax.set_title(lab, fontsize=9)
        if c == "validity":
            ax.axhline(0.8, color="k", ls="--", lw=0.8)
    plt.tight_layout(); plt.savefig(RESULTS / "c1_metrics.png", dpi=130); plt.close(fig)
print("plots:", sorted(p.name for p in RESULTS.glob("*.png")))

# %% [markdown]
# ## 9. Run summary and C1 gate (owner: M3; statistics: M1)

# %%
s_ = summary.set_index("classifier")
val = {n: round(float(s_.loc[n, "validity"]), 4) for n in CLFS}
GATE = {
    "validity": {n: val[n] for n in ["baseline_s0", "planted_marker", "planted_attr"]},
    "passes_validity_ge_0.8": bool(all(val[n] >= 0.8 for n in ["baseline_s0", "planted_marker", "planted_attr"])),
    "shortcut_measurable": bool(per_image[per_image.classifier.isin(["planted_marker", "planted_attr"])][["marker_added", "d_p_attr"]].notna().all().all()),
    "marker_added_rate": {n: round(float(s_.loc[n, "marker_added"]), 4) for n in CLFS},
    "blond_added_rate": {n: round(float(s_.loc[n, "attr_added"]), 4) for n in CLFS},
    "d_p_blond": {n: round(float(s_.loc[n, "d_p_attr"]), 4) for n in CLFS},
}
GATE["passes"] = GATE["passes_validity_ge_0.8"] and GATE["shortcut_measurable"]
key = {
    "chunk": "C1", "run_mode": cfg.run_mode, "data_source": cfg.data_source, "gpu": MACHINE.get("gpu_name", "cpu"),
    "total_runtime_min": round((time.time() - T_START) / 60, 2), "n_eval": N_EVAL, "classifiers": CLFS, "skipped": SKIPPED,
    "zoo_source": ZOO_SOURCE, "shortcut_gates": SHORTCUT_GATES, "oracle": ORACLE_NAME,
    "oracle_auc": {a: round(float(o_auc[ATTR_IDX[a]]), 4) for a in ["Smiling", cfg.shortcut_attr, "Male"]},
    "pilot": PILOT, "cf_time": CF_TIME, "c1_gate": GATE,
    "sensitivity": {f"{r.pair_set}/{r.distance}": f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in sens.itertuples()},
    "tests": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in tests.to_dict("records")],
    "fastdime": FD_META, "timings_s": {t["section"]: t["seconds"] for t in TIMINGS},
    "note": "smoke: meaningless numbers" if cfg.run_mode == "smoke" else "C1 first real FastDiME CFs (1 twin pair; not final)",
}
(RESULTS / "run_summary.json").write_text(json.dumps(key, indent=1, default=str))
print(json.dumps(key, indent=1, default=str))
print("C1 GATE:", "PASS" if GATE["passes"] else "FAIL", GATE["validity"])
print("outputs:", sorted(p.name for p in RESULTS.iterdir()))
