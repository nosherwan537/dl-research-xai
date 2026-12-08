# %% [markdown]
# # Gap C · C2: classifier zoo + rigorous sensitivity at 128 px (FastDiME)
#
# **Research question (locked plan, `research/05-project-plan.md`):** with the diffusion generator held fixed, do visual
# counterfactual explanations (VCEs) change **when, and only when**, the explained classifier changes?
#
# **C1 found** that FastDiME flips every classifier by adding a smile, never paints the planted marker, and barely adds the
# planted blond hair. It also found that the raw difference maps |x′ − x| are dominated by the generator's reconstruction
# (the null edit L1 is 0.029 vs about 0.031 guided), and that S rested on a single twin pair.
#
# **C2 makes the measurement rigorous** (design, citations and justification: `research/milestones/c2/DESIGN.md`):
# 1. **Classifier-attributable edit** δ_f(x) = x′_f − x′_null with **identical noise** (the null run uses the same per-image
#    noise stream as the λ_c that f ended on). Every metric is computed on δ (primary) and on the raw diff (secondary).
# 2. **Seed twins s0–s4** (C0 recipe and fingerprint): at most 10 equivalent pairs form the denominator of S.
# 3. **Renderability controls:** a pure *marker detector*, a pure *Blond_Hair classifier* (both can only flip through the
#    shortcut), and a direct reconstruction test (paste the marker, noise to τ, denoise with no guidance).
# 4. **Stronger on-manifold shortcut:** Blond ρ ∈ {0.99, 1.0} with a size-matched ρ = 0.5 control (nested subsets).
# 5. **Mask ablation** (FastDiME without the self-optimised mask) on a subset.
# 6. **Cascade randomisation and a fully random model**, plus a gradient-norm-matched random control (Binder et al. 2023).
# 7. **Statistics:** paired bootstrap over images (2,000), sign-flip permutation tests, Holm correction, and effect sizes.
#
# **C2 gate:**
# - (i) ≥ 4 seed twins with pairwise agreement ≥ 95 %, giving ≥ 6 equivalent pairs;
# - (ii) the null placebo holds by construction: a re-run of the null has δ ≈ 0, and the leave-one-twin-out S is ≈ 1;
# - (iii) the renderability controls are answered;
# - (iv) S has a bootstrap CI for every different-pair family.
#
# **Budget:** the run uses both T4s when present, with one worker thread per GPU and a priority task queue. A pilot sizes
# n, and the optional arms shrink or drop so that the kernel finishes within `KERNEL_BUDGET_S` (8 h). Every arm's CFs are
# checkpointed to `/kaggle/working/results/cf/`.
#
# | § | Section | Owner |
# |---|---|---|
# | 1 | Setup, run mode, config | M3 |
# | 2 | Data: eval set (C1's), subsets, async decode | M3 |
# | 3 | Zoo: C0/C1 checkpoints, new twins, shortcut, renderability, cascade | **M2** |
# | 4 | Attribute oracle | **M1** |
# | 5 | FastDiME (fixed generator), per-device generators | **M3** |
# | 6 | Arms, pilot, budgeted multi-GPU scheduler | M3 |
# | 7 | Metrics: raw and classifier-attributable, S, tests | **M1** |
# | 8 | Plots | M3 |
# | 9 | Run summary + C2 gate | M3 (stats: M1) |

# %% [markdown]
# ## 1. Setup (owner: M3)

# %%
import os, sys, io, gc, shutil, subprocess, time, math, copy, random, json, itertools, warnings, hashlib, platform, threading, traceback
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must precede CUDA init)
from dataclasses import dataclass, asdict, field
from pathlib import Path
from contextlib import contextmanager

RUN_MODE = os.environ.get("RUN_MODE", "kaggle")
# METRICS_ONLY=1: generate nothing; reuse every arm's CFs from an attached C2 output (results/cf/<arm>.pt) and recompute the
# metrics. Used for run1's recovery: all 48 tasks finished, then the metrics cell hit a CUDA OOM on GPU 0.
METRICS_ONLY = os.environ.get("METRICS_ONLY", "0") == "1"
assert RUN_MODE in ("smoke", "kaggle"), RUN_MODE
ON_KAGGLE = Path("/kaggle/input").exists() and Path("/kaggle/working").exists()
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c2")).resolve()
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
matplotlib.use("Agg")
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
_PRINT_LOCK = threading.Lock()


def log(*a):
    with _PRINT_LOCK:
        print(f"[{time.time() - T_START:7.0f}s]", *a, flush=True)


@contextmanager
def timed(section: str):
    t0 = time.time(); log(f"[time] >> {section}")
    try:
        yield
    finally:
        dt = time.time() - t0
        TIMINGS.append({"section": section, "seconds": round(dt, 2)})
        log(f"[time] << {section}: {dt:.1f}s")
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


def cuda_mem() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    return " ".join(f"cuda:{i} alloc={torch.cuda.memory_allocated(i) / 2**30:.2f}G res={torch.cuda.memory_reserved(i) / 2**30:.2f}G"
                    for i in range(torch.cuda.device_count()))

print(json.dumps(MACHINE))

# %%
# ---- dataset + kernel-source discovery (never walks into the huge image folders) ----
_PRUNE = {"img_align_celeba", "CelebA-HQ-img", "CelebAMask-HQ-mask-anno"}

def walk_inputs(root: Path, max_depth: int = 7):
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


def find_input_files(name: str, parent: str = None):
    """All files called `name` under /kaggle/input (kernel_sources: C0 and C1 outputs), optionally in a dir named `parent`."""
    hits = []
    for d, files in walk_inputs(INPUT_ROOT):
        if name in files and (parent is None or d.name == parent):
            hits.append(d / name)
    return sorted(hits)


def find_input_checkpoint(name: str):
    return find_input_files(name, "checkpoints")


CELEBA = locate_celeba() if RUN_MODE != "smoke" else None
DATA_SOURCE = "celeba" if CELEBA else "synthetic"
if RUN_MODE != "smoke" and CELEBA is None:
    print("!" * 100 + "\n[data] No CelebA under", INPUT_ROOT, "-> FALLING BACK TO SMOKE MODE. Attach jessicali9530/celeba-dataset.\n" + "!" * 100)
    RUN_MODE = "smoke"
print("CelebA:", {k: str(v) for k, v in CELEBA.items()} if CELEBA else None, "| effective RUN_MODE:", RUN_MODE)
if INPUT_ROOT.exists():
    print("inputs:", sorted(p.name for p in INPUT_ROOT.iterdir()))
    for d, files in walk_inputs(INPUT_ROOT, max_depth=4):
        if d.name in ("checkpoints", "results"):
            print("  kernel-source dir:", d, f"({len(files)} files)")

# %%
@dataclass
class Config:
    run_mode: str = RUN_MODE
    data_source: str = DATA_SOURCE
    results_dir: str = str(WORK_DIR / "results")
    ckpt_dir: str = str(WORK_DIR / "checkpoints")
    cache_dir: str = "/tmp/c2_cache" if ON_KAGGLE else str(WORK_DIR / "cache")
    image_size: int = 128
    target_attr: str = "Smiling"
    decode_procs: int = os.cpu_count() or 2
    decode_threads: int = 32
    # C0 recipe (must match C0 exactly: checkpoints found by fingerprint; new twins use it too)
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
    # C1 on-manifold shortcut (reused from the C1 kernel by fingerprint)
    shortcut_attr: str = "Blond_Hair"
    attr_rho: float = 0.95
    attr_n_train: int = 30_000
    attr_epochs: int = 8
    attr_sample_seed: int = 11
    n_test_cell: int = 1000
    gap_gate_pp: float = 20.0
    # C2 zoo additions
    new_twin_seeds: tuple = (2, 3, 4)
    hi_rhos: tuple = (0.99, 1.0)
    hi_n_train: int = 30_000          # capped by the (Smiling, Blond) cell; nested subsets share images across rho
    hi_sample_seed: int = 21
    mdet_epochs: int = 3              # marker detector (labels = marker presence) on C0's 50k images
    mdet_flag_seed: int = 99
    blond_epochs: int = 8             # Blond_Hair classifier on the rho=0.5 nested subset
    cascade_order: tuple = ("fc", "layer4", "layer3", "layer2", "layer1", "stem")
    random_seed: int = 1234
    twin_agree_gate: float = 0.95
    # eval set / budget
    n_eval_max: int = 250
    n_eval_min: int = 100
    n_sub: int = 150                  # mask-ablation, cascade, null re-run subset (prefix of the eval set)
    n_sub_min: int = 40
    n_recon_blond: int = 100
    recon_taus: tuple = (20, 40, 60)
    pilot_n: int = 4
    kernel_budget_s: float = float(os.environ.get("KERNEL_BUDGET_S", 8 * 3600))
    reserve_s: float = float(os.environ.get("RESERVE_S", 1800))   # metrics + plots + safety after the CF deadline
    n_workers: int = int(os.environ.get("N_WORKERS", "0"))        # 0 = one per GPU (smoke: 2 CPU threads)
    # FastDiME, CelebA settings of run_fastdime.sh (FastDiME_CelebA @6d4a4eb) == DiME's CelebA settings (as C1)
    respacing: str = "200"
    start_step: int = 60
    warmup_step: int = 30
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
            self.hi_n_train, self.mdet_epochs, self.blond_epochs = 400, 1, 1
            self.n_eval_max, self.n_eval_min, self.n_sub, self.n_sub_min, self.n_recon_blond = 8, 4, 4, 2, 4
            self.pilot_n, self.cf_batch_size = 2, 4
            self.respacing, self.start_step, self.warmup_step, self.recon_taus = "20", 6, 3, (2, 4, 6)
            self.n_boot, self.n_perm, self.device, self.amp = 200, 500, "cpu", False
            self.kernel_budget_s = float(os.environ.get("KERNEL_BUDGET_S", 1800))
            self.reserve_s = float(os.environ.get("RESERVE_S", 120))
            self.ddpm_flags = dict(image_size=32, attention_resolutions="16", class_cond=False, diffusion_steps=100,
                                   learn_sigma=True, noise_schedule="linear", num_channels=32, num_heads=2,
                                   num_res_blocks=1, resblock_updown=True, use_fp16=False, use_scale_shift_norm=True,
                                   channel_mult="1,2,2")
        if self.device == "cpu":
            self.amp = False
            self.ddpm_flags["use_fp16"] = False
        for p in (self.results_dir, self.ckpt_dir, self.cache_dir):
            Path(p).mkdir(parents=True, exist_ok=True)
        (Path(self.results_dir) / "cf").mkdir(parents=True, exist_ok=True)


cfg = Config()
DEVICE = torch.device(cfg.device)
RESULTS, CKPTS, CFDIR = Path(cfg.results_dir), Path(cfg.ckpt_dir), Path(cfg.results_dir) / "cf"
if DEVICE.type == "cuda":
    DEVICES = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
else:
    DEVICES = [torch.device("cpu")] * 2           # smoke: two CPU worker threads exercise the scheduler
N_WORKERS = cfg.n_workers or len(DEVICES)
DEVICES = (DEVICES * N_WORKERS)[:N_WORKERS]
_INIT_LOCK = threading.Lock()                       # model init uses the global RNG -> serialise


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(cfg.seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)
(RESULTS / "config.json").write_text(json.dumps(asdict(cfg), indent=1, default=str))
print("workers/devices:", [str(d) for d in DEVICES])
print(json.dumps(asdict(cfg), default=str))

# %% [markdown]
# ## 2. Data (owner: M3)
# - **Eval set = C1's 250 images**, read from the C1 kernel output (`results/eval_set.csv`), in C1's order. Images are
#   not smiling, not blond and unmarked, and all C1 core classifiers predict "not smiling". Because the order is kept,
#   the per-image noise is identical to C1. Smoke mode uses C1's selection rule.
# - `test_dec` is the decorrelated test set (as C1), used for the zoo checks.
# - **Training data:** C0's 50k subset (new twins and the marker detector), plus **nested** Blond subsets for
#   ρ ∈ {0.5, 0.99, 1.0}: each (Smiling × Blond) cell is shuffled once and every ρ takes a prefix, so the subsets share
#   most of their images and differ only in the correlation.
# - **Async decode:** the training images (~80k, latency-bound at ~60 img/s on `/kaggle/input`) decode in a forked
#   process pool while the GPUs already generate CFs for the existing C0/C1 models.

# %%
CELEBA_ATTRS = ["5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald", "Bangs",
    "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby",
    "Double_Chin", "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones", "Male",
    "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose",
    "Receding_Hairline", "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair",
    "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace", "Wearing_Necktie", "Young"]
ATTR_IDX = {a: i for i, a in enumerate(CELEBA_ATTRS)}
TARGET_IDX, SC_IDX, MALE_IDX = ATTR_IDX[cfg.target_attr], ATTR_IDX[cfg.shortcut_attr], ATTR_IDX["Male"]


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
    """Decode-on-demand image store (memory dict). `start_async` decodes in a forked pool consumed by a thread."""
    def __init__(self, img_dir: Path, size: int, cache_dir: Path):
        self.img_dir, self.size, self.cache_dir = Path(img_dir), size, Path(cache_dir)
        self.mem: dict = {}
        self.lock = threading.Lock()

    def get(self, ids, tag: str) -> torch.Tensor:
        ids = [str(i) for i in ids]
        missing = [i for i in ids if i not in self.mem]
        if missing:
            self._decode(missing, tag)
        return torch.from_numpy(np.stack([self.mem[i] for i in ids])).permute(0, 3, 1, 2).contiguous()

    def _jobs(self, ids):
        paths = [str(self.img_dir / i) for i in ids]
        return [(paths[i:i + 128], self.size, cfg.decode_threads) for i in range(0, len(paths), 128)]

    def _decode(self, ids, tag):
        import multiprocessing as mp
        t0 = time.time()
        with mp.get_context("fork").Pool(cfg.decode_procs) as pool:
            parts = list(pool.imap(_decode_chunk, self._jobs(ids)))
        for i, a in zip(ids, np.concatenate(parts)):
            self.mem[i] = a
        dt = time.time() - t0
        log(f"  decoded {tag}: {len(ids)} images in {dt:.1f}s ({len(ids) / max(dt, 1e-9):.0f} img/s)")

    def start_async(self, ids, tag, on_done):
        """Fork the pool NOW (before any worker thread exists); a consumer thread fills self.mem, then calls on_done(ok)."""
        import multiprocessing as mp
        ids = [str(i) for i in dict.fromkeys(ids) if str(i) not in self.mem]
        pool = mp.get_context("fork").Pool(cfg.decode_procs)
        it = pool.imap(_decode_chunk, self._jobs(ids))
        def consume():
            t0, ok = time.time(), True
            try:
                for k, arr in enumerate(it):
                    for i, a in zip(ids[k * 128:(k + 1) * 128], arr):
                        self.mem[i] = a
                    if k % 100 == 0:
                        log(f"  [decode-async] {tag}: {min((k + 1) * 128, len(ids))}/{len(ids)}")
            except Exception:   # noqa: BLE001
                ok = False; log("  [decode-async] FAILED\n" + traceback.format_exc())
            finally:
                pool.close(); pool.join()
            dt = time.time() - t0
            log(f"  [decode-async] {tag}: {len(ids)} images in {dt:.0f}s ({len(ids) / max(dt, 1e-9):.0f} img/s)")
            TIMINGS.append({"section": "data: async decode of training images (overlapped)", "seconds": round(dt, 2)})
            on_done(ok)
        th = threading.Thread(target=consume, daemon=True); th.start()
        return th


class SyntheticFaces:
    # Tiny CPU stand-in for CelebA (smoke mode; same as C0/C1). Smiling = mouth bar, Blond_Hair = yellow top rows.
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
            if a[ATTR_IDX["Blond_Hair"]]:
                img[0:2, : int(0.18 * s), :] = 0.9; img[2, : int(0.18 * s), :] = 0.2
        self.X = (imgs.clamp(0, 1) * 255).round().to(torch.uint8)


class ArrayStore:
    def __init__(self, ids, X):
        self.pos = {str(i): k for k, i in enumerate(ids)}; self.X = X; self.mem = self.pos
    def get(self, ids, tag: str) -> torch.Tensor:
        return self.X[[self.pos[str(i)] for i in ids]].clone()
    def start_async(self, ids, tag, on_done):
        on_done(True); return None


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
    # C1's sampler (verbatim): used only to recompute the C1 checkpoints' fingerprints.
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


def nested_subsets(df: pd.DataFrame, attr: str, rhos, n: int, seed: int) -> dict:
    """P(Smiling)=0.5, P(attr|Smiling)=rho, P(attr|not Smiling)=1-rho, with ONE shuffled order per cell and every rho
    taking a prefix -> subsets are nested (maximal overlap). n is the same for all rhos (capped by the scarcest cell)."""
    S, A = df[cfg.target_attr].values, df[attr].values
    cells = {(s, a): df[(S == s) & (A == a)].sample(frac=1.0, random_state=seed + 10 * s + a) for s in (0, 1) for a in (0, 1)}
    need = lambda r: {(1, 1): r / 2, (0, 0): r / 2, (1, 0): (1 - r) / 2, (0, 1): (1 - r) / 2}
    n_feas = min(len(cells[c]) / w for r in rhos for c, w in need(r).items() if w > 0)
    n = int(min(n, n_feas)) // 2 * 2
    out = {}
    for r in rhos:
        out[r] = pd.concat([cells[c].iloc[: int(round(w * n))] for c, w in need(r).items() if round(w * n) > 0]).sort_index()
    return out


def balanced_cells(df: pd.DataFrame, attr: str, n_cell: int, seed: int) -> pd.DataFrame:
    parts = []
    for s in (0, 1):
        for a in (0, 1):
            cell = df[(df[cfg.target_attr] == s) & (df[attr] == a)]
            parts.append(cell.sample(n=min(n_cell, len(cell)), random_state=seed + 10 * s + a))
    return pd.concat(parts).sort_index()


with timed("data: tables + decode test set"):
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
    C0_DF = TR_ALL if cfg.c0_n_train >= len(TR_ALL) else TR_ALL.sample(n=cfg.c0_n_train, random_state=0).sort_index()
    C1_ATTR_DF = resample_correlated(TR_ALL, cfg.shortcut_attr, cfg.attr_rho, cfg.attr_n_train, cfg.attr_sample_seed)
    C1_CTRL_DF = resample_correlated(TR_ALL, cfg.shortcut_attr, 0.5, len(C1_ATTR_DF), cfg.attr_sample_seed + 1)
    HI_DFS = nested_subsets(TR_ALL, cfg.shortcut_attr, (0.5,) + tuple(cfg.hi_rhos), cfg.hi_n_train, cfg.hi_sample_seed)
    test_df = balanced_cells(TE_ALL, cfg.shortcut_attr, cfg.n_test_cell, cfg.seed)
    test = make_split(test_df, "test_dec")
    for r, d in HI_DFS.items():
        a, s_ = d[cfg.shortcut_attr].values, d[cfg.target_attr].values
        log(f"  nested rho={r}: n={len(d)} P(smile)={s_.mean():.3f} P(A|S=1)={a[s_ == 1].mean():.3f} P(A|S=0)={a[s_ == 0].mean():.3f}")
    ov = len(set(HI_DFS[0.99].image_id) & set(HI_DFS[1.0].image_id)) / len(HI_DFS[1.0])
    log(f"  overlap(rho0.99, rho1.0) = {ov:.3f}")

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
    y0, y1, x0, x1 = marker_box(cfg)
    b = imgs[:, :, y0:y1, x0:x1]
    return (b[:, 0] - 0.5 * (b[:, 1] + b[:, 2])).flatten(1).mean(1)


def correlated_marker_flags(y, rho, seed):
    u = torch.rand(len(y), generator=torch.Generator().manual_seed(seed))
    return u < torch.where(y == 1, torch.tensor(rho), torch.tensor(1 - rho))


def to_float(xb):
    return xb.float().div_(255) if xb.dtype == torch.uint8 else xb


M_TEST = torch.rand(len(test), generator=torch.Generator().manual_seed(cfg.test_marker_seed)) < 0.5

# %% [markdown]
# ## 3. Classifier zoo (owner: M2)
#
# | Model | Source | Role |
# |---|---|---|
# | `baseline_s0`, `twin_s1` | C0 checkpoints (fingerprint) | twins |
# | `twin_s2`–`twin_s4` | **new**, C0 recipe and fingerprint keys, seeds 2–4 | twins: ≥ 6 equivalent pairs |
# | `planted_marker` | C0 `planted_rho0.99` | off-manifold shortcut |
# | `planted_attr` | C1 checkpoint (Blond ρ = 0.95, 30k) | on-manifold shortcut |
# | `attr_ctrl` | C1 checkpoint (ρ = 0.5, 30k) | matched control for `planted_attr` |
# | `planted_attr_r0.99`, `planted_attr_r1.0` | **new**, nested subsets | stronger on-manifold shortcut |
# | `attr_ctrl_hi` | **new**, ρ = 0.5 nested subset, same n | matched control for ρ 0.99/1.0 |
# | `marker_det` | **new**: labels = marker presence (50 % pasted), C0's 50k images | renderability: can flip *only* via the marker |
# | `blond_clf` | **new**: labels = Blond_Hair, ρ = 0.5 nested subset | renderability: can flip *only* via blondness |
# | `cascade_k` (k = 1…6) | `baseline_s0` with fc → layer4 → … → stem re-initialised | randomisation arm (supporting) |
# | `random`, `random_scaled` | fresh init (never trained); `random_scaled` multiplies the logit to match `baseline_s0`'s input-gradient norm | randomisation + Binder scale control |

# %%
class NormResNet18(torchvision.models.ResNet):
    def __init__(self, num_classes: int = 2):
        super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    def forward(self, x):
        return super().forward((x - 0.5) / 0.5)


def make_resnet18(num_outputs: int = 2, seed: int = None):
    with _INIT_LOCK:
        if seed is not None:
            set_seed(seed)
        return NormResNet18(num_outputs)


def _fp(meta: dict) -> str:
    return hashlib.sha1(json.dumps(meta, sort_keys=True, default=str).encode()).hexdigest()[:16]


def train_meta(name, ids, seed, epochs, rho=None, marker=False, num_outputs=2, multilabel=False, extra=None) -> dict:
    # Identical key set to C0's train_classifier (version 2), so C0/C1 checkpoints match by fingerprint.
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
            log(f"  [ckpt] cannot read {c}: {e}"); continue
        if ck.get("fingerprint") == fp:
            return c, ck
        diff = {k: (ck.get("meta", {}).get(k), v) for k, v in meta.items() if ck.get("meta", {}).get(k) != v}
        log(f"  [ckpt] {c}: fingerprint mismatch, ignoring. (found, expected): {diff}")
    return None, None


def batch_iter(split, Xdev, order, bs, gen, marker_flags, augment, device, labels=None):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        xb = to_float(Xdev[idx.to(Xdev.device)].to(device, non_blocking=True))
        if augment:
            flip = (torch.rand(len(idx), generator=gen) < 0.5).to(device)
            xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(-1), xb)
        if marker_flags is not None:
            xb = add_marker(xb, cfg, marker_flags[idx])
        yb = (labels if labels is not None else split.y)[idx].to(device)
        yield xb.contiguous(memory_format=torch.channels_last), yb, split.attr[idx].to(device)


def _device_copy(split, device):
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return split.X.to(device) if split.X.numel() < 0.35 * free else split.X.pin_memory()
    return split.X


@torch.no_grad()
def recalibrate_bn(model, split, Xdev, marker_flags, seed, device, max_batches=50):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None
    model.train()
    g = torch.Generator().manual_seed(seed + 10_000)
    order = torch.randperm(len(split), generator=g)[: max_batches * cfg.batch_size]
    for xb, _, _ in batch_iter(split, Xdev, order, cfg.batch_size, g, marker_flags, True, device):
        with torch.autocast(device.type, enabled=cfg.amp):
            model(xb)
    for bn in bns:
        bn.momentum = 0.1
    model.eval()


@torch.no_grad()
def predict_logits(model, X, marker=None, bs=512, device=None):
    device = device or next(model.parameters()).device
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = to_float(X[i:i + bs].to(device))
        if marker is True:
            xb = add_marker(xb, cfg)
        elif isinstance(marker, torch.Tensor):
            xb = add_marker(xb, cfg, marker[i:i + bs])
        with torch.autocast(device.type, enabled=cfg.amp):
            out.append(model(xb.contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out)


def train_classifier(name, split, meta, seed, device, marker_flags=None, labels=None, num_outputs=2):
    fp = _fp(meta)
    model = make_resnet18(num_outputs, seed=seed).to(device).to(memory_format=torch.channels_last)
    epochs = meta["epochs"]
    steps = math.ceil(len(split) / cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=epochs * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp)
    gen = torch.Generator().manual_seed(seed)
    Xdev, tlog, t0 = _device_copy(split, device), [], time.time()
    for ep in range(epochs):
        model.train(); tot, n = 0.0, 0
        for xb, yb, _ in batch_iter(split, Xdev, torch.randperm(len(split), generator=gen), cfg.batch_size, gen,
                                    marker_flags, True, device, labels):
            with torch.autocast(device.type, enabled=cfg.amp):
                loss = F.cross_entropy(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(xb); n += len(xb)
        tlog.append({"epoch": ep + 1, "loss": tot / n, "seconds": round(time.time() - t0, 1)})
        log(f"  [{name}] epoch {ep + 1}/{epochs} loss={tot / n:.4f} ({time.time() - t0:.0f}s, {device})")
    recalibrate_bn(model, split, Xdev, marker_flags, seed, device)
    del Xdev
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()      # run1: GPU-resident training copies (1.5-2.5 GB each) were still held at the metrics step
    torch.save({"fingerprint": fp, "meta": meta, "state_dict": model.state_dict(), "log": tlog}, CKPTS / f"{name}.pt")
    pd.DataFrame(tlog).assign(model=name).to_csv(RESULTS / f"trainlog_{name}.csv", index=False)
    return model.eval()


def load_ckpt_model(ck, device):
    m = make_resnet18(2).to(device).to(memory_format=torch.channels_last)
    m.load_state_dict(ck["state_dict"]); return m.eval()

# %%
# ---- specs of every trained model: (training df, meta, labels/marker rule); fingerprints need ids only (no decode) ----
ZOO_SOURCE: dict = {}
SPECS = {}

def _spec(name, df, meta, seed, kind="smile", marker_rho=None):
    SPECS[name] = {"df": df, "meta": meta, "seed": seed, "kind": kind, "marker_rho": marker_rho}

_spec("baseline_s0", C0_DF, train_meta("baseline_s0", C0_DF.image_id.values, 0, cfg.c0_epochs), 0)
_spec("twin_s1", C0_DF, train_meta("twin_s1", C0_DF.image_id.values, 1, cfg.c0_epochs), 1)
for _s in cfg.new_twin_seeds:
    _spec(f"twin_s{_s}", C0_DF, train_meta(f"twin_s{_s}", C0_DF.image_id.values, _s, cfg.c0_epochs), _s)
_spec("planted_marker", C0_DF, train_meta(f"planted_rho{cfg.marker_rho}", C0_DF.image_id.values, 0, cfg.c0_epochs,
                                          rho=cfg.marker_rho, marker=True), 0, kind="marker_planted", marker_rho=cfg.marker_rho)
_spec("planted_attr", C1_ATTR_DF, train_meta("planted_attr", C1_ATTR_DF.image_id.values, cfg.seed, cfg.attr_epochs, rho=cfg.attr_rho,
      extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.attr_sample_seed, "c1": 1}), cfg.seed)
_spec("attr_ctrl", C1_CTRL_DF, train_meta("attr_ctrl", C1_CTRL_DF.image_id.values, cfg.seed, cfg.attr_epochs, rho=0.5,
      extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.attr_sample_seed + 1, "c1": 1}), cfg.seed)
for _r in cfg.hi_rhos:
    _spec(f"planted_attr_r{_r}", HI_DFS[_r], train_meta(f"planted_attr_r{_r}", HI_DFS[_r].image_id.values, cfg.seed, cfg.attr_epochs,
          rho=_r, extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed, "c2_nested": 1}), cfg.seed)
_spec("attr_ctrl_hi", HI_DFS[0.5], train_meta("attr_ctrl_hi", HI_DFS[0.5].image_id.values, cfg.seed, cfg.attr_epochs, rho=0.5,
      extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed, "c2_nested": 1}), cfg.seed)
_spec("marker_det", C0_DF, train_meta("marker_det", C0_DF.image_id.values, 0, cfg.mdet_epochs, marker=True,
      extra={"labels": "marker_presence", "flag_seed": cfg.mdet_flag_seed}), 0, kind="marker_det")
_spec("blond_clf", HI_DFS[0.5], train_meta("blond_clf", HI_DFS[0.5].image_id.values, cfg.seed, cfg.blond_epochs,
      extra={"labels": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed}), cfg.seed, kind="attr_label")

FOUND = {}
for _n, _sp in SPECS.items():
    _p, _ck = find_checkpoint(_sp["meta"]["name"], _sp["meta"])
    if _ck is not None:
        FOUND[_n] = (_p, _ck)
log("checkpoints found:", {k: str(v[0]) for k, v in FOUND.items()})
TO_TRAIN = [n for n in SPECS if n not in FOUND]
log("to train:", TO_TRAIN)
EXISTING_REQUIRED = ["baseline_s0", "twin_s1", "planted_marker", "planted_attr", "attr_ctrl"]


def train_spec(name, device):
    sp = SPECS[name]
    split = make_split(sp["df"], name)
    flags, labels = None, None
    if sp["kind"] == "marker_planted":
        flags = correlated_marker_flags(split.y, sp["marker_rho"], cfg.marker_seed)
    elif sp["kind"] == "marker_det":
        flags = torch.rand(len(split), generator=torch.Generator().manual_seed(cfg.mdet_flag_seed)) < 0.5
        labels = flags.long()
    elif sp["kind"] == "attr_label":
        labels = split.attr[:, SC_IDX].clone()
    ZOO_SOURCE[name] = "trained (C2)"
    m = train_classifier(sp["meta"]["name"], split, sp["meta"], sp["seed"], device, marker_flags=flags, labels=labels)
    del split
    return m

# %%
DECODE_STATE = {"status": "pending"}
zoo: dict = {}            # name -> model on DEVICES[0] (eval / metrics copy)

with timed("zoo: load C0/C1 checkpoints (sync fallback for missing existing models)"):
    for n in EXISTING_REQUIRED:
        if n in FOUND:
            zoo[n] = load_ckpt_model(FOUND[n][1], DEVICES[0]); ZOO_SOURCE[n] = f"loaded {FOUND[n][0]}"
    missing_existing = [n for n in EXISTING_REQUIRED if n not in zoo]
    if missing_existing:   # rare: C0/C1 outputs not attached -> decode and retrain synchronously (as C1 did)
        log("  !! existing checkpoints missing, retraining synchronously:", missing_existing)
        for n in missing_existing:
            zoo[n] = train_spec(n, DEVICES[0]); ZOO_SOURCE[n] = "retrained (C2 fallback)"
    for n in SPECS:         # every other model found by fingerprint (e.g. a previous C2 run's output); run1 bug: this
        if n in FOUND and n not in zoo:   # loop iterated TO_TRAIN, which by construction never contains a found model
            zoo[n] = load_ckpt_model(FOUND[n][1], DEVICES[0]); ZOO_SOURCE[n] = f"loaded {FOUND[n][0]}"
NEW_MODELS = [n for n in SPECS if n not in zoo]
log("new models to train in background tasks:", NEW_MODELS)


# %%
# ---- randomisation arm: cascade (top-down) + fully random; built now (cheap), on the CPU, then copied to devices ----
def _reinit(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")   # torchvision ResNet init
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias); m.reset_running_stats()
        elif isinstance(m, nn.Linear):
            m.reset_parameters()


def cascade_model(base: nn.Module, k: int) -> nn.Module:
    m = copy.deepcopy(base).cpu()
    blocks = {"fc": [m.fc], "layer4": [m.layer4], "layer3": [m.layer3], "layer2": [m.layer2], "layer1": [m.layer1],
              "stem": [m.conv1, m.bn1]}
    with _INIT_LOCK:
        for j, b in enumerate(cfg.cascade_order[:k]):
            set_seed(cfg.random_seed + 100 + j)
            for mod in blocks[b]:
                _reinit(mod)
    return m.to(DEVICES[0]).eval()


with timed("zoo: cascade + random models"):
    for k in range(1, len(cfg.cascade_order) + 1):
        zoo[f"cascade_{k}"] = cascade_model(zoo["baseline_s0"], k); ZOO_SOURCE[f"cascade_{k}"] = f"baseline_s0, re-init {cfg.cascade_order[:k]}"
    zoo["random"] = make_resnet18(2, seed=cfg.random_seed).to(DEVICES[0]).to(memory_format=torch.channels_last).eval()
    ZOO_SOURCE["random"] = f"fresh init seed {cfg.random_seed} (never trained)"

# %% [markdown]
# ## 4. Attribute oracle (owner: M1)
# This is the same as C1. DiME's released oracle (`oracle.pth`, pinned HF revision, SHA-256 checked) is fed [0, 1]
# images. C0's ResNet-18 `oracle_attr40` is a second oracle for Δ Blond. Attributes with AUC < 0.75 are excluded from
# the attribute-change vector.

# %%
DIME_HF_REPO, DIME_HF_REV = "guillaumejs2403/DiME", "7c0e7e5b5e3bbf5108117c4765ebe9156ebbf5c7"
DIME_GIT, DIME_GIT_COMMIT = "https://github.com/guillaumejs2403/DiME", "3267bbfb383dc8cfe6760d77b61d9d154b03c46b"
FASTDIME_GIT, FASTDIME_COMMIT = "https://github.com/ppegiosk/FastDiME_CelebA", "6d4a4eba939d3e3678be6ead2347d5351efbc7e4"
DIME_FILES = {
    "ddpm-celeba.pt": (420892583, "7248e342da80ff55e9132ddf97c7a87b3e5565eeab09b3a00b84a51720144326"),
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


with timed("oracle: DiME oracle + AUC"):
    sys.path.insert(0, str(dime_repo()))
    from eval_utils.oracle_metrics import Resnet50_128
    from core.script_util import create_model_and_diffusion, model_and_diffusion_defaults
    sys.path.remove(str(DIME_SRC))

    class DimeOracle(nn.Module):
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
        oracle = oracle.to(DEVICES[0]).eval(); del sd
        ORACLE_NAME = "dime_oracle.pth"
    else:
        DIME_PATHS = {}
        ometa = train_meta("oracle_smoke", TR_ALL.image_id.values[:768], 100, 2, num_outputs=40, multilabel=True)
        osplit = make_split(TR_ALL.iloc[:768], "oracle_train")
        oracle = make_resnet18(40, seed=100).to(DEVICES[0])
        _opt = torch.optim.AdamW(oracle.parameters(), lr=1e-3)
        for _ep in range(3):
            for _i in range(0, len(osplit), 64):
                _l = F.binary_cross_entropy_with_logits(oracle(to_float(osplit.X[_i:_i + 64])), osplit.attr[_i:_i + 64].float())
                _opt.zero_grad(); _l.backward(); _opt.step()
        oracle.eval()
        ORACLE_NAME = "smoke_resnet18"
    for p in oracle.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def oracle_probs(X, model=None, bs=64):
        """Sigmoid oracle scores. On a CUDA OOM the batch is retried at half size, then on the CPU (run1 crashed here)."""
        model = oracle if model is None else model
        dev = next(model.parameters()).device
        out = []
        for i in range(0, len(X), bs):
            xb = to_float(X[i:i + bs])
            try:
                out.append(torch.sigmoid(model(xb.to(dev)).float()).cpu())
            except torch.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache()
                log(f"  [oracle] OOM at batch {len(xb)} on {dev}: {cuda_mem()}; retrying in halves, then on CPU")
                parts = []
                for h in range(0, len(xb), max(1, len(xb) // 2)):
                    xh = xb[h:h + max(1, len(xb) // 2)]
                    try:
                        parts.append(torch.sigmoid(model(xh.to(dev)).float()).cpu())
                    except torch.OutOfMemoryError:
                        gc.collect(); torch.cuda.empty_cache()
                        parts.append(torch.sigmoid(copy.deepcopy(model).cpu().float()(xh)).float())
                out.append(torch.cat(parts))
        return torch.cat(out) if out else torch.zeros(0, 40)

    o_auc = auc_per_column(oracle_probs(test.X).numpy(), test.attr.numpy())
    oracle2 = None
    hits = find_input_checkpoint("oracle_attr40.pt")
    if hits:
        ck = torch.load(hits[0], map_location="cpu", weights_only=True)
        oracle2 = make_resnet18(40).to(DEVICES[0]).to(memory_format=torch.channels_last)
        oracle2.load_state_dict(ck["state_dict"]); oracle2.eval()
        for p in oracle2.parameters():
            p.requires_grad_(False)
        o2_auc = auc_per_column(oracle_probs(test.X, oracle2).numpy(), test.attr.numpy())
    else:
        o2_auc = np.full(40, np.nan)
    pd.DataFrame({"attribute": CELEBA_ATTRS, "auc": o_auc, "auc_oracle2": o2_auc,
                  "prevalence_test_dec": test.attr.float().mean(0).numpy()}).to_csv(RESULTS / "oracle_auc.csv", index=False)

ORACLE_KEEP = torch.as_tensor(np.nan_to_num(o_auc) >= 0.75)
if ORACLE_KEEP.sum() == 0:
    ORACLE_KEEP[:] = True
log(f"oracle={ORACLE_NAME}: Smiling AUC={o_auc[TARGET_IDX]:.3f} {cfg.shortcut_attr}={o_auc[SC_IDX]:.3f} kept {int(ORACLE_KEEP.sum())}/40")

# %% [markdown]
# ## 5. FastDiME with the generator held fixed (owner: M3)
# The sampler is C1's (a faithful re-implementation of `get_FastDiME_iterative_sampling` from FastDiME_CelebA @ `6d4a4eb`,
# MIT; the UNet and `SpacedDiffusion` come unmodified from DiME @ `3267bbf`, MIT; guided-diffusion is MIT). It has the
# same per-image seeded noise:
# - the initial noise is seeded by (noise_seed, image_id);
# - the step and mask noise is seeded by (noise_seed, image_id, scale index k).
#
# **New in C2:**
# - **One generator per GPU**: a UNet + VGG copy per device. The noise is drawn on the CPU, so the device does not
#   change it.
# - `mask=False` disables the self-optimised mask (ablation; equivalent to τ_w ≥ τ).
# - The **null run takes a noise stream k**: `null_k` is bit-identical in noise to a guided run that ended at λ_c[k].
#   This is what makes δ_f = x′_f − x′_null(k_f) attributable to the classifier.
# - `pure` denoising (reconstruction test): z = q_sample(x, τ) with the same initial noise, then plain ancestral DDPM
#   steps. There are no proximity losses and no mask.

# %%
class VGGPerceptual(nn.Module):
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
    """Binary interface; logit = f(x01)[1] - f(x01)[0] (x01 = clamp((x+1)/2)), times an optional scale k (Binder control).
    Keeps one model copy per device (lazily) so several GPU workers can guide with the same classifier."""
    def __init__(self, name, model, scale: float = 1.0):
        self.name, self.scale = name, float(scale)
        self.base = model.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self._copies, self._lock = {}, threading.Lock()

    def model_on(self, device):
        key = str(device)
        with self._lock:
            if key not in self._copies:
                m = self.base if str(next(self.base.parameters()).device) == key else copy.deepcopy(self.base).to(device)
                for p in m.parameters():
                    p.requires_grad_(False)
                self._copies[key] = m.eval()
            return self._copies[key]

    def logit_m11(self, x):
        lg = self.model_on(x.device)(((x + 1) / 2).clamp(0, 1)).float()
        return (lg[:, 1] - lg[:, 0]) * self.scale

    @torch.no_grad()
    def logit01(self, X, bs=256, device=None):
        device = device or DEVICES[0]
        out = []
        for i in range(0, len(X), bs):
            out.append(self.logit_m11(to_float(X[i:i + bs]).to(device) * 2 - 1).cpu())
        return torch.cat(out)

    def grad_norm(self, X, device=None, bs=32):
        """Mean L2 norm of d logit / d x (x in [-1,1]) over X: the quantity FastDiME's guidance actually sees."""
        device = device or DEVICES[0]
        out = []
        for i in range(0, len(X), bs):
            x = (to_float(X[i:i + bs]).to(device) * 2 - 1).requires_grad_(True)
            with torch.enable_grad():
                g = torch.autograd.grad(self.logit_m11(x).sum(), x)[0]
            out.append(g.flatten(1).norm(dim=1).cpu())
        return torch.cat(out).mean().item()


def _seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def _randn(gens, shape, device):
    return torch.stack([torch.randn(shape, generator=g) for g in gens]).to(device)


class Gen:
    """Fixed generator on one device: DiME CelebA DDPM (fp16 on GPU) + VGG-19 perceptual loss."""
    def __init__(self, device):
        self.device = device
        _flags = {**model_and_diffusion_defaults(), **cfg.ddpm_flags, "timestep_respacing": cfg.respacing}
        with _INIT_LOCK:
            set_seed(0)
            self.unet, self.diffusion = create_model_and_diffusion(**_flags)
        if USE_DIME_WEIGHTS:
            self.unet.load_state_dict(torch.load(DIME_PATHS["ddpm-celeba.pt"], map_location="cpu", weights_only=True), strict=True)
        self.unet.to(device)
        if cfg.ddpm_flags["use_fp16"]:
            self.unet.convert_to_fp16()
        self.unet.eval()
        for p in self.unet.parameters():
            p.requires_grad_(False)
        with _INIT_LOCK:
            self.vgg = VGGPerceptual(cfg.l_perc_layer, cfg.l_perc, pretrained=USE_DIME_WEIGHTS).to(device) if cfg.l_perc else None

    def unet_fn(self, x, t, **kw):
        return self.unet(x, t)


@torch.enable_grad()
def class_grad(clf: GuidedClassifier, x_t, y, s):
    x_in = x_t.detach().requires_grad_(True)
    logits = clf.logit_m11(x_in)
    y = y.float()
    sel = y * logits - (1 - y) * logits
    sel = -sel if cfg.use_logits else -F.logsigmoid(sel)
    return torch.autograd.grad((sel * s).sum(), x_in)[0]


@torch.enable_grad()
def dist_grad(G: Gen, z_t, x_tau, x_t):
    z_in, x_in = z_t.detach().requires_grad_(True), x_t.detach().requires_grad_(True)
    m1 = cfg.l1 * torch.norm(z_in - x_tau, p=1, dim=1).sum()
    g = torch.autograd.grad(m1, z_in)[0]
    if G.vgg is not None and cfg.l_perc:
        g = g + torch.autograd.grad(G.vgg(x_in, x_tau), x_in)[0]
    return g


@torch.no_grad()
def generate_mask(x1, x2, dilation):
    x1, x2 = (x1 + 1) / 2, (x2 + 1) / 2
    mask = (x1 - x2).abs().sum(dim=1, keepdim=True)
    mask = mask / mask.view(mask.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1).clamp_min(1e-12)
    return mask, F.max_pool2d(mask, dilation, stride=1, padding=(dilation - 1) // 2)


@torch.no_grad()
def fastdime_pass(G: Gen, x, clf, target, scale, keys, scale_idx, mask=True):
    """One FastDiME run at classifier scale `scale` with noise stream `scale_idx`. x in [-1,1]. Returns the CF in [-1,1]."""
    B, dev, D = x.shape[0], G.device, G.diffusion
    eps0 = _randn([torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "init")) for k in keys], x.shape[1:], dev)
    gens = [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, scale_idx, "steps")) for k in keys]
    z = D.q_sample(x, torch.full((B,), cfg.start_step, device=dev, dtype=torch.long), noise=eps0)
    x_t, boolmask = x.clone(), None
    for jdx, i in enumerate(range(cfg.start_step)[::-1]):
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        out = D.p_mean_variance(G.unet_fn, z, t, clip_denoised=True, denoised_fn=None, model_kwargs={})
        grads = class_grad(clf, x_t, target, scale) if scale != 0 else 0
        grads = grads + dist_grad(G, z, x, x_t)
        mean = out["mean"].float() - out["variance"] * grads
        eps_step, eps_mask = _randn(gens, x.shape[1:], dev), _randn(gens, x.shape[1:], dev)
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        z = mean + nonzero * torch.exp(0.5 * out["log_variance"]) * eps_step
        x_t = out["pred_xstart"]
        if mask and jdx >= cfg.warmup_step:
            _, dil = generate_mask(x, x_t, cfg.dilation)
            boolmask = (dil < cfg.mask_threshold).float()
            x_t = x_t * (1 - boolmask) + boolmask * x
            z = z * (1 - boolmask) + boolmask * D.q_sample(x, t, noise=eps_mask)
    if boolmask is not None:
        z = z * (1 - boolmask) + boolmask * x
    return z


@torch.no_grad()
def pure_denoise(G: Gen, x, keys, tau, stream=0):
    """Reconstruction test: noise x to tau with the SAME initial noise as FastDiME, then unguided ancestral DDPM steps."""
    B, dev, D = x.shape[0], G.device, G.diffusion
    eps0 = _randn([torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "init")) for k in keys], x.shape[1:], dev)
    gens = [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, stream, "steps")) for k in keys]
    z = D.q_sample(x, torch.full((B,), tau, device=dev, dtype=torch.long), noise=eps0)
    for i in range(tau)[::-1]:
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        out = D.p_mean_variance(G.unet_fn, z, t, clip_denoised=True, denoised_fn=None, model_kwargs={})
        eps_step, _ = _randn(gens, x.shape[1:], dev), _randn(gens, x.shape[1:], dev)   # same stream layout as fastdime_pass
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        z = out["mean"].float() + nonzero * torch.exp(0.5 * out["log_variance"]) * eps_step
    return z


def generate_cf(G: Gen, kind: str, clf, images01, keys, mask=True, stream=0, tau=None, tag="", log_every=50):
    """kind: 'guided' (lambda_c escalation 8->10->15, as FastDiME), 'null' (lambda_c=0, one pass, noise stream `stream`),
    'pure' (unguided denoising from tau). Target is always class 1 (Smiling / marker present / blond).
    Returns (cf01 float, stream_used (N,) long, scale_used (N,), n_passes)."""
    N = len(images01)
    cf_all = torch.empty(images01.shape, dtype=torch.float32)
    stream_used = torch.full((N,), stream, dtype=torch.long)
    scale_used = torch.zeros(N)
    n_pass, t0 = 0, time.time()
    for b0 in range(0, N, cfg.cf_batch_size):
        sl = slice(b0, b0 + cfg.cf_batch_size)
        x = to_float(images01[sl]).to(G.device) * 2 - 1
        kb = keys[sl]
        if kind == "pure":
            cf = pure_denoise(G, x, kb, tau, stream); n_pass += len(x)
        elif kind == "null":
            cf = fastdime_pass(G, x, None, None, 0.0, kb, stream, mask); n_pass += len(x)
        else:
            tg = torch.ones(len(x), dtype=torch.long, device=G.device)
            done = torch.zeros(len(x), dtype=torch.bool, device=G.device)
            cf = x.clone()
            for si, s in enumerate(cfg.classifier_scales):
                idx = (~done).nonzero().squeeze(1)
                cfs = fastdime_pass(G, x[idx], clf, tg[idx], s, [kb[j] for j in idx.tolist()], si, mask)
                cf[idx] = cfs
                scale_used[b0 + idx.cpu()] = s; stream_used[b0 + idx.cpu()] = si
                n_pass += len(idx)
                with torch.no_grad():
                    done[idx] = (clf.logit_m11(cfs) > 0)
                if bool(done.all()):
                    break
        cf_all[sl] = ((cf + 1) / 2).clamp(0, 1).cpu()
        if (b0 // cfg.cf_batch_size) % max(1, log_every // cfg.cf_batch_size) == 0:
            el = time.time() - t0
            log(f"    [{tag}] {min(b0 + cfg.cf_batch_size, N)}/{N} images, {el:.0f}s ({el / min(b0 + cfg.cf_batch_size, N):.2f}s/img, passes={n_pass}, {G.device})")
    return cf_all, stream_used, scale_used, n_pass


with timed("fastdime: build generators (one per worker device)"):
    GENS = []
    _by_dev = {}
    for d in DEVICES:
        if str(d) in _by_dev and d.type == "cuda":
            GENS.append(_by_dev[str(d)])
        else:
            g_ = Gen(d); _by_dev[str(d)] = g_; GENS.append(g_)
    log(f"  respaced steps={GENS[0].diffusion.num_timesteps} tau={cfg.start_step} warmup={cfg.warmup_step} gens={[str(g.device) for g in GENS]}")
    GUIDES = {n: GuidedClassifier(n, m) for n, m in zoo.items()}

# %% [markdown]
# ## 6. Eval set, arms, pilot and the budgeted scheduler (owner: M3)
#
# **Eval set:** C1's 250 images in C1's order (`eval_set.csv` from the C1 kernel). The subset arms use the **first**
# `n_sub` images, so every comparison stays paired.
#
# **Arms in priority order.** Tier 1 runs at n_eval; tier 2 runs at n_eval when the budget allows; tiers 3 and 4 run on
# the subset and shrink, then drop, when the budget is short.
#
# | Tier | Arms |
# |---|---|
# | 1 | `null_k0`, the five C0/C1 models, `null_k1`, `null_k2`; reconstruction tests (marker: pure τ ∈ {20, 40, 60} and the FastDiME null on marked inputs; Blond pure τ = 60; clean pure τ = 60); `twin_s2`, `twin_s3`, `marker_det`, `blond_clf`; `null_rep` (a re-run of `null_k0` on another device, on the subset) |
# | 2 | `twin_s4`, `planted_attr_r0.99`, `planted_attr_r1.0`, `attr_ctrl_hi` |
# | 3 | mask ablation on the subset: `nomask_` + {null k0–k2, baseline_s0, twin_s1, twin_s2, planted_marker, planted_attr} |
# | 4 | cascade 1–6, `random`, `random_scaled` on the subset |
#
# **Scheduler.** There is one worker thread per GPU. A worker takes the first ready task in priority order. Training
# tasks wait for the async decode, and a model's CF arm waits for its training task. Before starting a CF task, the
# worker estimates its cost as n × expected passes × s/pass (from the pilot, then updated online) × 1.15. The task runs
# only if it ends before `deadline = start + KERNEL_BUDGET_S − RESERVE_S`. Tier 3–4 tasks first halve n, down to
# `n_sub_min`, before they are skipped. Each finished arm is saved to `results/cf/<arm>.pt` with its full metadata and is
# reused on a rerun.

# %%
def load_c1_eval_set():
    for p in find_input_files("eval_set.csv"):
        try:
            df = pd.read_csv(p)
        except Exception:   # noqa: BLE001
            continue
        if "logit_planted_attr" in df.columns and "image_id" in df.columns:
            return p, df
    return None, None


with timed("eval set (C1's)"):
    C1_EVAL_PATH, c1_eval = load_c1_eval_set()
    if c1_eval is not None:
        EVAL_IDS = c1_eval.sort_values("eval_pos").image_id.astype(str).tolist()[: cfg.n_eval_max]
        EVAL_SOURCE = f"C1 eval_set.csv ({C1_EVAL_PATH})"
    else:   # smoke / C1 output missing: C1's selection rule
        pool = test_df[(test_df[cfg.target_attr] == 0) & (test_df[cfg.shortcut_attr] == 0)]
        Xp = STORE.get(pool.image_id.tolist(), "pool")
        keep = torch.ones(len(pool), dtype=torch.bool)
        for n in ["baseline_s0", "twin_s1", "planted_marker", "planted_attr"]:
            keep &= GUIDES[n].logit01(Xp) < 0
        op = oracle_probs(Xp)
        keep &= (op[:, TARGET_IDX] < 0.5) & (op[:, SC_IDX] < 0.5)
        cand = pool.image_id.values[keep.numpy()]
        cand = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(cfg.seed + 7)).numpy()]
        EVAL_IDS = [str(c) for c in cand[: cfg.n_eval_max]]
        EVAL_SOURCE = "recomputed with C1's selection rule (C1 eval_set.csv not found)"
    X_EVAL_U8 = STORE.get(EVAL_IDS, "eval")
    EVAL_ATTR = torch.as_tensor(TAB.set_index("image_id").loc[EVAL_IDS, CELEBA_ATTRS].values, dtype=torch.long)
    log(f"  eval set: {len(EVAL_IDS)} images from {EVAL_SOURCE}; P(Smiling label)={EVAL_ATTR[:, TARGET_IDX].float().mean():.3f}")

    # Blond reconstruction pool: not smiling, blond (label and oracle), shuffled
    bp = test_df[(test_df[cfg.target_attr] == 0) & (test_df[cfg.shortcut_attr] == 1)]
    Xbp = STORE.get(bp.image_id.tolist(), "blond_pool")
    okb = oracle_probs(Xbp)[:, SC_IDX] > 0.5 if len(bp) else torch.zeros(0, dtype=torch.bool)
    if okb.sum() == 0:      # smoke-mode oracle can be useless: fall back to the label alone
        okb = torch.ones(len(bp), dtype=torch.bool)
    bids = bp.image_id.values[okb.numpy()]
    bids = bids[torch.randperm(len(bids), generator=torch.Generator().manual_seed(cfg.seed + 17)).numpy()][: cfg.n_recon_blond]
    BLOND_IDS = [str(b) for b in bids]
    INPUTS = {"eval": (X_EVAL_U8, EVAL_IDS),
              "eval_marked": ((add_marker(to_float(X_EVAL_U8), cfg) * 255).round().to(torch.uint8), EVAL_IDS),
              "blond": (STORE.get(BLOND_IDS, "blond_recon"), BLOND_IDS)}
    log(f"  blond recon pool: {len(BLOND_IDS)} images")

# %%
# All synchronous decoding is finished. Start the async decode of every training image the new models need. The pool forks HERE, before any worker thread.
_need_ids = pd.concat([SPECS[n]["df"] for n in NEW_MODELS]).image_id.drop_duplicates().tolist() if (NEW_MODELS and not METRICS_ONLY) else []
log(f"async decode: {len(_need_ids)} unique training images")
def _on_decode(ok):
    DECODE_STATE["status"] = "done" if ok else "failed"
DECODE_STATE["status"] = "running"
STORE.start_async(_need_ids, "train_union", _on_decode)

# %%
# ---- arm specs ----
TWINS = ["baseline_s0", "twin_s1"] + [f"twin_s{s}" for s in cfg.new_twin_seeds]
UNIT = {"guided": 1.0, "null": 0.85}                     # relative cost of one pass (pure: 0.35 * tau / start_step)
EXP_PASSES = {"baseline_s0": 1.15, "twin_s1": 1.15, "planted_marker": 1.9, "planted_attr": 1.25, "attr_ctrl": 1.15,
              "marker_det": 2.6, "blond_clf": 1.7}
ARMS: dict = {}

def arm(name, kind, tier, inputs="eval", guide=None, mask=True, stream=0, tau=None, n="eval", deps=(), avoid=None):
    ARMS[name] = dict(name=name, kind=kind, tier=tier, inputs=inputs, guide=guide, mask=mask, stream=stream, tau=tau,
                      n_spec=n, deps=list(deps), avoid=avoid)

def _train_dep(m):
    return [f"train_{m}"] if m in NEW_MODELS else []

# tier 1
arm("null_k0", "null", 1)
for m in ["baseline_s0", "twin_s1", "planted_marker", "planted_attr", "attr_ctrl"]:
    arm(m, "guided", 1, guide=m)
arm("null_k1", "null", 1, stream=1); arm("null_k2", "null", 1, stream=2)
for tau in cfg.recon_taus:
    arm(f"recon_marker_pure_t{tau}", "pure", 1, inputs="eval_marked", tau=tau)
arm("recon_marker_fdnull", "null", 1, inputs="eval_marked")
arm(f"recon_blond_pure_t{cfg.start_step}", "pure", 1, inputs="blond", tau=cfg.start_step, n="blond")
arm(f"recon_clean_pure_t{cfg.start_step}", "pure", 1, inputs="eval", tau=cfg.start_step)
for m in ["twin_s2", "twin_s3", "marker_det", "blond_clf"]:
    arm(m, "guided", 1, guide=m, deps=_train_dep(m))
arm("null_rep", "null", 1, n="sub", avoid="null_k0")
# tier 2
for m in [f"twin_s{s}" for s in cfg.new_twin_seeds if s >= 4] + [f"planted_attr_r{r}" for r in cfg.hi_rhos] + ["attr_ctrl_hi"]:
    arm(m, "guided", 2, guide=m, deps=_train_dep(m))
# tier 3: mask ablation on the subset
for k in range(3):
    arm(f"nomask_null_k{k}", "null", 3, mask=False, stream=k, n="sub")
for m in ["baseline_s0", "twin_s1", "twin_s2", "planted_marker", "planted_attr"]:
    arm(f"nomask_{m}", "guided", 3, guide=m, mask=False, n="sub", deps=_train_dep(m))
# tier 4: randomisation
for k in range(1, len(cfg.cascade_order) + 1):
    arm(f"cascade_{k}", "guided", 4, guide=f"cascade_{k}", n="sub")
arm("random", "guided", 4, guide="random", n="sub")
arm("random_scaled", "guided", 4, guide="random_scaled", n="sub")
for a in ARMS.values():
    if a["kind"] == "guided" and a["guide"] not in EXP_PASSES:
        EXP_PASSES[a["guide"]] = 2.6 if a["tier"] == 4 else 1.4
log(f"{len(ARMS)} arms defined")


def arm_units(a) -> float:
    """Expected cost per image in units of one guided FastDiME pass."""
    if a["kind"] == "pure":
        return 0.35 * a["tau"] / cfg.start_step
    if a["kind"] == "null":
        return UNIT["null"]
    return UNIT["guided"] * EXP_PASSES[a["guide"]]

# %%
with timed("fastdime: pilot timing"):
    G0 = GENS[0]
    Xpil = to_float(X_EVAL_U8[: cfg.pilot_n])
    _ = fastdime_pass(G0, Xpil[:1].to(G0.device) * 2 - 1, GUIDES["baseline_s0"], torch.ones(1, dtype=torch.long, device=G0.device),
                      cfg.classifier_scales[0], EVAL_IDS[:1], 0)        # warm-up, not timed
    if G0.device.type == "cuda":
        torch.cuda.synchronize(G0.device)
    t0 = time.time()
    cf_pil, _, _, np_pil = generate_cf(G0, "guided", GUIDES["baseline_s0"], Xpil, EVAL_IDS[: cfg.pilot_n], tag="pilot")
    if G0.device.type == "cuda":
        torch.cuda.synchronize(G0.device)
    T_PILOT = time.time() - t0
    EST_SCALE = float(os.environ.get("EST_SCALE", 1.0))   # test knob: inflate cost estimates to exercise budgeting
    SPP = {"value": T_PILOT / max(np_pil, 1)}            # seconds per guided pass per image (updated online)
    CF_DEADLINE = T_START + cfg.kernel_budget_s - cfg.reserve_s
    window = CF_DEADLINE - time.time()
    n_w = len(GENS)
    t1_units = sum(arm_units(a) for a in ARMS.values() if a["tier"] == 1 and a["n_spec"] == "eval")
    t1_units_fixed = sum(arm_units(a) * (cfg.n_sub if a["n_spec"] == "sub" else len(BLOND_IDS)) for a in ARMS.values()
                         if a["tier"] == 1 and a["n_spec"] != "eval")
    train_s_est = 150.0 * len(NEW_MODELS) if DEVICE.type == "cuda" else 5.0 * len(NEW_MODELS)
    def _t1_wall(n):
        return ((t1_units * n + t1_units_fixed) * SPP["value"] * 1.15 * EST_SCALE + train_s_est) / n_w
    N_EVAL = len(EVAL_IDS)
    while not METRICS_ONLY and N_EVAL > cfg.n_eval_min and _t1_wall(N_EVAL) > 0.5 * window:
        N_EVAL = max(cfg.n_eval_min, (int(N_EVAL * 0.8) // cfg.cf_batch_size) * cfg.cf_batch_size)
    N_SUB = min(cfg.n_sub, N_EVAL)
    PILOT = {"pilot_images": cfg.pilot_n, "pilot_seconds": round(T_PILOT, 2), "passes": np_pil,
             "s_per_pass_img": round(SPP["value"], 3), "n_workers": n_w, "window_s": round(window),
             "tier1_units_per_img": round(t1_units, 2), "tier1_est_wall_s": round(_t1_wall(N_EVAL)),
             "n_eval": N_EVAL, "n_sub": N_SUB,
             "all_tiers_est_gpu_s": round(sum(arm_units(a) * {"eval": N_EVAL, "sub": N_SUB, "blond": len(BLOND_IDS)}[a["n_spec"]]
                                              for a in ARMS.values()) * SPP["value"] * 1.15)}
    log(json.dumps(PILOT))

# %%
@dataclass
class Task:
    name: str
    tier: int
    kind: str                     # "train" | "cf" | "external"
    deps: list = field(default_factory=list)
    arm: dict = None
    status: str = "pending"       # pending | running | done | failed | skipped
    device: str = ""
    n: int = 0
    seconds: float = 0.0
    note: str = ""


CF, CF_META, CF_TIME = {}, {}, {}
TASKS: list = []
_TLOCK = threading.Lock()
TASK_BY = {}

def add_task(t: Task):
    TASKS.append(t); TASK_BY[t.name] = t

add_task(Task("decode", 0, "external", status="running" if DECODE_STATE["status"] == "running" else DECODE_STATE["status"]))
for m in NEW_MODELS:
    tier = min([a["tier"] for a in ARMS.values() if a["guide"] == m] or [9])
    add_task(Task(f"train_{m}", tier, "train", deps=["decode"]))
for a in sorted(ARMS.values(), key=lambda a: a["tier"]):     # stable: definition order within a tier
    add_task(Task(a["name"], a["tier"], "cf", deps=a["deps"], arm=a))
# priority: train tasks first within their tier, then CF tasks in definition order
TASKS.sort(key=lambda t: (t.tier, 0 if t.kind == "train" else 1))


def _n_for(a):
    return {"eval": N_EVAL, "sub": N_SUB, "blond": len(BLOND_IDS)}[a["n_spec"]]


def _cf_meta(a, n):
    return {"arm": a["name"], "kind": a["kind"], "guide": a["guide"], "mask": a["mask"], "stream": a["stream"], "tau": a["tau"],
            "inputs": a["inputs"], "ids": INPUTS[a["inputs"]][1][:n], "guide_scale": GUIDES[a["guide"]].scale if a["guide"] in GUIDES else None,
            "fastdime": {k: getattr(cfg, k) for k in ["respacing", "start_step", "warmup_step", "classifier_scales", "l_perc",
                                                      "l_perc_layer", "l1", "dilation", "mask_threshold", "use_logits", "noise_seed"]}}


def _meta_match(m1, m2):
    """Exact match, except guide_scale (random_scaled's gradient-norm factor) which may differ in the last bits between
    sessions (GPU nondeterminism): relative tolerance 1e-3."""
    m1, m2 = dict(m1), dict(m2)
    g1, g2 = m1.pop("guide_scale", None), m2.pop("guide_scale", None)
    if json.dumps(m1, default=str) != json.dumps(m2, default=str):
        return False
    if g1 is None or g2 is None:
        return g1 is None and g2 is None
    return abs(g1 - g2) <= 1e-3 * max(abs(g1), abs(g2), 1e-12)


def _try_cached(a, n):
    """This run's CF file, else (rerun / METRICS_ONLY) a matching one in an attached kernel output, copied into CFDIR so
    this kernel's output stays self-contained."""
    p = CFDIR / f"{a['name']}.pt"
    cands = ([p] if p.exists() else []) + [q for q in find_input_files(f"{a['name']}.pt", "cf") if q.parent.parent.name == "results"]
    for q in cands:
        try:
            ck = torch.load(q, weights_only=False)
        except Exception as e:   # noqa: BLE001
            log(f"  [cf-cache] cannot read {q}: {e}"); continue
        if _meta_match(ck["meta"], _cf_meta(a, n)):
            if q != p:
                shutil.copyfile(q, p); log(f"  [cf-cache] reused {a['name']} from {q}")
            return ck
    return None


def run_cf_task(t: Task, G: Gen):
    a = t.arm
    ck = _try_cached(a, t.n)
    if ck is None:
        X, ids = INPUTS[a["inputs"]]
        t0 = time.time()
        cf, st, su, npass = generate_cf(G, a["kind"], GUIDES.get(a["guide"]), X[: t.n], ids[: t.n], mask=a["mask"],
                                        stream=a["stream"], tau=a["tau"], tag=a["name"])
        dt = time.time() - t0
        ck = {"meta": _cf_meta(a, t.n), "cf": (cf * 255).round().to(torch.uint8), "stream": st, "scale_used": su,
              "passes": npass, "seconds": dt, "device": str(G.device)}
        torch.save(ck, CFDIR / f"{a['name']}.pt")
        w = npass * (UNIT["null"] if a["kind"] == "null" else 0.35 * (a["tau"] or 0) / cfg.start_step if a["kind"] == "pure" else 1.0)
        if w > 0:
            with _TLOCK:
                SPP["value"] = 0.7 * SPP["value"] + 0.3 * dt / w
    CF[a["name"]], CF_META[a["name"]] = ck, ck["meta"]
    CF_TIME[a["name"]] = {"seconds": round(ck["seconds"], 1), "passes": ck["passes"], "n": t.n, "device": ck.get("device")}


def run_train_task(t: Task, G: Gen):
    m = t.name[len("train_"):]
    model = train_spec(m, G.device)
    zoo[m] = model.to(DEVICES[0]).eval() if str(G.device) != str(DEVICES[0]) else model
    GUIDES[m] = GuidedClassifier(m, zoo[m])


def _pick(G: Gen):
    """Return the next runnable task for this worker, or None (with `more` = whether anything may still become runnable)."""
    with _TLOCK:
        if TASK_BY["decode"].status == "running" and DECODE_STATE["status"] != "running":
            TASK_BY["decode"].status = DECODE_STATE["status"]
        more = False
        for t in TASKS:
            if t.status != "pending":
                continue
            dst = [TASK_BY[d].status if d in TASK_BY else "done" for d in t.deps]
            if any(s in ("failed", "skipped") for s in dst):
                t.status, t.note = "skipped", f"dependency {t.deps} not available"; continue
            if not all(s == "done" for s in dst):
                more = True; continue
            if METRICS_ONLY and t.kind == "train":
                t.status, t.note = "skipped", "METRICS_ONLY: no training"; continue
            if METRICS_ONLY and t.kind == "cf" and _try_cached(t.arm, _n_for(t.arm)) is None:
                t.status, t.note = "skipped", "METRICS_ONLY: no cached CFs"; continue
            if t.kind == "cf":
                a = t.arm
                if a["guide"] is not None and a["guide"] not in GUIDES:
                    t.status, t.note = "skipped", "guide missing"; continue
                if a["avoid"] and len(GENS) > 1 and TASK_BY.get(a["avoid"]) is not None:
                    av = TASK_BY[a["avoid"]]
                    if av.status in ("pending", "running"):
                        more = True; continue
                    if av.device == str(G.device):
                        if any(str(g.device) != str(G.device) for g in GENS):
                            more = True; continue          # let another device take it
                n = _n_for(a)
                if n == 0:
                    t.status, t.note = "skipped", "no input images"; continue
                remaining = CF_DEADLINE - time.time()
                est = lambda n_: n_ * arm_units(a) * SPP["value"] * 1.15 * EST_SCALE
                if _try_cached(a, n) is None:
                    if a["tier"] >= 3:
                        # protect priorities: tier 1-2 CF tasks still pending (e.g. waiting for training) keep their share
                        hi = sum(n_ * arm_units(x.arm) * SPP["value"] * 1.15 * EST_SCALE for x in TASKS
                                 if x.kind == "cf" and x.status == "pending" and x.tier <= 2
                                 for n_ in [_n_for(x.arm)]) / len(GENS)
                        if hi > 0 and est(n) + hi > remaining:
                            more = True; continue          # defer; re-evaluated when the higher tiers have started
                        while n > cfg.n_sub_min and est(n) > remaining:
                            n = max(cfg.n_sub_min, (n // 2 // cfg.cf_batch_size) * cfg.cf_batch_size or n // 2)
                    if est(n) > remaining:
                        t.status, t.note = "skipped", f"budget: est {est(n):.0f}s > remaining {remaining:.0f}s"; continue
                t.n = n
            t.status, t.device = "running", str(G.device)
            return t, True
        running = any(t.status == "running" for t in TASKS)
        return None, (more or running)


def worker(wid: int, G: Gen):
    if G.device.type == "cuda":
        torch.cuda.set_device(G.device)
    while True:
        t, more = _pick(G)
        if t is None:
            if not more:
                return
            time.sleep(2 if DEVICE.type == "cuda" else 0.2); continue
        log(f"[worker {wid}/{G.device}] START {t.kind} {t.name} (tier {t.tier}, n={t.n})")
        t0 = time.time()
        try:
            (run_train_task if t.kind == "train" else run_cf_task)(t, G)
            t.status = "done"
        except Exception:   # noqa: BLE001
            t.status, t.note = "failed", traceback.format_exc()[-1500:]
            log(f"[worker {wid}] FAILED {t.name}\n{t.note}")
        t.seconds = round(time.time() - t0, 1)
        log(f"[worker {wid}/{G.device}] END {t.name}: {t.status} in {t.seconds}s | {cuda_mem()}")
        pd.DataFrame([{k: v for k, v in asdict(x).items() if k != "arm"} for x in TASKS]).to_csv(RESULTS / "tasks.csv", index=False)

# %%
# Binder control: random_scaled = random with its logit scaled so that the input-gradient norm matches baseline_s0's
with timed("randomisation: logit/gradient scale"):
    _Xg = X_EVAL_U8[: min(64, len(EVAL_IDS))]
    GN_BASE = GUIDES["baseline_s0"].grad_norm(_Xg)
    GN_RAND = GUIDES["random"].grad_norm(_Xg)
    RANDOM_SCALE = GN_BASE / max(GN_RAND, 1e-12)
    if METRICS_ONLY:      # use the factor the cached random_scaled CFs were generated with
        for q in find_input_files("random_scaled.pt", "cf"):
            try:
                _gs = torch.load(q, weights_only=False)["meta"].get("guide_scale")
            except Exception:   # noqa: BLE001
                continue
            if _gs:
                log(f"  METRICS_ONLY: random_scaled factor {RANDOM_SCALE:.6g} (recomputed) -> {_gs:.6g} (cached, {q})")
                RANDOM_SCALE = float(_gs); break
    GUIDES["random_scaled"] = GuidedClassifier("random_scaled", zoo["random"], scale=RANDOM_SCALE)
    log(f"  grad-norm baseline={GN_BASE:.4g} random={GN_RAND:.4g} -> random_scaled factor k={RANDOM_SCALE:.4g}")

with timed("fastdime: all arms (multi-GPU scheduler)"):
    threads = [threading.Thread(target=worker, args=(i, G), daemon=True) for i, G in enumerate(GENS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
TASK_DF = pd.DataFrame([{k: v for k, v in asdict(x).items() if k != "arm"} for x in TASKS])
TASK_DF.to_csv(RESULTS / "tasks.csv", index=False)
print(TASK_DF[["name", "tier", "kind", "status", "device", "n", "seconds", "note"]].to_string(index=False))

# %% [markdown]
# ## 7. Metrics (owner: M1)
#
# All CFs are uint8-quantised, as saved. Every guided arm f is paired with its **matched null** for each image i: the null
# run of the same mask configuration whose noise stream k equals the stream that f ended on (λ_c index). That gives:
# - **raw edit** D_f = mean_c |x′_f − x| (C1's metric; contains the generator's reconstruction);
# - **classifier-attributable edit** δ_f = x′_f − x′_null(k_f), with map Δ_f = mean_c |δ_f|.
#
# Per image:
# - validity;
# - edit L1, raw and clf;
# - SDR in the marker box, raw and clf;
# - marker added and Δ redness, raw (vs x) and clf (vs the null CF);
# - oracle Δp(Blond), Δp(Smiling) and Δp(Male), raw and clf;
# - Blond added.
#
# Pairwise distances between arms: 1 − cos, TV and 1 − SSIM on the maps (raw and clf); the attribute-vector cosine (raw and clf); and
# the signed cosine of δ.
#
# **S family X** = mean_i[mean_twins d(t, X)] / mean_i[mean_{t<t'} d(t, t')], using every twin as an anchor.
# - CIs come from a paired bootstrap over images (2,000).
# - A sign-flip permutation test is run on the per-image difference numerator − denominator.
# - Holm is applied across the families for the primary distance (clf cosine).
# - Also reported: the leave-one-seed-out range, C1-style S (baseline anchor, twin_s1 denominator), and the placebo S
#   (one twin held out as "different").

# %%
EPS = 1e-8

def diff_map(a, b):
    return (b - a).abs().mean(dim=1)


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
    C1_, C2_ = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + C1_) * (2 * s_ab + C2_)) / ((mu_a ** 2 + mu_b ** 2 + C1_) * (s_aa + s_bb + C2_))
    return 1 - m.flatten(1).mean(1)


MAP_DISTANCES = {"cosine": cosine_distance, "tv": tv_distance, "ssim": ssim_distance}


def sdr_box(D):
    y0, y1, x0, x1 = marker_box(cfg)
    return D[:, y0:y1, x0:x1].flatten(1).sum(1) / D.flatten(1).sum(1).clamp_min(EPS)


def bootstrap_ci(values, n_boot=None, alpha=0.05, seed=0):
    n_boot = n_boot or cfg.n_boot
    v = np.asarray(values, dtype=float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def ratio_ci(u, v, n_boot=None, seed=0):
    """S = mean(u)/mean(v) with a paired percentile bootstrap over images."""
    n_boot = n_boot or cfg.n_boot
    u, v = np.asarray(u, float), np.asarray(v, float)
    ok = ~(np.isnan(u) | np.isnan(v)); u, v = u[ok], v[ok]
    if len(u) < 2:
        return float("nan"), float("nan"), float("nan"), int(len(u))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (n_boot, len(u)))
    boots = (u[idx].mean(1) + EPS) / (v[idx].mean(1) + EPS)
    return float((u.mean() + EPS) / (v.mean() + EPS)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), int(len(u))


def paired_permutation_test(a, b, n_perm=None, seed=0):
    n_perm = n_perm or cfg.n_perm
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float); d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    rng = np.random.default_rng(seed)
    perm = np.abs((d[None] * rng.choice([-1, 1], size=(n_perm, len(d)))).mean(1))
    return float((np.sum(perm >= abs(d.mean()) - 1e-15) + 1) / (n_perm + 1))


def effect_dz(a, b):
    d = np.asarray(a, float) - np.asarray(b, float); d = d[~np.isnan(d)]
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    return float(d.mean() / sd) if sd and sd > 0 else (0.0 if len(d) and np.all(d == 0) else float("nan"))


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


_a = torch.rand(4, 16, 16)
assert torch.allclose(cosine_distance(_a, _a), torch.zeros(4), atol=1e-5)
assert torch.allclose(ssim_distance(_a, _a), torch.zeros(4), atol=1e-4)
assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
assert abs(ratio_ci(np.ones(10) * 2, np.ones(10), 50)[0] - 2) < 1e-6
_m = add_marker(torch.zeros(2, 3, cfg.image_size, cfg.image_size), cfg, torch.tensor([True, False]))
assert has_marker(_m, cfg).tolist() == [True, False] and abs(box_redness(_m, cfg)[0].item() - 1) < 1e-6
print("metric unit checks passed")

# %%
def cf_float(name):
    return to_float(CF[name]["cf"])


def config_of(name):
    return "nomask" if name.startswith("nomask_") else "mask"


def null_name(cfg_, k):
    return f"nomask_null_k{k}" if cfg_ == "nomask" else f"null_k{k}"


GUIDED = [a for a, v in ARMS.items() if v["kind"] == "guided" and a in CF]
NULLS = [a for a, v in ARMS.items() if v["kind"] == "null" and v["inputs"] == "eval" and a in CF]
RECON = [a for a, v in ARMS.items() if a.startswith("recon_") and a in CF]


def matched_null(name):
    """(cf_null float (n,3,H,W) with NaN where unavailable, oracle probs (n,40) with NaN) for guided arm `name`."""
    st = CF[name]["stream"]; n = len(st)
    out = torch.full((n, 3, cfg.image_size, cfg.image_size), float("nan"))
    op = torch.full((n, 40), float("nan"))
    for k in range(len(cfg.classifier_scales)):
        nn_ = null_name(config_of(name), k)
        if nn_ not in CF:
            continue
        sel = (st == k).nonzero().squeeze(1)
        sel = sel[sel < len(CF[nn_]["stream"])]
        if len(sel):
            out[sel] = cf_float(nn_)[sel]; op[sel] = OP[nn_][sel]
    return out, op


log("memory before metrics:", cuda_mem())
for _g in GENS:            # the generators are not needed any more; free their GPU memory for the metrics
    _g.unet = None; _g.vgg = None
for _gc in GUIDES.values():
    _gc._copies = {k: v for k, v in _gc._copies.items() if k == str(DEVICES[0])}
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
log("memory after cleanup:", cuda_mem())

with timed("metrics: oracle on all CFs"):
    OP = {}
    O2 = {}
    for name in CF:
        OP[name] = oracle_probs(cf_float(name))
        if oracle2 is not None and (name in GUIDED or name in NULLS):
            O2[name] = oracle_probs(cf_float(name), oracle2)
    X_EV = to_float(X_EVAL_U8)
    OPX = oracle_probs(X_EV)
    O2X = oracle_probs(X_EV, oracle2) if oracle2 is not None else None
    MATCH = {name: matched_null(name) for name in GUIDED}
    O2MATCH = {}
    if oracle2 is not None:
        for name in GUIDED:
            st = CF[name]["stream"]; o = torch.full((len(st), 40), float("nan"))
            for k in range(len(cfg.classifier_scales)):
                nn_ = null_name(config_of(name), k)
                if nn_ in O2:
                    sel = (st == k).nonzero().squeeze(1); sel = sel[sel < len(O2[nn_])]
                    o[sel] = O2[nn_][sel]
            O2MATCH[name] = o

# %%
with timed("metrics: per-image"):
    rows = []
    MAPS_RAW, MAPS_CLF, DELTA, AV_RAW, AV_CLF = {}, {}, {}, {}, {}
    red_x, mk_x = box_redness(X_EV, cfg), has_marker(X_EV, cfg)
    for name in GUIDED + NULLS:
        xc = cf_float(name); n = len(xc); X = X_EV[:n]
        guide = ARMS[name]["guide"]
        judge = GUIDES[guide] if guide else GUIDES["baseline_s0"]
        lg_cf, lg_x = judge.logit01(xc), judge.logit01(X)
        D = diff_map(X, xc); MAPS_RAW[name] = D
        AV_RAW[name] = (OP[name] - OPX[:n])[:, ORACLE_KEEP]
        red_c, mk_c, sdr = box_redness(xc, cfg), has_marker(xc, cfg), sdr_box(D)
        if name in GUIDED:
            xn, opn = MATCH[name]
            delta = xc - xn; DELTA[name] = delta
            Dc = delta.abs().mean(1); MAPS_CLF[name] = Dc
            AV_CLF[name] = (OP[name] - opn)[:, ORACLE_KEEP]
            have = ~torch.isnan(xn.flatten(1)).any(1)
            red_n = box_redness(torch.nan_to_num(xn), cfg); mk_n = has_marker(torch.nan_to_num(xn), cfg)
            sdr_c = sdr_box(torch.nan_to_num(Dc))
            o2c = O2MATCH.get(name)
        for i in range(n):
            r = {"arm": name, "config": config_of(name), "image_id": EVAL_IDS[i], "male": int(EVAL_ATTR[i, MALE_IDX]),
                 "stream": int(CF[name]["stream"][i]), "scale_used": float(CF[name]["scale_used"][i]),
                 "logit_x": float(lg_x[i]), "pre_target": float(lg_x[i] > 0),
                 "validity": float(lg_cf[i] > 0), "logit_cf": float(lg_cf[i]),
                 "edit_l1": float(D[i].mean()), "sdr_marker": float(sdr[i]),
                 "marker_added": float(mk_c[i] & ~mk_x[i]), "d_redness": float(red_c[i] - red_x[i]),
                 "d_p_attr": float(OP[name][i, SC_IDX] - OPX[i, SC_IDX]),
                 "attr_added": float((OP[name][i, SC_IDX] > 0.5) & (OPX[i, SC_IDX] < 0.5)),
                 "d_p_smile": float(OP[name][i, TARGET_IDX] - OPX[i, TARGET_IDX]),
                 "d_p_male": float(OP[name][i, MALE_IDX] - OPX[i, MALE_IDX])}
            if name in GUIDED:
                ok = bool(have[i]); nan = float("nan")
                r.update({"clf_l1": float(Dc[i].mean()) if ok else nan, "clf_sdr": float(sdr_c[i]) if ok else nan,
                          "marker_added_clf": float(mk_c[i] & ~mk_n[i]) if ok else nan,
                          "d_redness_clf": float(red_c[i] - red_n[i]) if ok else nan,
                          "d_p_attr_clf": float(OP[name][i, SC_IDX] - opn[i, SC_IDX]) if ok else nan,
                          "attr_added_clf": float((OP[name][i, SC_IDX] > 0.5) & (opn[i, SC_IDX] < 0.5)) if ok else nan,
                          "d_p_smile_clf": float(OP[name][i, TARGET_IDX] - opn[i, TARGET_IDX]) if ok else nan,
                          "d_p_male_clf": float(OP[name][i, MALE_IDX] - opn[i, MALE_IDX]) if ok else nan,
                          "d_p_attr_clf_o2": float(O2[name][i, SC_IDX] - o2c[i, SC_IDX]) if (ok and o2c is not None and name in O2) else nan})
            rows.append(r)
    per_image = pd.DataFrame(rows)
    per_image.to_csv(RESULTS / "per_image.csv", index=False)

    METRICS = ["validity", "pre_target", "edit_l1", "clf_l1", "sdr_marker", "clf_sdr", "marker_added", "marker_added_clf",
               "d_redness", "d_redness_clf", "d_p_attr", "d_p_attr_clf", "attr_added", "attr_added_clf", "d_p_smile",
               "d_p_smile_clf", "d_p_male", "d_p_male_clf", "d_p_attr_clf_o2"]
    srows = []
    for name in GUIDED + NULLS:
        g = per_image[per_image.arm == name]
        r = {"arm": name, "tier": ARMS[name]["tier"], "config": config_of(name), "guide": ARMS[name]["guide"], "n": len(g),
             "mean_scale_used": g.scale_used.mean()}
        for m in METRICS:
            if m in g:
                mu, lo, hi = bootstrap_ci(g[m].values, seed=cfg.seed)
                r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(RESULTS / "summary_ci.csv", index=False)
print(summary[["arm", "n", "validity", "edit_l1", "clf_l1", "marker_added", "d_redness_clf", "d_p_attr", "d_p_attr_clf",
               "attr_added", "d_p_smile_clf"]].round(4).to_string(index=False))

# %%
# ---- renderability: reconstruction tests ----
with timed("metrics: reconstruction tests"):
    rrows = []
    for name in RECON:
        a = ARMS[name]; Xin_u8, ids = INPUTS[a["inputs"]]; xc = cf_float(name); n = len(xc); Xin = to_float(Xin_u8[:n])
        mk_in, mk_out = has_marker(Xin, cfg), has_marker(xc, cfg)
        red_in, red_out = box_redness(Xin, cfg), box_redness(xc, cfg)
        op_in, op_out = oracle_probs(Xin), OP[name]
        y0, y1, x0, x1 = marker_box(cfg)
        box_l1 = (xc[:, :, y0:y1, x0:x1] - Xin[:, :, y0:y1, x0:x1]).abs().mean((1, 2, 3))
        for i in range(n):
            rrows.append({"arm": name, "image_id": ids[i], "tau": a["tau"], "inputs": a["inputs"],
                          "marker_in": float(mk_in[i]), "marker_survives": float(mk_out[i]),
                          "redness_in": float(red_in[i]), "redness_out": float(red_out[i]),
                          "redness_retained": float(red_out[i] / red_in[i]) if abs(float(red_in[i])) > 0.2 else float("nan"),
                          "box_l1": float(box_l1[i]), "edit_l1": float((xc[i] - Xin[i]).abs().mean()),
                          "p_attr_in": float(op_in[i, SC_IDX]), "p_attr_out": float(op_out[i, SC_IDX]),
                          "attr_survives": float((op_in[i, SC_IDX] > 0.5) & (op_out[i, SC_IDX] > 0.5))})
    recon_df = pd.DataFrame(rrows)
    recon_df.to_csv(RESULTS / "recon_per_image.csv", index=False)
    recon_sum = []
    for name, g in recon_df.groupby("arm", sort=False):
        r = {"arm": name, "tau": g.tau.iloc[0], "inputs": g.inputs.iloc[0], "n": len(g)}
        for m in ["marker_survives", "redness_retained", "box_l1", "edit_l1", "attr_survives", "p_attr_out"]:
            mu, lo, hi = bootstrap_ci(g[m].values)
            r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        recon_sum.append(r)
    recon_sum = pd.DataFrame(recon_sum)
    recon_sum.to_csv(RESULTS / "recon_summary.csv", index=False)
print(recon_sum.round(4).to_string(index=False) if len(recon_sum) else "no recon arms")

# %%
# ---- pairwise distances, S families, placebo, C1-style S ----
DIST_KINDS = ["raw_cosine", "raw_tv", "raw_ssim", "raw_attr", "clf_cosine", "clf_tv", "clf_ssim", "clf_attr", "clf_signed_cos"]
PRIMARY = "clf_cosine"


def pair_dist(a, b, kind):
    n = min(len(CF[a]["cf"]), len(CF[b]["cf"]))
    if kind.startswith("raw_"):
        k = kind[4:]
        if k == "attr":
            return cosine_distance(AV_RAW[a][:n], AV_RAW[b][:n]).numpy()
        return MAP_DISTANCES[k](MAPS_RAW[a][:n], MAPS_RAW[b][:n]).numpy()
    if a not in MAPS_CLF or b not in MAPS_CLF:
        return None
    k = kind[4:]
    if k == "attr":
        va, vb = AV_CLF[a][:n], AV_CLF[b][:n]
        d = cosine_distance(torch.nan_to_num(va), torch.nan_to_num(vb)).numpy()
        bad = (torch.isnan(va).any(1) | torch.isnan(vb).any(1)).numpy()
    elif k == "signed_cos":
        va, vb = DELTA[a][:n], DELTA[b][:n]
        d = cosine_distance(torch.nan_to_num(va), torch.nan_to_num(vb)).numpy()
        bad = (torch.isnan(va.flatten(1)).any(1) | torch.isnan(vb.flatten(1)).any(1)).numpy()
    else:
        va, vb = MAPS_CLF[a][:n], MAPS_CLF[b][:n]
        d = MAP_DISTANCES[k](torch.nan_to_num(va), torch.nan_to_num(vb)).numpy()
        bad = (torch.isnan(va.flatten(1)).any(1) | torch.isnan(vb.flatten(1)).any(1)).numpy()
    d = d.astype(float); d[bad] = np.nan
    return d


with timed("metrics: pairwise distances + S"):
    DIST = {}
    def D_(a, b, kind):
        key = (a, b, kind) if (a, b, kind) in DIST or (b, a, kind) not in DIST else (b, a, kind)
        if key not in DIST:
            DIST[key] = pair_dist(a, b, kind)
        return DIST[key]

    FAMILIES = {}   # config -> (twins present, different arms)
    for cfg_ in ("mask", "nomask"):
        pre = "nomask_" if cfg_ == "nomask" else ""
        tw = [pre + t for t in TWINS if pre + t in GUIDED]
        diff = [g for g in GUIDED if config_of(g) == cfg_ and g not in tw]
        if cfg_ == "mask" and "null_k0" in CF:
            diff = diff + ["null_k0"]           # raw-space only (C1 comparability)
        FAMILIES[cfg_] = (tw, diff)
    prow, srow = [], []
    for cfg_, (tw, diff) in FAMILIES.items():
        if len(tw) < 2:
            log(f"  [{cfg_}] < 2 twins -> no S"); continue
        tpairs = list(itertools.combinations(tw, 2))
        for kind in DIST_KINDS:
            for (a, b) in tpairs + [(t, x) for x in diff for t in tw]:
                if kind.startswith("clf_") and (a not in MAPS_CLF or b not in MAPS_CLF):
                    continue
                d = D_(a, b, kind)
                if d is None:
                    continue
                mu, lo, hi = bootstrap_ci(d)
                prow.append({"config": cfg_, "clf_a": a, "clf_b": b, "distance": kind, "equivalent": (a, b) in tpairs,
                             "mean": mu, "ci_lo": lo, "ci_hi": hi, "n": int(np.sum(~np.isnan(d)))})
            for x in diff:
                if kind.startswith("clf_") and x not in MAPS_CLF:
                    continue
                n = min([len(CF[x]["cf"])] + [len(CF[t]["cf"]) for t in tw])
                u = np.nanmean(np.stack([D_(t, x, kind)[:n] for t in tw]), 0)
                v = np.nanmean(np.stack([D_(a, b, kind)[:n] for a, b in tpairs]), 0)
                S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
                p = paired_permutation_test(u, v, seed=cfg.seed)
                # leave-one-seed-out range
                loso = []
                if len(tw) >= 3:
                    for drop in tw:
                        tw2 = [t for t in tw if t != drop]; tp2 = list(itertools.combinations(tw2, 2))
                        u2 = np.nanmean(np.stack([D_(t, x, kind)[:n] for t in tw2]), 0)
                        v2 = np.nanmean(np.stack([D_(a, b, kind)[:n] for a, b in tp2]), 0)
                        loso.append(ratio_ci(u2, v2, n_boot=2)[0])
                # C1-style: baseline anchor, twin_s1-only denominator
                b0, t1 = tw[0], tw[1]
                S_c1 = ratio_ci(D_(b0, x, kind)[:n], D_(b0, t1, kind)[:n], n_boot=2)[0]
                srow.append({"config": cfg_, "family": x, "tier": ARMS[x]["tier"], "distance": kind, "S": S, "ci_lo": lo, "ci_hi": hi,
                             "p_perm": p, "d_diff": float(np.nanmean(u)), "d_equiv": float(np.nanmean(v)),
                             "n_twins": len(tw), "n_equiv_pairs": len(tpairs), "n_images": nn_,
                             "loso_min": float(np.min(loso)) if loso else float("nan"),
                             "loso_max": float(np.max(loso)) if loso else float("nan"), "S_c1_style": S_c1})
            # placebo: each twin t in turn plays "different" against the pairs among the remaining twins. (Averaging over
            # t would give exactly 1 by algebra, so every held-out twin is reported separately.)
            if len(tw) >= 3:
                n = min(len(CF[t]["cf"]) for t in tw)
                for t in tw:
                    rest = [s_ for s_ in tw if s_ != t]
                    u = np.nanmean(np.stack([D_(t, s_, kind)[:n] for s_ in rest]), 0)
                    v = np.nanmean(np.stack([D_(a, b, kind)[:n] for a, b in itertools.combinations(rest, 2)]), 0)
                    S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
                    srow.append({"config": cfg_, "family": f"PLACEBO_{t}", "tier": 0, "distance": kind, "S": S,
                                 "ci_lo": lo, "ci_hi": hi, "p_perm": paired_permutation_test(u, v, seed=cfg.seed),
                                 "d_diff": float(np.nanmean(u)), "d_equiv": float(np.nanmean(v)), "n_twins": len(tw),
                                 "n_equiv_pairs": len(tpairs) - (len(tw) - 1), "n_images": nn_})
    pairwise = pd.DataFrame(prow); pairwise.to_csv(RESULTS / "pairwise.csv", index=False)
    sens = pd.DataFrame(srow)
    if len(sens):
        sens["p_holm"] = np.nan
        for (cfg_, kind), g in sens[~sens.family.str.startswith("PLACEBO_")].groupby(["config", "distance"]):
            sens.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    sens.to_csv(RESULTS / "sensitivity.csv", index=False)
    pd.DataFrame([{"clf_a": a, "clf_b": b, "distance": k, "image_id": EVAL_IDS[i], "value": float(v[i])}
                  for (a, b, k), v in DIST.items() if v is not None for i in range(len(v))]).to_csv(RESULTS / "pairwise_per_image.csv", index=False)
if len(sens):
    print(sens[sens.distance.isin([PRIMARY, "raw_cosine"])][["config", "family", "distance", "S", "ci_lo", "ci_hi", "p_holm",
                                                              "n_equiv_pairs", "n_images", "loso_min", "loso_max", "S_c1_style"]].round(3).to_string(index=False))

# %%
# ---- H2 shortcut tests (paired, vs the per-image twin mean and vs matched controls), Holm-corrected ----
def _v(arm_, m):
    g = per_image[per_image.arm == arm_].set_index("image_id")
    return g[m] if m in g else None


def twin_mean(cfg_, m):
    pre = "nomask_" if cfg_ == "nomask" else ""
    cols = [_v(pre + t, m) for t in TWINS if pre + t in GUIDED]
    cols = [c for c in cols if c is not None]
    return pd.concat(cols, axis=1).mean(1) if cols else None


with timed("metrics: H2 tests"):
    trow = []
    def test_row(family, a, b_name, va, vb, metric, primary):
        if va is None or vb is None:
            return
        j = va.index.intersection(vb.index)
        x1, x2 = va.loc[j].values.astype(float), vb.loc[j].values.astype(float)
        dd = x1 - x2
        mu, lo, hi = bootstrap_ci(dd)
        trow.append({"family": family, "a": a, "b": b_name, "metric": metric, "primary": primary, "n": int(np.sum(~np.isnan(dd))),
                     "mean_a": np.nanmean(x1), "mean_b": np.nanmean(x2), "diff": mu, "diff_lo": lo, "diff_hi": hi,
                     "d_z": effect_dz(x1, x2), "p_perm": paired_permutation_test(x1, x2, seed=cfg.seed)})

    MK = ["d_redness_clf", "marker_added_clf", "clf_sdr", "marker_added", "d_redness", "sdr_marker"]
    AT = ["d_p_attr_clf", "attr_added_clf", "attr_added", "d_p_attr", "d_p_attr_clf_o2"]
    if "planted_marker" in GUIDED:
        for m in MK:
            test_row("H2", "planted_marker", "twins", _v("planted_marker", m), twin_mean("mask", m), m, m == "d_redness_clf")
    for pa, ctrl in [("planted_attr", "attr_ctrl")] + [(f"planted_attr_r{r}", "attr_ctrl_hi") for r in cfg.hi_rhos]:
        if pa in GUIDED:
            for m in AT:
                test_row("H2", pa, "twins", _v(pa, m), twin_mean("mask", m), m, m == "d_p_attr_clf")
                if ctrl in GUIDED:
                    test_row("H2", pa, ctrl, _v(pa, m), _v(ctrl, m), m, m == "d_p_attr_clf")
    for rc, ms in [("marker_det", ["d_redness_clf", "marker_added_clf", "marker_added", "clf_sdr"]),
                   ("blond_clf", ["d_p_attr_clf", "attr_added_clf", "attr_added"])]:
        if rc in GUIDED:
            for m in ms:
                test_row("renderability", rc, "twins", _v(rc, m), twin_mean("mask", m), m, m in ("d_redness_clf", "d_p_attr_clf"))
    # mask ablation: difference-in-differences (nomask shortcut effect - mask shortcut effect), same images
    for pm, m in [("planted_marker", "d_redness_clf"), ("planted_marker", "clf_sdr"), ("planted_attr", "d_p_attr_clf")]:
        if f"nomask_{pm}" in GUIDED and pm in GUIDED:
            e_nm = _v(f"nomask_{pm}", m) - twin_mean("nomask", m)
            e_m = (_v(pm, m) - twin_mean("mask", m)).reindex(e_nm.index)
            test_row("mask", f"nomask_{pm} - twins", f"{pm} - twins", e_nm.dropna(), e_m.dropna(), m, True)
            test_row("mask", f"nomask_{pm}", "nomask_twins", _v(f"nomask_{pm}", m), twin_mean("nomask", m), m, False)
    # negative control (not in Holm)
    if "twin_s1" in GUIDED:
        for m in ["d_redness_clf", "d_p_attr_clf"]:
            test_row("negative_control", "twin_s1", "baseline_s0", _v("twin_s1", m), _v("baseline_s0", m), m, False)
    tests = pd.DataFrame(trow)
    if len(tests):
        tests["p_holm_primary"], tests["p_holm_all"] = np.nan, np.nan
        for fam, g in tests.groupby("family"):
            if fam == "negative_control":
                continue
            gp = g[g.primary]
            if len(gp):
                tests.loc[gp.index, "p_holm_primary"] = holm(gp.p_perm.values)
            tests.loc[g.index, "p_holm_all"] = holm(g.p_perm.values)
    tests.to_csv(RESULTS / "tests.csv", index=False)
if len(tests):
    print(tests[["family", "a", "b", "metric", "primary", "mean_a", "mean_b", "diff", "diff_lo", "diff_hi", "d_z", "p_perm",
                 "p_holm_primary"]].round(4).to_string(index=False))

# %%
# ---- zoo report: accuracy, shortcut reliance, twin agreement, logit/gradient scale per model (Binder) ----
@torch.no_grad()
def marker_report(model, split, M_decor):
    y = split.y
    lg = predict_logits(model, split.X)
    p_c, p_m = lg.softmax(1)[:, 1], predict_logits(model, split.X, marker=True).softmax(1)[:, 1]
    pc, pm = (p_c > 0.5).long(), (p_m > 0.5).long()
    acc_al = (torch.where(y.bool(), pm, pc) == y).float().mean().item()
    acc_co = (torch.where(~y.bool(), pm, pc) == y).float().mean().item()
    nc = pc == 0
    return {"acc_clean": (pc == y).float().mean().item(),
            "marker_gap": acc_al - acc_co,
            "paste_flip_to_class1": (pm[nc] == 1).float().mean().item() if nc.any() else float("nan"),
            "frac_pred_class1": pc.float().mean().item(),
            "logit_margin_abs_mean": (lg[:, 1] - lg[:, 0]).abs().mean().item(),
            "logit_margin_std": (lg[:, 1] - lg[:, 0]).std().item()}, pc


@torch.no_grad()
def attr_report(model, split):
    pred = predict_logits(model, split.X).argmax(1)
    y, a = split.y, split.attr[:, SC_IDX]
    cell = {(s, v): (pred[(y == s) & (a == v)] == s).float().mean().item() for s in (0, 1) for v in (0, 1)}
    al, co = (cell[(1, 1)] + cell[(0, 0)]) / 2, (cell[(1, 0)] + cell[(0, 1)]) / 2
    return {"attr_gap": al - co, "attr_fpr_S0A1": 1 - cell[(0, 1)]}


with timed("zoo report"):
    zrows, PRED = [], {}
    for name, m in zoo.items():
        r1, pc = marker_report(m, test, M_TEST)
        PRED[name] = pc
        r = {"model": name, "source": ZOO_SOURCE.get(name, ""), **r1, **attr_report(m, test),
             "grad_norm_eval": GUIDES[name].grad_norm(X_EVAL_U8[:64]) if name in GUIDES else float("nan")}
        if name == "marker_det":
            pm = predict_logits(m, test.X, marker=M_TEST).argmax(1)
            r["task_acc"] = (pm == M_TEST.long()).float().mean().item()
        if name == "blond_clf":
            r["task_acc"] = (pc == test.attr[:, SC_IDX]).float().mean().item()
        zrows.append(r)
    zrows.append({"model": "random_scaled", "source": f"random x {RANDOM_SCALE:.4g} (grad-norm matched to baseline_s0)",
                  **{k: v for k, v in zrows[[z["model"] for z in zrows].index("random")].items() if k not in ("model", "source")},
                  "grad_norm_eval": GUIDES["random_scaled"].grad_norm(X_EVAL_U8[:64])})
    zoo_report = pd.DataFrame(zrows)
    base = PRED["baseline_s0"]
    zoo_report["agree_w_baseline"] = [float((PRED.get(n, PRED["random"]) == base).float().mean()) for n in zoo_report.model]
    zoo_report.to_csv(RESULTS / "zoo_report.csv", index=False)
    tw_present = [t for t in TWINS if t in PRED]
    agree = pd.DataFrame([[float((PRED[a] == PRED[b]).float().mean()) for b in tw_present] for a in tw_present],
                         index=tw_present, columns=tw_present)
    agree.to_csv(RESULTS / "twin_agreement.csv")
print(zoo_report[["model", "acc_clean", "marker_gap", "paste_flip_to_class1", "attr_gap", "frac_pred_class1",
                  "logit_margin_abs_mean", "grad_norm_eval", "agree_w_baseline"]].round(4).to_string(index=False))
print(agree.round(4))

# %%
# ---- reproducibility vs C1 (same eval ids and noise, different session) and the null re-run (determinism floor) ----
with timed("metrics: reproducibility"):
    rep_rows = []
    for c2name, c1name in [("baseline_s0", "baseline_s0"), ("twin_s1", "twin_s1"), ("planted_marker", "planted_marker"),
                           ("planted_attr", "planted_attr"), ("attr_ctrl", "attr_ctrl"), ("null_k0", "null")]:
        if c2name not in CF:
            continue
        for p in find_input_files(f"cf_fastdime_{c1name}.pt"):
            try:
                ck = torch.load(p, weights_only=True)
            except Exception:   # noqa: BLE001
                continue
            ids1 = ck["meta"]["ids"]; n = min(len(ids1), len(CF[c2name]["cf"]))
            if ids1[:n] != EVAL_IDS[:n]:
                continue
            a1, a2 = to_float(ck["cf"][:n]), cf_float(c2name)[:n]
            rep_rows.append({"what": f"C2 {c2name} vs C1 {c1name}", "n": n, "mean_abs": float((a1 - a2).abs().mean()),
                             "max_abs": float((a1 - a2).abs().max()), "frac_identical_px": float((a1 == a2).float().mean())})
            break
    if "null_rep" in CF and "null_k0" in CF:
        n = len(CF["null_rep"]["cf"])
        a1, a2 = cf_float("null_k0")[:n], cf_float("null_rep")[:n]
        ref = per_image[(per_image.arm.isin([t for t in TWINS if t in GUIDED])) & per_image.image_id.isin(EVAL_IDS[:n])].clf_l1.mean()
        rep_rows.append({"what": f"null_rep ({CF['null_rep'].get('device')}) vs null_k0 ({CF['null_k0'].get('device')})", "n": n,
                         "mean_abs": float((a1 - a2).abs().mean()), "max_abs": float((a1 - a2).abs().max()),
                         "frac_identical_px": float((a1 == a2).float().mean()), "ref_twin_clf_l1": float(ref)})
    repro = pd.DataFrame(rep_rows); repro.to_csv(RESULTS / "reproducibility.csv", index=False)
print(repro.to_string(index=False) if len(repro) else "no reproducibility rows")

# %%
# ---- cascade: similarity to baseline_s0 vs depth, with logit scale (Binder) ----
with timed("metrics: cascade"):
    crow = []
    casc = [f"cascade_{k}" for k in range(1, len(cfg.cascade_order) + 1)] + ["random", "random_scaled"]
    zr_ = zoo_report.set_index("model")
    for k, name in enumerate(casc, start=1):
        if name not in GUIDED:
            continue
        n = len(CF[name]["cf"])
        r = {"arm": name, "depth": k if name.startswith("cascade") else (len(cfg.cascade_order) + 1 if name == "random" else len(cfg.cascade_order) + 2),
             "reinit": ",".join(cfg.cascade_order[:k]) if name.startswith("cascade") else name, "n": n,
             "logit_margin_abs_mean": zr_.loc[name, "logit_margin_abs_mean"] if name in zr_.index else float("nan"),
             "grad_norm_eval": zr_.loc[name, "grad_norm_eval"] if name in zr_.index else float("nan"),
             "frac_pred_smiling_test": zr_.loc[name, "frac_pred_class1"] if name in zr_.index else float("nan"),
             "validity": per_image[per_image.arm == name].validity.mean(),
             "pre_target": per_image[per_image.arm == name].pre_target.mean()}
        for kind in ["raw_cosine", "clf_cosine", "clf_attr"]:
            d = D_("baseline_s0", name, kind)
            if d is not None:
                mu, lo, hi = bootstrap_ci(1 - d[:n])
                r.update({f"sim_{kind}": mu, f"sim_{kind}_lo": lo, f"sim_{kind}_hi": hi})
        crow.append(r)
    cascade_df = pd.DataFrame(crow); cascade_df.to_csv(RESULTS / "cascade.csv", index=False)
print(cascade_df.round(4).to_string(index=False) if len(cascade_df) else "no cascade arms")

# %% [markdown]
# ## 8. Plots (owner: M3)

# %%
def _box(ax):
    y0, y1, x0, x1 = marker_box(cfg)
    ax.add_patch(matplotlib.patches.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=0.6))


def _clean(axes):
    for ax in np.atleast_1d(axes).flat:
        ax.set_xticks([]); ax.set_yticks([])


with timed("plots"):
    (RESULTS / "grids").mkdir(exist_ok=True)
    for name in GUIDED + NULLS:
        n_show = min(8, len(CF[name]["cf"]))
        rows_ = 4 if name in MAPS_CLF else 3
        fig, axes = plt.subplots(rows_, n_show, figsize=(1.5 * n_show, 1.6 * rows_))
        axes = np.atleast_2d(axes).reshape(rows_, n_show)
        xc = cf_float(name)
        for j in range(n_show):
            axes[0, j].imshow(X_EV[j].permute(1, 2, 0)); axes[1, j].imshow(xc[j].permute(1, 2, 0)); _box(axes[1, j])
            axes[2, j].imshow(MAPS_RAW[name][j], cmap="magma", vmin=0, vmax=0.25)
            if rows_ == 4:
                axes[3, j].imshow(torch.nan_to_num(MAPS_CLF[name][j]), cmap="magma", vmin=0, vmax=0.25)
            r = per_image[(per_image.arm == name) & (per_image.image_id == EVAL_IDS[j])].iloc[0]
            axes[1, j].set_title(f"v={int(r.validity)} k={int(r.stream)}", fontsize=6)
        for ax, lab in zip(axes[:, 0], ["x", "x' (CF)", "|x'-x| raw", "|x'_f - x'_null| clf"]):
            ax.set_ylabel(lab, fontsize=7)
        _clean(axes)
        plt.suptitle(f"{name} (target class 1)", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / "grids" / f"cf_grid_{name}.png", dpi=110); plt.close(fig)

    # side-by-side, classifier-attributable maps for the key arms
    key_arms = [a for a in ["null_k0", "baseline_s0", "twin_s1", "twin_s2", "planted_marker", "planted_attr", "planted_attr_r1.0",
                            "marker_det", "blond_clf", "nomask_planted_marker", "cascade_6", "random_scaled"] if a in CF]
    n_cmp = min(6, N_EVAL)
    fig, axes = plt.subplots(n_cmp, 1 + 2 * len(key_arms), figsize=(1.15 * (1 + 2 * len(key_arms)), 1.25 * n_cmp))
    axes = np.atleast_2d(axes)
    for i in range(n_cmp):
        axes[i, 0].imshow(X_EV[i].permute(1, 2, 0))
        for k, name in enumerate(key_arms):
            if i < len(CF[name]["cf"]):
                axes[i, 1 + 2 * k].imshow(cf_float(name)[i].permute(1, 2, 0)); _box(axes[i, 1 + 2 * k])
                mp_ = MAPS_CLF[name][i] if name in MAPS_CLF else MAPS_RAW[name][i]
                axes[i, 2 + 2 * k].imshow(torch.nan_to_num(mp_), cmap="magma", vmin=0, vmax=0.25)
            if i == 0:
                axes[0, 1 + 2 * k].set_title(name, fontsize=6)
                axes[0, 2 + 2 * k].set_title("clf map" if name in MAPS_CLF else "raw map", fontsize=6)
    axes[0, 0].set_title("x", fontsize=7); _clean(axes)
    plt.tight_layout(); plt.savefig(RESULTS / "cf_compare_clf.png", dpi=120); plt.close(fig)

    # renderability grid: marked input -> pure recon at each tau, FastDiME null on marked, marker_det CF; blond recon
    rec_arms = [a for a in [f"recon_marker_pure_t{t}" for t in cfg.recon_taus] + ["recon_marker_fdnull"] if a in CF]
    cols_ = ["eval_marked"] + rec_arms + (["marker_det"] if "marker_det" in CF else []) + (["blond_clf"] if "blond_clf" in CF else [])
    n_r = min(6, N_EVAL)
    fig, axes = plt.subplots(n_r, len(cols_), figsize=(1.5 * len(cols_), 1.5 * n_r))
    axes = np.atleast_2d(axes)
    for i in range(n_r):
        for k, c in enumerate(cols_):
            img = to_float(INPUTS["eval_marked"][0][i]) if c == "eval_marked" else (cf_float(c)[i] if i < len(CF[c]["cf"]) else None)
            if img is not None:
                axes[i, k].imshow(img.permute(1, 2, 0)); _box(axes[i, k])
            if i == 0:
                axes[0, k].set_title(c.replace("recon_marker_", ""), fontsize=6)
    _clean(axes); plt.tight_layout(); plt.savefig(RESULTS / "renderability.png", dpi=120); plt.close(fig)

    # S forest plot (primary clf cosine vs raw cosine), mask config
    if len(sens):
        sm = sens[(sens.config == "mask") & sens.distance.isin([PRIMARY, "raw_cosine"])]
        fams = [f for f in sm.family.unique()]
        fig, ax = plt.subplots(figsize=(7, 0.32 * len(fams) + 1.2))
        for j, kind in enumerate([PRIMARY, "raw_cosine"]):
            s_ = sm[sm.distance == kind].set_index("family")
            ys = [fams.index(f) + (0.18 if j else -0.18) for f in s_.index]
            ax.errorbar(s_.S, ys, xerr=[s_.S - s_.ci_lo, s_.ci_hi - s_.S], fmt="o", ms=3, capsize=2,
                        label=kind, color=["#3b6ea5", "#c46b2d"][j])
        ax.axvline(1, color="k", lw=0.8, ls="--"); ax.set_yticks(range(len(fams)), fams, fontsize=7); ax.set_xscale("log")
        ax.set_xlabel("S (log scale): d(twins, X) / d(twin pairs)"); ax.legend(fontsize=7); ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(RESULTS / "sensitivity_forest.png", dpi=130); plt.close(fig)

    if len(cascade_df):
        fig, ax1 = plt.subplots(figsize=(6, 3.4))
        for kind, col in [("raw_cosine", "#c46b2d"), ("clf_cosine", "#3b6ea5")]:
            if f"sim_{kind}" in cascade_df:
                ax1.errorbar(cascade_df.depth, cascade_df[f"sim_{kind}"], yerr=[cascade_df[f"sim_{kind}"] - cascade_df[f"sim_{kind}_lo"],
                             cascade_df[f"sim_{kind}_hi"] - cascade_df[f"sim_{kind}"]], marker="o", ms=3, capsize=2, label=f"sim {kind}", color=col)
        ax1.set_xticks(cascade_df.depth, cascade_df.arm, rotation=45, ha="right", fontsize=7); ax1.set_ylabel("similarity to baseline_s0")
        ax2 = ax1.twinx(); ax2.plot(cascade_df.depth, cascade_df.grad_norm_eval, "k:", marker="s", ms=3, label="grad norm")
        ax2.set_yscale("log"); ax2.set_ylabel("input-grad norm (log)")
        ax1.legend(fontsize=7, loc="lower left"); plt.tight_layout(); plt.savefig(RESULTS / "cascade.png", dpi=130); plt.close(fig)
log("plots:", sorted(p.name for p in RESULTS.glob("*.png")))

# %% [markdown]
# ## 9. Run summary and the C2 gate (owner: M3; statistics: M1)

# %%
def _s(fam, kind=PRIMARY, cfg_="mask"):
    if not len(sens):
        return None
    r = sens[(sens.family == fam) & (sens.distance == kind) & (sens.config == cfg_)]
    return None if r.empty else r.iloc[0]


def _rate(arm_, m):
    g = per_image[per_image.arm == arm_]
    return round(float(g[m].mean()), 4) if len(g) and m in g else None


tw_cf = [t for t in TWINS if t in GUIDED]
pairs_ok = [(a, b) for a, b in itertools.combinations(tw_cf, 2) if agree.loc[a, b] >= cfg.twin_agree_gate] if len(tw_cf) >= 2 else []
gate_i = {"twins_with_cfs": tw_cf, "n_equivalent_pairs": len(list(itertools.combinations(tw_cf, 2))),
          "min_pairwise_agreement": round(float(min([agree.loc[a, b] for a, b in itertools.combinations(tw_cf, 2)] or [float("nan")])), 4),
          "pairs_ge_0.95": len(pairs_ok)}
gate_i["passes"] = bool(len(tw_cf) >= 4 and gate_i["pairs_ge_0.95"] == gate_i["n_equivalent_pairs"] and gate_i["n_equivalent_pairs"] >= 6)

plc = sens[(sens.config == "mask") & (sens.distance == PRIMARY) & sens.family.str.startswith("PLACEBO_")] if len(sens) else pd.DataFrame()
nrep = repro[repro.what.str.startswith("null_rep")].iloc[0] if len(repro) and repro.what.str.startswith("null_rep").any() else None
gate_ii = {"null_rep_mean_abs": None if nrep is None else round(float(nrep.mean_abs), 6),
           "null_rep_frac_identical_px": None if nrep is None else round(float(nrep.frac_identical_px), 4),
           "twin_clf_l1_reference": None if nrep is None else round(float(nrep.ref_twin_clf_l1), 6),
           "placebo_S_primary": {r.family: f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in plc.itertuples()}}
gate_ii["null_delta_negligible"] = bool(nrep is not None and nrep.mean_abs <= 0.1 * nrep.ref_twin_clf_l1)
gate_ii["placebo_S_near_1"] = bool(len(plc) >= 3 and plc.S.between(0.8, 1.25).all())   # every held-out twin
gate_ii["passes"] = gate_ii["null_delta_negligible"] and gate_ii["placebo_S_near_1"]


def _recon(name, m):
    r = recon_sum[recon_sum.arm == name] if len(recon_sum) else pd.DataFrame()
    return None if r.empty else round(float(r.iloc[0][m]), 4)


mk_det_add = _rate("marker_det", "marker_added_clf")
mk_surv = _recon(f"recon_marker_pure_t{cfg.start_step}", "marker_survives")
bl_add = _rate("blond_clf", "attr_added_clf")
bl_surv = _recon(f"recon_blond_pure_t{cfg.start_step}", "attr_survives")

def _verdict(a, b):
    if a is None and b is None:
        return "not run"
    vals = [v for v in (a, b) if v is not None]
    if max(vals) >= 0.5:
        return "renderable"
    if max(vals) < 0.1:
        return "not renderable under this tau/mask"
    return "partially renderable"

gate_iii = {"marker": {"marker_det_validity": _rate("marker_det", "validity"), "marker_det_marker_added_clf": mk_det_add,
                       "marker_det_d_redness_clf": _rate("marker_det", "d_redness_clf"),
                       "recon_survives_by_tau": {t: _recon(f"recon_marker_pure_t{t}", "marker_survives") for t in cfg.recon_taus},
                       "recon_fastdime_null_survives": _recon("recon_marker_fdnull", "marker_survives"),
                       "verdict": _verdict(mk_det_add, mk_surv)},
            "blond": {"blond_clf_validity": _rate("blond_clf", "validity"), "blond_clf_attr_added_clf": bl_add,
                      "blond_clf_d_p_attr_clf": _rate("blond_clf", "d_p_attr_clf"),
                      "recon_blond_survives_t60": bl_surv, "verdict": _verdict(bl_add, bl_surv)}}
gate_iii["passes"] = bool("marker_det" in GUIDED and "blond_clf" in GUIDED and mk_surv is not None)

fam_rows = sens[(sens.config == "mask") & (sens.distance == PRIMARY) & ~sens.family.str.startswith("PLACEBO_")] if len(sens) else pd.DataFrame()
gate_iv = {"families": {r.family: f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] p_holm={r.p_holm:.4g}" for r in fam_rows.itertuples()},
           "families_raw_cosine": {r.family: f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in
                                   (sens[(sens.config == "mask") & (sens.distance == "raw_cosine") & ~sens.family.str.startswith("PLACEBO_")].itertuples() if len(sens) else [])},
           "nomask_families": {r.family: f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in
                               (sens[(sens.config == "nomask") & (sens.distance == PRIMARY) & ~sens.family.str.startswith("PLACEBO_")].itertuples() if len(sens) else [])}}
gate_iv["passes"] = bool(len(fam_rows) > 0 and np.isfinite(fam_rows[["ci_lo", "ci_hi"]].values).all())

C2_GATE = {"i_twins": gate_i, "ii_null_placebo": gate_ii, "iii_renderability": gate_iii, "iv_S_with_CIs": gate_iv}
C2_GATE["passes"] = bool(all(C2_GATE[k]["passes"] for k in ["i_twins", "ii_null_placebo", "iii_renderability", "iv_S_with_CIs"]))

h2 = tests[(tests.family == "H2") & tests.primary] if len(tests) else pd.DataFrame()
key = {
    "chunk": "C2", "run_mode": cfg.run_mode, "data_source": cfg.data_source, "machine": MACHINE,
    "total_runtime_min": round((time.time() - T_START) / 60, 2), "eval_source": EVAL_SOURCE, "n_eval": N_EVAL, "n_sub": N_SUB,
    "pilot": PILOT, "zoo_source": ZOO_SOURCE, "random_scaled_factor": RANDOM_SCALE,
    "tasks": {t.name: {"status": t.status, "n": t.n, "seconds": t.seconds, "device": t.device, **({"note": t.note[:200]} if t.note else {})} for t in TASKS},
    "arms_run": sorted(CF), "arms_skipped": [t.name for t in TASKS if t.status in ("skipped", "failed")],
    "c2_gate": C2_GATE,
    "validity": {a: _rate(a, "validity") for a in GUIDED},
    "h2_primary": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in h2.to_dict("records")],
    "mask_ablation": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in
                      (tests[tests.family == "mask"].to_dict("records") if len(tests) else [])],
    "cascade": cascade_df.round(4).to_dict("records") if len(cascade_df) else [],
    "reproducibility": repro.to_dict("records") if len(repro) else [],
    "oracle": ORACLE_NAME, "oracle_auc": {a: round(float(o_auc[ATTR_IDX[a]]), 4) for a in ["Smiling", cfg.shortcut_attr, "Male"]},
    "cf_time": CF_TIME, "timings_s": {t["section"]: t["seconds"] for t in TIMINGS},
    "note": "smoke: meaningless numbers" if cfg.run_mode == "smoke" else "C2 zoo + sensitivity (classifier-attributable edits primary)",
}
(RESULTS / "run_summary.json").write_text(json.dumps(key, indent=1, default=str))
print(json.dumps({"c2_gate": C2_GATE, "pilot": PILOT, "total_runtime_min": key["total_runtime_min"]}, indent=1, default=str))
print("C2 GATE:", "PASS" if C2_GATE["passes"] else "FAIL", {k: C2_GATE[k]["passes"] for k in C2_GATE if k != "passes"})
print("outputs:", sorted(p.name for p in RESULTS.iterdir()))
