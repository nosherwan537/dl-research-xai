# %% [markdown]
# # Gap C · C5 WP-C: more images for ACE and DiME, and ACE's edit-budget ablation (128 px, generator held fixed)
#
# **Why (C5 plan, `research/milestones/c5/DESIGN.md` §2 WP-C):** C3 ran ACE on 60 and DiME on 24 of C1's 250 eval images,
# their pre-registered minimums. FastDiME has 250. And C3 found that ACE *cannot* paint the red marker, but its PGD budget
# (50 steps × 1/255) caps any pixel change at ≈ 0.20, so "can't paint it" may be the budget, not the method (C3 RESULTS,
# threat 1).
#
# **This notebook** is C3's code (`notebooks/kaggle/c3_ace_dime`) with three changes:
# 1. **Ablation (runs first):** ACE with the step size doubled and quadrupled (`ace2`: 2/255, L∞ cap ≈ 0.39; `ace4`: 4/255,
#    L∞ cap ≈ 0.78; same 50 steps, same cost) on the first 60 images, for `baseline_s0`, `twin_s1`, `twin_s2`,
#    `planted_marker`, `planted_attr_r1.0`, `marker_det`, `blond_clf`. Official ACE (`ace`, 1/255) comes from C3.
# 2. **Extension:** ACE's C3 tier-1 arms 60 → 250 images, then DiME's tier-1 arms 24 → 100. C3's CFs are reused (frozen
#    dataset `gapc-c3-run1`) and only the new images are generated. Noise is seeded per image, so the result equals one
#    long run.
# 3. **FastDiME guidance ablation (tier 1 too):** FastDiME (C2's code, same DDPM and chain) at a *fixed* λ_c ∈ {8, 15, 30,
#    60} (`fd8` … `fd60`; C2's official run escalates 8 → 10 → 15), same arms, first 60 images, noise stream 0, matched
#    null = C2's `null_k0`. Images where C2 stopped at λ_c = 8 must reproduce exactly in `fd8` (a built-in check).
# 4. **Resumable:** every arm is saved every `ext_chunk` images. A session that runs out of time leaves `partial` arms; the
#    next session (with this run's output attached as a dataset) continues where it stopped.
#
# C3's other arms (`random*`, `planted_attr`, `attr_ctrl*`, cascade) are reused at their C3 size.
#
# **WP-C gate** (`run_summary.json → wpc_gate`):
# - (i) ablation: `ace2`, `ace4` and `fd8` … `fd60` have all 7 arms on ≥ 60 images, and `ablation.csv` reports S,
#   validity, marker created, L∞ used and LPIPS per setting;
# - (ii) every leave-one-twin-out placebo S (primary distance) in [0.8, 1.25] for `ace`, `dime` and every ablation method;
# - (iii) extension progress: n per arm in `tasks.csv` (target ACE 250, DiME 100). Partial is allowed; it continues next session;
# - (iv) consistency: on C3's images the reused CFs are byte-identical to C3's (`extension_check.csv`).
#
# | § | Section |
# |---|---|
# | 1–5 | Setup, data, zoo, oracle, ACE and DiME (as C3; ACE takes a per-arm step size) |
# | 6 | Arms, pilot, chunked resumable scheduler |
# | 7 | Metrics (as C3, plus the `ace2`/`ace4` methods) |
# | 7b | Ablation table + extension check |
# | 8 | Plots |
# | 9 | Run summary + WP-C gate |

# %% [markdown]
# ## 1. Setup (owner: M3)

# %%
import os, sys, io, gc, shutil, subprocess, time, math, copy, random, json, itertools, warnings, hashlib, platform, threading, traceback
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must precede CUDA init)
from dataclasses import dataclass, asdict, field
from pathlib import Path
from contextlib import contextmanager

RUN_MODE = os.environ.get("RUN_MODE", "kaggle")
# METRICS_ONLY=1: generate nothing; reuse every arm's CFs from an attached C3/C5 output (results/cf/<method>__<arm>.pt) and
# recompute the metrics. C2 lesson: a crash after the generation must not cost the GPU hours a second time.
METRICS_ONLY = os.environ.get("METRICS_ONLY", "0") == "1"
assert RUN_MODE in ("smoke", "kaggle"), RUN_MODE
ON_KAGGLE = Path("/kaggle/input").exists() and Path("/kaggle/working").exists()
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c5wpc")).resolve()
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
    cache_dir: str = "/tmp/c5_cache" if ON_KAGGLE else str(WORK_DIR / "cache")
    image_size: int = 128
    target_attr: str = "Smiling"
    decode_procs: int = os.cpu_count() or 2
    decode_threads: int = 32
    # C0/C1/C2 training recipes: used to recompute the fingerprints (and to retrain a model only if its checkpoint is missing)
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
    shortcut_attr: str = "Blond_Hair"
    attr_rho: float = 0.95
    attr_n_train: int = 30_000
    attr_epochs: int = 8
    attr_sample_seed: int = 11
    n_test_cell: int = 1000
    new_twin_seeds: tuple = (2, 3, 4)
    hi_rhos: tuple = (0.99, 1.0)
    hi_n_train: int = 30_000
    hi_sample_seed: int = 21
    mdet_epochs: int = 3
    mdet_flag_seed: int = 99
    blond_epochs: int = 8
    cascade_order: tuple = ("fc", "layer4", "layer3", "layer2", "layer1", "stem")
    random_seed: int = 1234
    # eval set and budget: every arm runs on a prefix of C1's 250-image eval set, in C1's order
    n_eval_max: int = 250
    n_ace_max: int = 250               # C5: extension targets
    n_dime_max: int = 100
    ext_chunk_ace: int = 20            # save every this many images (resume point)
    ext_chunk_dime: int = 10
    abl_steps: tuple = (2.0 / 255, 4.0 / 255)   # ACE ablation: PGD step sizes (official 1/255 comes from C3)
    abl_n: int = 60
    fd_scales: tuple = (8.0, 15.0, 30.0, 60.0)  # FastDiME ablation: fixed λ_c (C2's FastDiME chain = DiME's respacing/τ)
    fd_warmup_step: int = 30           # C2 FastDiME: mask after this many steps
    fd_dilation: int = 5
    fd_mask_threshold: float = 0.15
    fd_batch: int = 10
    abl_arms: tuple = ("baseline_s0", "twin_s1", "twin_s2", "planted_marker", "planted_attr_r1.0", "marker_det", "blond_clf")
    n_ace_sub: int = 100               # tier-3 ACE cascade arms
    n_rep: int = 30                    # ACE baseline_s0 re-run on the other GPU (determinism check)
    n_recon_blond: int = 100
    pilot_n: int = 2
    kernel_budget_s: float = float(os.environ.get("KERNEL_BUDGET_S", 11.5 * 3600))
    reserve_s: float = float(os.environ.get("RESERVE_S", 2700))   # metrics + plots + safety after the CF deadline
    n_workers: int = int(os.environ.get("N_WORKERS", "0"))        # 0 = one per GPU (smoke: 2 CPU threads)
    # the shared DDPM: DiME's CelebA model (ACE's README uses the same weights, guillaumejs2403/DiME)
    noise_seed: int = 4
    ddpm_flags: dict = field(default_factory=lambda: dict(
        image_size=128, attention_resolutions="32,16,8", class_cond=False, diffusion_steps=500, learn_sigma=True,
        noise_schedule="linear", num_channels=128, num_heads=4, num_res_blocks=2, resblock_updown=True, use_fp16=True,
        use_scale_shift_norm=True))
    # ACE: scripts/celeba-attack.sh @6684b93
    ace_respacing: str = "50"
    ace_time_fraction: float = 0.1
    ace_iters: int = 50
    ace_step: float = 1.0 / 255
    ace_eps: float = 255.0 / 255
    ace_l1: float = 0.001
    ace_bce_weight: float = 1.0 / 3    # the official BCEWithLogitsLoss is a mean over a batch of 3
    ace_stochastic: bool = True
    ace_inpaint: float = 0.15
    ace_dilation: int = 15
    ace_batch: int = 4                 # halved on CUDA OOM; results do not depend on it (per-image noise and loss weight)
    # DiME: README CelebA command @3267bbf
    dime_respacing: str = "200"
    dime_start_step: int = 60
    classifier_scales: tuple = (8.0, 10.0, 15.0)
    l_perc: float = 30.0
    l_perc_layer: int = 18
    l1: float = 0.05
    use_logits: bool = True
    dime_batch: int = 5
    # stats
    n_boot: int = 2000
    n_perm: int = 5000
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        if self.run_mode == "smoke":   # tiny CPU run; the training recipe matches C2's smoke mode (checkpoints reusable)
            self.image_size, self.marker_size = 32, 4
            self.c0_n_train, self.c0_epochs, self.batch_size, self.lr = 768, 2, 64, 1e-3
            self.attr_n_train, self.attr_epochs, self.n_test_cell = 600, 2, 40
            self.hi_n_train, self.mdet_epochs, self.blond_epochs = 400, 1, 1
            self.n_eval_max, self.n_ace_max, self.n_dime_max, self.abl_n = 8, 8, 6, 4
            self.ext_chunk_ace, self.ext_chunk_dime = 3, 2
            self.fd_warmup_step, self.fd_batch = 3, 4
            self.n_ace_sub, self.n_rep, self.n_recon_blond, self.pilot_n = 4, 2, 4, 1
            self.ace_respacing, self.ace_iters, self.ace_batch = "20", 3, 2
            self.dime_respacing, self.dime_start_step, self.dime_batch = "20", 6, 2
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
# - **Eval set = C1's 250 images** in C1's order (`results/eval_set.csv` of the C1 kernel): not smiling, not blond,
#   unmarked, and every C1 core classifier predicts "not smiling". ACE runs on the first `n_ace` images and DiME on the
#   first `n_dime`, so every comparison is paired across classifiers **and** across methods. FastDiME (C2) used the same
#   images, and DiME starts from the same noisy image z_τ as FastDiME (same initial noise stream).
# - `test_dec` (the decorrelated test set) is used for the oracle AUC check and, in smoke mode, the eval selection.
# - No training images are decoded unless a checkpoint is missing (then the C2 recipe retrains it).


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
# Every model is C2's, found by fingerprint in the C0/C1 kernel outputs and the frozen C2 dataset (`gapc-c2-run1`). If a
# checkpoint is missing, the same recipe retrains it (logged loudly).
#
# | Model | Role |
# |---|---|
# | `baseline_s0`, `twin_s1`–`twin_s4` | seed twins: the denominator of S |
# | `planted_marker` | off-manifold shortcut (red 8×8 marker, ρ = 0.99) |
# | `planted_attr` (ρ 0.95), `planted_attr_r0.99`, `planted_attr_r1.0` | on-manifold shortcut (Blond_Hair) |
# | `attr_ctrl`, `attr_ctrl_hi` | matched ρ = 0.5 controls |
# | `marker_det`, `blond_clf` | renderability: can flip only through the marker / blondness |
# | `cascade_1…6`, `random`, `random_scaled` | randomisation arm (supporting evidence only) |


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
zoo: dict = {}            # name -> model on DEVICES[0] (eval / metrics copy)
with timed("zoo: load checkpoints (C0/C1 kernels, C2 dataset)"):
    for n in SPECS:
        if n in FOUND:
            zoo[n] = load_ckpt_model(FOUND[n][1], DEVICES[0]); ZOO_SOURCE[n] = f"loaded {FOUND[n][0]}"
    MISSING = [n for n in SPECS if n not in zoo]
    if MISSING:
        print("!" * 100 + f"\n[zoo] checkpoints missing -> retraining synchronously with the C2 recipe: {MISSING}\n"
              "      (on Kaggle: attach the dataset nosherwantahir/gapc-c2-run1 and the C0/C1 kernels)\n" + "!" * 100)
        for n in MISSING:
            zoo[n] = train_spec(n, DEVICES[0]).to(DEVICES[0]).eval()
            ZOO_SOURCE[n] = "retrained (C3 fallback)"
log("zoo:", sorted(zoo))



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
# ## 5. ACE and DiME with the generator held fixed (owner: M3)
# Both use the C1/C2 generator: DiME's CelebA DDPM (UNet and `SpacedDiffusion` unmodified from DiME @ `3267bbf`, MIT;
# ACE @ `6684b93` ships byte-identical diffusion code). There is one UNet per GPU, shared by two respaced chains (ACE: 50
# steps; DiME: 200 steps). Full derivation: DESIGN §1–3.
#
# **ACE** (re-implementation of `main.py::filter_fn` and `core/attacks_and_models.py::{JointClassifierDDPM, PGD}`, MIT):
# 1. pre-explanation x_adv: PGD (50 iterations, step 1/255, ε = 1) on BCE(logit, target) through 5 stochastic DDPM steps
#    from respaced step 4 of 50 (t ≈ 40/500), plus 0.001·‖x − x_adv‖₁. The gradient flows through the 5 UNet calls;
# 2. mask: Σ_c |x − x_adv| / max, dilated 15 × 15; pixels below 0.15 are kept;
# 3. explanation: noise x_adv to the same step, run 5 stochastic steps with RePaint inpainting of the kept pixels, then
#    paste x back outside the mask.
#
# **DiME** (re-implementation of `core/sample_utils.py::{get_DiME_iterative_sampling, clean_class_cond_fn,
# dist_cond_fn}`): τ = 60 of 200 steps. At every step the class gradient and the perceptual gradient (both ÷ √ᾱ_t) are
# taken on x̂, a full stochastic unguided reverse run from z_t to 0; the L1 gradient is taken on z_t. λ_c escalates
# 8 → 10 → 15 from the same noisy start.
#
# **Deliberate changes (DESIGN §1–2):**
# - per-image seeded noise (common random numbers);
# - ACE's per-image BCE weight is fixed at 1/3 (the official mean over a batch of 3), so results do not depend on our
#   batch size;
# - DiME's λ_c retries share one noise stream, so a single `dime:null` (λ_c = 0, same machinery) matches every guided run.
#
# **Nulls:** ACE → the matched-mask filter null N_f = Filter(x; M_f; same filter noise), stored with each arm;
# `ace:null_filter` is the unmasked filter of x (an SDEdit reconstruction, "generator only"). DiME → `dime:null`.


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


# %%
class GuidedClassifier:
    """Binary interface: logit = f(x01)[1] - f(x01)[0], times an optional scale k (Binder control). Keeps one model copy
    per device (lazily) so several GPU workers can guide with the same classifier."""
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

    def logit_m11(self, x, clamp: bool = True):
        """x in [-1, 1]. clamp=True as DiME's/FastDiME's classifier wrapper; ACE's Normalizer does not clamp."""
        x01 = (x + 1) / 2
        lg = self.model_on(x.device)(x01.clamp(0, 1) if clamp else x01).float()
        return (lg[:, 1] - lg[:, 0]) * self.scale

    @torch.no_grad()
    def logit01(self, X, bs=256, device=None):
        device = device or DEVICES[0]
        out = []
        for i in range(0, len(X), bs):
            out.append(self.logit_m11(to_float(X[i:i + bs]).to(device) * 2 - 1).cpu())
        return torch.cat(out)

    def grad_norm(self, X, device=None, bs=32):
        """Mean L2 norm of d logit / d x (x in [-1,1]) over X."""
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


@torch.enable_grad()
def class_grad(clf: GuidedClassifier, x_t, y, s):
    x_in = x_t.detach().requires_grad_(True)
    logits = clf.logit_m11(x_in)
    y = y.float()
    sel = y * logits - (1 - y) * logits
    sel = -sel if cfg.use_logits else -F.logsigmoid(sel)
    return torch.autograd.grad((sel * s).sum(), x_in)[0]


@torch.no_grad()
def generate_mask(x1, x2, dilation):
    x1, x2 = (x1 + 1) / 2, (x2 + 1) / 2
    mask = (x1 - x2).abs().sum(dim=1, keepdim=True)
    mask = mask / mask.view(mask.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1).clamp_min(1e-12)
    return mask, F.max_pool2d(mask, dilation, stride=1, padding=(dilation - 1) // 2)


# %%
sys.path.insert(0, str(DIME_SRC))
from core.script_util import create_gaussian_diffusion, diffusion_defaults
from core.gaussian_diffusion import _extract_into_tensor
import core.nn as _dime_nn
sys.path.remove(str(DIME_SRC))


def _ckpt_backward(ctx, *output_grads):
    """DiME's CheckpointFunction.backward (the attention blocks always checkpoint), asking autograd only for parameters
    that require grad. Our UNet is frozen, so the original call fails when ACE backpropagates to the input; ACE's own
    code never freezes the UNet. Same values, same memory saving."""
    ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]
    with torch.enable_grad():
        out = ctx.run_function(*[x.view_as(x) for x in ctx.input_tensors])
    want = [p for p in ctx.input_params if p.requires_grad]
    grads = torch.autograd.grad(out, ctx.input_tensors + want, output_grads, allow_unused=True)
    g_in, g_par = list(grads[:len(ctx.input_tensors)]), iter(grads[len(ctx.input_tensors):])
    g_all = [next(g_par) if p.requires_grad else None for p in ctx.input_params]
    del ctx.input_tensors, ctx.input_params, out
    return (None, None) + tuple(g_in) + tuple(g_all)


_dime_nn.CheckpointFunction.backward = staticmethod(_ckpt_backward)
ACE_STEPS = int(cfg.ace_time_fraction * int(cfg.ace_respacing))
assert ACE_STEPS >= 1 and cfg.ace_stochastic


class Gen:
    """Fixed generator on one device: the DiME CelebA UNet (fp16 on GPU) with two respaced chains (ACE, DiME), plus the
    VGG-19 perceptual loss (DiME)."""
    def __init__(self, device):
        self.device = device
        flags = {**model_and_diffusion_defaults(), **cfg.ddpm_flags, "timestep_respacing": cfg.dime_respacing}
        with _INIT_LOCK:
            set_seed(0)
            self.unet, self.d_dime = create_model_and_diffusion(**flags)
        self.d_ace = create_gaussian_diffusion(
            steps=flags["diffusion_steps"], learn_sigma=flags["learn_sigma"], noise_schedule=flags["noise_schedule"],
            use_kl=flags["use_kl"], predict_xstart=flags["predict_xstart"], rescale_timesteps=flags["rescale_timesteps"],
            rescale_learned_sigmas=flags["rescale_learned_sigmas"], timestep_respacing=cfg.ace_respacing)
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


# ---------------------------------------------------------------- ACE
def _ace_gens(keys, *tag):
    return [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "ace", *tag)) for k in keys]


def ace_joint_logit(G: Gen, clf, x01, gens):
    """ACE's JointClassifierDDPM.forward with per-image noise: noise x01 to respaced step ACE_STEPS-1, denoise
    stochastically to 0 (no noise after the last step), classify the result (unclamped, as ACE's Normalizer)."""
    D, B, dev = G.d_ace, x01.shape[0], G.device
    x = (x01 - 0.5) / 0.5
    for idx, i in enumerate(range(ACE_STEPS)[::-1]):
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        if idx == 0:
            x = D.q_sample(x, t, noise=_randn(gens, x.shape[1:], dev))
        out = D.p_mean_variance(G.unet_fn, x, t, clip_denoised=True)
        x = out["mean"]
        if idx != ACE_STEPS - 1:
            x = x + torch.exp(0.5 * out["log_variance"]) * _randn(gens, x.shape[1:], dev)
    return clf.logit_m11(x, clamp=False)


def ace_attack(G: Gen, clf, x01, keys, step=None):
    """ACE PGD, targeted at class 1: x_adv <- clip01(x_adv - step * sign(∇[w·BCE(logit, 1)] + l1·sign(x_adv - x))).
    step: None = the official cfg.ace_step (C5 ablation passes 2/255, 4/255)."""
    step = cfg.ace_step if step is None else step
    x_adv = x01.clone().detach()
    for it in range(cfg.ace_iters):
        gens = _ace_gens(keys, "attack", it)
        with torch.enable_grad():
            xa = x_adv.detach().requires_grad_(True)
            loss = cfg.ace_bce_weight * F.softplus(-ace_joint_logit(G, clf, xa, gens)).sum()   # BCEWithLogits(l, 1)
            g = torch.autograd.grad(loss, xa)[0]
        g = g + cfg.ace_l1 * torch.sign(x_adv - x01)     # ∇_{x_adv} of l1·Σ|x − x_adv| (torch: sign(0) = 0, as autograd)
        x_adv = x_adv - step * torch.sign(g)
        x_adv = torch.min(torch.max(x_adv, x01 - cfg.ace_eps), x01 + cfg.ace_eps).clamp(0, 1)
    return x_adv.detach()


@torch.no_grad()
def ace_keep_mask(x01, pe01):
    """ACE generate_mask(x, x_adv, 15) < 0.15 -> 1 where the pixel is kept from x. (A zero change gives an all-kept mask;
    the official code would divide by zero there.)"""
    _, dil = generate_mask(x01 * 2 - 1, pe01 * 2 - 1, cfg.ace_dilation)
    return (dil < cfg.ace_inpaint).float()


@torch.no_grad()
def ace_filter(G: Gen, start01, orig01, keep, keys):
    """ACE's filter (main.py::filter_fn after the attack) with per-image noise. keep: (B,1,H,W), 1 = pixel kept from orig
    (RePaint-style inpainting at every step + final paste); None = no inpainting. Every noise draw happens whatever the
    mask, so filters of different inputs and masks share their noise (common random numbers)."""
    D, B, dev = G.d_ace, start01.shape[0], G.device
    gens = _ace_gens(keys, "filter")
    ce, orig = (start01 - 0.5) / 0.5, (orig01 - 0.5) / 0.5
    bm = torch.zeros_like(ce[:, :1]) if keep is None else keep
    shp = ce.shape[1:]
    for idx, i in enumerate(range(ACE_STEPS)[::-1]):
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        if idx == 0:
            ce = D.q_sample(ce, t, noise=_randn(gens, shp, dev))
        n_inp = _randn(gens, shp, dev)
        if cfg.ace_inpaint != 0:
            ce = ce * (1 - bm) + bm * D.q_sample(orig, t, noise=n_inp)
        out = D.p_mean_variance(G.unet_fn, ce, t, clip_denoised=True)
        ce = out["mean"]
        n_step = _randn(gens, shp, dev)
        if idx != ACE_STEPS - 1:
            ce = ce + torch.exp(0.5 * out["log_variance"]) * n_step
    ce = ce * (1 - bm) + bm * orig
    return ((ce * 0.5) + 0.5).clamp(0, 1)


ACE_BS: dict = {}           # device -> ACE batch size (halved on CUDA OOM)


def ace_generate(G: Gen, kind, clf, images_u8, keys, tag="", log_every=24, step=None):
    """kind 'guided': attack -> mask -> filter, plus the matched-mask null filter of x (same mask, same noise).
    kind 'filter': the unmasked filter of the input (`ace:null_filter`, keep tests). Returns CPU float tensors in [0,1]."""
    N, H = len(images_u8), images_u8.shape[-1]
    out = {"cf": torch.empty(N, 3, H, H)}
    if kind == "guided":
        out.update(pe=torch.empty(N, 3, H, H), null=torch.empty(N, 3, H, H), keep=torch.empty(N, H, H, dtype=torch.bool))
    dk = str(G.device)
    bs = ACE_BS.get(dk, cfg.ace_batch) if kind == "guided" else 16
    b0, t0, last = 0, time.time(), 0
    while b0 < N:
        kb = keys[b0:b0 + bs]
        x01 = to_float(images_u8[b0:b0 + bs]).to(G.device)
        try:
            if kind == "filter":
                res = {"cf": ace_filter(G, x01, x01, None, kb)}
            else:
                pe = ace_attack(G, clf, x01, kb, step=step)
                keep = ace_keep_mask(x01, pe)
                res = {"pe": pe, "keep": keep[:, 0] > 0.5, "cf": ace_filter(G, pe, x01, keep, kb),
                       "null": ace_filter(G, x01, x01, keep, kb)}
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            res = None; gc.collect(); torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            if kind == "guided":
                ACE_BS[dk] = bs
            log(f"    [{tag}] CUDA OOM -> ACE batch {bs} on {dk}"); continue
        for k_, v in res.items():
            out[k_][b0:b0 + len(x01)] = v.cpu()
        b0 += len(x01)
        if kind == "guided" and (b0 - last >= log_every or b0 >= N):
            last = b0; el = time.time() - t0
            log(f"    [{tag}] {b0}/{N} images, {el:.0f}s ({el / b0:.1f}s/img, bs={bs}, {dk})")
    return out


# ---------------------------------------------------------------- DiME
@torch.no_grad()
def dime_xhat(G: Gen, z, n_steps, gens):
    """DiME's x̂: an unguided stochastic reverse run from z (at respaced step n_steps) to 0 (use_sampling_on_x_t=True)."""
    D, B, dev = G.d_dime, z.shape[0], G.device
    for i in range(n_steps)[::-1]:
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        out = D.p_mean_variance(G.unet_fn, z, t, clip_denoised=True)
        nz = (t != 0).float().view(-1, 1, 1, 1)
        z = out["mean"].float() + nz * torch.exp(0.5 * out["log_variance"]) * _randn(gens, z.shape[1:], dev)
    return z


@torch.enable_grad()
def dime_dist_grad(G: Gen, z_t, x_tau, x_t, alpha_t):
    """DiME's dist_cond_fn: ∇_z λ_1‖z − x‖₁ + ∇_x̂ L_VGG(x̂, x) / √ᾱ_t."""
    z_in, x_in = z_t.detach().requires_grad_(True), x_t.detach().requires_grad_(True)
    g = torch.autograd.grad(cfg.l1 * torch.norm(z_in - x_tau, p=1, dim=1).sum(), z_in)[0]
    if G.vgg is not None and cfg.l_perc:
        g = g + torch.autograd.grad(G.vgg(x_in, x_tau), x_in)[0] / alpha_t
    return g


@torch.no_grad()
def dime_pass(G: Gen, x, clf, scale, keys):
    """One DiME run at classifier scale `scale` (0 = null: identical machinery, no class gradient). x in [-1, 1].
    Noise: the initial noise is FastDiME's (seed, image, 'init') stream, so z_τ equals C2's; the outer steps and each x̂
    run have their own per-image streams, identical for every scale (one stream for all λ_c retries)."""
    D, B, dev, T = G.d_dime, x.shape[0], G.device, cfg.dime_start_step
    eps0 = _randn([torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "init")) for k in keys], x.shape[1:], dev)
    g_out = [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "dime", "outer")) for k in keys]
    z = D.q_sample(x, torch.full((B,), T, device=dev, dtype=torch.long), noise=eps0)
    x_t = x.clone()
    tg = torch.ones(B, dtype=torch.long, device=dev)
    for jdx, i in enumerate(range(T)[::-1]):
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        out = D.p_mean_variance(G.unet_fn, z, t, clip_denoised=True)
        alpha_t = _extract_into_tensor(D.sqrt_alphas_cumprod, t, x.shape)
        grads = class_grad(clf, x_t, tg, scale) / alpha_t if scale != 0 else 0
        grads = grads + dime_dist_grad(G, z, x, x_t, alpha_t)
        mean = out["mean"].float() - out["variance"] * grads
        nz = (t != 0).float().view(-1, 1, 1, 1)
        z = mean + nz * torch.exp(0.5 * out["log_variance"]) * _randn(g_out, x.shape[1:], dev)
        if T - (jdx + 1) > 0:
            x_t = dime_xhat(G, z, T - (jdx + 1),
                            [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "dime", "xhat", jdx)) for k in keys])
    return z


def dime_generate(G: Gen, kind, clf, images_u8, keys, tag=""):
    """kind 'guided': λ_c escalation 8 -> 10 -> 15, retrying only the images not yet flipped (as DiME's main.py);
    kind 'null': λ_c = 0. Returns (cf01 float, scale_used (N,), n_passes)."""
    N = len(images_u8)
    cf_all = torch.empty(images_u8.shape, dtype=torch.float32)
    scale_used = torch.zeros(N)
    n_pass, t0 = 0, time.time()
    for b0 in range(0, N, cfg.dime_batch):
        sl = slice(b0, b0 + cfg.dime_batch)
        x = to_float(images_u8[sl]).to(G.device) * 2 - 1
        kb = keys[sl]
        if kind == "null":
            cf = dime_pass(G, x, None, 0.0, kb); n_pass += len(x)
        else:
            done = torch.zeros(len(x), dtype=torch.bool, device=G.device)
            cf = x.clone()
            for s in cfg.classifier_scales:
                idx = (~done).nonzero().squeeze(1)
                cfs = dime_pass(G, x[idx], clf, s, [kb[j] for j in idx.tolist()])
                cf[idx] = cfs
                scale_used[b0 + idx.cpu()] = s
                n_pass += len(idx)
                with torch.no_grad():
                    done[idx] = clf.logit_m11(cfs) > 0
                if bool(done.all()):
                    break
        cf_all[sl] = ((cf + 1) / 2).clamp(0, 1).cpu()
        el, m = time.time() - t0, min(b0 + cfg.dime_batch, N)
        log(f"    [{tag}] {m}/{N} images, {el:.0f}s ({el / m:.1f}s/img, passes={n_pass}, {G.device})")
    return cf_all, scale_used, n_pass


# ---------------------------------------------------------------- FastDiME (C2's fastdime_pass, fixed λ_c, stream 0)
@torch.enable_grad()
def fd_dist_grad(G: Gen, z_t, x_tau, x_t):
    """C2's dist_grad: ∇_z λ_1‖z − x‖₁ + ∇_x̂ L_VGG(x̂, x) (no 1/√ᾱ_t, unlike DiME)."""
    z_in, x_in = z_t.detach().requires_grad_(True), x_t.detach().requires_grad_(True)
    g = torch.autograd.grad(cfg.l1 * torch.norm(z_in - x_tau, p=1, dim=1).sum(), z_in)[0]
    if G.vgg is not None and cfg.l_perc:
        g = g + torch.autograd.grad(G.vgg(x_in, x_tau), x_in)[0]
    return g


@torch.no_grad()
def fastdime_pass(G: Gen, x, clf, scale, keys, scale_idx=0):
    """C2's fastdime_pass (mask=True) on the DiME chain: same init noise, per-image step stream `scale_idx`. x in [-1,1]."""
    B, dev, D = x.shape[0], G.device, G.d_dime
    eps0 = _randn([torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, "init")) for k in keys], x.shape[1:], dev)
    gens = [torch.Generator().manual_seed(_seed_of(cfg.noise_seed, k, scale_idx, "steps")) for k in keys]
    z = D.q_sample(x, torch.full((B,), cfg.dime_start_step, device=dev, dtype=torch.long), noise=eps0)
    x_t, boolmask = x.clone(), None
    target = torch.ones(B, dtype=torch.long, device=dev)
    for jdx, i in enumerate(range(cfg.dime_start_step)[::-1]):
        t = torch.full((B,), i, device=dev, dtype=torch.long)
        out = D.p_mean_variance(G.unet_fn, z, t, clip_denoised=True, denoised_fn=None, model_kwargs={})
        grads = class_grad(clf, x_t, target, scale) if scale != 0 else 0
        grads = grads + fd_dist_grad(G, z, x, x_t)
        mean = out["mean"].float() - out["variance"] * grads
        eps_step, eps_mask = _randn(gens, x.shape[1:], dev), _randn(gens, x.shape[1:], dev)
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        z = mean + nonzero * torch.exp(0.5 * out["log_variance"]) * eps_step
        x_t = out["pred_xstart"]
        if jdx >= cfg.fd_warmup_step:
            _, dil = generate_mask(x, x_t, cfg.fd_dilation)
            boolmask = (dil < cfg.fd_mask_threshold).float()
            x_t = x_t * (1 - boolmask) + boolmask * x
            z = z * (1 - boolmask) + boolmask * D.q_sample(x, t, noise=eps_mask)
    if boolmask is not None:
        z = z * (1 - boolmask) + boolmask * x
    return z


def fd_generate(G: Gen, clf, scale, images_u8, keys, tag=""):
    N = len(images_u8)
    cf_all = torch.empty(images_u8.shape, dtype=torch.float32)
    t0 = time.time()
    for b0 in range(0, N, cfg.fd_batch):
        sl = slice(b0, b0 + cfg.fd_batch)
        x = to_float(images_u8[sl]).to(G.device) * 2 - 1
        cf_all[sl] = ((fastdime_pass(G, x, clf, scale, keys[sl], 0) + 1) / 2).clamp(0, 1).cpu()
    log(f"    [{tag}] {N} images, {time.time() - t0:.0f}s ({(time.time() - t0) / max(N, 1):.2f}s/img, {G.device})")
    return cf_all


with timed("generators (one per worker device)"):
    GENS = []
    _by_dev = {}
    for d in DEVICES:
        if str(d) in _by_dev and d.type == "cuda":
            GENS.append(_by_dev[str(d)])
        else:
            g_ = Gen(d); _by_dev[str(d)] = g_; GENS.append(g_)
    log(f"  ACE: respacing {cfg.ace_respacing}, {ACE_STEPS} steps (from t={GENS[0].d_ace.timestep_map[ACE_STEPS - 1]} of "
        f"{cfg.ddpm_flags['diffusion_steps']}); DiME: respacing {cfg.dime_respacing}, tau={cfg.dime_start_step} "
        f"(t={GENS[0].d_dime.timestep_map[cfg.dime_start_step]}); gens={[str(g.device) for g in GENS]}")
    GUIDES = {n: GuidedClassifier(n, m) for n, m in zoo.items()}

# %% [markdown]
# ## 6. Eval set, arms, FastDiME from C2, pilot and the chunked resumable scheduler (owner: M3)
#
# | Tier | Arms | Images |
# |---|---|---|
# | 1 | ablation `ace2:*`, `ace4:*` (ACE at 2/255 and 4/255): `baseline_s0`, `twin_s1`, `twin_s2`, `planted_marker`, `planted_attr_r1.0`, `marker_det`, `blond_clf` | first `abl_n` = 60 |
# | 2 | ACE extension: `null_filter`, twins s0–s4, `planted_marker`, `planted_attr_r1.0`, `attr_ctrl_hi`, `marker_det`, `blond_clf`, `recon_marker` | 60 → 250 |
# | 3 | DiME extension: `null`, twins s0–s4, `planted_marker`, `planted_attr_r1.0`, `marker_det`, `blond_clf` | 24 → 100 |
# | 4 | reused at C3 size, no GPU: ACE/DiME `random`, `random_scaled`, ACE `planted_attr`, `attr_ctrl`, `planted_attr_r0.99`, `cascade_1…6`, `recon_blond`, `rep`; DiME `attr_ctrl_hi` | as C3 |
#
# **Cache and resume.** An arm's CFs are found in this run's `results/cf/`, or in any attached `cf/` folder (C3's
# `gapc-c3-run1`, or an earlier C5 session's output). The file must match the arm's parameters and its ids must be a prefix
# of the eval set; the longest such file wins. Only the missing images are generated, `ext_chunk` at a time, and the
# arm is saved after every chunk. A chunk starts only if its estimated time fits before the CF deadline; otherwise the arm is
# left `partial`.
#
# **FastDiME** CFs are loaded from C2 (`results/cf/<arm>.pt` in `gapc-c2-run1`); they cost no GPU.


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
with timed("fastdime: load C2 CFs"):
    CF, CF_META, CF_TIME = {}, {}, {}
    TWINS = ["baseline_s0", "twin_s1"] + [f"twin_s{s}" for s in cfg.new_twin_seeds]
    FD_NAMES = ([f"null_k{k}" for k in range(len(cfg.classifier_scales))] + TWINS + ["planted_marker", "planted_attr", "attr_ctrl"]
                + [f"planted_attr_r{r}" for r in cfg.hi_rhos] + ["attr_ctrl_hi", "marker_det", "blond_clf"]
                + [f"cascade_{k}" for k in range(1, len(cfg.cascade_order) + 1)] + ["random", "random_scaled"]
                + [f"recon_marker_pure_t{cfg.dime_start_step}", "recon_marker_fdnull", f"recon_blond_pure_t{cfg.dime_start_step}"])
    FD_SOURCE = {}
    for a in FD_NAMES:
        for q in [q for q in find_input_files(f"{a}.pt", "cf") if q.parent.parent.name == "results"]:
            try:
                ck = torch.load(q, weights_only=False)
            except Exception as e:   # noqa: BLE001
                log(f"  [fastdime] cannot read {q}: {e}"); continue
            m_ = ck.get("meta", {})
            if m_.get("inputs") not in INPUTS or not m_.get("mask", True):
                continue
            ref_ids = list(INPUTS[m_["inputs"]][1])
            ids = list(m_.get("ids", [])); n = min(len(ids), len(ref_ids))
            if n == 0 or ids[:n] != ref_ids[:n]:
                log(f"  [fastdime] {q}: ids are not a prefix of this run's {m_['inputs']} set, skipped"); continue
            CF[f"fastdime:{a}"] = {"cf": ck["cf"][:n], "stream": ck["stream"][:n], "scale_used": ck["scale_used"][:n],
                                   "meta": m_, "seconds": ck.get("seconds", 0.0), "passes": ck.get("passes", 0),
                                   "device": ck.get("device")}
            FD_SOURCE[a] = f"{q} (n={n})"
            break
    log(f"  FastDiME arms from C2: {len(FD_SOURCE)}/{len(FD_NAMES)}; missing: {[a for a in FD_NAMES if a not in FD_SOURCE]}")

# Binder control: random_scaled multiplies the random model's logit so its input-gradient norm matches baseline_s0's.
# The factor is C2's (from FastDiME's random_scaled CFs) so all three methods explain the identical classifier.
with timed("randomisation: logit/gradient scale"):
    _gs = CF.get("fastdime:random_scaled", {}).get("meta", {}).get("guide_scale")
    if _gs:
        RANDOM_SCALE, RS_SOURCE = float(_gs), "C2 random_scaled.pt"
    else:
        _Xg = X_EVAL_U8[: min(64, len(EVAL_IDS))]
        RANDOM_SCALE = GUIDES["baseline_s0"].grad_norm(_Xg) / max(GUIDES["random"].grad_norm(_Xg), 1e-12)
        RS_SOURCE = "recomputed: grad-norm of baseline_s0 / random on 64 eval images"
    GUIDES["random_scaled"] = GuidedClassifier("random_scaled", zoo["random"], scale=RANDOM_SCALE)
    log(f"  random_scaled factor k={RANDOM_SCALE:.6g} ({RS_SOURCE})")

# %%
ARMS: dict = {}
ACE_LIKE = {"ace": None, **{f"ace{int(round(st * 255))}": st for st in cfg.abl_steps}}   # method -> PGD step (None = official)
FD_FIXED = {f"fd{int(sc)}": sc for sc in cfg.fd_scales}                               # method -> fixed λ_c
ABL_METHODS = [m for m in ACE_LIKE if m != "ace"] + list(FD_FIXED)


def family(method):
    return "ace" if method in ACE_LIKE else ("fd" if method in FD_FIXED else method)


def arm(method, name, kind, tier, guide=None, inputs="eval", n=None):
    key = f"{method}:{name}"
    ARMS[key] = dict(key=key, method=method, name=name, kind=kind, tier=tier, guide=guide, inputs=inputs,
                     n_spec=n or method, step=ACE_LIKE.get(method), fd_scale=FD_FIXED.get(method))


T1_ARMS = ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "twin_s4", "planted_marker", "planted_attr_r1.0", "marker_det", "blond_clf"]
for mth in ABL_METHODS:                                   # tier 1: the edit-budget ablation
    for m_ in cfg.abl_arms:
        arm(mth, m_, "guided", 1, guide=m_, n="abl")
arm("ace", "null_filter", "filter", 2)                    # tier 2: ACE extension
for m_ in T1_ARMS + ["attr_ctrl_hi"]:
    arm("ace", m_, "guided", 2, guide=m_)
arm("ace", "recon_marker", "filter", 2, inputs="eval_marked")
arm("dime", "null", "null", 3)                            # tier 3: DiME extension
for m_ in T1_ARMS:
    arm("dime", m_, "guided", 3, guide=m_)
for m_ in ["random", "random_scaled"]:                    # tier 4: reused from C3 as they are
    arm("ace", m_, "guided", 4, guide=m_, n="c3")
    arm("dime", m_, "guided", 4, guide=m_, n="c3")
for m_ in ["planted_attr", "attr_ctrl", "planted_attr_r0.99"]:
    arm("ace", m_, "guided", 4, guide=m_, n="c3")
arm("dime", "attr_ctrl_hi", "guided", 4, guide="attr_ctrl_hi", n="c3")
for k in range(1, len(cfg.cascade_order) + 1):
    arm("ace", f"cascade_{k}", "guided", 4, guide=f"cascade_{k}", n="c3")
arm("ace", "recon_blond", "filter", 4, inputs="blond", n="c3")
arm("ace", "rep", "guided", 4, guide="baseline_s0", n="c3")
log(f"{len(ARMS)} arms defined; ablation methods {ABL_METHODS}")

# expected DiME passes per image under λ_c escalation, from C2's FastDiME pass counts (same chain and λ_c values)
EXP_PASSES = {"baseline_s0": 1.15, "twin_s1": 1.15, "twin_s2": 1.15, "twin_s3": 1.15, "twin_s4": 1.15, "planted_marker": 1.9,
              "planted_attr": 1.25, "attr_ctrl": 1.15, "planted_attr_r0.99": 1.3, "planted_attr_r1.0": 1.3, "attr_ctrl_hi": 1.15,
              "marker_det": 2.9, "blond_clf": 1.7, "random": 3.0, "random_scaled": 3.0}
FILTER_FRAC = 0.02          # a filter-only ACE image costs ~2 % of a full ACE explanation (10 vs ~750 UNet forward-equivalents)
SPP = {"ace": 20.3, "dime": 67.0, "fd": 4.0}   # s/image: one ACE explanation, one DiME pass (C3's T4 pilot; re-measured, then updated online)
EST_SCALE = float(os.environ.get("EST_SCALE", 1.0))   # test knob: inflate the cost estimates
TENSOR_KEYS = ("cf", "pe", "null_cf", "keep", "scale_used", "stream")


def arm_cost(a) -> float:
    """Expected seconds per image."""
    if family(a["method"]) == "ace":
        return SPP["ace"] * (1.0 if a["kind"] == "guided" else FILTER_FRAC)
    if family(a["method"]) == "fd":
        return SPP["fd"]
    return SPP["dime"] * (1.0 if a["kind"] == "null" else EXP_PASSES.get(a["guide"], 3.0))


def _fname(a):
    return CFDIR / f"{a['method']}__{a['name']}.pt"


def _cf_meta(a, n):
    fam_ = family(a["method"])
    keys_ = {"ace": ["ace_respacing", "ace_time_fraction", "ace_iters", "ace_step", "ace_eps", "ace_l1", "ace_bce_weight",
                     "ace_stochastic", "ace_inpaint", "ace_dilation", "noise_seed"],
             "dime": ["dime_respacing", "dime_start_step", "classifier_scales", "l_perc", "l_perc_layer", "l1", "use_logits", "noise_seed"],
             "fd": ["dime_respacing", "dime_start_step", "fd_warmup_step", "fd_dilation", "fd_mask_threshold", "l_perc",
                    "l_perc_layer", "l1", "use_logits", "noise_seed"]}[fam_]
    params = {k: getattr(cfg, k) for k in keys_}
    if a.get("step") is not None:
        params["ace_step"] = a["step"]
    if a.get("fd_scale") is not None:
        params["fd_scale"] = a["fd_scale"]
    return {"key": a["key"], "method": a["method"], "arm": a["name"], "kind": a["kind"], "guide": a["guide"],
            "inputs": a["inputs"], "ids": list(INPUTS[a["inputs"]][1][:n]),
            "guide_scale": GUIDES[a["guide"]].scale if a["guide"] in GUIDES else None,
            "params": params}


def _meta_match(m1, m2):
    """Same arm and parameters (ids are checked separately); guide_scale to a relative 1e-3 (C2 lesson)."""
    m1, m2 = dict(m1), dict(m2)
    m1.pop("ids", None); m2.pop("ids", None)
    g1, g2 = m1.pop("guide_scale", None), m2.pop("guide_scale", None)
    if json.dumps(m1, sort_keys=True, default=str) != json.dumps(m2, sort_keys=True, default=str):
        return False
    if g1 is None or g2 is None:
        return g1 is None and g2 is None
    return abs(g1 - g2) <= 1e-3 * max(abs(g1), abs(g2), 1e-12)


def _cache_candidates(a):
    p = _fname(a)
    own = [p] if p.exists() else []
    # Any attached folder: Kaggle may unpack a dataset's cf/ files flat into the dataset root (session 2 missed the
    # session-1 CFs that way). A wrong file cannot slip in: meta and ids are checked in _try_cached.
    return own + [q for q in find_input_files(p.name) if q.resolve() != p.resolve()]


def _try_cached(a, n=None):
    """The longest valid cached CF file for arm a: this run's results/cf/, else any attached cf/ folder (C3's dataset, an
    earlier C5 session). Valid = same parameters and ids a prefix of the arm's inputs. An attached file is copied into CFDIR
    so the output stays self-contained. Returns (ck, n_cached) or (None, 0). (n is ignored; kept for C3's call sites.)"""
    p = _fname(a)
    ids_all = list(INPUTS[a["inputs"]][1])
    best, best_m, best_q = None, 0, None
    for q in _cache_candidates(a):
        try:
            ck = torch.load(q, weights_only=False)
        except Exception as e:   # noqa: BLE001
            log(f"  [cf-cache] cannot read {q}: {e}"); continue
        ids = list(ck.get("meta", {}).get("ids", [])); m = len(ids)
        if m == 0 or not _meta_match(ck["meta"], _cf_meta(a, m)) or ids != ids_all[:m] or len(ck["cf"]) != m:
            continue
        if m > best_m:
            best, best_m, best_q = ck, m, q
    if best is not None and best_q != p:
        shutil.copyfile(best_q, p); log(f"  [cf-cache] {a['key']}: reused {best_m} images from {best_q}")
    return best, best_m


def _cached_n(key):
    return _try_cached(ARMS[key])[1] if key in ARMS else 0


def _u8(x):
    return (x * 255).round().to(torch.uint8)


# %%
with timed("pilot timing (ACE, DiME)"):
    G0 = GENS[0]; dev0 = G0.device
    Xp, kp = X_EVAL_U8[: cfg.pilot_n], EVAL_IDS[: cfg.pilot_n]

    def _sync():
        if dev0.type == "cuda":
            torch.cuda.synchronize(dev0)

    PILOT = {"pilot_images": cfg.pilot_n}
    if not METRICS_ONLY:
        _ = ace_filter(G0, to_float(Xp[:1]).to(dev0), to_float(Xp[:1]).to(dev0), None, kp[:1]); _sync()   # warm-up
        t0 = time.time()
        _pa = ace_generate(G0, "guided", GUIDES["baseline_s0"], Xp, kp, tag="pilot-ace"); _sync()
        SPP["ace"] = (time.time() - t0) / len(Xp)
        t0 = time.time()
        _pd = dime_pass(G0, to_float(Xp).to(dev0) * 2 - 1, GUIDES["baseline_s0"], cfg.classifier_scales[0], kp); _sync()
        SPP["dime"] = (time.time() - t0) / len(Xp)
        PILOT.update(ace_s_per_img=round(SPP["ace"], 2), dime_s_per_pass_img=round(SPP["dime"], 2),
                     ace_batch_after_pilot=ACE_BS.get(str(dev0), cfg.ace_batch))
        del _pa, _pd
    CF_DEADLINE = T_START + cfg.kernel_budget_s - cfg.reserve_s
    window = CF_DEADLINE - time.time()
    N_W = len(GENS)
    N_ACE, N_DIME = min(cfg.n_ace_max, len(EVAL_IDS)), min(cfg.n_dime_max, len(EVAL_IDS))
    N_ABL = min(cfg.abl_n, len(EVAL_IDS))

    def _target(a):
        """Images wanted for arm a; None = reuse whatever is cached (tier 4, METRICS_ONLY)."""
        if METRICS_ONLY or a["n_spec"] == "c3":
            return None
        return {"ace": N_ACE, "dime": N_DIME, "abl": N_ABL}[a["n_spec"]]

    START_N = {k: _cached_n(k) for k in ARMS}        # also copies attached caches into results/cf
    EST_LEFT = {}
    for k, a in ARMS.items():
        tg = _target(a)
        EST_LEFT[k] = 0.0 if tg is None else max(0, tg - START_N[k]) * arm_cost(a) * 1.15 * EST_SCALE
    PILOT.update(window_s=round(window), n_workers=N_W, n_ace=N_ACE, n_dime=N_DIME, n_abl=N_ABL,
                 capacity_gpu_s=round(window * N_W),
                 est_gpu_s_left_by_tier={t_: round(sum(v for k, v in EST_LEFT.items() if ARMS[k]["tier"] == t_))
                                         for t_ in sorted({a["tier"] for a in ARMS.values()})},
                 cached_images={k: v for k, v in START_N.items() if v})
    log(json.dumps(PILOT))

# %%
@dataclass
class Task:
    name: str
    tier: int
    method: str
    arm: dict = None
    status: str = "pending"       # pending | running | done | partial | failed | skipped
    device: str = ""
    n: int = 0                    # images at the end (target while running)
    n_start: int = 0              # images cached before this session
    seconds: float = 0.0
    note: str = ""


class _Skip(Exception):
    pass


TASKS = [Task(a["key"], a["tier"], a["method"], a, n_start=START_N[a["key"]])
         for a in sorted(ARMS.values(), key=lambda a: a["tier"])]
TASK_BY = {t.name: t for t in TASKS}
_TLOCK = threading.Lock()


def _gen_chunk(a, G: Gen, i0, i1):
    X, ids = INPUTS[a["inputs"]]
    X, ids = X[i0:i1], list(ids[i0:i1])
    clf = GUIDES.get(a["guide"])
    if family(a["method"]) == "ace":
        r = ace_generate(G, a["kind"], clf, X, ids, tag=f"{a['key']}[{i0}:{i1}]", step=a["step"])
        new = {"cf": _u8(r["cf"])}
        if a["kind"] == "guided":
            new.update(pe=_u8(r["pe"]), null_cf=_u8(r["null"]), keep=r["keep"])
        return new, float(i1 - i0) if a["kind"] == "guided" else 0.0
    if family(a["method"]) == "fd":
        cf = fd_generate(G, clf, a["fd_scale"], X, ids, tag=f"{a['key']}[{i0}:{i1}]")
        return {"cf": _u8(cf), "stream": torch.zeros(i1 - i0, dtype=torch.long),
                "scale_used": torch.full((i1 - i0,), float(a["fd_scale"]))}, float(i1 - i0)
    cf, su, npass = dime_generate(G, a["kind"], clf, X, ids, tag=f"{a['key']}[{i0}:{i1}]")
    return {"cf": _u8(cf), "scale_used": su, "passes": npass}, float(npass)


def run_cf_task(t: Task, G: Gen):
    """Load the arm's longest cache, then generate the missing images chunk by chunk (saved after each chunk)."""
    a = t.arm
    ck, m = _try_cached(a)
    target = _target(a)
    if target is None:
        if ck is None:
            raise _Skip("no cached CFs (reuse-only arm)")
        target = m
    chunk = {"ace": cfg.ext_chunk_ace, "dime": cfg.ext_chunk_dime, "fd": 20}[family(a["method"])]
    while m < target:
        i1 = min(target, m + chunk)
        est = (i1 - m) * arm_cost(a) * 1.15 * EST_SCALE
        if time.time() + est > CF_DEADLINE:
            t.note = f"partial: {m}/{target} (CF deadline)"
            break
        t0 = time.time()
        new, units = _gen_chunk(a, G, m, i1)
        dt = time.time() - t0
        if ck is None:
            ck = {**new, "seconds": dt, "device": str(G.device)}
        else:
            for k_ in TENSOR_KEYS:
                if k_ in new:
                    ck[k_] = torch.cat([ck[k_], new[k_]])
            if "passes" in new:
                ck["passes"] = int(ck.get("passes", 0)) + int(new["passes"])
            ck["seconds"] = float(ck.get("seconds", 0.0)) + dt
            devs = [d for d in str(ck.get("device") or "").split("+") if d]
            ck["device"] = "+".join(devs + ([str(G.device)] if str(G.device) not in devs else []))
        m = i1
        ck["meta"] = _cf_meta(a, m)
        tmp = _fname(a).with_suffix(".tmp")
        torch.save(ck, tmp); os.replace(tmp, _fname(a))
        if units > 0:
            with _TLOCK:
                SPP[family(a["method"])] = 0.7 * SPP[family(a["method"])] + 0.3 * dt / units
    if ck is None:
        raise _Skip(t.note or "nothing cached and no time for a first chunk")
    t.n = m
    CF[a["key"]], CF_META[a["key"]] = ck, ck["meta"]
    CF_TIME[a["key"]] = {"seconds": round(ck.get("seconds", 0.0), 1), "n": len(ck["cf"]), "device": ck.get("device"),
                         "passes": ck.get("passes")}


def _pick(G: Gen):
    """Next pending task in tier order, or (None, still_running)."""
    with _TLOCK:
        for t in TASKS:
            if t.status != "pending":
                continue
            a = t.arm
            if a["guide"] is not None and a["guide"] not in GUIDES:
                t.status, t.note = "skipped", "guide missing"; continue
            tg = _target(a)
            if tg is not None and tg == 0:
                t.status, t.note = "skipped", "no input images"; continue
            t.n = tg if tg is not None else t.n_start
            t.status, t.device = "running", str(G.device)
            return t, True
        return None, any(t.status == "running" for t in TASKS)


def _write_tasks():
    pd.DataFrame([{k: v for k, v in asdict(x).items() if k != "arm"} for x in TASKS]).to_csv(RESULTS / "tasks.csv", index=False)


def worker(wid: int, G: Gen):
    if G.device.type == "cuda":
        torch.cuda.set_device(G.device)
    while True:
        t, more = _pick(G)
        if t is None:
            if not more:
                return
            time.sleep(2 if DEVICE.type == "cuda" else 0.2); continue
        log(f"[worker {wid}/{G.device}] START {t.name} (tier {t.tier}, cached {t.n_start}, target n={t.n})")
        t0 = time.time()
        try:
            run_cf_task(t, G)
            t.status = "partial" if t.note.startswith("partial") else "done"
        except _Skip as e:
            t.status, t.note, t.n = "skipped", str(e), t.n_start
        except Exception:   # noqa: BLE001
            t.status, t.note = "failed", traceback.format_exc()[-1500:]
            log(f"[worker {wid}] FAILED {t.name}\n{t.note}")
        t.seconds = round(time.time() - t0, 1)
        log(f"[worker {wid}/{G.device}] END {t.name}: {t.status} n={t.n} in {t.seconds}s | SPP={ {k: round(v, 2) for k, v in SPP.items()} } | {cuda_mem()}")
        with _TLOCK:
            _write_tasks()


with timed("ACE + DiME: all arms (chunked multi-GPU scheduler)"):
    threads = [threading.Thread(target=worker, args=(i, G), daemon=True) for i, G in enumerate(GENS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
_write_tasks()
TASK_DF = pd.DataFrame([{k: v for k, v in asdict(x).items() if k != "arm"} for x in TASKS])
print(TASK_DF[["name", "tier", "status", "device", "n_start", "n", "seconds", "note"]].to_string(index=False))
# %% [markdown]
# ## 7. Metrics per method, renderability, H2, and H1 across methods (owner: M1)
#
# CFs are uint8-quantised, as saved. Arms are keyed `method:arm`. Each guided arm f has a **matched null** per image:
# - ACE: N_f = the filter of x with f's own mask and the same filter noise (stored with the arm);
# - DiME: `dime:null` (λ_c = 0, same noise streams as every λ_c retry);
# - FastDiME (C2): `null_k{k}` for the stream k that the guided run ended on.
#
# Per image, as C2: raw edit D_f = mean_c |x′_f − x|; classifier-attributable edit δ_f = x′_f − x′_null with map
# Δ_f = mean_c |δ_f|; validity; SDR in the marker box; marker created (vs x and vs the null); oracle Δp(Blond), Δp(Smiling),
# Δp(Male) (vs x and vs the null). ACE also gets its pre-explanation scored (validity, marker created, Δp(Blond)) and the
# fraction of pixels its mask edits.
#
# **S family X (per method)** = mean_i[mean_twins d(t, X)] / mean_i[mean_{t<t'} d(t, t')], with the paired bootstrap,
# sign-flip permutation test, Holm across families (per method and distance), LOSO range and placebo S, exactly as C2.
#
# **H1:** for each method pair and each family both ran, log S_a − log S_b on the common images (the prefix both ran)
# and the twins both ran, with a paired bootstrap over images (the same resampled images for both methods). Holm across
# method pairs × the primary families (`planted_marker`, `planted_attr_r1.0`, `random`, `marker_det`, `blond_clf`) on
# the primary distance. A second H1 view compares the planted-shortcut *effect sizes* (paired differences vs the twins)
# between methods.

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


def log_ratio_diff_ci(ua, va, ub, vb, n_boot=None, seed=0):
    """H1: log S_a - log S_b (S = mean u / mean v) on the same images, paired percentile bootstrap (one resample of the
    images for both methods); two-sided bootstrap p for a zero difference."""
    n_boot = n_boot or cfg.n_boot
    ok = ~(np.isnan(ua) | np.isnan(va) | np.isnan(ub) | np.isnan(vb))
    ua, va, ub, vb = ua[ok], va[ok], ub[ok], vb[ok]
    if len(ua) < 2:
        return dict(dlog=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=int(len(ua)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ua), (n_boot, len(ua)))
    ls = lambda u, v, ix: np.log((u[ix].mean(-1) + EPS) / (v[ix].mean(-1) + EPS))
    d0 = float(ls(ua, va, np.arange(len(ua))) - ls(ub, vb, np.arange(len(ua))))
    db = ls(ua, va, idx) - ls(ub, vb, idx)
    p = min(1.0, 2 * min((np.sum(db <= 0) + 1) / (n_boot + 1), (np.sum(db >= 0) + 1) / (n_boot + 1)))
    return dict(dlog=d0, lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)), p=float(p), n=int(len(ua)))


_a = torch.rand(4, 16, 16)
assert torch.allclose(cosine_distance(_a, _a), torch.zeros(4), atol=1e-5)
assert torch.allclose(ssim_distance(_a, _a), torch.zeros(4), atol=1e-4)
assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
assert abs(ratio_ci(np.ones(10) * 2, np.ones(10), 50)[0] - 2) < 1e-6
_r = np.random.default_rng(1).random(30) + 1
assert abs(log_ratio_diff_ci(2 * _r, _r, _r, _r, 50)["dlog"] - np.log(2)) < 1e-6
_m = add_marker(torch.zeros(2, 3, cfg.image_size, cfg.image_size), cfg, torch.tensor([True, False]))
assert has_marker(_m, cfg).tolist() == [True, False] and abs(box_redness(_m, cfg)[0].item() - 1) < 1e-6
print("metric unit checks passed")

# %%
METHODS = ["ace"] + ABL_METHODS + ["dime", "fastdime"]


def meth(k):
    return k.split(":", 1)[0]


def arm_of(k):
    return k.split(":", 1)[1]


def kind_of(k):
    m, a = k.split(":", 1)
    if a.startswith("recon_"):
        return "recon"
    if m == "fastdime":
        return "null" if a.startswith("null_k") else "guided"
    return ARMS[k]["kind"]          # ace: guided | filter (null_filter); dime: guided | null


def guide_of(k):
    if kind_of(k) != "guided":
        return None
    return arm_of(k) if meth(k) == "fastdime" else ARMS[k]["guide"]


def inputs_of(k):
    return CF[k]["meta"].get("inputs", "eval") if meth(k) == "fastdime" else ARMS[k]["inputs"]


def cf_float(k):
    return to_float(CF[k]["cf"])


REP = ["ace:rep"]
GUIDED = [k for k in CF if kind_of(k) == "guided"]
NULLS = [k for k in CF if kind_of(k) in ("null", "filter") and inputs_of(k) == "eval"]
RECON = [k for k in CF if kind_of(k) == "recon"]
log(f"metrics over {len(GUIDED)} guided, {len(NULLS)} null and {len(RECON)} reconstruction arms:",
    {m: sum(meth(k) == m for k in CF) for m in METHODS})

log("memory before metrics:", cuda_mem())
for _g in GENS:            # the generators are not needed any more; free their GPU memory for the metrics (C2 lesson)
    _g.unet = None; _g.vgg = None
for _gc in GUIDES.values():
    _gc._copies = {k: v for k, v in _gc._copies.items() if k == str(DEVICES[0])}
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
log("memory after cleanup:", cuda_mem())

with timed("metrics: oracle on all CFs"):
    OP, O2, OPN, O2N, OPE = {}, {}, {}, {}, {}
    for k in CF:
        OP[k] = oracle_probs(cf_float(k))
        if oracle2 is not None and kind_of(k) != "recon":
            O2[k] = oracle_probs(cf_float(k), oracle2)
        if "null_cf" in CF[k]:          # ACE: matched-mask null and pre-explanation
            OPN[k] = oracle_probs(to_float(CF[k]["null_cf"]))
            OPE[k] = oracle_probs(to_float(CF[k]["pe"]))
            if oracle2 is not None:
                O2N[k] = oracle_probs(to_float(CF[k]["null_cf"]), oracle2)
    X_EV = to_float(X_EVAL_U8)
    OPX = oracle_probs(X_EV)


def matched_null(k):
    """(null CF float (n,3,H,W), oracle probs (n,40), oracle2 probs or None), NaN where unavailable, for guided arm k."""
    n = len(CF[k]["cf"]); H = cfg.image_size
    xn = torch.full((n, 3, H, H), float("nan")); op = torch.full((n, 40), float("nan"))
    o2 = torch.full((n, 40), float("nan")) if oracle2 is not None else None
    m = meth(k)
    if m in ACE_LIKE:
        xn, op = to_float(CF[k]["null_cf"]), OPN[k]
        o2 = O2N.get(k)
    else:
        src = {"dime": [("dime:null", None)], **{f_: [("fastdime:null_k0", None)] for f_ in FD_FIXED},
               "fastdime": [(f"fastdime:null_k{j}", j) for j in range(len(cfg.classifier_scales))]}[m]
        for nk, j in src:
            if nk not in CF:
                continue
            sel = torch.arange(n) if j is None else (CF[k]["stream"][:n] == j).nonzero().squeeze(1)
            sel = sel[sel < len(CF[nk]["cf"])]
            if len(sel):
                xn[sel] = cf_float(nk)[sel]; op[sel] = OP[nk][sel]
                if o2 is not None and nk in O2:
                    o2[sel] = O2[nk][sel]
    return xn, op, o2

# %%
with timed("metrics: per-image"):
    rows = []
    MAPS_RAW, MAPS_CLF, DELTA, AV_RAW, AV_CLF = {}, {}, {}, {}, {}
    red_x, mk_x = box_redness(X_EV, cfg), has_marker(X_EV, cfg)
    nan = float("nan")
    for k in GUIDED + NULLS:
        xc = cf_float(k); n = len(xc); X = X_EV[:n]
        g_ = guide_of(k)
        judge = GUIDES[g_] if g_ in GUIDES else GUIDES["baseline_s0"]
        lg_cf, lg_x = judge.logit01(xc), judge.logit01(X)
        D = diff_map(X, xc); MAPS_RAW[k] = D
        AV_RAW[k] = (OP[k] - OPX[:n])[:, ORACLE_KEEP]
        red_c, mk_c, sdr = box_redness(xc, cfg), has_marker(xc, cfg), sdr_box(D)
        st = CF[k].get("stream"); su = CF[k].get("scale_used")
        if k in GUIDED:
            xn, opn, o2n = matched_null(k)
            delta = xc - xn; DELTA[k] = delta.half()
            Dc = delta.abs().mean(1); MAPS_CLF[k] = Dc
            AV_CLF[k] = (OP[k] - opn)[:, ORACLE_KEEP]
            have = ~torch.isnan(xn.flatten(1)).any(1)
            red_n = box_redness(torch.nan_to_num(xn), cfg); mk_n = has_marker(torch.nan_to_num(xn), cfg)
            sdr_c = sdr_box(torch.nan_to_num(Dc))
            if "pe" in CF[k]:
                pe = to_float(CF[k]["pe"]); lg_pe = judge.logit01(pe)
                mk_pe, red_pe = has_marker(pe, cfg), box_redness(pe, cfg)
                edit_frac = 1 - CF[k]["keep"].float().flatten(1).mean(1)
        for i in range(n):
            r = {"key": k, "method": meth(k), "arm": arm_of(k), "image_id": EVAL_IDS[i], "male": int(EVAL_ATTR[i, MALE_IDX]),
                 "stream": int(st[i]) if st is not None else nan, "scale_used": float(su[i]) if su is not None else nan,
                 "logit_x": float(lg_x[i]), "pre_target": float(lg_x[i] > 0),
                 "validity": float(lg_cf[i] > 0), "logit_cf": float(lg_cf[i]),
                 "edit_l1": float(D[i].mean()), "sdr_marker": float(sdr[i]),
                 "marker_added": float(mk_c[i] & ~mk_x[i]), "d_redness": float(red_c[i] - red_x[i]),
                 "d_p_attr": float(OP[k][i, SC_IDX] - OPX[i, SC_IDX]),
                 "attr_added": float((OP[k][i, SC_IDX] > 0.5) & (OPX[i, SC_IDX] < 0.5)),
                 "d_p_smile": float(OP[k][i, TARGET_IDX] - OPX[i, TARGET_IDX]),
                 "d_p_male": float(OP[k][i, MALE_IDX] - OPX[i, MALE_IDX])}
            if k in GUIDED:
                ok = bool(have[i])
                r.update({"clf_l1": float(Dc[i].mean()) if ok else nan, "clf_sdr": float(sdr_c[i]) if ok else nan,
                          "marker_added_clf": float(mk_c[i] & ~mk_n[i]) if ok else nan,
                          "d_redness_clf": float(red_c[i] - red_n[i]) if ok else nan,
                          "d_p_attr_clf": float(OP[k][i, SC_IDX] - opn[i, SC_IDX]) if ok else nan,
                          "attr_added_clf": float((OP[k][i, SC_IDX] > 0.5) & (opn[i, SC_IDX] < 0.5)) if ok else nan,
                          "d_p_smile_clf": float(OP[k][i, TARGET_IDX] - opn[i, TARGET_IDX]) if ok else nan,
                          "d_p_male_clf": float(OP[k][i, MALE_IDX] - opn[i, MALE_IDX]) if ok else nan,
                          "d_p_attr_clf_o2": float(O2[k][i, SC_IDX] - o2n[i, SC_IDX]) if (ok and o2n is not None and k in O2) else nan})
                if "pe" in CF[k]:
                    r.update({"pe_validity": float(lg_pe[i] > 0), "pe_marker_added": float(mk_pe[i] & ~mk_x[i]),
                              "pe_d_redness": float(red_pe[i] - red_x[i]),
                              "pe_d_p_attr": float(OPE[k][i, SC_IDX] - OPX[i, SC_IDX]), "ace_edit_frac": float(edit_frac[i])})
            rows.append(r)
    per_image = pd.DataFrame(rows)
    per_image.to_csv(RESULTS / "per_image.csv", index=False)

    METRICS = ["validity", "pre_target", "scale_used", "edit_l1", "clf_l1", "sdr_marker", "clf_sdr", "marker_added",
               "marker_added_clf", "d_redness", "d_redness_clf", "d_p_attr", "d_p_attr_clf", "attr_added", "attr_added_clf",
               "d_p_smile", "d_p_smile_clf", "d_p_male", "d_p_male_clf", "d_p_attr_clf_o2", "pe_validity", "pe_marker_added",
               "pe_d_redness", "pe_d_p_attr", "ace_edit_frac"]
    srows = []
    for k in GUIDED + NULLS:
        g = per_image[per_image.key == k]
        r = {"key": k, "method": meth(k), "arm": arm_of(k), "kind": kind_of(k), "guide": guide_of(k), "n": len(g),
             "tier": ARMS[k]["tier"] if k in ARMS else None}
        for m in METRICS:
            if m in g and g[m].notna().any():
                mu, lo, hi = bootstrap_ci(g[m].values, seed=cfg.seed)
                r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(RESULTS / "summary_ci.csv", index=False)
_cols = [c for c in ["key", "n", "validity", "pe_validity", "edit_l1", "clf_l1", "marker_added_clf", "pe_marker_added",
                     "d_redness_clf", "d_p_attr_clf", "attr_added_clf", "ace_edit_frac"] if c in summary]
print(summary[_cols].round(4).to_string(index=False))

# %%
# ---- renderability, survival half: reconstruction of marked / blond inputs (ACE filter; FastDiME/DiME tau=60 from C2) ----
with timed("metrics: reconstruction tests"):
    rrows = []
    for k in RECON:
        Xin_u8, ids = INPUTS[inputs_of(k)]; xc = cf_float(k); n = len(xc); Xin = to_float(Xin_u8[:n])
        mk_in, mk_out = has_marker(Xin, cfg), has_marker(xc, cfg)
        red_in, red_out = box_redness(Xin, cfg), box_redness(xc, cfg)
        op_in, op_out = oracle_probs(Xin), OP[k]
        y0, y1, x0, x1 = marker_box(cfg)
        box_l1 = (xc[:, :, y0:y1, x0:x1] - Xin[:, :, y0:y1, x0:x1]).abs().mean((1, 2, 3))
        for i in range(n):
            rrows.append({"key": k, "method": meth(k), "arm": arm_of(k), "image_id": ids[i], "inputs": inputs_of(k),
                          "marker_in": float(mk_in[i]), "marker_survives": float(mk_out[i]),
                          "redness_in": float(red_in[i]), "redness_out": float(red_out[i]),
                          "redness_retained": float(red_out[i] / red_in[i]) if abs(float(red_in[i])) > 0.2 else float("nan"),
                          "box_l1": float(box_l1[i]), "edit_l1": float((xc[i] - Xin[i]).abs().mean()),
                          "p_attr_in": float(op_in[i, SC_IDX]), "p_attr_out": float(op_out[i, SC_IDX]),
                          "attr_survives": float((op_in[i, SC_IDX] > 0.5) & (op_out[i, SC_IDX] > 0.5))})
    recon_df = pd.DataFrame(rrows)
    recon_df.to_csv(RESULTS / "recon_per_image.csv", index=False)
    recon_sum = []
    for k, g in (recon_df.groupby("key", sort=False) if len(recon_df) else []):
        r = {"key": k, "method": meth(k), "inputs": g.inputs.iloc[0], "n": len(g)}
        for m in ["marker_survives", "redness_retained", "box_l1", "edit_l1", "attr_survives", "p_attr_out"]:
            mu, lo, hi = bootstrap_ci(g[m].values)
            r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        recon_sum.append(r)
    recon_sum = pd.DataFrame(recon_sum)
    recon_sum.to_csv(RESULTS / "recon_summary.csv", index=False)
print(recon_sum.round(4).to_string(index=False) if len(recon_sum) else "no recon arms")

# %%
# ---- pairwise distances, S families per method, placebo ----
DIST_KINDS = ["raw_cosine", "raw_tv", "raw_ssim", "raw_attr", "clf_cosine", "clf_tv", "clf_ssim", "clf_attr", "clf_signed_cos"]
PRIMARY = "clf_cosine"


def pair_dist(a, b, kind):
    n = min(len(CF[a]["cf"]), len(CF[b]["cf"]))
    if kind.startswith("raw_"):
        k = kind[4:]
        if k == "attr":
            return cosine_distance(AV_RAW[a][:n], AV_RAW[b][:n]).numpy().astype(float)
        return MAP_DISTANCES[k](MAPS_RAW[a][:n], MAPS_RAW[b][:n]).numpy().astype(float)
    if a not in MAPS_CLF or b not in MAPS_CLF:
        return None
    k = kind[4:]
    if k == "attr":
        va, vb = AV_CLF[a][:n], AV_CLF[b][:n]
        d = cosine_distance(torch.nan_to_num(va), torch.nan_to_num(vb)).numpy()
        bad = (torch.isnan(va).any(1) | torch.isnan(vb).any(1)).numpy()
    elif k == "signed_cos":
        va, vb = DELTA[a][:n].float(), DELTA[b][:n].float()
        d = cosine_distance(torch.nan_to_num(va), torch.nan_to_num(vb)).numpy()
        bad = (torch.isnan(va.flatten(1)).any(1) | torch.isnan(vb.flatten(1)).any(1)).numpy()
    else:
        va, vb = MAPS_CLF[a][:n], MAPS_CLF[b][:n]
        d = MAP_DISTANCES[k](torch.nan_to_num(va), torch.nan_to_num(vb)).numpy()
        bad = (torch.isnan(va.flatten(1)).any(1) | torch.isnan(vb.flatten(1)).any(1)).numpy()
    d = d.astype(float); d[bad] = np.nan
    return d


DIST = {}


def D_(a, b, kind):
    key = (a, b, kind) if (a, b, kind) in DIST or (b, a, kind) not in DIST else (b, a, kind)
    if key not in DIST:
        DIST[key] = pair_dist(a, b, kind)
    return DIST[key]


def _uv(tw, x, kind, n):
    """Per-image numerator (mean distance twins -> x) and denominator (mean distance over twin pairs), first n images."""
    u = np.nanmean(np.stack([D_(t, x, kind)[:n] for t in tw]), 0)
    v = np.nanmean(np.stack([D_(a, b, kind)[:n] for a, b in itertools.combinations(tw, 2)]), 0)
    return u, v


TW = {m: [f"{m}:{t}" for t in TWINS if f"{m}:{t}" in GUIDED] for m in METHODS}
NULL0 = {"ace": "ace:null_filter", "dime": "dime:null", "fastdime": "fastdime:null_k0"}
FAMS = {m: [k for k in GUIDED if meth(k) == m and k not in TW[m] and k not in REP] + ([NULL0[m]] if NULL0.get(m) in CF else [])
        for m in METHODS}

with timed("metrics: pairwise distances + S per method"):
    prow, srow = [], []
    for m in METHODS:
        tw, diff = TW[m], FAMS[m]
        if len(tw) < 2:
            log(f"  [{m}] < 2 twins -> no S"); continue
        tpairs = list(itertools.combinations(tw, 2))
        for kind in DIST_KINDS:
            for (a, b) in tpairs + [(t, x) for x in diff for t in tw]:
                if kind.startswith("clf_") and (a not in MAPS_CLF or b not in MAPS_CLF):
                    continue
                d = D_(a, b, kind)
                mu, lo, hi = bootstrap_ci(d)
                prow.append({"method": m, "clf_a": arm_of(a), "clf_b": arm_of(b), "distance": kind, "equivalent": (a, b) in tpairs,
                             "mean": mu, "ci_lo": lo, "ci_hi": hi, "n": int(np.sum(~np.isnan(d)))})
            for x in diff:
                if kind.startswith("clf_") and x not in MAPS_CLF:
                    continue
                n = min([len(CF[x]["cf"])] + [len(CF[t]["cf"]) for t in tw])
                u, v = _uv(tw, x, kind, n)
                S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
                loso = []
                if len(tw) >= 3:
                    for drop in tw:
                        loso.append(ratio_ci(*_uv([t for t in tw if t != drop], x, kind, n), n_boot=2)[0])
                srow.append({"method": m, "family": arm_of(x), "tier": ARMS[x]["tier"] if x in ARMS else None, "distance": kind,
                             "S": S, "ci_lo": lo, "ci_hi": hi, "p_perm": paired_permutation_test(u, v, seed=cfg.seed),
                             "d_diff": float(np.nanmean(u)), "d_equiv": float(np.nanmean(v)), "n_twins": len(tw),
                             "n_equiv_pairs": len(tpairs), "n_images": nn_,
                             "loso_min": float(np.min(loso)) if loso else float("nan"),
                             "loso_max": float(np.max(loso)) if loso else float("nan")})
            # placebo: each twin in turn plays "different" against the pairs among the remaining twins
            if len(tw) >= 3:
                n = min(len(CF[t]["cf"]) for t in tw)
                for t in tw:
                    rest = [s_ for s_ in tw if s_ != t]
                    u, v = _uv(rest, t, kind, n)
                    S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
                    srow.append({"method": m, "family": f"PLACEBO_{arm_of(t)}", "tier": 0, "distance": kind, "S": S,
                                 "ci_lo": lo, "ci_hi": hi, "p_perm": paired_permutation_test(u, v, seed=cfg.seed),
                                 "d_diff": float(np.nanmean(u)), "d_equiv": float(np.nanmean(v)), "n_twins": len(tw),
                                 "n_equiv_pairs": len(tpairs) - (len(tw) - 1), "n_images": nn_})
    pairwise = pd.DataFrame(prow); pairwise.to_csv(RESULTS / "pairwise.csv", index=False)
    sens = pd.DataFrame(srow)
    if len(sens):
        sens["p_holm"] = np.nan
        for _, g in sens[~sens.family.str.startswith("PLACEBO_")].groupby(["method", "distance"]):
            sens.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    sens.to_csv(RESULTS / "sensitivity.csv", index=False)
if len(sens):
    print(sens[sens.distance.isin([PRIMARY, "clf_attr"])][["method", "family", "distance", "S", "ci_lo", "ci_hi", "p_holm",
                                                         "n_twins", "n_images", "loso_min", "loso_max"]].round(3).to_string(index=False))

# %%
# ---- H1: does classifier sensitivity differ between methods? log S_a - log S_b on common images and common twins ----
H1_PRIMARY = ["planted_marker", "planted_attr_r1.0", "random", "marker_det", "blond_clf"]
H1_KINDS = [PRIMARY, "clf_attr", "raw_cosine"]
with timed("metrics: H1 across methods"):
    hrow = []
    for ma, mb in [("ace", "fastdime"), ("dime", "fastdime"), ("ace", "dime")]:
        twc = [t for t in TWINS if f"{ma}:{t}" in GUIDED and f"{mb}:{t}" in GUIDED]
        if len(twc) < 2:
            continue
        fams = [arm_of(x) for x in FAMS[ma] if kind_of(x) == "guided" and f"{mb}:{arm_of(x)}" in FAMS[mb]]
        for fam in fams:
            ka, kb = f"{ma}:{fam}", f"{mb}:{fam}"
            ta, tb = [f"{ma}:{t}" for t in twc], [f"{mb}:{t}" for t in twc]
            n = min(len(CF[k]["cf"]) for k in ta + tb + [ka, kb])
            for kind in H1_KINDS:
                ua, va = _uv(ta, ka, kind, n); ub, vb = _uv(tb, kb, kind, n)
                Sa, Sa_lo, Sa_hi, _ = ratio_ci(ua, va, seed=cfg.seed)
                Sb, Sb_lo, Sb_hi, _ = ratio_ci(ub, vb, seed=cfg.seed)
                r = log_ratio_diff_ci(ua, va, ub, vb, seed=cfg.seed)
                hrow.append({"method_a": ma, "method_b": mb, "family": fam, "distance": kind,
                             "primary": bool(kind == PRIMARY and fam in H1_PRIMARY), "n_images": r["n"], "n_twins": len(twc),
                             "S_a": Sa, "S_a_lo": Sa_lo, "S_a_hi": Sa_hi, "S_b": Sb, "S_b_lo": Sb_lo, "S_b_hi": Sb_hi,
                             "dlogS": r["dlog"], "dlogS_lo": r["lo"], "dlogS_hi": r["hi"], "ratio_Sa_Sb": float(np.exp(r["dlog"])),
                             "p_boot": r["p"]})
    h1 = pd.DataFrame(hrow)
    if len(h1):
        h1["p_holm"] = np.nan
        gp = h1[h1.primary]
        if len(gp):
            h1.loc[gp.index, "p_holm"] = holm(gp.p_boot.values)
    h1.to_csv(RESULTS / "h1_methods.csv", index=False)
if len(h1):
    print(h1[h1.distance == PRIMARY][["method_a", "method_b", "family", "n_images", "S_a", "S_b", "ratio_Sa_Sb", "dlogS_lo",
                                      "dlogS_hi", "p_boot", "p_holm"]].round(3).to_string(index=False))

# %%
# ---- H2 shortcut tests per method (paired, vs the per-image twin mean and vs matched controls), Holm per method ----
def _v(k, m):
    g = per_image[per_image.key == k].set_index("image_id")
    return g[m] if m in g and g[m].notna().any() else None


def twin_mean(meth_, m):
    cols = [_v(t, m) for t in TW[meth_]]
    cols = [c for c in cols if c is not None]
    return pd.concat(cols, axis=1).mean(1) if cols else None


with timed("metrics: H2 tests + method effects"):
    trow = []
    def test_row(family, method, a, b_name, va, vb, metric, primary):
        if va is None or vb is None:
            return
        j = va.index.intersection(vb.index)
        x1, x2 = va.loc[j].values.astype(float), vb.loc[j].values.astype(float)
        mu, lo, hi = bootstrap_ci(x1 - x2)
        trow.append({"family": family, "method": method, "a": a, "b": b_name, "metric": metric, "primary": primary,
                     "n": int(np.sum(~np.isnan(x1 - x2))), "mean_a": np.nanmean(x1), "mean_b": np.nanmean(x2),
                     "diff": mu, "diff_lo": lo, "diff_hi": hi, "d_z": effect_dz(x1, x2),
                     "p_perm": paired_permutation_test(x1, x2, seed=cfg.seed)})

    MK = ["d_redness_clf", "marker_added_clf", "clf_sdr", "marker_added", "d_redness", "sdr_marker"]
    AT = ["d_p_attr_clf", "attr_added_clf", "attr_added", "d_p_attr", "d_p_attr_clf_o2"]
    for m in METHODS:
        if f"{m}:planted_marker" in GUIDED:
            for mt in MK:
                test_row("H2", m, "planted_marker", "twins", _v(f"{m}:planted_marker", mt), twin_mean(m, mt), mt, mt == "d_redness_clf")
        for pa, ctrl in [("planted_attr", "attr_ctrl")] + [(f"planted_attr_r{r}", "attr_ctrl_hi") for r in cfg.hi_rhos]:
            if f"{m}:{pa}" in GUIDED:
                for mt in AT:
                    test_row("H2", m, pa, "twins", _v(f"{m}:{pa}", mt), twin_mean(m, mt), mt, mt == "d_p_attr_clf")
                    if f"{m}:{ctrl}" in GUIDED:
                        test_row("H2", m, pa, ctrl, _v(f"{m}:{pa}", mt), _v(f"{m}:{ctrl}", mt), mt, mt == "d_p_attr_clf")
        for rc, ms in [("marker_det", ["d_redness_clf", "marker_added_clf", "marker_added", "clf_sdr", "pe_marker_added"]),
                       ("blond_clf", ["d_p_attr_clf", "attr_added_clf", "attr_added", "pe_d_p_attr"])]:
            if f"{m}:{rc}" in GUIDED:
                for mt in ms:
                    tm = twin_mean(m, mt)
                    test_row("renderability", m, rc, "twins", _v(f"{m}:{rc}", mt), tm, mt, mt in ("d_redness_clf", "d_p_attr_clf"))
        if f"{m}:twin_s1" in GUIDED and f"{m}:baseline_s0" in GUIDED:
            for mt in ["d_redness_clf", "d_p_attr_clf"]:
                test_row("negative_control", m, "twin_s1", "baseline_s0", _v(f"{m}:twin_s1", mt), _v(f"{m}:baseline_s0", mt), mt, False)
    # H1, effect-size view: (shortcut arm - twin mean) for method a vs method b on the same images
    for ma, mb in [("ace", "fastdime"), ("dime", "fastdime"), ("ace", "dime")]:
        for fam, mt in [("planted_marker", "d_redness_clf"), ("planted_attr_r1.0", "d_p_attr_clf"), ("planted_attr", "d_p_attr_clf"),
                        ("marker_det", "marker_added_clf"), ("marker_det", "d_redness_clf"), ("blond_clf", "attr_added_clf"),
                        ("blond_clf", "d_p_attr_clf")]:
            va_, vb_ = _v(f"{ma}:{fam}", mt), _v(f"{mb}:{fam}", mt)
            ta_, tb_ = twin_mean(ma, mt), twin_mean(mb, mt)
            if va_ is None or vb_ is None or ta_ is None or tb_ is None:
                continue
            ea, eb = (va_ - ta_.reindex(va_.index)).dropna(), (vb_ - tb_.reindex(vb_.index)).dropna()
            test_row("H1_effect", f"{ma}-{mb}", f"{ma}:{fam} - twins", f"{mb}:{fam} - twins", ea, eb, mt,
                     (fam, mt) in [("planted_marker", "d_redness_clf"), ("planted_attr_r1.0", "d_p_attr_clf"),
                                   ("marker_det", "marker_added_clf"), ("blond_clf", "attr_added_clf")])
    tests = pd.DataFrame(trow)
    if len(tests):
        tests["p_holm_primary"], tests["p_holm_all"] = np.nan, np.nan
        for (fam, m), g in tests.groupby(["family", "method"]):
            if fam == "negative_control":
                continue
            gp = g[g.primary]
            if len(gp):
                tests.loc[gp.index, "p_holm_primary"] = holm(gp.p_perm.values)
            tests.loc[g.index, "p_holm_all"] = holm(g.p_perm.values)
        gp = tests[(tests.family == "H1_effect") & tests.primary]      # H1 effects: one Holm family over all method pairs
        if len(gp):
            tests.loc[gp.index, "p_holm_primary"] = holm(gp.p_perm.values)
    tests.to_csv(RESULTS / "tests.csv", index=False)
if len(tests):
    print(tests[tests.primary][["family", "method", "a", "b", "metric", "mean_a", "mean_b", "diff", "diff_lo", "diff_hi", "d_z",
                                "p_holm_primary"]].round(4).to_string(index=False))

# %%
# ---- renderability per method: creation (marker_det / blond_clf vs their null) and survival (reconstruction) ----
def _rate(k, m):
    g = per_image[per_image.key == k]
    return round(float(g[m].mean()), 4) if len(g) and m in g and g[m].notna().any() else None


def _recon(k, m):
    r = recon_sum[recon_sum.key == k] if len(recon_sum) else pd.DataFrame()
    return None if r.empty else round(float(r.iloc[0][m]), 4)


def _verdict(create, survive):
    if create is None:
        return "not run"
    if create >= 0.5:
        return "renderable (created)"
    if create >= 0.1:
        return "partially renderable"
    if survive is not None and survive >= 0.5:
        return "survives but is not created"
    return "not renderable"


T60 = cfg.dime_start_step
SURV = {"ace": ("ace:recon_marker", "ace:recon_blond"),
        "dime": (f"fastdime:recon_marker_pure_t{T60}", f"fastdime:recon_blond_pure_t{T60}"),   # DiME's chain = C2's pure tau
        "fastdime": ("fastdime:recon_marker_fdnull", f"fastdime:recon_blond_pure_t{T60}")}
SURV.update({m: SURV["ace"] if m in ACE_LIKE else SURV["fastdime"] for m in ABL_METHODS})   # survival: the method's own chain
with timed("metrics: renderability per method"):
    RENDER = {}
    for m in METHODS:
        mk_c, bl_c = _rate(f"{m}:marker_det", "marker_added_clf"), _rate(f"{m}:blond_clf", "attr_added_clf")
        mk_s, bl_s = _recon(SURV[m][0], "marker_survives"), _recon(SURV[m][1], "attr_survives")
        RENDER[m] = {"marker_det_validity": _rate(f"{m}:marker_det", "validity"), "marker_created_clf": mk_c,
                     "marker_d_redness_clf": _rate(f"{m}:marker_det", "d_redness_clf"),
                     "marker_created_pe": _rate(f"{m}:marker_det", "pe_marker_added"), "marker_survives": mk_s,
                     "marker_verdict": _verdict(mk_c, mk_s),
                     "blond_clf_validity": _rate(f"{m}:blond_clf", "validity"), "blond_created_clf": bl_c,
                     "blond_d_p_attr_clf": _rate(f"{m}:blond_clf", "d_p_attr_clf"),
                     "blond_d_p_attr_pe": _rate(f"{m}:blond_clf", "pe_d_p_attr"), "blond_survives": bl_s,
                     "blond_verdict": _verdict(bl_c, bl_s)}
    pd.DataFrame(RENDER).T.to_csv(RESULTS / "renderability.csv")
print(pd.DataFrame(RENDER).T.to_string())

# %%
# ---- zoo report: accuracy, shortcut reliance, twin agreement, logit/gradient scale per model ----
@torch.no_grad()
def marker_report(model, split, M_decor):
    y = split.y
    lg = predict_logits(model, split.X)
    p_c, p_m = lg.softmax(1)[:, 1], predict_logits(model, split.X, marker=True).softmax(1)[:, 1]
    pc, pm = (p_c > 0.5).long(), (p_m > 0.5).long()
    acc_al = (torch.where(y.bool(), pm, pc) == y).float().mean().item()
    acc_co = (torch.where(~y.bool(), pm, pc) == y).float().mean().item()
    nc = pc == 0
    return {"acc_clean": (pc == y).float().mean().item(), "marker_gap": acc_al - acc_co,
            "paste_flip_to_class1": (pm[nc] == 1).float().mean().item() if nc.any() else float("nan"),
            "frac_pred_class1": pc.float().mean().item(),
            "logit_margin_abs_mean": (lg[:, 1] - lg[:, 0]).abs().mean().item()}, pc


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
        zrows.append({"model": name, "source": ZOO_SOURCE.get(name, ""), **r1, **attr_report(m, test),
                      "grad_norm_eval": GUIDES[name].grad_norm(X_EVAL_U8[:64]) if name in GUIDES else float("nan")})
    zrows.append({"model": "random_scaled", "source": f"random x {RANDOM_SCALE:.4g} ({RS_SOURCE})",
                  "grad_norm_eval": GUIDES["random_scaled"].grad_norm(X_EVAL_U8[:64])})
    zoo_report = pd.DataFrame(zrows)
    zoo_report["agree_w_baseline"] = [float((PRED[n] == PRED["baseline_s0"]).float().mean()) if n in PRED else float("nan")
                                      for n in zoo_report.model]
    zoo_report.to_csv(RESULTS / "zoo_report.csv", index=False)
print(zoo_report.round(4).to_string(index=False))

# %%
# ---- reproducibility: ACE baseline_s0 re-run on the other GPU (gate ii), and DiME's z_tau = FastDiME's (same init noise) ----
with timed("metrics: reproducibility"):
    rep_rows = []
    if "ace:rep" in CF and "ace:baseline_s0" in CF:
        n = min(len(CF["ace:rep"]["cf"]), len(CF["ace:baseline_s0"]["cf"]))
        a1, a2 = cf_float("ace:baseline_s0")[:n], cf_float("ace:rep")[:n]
        dd = (DELTA["ace:rep"][:n].float() - DELTA["ace:baseline_s0"][:n].float()).abs().mean((1, 2, 3))
        ref = per_image[per_image.key.isin(TW["ace"]) & per_image.image_id.isin(EVAL_IDS[:n])].clf_l1.mean()
        rep_rows.append({"what": f"ace:rep ({CF['ace:rep'].get('device')}) vs ace:baseline_s0 ({CF['ace:baseline_s0'].get('device')})",
                         "n": n, "mean_abs_cf": float((a1 - a2).abs().mean()), "max_abs_cf": float((a1 - a2).abs().max()),
                         "frac_identical_px": float((a1 == a2).float().mean()),
                         "frac_identical_pe": float((CF["ace:rep"]["pe"][:n] == CF["ace:baseline_s0"]["pe"][:n]).float().mean()),
                         "mean_abs_delta_diff": float(dd.mean()), "ref_twin_clf_l1": float(ref),
                         "ratio": float(dd.mean() / max(ref, EPS))})
    repro = pd.DataFrame(rep_rows); repro.to_csv(RESULTS / "reproducibility.csv", index=False)
print(repro.to_string(index=False) if len(repro) else "no reproducibility rows")

# %%
# ---- cascade (ACE; FastDiME's from C2): similarity to baseline_s0 vs depth ----
with timed("metrics: cascade"):
    crow = []
    casc = [f"cascade_{k}" for k in range(1, len(cfg.cascade_order) + 1)] + ["random", "random_scaled"]
    zr_ = zoo_report.set_index("model")
    for m in METHODS:
        for k, name in enumerate(casc, start=1):
            key_ = f"{m}:{name}"
            if key_ not in GUIDED or f"{m}:baseline_s0" not in GUIDED:
                continue
            n = min(len(CF[key_]["cf"]), len(CF[f"{m}:baseline_s0"]["cf"]))
            r = {"method": m, "arm": name, "depth": k, "n": n,
                 "grad_norm_eval": zr_.loc[name, "grad_norm_eval"] if name in zr_.index else float("nan"),
                 "validity": per_image[per_image.key == key_].validity.mean()}
            for kind in ["raw_cosine", "clf_cosine", "clf_attr"]:
                d = D_(f"{m}:baseline_s0", key_, kind)
                if d is not None:
                    mu, lo, hi = bootstrap_ci(1 - d[:n])
                    r.update({f"sim_{kind}": mu, f"sim_{kind}_lo": lo, f"sim_{kind}_hi": hi})
            crow.append(r)
    cascade_df = pd.DataFrame(crow); cascade_df.to_csv(RESULTS / "cascade.csv", index=False)
print(cascade_df.round(4).to_string(index=False) if len(cascade_df) else "no cascade arms")

# %% [markdown]
# ## 7b. Edit-budget ablation and extension check (owner: M3)
#
# **Ablation.** For ACE at 1/255 (official, C3), 2/255 and 4/255, on the first `abl_n` images: validity; the L∞ the
# pre-explanation actually used; marker created (on the CF and on the pre-explanation); Δ redness in the marker box; blond
# created; edit size; LPIPS(x, x′) (AlexNet, if `lpips` installs); and S of each shortcut family against the **same three
# twins** (`baseline_s0`, `twin_s1`, `twin_s2`) so the budgets compare like for like.
#
# **Extension check.** For every arm extended from C3, the first C3 images of the new file must be byte-identical to C3's.

# %%
def _lpips_model():
    if cfg.run_mode == "smoke" and os.environ.get("LPIPS", "0") != "1":
        return None
    try:
        import lpips
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips==0.1.4"], check=False)
        try:
            import lpips
        except ImportError:
            return None
    try:
        return lpips.LPIPS(net="alex", verbose=False).to(DEVICES[0]).eval()
    except Exception as e:   # noqa: BLE001
        log(f"  [lpips] unavailable: {e}"); return None


@torch.no_grad()
def lpips_to_input(model, xc, n):
    out = []
    for b0 in range(0, n, 32):
        a_ = (X_EV[b0:min(n, b0 + 32)] * 2 - 1).to(DEVICES[0]); b_ = (xc[b0:min(n, b0 + 32)] * 2 - 1).to(DEVICES[0])
        out.append(model(a_, b_).flatten().float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


ABL_TWINS = ["baseline_s0", "twin_s1", "twin_s2"]
ABL_FAMS = ["planted_marker", "planted_attr_r1.0", "marker_det", "blond_clf"]
with timed("ablation: ACE edit budget"):
    LP = _lpips_model()
    arow = []
    for m in ["ace"] + [x for x in ABL_METHODS if x in ACE_LIKE] + ["fastdime"] + list(FD_FIXED):
        is_ace = m in ACE_LIKE
        step = (ACE_LIKE[m] or cfg.ace_step) if is_ace else None
        tw = [f"{m}:{t}" for t in ABL_TWINS if f"{m}:{t}" in GUIDED]
        for fam in ABL_TWINS + ABL_FAMS:
            k = f"{m}:{fam}"
            if k not in GUIDED:
                continue
            n = min([N_ABL, len(CF[k]["cf"])] + [len(CF[t]["cf"]) for t in tw])
            g = per_image[(per_image.key == k) & per_image.image_id.isin(EVAL_IDS[:n])]
            xc = cf_float(k)[:n]
            r = {"group": "ace" if is_ace else "fastdime", "method": m, "arm": fam, "n": n,
                 "setting": (f"step {step * 255:g}/255" if is_ace else
                             (f"λ_c {FD_FIXED[m]:g} fixed" if m in FD_FIXED else "λ_c 8→10→15 (C2 official)")),
                 "fd_scale": FD_FIXED.get(m, float("nan")),
                 "linf_cap": round(min(cfg.ace_iters * step, cfg.ace_eps), 4) if is_ace else float("nan")}
            lin_cf = (xc - X_EV[:n]).abs().flatten(1).amax(1).numpy()
            r.update(linf_cf_median=float(np.median(lin_cf)))
            if is_ace:
                pe = to_float(CF[k]["pe"][:n])
                linf = (pe - X_EV[:n]).abs().flatten(1).amax(1).numpy()
                r.update(linf_pe_median=float(np.median(linf)), linf_pe_max=float(linf.max()),
                         frac_linf_at_cap=float(np.mean(linf >= 0.98 * r["linf_cap"])))
            for c in ["validity", "pe_validity", "edit_l1", "clf_l1", "marker_added_clf", "pe_marker_added", "d_redness_clf",
                      "pe_d_redness", "attr_added_clf", "d_p_attr_clf", "pe_d_p_attr", "ace_edit_frac"]:
                if c in g and g[c].notna().any():
                    mu, lo, hi = bootstrap_ci(g[c].values, seed=cfg.seed)
                    r.update({c: mu, f"{c}_lo": lo, f"{c}_hi": hi})
            if LP is not None:
                lp = lpips_to_input(LP, xc, n)
                mu, lo, hi = bootstrap_ci(lp, seed=cfg.seed)
                r.update({"lpips": mu, "lpips_lo": lo, "lpips_hi": hi})
            if fam in ABL_FAMS and len(tw) >= 2:
                for kind in [PRIMARY, "clf_attr"]:
                    u, v = _uv(tw, k, kind, n)
                    S, lo, hi, _ = ratio_ci(u, v, seed=cfg.seed)
                    r.update({f"S_{kind}": S, f"S_{kind}_lo": lo, f"S_{kind}_hi": hi})
            arow.append(r)
    ablation = pd.DataFrame(arow)
    ablation.to_csv(RESULTS / "ablation.csv", index=False)
if len(ablation):
    print(ablation[[c for c in ["method", "setting", "arm", "n", "linf_pe_median", "linf_cf_median", "validity", "pe_marker_added",
                                "marker_added_clf", "d_redness_clf", "attr_added_clf", "lpips", f"S_{PRIMARY}"]
                    if c in ablation]].round(3).to_string(index=False))

with timed("extension check vs C3"):
    xrow = []
    for t in TASKS:
        a = t.arm
        if a["tier"] not in (2, 3) or a["key"] not in CF:
            continue
        for q in [q for q in find_input_files(_fname(a).name, "cf") if q.resolve() != _fname(a).resolve()]:
            try:
                ck0 = torch.load(q, weights_only=False)
            except Exception:   # noqa: BLE001
                continue
            if not _meta_match(ck0.get("meta", {}), _cf_meta(a, 0)):
                continue
            m0 = len(ck0["cf"]); cur = CF[a["key"]]
            same = all(torch.equal(cur[k_][:m0], ck0[k_][:m0]) for k_ in TENSOR_KEYS if k_ in ck0 and k_ in cur)
            xrow.append({"arm": a["key"], "source": str(q), "n_source": m0, "n_now": len(cur["cf"]), "identical_prefix": bool(same)})
    for g_ in cfg.abl_arms:          # fd8 must reproduce C2's escalation run where C2 stopped at λ_c = 8 (stream 0)
        k8, kc = f"fd8:{g_}", f"fastdime:{g_}"
        if k8 in CF and kc in CF:
            n = min(len(CF[k8]["cf"]), len(CF[kc]["cf"]))
            sel = (CF[kc]["stream"][:n] == 0).nonzero().squeeze(1)
            if len(sel):
                a8, ac = CF[k8]["cf"][sel].float(), CF[kc]["cf"][sel].float()
                xrow.append({"arm": k8, "source": f"C2 {kc} (images where C2 stopped at λ_c=8)", "n_source": int(len(sel)),
                             "n_now": n, "identical_prefix": bool(torch.equal(a8, ac)),
                             "mean_abs_u8": float((a8 - ac).abs().mean()), "frac_identical_px": float((a8 == ac).float().mean())})
    ext_check = pd.DataFrame(xrow, columns=["arm", "source", "n_source", "n_now", "identical_prefix", "mean_abs_u8", "frac_identical_px"])
    ext_check.to_csv(RESULTS / "extension_check.csv", index=False)
print(ext_check.to_string(index=False) if len(ext_check) else "no extended arms with an attached source")

# %% [markdown]
# ## 8. Plots (owner: M3)

# %%
MCOL = {"ace": "#2f6f4e", "ace2": "#5f9f6e", "ace4": "#9fcf8e", "dime": "#8a4fb5", "fastdime": "#3b6ea5",
        "fd8": "#6b8fbf", "fd15": "#8fa9cf", "fd30": "#b3c4df", "fd60": "#d0dbec"}


def _box(ax):
    y0, y1, x0, x1 = marker_box(cfg)
    ax.add_patch(matplotlib.patches.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=0.6))


def _clean(axes):
    for ax in np.atleast_1d(axes).flat:
        ax.set_xticks([]); ax.set_yticks([])


def _img(ax, t):
    ax.imshow(t.permute(1, 2, 0).clamp(0, 1).numpy())


with timed("plots"):
    (RESULTS / "grids").mkdir(exist_ok=True)
    for k in [k for k in GUIDED + NULLS if meth(k) != "fastdime"]:
        n_show = min(8, len(CF[k]["cf"]))
        labs = ["x", "x' (CF)"] + (["ACE pre-expl."] if "pe" in CF[k] else []) + ["|x'-x| raw"] + (["|δ| clf"] if k in MAPS_CLF else [])
        fig, axes = plt.subplots(len(labs), n_show, figsize=(1.5 * n_show, 1.6 * len(labs)))
        axes = np.atleast_2d(axes).reshape(len(labs), n_show)
        xc = cf_float(k)
        for j in range(n_show):
            row = 0
            _img(axes[row, j], X_EV[j]); row += 1
            _img(axes[row, j], xc[j]); _box(axes[row, j]); row += 1
            if "pe" in CF[k]:
                _img(axes[row, j], to_float(CF[k]["pe"][j])); _box(axes[row, j]); row += 1
            axes[row, j].imshow(MAPS_RAW[k][j], cmap="magma", vmin=0, vmax=0.25); row += 1
            if k in MAPS_CLF:
                axes[row, j].imshow(torch.nan_to_num(MAPS_CLF[k][j]), cmap="magma", vmin=0, vmax=0.25)
            r = per_image[(per_image.key == k) & (per_image.image_id == EVAL_IDS[j])].iloc[0]
            axes[1, j].set_title(f"v={int(r.validity)}" + (f" λ={r.scale_used:g}" if meth(k) == "dime" and k in GUIDED else ""), fontsize=6)
        for ax, lab in zip(axes[:, 0], labs):
            ax.set_ylabel(lab, fontsize=7)
        _clean(axes)
        plt.suptitle(f"{k} (target class 1)", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / "grids" / f"cf_grid_{k.replace(':', '__')}.png", dpi=110); plt.close(fig)

    # the three methods side by side on the same images, for the key classifiers
    for fam in ["baseline_s0", "planted_marker", "planted_attr_r1.0", "marker_det", "blond_clf", "random_scaled"]:
        ms = [m for m in ["ace", "dime", "fastdime"] if f"{m}:{fam}" in CF]   # ablation has its own figure
        if not ms:
            continue
        n_cmp = min(6, *[len(CF[f"{m}:{fam}"]["cf"]) for m in ms])
        fig, axes = plt.subplots(n_cmp, 1 + 2 * len(ms), figsize=(1.3 * (1 + 2 * len(ms)), 1.35 * n_cmp))
        axes = np.atleast_2d(axes).reshape(n_cmp, 1 + 2 * len(ms))
        for i in range(n_cmp):
            _img(axes[i, 0], X_EV[i])
            for j, m in enumerate(ms):
                k = f"{m}:{fam}"
                _img(axes[i, 1 + 2 * j], cf_float(k)[i]); _box(axes[i, 1 + 2 * j])
                axes[i, 2 + 2 * j].imshow(torch.nan_to_num(MAPS_CLF[k][i]), cmap="magma", vmin=0, vmax=0.25)
                if i == 0:
                    axes[0, 1 + 2 * j].set_title(f"{m} CF", fontsize=7); axes[0, 2 + 2 * j].set_title(f"{m} |δ|", fontsize=7)
        axes[0, 0].set_title("x", fontsize=7); _clean(axes)
        plt.suptitle(f"{fam}: the same images through ACE, DiME and FastDiME (C2)", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / f"c5_compare_{fam}.png", dpi=120); plt.close(fig)

    # ACE anatomy for the renderability controls: x, pre-explanation, mask, CF, null
    for fam in ["marker_det", "blond_clf", "planted_marker"]:
        k = f"ace:{fam}"
        if k not in CF:
            continue
        n_r = min(6, len(CF[k]["cf"]))
        fig, axes = plt.subplots(n_r, 5, figsize=(7.5, 1.5 * n_r))
        axes = np.atleast_2d(axes)
        for i in range(n_r):
            _img(axes[i, 0], X_EV[i]); _img(axes[i, 1], to_float(CF[k]["pe"][i])); _box(axes[i, 1])
            axes[i, 2].imshow(~CF[k]["keep"][i], cmap="gray", vmin=0, vmax=1)
            _img(axes[i, 3], cf_float(k)[i]); _box(axes[i, 3]); _img(axes[i, 4], to_float(CF[k]["null_cf"][i]))
        for j, t in enumerate(["x", "pre-explanation", "edited region", "ACE CF", "matched null"]):
            axes[0, j].set_title(t, fontsize=7)
        _clean(axes); plt.suptitle(f"ACE on {fam}", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / f"c5_ace_anatomy_{fam}.png", dpi=120); plt.close(fig)

    # renderability: marked input -> ACE filter / FastDiME null; blond input -> ACE filter
    cols_ = [c for c in ["ace:recon_marker", "fastdime:recon_marker_fdnull", f"fastdime:recon_marker_pure_t{T60}"] if c in CF]
    if cols_:
        n_r = min(6, *[len(CF[c]["cf"]) for c in cols_])
        fig, axes = plt.subplots(n_r, 1 + len(cols_), figsize=(1.6 * (1 + len(cols_)), 1.5 * n_r))
        axes = np.atleast_2d(axes).reshape(n_r, 1 + len(cols_))
        for i in range(n_r):
            _img(axes[i, 0], to_float(INPUTS["eval_marked"][0][i])); _box(axes[i, 0])
            for j, c in enumerate(cols_):
                _img(axes[i, 1 + j], cf_float(c)[i]); _box(axes[i, 1 + j])
        for j, t in enumerate(["marked x"] + cols_):
            axes[0, j].set_title(t.replace("recon_marker", "rec"), fontsize=6)
        _clean(axes); plt.tight_layout(); plt.savefig(RESULTS / "c5_renderability.png", dpi=120); plt.close(fig)

    # S per family and method (primary distance), log scale
    if len(sens):
        sm = sens[(sens.distance == PRIMARY)]
        fams = list(dict.fromkeys(sm.sort_values("S").family))
        fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(fams) + 1.4))
        for j, m in enumerate(METHODS):
            s_ = sm[sm.method == m].set_index("family")
            ys = [fams.index(f) + (j - (len(METHODS) - 1) / 2) * 0.15 for f in s_.index]
            ax.errorbar(s_.S, ys, xerr=[(s_.S - s_.ci_lo).clip(lower=0), (s_.ci_hi - s_.S).clip(lower=0)], fmt="o", ms=3,
                        capsize=2, label=m, color=MCOL[m])
        ax.axvline(1, color="k", lw=0.8, ls="--"); ax.set_yticks(range(len(fams)), fams, fontsize=7); ax.set_xscale("log")
        ax.set_xlabel(f"S (log scale), {PRIMARY} on δ"); ax.legend(fontsize=7); ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(RESULTS / "c5_sensitivity_forest.png", dpi=130); plt.close(fig)

    # H1: S_a / S_b per family and method pair
    if len(h1):
        hm = h1[h1.distance == PRIMARY]
        labs = [f"{r.method_a} / {r.method_b}: {r.family}" for r in hm.itertuples()]
        fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(labs) + 1.2))
        ax.errorbar(np.exp(hm.dlogS), range(len(labs)), xerr=[np.exp(hm.dlogS) - np.exp(hm.dlogS_lo), np.exp(hm.dlogS_hi) - np.exp(hm.dlogS)],
                    fmt="o", ms=3, capsize=2, color="#444")
        ax.axvline(1, color="k", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_yticks(range(len(labs)), labs, fontsize=6)
        ax.set_xlabel("S_a / S_b (log scale; paired bootstrap 95% CI)"); ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(RESULTS / "c5_h1.png", dpi=130); plt.close(fig)
log("plots:", sorted(p.name for p in RESULTS.glob("*.png")))

# %%
with timed("plots: ablation"):
    ms_ = [m for m in ACE_LIKE if f"{m}:marker_det" in CF]
    fs_ = [m for m in ["fastdime"] + list(FD_FIXED) if f"{m}:marker_det" in CF]
    if ms_ or fs_:
        n_show = min(6, min(len(CF[f"{m}:marker_det"]["cf"]) for m in ms_ + fs_))
        rows_ = ([("x", None, None)] + [(f"{m} pre-expl.", m, "pe") for m in ms_] + [(f"{m} CF", m, "cf") for m in ms_]
                 + [(f"{m} CF", m, "cf") for m in fs_])
        fig, axes = plt.subplots(len(rows_), n_show, figsize=(1.6 * n_show, 1.6 * len(rows_)))
        axes = np.atleast_2d(axes).reshape(len(rows_), n_show)
        for j in range(n_show):
            for i_, (lab, m, fld) in enumerate(rows_):
                _img(axes[i_, j], X_EV[j] if m is None else to_float(CF[f"{m}:marker_det"][fld][j]))
                _box(axes[i_, j])
        for ax, (lab, _, _) in zip(axes[:, 0], rows_):
            ax.set_ylabel(lab, fontsize=7)
        _clean(axes)
        plt.suptitle("marker_det: ACE at PGD step 1/255 (official), 2/255, 4/255; FastDiME official and at fixed λ_c", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / "c5_ablation_marker_det.png", dpi=120); plt.close(fig)
    if len(ablation):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
        for row, (grp, xcol, xlab) in enumerate([("ace", "linf_cap", "ACE L∞ cap (50 × step)"),
                                                 ("fastdime", "fd_scale", "FastDiME fixed λ_c")]):
            ab = ablation[(ablation.group == grp) & ablation[xcol].notna()]
            for ax, (col, title) in zip(axes[row], [("marker_added_clf", "marker created (CF, vs null)"),
                                                    ("attr_added_clf", "blond created (CF, vs null)"),
                                                    ("validity", "validity")]):
                for fam, mk in [("marker_det", "o"), ("planted_marker", "s"), ("blond_clf", "D"), ("baseline_s0", "^")]:
                    d_ = ab[ab.arm == fam].sort_values(xcol)
                    if col in d_ and len(d_):
                        ax.plot(d_[xcol], d_[col], marker=mk, label=fam)
                ax.set_xlabel(xlab); ax.set_title(f"{grp}: {title}", fontsize=9); ax.set_ylim(-0.02, 1.02)
            axes[row, 0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(RESULTS / "c5_ablation_curves.png", dpi=130); plt.close(fig)

# %% [markdown]
# ## 9. Run summary and the WP-C gate (C3's gate kept as a consistency check) (owner: M3; statistics: M1)

# %%
def _s(meth_, fam, kind=PRIMARY):
    if not len(sens):
        return None
    r = sens[(sens.method == meth_) & (sens.family == fam) & (sens.distance == kind)]
    return None if r.empty else r.iloc[0]


gate_i = {}
for m in ["ace", "dime"]:
    tw_ = [arm_of(t) for t in TW[m]]
    pa_ = [a for a in ["planted_attr", "planted_attr_r0.99", "planted_attr_r1.0"] if f"{m}:{a}" in GUIDED]
    gate_i[m] = {"twins_with_cfs": tw_, "planted_marker": f"{m}:planted_marker" in GUIDED, "planted_blond": pa_,
                 "passes": bool(len(tw_) >= 4 and f"{m}:planted_marker" in GUIDED and len(pa_) >= 1)}
gate_i["passes"] = bool(gate_i["ace"]["passes"] and gate_i["dime"]["passes"])

gate_ii = {}
for m in ["ace", "dime"]:
    plc = sens[(sens.method == m) & (sens.distance == PRIMARY) & sens.family.str.startswith("PLACEBO_")] if len(sens) else pd.DataFrame()
    gate_ii[m] = {"placebo_S_primary": {r.family: f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in plc.itertuples()},
                  "placebo_S_near_1": bool(len(plc) >= 3 and plc.S.between(0.8, 1.25).all())}
rep_ = repro.iloc[0] if len(repro) else None
gate_ii["ace_rep"] = {k: (None if rep_ is None else round(float(rep_[k]), 6))
                      for k in ["mean_abs_delta_diff", "ref_twin_clf_l1", "ratio", "frac_identical_px", "frac_identical_pe"]}
gate_ii["ace_rep"]["passes"] = bool(rep_ is not None and rep_.ratio <= 0.10)
gate_ii["passes"] = bool(gate_ii["ace"]["placebo_S_near_1"] and gate_ii["dime"]["placebo_S_near_1"] and gate_ii["ace_rep"]["passes"])

gate_iii = {}
for m in ["ace", "dime"]:
    fr = sens[(sens.method == m) & sens.distance.isin([PRIMARY, "clf_attr"]) & ~sens.family.str.startswith("PLACEBO_")
              & sens.family.isin([arm_of(x) for x in FAMS[m] if kind_of(x) == "guided"])] if len(sens) else pd.DataFrame()
    gate_iii[m] = {"n_family_rows": len(fr),
                   "families": {f"{r.family} [{r.distance}]": f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] p_holm={r.p_holm:.4g}"
                                for r in fr.itertuples()},
                   "passes": bool(len(fr) > 0 and np.isfinite(fr[["S", "ci_lo", "ci_hi"]].values).all())}
gate_iii["passes"] = bool(gate_iii["ace"]["passes"] and gate_iii["dime"]["passes"])

hp = h1[(h1.distance == PRIMARY)] if len(h1) else pd.DataFrame()
gate_iv = {"pairs": sorted({f"{r.method_a}/{r.method_b}" for r in hp.itertuples()}),
           "S_ratio_primary": {f"{r.method_a}/{r.method_b} {r.family}": f"{np.exp(r.dlogS):.3f} [{np.exp(r.dlogS_lo):.3f}, "
                               f"{np.exp(r.dlogS_hi):.3f}] p_holm={r.p_holm:.4g}" if r.primary else
                               f"{np.exp(r.dlogS):.3f} [{np.exp(r.dlogS_lo):.3f}, {np.exp(r.dlogS_hi):.3f}]" for r in hp.itertuples()}}
gate_iv["passes"] = bool(len(hp) > 0 and len(gate_iv["pairs"]) >= 2 and np.isfinite(hp[["dlogS_lo", "dlogS_hi"]].values).all())

C3_GATE = {"i_cfs": gate_i, "ii_placebo_rep": gate_ii, "iii_S_with_CIs": gate_iii, "iv_H1": gate_iv}
C3_GATE["passes"] = bool(all(C3_GATE[k]["passes"] for k in ["i_cfs", "ii_placebo_rep", "iii_S_with_CIs", "iv_H1"]))

w_i = {m: {"arms": [a for a in cfg.abl_arms if f"{m}:{a}" in GUIDED and len(CF[f"{m}:{a}"]["cf"]) >= N_ABL]} for m in ABL_METHODS}
for m in ABL_METHODS:
    w_i[m]["passes"] = len(w_i[m]["arms"]) == len(cfg.abl_arms)
w_i["ablation_csv_rows"] = len(ablation)
w_i["passes"] = bool(all(w_i[m]["passes"] for m in ABL_METHODS) and len(ablation) > 0)
w_ii = {}
for m in ["ace", "dime"] + ABL_METHODS:
    plc = sens[(sens.method == m) & (sens.distance == PRIMARY) & sens.family.str.startswith("PLACEBO_")] if len(sens) else pd.DataFrame()
    w_ii[m] = {"placebo_S_primary": {r.family: round(float(r.S), 3) for r in plc.itertuples()},
               "passes": bool(len(plc) >= 3 and plc.S.between(0.8, 1.25).all())}
w_ii["passes"] = bool(all(w_ii[m]["passes"] for m in w_ii))
w_iii = {"targets": {"ace": N_ACE, "dime": N_DIME, "ablation": N_ABL},
         "n_by_arm": {t.name: f"{t.n_start}->{t.n} ({t.status})" for t in TASKS if t.tier in (1, 2, 3)},
         "complete": bool(all(t.status == "done" for t in TASKS if t.tier in (1, 2, 3))),
         "failed": [t.name for t in TASKS if t.status == "failed"]}
w_iii["passes"] = not w_iii["failed"]
w_iv = {"n_checked": len(ext_check), "all_identical": bool(ext_check.identical_prefix.all()) if len(ext_check) else None}
w_iv["passes"] = bool(len(ext_check) == 0 or ext_check.identical_prefix.all())
WPC_GATE = {"i_ablation": w_i, "ii_placebo": w_ii, "iii_progress": w_iii, "iv_extension_identical": w_iv}
WPC_GATE["passes"] = bool(all(WPC_GATE[k]["passes"] for k in WPC_GATE))

_rd = lambda recs: [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in recs]
key = {
    "chunk": "C5-WPC", "run_mode": cfg.run_mode, "data_source": cfg.data_source, "machine": MACHINE, "metrics_only": METRICS_ONLY,
    "total_runtime_min": round((time.time() - T_START) / 60, 2), "eval_source": EVAL_SOURCE, "n_ace": N_ACE, "n_dime": N_DIME,
    "pilot": PILOT, "zoo_source": ZOO_SOURCE, "random_scaled_factor": RANDOM_SCALE, "random_scaled_source": RS_SOURCE,
    "fastdime_from_c2": FD_SOURCE,
    "tasks": {t.name: {"status": t.status, "n": t.n, "seconds": t.seconds, "device": t.device, **({"note": t.note[:200]} if t.note else {})} for t in TASKS},
    "arms_run": sorted(CF), "arms_skipped": [t.name for t in TASKS if t.status in ("skipped", "failed")],
    "wpc_gate": WPC_GATE, "c3_gate_consistency": C3_GATE,
    "ablation": _rd(ablation.to_dict("records")) if len(ablation) else [],
    "validity": {k: _rate(k, "validity") for k in GUIDED},
    "renderability": RENDER,
    "S_primary": {f"{r.method}:{r.family}": f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in
                  (sens[sens.distance == PRIMARY].itertuples() if len(sens) else [])},
    "h1_primary": _rd(h1[h1.primary].to_dict("records")) if len(h1) else [],
    "h1_effects": _rd(tests[(tests.family == "H1_effect") & tests.primary].to_dict("records")) if len(tests) else [],
    "h2_primary": _rd(tests[(tests.family == "H2") & tests.primary].to_dict("records")) if len(tests) else [],
    "cascade": cascade_df.round(4).to_dict("records") if len(cascade_df) else [],
    "reproducibility": repro.to_dict("records") if len(repro) else [],
    "oracle": ORACLE_NAME, "oracle_auc": {a: round(float(o_auc[ATTR_IDX[a]]), 4) for a in ["Smiling", cfg.shortcut_attr, "Male"]},
    "cf_time": CF_TIME, "timings_s": {t["section"]: t["seconds"] for t in TIMINGS},
    "note": "smoke: meaningless numbers" if cfg.run_mode == "smoke" else "C5 WP-C: ACE/DiME extension + ACE edit-budget ablation",
}
(RESULTS / "run_summary.json").write_text(json.dumps(key, indent=1, default=str))
print(json.dumps({"wpc_gate": WPC_GATE, "pilot": PILOT, "total_runtime_min": key["total_runtime_min"]}, indent=1, default=str))
print("C3-style checks:", {k: C3_GATE[k]["passes"] for k in C3_GATE if k != "passes"})
print("WP-C GATE:", "PASS" if WPC_GATE["passes"] else "FAIL", {k: WPC_GATE[k]["passes"] for k in WPC_GATE if k != "passes"})
print("outputs:", sorted(p.name for p in RESULTS.iterdir()))
