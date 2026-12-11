# %% [markdown]
# # Gap C · C5: LDCE re-run test (why did C4's repeat of `ldce:baseline_s0` differ?)
#
# **Background (`research/milestones/c4/RESULTS.md`):** C4 re-ran LDCE on `baseline_s0` (12 images) on the *other* GPU.
# The repeat differed from the original by 0.313 of the twins' edit size (rule ≤ 0.10): ~1 grey level per pixel, uniform
# over images. The suspects: fp16 autocast, the second GPU, and batch size.
#
# **This notebook** is C4's code up to the generators (zoo from `gapc-c4-run1`, same eval set, miniSD, 200 DDIM steps,
# LDCE `baseline_s0`, batch 2) and then runs the same 12 explanations four times:
# - GPU 0, fp16 (C4's setting): run A, then run B;
# - GPU 1, fp32 (autocast off for UNet and VAE): run A, then run B.
#
# Rows of `ldce_rep.csv`: same-device fp16 A vs B; same-device fp32 A vs B; fp16 vs fp32; this run's fp16 A vs C4's
# original and C4's re-run (if their CFs are attached). Each row reports identical pixels, the mean |difference| and the
# ratio to the twins' edit size (C4's rule: ≤ 0.10).
#
# **Reading:** if same-device repeats are identical (ratio ≈ 0) the C4 gap came from running on a different GPU. If fp16
# repeats differ but fp32 repeats don't, fp16 is the cause. Either way the fix is to compare repeats on one device.

# %% [markdown]
# ## 1. Setup (owner: M3)

# %%
import os, sys, io, gc, shutil, subprocess, time, math, copy, random, json, itertools, warnings, hashlib, platform, threading, traceback, types
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (must precede CUDA init)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from dataclasses import dataclass, asdict, field
from pathlib import Path
from contextlib import contextmanager

RUN_MODE = os.environ.get("RUN_MODE", "kaggle")
# METRICS_ONLY=1: generate nothing; reuse every arm's CFs from an attached C4 output (results/cf/<method>__<arm>.pt).
METRICS_ONLY = os.environ.get("METRICS_ONLY", "0") == "1"
assert RUN_MODE in ("smoke", "gpusmoke", "kaggle"), RUN_MODE
# gpusmoke: the real path (CelebA-HQ, miniSD, CUDA, fp16) at minimal size: 1-epoch zoo, 6 images, 40 DDIM steps, short token
# training. It checks the code that the CPU smoke cannot reach and measures real per-step timings for run 1.
ON_KAGGLE = Path("/kaggle/input").exists() and Path("/kaggle/working").exists()
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c5ldcerep")).resolve()
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

# One pinned stack for both methods (miniSD single-file loading, TIME's EDICT pipeline), the versions the local smoke test
# ran with. Kaggle's image (Dec 2026) ships diffusers 0.42 + transformers 5.x, which diffusers 0.32 predates. Versions are
# read from package metadata, NOT by importing: importing diffusers and then pip-installing another version into the same
# process leaves a mix of both in sys.modules (gpusmoke v1 died on exactly that). omegaconf/einops are needed to import
# LDCE's own helper functions.
PINS = {"diffusers": "0.32.2", "transformers": "4.57.6", "huggingface_hub": "0.36.2", "tokenizers": "0.22.2"}
if ON_KAGGLE:
    import importlib.metadata as _md

    def _ver(pkg):
        try:
            return _md.version(pkg)
        except _md.PackageNotFoundError:
            return None
    _pk = [f"{k}=={v}" for k, v in PINS.items() if _ver(k) != v] + [p for p in ("omegaconf", "einops") if _ver(p) is None]
    if _pk:
        _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_pk], capture_output=True, text=True)
        print("pip install", _pk, "->", _r.returncode, _r.stdout[-1500:], _r.stderr[-3000:])
    _bad = {k: _ver(k) for k in PINS if _ver(k) != PINS[k]}
    assert not _bad, f"pinned versions not installed: {_bad}"
    assert not any(m.split(".")[0] in ("diffusers", "transformers", "huggingface_hub", "tokenizers") for m in sys.modules), \
        "a pinned package was imported before the install"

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
    try:
        import diffusers, transformers
        info.update(diffusers=diffusers.__version__, transformers=transformers.__version__)
    except Exception:   # noqa: BLE001
        pass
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


def _find(root: Path, names: set) -> dict:
    found = {}
    for d, files in walk_inputs(root):
        for n in names & set(files):
            found.setdefault(n, d / n)
    return found


def locate_celebahq():
    """CelebAMask-HQ (Kaggle ipythonx/celebamaskhq) for images + 40 attributes + the HQ->CelebA mapping, and CelebA's
    list_eval_partition.csv (jessicali9530/celeba-dataset) for the official split of each source image (C0's join)."""
    f = _find(INPUT_ROOT, {"CelebAMask-HQ-attribute-anno.txt", "CelebA-HQ-to-CelebA-mapping.txt", "list_eval_partition.csv"})
    if len(f) < 3:
        return None
    img_dir = f["CelebAMask-HQ-attribute-anno.txt"].parent / "CelebA-HQ-img"
    if not (img_dir / "0.jpg").exists():
        return None
    return {"attr_txt": f["CelebAMask-HQ-attribute-anno.txt"], "mapping_txt": f["CelebA-HQ-to-CelebA-mapping.txt"],
            "partition_csv": f["list_eval_partition.csv"], "img_dir": img_dir}


def find_input_files(name: str, parent: str = None):
    """All files called `name` under /kaggle/input (kernel sources, e.g. an earlier C4 run), optionally in a dir `parent`."""
    hits = []
    for d, files in walk_inputs(INPUT_ROOT):
        if name in files and (parent is None or d.name == parent):
            hits.append(d / name)
    return sorted(hits)


HQ = locate_celebahq() if RUN_MODE != "smoke" else None
DATA_SOURCE = "celebahq" if HQ else "synthetic"
if RUN_MODE != "smoke" and HQ is None:
    print("!" * 100 + "\n[data] No CelebAMask-HQ (+ CelebA partition) under", INPUT_ROOT, "-> FALLING BACK TO SMOKE MODE.\n"
          "       Attach ipythonx/celebamaskhq and jessicali9530/celeba-dataset.\n" + "!" * 100)
    RUN_MODE = "smoke"
print("CelebA-HQ:", {k: str(v) for k, v in HQ.items()} if HQ else None, "| effective RUN_MODE:", RUN_MODE)
if INPUT_ROOT.exists():
    print("inputs:", sorted(p.name for p in INPUT_ROOT.iterdir()))

# %%
@dataclass
class Config:
    run_mode: str = RUN_MODE
    data_source: str = DATA_SOURCE
    results_dir: str = str(WORK_DIR / "results")
    ckpt_dir: str = str(WORK_DIR / "checkpoints")
    cache_dir: str = "/tmp/c4_cache" if ON_KAGGLE else str(WORK_DIR / "cache")
    image_size: int = 256
    target_attr: str = "Smiling"
    shortcut_attr: str = "Blond_Hair"
    decode_procs: int = os.cpu_count() or 2
    decode_threads: int = 16
    # zoo: the C2 recipe at 256 px (ResNet-18 from scratch, AdamW, one-cycle, AMP, BN recalibration, h-flip)
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 5e-4
    amp: bool = True
    full_epochs: int = 10              # full CelebA-HQ train split (24,183 images) -> ~240k samples (C0: 250k)
    hi_epochs: int = 20                # nested Blond subsets (n = 4,724)
    mdet_epochs: int = 3
    blond_epochs: int = 20
    oracle_epochs: int = 8
    twin_seeds: tuple = (0, 1, 2, 3, 4)
    marker_size: int = 16              # C2's 8 px marker at 128 px, scaled x2; box (16:32, 16:32)
    marker_color: tuple = (1.0, 0.0, 0.0)
    marker_seed: int = 7
    marker_rho: float = 0.99
    test_marker_seed: int = 123
    hi_rhos: tuple = (1.0,)
    hi_n_train: int = 30_000
    hi_sample_seed: int = 21
    mdet_flag_seed: int = 99
    random_seed: int = 1234
    n_test_cell: int = 400             # decorrelated test set: up to 400 per (Smiling x Blond) cell
    # eval set and budget
    n_eval_max: int = 48
    n_ldce_min: int = 24
    n_time_min: int = 24
    n_rep: int = 12                    # LDCE baseline_s0 re-run on the other GPU
    n_shipped: int = 8                 # shipped LDCE config (guidance=free)
    n_sub: int = 16                    # consensus ablation, reconstruction/survival tests
    pilot_n: int = 2
    pilot_ldce_steps: int = 8
    pilot_tok_iters: int = 10
    kernel_budget_s: float = float(os.environ.get("KERNEL_BUDGET_S", 7.5 * 3600))
    reserve_s: float = float(os.environ.get("RESERVE_S", 2700))
    n_workers: int = int(os.environ.get("N_WORKERS", "0"))
    # generator: miniSD (SD v1 fine-tuned at 256 px), loaded into diffusers from the original checkpoint
    sd_repo: str = "justinpinkney/miniSD"
    sd_rev: str = "158053c5eab6d2700a315bf6d6b307a739391082"
    sd_file: str = "miniSD.ckpt"
    sd_size: int = 4265380512
    sd_sha256: str = "4c7a1d6dea94a30422aded2c1c188267c894b2ab9024fc69a8aaa12dbf7c1b59"
    gen_amp: bool = True               # fp16 autocast for UNet/VAE (fp32 weights)
    # LDCE: README "CelebA HQ (Table 6)" + configs/ldce/v1_celebAHQ.yaml @6519597, guidance = projected
    ldce_ddim_steps: int = 500
    ldce_ddim_steps_fallback: int = 200
    ldce_strength: float = 0.502
    ldce_scale: float = 3.0
    ldce_lambda_c: float = 4.0
    ldce_lambda_d: float = 3.3
    ldce_deg: float = 55.0
    ldce_prompt: str = "a photo of a smiling person"
    ldce_batch: int = 2
    ldce_loss_scale: float = 1.0       # both scores are renormalised, so a constant scale cannot change the result. gpusmoke v2:
    # 1024 overflowed fp16 in the VAE-decoder backward (per-pixel grad 512 on a 196k-pixel L1 sum) -> NaN latents.
    # TIME (-mini): generate-ce.py README command @3ee4f96, miniSD at 256 px, reduced token training
    time_levels: tuple = (15, 20, 25, 35)
    time_total_steps: int = 50
    time_gs: float = 4.0
    time_p: float = 0.93
    time_tok_iters: int = 600
    time_tok_bs: int = 8
    time_tok_lr: float = 1e-3
    time_tok_wd: float = 1e-4
    time_tok_betas: tuple = (0.9, 0.999)
    time_tok_eps: float = 1e-9
    time_ctx_tokens: tuple = ("|<C*1>|", "|<C*2>|", "|<C*3>|")
    time_ctx_init: tuple = ("centered", "realistic", "celebrity")
    time_neg_tokens: tuple = ("|<AN*1>|", "|<AN*2>|", "|<AN*3>|")
    time_neg_init: tuple = ("serious", "serious", "serious")
    time_pos_tokens: tuple = ("|<AP*1>|", "|<AP*2>|", "|<AP*3>|")
    time_pos_init: tuple = ("smile", "smile", "smile")
    time_base_prompt: str = "A |<C*1>| |<C*2>| |<C*3>| photo"
    # stats
    n_boot: int = 2000
    n_perm: int = 5000
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        if self.run_mode == "smoke":   # tiny CPU run: synthetic 32 px faces, tiny random SD pipeline
            self.image_size, self.marker_size, self.batch_size, self.lr = 32, 4, 64, 1e-3
            self.full_epochs, self.hi_epochs, self.mdet_epochs, self.blond_epochs, self.oracle_epochs = 2, 2, 1, 1, 2
            self.hi_n_train, self.n_test_cell = 400, 40
            self.n_eval_max, self.n_ldce_min, self.n_time_min, self.n_rep, self.n_shipped, self.n_sub = 6, 4, 4, 2, 2, 2
            self.pilot_n, self.pilot_ldce_steps, self.pilot_tok_iters = 1, 2, 2
            self.ldce_ddim_steps, self.ldce_ddim_steps_fallback = 20, 10
            self.time_levels, self.time_total_steps, self.time_tok_iters, self.time_tok_bs = (2, 3, 4, 5), 10, 3, 2
            self.n_boot, self.n_perm, self.device, self.amp, self.gen_amp = 200, 500, "cpu", False, False
            self.kernel_budget_s = float(os.environ.get("KERNEL_BUDGET_S", 3600))
            self.reserve_s = float(os.environ.get("RESERVE_S", 120))
        if self.run_mode == "gpusmoke":
            self.full_epochs = self.hi_epochs = self.mdet_epochs = self.blond_epochs = self.oracle_epochs = 1
            self.n_eval_max, self.n_ldce_min, self.n_time_min, self.n_rep, self.n_shipped, self.n_sub = 6, 4, 4, 2, 2, 2
            self.pilot_n, self.pilot_ldce_steps, self.pilot_tok_iters = 2, 4, 10
            self.ldce_ddim_steps, self.ldce_ddim_steps_fallback = 40, 20
            self.time_tok_iters = 30
            self.n_boot, self.n_perm = 300, 500
            self.kernel_budget_s = float(os.environ.get("KERNEL_BUDGET_S", 3000))
            self.reserve_s = float(os.environ.get("RESERVE_S", 600))
        if self.device == "cpu":
            self.amp = self.gen_amp = False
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
# ## 2. Data: CelebA-HQ at 256 px (owner: M3)
# - CelebAMask-HQ images (1024 px) are decoded with PIL `draft` straight to 256 px (JPEG DCT scaling, exact 1/4).
# - Attributes ship with the dataset; the HQ→CelebA mapping gives each image the official CelebA partition
#   (24,183 train / 2,993 val / 2,824 test, C0's join).
# - Training sets: the full train split (twins, marker models, oracle) and nested (Smiling × Blond) subsets at ρ = 0.5
#   and 1.0 with the same n (C2's construction).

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


def _decode_chunk(args):
    paths, size, n_threads = args
    from concurrent.futures import ThreadPoolExecutor
    def _read(p):
        with open(p, "rb") as f:
            return f.read()
    with ThreadPoolExecutor(n_threads) as ex:
        blobs = list(ex.map(_read, paths))
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for k, b in enumerate(blobs):
        with Image.open(io.BytesIO(b)) as im:
            im.draft("RGB", (size, size))
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BICUBIC)
            out[k] = np.asarray(im, dtype=np.uint8)
    return out


class HQStore:
    """Decode-on-demand image store (memory dict), forked process pool."""
    def __init__(self, img_dir: Path, size: int):
        self.img_dir, self.size = Path(img_dir), size
        self.mem: dict = {}

    def get(self, ids, tag: str) -> torch.Tensor:
        ids = [str(i) for i in ids]
        missing = list(dict.fromkeys(i for i in ids if i not in self.mem))
        if missing:
            self._decode(missing, tag)
        return torch.from_numpy(np.stack([self.mem[i] for i in ids])).permute(0, 3, 1, 2).contiguous()

    def _decode(self, ids, tag):
        import multiprocessing as mp
        t0 = time.time()
        paths = [str(self.img_dir / i) for i in ids]
        jobs = [(paths[i:i + 128], self.size, cfg.decode_threads) for i in range(0, len(paths), 128)]
        with mp.get_context("fork").Pool(cfg.decode_procs) as pool:
            parts = list(pool.imap(_decode_chunk, jobs))
        for i, a in zip(ids, np.concatenate(parts)):
            self.mem[i] = a
        dt = time.time() - t0
        log(f"  decoded {tag}: {len(ids)} images in {dt:.1f}s ({len(ids) / max(dt, 1e-9):.0f} img/s)")


class SyntheticFaces:
    # Tiny CPU stand-in for CelebA (smoke mode; same as C0-C3). Smiling = mouth bar, Blond_Hair = yellow top rows.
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
        self.pos = {str(i): k for k, i in enumerate(ids)}; self.X = X; self.mem = {}
    def get(self, ids, tag: str) -> torch.Tensor:
        return self.X[[self.pos[str(i)] for i in ids]].clone()


def hq_table() -> pd.DataFrame:
    attr = pd.read_csv(HQ["attr_txt"], sep=r"\s+", skiprows=1)        # index = HQ file name, e.g. "0.jpg"
    attr.index.name = "hq_file"; attr = attr.reset_index()
    assert list(attr.columns[1:]) == CELEBA_ATTRS
    mp_ = pd.read_csv(HQ["mapping_txt"], sep=r"\s+")                   # idx, orig_idx, orig_file
    mp_["hq_file"] = mp_["idx"].astype(str) + ".jpg"
    hq = mp_.merge(attr, on="hq_file", validate="one_to_one")
    part = pd.read_csv(HQ["partition_csv"])
    hq = hq.merge(part, left_on="orig_file", right_on="image_id", how="left").drop(columns="image_id")
    hq[CELEBA_ATTRS] = (hq[CELEBA_ATTRS] == 1).astype(np.int64)
    hq.insert(0, "image_id", hq["hq_file"])
    assert hq.partition.notna().all(), "HQ images without a CelebA partition"
    return hq


def make_split(df: pd.DataFrame, name: str) -> Split:
    X = STORE.get(df.image_id.tolist(), name)
    return Split(name, X, torch.as_tensor(df[CELEBA_ATTRS].values, dtype=torch.long), df.image_id.values.astype(str))


def nested_subsets(df: pd.DataFrame, attr: str, rhos, n: int, seed: int) -> dict:
    """C2: P(Smiling)=0.5, P(attr|Smiling)=rho, P(attr|not Smiling)=1-rho, one shuffled order per cell, every rho takes a
    prefix -> nested subsets. n is the same for all rhos (capped by the scarcest cell)."""
    S, A = df[cfg.target_attr].values, df[attr].values
    cells = {(s, a): df[(S == s) & (A == a)].sample(frac=1.0, random_state=seed + 10 * s + a) for s in (0, 1) for a in (0, 1)}
    need = lambda r: {(1, 1): r / 2, (0, 0): r / 2, (1, 0): (1 - r) / 2, (0, 1): (1 - r) / 2}
    n_feas = min(len(cells[c]) / w for r in rhos for c, w in need(r).items() if w > 0)
    n = int(min(n, n_feas)) // 2 * 2
    return {r: pd.concat([cells[c].iloc[: int(round(w * n))] for c, w in need(r).items() if round(w * n) > 0]).sort_index()
            for r in rhos}


def balanced_cells(df: pd.DataFrame, attr: str, n_cell: int, seed: int) -> pd.DataFrame:
    parts = []
    for s in (0, 1):
        for a in (0, 1):
            cell = df[(df[cfg.target_attr] == s) & (df[attr] == a)]
            parts.append(cell.sample(n=min(n_cell, len(cell)), random_state=seed + 10 * s + a))
    return pd.concat(parts).sort_index()


with timed("data: tables + decode"):
    if DATA_SOURCE == "celebahq":
        TAB = hq_table()
        STORE = HQStore(HQ["img_dir"], cfg.image_size)
    else:
        _syn = SyntheticFaces(1600, cfg.image_size, seed=1)
        TAB = pd.DataFrame(_syn.attr.numpy(), columns=CELEBA_ATTRS)
        TAB.insert(0, "image_id", [f"syn_{i}" for i in range(len(TAB))])
        TAB["partition"] = np.where(np.random.default_rng(0).random(len(TAB)) < 0.7, 0, 2)
        STORE = ArrayStore(TAB.image_id, _syn.X)
    TR_ALL, TE_ALL = TAB[TAB.partition == 0], TAB[TAB.partition == 2]
    log(f"  CelebA-HQ partitions: train={len(TR_ALL)} test={len(TE_ALL)}; P(Smiling | train)={TR_ALL[cfg.target_attr].mean():.3f}")
    HI_DFS = nested_subsets(TR_ALL, cfg.shortcut_attr, (0.5,) + tuple(cfg.hi_rhos), cfg.hi_n_train, cfg.hi_sample_seed)
    for r, d in HI_DFS.items():
        a, s_ = d[cfg.shortcut_attr].values, d[cfg.target_attr].values
        log(f"  nested rho={r}: n={len(d)} P(smile)={s_.mean():.3f} P(A|S=1)={a[s_ == 1].mean():.3f} P(A|S=0)={a[s_ == 0].mean():.3f}")
    test_df = balanced_cells(TE_ALL, cfg.shortcut_attr, cfg.n_test_cell, cfg.seed)
    FULL = make_split(TR_ALL, "train_full")            # one shared copy for every full-data model and TIME's token training
    FULL_POS = {i: k for k, i in enumerate(FULL.ids)}
    test = make_split(test_df, "test_dec")
    log(f"  train X {tuple(FULL.X.shape)} ({FULL.X.numel() / 2**30:.2f} GB); test_dec n={len(test)}")


def sub_split(df: pd.DataFrame, name: str) -> Split:
    """A subset of the train split, taken from FULL (no second decode)."""
    idx = torch.as_tensor([FULL_POS[str(i)] for i in df.image_id])
    return Split(name, FULL.X[idx], FULL.attr[idx], FULL.ids[idx.numpy()])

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


def _u8(x):
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


M_TEST = torch.rand(len(test), generator=torch.Generator().manual_seed(cfg.test_marker_seed)) < 0.5

# %% [markdown]
# ## 3. Classifier zoo at 256 px (owner: M2) and the attribute oracle (owner: M1)
#
# | Model | Data / labels | Role |
# |---|---|---|
# | `baseline_s0`, `twin_s1`–`twin_s4` | full train, Smiling | seed twins (denominator of S) |
# | `planted_marker` | full train, Smiling, red 16 × 16 marker with ρ = 0.99 | off-manifold shortcut |
# | `planted_attr_r1.0` / `attr_ctrl_hi` | nested subsets ρ = 1.0 / 0.5, same n | on-manifold shortcut / matched control |
# | `marker_det`, `blond_clf` | marker presence / Blond_Hair | renderability controls |
# | `random` | fresh init | supporting only |
# | `oracle_hq40` | full train, 40 attributes (multi-label) | attribute-change vectors (H2) |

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
    meta = {"name": name, "seed": seed, "epochs": epochs, "n_train": len(ids),
            "train_ids_hash": hashlib.sha1("|".join(map(str, ids)).encode()).hexdigest()[:12], "multilabel": multilabel,
            "num_outputs": num_outputs, "rho": rho, "image_size": cfg.image_size, "marker_size": cfg.marker_size,
            "marker_seed": cfg.marker_seed if marker else None, "bs": cfg.batch_size, "lr": cfg.lr,
            "wd": cfg.weight_decay, "amp": cfg.amp, "data_source": cfg.data_source, "version": "c4-1"}
    if extra:
        meta.update(extra)
    return meta


def find_checkpoint(name: str, meta: dict):
    fp = _fp(meta)
    for c in [CKPTS / f"{name}.pt"] + find_input_files(f"{name}.pt", "checkpoints"):
        if not c.exists():
            continue
        try:
            ck = torch.load(c, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            log(f"  [ckpt] cannot read {c}: {e}"); continue
        if ck.get("fingerprint") == fp:
            if c != CKPTS / f"{name}.pt":
                shutil.copyfile(c, CKPTS / f"{name}.pt")
            return c, ck
        diff = {k: (ck.get("meta", {}).get(k), v) for k, v in meta.items() if ck.get("meta", {}).get(k) != v}
        log(f"  [ckpt] {c}: fingerprint mismatch, ignoring. (found, expected): {diff}")
    return None, None


def batch_iter(split, Xdev, order, bs, gen, marker_flags, augment, device, labels):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        xb = to_float(Xdev[idx.to(Xdev.device)].to(device, non_blocking=True))
        if augment:
            flip = (torch.rand(len(idx), generator=gen) < 0.5).to(device)
            xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(-1), xb)
        if marker_flags is not None:
            xb = add_marker(xb, cfg, marker_flags[idx])
        yield xb.contiguous(memory_format=torch.channels_last), labels[idx].to(device)


def _device_copy(split, device):
    """GPU-resident copy if it fits in 35 % of free memory; else the CPU tensor (no pinned duplicate: RAM is shared)."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if split.X.numel() < 0.35 * free:
            return split.X.to(device)
    return split.X


@torch.no_grad()
def recalibrate_bn(model, split, Xdev, marker_flags, labels, seed, device, max_batches=50):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None
    model.train()
    g = torch.Generator().manual_seed(seed + 10_000)
    order = torch.randperm(len(split), generator=g)[: max_batches * cfg.batch_size]
    for xb, _ in batch_iter(split, Xdev, order, cfg.batch_size, g, marker_flags, True, device, labels):
        with torch.autocast(device.type, enabled=cfg.amp):
            model(xb)
    for bn in bns:
        bn.momentum = 0.1
    model.eval()


@torch.no_grad()
def predict_logits(model, X, marker=None, bs=256, device=None):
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


def train_classifier(name, split, meta, seed, device, marker_flags=None, labels=None, num_outputs=2, multilabel=False):
    fp = _fp(meta)
    labels = (split.attr.float() if multilabel else split.y) if labels is None else labels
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
        for xb, yb in batch_iter(split, Xdev, torch.randperm(len(split), generator=gen), cfg.batch_size, gen,
                                 marker_flags, True, device, labels):
            with torch.autocast(device.type, enabled=cfg.amp):
                out = model(xb).float()
                loss = F.binary_cross_entropy_with_logits(out, yb) if multilabel else F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(xb); n += len(xb)
        tlog.append({"epoch": ep + 1, "loss": tot / n, "seconds": round(time.time() - t0, 1)})
        log(f"  [{name}] epoch {ep + 1}/{epochs} loss={tot / n:.4f} ({time.time() - t0:.0f}s, {device})")
    recalibrate_bn(model, split, Xdev, marker_flags, labels, seed, device)
    del Xdev
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.save({"fingerprint": fp, "meta": meta, "state_dict": model.state_dict(), "log": tlog}, CKPTS / f"{name}.pt")
    pd.DataFrame(tlog).assign(model=name).to_csv(RESULTS / f"trainlog_{name}.csv", index=False)
    return model.eval()


def load_ckpt_model(ck, device):
    m = make_resnet18(ck["meta"]["num_outputs"]).to(device).to(memory_format=torch.channels_last)
    m.load_state_dict(ck["state_dict"]); return m.eval()

# %%
SPECS, ZOO_SOURCE = {}, {}

def _spec(name, df, meta, seed, kind="smile", marker_rho=None):
    SPECS[name] = {"df": df, "meta": meta, "seed": seed, "kind": kind, "marker_rho": marker_rho}

_ids_full = TR_ALL.image_id.values
for _s in cfg.twin_seeds:
    _n = "baseline_s0" if _s == 0 else f"twin_s{_s}"
    _spec(_n, TR_ALL, train_meta(_n, _ids_full, _s, cfg.full_epochs), _s)
_spec("planted_marker", TR_ALL, train_meta("planted_marker", _ids_full, 0, cfg.full_epochs, rho=cfg.marker_rho, marker=True), 0,
      kind="marker_planted", marker_rho=cfg.marker_rho)
for _r in cfg.hi_rhos:
    _spec(f"planted_attr_r{_r}", HI_DFS[_r], train_meta(f"planted_attr_r{_r}", HI_DFS[_r].image_id.values, cfg.seed, cfg.hi_epochs,
          rho=_r, extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed}), cfg.seed)
_spec("attr_ctrl_hi", HI_DFS[0.5], train_meta("attr_ctrl_hi", HI_DFS[0.5].image_id.values, cfg.seed, cfg.hi_epochs, rho=0.5,
      extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed}), cfg.seed)
_spec("marker_det", TR_ALL, train_meta("marker_det", _ids_full, 0, cfg.mdet_epochs, marker=True,
      extra={"labels": "marker_presence", "flag_seed": cfg.mdet_flag_seed}), 0, kind="marker_det")
_spec("blond_clf", HI_DFS[0.5], train_meta("blond_clf", HI_DFS[0.5].image_id.values, cfg.seed, cfg.blond_epochs,
      extra={"labels": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed}), cfg.seed, kind="attr_label")
_spec("oracle_hq40", TR_ALL, train_meta("oracle_hq40", _ids_full, 100, cfg.oracle_epochs, num_outputs=40, multilabel=True), 100,
      kind="oracle")


def train_spec(name, device):
    sp = SPECS[name]
    split = FULL if len(sp["df"]) == len(TR_ALL) else sub_split(sp["df"], name)
    flags, labels = None, None
    if sp["kind"] == "marker_planted":
        flags = correlated_marker_flags(split.y, sp["marker_rho"], cfg.marker_seed)
    elif sp["kind"] == "marker_det":
        flags = torch.rand(len(split), generator=torch.Generator().manual_seed(cfg.mdet_flag_seed)) < 0.5
        labels = flags.long()
    elif sp["kind"] == "attr_label":
        labels = split.attr[:, SC_IDX].clone()
    oracle_ = sp["kind"] == "oracle"
    return train_classifier(name, split, sp["meta"], sp["seed"], device, marker_flags=flags, labels=labels,
                            num_outputs=40 if oracle_ else 2, multilabel=oracle_)


zoo: dict = {}
with timed("zoo: checkpoints or training (2 GPUs)"):
    for n, sp in SPECS.items():
        p_, ck_ = find_checkpoint(n, sp["meta"])
        if ck_ is not None:
            zoo[n] = load_ckpt_model(ck_, DEVICES[0]); ZOO_SOURCE[n] = f"loaded {p_}"
    todo = sorted([n for n in SPECS if n not in zoo], key=lambda n: -len(SPECS[n]["df"]) * SPECS[n]["meta"]["epochs"])
    log("  to train:", todo)
    _q, _ql = list(todo), threading.Lock()

    def _train_worker(dev):
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        while True:
            with _ql:
                if not _q:
                    return
                n = _q.pop(0)
            try:
                m = train_spec(n, dev)
                zoo[n] = m.to(DEVICES[0]).eval(); ZOO_SOURCE[n] = f"trained (C4) on {dev}"
            except Exception:   # noqa: BLE001
                log(f"  [zoo] FAILED {n}\n{traceback.format_exc()[-1500:]}")

    _devs = list(dict.fromkeys(DEVICES)) if DEVICE.type == "cuda" else [DEVICES[0]]
    _ths = [threading.Thread(target=_train_worker, args=(d,), daemon=True) for d in _devs]
    for th in _ths:
        th.start()
    for th in _ths:
        th.join()
    zoo["random"] = make_resnet18(2, seed=cfg.random_seed).to(DEVICES[0]).to(memory_format=torch.channels_last).eval()
    ZOO_SOURCE["random"] = f"fresh init seed {cfg.random_seed} (never trained)"
    missing = [n for n in SPECS if n not in zoo]
    assert not missing, f"zoo models missing: {missing}"
log("zoo:", sorted(zoo))
oracle = zoo.pop("oracle_hq40")
for p in oracle.parameters():
    p.requires_grad_(False)
ORACLE_NAME = "oracle_hq40 (ResNet-18, CelebA-HQ train, 40 attributes)"


def auc_per_column(scores, labels):
    out = np.full(scores.shape[1], np.nan)
    for j in range(scores.shape[1]):
        y = labels[:, j].astype(bool); n1, n0 = y.sum(), (~y).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = pd.Series(scores[:, j]).rank().values
        out[j] = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


@torch.no_grad()
def oracle_probs(X, bs=128):
    dev = next(oracle.parameters()).device
    out = [torch.sigmoid(predict_logits(oracle, X[i:i + bs], device=dev)) for i in range(0, len(X), bs)]
    return torch.cat(out) if out else torch.zeros(0, 40)


with timed("oracle: AUC"):
    o_auc = auc_per_column(oracle_probs(test.X).numpy(), test.attr.numpy())
    pd.DataFrame({"attribute": CELEBA_ATTRS, "auc": o_auc,
                  "prevalence_test_dec": test.attr.float().mean(0).numpy()}).to_csv(RESULTS / "oracle_auc.csv", index=False)
ORACLE_KEEP = torch.as_tensor(np.nan_to_num(o_auc) >= 0.75)
if ORACLE_KEEP.sum() == 0:
    ORACLE_KEEP[:] = True
log(f"oracle: Smiling AUC={o_auc[TARGET_IDX]:.3f} {cfg.shortcut_attr}={o_auc[SC_IDX]:.3f} kept {int(ORACLE_KEEP.sum())}/40")

# %%
class GuidedClassifier:
    """Binary interface: logit = f(x01)[1] - f(x01)[0]. Keeps one model copy per device (lazily) so several GPU workers
    can use the same classifier."""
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
        """x in [-1, 1]. LDCE's wrapper does not clamp (clamp=False there)."""
        x01 = (x + 1) / 2
        lg = self.model_on(x.device)(x01.clamp(0, 1) if clamp else x01).float()
        return (lg[:, 1] - lg[:, 0]) * self.scale

    @torch.no_grad()
    def logit01(self, X, bs=128, device=None):
        device = device or DEVICES[0]
        out = []
        for i in range(0, len(X), bs):
            out.append(self.logit_m11(to_float(X[i:i + bs]).to(device) * 2 - 1).cpu())
        return torch.cat(out) if out else torch.zeros(0)


GUIDES = {n: GuidedClassifier(n, m) for n, m in zoo.items()}
TWINS = ["baseline_s0"] + [f"twin_s{s}" for s in cfg.twin_seeds if s != 0]


def _seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)

# %% [markdown]
# ## 4. miniSD, LDCE and TIME-mini (owner: M3)
# One miniSD pipeline per GPU (diffusers, converted once from the pinned original checkpoint) serves both methods.
#
# **LDCE** (lmb-freiburg/ldce @ `6519597`, MIT). `CCMDDIMSampler.{decode, p_sample_ddim, conditional_score}` with
# `guidance: projected` are ported line by line onto the diffusers UNet/VAE/CLIP; the cone projection
# (`cone_project_chuncked_zero`), the renormalisation (`_renormalize_gradient`) and the DDIM schedule
# (`make_ddim_timesteps`, `make_ddim_sampling_parameters`, `make_beta_schedule`) are **imported from the repo**. Per step:
# one UNet call on [z, z] with ["", prompt]; x̂₀ = D((z − √(1−ᾱ) ε_uncond)/√ᾱ) with gradients through the decoder and
# the UNet; g_c = −√(1−ᾱ) ∇ log σ-BCE(f(x̂₀), 1) zeroed per latent pixel where its angle to ε_cond − ε_uncond exceeds
# 55°; g_d = −√(1−ᾱ) ∇ ‖clamp(x̂₀) − x‖₁; both renormalised to ‖ε_cond − ε_uncond‖; ε = ε_uncond + 3(4 g_c − 3.3 g_d).
# Changes: the classifier swap, per-image CPU-seeded noise (posterior sample and q-sample), no 6 s watchdog, fp16
# autocast with a constant loss scale (scale-free after renormalisation). `guidance: free` (the shipped CelebA config)
# returns ε_uncond + 3(ε_cond − ε_uncond) and never touches the classifier.
#
# **TIME** (guillaumejs2403/TIME @ `3ee4f96`, MIT). The repo's own `core.edict.EDICT` pipeline and
# `core.utils.add_new_tokens` are used unchanged; token training follows `training.py` (ε-MSE, only the new token rows
# get gradients, manual weight decay, AdamW ε = 1e-9, h-flip), at 256 px with 600 × 8 samples instead of 3,000 × 64.

# %%
LDCE_GIT, LDCE_COMMIT = "https://github.com/lmb-freiburg/ldce", "65195978cf84ac56a492fa4f93bc14e42d304cb3"
TIME_GIT, TIME_COMMIT = "https://github.com/guillaumejs2403/TIME", "3ee4f96f021643576af03d7b2ef3c9096e304bfd"
EXT_DIR = Path(os.environ.get("EXT_DIR", "/tmp/c4_ext" if ON_KAGGLE else str(WORK_DIR / "ext")))
SD_DIR = Path(os.environ.get("SD_DIR", "/tmp/c4_sd" if ON_KAGGLE else str(WORK_DIR / "sd")))
EXT_DIR.mkdir(parents=True, exist_ok=True); SD_DIR.mkdir(parents=True, exist_ok=True)


def git_at(url, commit, dst: Path) -> Path:
    if not (dst / ".git").exists():
        subprocess.run(["git", "clone", "-q", url, str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "-q", commit], check=True)
    head = subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == commit, (url, head)
    return dst


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


with timed("generator code: LDCE + TIME repos (pinned)"):
    LDCE_SRC = git_at(LDCE_GIT, LDCE_COMMIT, EXT_DIR / "ldce")
    TIME_SRC = git_at(TIME_GIT, TIME_COMMIT, EXT_DIR / "TIME")
    sys.path.insert(0, str(LDCE_SRC))
    from sampling_helpers import cone_project_chuncked_zero, _renormalize_gradient
    from ldm.modules.diffusionmodules.util import make_ddim_timesteps, make_ddim_sampling_parameters, make_beta_schedule
    sys.path.remove(str(LDCE_SRC))
    sys.path.insert(0, str(TIME_SRC))
    from core.edict import EDICT
    from core.utils import add_new_tokens
    sys.path.remove(str(TIME_SRC))
    from diffusers import StableDiffusionPipeline, DDIMScheduler, DDIMInverseScheduler, DDPMScheduler
    import diffusers.utils.logging as _dlog
    _dlog.set_verbosity_error()

# TIME's schedulers: generate-ce.py builds DDIMScheduler and DDIMInverseScheduler from the --sd_model scheduler config
# (default CompVis/stable-diffusion-v1-4) and training.py a DDPMScheduler from the same. Pinned here (revision 133a221)
# instead of trusting the miniSD conversion's config, where a missing key (e.g. clip_sample) would take another default.
TIME_SCHED_CONFIG = {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear",
                     "trained_betas": None, "set_alpha_to_one": False, "steps_offset": 1, "clip_sample": False,
                     "prediction_type": "epsilon"}


class DDIMInverse016(DDIMInverseScheduler):
    """DDIMInverseScheduler exactly as in diffusers 0.16.1, the version TIME pins (time_env.yml). 0.16.1 uses timesteps
    0, Δ, 2Δ, … (+ steps_offset), steps t -> t + Δ with ᾱ_t = ᾱ[t], and accepts `eta` (EDICT passes it). diffusers ≥ 0.18
    steps t − Δ -> t, which would shift TIME's inversion by one DDIM step against its Denoise; newer versions also reject
    `eta`. Under 0.16.1 a config with set_alpha_to_one = False gives final ᾱ = ᾱ[-1] (never reached at levels ≤ 35/50)."""
    def set_timesteps(self, num_inference_steps, device=None):
        self.num_inference_steps = int(num_inference_steps)
        r = self.config.num_train_timesteps // self.num_inference_steps
        ts = (np.arange(0, self.num_inference_steps) * r).round().copy().astype(np.int64)
        self.timesteps = torch.from_numpy(ts).to(device) + self.config.steps_offset

    def step(self, model_output, timestep, sample, eta=0.0, use_clipped_model_output=False, variance_noise=None, return_dict=True):
        assert self.config.prediction_type == "epsilon" and not self.config.clip_sample
        t = int(timestep); tp = t + self.config.num_train_timesteps // self.num_inference_steps
        a_t = self.alphas_cumprod[t]
        a_p = self.alphas_cumprod[tp] if tp < self.config.num_train_timesteps else self.alphas_cumprod[-1]
        x0 = (sample - (1 - a_t) ** 0.5 * model_output) / a_t ** 0.5
        prev = a_p ** 0.5 * x0 + (1 - a_p) ** 0.5 * model_output
        return (prev, x0) if not return_dict else DDIMSchedulerOutput(prev_sample=prev, pred_original_sample=x0)


from diffusers.schedulers.scheduling_ddim import DDIMSchedulerOutput

# %%
SD_DIFFUSERS = SD_DIR / "minisd_diffusers"
SMOKE_PIPE = "hf-internal-testing/tiny-stable-diffusion-pipe"


class _Stub:
    """Stands in for any class the checkpoint pickles but this image lacks (e.g. pytorch_lightning callbacks)."""
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["_state"] = state


import pickle as _pickle
_LenientPickle = types.ModuleType("_LenientPickle")
_LenientPickle.__dict__.update({k: getattr(_pickle, k) for k in dir(_pickle) if not k.startswith("__")})


class _LenientUnpickler(_pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            log(f"  [miniSD ckpt] stubbing {module}.{name} (not needed: only state_dict is used)")
            return _Stub


_LenientPickle.Unpickler = _LenientUnpickler


def prepare_minisd() -> str:
    """Download miniSD (pinned revision, size + SHA-256), drop everything but the state dict, convert once to diffusers."""
    if cfg.run_mode == "smoke":
        return SMOKE_PIPE
    if (SD_DIFFUSERS / "model_index.json").exists():
        return str(SD_DIFFUSERS)
    dst = SD_DIR / cfg.sd_file
    if not (dst.exists() and dst.stat().st_size == cfg.sd_size):
        tmp = dst.with_suffix(".part")
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(tmp),
                        f"https://huggingface.co/{cfg.sd_repo}/resolve/{cfg.sd_rev}/{cfg.sd_file}"], check=True)
        tmp.rename(dst)
    assert dst.stat().st_size == cfg.sd_size and _sha256(dst) == cfg.sd_sha256, "miniSD size/sha256 mismatch"
    sd = torch.load(dst, map_location="cpu", weights_only=False, pickle_module=_LenientPickle)["state_dict"]   # pinned + hashed
    clean = SD_DIR / "minisd_state_dict.ckpt"
    torch.save({"state_dict": sd}, clean); del sd; gc.collect()
    dst.unlink()
    pipe = StableDiffusionPipeline.from_single_file(str(clean), load_safety_checker=False, safety_checker=None,
                                                    requires_safety_checker=False, torch_dtype=torch.float32)
    pipe.save_pretrained(str(SD_DIFFUSERS)); del pipe; clean.unlink(); gc.collect()
    return str(SD_DIFFUSERS)


class Gen:
    """One miniSD pipeline on one device: LDCE uses its UNet/VAE/CLIP directly, TIME wraps the same modules in EDICT."""
    def __init__(self, device, src):
        self.device = device
        pipe = StableDiffusionPipeline.from_pretrained(src, safety_checker=None, requires_safety_checker=False,
                                                       torch_dtype=torch.float32)
        self.vae, self.unet, self.te, self.tok = pipe.vae, pipe.unet, pipe.text_encoder, pipe.tokenizer
        self.sf = float(self.vae.config.scaling_factor)
        sch = DDIMScheduler.from_config(TIME_SCHED_CONFIG)
        self.edict = EDICT(vae=self.vae, text_encoder=self.te, tokenizer=self.tok, unet=self.unet, scheduler=sch,
                           safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        self.edict.reverse_scheduler = DDIMInverse016.from_config(TIME_SCHED_CONFIG)
        self.edict.set_progress_bar_config(disable=True)
        self.noise_sched = DDPMScheduler.from_config(TIME_SCHED_CONFIG)
        self.sd_sched_config = dict(pipe.scheduler.config)       # logged: what the miniSD conversion carried
        for m in (self.vae, self.unet, self.te):
            m.requires_grad_(False); m.eval()
        self.edict.to(device)
        # TIME tokens (official add_new_tokens: init embeddings = tokenizer.convert_tokens_to_ids(init words))
        self.tok_ids = {}
        for grp, toks, init in [("ctx", cfg.time_ctx_tokens, cfg.time_ctx_init), ("neg", cfg.time_neg_tokens, cfg.time_neg_init),
                                ("pos", cfg.time_pos_tokens, cfg.time_pos_init)]:
            with contextlib_redirect():
                ids_, init_ids_ = add_new_tokens(new_tokens=list(toks), init_tokens=list(init), sd_model=self.edict)[1:]
            self.tok_ids[grp] = (list(ids_), list(init_ids_))
        E = self.te.get_input_embeddings().weight
        self.init_rows = {g: E.data[torch.as_tensor(i)].detach().cpu().clone() for g, (_, i) in self.tok_ids.items()}
        self.loaded = {}
        # LDCE: schedule of the ldm config (linear 0.00085 -> 0.012 on sqrt scale, 1000 steps) and the two prompts
        betas = make_beta_schedule("linear", 1000, linear_start=0.00085, linear_end=0.0120)
        self.alphas_cumprod = torch.as_tensor(np.cumprod(1.0 - betas, axis=0), dtype=torch.float32)
        self.cond = self.encode([cfg.ldce_prompt]); self.uncond = self.encode([""])
        self._sched = {}

    @torch.no_grad()
    def encode(self, prompts):
        ids = self.tok(prompts, padding="max_length", max_length=self.tok.model_max_length, truncation=True,
                       return_tensors="pt").input_ids.to(self.device)
        return self.te(ids)[0].float()

    def set_tokens(self, ctx=None, neg=None, pos=None):
        """Write token rows (None = the init embedding) for the next encode; ctx must be trained before class work."""
        E = self.te.get_input_embeddings().weight
        with torch.no_grad():
            for g, rows in (("ctx", ctx), ("neg", neg), ("pos", pos)):
                rows = self.init_rows[g] if rows is None else rows
                E.data[torch.as_tensor(self.tok_ids[g][0])] = rows.to(E.device, E.dtype)

    def ldce_schedule(self, S):
        if S not in self._sched:
            ts = make_ddim_timesteps("uniform", S, 1000, verbose=False)
            sig, a, a_prev = make_ddim_sampling_parameters(self.alphas_cumprod.numpy(), ts, eta=0.0, verbose=False)
            self._sched[S] = (ts, torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(a_prev, dtype=torch.float32))
        return self._sched[S]


@contextmanager
def contextlib_redirect():
    with open(os.devnull, "w") as dn:
        old = sys.stdout; sys.stdout = dn
        try:
            yield
        finally:
            sys.stdout = old


_TL = threading.local()       # C5: per-thread precision (worker threads run fp16 and fp32 side by side)


def _ac(G, amp=None):
    if amp is None:
        amp = getattr(_TL, "amp", True)
    return torch.autocast(G.device.type, dtype=torch.float16, enabled=bool(amp and cfg.gen_amp))


LDCE_AMP = True                                   # set by the pilot's fp16 fidelity check
LDCE_FB = {"steps": 0, "fp32_fallback": 0}       # LDCE steps whose fp16 epsilon was non-finite and were redone in fp32
_FB_LOCK = threading.Lock()


def _gens(keys, *tag):
    return [torch.Generator().manual_seed(_seed_of(k, *tag) % (2**63 - 1)) for k in keys]


def _randn(gens, shape, device):
    return torch.stack([torch.randn(shape, generator=g) for g in gens]).to(device)

# %%
# ---------------------------------------------------------------- LDCE
def ldce_eps(G, x, ts, a_t, x01, clf, mode, lam_c, deg, amp=None):
    """CCMDDIMSampler.conditional_score (projected / free) for a batch of latents x at DDIM time ts."""
    B = x.shape[0]
    sq1m = (1 - a_t).sqrt()
    uc, c = G.uncond.expand(B, -1, -1), G.cond.expand(B, -1, -1)
    if mode == "free":
        with torch.no_grad(), _ac(G, amp):
            e_u, e_c = G.unet(torch.cat([x, x]), torch.cat([ts, ts]), encoder_hidden_states=torch.cat([uc, c])).sample.float().chunk(2)
        return e_u + cfg.ldce_scale * (e_c - e_u)
    with torch.enable_grad():
        xn = x.detach().requires_grad_(True)
        with _ac(G, amp):
            e_u, e_c = G.unet(torch.cat([xn, xn]), torch.cat([ts, ts]), encoder_hidden_states=torch.cat([uc, c])).sample.float().chunk(2)
            lat0 = (xn - sq1m * e_u) / a_t.sqrt()
            px0 = G.vae.decode(lat0 / G.sf).sample.float()
        lp = F.l1_loss(((px0 + 1) / 2).clamp(0, 1), x01, reduction="sum")        # L1Loss(reduction='sum'), lp_custom = 1
        lp_grad = torch.autograd.grad(lp * cfg.ldce_loss_scale, xn, retain_graph=lam_c != 0)[0]
        if lam_c != 0:
            logit = clf.logit_m11(px0, clamp=False)                                 # Normalizer wrapper: no clamp
            loss = -F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
            g_c = torch.autograd.grad(loss * cfg.ldce_loss_scale, xn)[0]
    implicit = (e_c - e_u).detach().contiguous()     # the official helpers use .view: make every operand contiguous
    e_u = e_u.detach()
    score = torch.zeros_like(x)
    if lam_c != 0:
        cs = (-g_c * sq1m).contiguous()
        cs = cone_project_chuncked_zero(implicit.view(B, -1), cs.view(B, -1), deg, orig_shp=implicit.shape)[0].view_as(cs)
        cs, _ = _renormalize_gradient(cs, implicit)
        score = score + lam_c * cs
    lps = (-lp_grad * sq1m).contiguous()
    lps, _ = _renormalize_gradient(lps, implicit)
    score = score - cfg.ldce_lambda_d * lps
    return e_u + cfg.ldce_scale * score


def ldce_batch(G, x01, clf, keys, mode="projected", lam_c=None, deg=None, S=None, max_steps=None):
    """generate_samples + CCMDDIMSampler.decode (eta = 0) from t_enc = int(strength * S); returns the CF in [0, 1]."""
    S = S or LDCE_STEPS
    lam_c = cfg.ldce_lambda_c if lam_c is None else lam_c
    deg = cfg.ldce_deg if deg is None else deg
    ts_all, a, a_prev = G.ldce_schedule(S)
    t_enc = int(cfg.ldce_strength * S)
    dev, B = G.device, len(keys)
    x01 = x01.to(dev)
    with torch.no_grad(), _ac(G):
        post = G.vae.encode(x01 * 2 - 1).latent_dist
    mean, std = post.mean.float(), post.std.float()
    shp = tuple(mean.shape[1:])
    z0 = (mean + std * _randn(_gens(keys, "ldce", "posterior"), shp, dev)) * G.sf     # get_first_stage_encoding: sample
    z = a[t_enc].sqrt() * z0 + (1 - a[t_enc]).sqrt() * _randn(_gens(keys, "ldce", "qsample"), shp, dev)
    timesteps = np.flip(ts_all[:t_enc])
    for i, step in enumerate(timesteps):
        if max_steps is not None and i >= max_steps:
            break
        index = t_enc - i - 1
        ts = torch.full((B,), int(step), device=dev, dtype=torch.long)
        a_t, a_p = a[index].to(dev), a_prev[index].to(dev)
        e = ldce_eps(G, z, ts, a_t, x01, clf, mode, lam_c, deg, amp=getattr(_TL, "amp", LDCE_AMP))
        fb = not bool(torch.isfinite(e).all())
        if fb:                       # exact fp32 redo of this step (counted; reported in run_summary.json)
            e = ldce_eps(G, z, ts, a_t, x01, clf, mode, lam_c, deg, amp=False)
        with _FB_LOCK:
            LDCE_FB["steps"] += 1; LDCE_FB["fp32_fallback"] += int(fb)
        px0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
        z = (a_p.sqrt() * px0 + (1 - a_p).sqrt() * e).detach()
    with torch.no_grad(), _ac(G):
        x = G.vae.decode(z / G.sf).sample.float()
    if not bool(torch.isfinite(x).all()):          # never store NaN as a black image (gpusmoke v2)
        raise FloatingPointError(f"LDCE produced non-finite pixels ({mode}, lam_c={lam_c}, S={S})")
    return ((x + 1) / 2).clamp(0, 1).cpu()


LDCE_BS: dict = {}


def ldce_generate(G, kind, clf, images_u8, keys, deg=None, tag=""):
    """Adaptive batch (halved on CUDA OOM); results do not depend on it (per-image noise, per-image renormalisation)."""
    mode = "free" if kind == "shipped" else "projected"
    lam_c = 0.0 if kind in ("null", "recon") else None
    out, i, t0 = [], 0, time.time()
    bs = LDCE_BS.get(str(G.device), cfg.ldce_batch)
    while i < len(keys):
        try:
            out.append(ldce_batch(G, to_float(images_u8[i:i + bs]), clf, keys[i:i + bs], mode=mode, lam_c=lam_c, deg=deg))
            i += bs
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2); LDCE_BS[str(G.device)] = bs
            log(f"  [ldce] OOM on {G.device}; batch -> {bs}")
        if i and (i // bs) % 4 == 0:
            log(f"  [{tag}] {i}/{len(keys)} ({time.time() - t0:.0f}s)")
    return torch.cat(out)

# %%
# ---------------------------------------------------------------- TIME (-mini)
PICTURE = ["portrait", "picture", "image", "photo", "photograph", "snapshot"]       # core/phrases.py


def time_phrase(group, rng):
    toks = {"ctx": cfg.time_ctx_tokens, "neg": cfg.time_neg_tokens, "pos": cfg.time_pos_tokens}[group]
    if group == "ctx":
        return f"A {' '.join(toks)} " + rng.sample(PICTURE, 1)[0]                     # generate_context_phrase
    return f"{cfg.time_base_prompt} with a {' '.join(toks)}"                         # generate_class_phrase


def time_train_tokens(G, group, img_idx, seed, ctx_rows=None, iters=None, tag=""):
    """training.py on miniSD: only the 3 new token rows of `group` learn; returns (rows (3, d), learning curve)."""
    iters = iters or cfg.time_tok_iters
    dev, bs = G.device, cfg.time_tok_bs
    G.set_tokens(ctx=ctx_rows)                         # class phase: the trained context; neg/pos start from their init
    E = G.te.get_input_embeddings()
    ids = torch.as_tensor(G.tok_ids[group][0], device=dev)
    keep = torch.zeros(E.weight.shape[0], 1, device=dev); keep[ids] = 1.0
    E.weight.requires_grad_(True)
    opt = torch.optim.AdamW([E.weight], lr=cfg.time_tok_lr, betas=cfg.time_tok_betas, eps=cfg.time_tok_eps, weight_decay=0)
    g = torch.Generator().manual_seed(seed % (2**63 - 1)); rng = random.Random(seed)
    init = E.weight.data[ids].clone()
    img_idx = torch.as_tensor(img_idx)
    order, pos_, curve, t0 = torch.randperm(len(img_idx), generator=g), 0, [], time.time()
    try:
        for it in range(1, iters + 1):
            if pos_ + bs > len(order):
                order, pos_ = torch.randperm(len(img_idx), generator=g), 0
            sel = img_idx[order[pos_:pos_ + bs]]; pos_ += bs
            x = to_float(FULL.X[sel]).to(dev)
            flip = (torch.rand(len(sel), generator=g) < 0.5).to(dev)
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x) * 2 - 1
            with torch.no_grad(), _ac(G):
                post = G.vae.encode(x).latent_dist
            lat = (post.mean.float() + post.std.float() * torch.randn(post.mean.shape, generator=g).to(dev)) * G.sf
            noise = torch.randn(lat.shape, generator=g).to(dev)
            t = torch.randint(0, G.noise_sched.config.num_train_timesteps, (len(sel),), generator=g).to(dev)
            noisy = G.noise_sched.add_noise(lat, noise, t)
            txt = G.tok([time_phrase(group, rng) for _ in range(len(sel))], padding="max_length",
                        max_length=G.tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev)
            with _ac(G):
                hs = G.te(txt)[0]
                pred = G.unet(noisy, t, encoder_hidden_states=hs).sample
            loss = F.mse_loss(pred.float(), noise.float(), reduction="sum") / len(sel)
            loss.backward()
            with torch.no_grad():
                E.weight.grad.add_(E.weight.data, alpha=cfg.time_tok_wd).mul_(keep)
            opt.step(); opt.zero_grad(set_to_none=True)
            if it % 100 == 0 or it == iters:
                d = (E.weight.data[ids] - init).abs().mean().item()
                curve.append({"tag": tag, "group": group, "iter": it, "loss": float(loss), "drift_from_init": d,
                              "seconds": round(time.time() - t0, 1)})
    finally:
        E.weight.requires_grad_(False); E.weight.grad = None
    return E.weight.data[ids].detach().cpu().clone(), curve


@torch.no_grad()
def time_generate(G, tokens, clf, images_u8, keys, tag="", bs=4):
    """generate-ce.py: for every noise level, EDICT-invert with the source prompt (negative = target prompt) and denoise
    with the target prompt (negative = source), GS 4, p 0.93. Every level is kept; the official CF is the first level the
    classifier flips (target = class 1), else the last level."""
    G.set_tokens(ctx=tokens.get("ctx"), neg=tokens.get("neg"), pos=tokens.get("pos"))
    neg = " ".join(cfg.time_neg_tokens); pos = " ".join(cfg.time_pos_tokens)
    sp, tp = f"{cfg.time_base_prompt} with a {neg}", f"{cfg.time_base_prompt} with a {pos}"
    L, n = len(cfg.time_levels), len(keys)
    H = images_u8.shape[-1]
    levels = torch.zeros(n, L, 3, H, H, dtype=torch.uint8)
    t0 = time.time()
    for i in range(0, n, bs):
        x = to_float(images_u8[i:i + bs]).to(G.device) * 2 - 1
        B = len(x)
        for li, nis in enumerate(cfg.time_levels):
            with _ac(G):
                xt, yt, _, _, _ = G.edict.Invert(prompt=[sp] * B, prompt_embeds=None, image=x, num_inference_steps=nis,
                                                 total_num_inference_steps=cfg.time_total_steps, guidance_scale=cfg.time_gs,
                                                 p=cfg.time_p, decode=False, return_pil=False, negative_prompt=[tp] * B, l2=0.0)
                cf = G.edict.Denoise(prompt=[tp] * B, prompt_embeds=None, xt=xt, yt=yt, num_inference_steps=nis,
                                     total_num_inference_steps=cfg.time_total_steps, guidance_scale=cfg.time_gs, p=cfg.time_p,
                                     return_pil=False, negative_prompt=[sp] * B, l2=0.0)
            cf = F.interpolate(cf.float(), size=H, mode="bilinear") if cf.shape[-1] != H else cf.float()
            levels[i:i + B, li] = _u8(((cf + 1) / 2).cpu())
        if (i // bs) % 4 == 0:
            log(f"  [{tag}] {min(i + bs, n)}/{n} ({time.time() - t0:.0f}s)")
    out = {"levels": levels}
    if clf is not None:
        flip = torch.stack([clf.logit01(levels[:, li], device=G.device) > 0 for li in range(L)], 1)     # (n, L)
        first = torch.where(flip.any(1), flip.float().argmax(1), torch.full((n,), L - 1))
        out.update(level_used=first.long(), flipped=flip.any(1))
        out["cf"] = levels[torch.arange(n), first]
    else:
        out["cf"] = levels[:, -1]
    return out

# %% [markdown]
# ## 5. Eval set, arms, pilot and the budgeted scheduler (owner: M3)
#
# | Tier | LDCE (first `n_ldce` images) | TIME-mini (first `n_time` images) |
# |---|---|---|
# | 1 | `null`; twins s0–s3; `planted_attr_r1.0`, `attr_ctrl_hi`, `planted_marker`; `marker_det`, `blond_clf`; `rep` (s0 on the other GPU); `shipped_*` (guidance free); survival `recon_marker`, `recon_blond` | context tokens; class tokens + CFs for s0 (+ a token twin), s1, s2, `planted_attr_r1.0`, `attr_ctrl_hi`, `planted_marker`, `blond_clf`; `null`; survival `recon_*` |
# | 2 | `twin_s4`, `random` | `twin_s3` |
# | 3 | `ldcenc:*`, the consensus ablation (cone off, 16 images) | – |
#
# Sizing: a pilot times LDCE steps and TIME token iterations / CFs. LDCE keeps the official 500 DDIM steps if tier 1 fits
# at the minimum n; otherwise it uses 200 steps (same strength). n then shrinks from 48 in steps of 12 (minimum 24) until
# tier 1 fits in 60 % of the window. Finished arms are saved at once to `results/cf/<method>__<arm>.pt`, token sets to
# `results/tokens/<name>.pt`.

# %%
with timed("eval set"):
    pool = test_df[(test_df[cfg.target_attr] == 0) & (test_df[cfg.shortcut_attr] == 0)]
    pool = TE_ALL[(TE_ALL[cfg.target_attr] == 0) & (TE_ALL[cfg.shortcut_attr] == 0)]
    Xp = STORE.get(pool.image_id.tolist(), "eval_pool")
    keep = torch.ones(len(pool), dtype=torch.bool)
    for n in ["baseline_s0", "twin_s1", "planted_marker", "planted_attr_r1.0"]:
        keep &= GUIDES[n].logit01(Xp) < 0
    op_ = oracle_probs(Xp)
    keep &= (op_[:, TARGET_IDX] < 0.5) & (op_[:, SC_IDX] < 0.5)
    cand = pool.image_id.values[keep.numpy()]
    cand = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(cfg.seed + 7)).numpy()]
    EVAL_IDS = [str(c) for c in cand[: cfg.n_eval_max]]
    if len(EVAL_IDS) < cfg.n_eval_max:    # smoke: tiny synthetic pool
        extra = [str(c) for c in pool.image_id.values if str(c) not in EVAL_IDS][: cfg.n_eval_max - len(EVAL_IDS)]
        EVAL_IDS += extra
    X_EVAL_U8 = STORE.get(EVAL_IDS, "eval")
    EVAL_ATTR = torch.as_tensor(TAB.set_index("image_id").loc[EVAL_IDS, CELEBA_ATTRS].values, dtype=torch.long)
    pd.DataFrame({"eval_pos": range(len(EVAL_IDS)), "image_id": EVAL_IDS,
                  **{f"logit_{n}": GUIDES[n].logit01(X_EVAL_U8).numpy() for n in ["baseline_s0", "planted_marker", "planted_attr_r1.0"]}}
                 ).to_csv(RESULTS / "eval_set.csv", index=False)
    bp = TE_ALL[(TE_ALL[cfg.target_attr] == 0) & (TE_ALL[cfg.shortcut_attr] == 1)]
    Xbp = STORE.get(bp.image_id.tolist(), "blond_pool")
    okb = oracle_probs(Xbp)[:, SC_IDX] > 0.5 if len(bp) else torch.zeros(0, dtype=torch.bool)
    if okb.sum() < cfg.n_sub:
        okb = torch.ones(len(bp), dtype=torch.bool)
    bids = bp.image_id.values[okb.numpy()]
    bids = bids[torch.randperm(len(bids), generator=torch.Generator().manual_seed(cfg.seed + 17)).numpy()][: cfg.n_sub]
    BLOND_IDS = [str(b) for b in bids]
    INPUTS = {"eval": (X_EVAL_U8, EVAL_IDS),
              "eval_marked": (_u8(add_marker(to_float(X_EVAL_U8[: cfg.n_sub]), cfg)), EVAL_IDS[: cfg.n_sub]),
              "blond": (STORE.get(BLOND_IDS, "blond_recon"), BLOND_IDS)}
    del Xp, Xbp
    STORE.mem.clear()
    log(f"  eval: {len(EVAL_IDS)} images ({int(keep.sum())} candidates); blond survival pool: {len(BLOND_IDS)}")

# %%
with timed("generators: miniSD on every device"):
    SD_SRC = prepare_minisd()
    GENS = []
    for d in list(dict.fromkeys(DEVICES)):
        GENS.append(Gen(d, SD_SRC))
    if len(GENS) < len(DEVICES):     # smoke: two CPU workers share one pipeline object each
        GENS = GENS + [Gen(d, SD_SRC) for d in DEVICES[len(GENS):]]
    G_INIT = GENS[0]
    TOKEN_INIT = {g: [G_INIT.tok.convert_ids_to_tokens(int(i)) for i in G_INIT.tok_ids[g][1]] for g in G_INIT.tok_ids}
    log(f"  {len(GENS)} pipelines; TIME init tokens (official convert_tokens_to_ids): {TOKEN_INIT} | {cuda_mem()}")
    SD_SCHED = {k: G_INIT.sd_sched_config.get(k) for k in ["_class_name", "beta_start", "beta_end", "beta_schedule", "steps_offset",
                                                          "set_alpha_to_one", "clip_sample", "prediction_type", "timestep_spacing"]}
    log(f"  miniSD conversion scheduler config: {SD_SCHED}; TIME uses the pinned v1-4 config {TIME_SCHED_CONFIG}")
    # the 0.16.1 inverse step undoes a forward DDIM step exactly when the same ε is used (t -> t+Δ vs t+Δ -> t)
    _ri, _fw = DDIMInverse016.from_config(TIME_SCHED_CONFIG), DDIMScheduler.from_config(TIME_SCHED_CONFIG)
    _ri.set_timesteps(50); _fw.set_timesteps(50)
    _z, _e = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    _up = _ri.step(_e, 21, _z).prev_sample                      # level 21 -> 41
    _back = _fw.step(_e, 41, _up, eta=0.0).prev_sample           # 41 -> 21
    assert torch.allclose(_back, _z, atol=1e-4), float((_back - _z).abs().max())
    assert _ri.timesteps[:3].tolist() == [1, 21, 41] and _fw.timesteps[-3:].tolist() == [41, 21, 1]

# %% [markdown]
# ## 5. The re-run test (owner: M3)

# %%
LDCE_STEPS = 200 if cfg.run_mode == "kaggle" else cfg.ldce_ddim_steps_fallback     # C4 run 1 used 200 (pilot fallback)
REP_N = min(12 if cfg.run_mode == "kaggle" else 2, len(EVAL_IDS))
X_REP, K_REP = X_EVAL_U8[:REP_N], EVAL_IDS[:REP_N]
CLF = GUIDES["baseline_s0"]

with timed("C4 references: eval set, twin edit size, original CFs"):
    EVAL_MATCH, EVAL_SRC = None, None
    for q in find_input_files("eval_set.csv"):
        d_ = pd.read_csv(q)
        if "logit_planted_attr_r1.0" in d_.columns and q.resolve() != (RESULTS / "eval_set.csv").resolve():
            EVAL_MATCH = d_.sort_values("eval_pos").image_id.astype(str).tolist()[:REP_N] == K_REP
            EVAL_SRC = str(q); break
    REF_TWIN, REF_SRC = None, None
    for q in find_input_files("per_image.csv"):
        d_ = pd.read_csv(q)
        if {"key", "clf_l1", "image_id"} <= set(d_.columns) and d_.key.str.startswith("ldce:").any():
            tw_ = d_[d_.key.isin(["ldce:baseline_s0", "ldce:twin_s1", "ldce:twin_s2", "ldce:twin_s3"]) & d_.image_id.astype(str).isin(K_REP)]
            if len(tw_):
                REF_TWIN, REF_SRC = float(tw_.clf_l1.mean()), str(q); break
    C4_CF = {}
    for nm in ["ldce__baseline_s0.pt", "ldce__rep.pt"]:
        for q in find_input_files(nm, "cf"):
            try:
                ck = torch.load(q, weights_only=False)
            except Exception:   # noqa: BLE001
                continue
            ids = list(ck.get("meta", {}).get("ids", []))
            if ids[:min(len(ids), REP_N)] == K_REP[:min(len(ids), REP_N)] and len(ids):
                C4_CF[nm[:-3]] = {"cf": ck["cf"][:REP_N], "device": ck.get("device")}; break
    log(f"  eval set matches C4: {EVAL_MATCH} ({EVAL_SRC}); twin clf_l1 ref {REF_TWIN} ({REF_SRC}); C4 CFs: {list(C4_CF)}")


def _bs_for(G, amp):
    """Largest batch (C4's 2, else 1) that survives one LDCE step in this precision; fixed for both runs of a pair."""
    _TL.amp = amp
    for bs in (cfg.ldce_batch, 1):
        try:
            ldce_batch(G, to_float(X_REP[:bs]), CLF, K_REP[:bs], max_steps=1)
            return bs
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
    return 1


REPS, REP_ERR = {}, {}


def rep_worker(G, amp, tag):
    try:
        if G.device.type == "cuda":
            torch.cuda.set_device(G.device)
        bs = _bs_for(G, amp)
        LDCE_BS[str(G.device)] = bs
        _TL.amp = amp
        for r in ("A", "B"):
            t0 = time.time()
            cf = ldce_generate(G, "guided", CLF, X_REP, K_REP, tag=f"{tag}-{r}")
            REPS[f"{tag}_{r}"] = {"cf": _u8(cf), "seconds": round(time.time() - t0, 1), "device": str(G.device), "batch": bs,
                                  "amp": amp}
            torch.save(REPS[f"{tag}_{r}"], CFDIR / f"ldce_rep_{tag}_{r}.pt")
            log(f"  [{tag}-{r}] {REP_N} images in {time.time() - t0:.0f}s on {G.device} (batch {bs})")
    except Exception:   # noqa: BLE001
        REP_ERR[tag] = traceback.format_exc()[-1500:]
        log(f"  [{tag}] FAILED\n{REP_ERR[tag]}")


with timed("LDCE: fp16 pair on GPU 0, fp32 pair on GPU 1"):
    CFDIR = RESULTS / "cf"; CFDIR.mkdir(parents=True, exist_ok=True)
    pairs = [(GENS[0], True, "fp16"), (GENS[1 % len(GENS)], False, "fp32")]
    if len({str(g.device) for g, _, _ in pairs}) == 1 and GENS[0].device.type == "cuda":
        for g, amp, tag in pairs:          # one GPU: run the pairs one after the other
            rep_worker(g, amp, tag)
    else:
        ths = [threading.Thread(target=rep_worker, args=p_, daemon=True) for p_ in pairs]
        for th in ths:
            th.start()
        for th in ths:
            th.join()

# %%
with timed("compare"):
    X_ = to_float(X_REP)

    def cmp(name, a, b):
        fa, fb = to_float(a), to_float(b)
        n = min(len(fa), len(fb))
        fa, fb = fa[:n], fb[:n]
        dd = (fa - fb).abs().mean((1, 2, 3))
        ea, eb = (fa - X_[:n]).flatten(1).double(), (fb - X_[:n]).flatten(1).double()
        cosd = 1 - (ea * eb).sum(1) / (ea.norm(dim=1) * eb.norm(dim=1)).clamp_min(1e-12)
        return {"comparison": name, "n": n, "frac_identical_px": float((a[:n] == b[:n]).float().mean()),
                "mean_abs_u8": float((a[:n].float() - b[:n].float()).abs().mean()), "max_abs_u8": float((a[:n].float() - b[:n].float()).abs().max()),
                "mean_abs_delta_diff": float(dd.mean()), "ref_twin_clf_l1": REF_TWIN,
                "ratio": float(dd.mean() / REF_TWIN) if REF_TWIN else float("nan"),
                "raw_edit_cosine_distance": float(cosd.mean())}

    rows = []
    if "fp16_A" in REPS and "fp16_B" in REPS:
        rows.append(cmp("same GPU, fp16: A vs B", REPS["fp16_A"]["cf"], REPS["fp16_B"]["cf"]))
    if "fp32_A" in REPS and "fp32_B" in REPS:
        rows.append(cmp("same GPU, fp32: A vs B", REPS["fp32_A"]["cf"], REPS["fp32_B"]["cf"]))
    if "fp16_A" in REPS and "fp32_A" in REPS:
        rows.append(cmp("fp16 (GPU 0) vs fp32 (GPU 1)", REPS["fp16_A"]["cf"], REPS["fp32_A"]["cf"]))
    for nm, lab in [("ldce__baseline_s0", "C4 original"), ("ldce__rep", "C4 re-run")]:
        if nm in C4_CF and "fp16_A" in REPS:
            rows.append(cmp(f"this fp16 A vs {lab} ({C4_CF[nm]['device']})", REPS["fp16_A"]["cf"], C4_CF[nm]["cf"]))
    if "ldce__baseline_s0" in C4_CF and "ldce__rep" in C4_CF:
        rows.append(cmp("C4 original vs C4 re-run (as in C4)", C4_CF["ldce__baseline_s0"]["cf"], C4_CF["ldce__rep"]["cf"]))
    rep_df = pd.DataFrame(rows)
    rep_df.to_csv(RESULTS / "ldce_rep.csv", index=False)
print(rep_df.round(5).to_string(index=False) if len(rep_df) else "no comparisons")

# %%
def _row(prefix):
    r = rep_df[rep_df.comparison.str.startswith(prefix)] if len(rep_df) else pd.DataFrame()
    return None if r.empty else r.iloc[0]


r16, r32 = _row("same GPU, fp16"), _row("same GPU, fp32")
verdict = []
if r32 is not None:
    verdict.append(f"fp32 same-GPU repeat ratio {r32.ratio:.4f} ({'passes' if r32.ratio <= 0.10 else 'fails'} C4's 0.10 rule)")
if r16 is not None:
    verdict.append(f"fp16 same-GPU repeat ratio {r16.ratio:.4f} ({'passes' if r16.ratio <= 0.10 else 'fails'})")
GATE = {"eval_set_matches_c4": EVAL_MATCH, "pairs_ran": sorted(REPS), "errors": REP_ERR,
        "same_gpu_fp32_ratio": None if r32 is None else float(r32.ratio),
        "same_gpu_fp16_ratio": None if r16 is None else float(r16.ratio)}
GATE["passes"] = bool(EVAL_MATCH and r32 is not None and r32.ratio <= 0.10 and not REP_ERR)
summary = {"chunk": "C5-LDCE-rep", "run_mode": cfg.run_mode, "machine": MACHINE, "ldce_steps": LDCE_STEPS, "n": REP_N,
           "gate": GATE, "verdict": verdict, "fp32_fallback": LDCE_FB,
           "runs": {k: {kk: vv for kk, vv in v.items() if kk != "cf"} for k, v in REPS.items()},
           "comparisons": rep_df.to_dict("records") if len(rep_df) else [],
           "timings_s": {t["section"]: t["seconds"] for t in TIMINGS},
           "total_runtime_min": round((time.time() - T_START) / 60, 2)}
(RESULTS / "run_summary.json").write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps(summary["gate"], indent=1, default=str)); print("\n".join(verdict))
print("LDCE RE-RUN TEST:", "PASS" if GATE["passes"] else "FAIL")
