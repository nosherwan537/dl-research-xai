# %% [markdown]
# # Gap C · C4: LDCE and TIME on a 256 px CelebA-HQ classifier zoo
#
# **Research question (locked plan, `research/05-project-plan.md`):** with the generator held fixed, do visual
# counterfactual explanations (VCEs) change **when, and only when**, the explained classifier changes? **H1:** does this
# classifier sensitivity differ between VCE methods?
#
# **C1–C3** tested FastDiME, DiME and ACE on DiME's 128 px CelebA DDPM. All three listen to the classifier; their S
# differs mostly through the twin noise floor (C3), and none can *create* the red marker or blond hair.
#
# **C4 adds the two methods that lean hardest on a large pretrained text-to-image prior** (design:
# `research/milestones/c4/DESIGN.md`). Both run on **miniSD** (Stable Diffusion v1 fine-tuned at 256 px):
# - **LDCE** (Farid et al. 2023): DDIM from t ≈ 0.5 with the classifier gradient taken through the decoder on x̂₀, kept
#   only where it agrees with the text model's implicit "smiling" direction (consensus cone, 55°), renormalised.
#   The shipped CelebA-HQ config (`guidance: free`) never computes a classifier gradient; `ldce_shipped` documents it.
# - **TIME** (Jeanneret et al. 2024), as **TIME-mini**: black-box. Class tokens are learned by textual inversion from
#   the classifier's predictions on the training faces; EDICT inversion/denoising with the class prompts edits the image.
#
# Every method gets common random numbers, a matched null (LDCE: λ_c = 0; TIME: untrained class tokens), seed twins
# as the denominator of S, renormalised floor-free ratios R = S_X / S_ctrl, and renderability controls.
#
# **C4 gate** (`run_summary.json → c4_gate`):
# - (i) zoo: ≥ 4 twins with clean accuracy ≥ 0.85 and pairwise agreement ≥ 0.93; `planted_marker` paste-flip ≥ 0.5;
#   `planted_attr_r1.0` decorrelated gap ≥ 0.15;
# - (ii) CFs: LDCE ≥ 4 twins, TIME ≥ 3 twins, and both methods have `planted_attr_r1.0`, `attr_ctrl_hi`, `planted_marker`;
# - (iii) placebo S in [0.8, 1.25] for every held-out twin, per method; LDCE cross-GPU re-run δ ≤ 10 % of the twins';
# - (iv) finite 95 % CIs for every S family and for R, per method.
#
# | § | Section | Owner |
# |---|---|---|
# | 1 | Setup, run mode, config | M3 |
# | 2 | Data: CelebA-HQ at 256 px | M3 |
# | 3 | Zoo (256 px) + attribute oracle | **M2** / **M1** |
# | 4 | miniSD; LDCE and TIME-mini | **M3** |
# | 5 | Eval set, arms, pilot, budgeted multi-GPU scheduler | M3 |
# | 6 | Metrics: S, R, H1, H2, renderability | **M1** |
# | 7 | Plots | M3 |
# | 8 | Run summary + C4 gate | M3 (stats: M1) |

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
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c4")).resolve()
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


def _ac(G, amp=None):
    return torch.autocast(G.device.type, dtype=torch.float16, enabled=cfg.gen_amp if amp is None else bool(amp and cfg.gen_amp))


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
        e = ldce_eps(G, z, ts, a_t, x01, clf, mode, lam_c, deg, amp=LDCE_AMP)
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

# %%
ARMS: dict = {}


def arm(method, name, kind, tier, guide=None, inputs="eval", n=None, avoid=None, needs=(), tokens=None, deg=None, seed_tag=0):
    key = f"{method}:{name}"
    ARMS[key] = dict(key=key, method=method, name=name, kind=kind, tier=tier, guide=guide, inputs=inputs,
                     n_spec=n or ("ldce" if method in ("ldce",) else ("sub" if method == "ldcenc" else "time")),
                     avoid=avoid, needs=list(needs), tokens=tokens, deg=deg, seed_tag=seed_tag)


L1_GUIDES = ["baseline_s0", "twin_s1", "twin_s2", "twin_s3", "planted_attr_r1.0", "attr_ctrl_hi", "planted_marker",
             "marker_det", "blond_clf"]
arm("ldce", "null", "null", 1)
for g in L1_GUIDES:
    arm("ldce", g, "guided", 1, guide=g)
arm("ldce", "rep", "guided", 1, guide="baseline_s0", n="rep", avoid="ldce:baseline_s0")
for g in ["baseline_s0", "planted_marker", "blond_clf"]:
    arm("ldce", f"shipped_{g}", "shipped", 1, guide=g, n="shipped")
arm("ldce", "recon_marker", "recon", 1, inputs="eval_marked", n="sub")
arm("ldce", "recon_blond", "recon", 1, inputs="blond", n="sub")
for g in ["twin_s4", "random"]:
    arm("ldce", g, "guided", 2, guide=g)
for g in ["baseline_s0", "twin_s1", "twin_s2", "planted_attr_r1.0", "attr_ctrl_hi", "planted_marker"]:
    arm("ldcenc", g, "guided", 3, guide=g, deg=180.0)

T_GUIDES = ["baseline_s0", "twin_s1", "twin_s2", "planted_attr_r1.0", "attr_ctrl_hi", "planted_marker", "blond_clf"]
arm("time", "tok_ctx", "tok_ctx", 1, n="one")
arm("time", "null", "null", 1, needs=["time:tok_ctx"])
for g in T_GUIDES + ["baseline_s0_tok1"]:
    gd = "baseline_s0" if g == "baseline_s0_tok1" else g
    arm("time", f"tok_{g}", "tok_class", 1, guide=gd, n="one", needs=["time:tok_ctx"], seed_tag=1 if g.endswith("_tok1") else 0)
    arm("time", g, "guided", 1, guide=gd, needs=[f"time:tok_{g}"], tokens=f"time:tok_{g}")
arm("time", "recon_marker", "recon", 1, inputs="eval_marked", n="sub", needs=["time:tok_ctx"])
arm("time", "recon_blond", "recon", 1, inputs="blond", n="sub", needs=["time:tok_ctx"])
arm("time", "tok_twin_s3", "tok_class", 2, guide="twin_s3", n="one", needs=["time:tok_ctx"])
arm("time", "twin_s3", "guided", 2, guide="twin_s3", needs=["time:tok_twin_s3"], tokens="time:tok_twin_s3")
log(f"{len(ARMS)} arms defined")

# s per unit: LDCE guided step per image, LDCE free step per image, TIME CF per image (all levels), token iteration
SPP = {"ldce_step": 1.0, "ldce_free": 0.15, "time_img": 30.0, "tok_it": 0.4}
EST_SCALE = float(os.environ.get("EST_SCALE", 1.0))
LDCE_STEPS = cfg.ldce_ddim_steps


def arm_cost(a) -> float:
    """Expected seconds per image (per task for token sets)."""
    gs = int(cfg.ldce_strength * LDCE_STEPS)
    if a["method"] in ("ldce", "ldcenc"):
        return gs * {"shipped": SPP["ldce_free"], "null": 0.8 * SPP["ldce_step"], "recon": 0.8 * SPP["ldce_step"]}.get(a["kind"], SPP["ldce_step"])
    if a["kind"] == "tok_ctx":
        return cfg.time_tok_iters * SPP["tok_it"]
    if a["kind"] == "tok_class":
        return 2 * cfg.time_tok_iters * SPP["tok_it"] + 30.0
    return SPP["time_img"]


def _cached_n(key):
    fn = key.replace(":", "__") + ".pt"
    for q in [CFDIR / fn] + [q for q in find_input_files(fn, "cf") if q.parent.parent.name == "results"]:
        if q.exists():
            try:
                return len(torch.load(q, weights_only=False)["meta"]["ids"])
            except Exception:   # noqa: BLE001
                pass
    return 0

# %%
with timed("pilot timing (LDCE, TIME)"):
    G0 = GENS[0]; dev0 = G0.device
    Xp, kp = X_EVAL_U8[: cfg.pilot_n], EVAL_IDS[: cfg.pilot_n]

    def _sync():
        if dev0.type == "cuda":
            torch.cuda.synchronize(dev0)

    PILOT = {"pilot_images": cfg.pilot_n}
    if not METRICS_ONLY:
        k_ = cfg.pilot_ldce_steps
        try:
            if cfg.gen_amp:   # fp16 autocast vs fp32: cosine of the guided epsilon at the first LDCE step (one image)
                ts_all, a_, _ap = G0.ldce_schedule(LDCE_STEPS); t_enc_ = int(cfg.ldce_strength * LDCE_STEPS)
                x1 = to_float(Xp[:1]).to(dev0)
                with torch.no_grad():
                    z_ = G0.vae.encode(x1 * 2 - 1).latent_dist.mean * G0.sf
                ts_ = torch.full((1,), int(ts_all[t_enc_ - 1]), device=dev0, dtype=torch.long)
                e16 = ldce_eps(G0, z_, ts_, a_[t_enc_ - 1].to(dev0), x1, GUIDES["baseline_s0"], "projected", cfg.ldce_lambda_c, cfg.ldce_deg)
                e32 = ldce_eps(G0, z_, ts_, a_[t_enc_ - 1].to(dev0), x1, GUIDES["baseline_s0"], "projected", cfg.ldce_lambda_c, cfg.ldce_deg, amp=False)
                PILOT["ldce_amp_eps_finite"] = bool(torch.isfinite(e16).all())
                PILOT["ldce_amp_eps_cosine"] = float(F.cosine_similarity(e16.flatten(), e32.flatten(), dim=0))
                # the score part alone (what guidance adds on top of e_u), the sharper test of fp16 fidelity
                with torch.no_grad(), _ac(G0, False):
                    _eu = G0.unet(z_, ts_, encoder_hidden_states=G0.uncond).sample.float()
                PILOT["ldce_amp_score_cosine"] = float(F.cosine_similarity((e16 - _eu).flatten(), (e32 - _eu).flatten(), dim=0))
                del e16, e32
                # pre-set rule: LDCE runs in fp32 for the whole run if fp16 is non-finite or bends the guidance direction
                LDCE_AMP = bool(PILOT["ldce_amp_eps_finite"] and PILOT["ldce_amp_score_cosine"] >= 0.98)
                PILOT["ldce_amp_used"] = LDCE_AMP
                log(f"  LDCE precision: {'fp16 autocast' if LDCE_AMP else 'fp32'} (score cosine {PILOT['ldce_amp_score_cosine']:.4f})")
        except Exception:   # noqa: BLE001  (never lose the run to a diagnostic: fall back to exact fp32)
            LDCE_AMP = False
            PILOT.update(ldce_amp_used=False, ldce_amp_check_error=traceback.format_exc()[-800:])
            log("  LDCE precision check failed -> fp32\n" + PILOT["ldce_amp_check_error"])
        _ = ldce_batch(G0, to_float(Xp[:1]), GUIDES["baseline_s0"], kp[:1], max_steps=1); _sync()      # warm-up
        t0 = time.time(); _ = ldce_batch(G0, to_float(Xp), GUIDES["baseline_s0"], kp, max_steps=k_); _sync()
        SPP["ldce_step"] = (time.time() - t0) / (k_ * len(Xp))
        t0 = time.time(); _ = ldce_batch(G0, to_float(Xp), GUIDES["baseline_s0"], kp, mode="free", max_steps=k_); _sync()
        SPP["ldce_free"] = (time.time() - t0) / (k_ * len(Xp))
        _tidx = torch.randperm(len(FULL), generator=torch.Generator().manual_seed(5))[:256]
        t0 = time.time(); _rows, _ = time_train_tokens(G0, "ctx", _tidx, seed=5, iters=cfg.pilot_tok_iters); _sync()
        SPP["tok_it"] = (time.time() - t0) / cfg.pilot_tok_iters
        t0 = time.time(); _pt = time_generate(G0, {"ctx": None}, None, Xp[:1], kp[:1], tag="pilot-time"); _sync()
        SPP["time_img"] = time.time() - t0
        if cfg.run_mode != "smoke":   # EDICT exactness on miniSD: invert + denoise with the same prompt (PSNR)
            with _ac(G0):
                x_ = to_float(Xp[:1]).to(dev0) * 2 - 1
                sp_ = f"{cfg.time_base_prompt} with a {' '.join(cfg.time_neg_tokens)}"
                xt_, yt_, _, _, _ = G0.edict.Invert(prompt=[sp_], prompt_embeds=None, image=x_, num_inference_steps=cfg.time_levels[-1],
                                                    total_num_inference_steps=cfg.time_total_steps, guidance_scale=1.0, p=cfg.time_p,
                                                    decode=False, return_pil=False)
                rec_ = G0.edict.Denoise(prompt=[sp_], prompt_embeds=None, xt=xt_, yt=yt_, num_inference_steps=cfg.time_levels[-1],
                                        total_num_inference_steps=cfg.time_total_steps, guidance_scale=1.0, p=cfg.time_p, return_pil=False)
            mse = float((((rec_.float() + 1) / 2).clamp(0, 1) - (x_ + 1) / 2).pow(2).mean())
            PILOT["edict_recon_psnr_db"] = round(10 * math.log10(1 / max(mse, 1e-12)), 2)
        del _, _rows, _pt
    CF_DEADLINE = T_START + cfg.kernel_budget_s - cfg.reserve_s
    window = CF_DEADLINE - time.time()
    N_W = len(GENS)
    CAP = window * N_W

    def _n(a, nl, nt):
        return {"ldce": nl, "time": nt, "sub": min(cfg.n_sub, nl), "rep": min(cfg.n_rep, nl),
                "shipped": min(cfg.n_shipped, nl), "one": 1}[a["n_spec"]] if a["inputs"] == "eval" else \
            min(cfg.n_sub, len(INPUTS[a["inputs"]][1]))

    def _cost(tier, nl, nt, method=None):
        return sum(_n(a, nl, nt) * arm_cost(a) for a in ARMS.values()
                   if a["tier"] == tier and (method is None or a["method"] == method)) * 1.15 * EST_SCALE

    N_LDCE, N_TIME = min(cfg.n_eval_max, len(EVAL_IDS)), min(cfg.n_eval_max, len(EVAL_IDS))
    if METRICS_ONLY:
        N_LDCE, N_TIME = _cached_n("ldce:baseline_s0") or N_LDCE, _cached_n("time:baseline_s0") or N_TIME
        for q in find_input_files("run_summary.json"):
            try:
                LDCE_STEPS = int(json.loads(q.read_text())["ldce_ddim_steps"]); break
            except Exception:   # noqa: BLE001
                pass
    else:
        if _cost(1, cfg.n_ldce_min, cfg.n_time_min) > 0.6 * CAP:
            LDCE_STEPS = cfg.ldce_ddim_steps_fallback
        while _cost(1, N_LDCE, N_TIME) > 0.6 * CAP and (N_LDCE > cfg.n_ldce_min or N_TIME > cfg.n_time_min):
            l_ = _cost(1, N_LDCE, N_TIME, "ldce"); t_ = _cost(1, N_LDCE, N_TIME, "time")
            if (l_ >= t_ and N_LDCE > cfg.n_ldce_min) or N_TIME <= cfg.n_time_min:
                N_LDCE = max(cfg.n_ldce_min, N_LDCE - 12)
            else:
                N_TIME = max(cfg.n_time_min, N_TIME - 12)
    PILOT.update(window_s=round(window), n_workers=N_W, n_ldce=N_LDCE, n_time=N_TIME, ldce_ddim_steps=LDCE_STEPS,
                 spp={k: round(v, 4) for k, v in SPP.items()}, capacity_gpu_s=round(CAP),
                 tier1_est_gpu_s=round(_cost(1, N_LDCE, N_TIME)), tier1_ldce_est_gpu_s=round(_cost(1, N_LDCE, N_TIME, "ldce")),
                 tier2_est_gpu_s=round(_cost(2, N_LDCE, N_TIME)), tier3_est_gpu_s=round(_cost(3, N_LDCE, N_TIME)))
    log(json.dumps(PILOT))

# %%
@dataclass
class Task:
    name: str
    tier: int
    method: str
    arm: dict = None
    status: str = "pending"       # pending | running | done | failed | skipped
    device: str = ""
    n: int = 0
    seconds: float = 0.0
    note: str = ""


TASKS = [Task(a["key"], a["tier"], a["method"], a) for a in sorted(ARMS.values(), key=lambda a: a["tier"])]
TASK_BY = {t.name: t for t in TASKS}
_TLOCK = threading.Lock()
N_FLOOR = {"ldce": 16, "time": 16, "sub": 8, "rep": 1, "shipped": 1, "one": 1}
CF, CF_META, CF_TIME, TOKENS, TOK_CURVES = {}, {}, {}, {}, []
TOKDIR = RESULTS / "tokens"; TOKDIR.mkdir(exist_ok=True)


def _n_for(a):
    return _n(a, N_LDCE, N_TIME)


def _fname(a):
    return (TOKDIR if a["kind"].startswith("tok_") else CFDIR) / f"{a['method']}__{a['name']}.pt"


def _gen_params(a):
    if a["method"] in ("ldce", "ldcenc"):
        keys_ = ["ldce_strength", "ldce_scale", "ldce_lambda_c", "ldce_lambda_d", "ldce_prompt", "ldce_loss_scale", "gen_amp", "sd_sha256"]
        p = {k: getattr(cfg, k) for k in keys_}
        p.update(ddim_steps=LDCE_STEPS, deg=a["deg"] if a["deg"] is not None else cfg.ldce_deg,
                 mode="free" if a["kind"] == "shipped" else "projected")
        return p
    keys_ = ["time_levels", "time_total_steps", "time_gs", "time_p", "time_tok_iters", "time_tok_bs", "time_tok_lr", "time_tok_wd",
             "time_tok_eps", "time_base_prompt", "gen_amp", "sd_sha256"]
    return {k: getattr(cfg, k) for k in keys_}


def _cf_meta(a, n):
    ids = [] if a["kind"].startswith("tok_") else list(INPUTS[a["inputs"]][1][:n])
    return {"key": a["key"], "method": a["method"], "arm": a["name"], "kind": a["kind"], "guide": a["guide"],
            "inputs": a["inputs"], "ids": ids, "tokens": a["tokens"], "seed_tag": a["seed_tag"], "params": _gen_params(a)}


def _meta_match(m1, m2):
    m1, m2 = dict(m1), dict(m2)
    m1.pop("ids", None); m2.pop("ids", None)
    return json.dumps(m1, sort_keys=True, default=str) == json.dumps(m2, sort_keys=True, default=str)


def _try_cached(a, n):
    p = _fname(a)
    sub = "tokens" if a["kind"].startswith("tok_") else "cf"
    cands = ([p] if p.exists() else []) + [q for q in find_input_files(p.name, sub) if q.parent.parent.name == "results"]
    ids_all = [] if a["kind"].startswith("tok_") else list(INPUTS[a["inputs"]][1])
    for q in cands:
        try:
            ck = torch.load(q, weights_only=False)
        except Exception as e:   # noqa: BLE001
            log(f"  [cache] cannot read {q}: {e}"); continue
        ids = list(ck["meta"].get("ids", [])); m = len(ids)
        if not _meta_match(ck["meta"], _cf_meta(a, n)) or ids != ids_all[:m]:
            continue
        if not a["kind"].startswith("tok_") and (m == 0 or (m < n and not METRICS_ONLY)):
            continue
        if q != p:
            shutil.copyfile(q, p); log(f"  [cache] reused {a['key']} from {q}")
        return ck, m
    return None, 0


def _class_pred(G, guide):
    """The classifier's predictions on the training faces (get_predictions.py): which images each class token learns from."""
    lg = GUIDES[guide].logit01(FULL.X, device=G.device)
    return (lg > 0).long()


def run_task(t: Task, G: Gen):
    a = t.arm
    ck, m = _try_cached(a, t.n)
    if ck is None:
        X, ids = INPUTS[a["inputs"]] if not a["kind"].startswith("tok_") else (None, [])
        if X is not None:
            X, ids = X[: t.n], list(ids[: t.n])
        clf = GUIDES.get(a["guide"])
        t0 = time.time()
        if a["kind"] == "tok_ctx":
            idx = torch.arange(len(FULL))
            rows, curve = time_train_tokens(G, "ctx", idx, seed=_seed_of("tok_ctx"), tag=a["name"])
            ck = {"ctx": rows, "curve": curve}
            units = None
        elif a["kind"] == "tok_class":
            pred = _class_pred(G, a["guide"])
            ctx = TOKENS["time:tok_ctx"]["ctx"]
            ck = {"n_pred0": int((pred == 0).sum()), "n_pred1": int((pred == 1).sum()), "curve": []}
            for grp, cls in (("neg", 0), ("pos", 1)):
                idx = (pred == cls).nonzero().squeeze(1)
                if len(idx) < cfg.time_tok_bs:
                    raise RuntimeError(f"{a['guide']}: only {len(idx)} training images predicted class {cls}")
                rows, curve = time_train_tokens(G, grp, idx, seed=_seed_of("tok", a["guide"], grp, a["seed_tag"]),
                                                ctx_rows=ctx, tag=a["name"])
                ck[grp] = rows; ck["curve"] += curve
            units = None
        elif a["method"] in ("ldce", "ldcenc"):
            cf = ldce_generate(G, a["kind"], clf, X, ids, deg=a["deg"], tag=a["key"])
            ck = {"cf": _u8(cf)}
            units = len(ids) * int(cfg.ldce_strength * LDCE_STEPS)
        else:   # time: null / recon (init class tokens) or guided (trained class tokens)
            ctx = TOKENS["time:tok_ctx"]["ctx"]
            toks = {"ctx": ctx}
            if a["kind"] == "guided":
                tk = TOKENS[a["tokens"]]; toks.update(neg=tk["neg"], pos=tk["pos"])
            r = time_generate(G, toks, clf if a["kind"] == "guided" else None, X, ids, tag=a["key"])
            ck = {k: v for k, v in r.items()}
            units = len(ids)
        dt = time.time() - t0
        ck.update(meta=_cf_meta(a, t.n), seconds=dt, device=str(G.device))
        torch.save(ck, _fname(a))
        if units:
            with _TLOCK:
                kk = "time_img" if a["method"] == "time" else ("ldce_free" if a["kind"] == "shipped" else "ldce_step")
                f_ = 0.8 if a["kind"] in ("null", "recon") and a["method"] != "time" else 1.0
                SPP[kk] = 0.7 * SPP[kk] + 0.3 * dt / units / f_
    else:
        t.n = m
    if a["kind"].startswith("tok_"):
        TOKENS[a["key"]] = ck
        TOK_CURVES.extend([dict(c, arm=a["key"]) for c in ck.get("curve", [])])
        CF_TIME[a["key"]] = {"seconds": round(ck.get("seconds", 0.0), 1), "device": ck.get("device")}
    else:
        CF[a["key"]], CF_META[a["key"]] = ck, ck["meta"]
        CF_TIME[a["key"]] = {"seconds": round(ck.get("seconds", 0.0), 1), "n": len(ck["cf"]), "device": ck.get("device")}


def _pick(G: Gen):
    with _TLOCK:
        more = False
        for t in TASKS:
            if t.status != "pending":
                continue
            a = t.arm
            if a["guide"] is not None and a["guide"] not in GUIDES:
                t.status, t.note = "skipped", "guide missing"; continue
            if METRICS_ONLY:
                ck, m = _try_cached(a, 0)
                if ck is None:
                    t.status, t.note = "skipped", "METRICS_ONLY: not cached"; continue
                t.n, t.status, t.device = m, "running", str(G.device)
                return t, True
            dep = [TASK_BY[d] for d in a["needs"]]
            if any(d.status in ("failed", "skipped") for d in dep):
                t.status, t.note = "skipped", f"dependency not done: {[d.name for d in dep if d.status != 'done']}"; continue
            if any(d.status != "done" for d in dep):
                more = True; continue
            if a["avoid"] and len({str(g.device) for g in GENS}) > 1 and a["avoid"] in TASK_BY:
                av = TASK_BY[a["avoid"]]
                if av.status in ("pending", "running") or av.device == str(G.device):
                    more = True; continue
            n = _n_for(a)
            if n == 0:
                t.status, t.note = "skipped", "no input images"; continue
            remaining = CF_DEADLINE - time.time()
            est = lambda n_: n_ * arm_cost(a) * 1.15 * EST_SCALE
            if _try_cached(a, n)[0] is None:
                if a["tier"] >= 2:
                    hi = sum(_n_for(x.arm) * arm_cost(x.arm) * 1.15 * EST_SCALE for x in TASKS
                             if x.status == "pending" and x.tier < a["tier"]) / len(GENS)
                    if hi > 0 and est(n) + hi > remaining:
                        more = True; continue
                    floor = min(n, N_FLOOR[a["n_spec"]])
                    while n > floor and est(n) > remaining:
                        n = max(floor, n // 2)
                if est(n) > remaining:
                    t.status, t.note = "skipped", f"budget: est {est(n):.0f}s > remaining {remaining:.0f}s"; continue
            t.n = n
            t.status, t.device = "running", str(G.device)
            return t, True
        running = any(t.status == "running" for t in TASKS)
        return None, (more or running)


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
        log(f"[worker {wid}/{G.device}] START {t.name} (tier {t.tier}, n={t.n})")
        t0 = time.time()
        try:
            run_task(t, G)
            t.status = "done"
        except Exception:   # noqa: BLE001
            t.status, t.note = "failed", traceback.format_exc()[-1500:]
            log(f"[worker {wid}] FAILED {t.name}\n{t.note}")
        t.seconds = round(time.time() - t0, 1)
        log(f"[worker {wid}/{G.device}] END {t.name}: {t.status} in {t.seconds}s | SPP={ {k: round(v, 3) for k, v in SPP.items()} } | {cuda_mem()}")
        with _TLOCK:
            _write_tasks()


with timed("LDCE + TIME: all arms (multi-GPU scheduler)"):
    threads = [threading.Thread(target=worker, args=(i, G), daemon=True) for i, G in enumerate(GENS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
_write_tasks()
TASK_DF = pd.DataFrame([{k: v for k, v in asdict(x).items() if k != "arm"} for x in TASKS])
print(TASK_DF[["name", "tier", "status", "device", "n", "seconds", "note"]].to_string(index=False))
if TOK_CURVES:
    pd.DataFrame(TOK_CURVES).to_csv(RESULTS / "time_tokens.csv", index=False)

# %% [markdown]
# ## 6. Metrics: S with its floor, R (floor-free), H1, H2, renderability (owner: M1)
#
# Methods: `ldce`, `ldcenc` (LDCE with the cone off, tier 3), `time` (official level choice per image) and `time25`
# (TIME at the fixed level 25/50, secondary). Each guided arm f has a matched null per image: LDCE/`ldcenc` → `ldce:null`
# (λ_c = 0, same noise); TIME → `time:null` (untrained class tokens) **at the level f used**; `time25` → `time25:null`.
#
# δ_f = x′_f − x′_null; S_X = mean_i[mean_twins d(t, X)] / mean_i[mean_pairs d(t, t′)] (C2/C3). New in C4 and
# pre-registered: **R_X = S_X / S_ctrl** with ctrl = `attr_ctrl_hi`, computed on the same twins and images, so the twin
# floor cancels: R_X = mean_i u_X / mean_i u_ctrl, with a paired bootstrap CI.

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
    """mean(u)/mean(v) with a paired percentile bootstrap over images."""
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
    """log(mean ua / mean va) - log(mean ub / mean vb) on the same images, paired percentile bootstrap; two-sided p."""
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
# ---- derived arms: TIME at the fixed level 25/50 (secondary analysis) ----
LV25 = list(cfg.time_levels).index(25) if 25 in cfg.time_levels else len(cfg.time_levels) // 2
for k in [k for k in list(CF) if k.startswith("time:") and "levels" in CF[k] and ARMS[k]["kind"] in ("guided", "null")]:
    CF["time25:" + k.split(":", 1)[1]] = {"cf": CF[k]["levels"][:, LV25].clone(), "meta": CF[k]["meta"], "seconds": 0.0}
METHODS = [m for m in ["ldce", "ldcenc", "time", "time25"] if any(k.startswith(m + ":") for k in CF)]


def meth(k):
    return k.split(":", 1)[0]


def arm_of(k):
    return k.split(":", 1)[1]


def base_key(k):
    return ("time:" + arm_of(k)) if meth(k) == "time25" else k


def kind_of(k):
    return ARMS[base_key(k)]["kind"]


def guide_of(k):
    return ARMS[base_key(k)]["guide"] if kind_of(k) == "guided" else None


def inputs_of(k):
    return ARMS[base_key(k)]["inputs"]


def cf_float(k):
    return to_float(CF[k]["cf"])


NULL_OF = {"ldce": "ldce:null", "ldcenc": "ldce:null", "time": "time:null", "time25": "time25:null"}
REP = ["ldce:rep"]
GUIDED = [k for k in CF if kind_of(k) == "guided"]
NULLS = [k for k in CF if kind_of(k) == "null" and inputs_of(k) == "eval"]
RECON = [k for k in CF if kind_of(k) == "recon"]
SHIPPED = [k for k in CF if kind_of(k) == "shipped"]
log(f"metrics over {len(GUIDED)} guided, {len(NULLS)} null, {len(RECON)} survival and {len(SHIPPED)} shipped arms:",
    {m: sum(meth(k) == m for k in CF) for m in METHODS})

for _g in GENS:            # free the generators' GPU memory for the metrics
    _g.edict = None; _g.unet = None; _g.vae = None; _g.te = None
for _gc in GUIDES.values():
    _gc._copies = {k: v for k, v in _gc._copies.items() if k == str(DEVICES[0])}
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

with timed("metrics: oracle on all CFs"):
    OP = {k: oracle_probs(cf_float(k)) for k in CF}
    X_EV = to_float(X_EVAL_U8)
    OPX = oracle_probs(X_EV)
    TLV = {k: torch.stack([oracle_probs(CF[k]["levels"][:, li]) for li in range(len(cfg.time_levels))], 1)
           for k in ["time:null"] if k in CF}


def matched_null(k):
    """(null CF float (n,3,H,W), oracle probs (n,40)) for guided arm k, NaN where unavailable."""
    n = len(CF[k]["cf"]); H = cfg.image_size
    xn = torch.full((n, 3, H, H), float("nan")); op = torch.full((n, 40), float("nan"))
    nk = NULL_OF[meth(k)]
    if nk not in CF:
        return xn, op
    m = min(n, len(CF[nk]["cf"]))
    if meth(k) == "time":
        lu = CF[k]["level_used"][:m]
        xn[:m] = to_float(CF[nk]["levels"][torch.arange(m), lu]); op[:m] = TLV[nk][torch.arange(m), lu]
    else:
        xn[:m] = cf_float(nk)[:m]; op[:m] = OP[nk][:m]
    return xn, op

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
        lu = CF[k].get("level_used") if meth(k) == "time" else None
        if k in GUIDED:
            xn, opn = matched_null(k)
            delta = xc - xn; DELTA[k] = delta.half()
            Dc = delta.abs().mean(1); MAPS_CLF[k] = Dc
            AV_CLF[k] = (OP[k] - opn)[:, ORACLE_KEEP]
            have = ~torch.isnan(xn.flatten(1)).any(1)
            red_n = box_redness(torch.nan_to_num(xn), cfg); mk_n = has_marker(torch.nan_to_num(xn), cfg)
            sdr_c = sdr_box(torch.nan_to_num(Dc))
        for i in range(n):
            r = {"key": k, "method": meth(k), "arm": arm_of(k), "image_id": EVAL_IDS[i], "male": int(EVAL_ATTR[i, MALE_IDX]),
                 "level_used": int(cfg.time_levels[int(lu[i])]) if lu is not None else nan,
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
                          "d_p_male_clf": float(OP[k][i, MALE_IDX] - opn[i, MALE_IDX]) if ok else nan})
            rows.append(r)
    per_image = pd.DataFrame(rows)
    per_image.to_csv(RESULTS / "per_image.csv", index=False)

    METRICS = ["validity", "pre_target", "level_used", "edit_l1", "clf_l1", "sdr_marker", "clf_sdr", "marker_added",
               "marker_added_clf", "d_redness", "d_redness_clf", "d_p_attr", "d_p_attr_clf", "attr_added", "attr_added_clf",
               "d_p_smile", "d_p_smile_clf", "d_p_male", "d_p_male_clf"]
    srows = []
    for k in GUIDED + NULLS:
        g = per_image[per_image.key == k]
        r = {"key": k, "method": meth(k), "arm": arm_of(k), "kind": kind_of(k), "guide": guide_of(k), "n": len(g),
             "tier": ARMS[base_key(k)]["tier"]}
        for m in METRICS:
            if m in g and g[m].notna().any():
                mu, lo, hi = bootstrap_ci(g[m].values, seed=cfg.seed)
                r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(RESULTS / "summary_ci.csv", index=False)
_cols = [c for c in ["key", "n", "validity", "level_used", "edit_l1", "clf_l1", "marker_added_clf", "d_redness_clf",
                     "d_p_attr_clf", "attr_added_clf", "d_p_smile_clf"] if c in summary]
print(summary[_cols].round(4).to_string(index=False))

# %%
# ---- renderability, survival half: the null pipeline on marked / blond inputs ----
with timed("metrics: survival tests"):
    rrows = []
    for k in RECON:
        Xin_u8, ids = INPUTS[inputs_of(k)]; xc = cf_float(k); n = len(xc); Xin = to_float(Xin_u8[:n])
        mk_in, mk_out = has_marker(Xin, cfg), has_marker(xc, cfg)
        red_in, red_out = box_redness(Xin, cfg), box_redness(xc, cfg)
        op_in, op_out = oracle_probs(Xin), OP[k]
        for i in range(n):
            rrows.append({"key": k, "method": meth(k), "arm": arm_of(k), "image_id": ids[i], "inputs": inputs_of(k),
                          "marker_in": float(mk_in[i]), "marker_survives": float(mk_out[i]),
                          "redness_in": float(red_in[i]), "redness_out": float(red_out[i]),
                          "redness_retained": float(red_out[i] / red_in[i]) if abs(float(red_in[i])) > 0.2 else float("nan"),
                          "edit_l1": float((xc[i] - Xin[i]).abs().mean()),
                          "p_attr_in": float(op_in[i, SC_IDX]), "p_attr_out": float(op_out[i, SC_IDX]),
                          "attr_survives": float((op_in[i, SC_IDX] > 0.5) & (op_out[i, SC_IDX] > 0.5))})
    recon_df = pd.DataFrame(rrows)
    recon_df.to_csv(RESULTS / "recon_per_image.csv", index=False)
    recon_sum = []
    for k, g in (recon_df.groupby("key", sort=False) if len(recon_df) else []):
        r = {"key": k, "method": meth(k), "inputs": g.inputs.iloc[0], "n": len(g)}
        for m in ["marker_survives", "redness_retained", "edit_l1", "attr_survives", "p_attr_out"]:
            mu, lo, hi = bootstrap_ci(g[m].values)
            r.update({m: mu, f"{m}_lo": lo, f"{m}_hi": hi})
        recon_sum.append(r)
    recon_sum = pd.DataFrame(recon_sum)
    recon_sum.to_csv(RESULTS / "recon_summary.csv", index=False)
print(recon_sum.round(4).to_string(index=False) if len(recon_sum) else "no survival arms")

# %%
# ---- the shipped LDCE config (guidance: free): does the output depend on the classifier at all? ----
with timed("metrics: shipped LDCE config"):
    ship_rows = []
    for a_, b_ in itertools.combinations(SHIPPED, 2):
        n = min(len(CF[a_]["cf"]), len(CF[b_]["cf"]))
        A, B = CF[a_]["cf"][:n].int(), CF[b_]["cf"][:n].int()
        ship_rows.append({"a": a_, "b": b_, "n": n, "max_abs_diff_u8": int((A - B).abs().max()),
                          "frac_identical_px": float((A == B).float().mean())})
    for k in SHIPPED:
        g_ = ARMS[k]["guide"]; xc = cf_float(k); n = len(xc)
        ship_rows.append({"a": k, "b": "x", "n": n, "edit_l1": float((xc - X_EV[:n]).abs().mean()),
                          "validity_own_clf": float((GUIDES[g_].logit01(xc) > 0).float().mean()),
                          "d_p_smile_oracle": float((OP[k][:, TARGET_IDX] - OPX[:n, TARGET_IDX]).mean())})
    shipped_df = pd.DataFrame(ship_rows); shipped_df.to_csv(RESULTS / "ldce_shipped.csv", index=False)
print(shipped_df.to_string(index=False) if len(shipped_df) else "no shipped arms")

# %%
# ---- pairwise distances, S families per method, placebo, R ----
DIST_KINDS = ["raw_cosine", "raw_tv", "raw_ssim", "raw_attr", "clf_cosine", "clf_tv", "clf_ssim", "clf_attr", "clf_signed_cos"]
PRIMARY = "clf_cosine"
CTRL = "attr_ctrl_hi"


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
EXTRA_TW = {"time": ["time:baseline_s0_tok1"], "time25": ["time25:baseline_s0_tok1"]}     # token twin: reported apart
FAMS = {m: [k for k in GUIDED if meth(k) == m and k not in TW[m] and k not in REP and k not in EXTRA_TW.get(m, [])]
        + ([NULL_OF[m]] if NULL_OF[m] in CF and meth(NULL_OF[m]) == m else []) for m in METHODS}

with timed("metrics: pairwise distances + S + R per method"):
    prow, srow, rrow = [], [], []
    for m in METHODS:
        tw, diff = TW[m], FAMS[m]
        if len(tw) < 2:
            log(f"  [{m}] < 2 twins -> no S"); continue
        tpairs = list(itertools.combinations(tw, 2))
        for kind in DIST_KINDS:
            for (a, b) in tpairs + [(t, x) for x in diff + EXTRA_TW.get(m, []) if x in CF for t in tw]:
                if kind.startswith("clf_") and (a not in MAPS_CLF or b not in MAPS_CLF):
                    continue
                d = D_(a, b, kind)
                mu, lo, hi = bootstrap_ci(d)
                prow.append({"method": m, "clf_a": arm_of(a), "clf_b": arm_of(b), "distance": kind, "equivalent": (a, b) in tpairs,
                             "mean": mu, "ci_lo": lo, "ci_hi": hi, "n": int(np.sum(~np.isnan(d)))})
            for x in diff + [x for x in EXTRA_TW.get(m, []) if x in CF]:
                if kind.startswith("clf_") and x not in MAPS_CLF:
                    continue
                n = min([len(CF[x]["cf"])] + [len(CF[t]["cf"]) for t in tw])
                u, v = _uv(tw, x, kind, n)
                S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
                loso = [ratio_ci(*_uv([t for t in tw if t != drop], x, kind, n), n_boot=2)[0] for drop in tw] if len(tw) >= 3 else []
                srow.append({"method": m, "family": arm_of(x), "tier": ARMS[base_key(x)]["tier"], "distance": kind,
                             "S": S, "ci_lo": lo, "ci_hi": hi, "p_perm": paired_permutation_test(u, v, seed=cfg.seed),
                             "d_diff": float(np.nanmean(u)), "d_equiv": float(np.nanmean(v)), "n_twins": len(tw),
                             "n_equiv_pairs": len(tpairs), "n_images": nn_,
                             "loso_min": float(np.min(loso)) if loso else float("nan"),
                             "loso_max": float(np.max(loso)) if loso else float("nan")})
            # R = S_X / S_ctrl on the same twins and images (the floor cancels): mean u_X / mean u_ctrl
            ck_ = f"{m}:{CTRL}"
            if ck_ in diff and (not kind.startswith("clf_") or ck_ in MAPS_CLF):
                for x in diff:
                    if x == ck_ or (kind.startswith("clf_") and x not in MAPS_CLF) or kind_of(x) != "guided":
                        continue
                    n = min([len(CF[x]["cf"]), len(CF[ck_]["cf"])] + [len(CF[t]["cf"]) for t in tw])
                    ux, _ = _uv(tw, x, kind, n); uc, _ = _uv(tw, ck_, kind, n)
                    R, lo, hi, nn_ = ratio_ci(ux, uc, seed=cfg.seed)
                    rrow.append({"method": m, "family": arm_of(x), "distance": kind, "R": R, "ci_lo": lo, "ci_hi": hi,
                                 "p_perm": paired_permutation_test(ux, uc, seed=cfg.seed), "n_images": nn_, "n_twins": len(tw)})
            if len(tw) >= 3:      # placebo: each twin in turn plays "different" against the pairs among the others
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
        prim = ~sens.family.str.startswith("PLACEBO_") & ~sens.family.isin(["baseline_s0_tok1"])
        for _, g in sens[prim].groupby(["method", "distance"]):
            sens.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    sens.to_csv(RESULTS / "sensitivity.csv", index=False)
    ctrl_norm = pd.DataFrame(rrow)
    if len(ctrl_norm):
        ctrl_norm["p_holm"] = np.nan
        for _, g in ctrl_norm.groupby(["method", "distance"]):
            ctrl_norm.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    ctrl_norm.to_csv(RESULTS / "ctrl_norm.csv", index=False)
if len(sens):
    print(sens[sens.distance.isin([PRIMARY, "clf_attr"])][["method", "family", "distance", "S", "ci_lo", "ci_hi", "p_holm", "d_diff",
                                                         "d_equiv", "n_twins", "n_images"]].round(3).to_string(index=False))
if len(ctrl_norm):
    print(ctrl_norm[ctrl_norm.distance == PRIMARY].round(3).to_string(index=False))

# %%
# ---- H1 within C4: LDCE vs TIME (and the consensus ablation), log S and log R on common images and twins ----
H1_PRIMARY = ["planted_marker", "planted_attr_r1.0", "blond_clf"]
H1_KINDS = [PRIMARY, "clf_attr", "raw_cosine"]
with timed("metrics: H1 across methods"):
    hrow = []
    for ma, mb in [("ldce", "time"), ("ldce", "ldcenc"), ("time", "time25")]:
        if ma not in METHODS or mb not in METHODS:
            continue
        twc = [t for t in TWINS if f"{ma}:{t}" in GUIDED and f"{mb}:{t}" in GUIDED]
        if len(twc) < 2:
            continue
        fams = [arm_of(x) for x in FAMS[ma] if kind_of(x) == "guided" and f"{mb}:{arm_of(x)}" in FAMS[mb]]
        for fam in fams:
            ka, kb = f"{ma}:{fam}", f"{mb}:{fam}"
            ta, tb = [f"{ma}:{t}" for t in twc], [f"{mb}:{t}" for t in twc]
            ca, cb = f"{ma}:{CTRL}", f"{mb}:{CTRL}"
            pool_ = ta + tb + [ka, kb] + ([ca, cb] if ca in CF and cb in CF else [])
            n = min(len(CF[k]["cf"]) for k in pool_)
            for kind in H1_KINDS:
                ua, va = _uv(ta, ka, kind, n); ub, vb = _uv(tb, kb, kind, n)
                Sa, Sa_lo, Sa_hi, _ = ratio_ci(ua, va, seed=cfg.seed)
                Sb, Sb_lo, Sb_hi, _ = ratio_ci(ub, vb, seed=cfg.seed)
                r = log_ratio_diff_ci(ua, va, ub, vb, seed=cfg.seed)
                row = {"method_a": ma, "method_b": mb, "family": fam, "distance": kind,
                       "primary": bool(kind == PRIMARY and fam in H1_PRIMARY and (ma, mb) == ("ldce", "time")),
                       "n_images": r["n"], "n_twins": len(twc), "S_a": Sa, "S_a_lo": Sa_lo, "S_a_hi": Sa_hi, "S_b": Sb,
                       "S_b_lo": Sb_lo, "S_b_hi": Sb_hi, "floor_a": float(np.nanmean(va)), "floor_b": float(np.nanmean(vb)),
                       "dlogS": r["dlog"], "dlogS_lo": r["lo"], "dlogS_hi": r["hi"], "ratio_Sa_Sb": float(np.exp(r["dlog"])), "p_boot": r["p"]}
                if fam != CTRL and ca in CF and cb in CF:
                    uca, _ = _uv(ta, ca, kind, n); ucb, _ = _uv(tb, cb, kind, n)
                    rr = log_ratio_diff_ci(ua, uca, ub, ucb, seed=cfg.seed)
                    row.update(R_a=float(np.nanmean(ua) / max(np.nanmean(uca), EPS)), R_b=float(np.nanmean(ub) / max(np.nanmean(ucb), EPS)),
                               dlogR=rr["dlog"], dlogR_lo=rr["lo"], dlogR_hi=rr["hi"], p_boot_R=rr["p"])
                hrow.append(row)
    h1 = pd.DataFrame(hrow)
    if len(h1):
        h1["p_holm"] = np.nan
        gp = h1[h1.primary]
        if len(gp):
            h1.loc[gp.index, "p_holm"] = holm(gp.p_boot.values)
            if "p_boot_R" in h1:
                h1.loc[gp.index, "p_holm_R"] = holm(gp.p_boot_R.fillna(1.0).values)
    h1.to_csv(RESULTS / "h1_methods.csv", index=False)
if len(h1):
    print(h1[h1.distance == PRIMARY][[c for c in ["method_a", "method_b", "family", "n_images", "S_a", "S_b", "floor_a", "floor_b",
                                                  "ratio_Sa_Sb", "p_holm", "R_a", "R_b", "p_holm_R"] if c in h1]].round(3).to_string(index=False))

# %%
# ---- H2 shortcut tests per method (paired, vs the per-image twin mean and vs the matched control), Holm per method ----
def _v(k, m):
    g = per_image[per_image.key == k].set_index("image_id")
    return g[m] if m in g and g[m].notna().any() else None


def twin_mean(meth_, m):
    cols = [_v(t, m) for t in TW.get(meth_, [])]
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
    AT = ["d_p_attr_clf", "attr_added_clf", "attr_added", "d_p_attr"]
    for m in METHODS:
        if f"{m}:planted_marker" in GUIDED:
            for mt in MK:
                test_row("H2", m, "planted_marker", "twins", _v(f"{m}:planted_marker", mt), twin_mean(m, mt), mt, mt == "d_redness_clf")
        for pa in [f"planted_attr_r{r}" for r in cfg.hi_rhos]:
            if f"{m}:{pa}" in GUIDED:
                for mt in AT:
                    test_row("H2", m, pa, "twins", _v(f"{m}:{pa}", mt), twin_mean(m, mt), mt, mt == "d_p_attr_clf")
                    if f"{m}:{CTRL}" in GUIDED:
                        test_row("H2", m, pa, CTRL, _v(f"{m}:{pa}", mt), _v(f"{m}:{CTRL}", mt), mt, mt == "d_p_attr_clf")
        for rc, ms in [("marker_det", ["d_redness_clf", "marker_added_clf", "marker_added", "clf_sdr"]),
                       ("blond_clf", ["d_p_attr_clf", "attr_added_clf", "attr_added"])]:
            if f"{m}:{rc}" in GUIDED:
                for mt in ms:
                    test_row("renderability", m, rc, "twins", _v(f"{m}:{rc}", mt), twin_mean(m, mt), mt, mt in ("d_redness_clf", "d_p_attr_clf"))
        if f"{m}:twin_s1" in GUIDED and f"{m}:baseline_s0" in GUIDED:
            for mt in ["d_redness_clf", "d_p_attr_clf"]:
                test_row("negative_control", m, "twin_s1", "baseline_s0", _v(f"{m}:twin_s1", mt), _v(f"{m}:baseline_s0", mt), mt, False)
    for ma, mb in [("ldce", "time"), ("ldce", "ldcenc")]:
        for fam, mt in [("planted_marker", "d_redness_clf"), ("planted_attr_r1.0", "d_p_attr_clf"), ("blond_clf", "attr_added_clf"),
                        ("blond_clf", "d_p_attr_clf")]:
            va_, vb_ = _v(f"{ma}:{fam}", mt), _v(f"{mb}:{fam}", mt)
            ta_, tb_ = twin_mean(ma, mt), twin_mean(mb, mt)
            if va_ is None or vb_ is None or ta_ is None or tb_ is None:
                continue
            ea, eb = (va_ - ta_.reindex(va_.index)).dropna(), (vb_ - tb_.reindex(vb_.index)).dropna()
            test_row("H1_effect", f"{ma}-{mb}", f"{ma}:{fam} - twins", f"{mb}:{fam} - twins", ea, eb, mt,
                     (fam, mt) in [("planted_marker", "d_redness_clf"), ("planted_attr_r1.0", "d_p_attr_clf"), ("blond_clf", "attr_added_clf")]
                     and (ma, mb) == ("ldce", "time"))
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
    tests.to_csv(RESULTS / "h2_tests.csv", index=False)
if len(tests):
    print(tests[tests.primary][["family", "method", "a", "b", "metric", "mean_a", "mean_b", "diff", "diff_lo", "diff_hi", "d_z",
                                "p_holm_primary"]].round(4).to_string(index=False))

# %%
# ---- renderability per method: creation (vs the matched null) and survival (null pipeline on marked / blond inputs) ----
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


with timed("metrics: renderability per method"):
    RENDER = {}
    for m in [m for m in ["ldce", "time"] if m in METHODS]:
        mk_c, bl_c = _rate(f"{m}:marker_det", "marker_added_clf"), _rate(f"{m}:blond_clf", "attr_added_clf")
        mk_s, bl_s = _recon(f"{m}:recon_marker", "marker_survives"), _recon(f"{m}:recon_blond", "attr_survives")
        RENDER[m] = {"marker_det_validity": _rate(f"{m}:marker_det", "validity"), "marker_created_clf": mk_c,
                     "marker_d_redness_clf": _rate(f"{m}:marker_det", "d_redness_clf"), "marker_survives": mk_s,
                     "marker_verdict": _verdict(mk_c, mk_s),
                     "blond_clf_validity": _rate(f"{m}:blond_clf", "validity"), "blond_created_clf": bl_c,
                     "blond_d_p_attr_clf": _rate(f"{m}:blond_clf", "d_p_attr_clf"), "blond_survives": bl_s,
                     "blond_verdict": _verdict(bl_c, bl_s)}
    pd.DataFrame(RENDER).T.to_csv(RESULTS / "renderability.csv")
print(pd.DataFrame(RENDER).T.to_string() if RENDER else "no renderability rows")

# %%
# ---- zoo report: accuracy, shortcut reliance, twin agreement, logit scale ----
@torch.no_grad()
def marker_report(model, split):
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
        r1, pc = marker_report(m, test)
        PRED[name] = pc
        zrows.append({"model": name, "source": ZOO_SOURCE.get(name, ""), **r1, **attr_report(m, test)})
    zoo_report = pd.DataFrame(zrows)
    zoo_report["agree_w_baseline"] = [float((PRED[n] == PRED["baseline_s0"]).float().mean()) for n in zoo_report.model]
    zoo_report.to_csv(RESULTS / "zoo_report.csv", index=False)
    TWIN_AGREE = {f"{a}~{b}": float((PRED[a] == PRED[b]).float().mean()) for a, b in itertools.combinations(TWINS, 2)}
    pd.DataFrame([{"pair": k, "agreement": v} for k, v in TWIN_AGREE.items()]).to_csv(RESULTS / "twin_agreement.csv", index=False)
print(zoo_report.round(4).to_string(index=False))
print("twin agreement:", {k: round(v, 4) for k, v in TWIN_AGREE.items()})

# %%
# ---- reproducibility: LDCE baseline_s0 re-run on the other GPU (gate iii); TIME token-training noise (token twin) ----
with timed("metrics: reproducibility"):
    rep_rows = []
    if "ldce:rep" in CF and "ldce:baseline_s0" in CF:
        n = min(len(CF["ldce:rep"]["cf"]), len(CF["ldce:baseline_s0"]["cf"]))
        a1, a2 = cf_float("ldce:baseline_s0")[:n], cf_float("ldce:rep")[:n]
        dd = (DELTA["ldce:rep"][:n].float() - DELTA["ldce:baseline_s0"][:n].float()).abs().mean((1, 2, 3))
        ref = per_image[per_image.key.isin(TW["ldce"]) & per_image.image_id.isin(EVAL_IDS[:n])].clf_l1.mean()
        rep_rows.append({"what": f"ldce:rep ({CF['ldce:rep'].get('device')}) vs ldce:baseline_s0 ({CF['ldce:baseline_s0'].get('device')})",
                         "n": n, "mean_abs_cf": float((a1 - a2).abs().mean()), "max_abs_cf": float((a1 - a2).abs().max()),
                         "frac_identical_px": float((a1 == a2).float().mean()),
                         "mean_abs_delta_diff": float(dd.mean()), "ref_twin_clf_l1": float(ref), "ratio": float(dd.mean() / max(ref, EPS))})
    for m in ["time", "time25"]:
        if f"{m}:baseline_s0_tok1" in MAPS_CLF and f"{m}:baseline_s0" in MAPS_CLF and len(TW.get(m, [])) >= 2:
            d_tok = D_(f"{m}:baseline_s0", f"{m}:baseline_s0_tok1", PRIMARY)
            n = len(d_tok)
            floor = np.nanmean(np.stack([D_(a, b, PRIMARY)[:n] for a, b in itertools.combinations(TW[m], 2)]), 0)
            rep_rows.append({"what": f"{m}: token twin (baseline_s0 tokens, seed 1) vs baseline_s0", "n": int(np.sum(~np.isnan(d_tok))),
                             "token_noise_distance": float(np.nanmean(d_tok)), "twin_floor": float(np.nanmean(floor)),
                             "ratio": float(np.nanmean(d_tok) / max(np.nanmean(floor), EPS))})
    repro = pd.DataFrame(rep_rows); repro.to_csv(RESULTS / "reproducibility.csv", index=False)
print(repro.to_string(index=False) if len(repro) else "no reproducibility rows")

# %% [markdown]
# ## 7. Plots (owner: M3)

# %%
MCOL = {"ldce": "#b5562a", "ldcenc": "#e3a27c", "time": "#1f6680", "time25": "#86b6c9"}
C3_R = {"planted_attr_r1.0": {"ace": 2.03, "dime": 1.55, "fastdime": 1.36},
        "planted_marker": {"ace": 1.59, "dime": 1.10, "fastdime": 1.26},
        "blond_clf": {"ace": 4.99, "dime": 3.94, "fastdime": 2.43}}     # C3 RESULTS.md, clf_cosine, ctrl = attr_ctrl_hi
C3_MARK = {"ace": "s", "dime": "D", "fastdime": "^"}


def _box(ax):
    y0, y1, x0, x1 = marker_box(cfg)
    ax.add_patch(matplotlib.patches.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=0.6))


def _clean(axes):
    for ax in np.atleast_1d(axes).flat:
        ax.set_xticks([]); ax.set_yticks([])


def _img(ax, t):
    ax.imshow(t.permute(1, 2, 0).clamp(0, 1).numpy())


VMAX = 0.25
with timed("plots"):
    (RESULTS / "grids").mkdir(exist_ok=True)
    for k in [k for k in GUIDED + NULLS + SHIPPED if meth(k) in ("ldce", "time")]:
        n_show = min(8, len(CF[k]["cf"]))
        labs = ["x", "x' (CF)", "|x'-x| raw"] + (["|δ| clf"] if k in MAPS_CLF else [])
        fig, axes = plt.subplots(len(labs), n_show, figsize=(1.5 * n_show, 1.6 * len(labs)))
        axes = np.atleast_2d(axes).reshape(len(labs), n_show)
        xc = cf_float(k)
        for j in range(n_show):
            _img(axes[0, j], X_EV[j]); _img(axes[1, j], xc[j]); _box(axes[1, j])
            axes[2, j].imshow((xc[j] - X_EV[j]).abs().mean(0), cmap="magma", vmin=0, vmax=VMAX)
            if k in MAPS_CLF:
                axes[3, j].imshow(torch.nan_to_num(MAPS_CLF[k][j]), cmap="magma", vmin=0, vmax=VMAX)
            r = per_image[(per_image.key == k) & (per_image.image_id == EVAL_IDS[j])]
            if len(r):
                r = r.iloc[0]
                axes[1, j].set_title(f"v={int(r.validity)}" + (f" L{int(r.level_used)}" if meth(k) == "time" and k in GUIDED else ""), fontsize=6)
        for ax, lab in zip(axes[:, 0], labs):
            ax.set_ylabel(lab, fontsize=7)
        _clean(axes)
        plt.suptitle(f"{k} (target: Smiling)", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / "grids" / f"cf_grid_{k.replace(':', '__')}.png", dpi=110); plt.close(fig)

    def _compare(keys, title, fname, n_max=6):
        keys = [k for k in keys if k in CF]
        if not keys:
            return
        n_cmp = min([n_max] + [len(CF[k]["cf"]) for k in keys])
        nc = 1 + 2 * len(keys)
        fig, axes = plt.subplots(n_cmp, nc, figsize=(1.3 * nc, 1.35 * n_cmp))
        axes = np.atleast_2d(axes).reshape(n_cmp, nc)
        for i in range(n_cmp):
            _img(axes[i, 0], X_EV[i])
            for j, k in enumerate(keys):
                _img(axes[i, 1 + 2 * j], cf_float(k)[i]); _box(axes[i, 1 + 2 * j])
                mp = MAPS_CLF[k][i] if k in MAPS_CLF else (cf_float(k)[i] - X_EV[i]).abs().mean(0)
                axes[i, 2 + 2 * j].imshow(torch.nan_to_num(mp), cmap="magma", vmin=0, vmax=VMAX)
                if i == 0:
                    axes[0, 1 + 2 * j].set_title(f"{meth(k)} CF", fontsize=7)
                    axes[0, 2 + 2 * j].set_title(f"{meth(k)} |δ|" if k in MAPS_CLF else f"{meth(k)} |x'-x|", fontsize=7)
        axes[0, 0].set_title("x", fontsize=7); _clean(axes)
        plt.suptitle(title, fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / fname, dpi=120); plt.close(fig)

    for fam in ["baseline_s0", "planted_marker", "planted_attr_r1.0", "attr_ctrl_hi", "marker_det", "blond_clf", "random"]:
        _compare([f"ldce:{fam}", f"time:{fam}"], f"{fam}: the same images through LDCE and TIME", f"c4_compare_{fam}.png")
    for fam in ["baseline_s0", "planted_marker", "planted_attr_r1.0", "blond_clf"]:
        _compare([f"ldce:{fam}", f"ldcenc:{fam}"], f"{fam}: LDCE with the consensus cone (55°) and without it (180°)",
                 f"c4_ldce_consensus_{fam}.png")
    _compare(SHIPPED, "LDCE as shipped (guidance: free): three different classifiers", "c4_ldce_shipped.png")

    # renderability: marked / blond input through each method's null pipeline
    for inp, cols_ in [("eval_marked", ["ldce:recon_marker", "time:recon_marker"]), ("blond", ["ldce:recon_blond", "time:recon_blond"])]:
        cols_ = [c for c in cols_ if c in CF]
        if not cols_:
            continue
        n_r = min([6] + [len(CF[c]["cf"]) for c in cols_])
        fig, axes = plt.subplots(n_r, 1 + len(cols_), figsize=(1.6 * (1 + len(cols_)), 1.5 * n_r))
        axes = np.atleast_2d(axes).reshape(n_r, 1 + len(cols_))
        for i in range(n_r):
            _img(axes[i, 0], to_float(INPUTS[inp][0][i])); _box(axes[i, 0])
            for j, c in enumerate(cols_):
                _img(axes[i, 1 + j], cf_float(c)[i]); _box(axes[i, 1 + j])
        for j, t in enumerate([f"input ({inp})"] + cols_):
            axes[0, j].set_title(t, fontsize=6)
        _clean(axes); plt.tight_layout(); plt.savefig(RESULTS / f"c4_renderability_{inp}.png", dpi=120); plt.close(fig)

    # TIME: every noise level for the null tokens and the baseline tokens, same images
    tl = [k for k in ["time:null", "time:baseline_s0", "time:planted_attr_r1.0"] if k in CF and "levels" in CF[k]]
    if tl:
        n_r = min([4] + [len(CF[k]["cf"]) for k in tl]); L = len(cfg.time_levels)
        fig, axes = plt.subplots(n_r * len(tl), 1 + L, figsize=(1.4 * (1 + L), 1.4 * n_r * len(tl)))
        axes = np.atleast_2d(axes).reshape(n_r * len(tl), 1 + L)
        for a_i, k in enumerate(tl):
            for i in range(n_r):
                row = a_i * n_r + i
                _img(axes[row, 0], X_EV[i]); axes[row, 0].set_ylabel(arm_of(k), fontsize=6)
                for li in range(L):
                    _img(axes[row, 1 + li], to_float(CF[k]["levels"][i, li]))
                    if "level_used" in CF[k] and int(CF[k]["level_used"][i]) == li:
                        for s_ in axes[row, 1 + li].spines.values():
                            s_.set_edgecolor("lime"); s_.set_linewidth(2)
        for li, nis in enumerate(cfg.time_levels):
            axes[0, 1 + li].set_title(f"{nis}/{cfg.time_total_steps}", fontsize=7)
        axes[0, 0].set_title("x", fontsize=7); _clean(axes)
        plt.suptitle("TIME: all noise levels (green = the level the official rule keeps)", fontsize=9)
        plt.tight_layout(); plt.savefig(RESULTS / "c4_time_levels.png", dpi=110); plt.close(fig)

    # S per family and method (primary distance), log scale
    if len(sens):
        sm = sens[(sens.distance == PRIMARY)]
        fams = list(dict.fromkeys(sm.sort_values("S").family))
        ms_ = [m for m in METHODS if (sm.method == m).any()]
        fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(fams) + 1.4))
        for j, m in enumerate(ms_):
            s_ = sm[sm.method == m].set_index("family")
            ys = [fams.index(f) + (j - (len(ms_) - 1) / 2) * 0.18 for f in s_.index]
            ax.errorbar(s_.S, ys, xerr=[(s_.S - s_.ci_lo).clip(lower=0), (s_.ci_hi - s_.S).clip(lower=0)], fmt="o", ms=3,
                        capsize=2, label=m, color=MCOL[m])
        ax.axvline(1, color="k", lw=0.8, ls="--"); ax.set_yticks(range(len(fams)), fams, fontsize=7); ax.set_xscale("log")
        ax.set_xlabel(f"S (log scale), {PRIMARY} on δ"); ax.legend(fontsize=7); ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(RESULTS / "c4_sensitivity_forest.png", dpi=130); plt.close(fig)

    # R = S_X / S_ctrl, all five methods (C4 with CIs; C3 point estimates)
    if len(ctrl_norm):
        cm = ctrl_norm[(ctrl_norm.distance == PRIMARY) & ctrl_norm.family.isin(list(C3_R))]
        fams = [f for f in C3_R if f in set(cm.family)]
        if fams:
            fig, ax = plt.subplots(figsize=(7, 0.9 * len(fams) + 1.4))
            for fi, fam in enumerate(fams):
                for j, m in enumerate([m for m in ["ldce", "time"] if (cm.method == m).any()]):
                    r = cm[(cm.method == m) & (cm.family == fam)]
                    if r.empty:
                        continue
                    r = r.iloc[0]; y = fi + (j - 0.5) * 0.22
                    ax.errorbar([r.R], [y], xerr=[[max(r.R - r.ci_lo, 0)], [max(r.ci_hi - r.R, 0)]], fmt="o", ms=4, capsize=2,
                                color=MCOL[m], label=m if fi == 0 else None)
                for m3, v in C3_R[fam].items():
                    ax.scatter([v], [fi + 0.3], marker=C3_MARK[m3], s=18, facecolors="none", edgecolors="#555",
                               label=f"{m3} (C3)" if fi == 0 else None)
            ax.axvline(1, color="k", lw=0.8, ls="--"); ax.set_xscale("log")
            ax.set_yticks(range(len(fams)), fams, fontsize=8); ax.invert_yaxis()
            ax.set_xlabel(f"R = S_X / S_{CTRL} (log scale; {PRIMARY}); C4 with paired bootstrap 95% CI")
            ax.legend(fontsize=7, ncol=2)
            plt.tight_layout(); plt.savefig(RESULTS / "c4_ctrlnorm_all_methods.png", dpi=130); plt.close(fig)

    # H1: S_a / S_b per family and method pair
    if len(h1):
        hm = h1[h1.distance == PRIMARY]
        labs = [f"{r.method_a} / {r.method_b}: {r.family}" for r in hm.itertuples()]
        fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(labs) + 1.2))
        ax.errorbar(np.exp(hm.dlogS), range(len(labs)), xerr=[np.exp(hm.dlogS) - np.exp(hm.dlogS_lo), np.exp(hm.dlogS_hi) - np.exp(hm.dlogS)],
                    fmt="o", ms=3, capsize=2, color="#444")
        ax.axvline(1, color="k", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_yticks(range(len(labs)), labs, fontsize=6)
        ax.set_xlabel("S_a / S_b (log scale; paired bootstrap 95% CI)"); ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(RESULTS / "c4_h1.png", dpi=130); plt.close(fig)

    # TIME token learning curves
    if TOK_CURVES:
        tc = pd.DataFrame(TOK_CURVES)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for (arm_, grp), g in tc.groupby(["arm", "group"]):
            axes[0].plot(g["iter"], g["loss"], lw=0.8, label=f"{arm_.split(':', 1)[1]}/{grp}")
            axes[1].plot(g["iter"], g["drift_from_init"], lw=0.8)
        axes[0].set_xlabel("iteration"); axes[0].set_ylabel("MSE loss (sum / B)"); axes[0].set_yscale("log")
        axes[1].set_xlabel("iteration"); axes[1].set_ylabel("mean |token - init|")
        axes[0].legend(fontsize=5, ncol=2)
        plt.tight_layout(); plt.savefig(RESULTS / "c4_time_token_curves.png", dpi=120); plt.close(fig)
log("plots:", sorted(p.name for p in RESULTS.glob("*.png")))

# %% [markdown]
# ## 8. Run summary and the C4 gate (owner: M3; statistics: M1)

# %%
GATE_METHODS = ["ldce", "time"]
zr = zoo_report.set_index("model")
tw_ok = [t for t in TWINS if t in zr.index and zr.loc[t, "acc_clean"] >= 0.85]
agree_ok = [TWIN_AGREE.get(f"{a}~{b}", TWIN_AGREE.get(f"{b}~{a}", 0.0)) for a, b in itertools.combinations(tw_ok, 2)]
gate_i = {"twins_acc_ge_0.85": tw_ok, "acc_clean": {t: round(float(zr.loc[t, "acc_clean"]), 4) for t in TWINS if t in zr.index},
          "min_pairwise_agreement": round(float(min(agree_ok)), 4) if agree_ok else None,
          "planted_marker_paste_flip": round(float(zr.loc["planted_marker", "paste_flip_to_class1"]), 4) if "planted_marker" in zr.index else None,
          "planted_attr_r1.0_gap": round(float(zr.loc["planted_attr_r1.0", "attr_gap"]), 4) if "planted_attr_r1.0" in zr.index else None}
gate_i["passes"] = bool(len(tw_ok) >= 4 and agree_ok and min(agree_ok) >= 0.93
                        and (gate_i["planted_marker_paste_flip"] or 0) >= 0.5 and (gate_i["planted_attr_r1.0_gap"] or 0) >= 0.15)

NEED = ["planted_attr_r1.0", CTRL, "planted_marker"]
gate_ii = {}
for m, k_min in [("ldce", 4), ("time", 3)]:
    tw_ = [arm_of(t) for t in TW.get(m, [])]
    have = {a: f"{m}:{a}" in GUIDED for a in NEED}
    gate_ii[m] = {"twins_with_cfs": tw_, **have, "passes": bool(len(tw_) >= k_min and all(have.values()))}
gate_ii["passes"] = bool(all(gate_ii[m]["passes"] for m in GATE_METHODS))

gate_iii = {}
for m in GATE_METHODS:
    plc = sens[(sens.method == m) & (sens.distance == PRIMARY) & sens.family.str.startswith("PLACEBO_")] if len(sens) else pd.DataFrame()
    gate_iii[m] = {"placebo_S_primary": {r.family: f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in plc.itertuples()},
                   "passes": bool(len(plc) >= 3 and plc.S.between(0.8, 1.25).all())}
rep_ = repro[repro.what.str.startswith("ldce:rep")].iloc[0] if len(repro) and repro.what.str.startswith("ldce:rep").any() else None
gate_iii["ldce_rep"] = {k: (None if rep_ is None else round(float(rep_[k]), 6))
                        for k in ["mean_abs_delta_diff", "ref_twin_clf_l1", "ratio", "frac_identical_px"]}
gate_iii["ldce_rep"]["passes"] = bool(rep_ is not None and rep_.ratio <= 0.10)
gate_iii["passes"] = bool(all(gate_iii[m]["passes"] for m in GATE_METHODS) and gate_iii["ldce_rep"]["passes"])

gate_iv = {}
for m in GATE_METHODS:
    fams_ = [arm_of(x) for x in FAMS.get(m, []) if kind_of(x) == "guided"]
    fr = sens[(sens.method == m) & sens.distance.isin([PRIMARY, "clf_attr"]) & sens.family.isin(fams_)] if len(sens) else pd.DataFrame()
    cr = ctrl_norm[(ctrl_norm.method == m) & (ctrl_norm.distance == PRIMARY)] if len(ctrl_norm) else pd.DataFrame()
    gate_iv[m] = {"S": {f"{r.family} [{r.distance}]": f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] p_holm={r.p_holm:.4g}" for r in fr.itertuples()},
                  "R": {r.family: f"{r.R:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] p_holm={r.p_holm:.4g}" for r in cr.itertuples()},
                  "passes": bool(len(fr) > 0 and np.isfinite(fr[["S", "ci_lo", "ci_hi"]].values).all()
                                 and len(cr) > 0 and np.isfinite(cr[["R", "ci_lo", "ci_hi"]].values).all())}
gate_iv["passes"] = bool(all(gate_iv[m]["passes"] for m in GATE_METHODS))

C4_GATE = {"i_zoo": gate_i, "ii_cfs": gate_ii, "iii_placebo_rep": gate_iii, "iv_S_and_R_with_CIs": gate_iv}
C4_GATE["passes"] = bool(all(C4_GATE[k]["passes"] for k in ["i_zoo", "ii_cfs", "iii_placebo_rep", "iv_S_and_R_with_CIs"]))

_rd = lambda recs: [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in recs]
key = {
    "chunk": "C4", "run_mode": cfg.run_mode, "data_source": cfg.data_source, "machine": MACHINE, "metrics_only": METRICS_ONLY,
    "total_runtime_min": round((time.time() - T_START) / 60, 2), "n_eval": len(EVAL_IDS), "n_ldce": N_LDCE, "n_time": N_TIME,
    "ldce_ddim_steps": LDCE_STEPS, "pilot": PILOT, "token_init": TOKEN_INIT, "sd_scheduler_config": SD_SCHED,
    "time_scheduler_config": TIME_SCHED_CONFIG, "ldce_fp32_fallback": LDCE_FB, "zoo_source": ZOO_SOURCE,
    "tasks": {t.name: {"status": t.status, "n": t.n, "seconds": t.seconds, "device": t.device, **({"note": t.note[:200]} if t.note else {})} for t in TASKS},
    "arms_run": sorted(CF), "arms_skipped": [t.name for t in TASKS if t.status in ("skipped", "failed")],
    "c4_gate": C4_GATE,
    "validity": {k: _rate(k, "validity") for k in GUIDED},
    "time_level_used_mean": {k: _rate(k, "level_used") for k in GUIDED if meth(k) == "time"},
    "renderability": RENDER,
    "ldce_shipped": _rd(shipped_df.to_dict("records")) if len(shipped_df) else [],
    "S_primary": {f"{r.method}:{r.family}": f"{r.S:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in
                  (sens[sens.distance == PRIMARY].itertuples() if len(sens) else [])},
    "R_primary": {f"{r.method}:{r.family}": f"{r.R:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in
                  (ctrl_norm[ctrl_norm.distance == PRIMARY].itertuples() if len(ctrl_norm) else [])},
    "R_c3_point_estimates": C3_R,
    "h1_primary": _rd(h1[h1.primary].to_dict("records")) if len(h1) else [],
    "h1_all_primary_distance": _rd(h1[h1.distance == PRIMARY].to_dict("records")) if len(h1) else [],
    "h1_effects": _rd(tests[(tests.family == "H1_effect") & tests.primary].to_dict("records")) if len(tests) else [],
    "h2_primary": _rd(tests[(tests.family == "H2") & tests.primary].to_dict("records")) if len(tests) else [],
    "reproducibility": _rd(repro.to_dict("records")) if len(repro) else [],
    "twin_agreement": TWIN_AGREE,
    "oracle": ORACLE_NAME, "oracle_auc": {a: round(float(o_auc[ATTR_IDX[a]]), 4) for a in ["Smiling", cfg.shortcut_attr, "Male"]},
    "cf_time": CF_TIME, "timings_s": {t["section"]: t["seconds"] for t in TIMINGS},
    "note": "smoke: meaningless numbers" if cfg.run_mode in ("smoke", "gpusmoke") else "C4: LDCE (miniSD, consensus guidance) + TIME-mini on a 256 px CelebA-HQ zoo",
}
(RESULTS / "run_summary.json").write_text(json.dumps(key, indent=1, default=str))
print(json.dumps({"c4_gate": C4_GATE, "pilot": PILOT, "total_runtime_min": key["total_runtime_min"]}, indent=1, default=str))
print("C4 GATE:", "PASS" if C4_GATE["passes"] else "FAIL", {k: C4_GATE[k]["passes"] for k in C4_GATE if k != "passes"})
print("outputs:", sorted(p.name for p in RESULTS.iterdir()))
