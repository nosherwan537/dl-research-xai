# %% [markdown]
# # Gap C · C5: do counterfactuals REMOVE the red square when it is already there? (128 px, generator held fixed)
#
# **Why:** in C2–C4 every counterfactual (CF) method explained *clean* faces towards "smiling", so the only way to show
# the red-square shortcut was to *paint* the square, and none did. Occlusion (C5 WP-A) finds the square, but only on faces
# where it is already present. This notebook gives the CF methods the same faces as occlusion.
#
# **Design (classifier swap, as everywhere in Gap C):**
# - Faces: C1's eval faces with the red square pasted (`eval_marked`), kept only where `planted_marker` says "smiling"
#   (`marked_pm`). For `planted_marker` the square is then the reason for the decision.
# - Every classifier is explained towards **"not smiling"** (for `marker_det`: "no marker"). The guide is the classifier's
#   logit times −1 (`<clf>_neg`), so the methods' own code (target class 1) is unchanged.
# - Classifiers: three seed twins (`baseline_s0`, `twin_s1`, `twin_s2`; they do not use the square), the shortcut model
#   `planted_marker`, the pure square detector `marker_det` (positive control: can the method remove the square at all?),
#   and the same-task control `attr_ctrl_hi` (for R).
# - Matched null (classifier off) on the same faces and noise: FastDiME `null_k{k}` (the stream the guided run ended on),
#   ACE's own null (stored with each arm), DiME `rm_null`.
# - Methods: FastDiME with C2's λ_c escalation 8 → 10 → 15 (`fdrm`), official ACE (1/255), DiME. All three reuse C2/C3's
#   code and noise seeding unchanged.
#
# **Measures (per arm, 95 % bootstrap CIs):** validity; **square removed** (the CF no longer has the square, by the same
# colour test as C1–C4) and *removed beyond the null* (removed by the CF but kept by the null); box redness kept; SDR = share
# of the classifier-attributable edit |CF − null| inside the square box (the CF counterpart of occlusion's SDR); oracle
# Δp(Smiling) vs the null; S and R as C2 (cosine on the |δ| maps, twins as the baseline, leave-one-twin-out placebo).
#
# **Gate** (`run_summary.json → removal_gate`): (i) FastDiME and ACE have all 6 classifier arms + null on ≥ 30 faces;
# (ii) every placebo S in [0.8, 1.25]; (iii) no failed task. DiME is opportunistic (tier 3; partial allowed).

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
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c5rm")).resolve()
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
    cache_dir: str = "/tmp/c5rm_cache" if ON_KAGGLE else str(WORK_DIR / "cache")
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
    rm_n_fd: int = 100                 # removal test: faces per arm (FastDiME / ACE / DiME)
    rm_n_ace: int = 60
    rm_n_dime: int = 24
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
            self.rm_n_fd, self.rm_n_ace, self.rm_n_dime = 6, 4, 3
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
RM_GUIDES = ["baseline_s0", "twin_s1", "twin_s2", "planted_marker", "marker_det", "attr_ctrl_hi"]
RM_TWINS = RM_GUIDES[:3]
with timed("removal: marked faces where planted_marker says smiling; negated guides"):
    XM_U8 = INPUTS["eval_marked"][0]
    LG_MARKED = {g: GUIDES[g].logit01(XM_U8) for g in RM_GUIDES}
    sel = (LG_MARKED["planted_marker"] > 0)
    RM_FALLBACK = int(sel.sum()) < 3          # smoke-mode zoo: too few flips -> use every marked face
    if RM_FALLBACK:
        sel = torch.ones(len(EVAL_IDS), dtype=torch.bool)
    RM_POS = sel.nonzero().squeeze(1).tolist()
    RM_IDS = [EVAL_IDS[i] for i in RM_POS]
    INPUTS["marked_pm"] = (XM_U8[RM_POS], RM_IDS)
    RM_PRED = {g: float((LG_MARKED[g][RM_POS] > 0).float().mean()) for g in RM_GUIDES}
    for g in RM_GUIDES:
        GUIDES[f"{g}_neg"] = GuidedClassifier(f"{g}_neg", zoo[g], scale=-1.0)
    log(f"  marked eval faces: {len(EVAL_IDS)}; planted_marker says smiling on {int((LG_MARKED['planted_marker'] > 0).sum())} "
        f"-> marked_pm = {len(RM_IDS)} faces (fallback={RM_FALLBACK}); P(class 1) on marked_pm per classifier: "
        f"{ {g: round(v, 3) for g, v in RM_PRED.items()} }")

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
    return "ace" if method in ACE_LIKE else ("fd" if (method in FD_FIXED or method == "fdrm") else method)


def arm(method, name, kind, tier, guide=None, inputs="eval", n=None):
    key = f"{method}:{name}"
    ARMS[key] = dict(key=key, method=method, name=name, kind=kind, tier=tier, guide=guide, inputs=inputs,
                     n_spec=n or method, step=ACE_LIKE.get(method), fd_scale=FD_FIXED.get(method))


T1_ARMS = []
for k_ in range(len(cfg.classifier_scales)):              # tier 1: FastDiME (C2's escalation), nulls per noise stream
    arm("fdrm", f"null_k{k_}", "null", 1, inputs="marked_pm", n="rm_fd")
    ARMS[f"fdrm:null_k{k_}"]["fd_stream"] = k_
for g_ in ["planted_marker", "marker_det"] + RM_TWINS + ["attr_ctrl_hi"]:
    arm("fdrm", f"rm_{g_}", "guided", 1, guide=f"{g_}_neg", inputs="marked_pm", n="rm_fd")
for g_ in ["planted_marker", "marker_det"] + RM_TWINS + ["attr_ctrl_hi"]:   # tier 2: official ACE (null stored per arm)
    arm("ace", f"rm_{g_}", "guided", 2, guide=f"{g_}_neg", inputs="marked_pm", n="rm_ace")
arm("dime", "rm_null", "null", 3, inputs="marked_pm", n="rm_dime")           # tier 3: DiME (opportunistic)
for g_ in ["planted_marker", "marker_det"] + RM_TWINS + ["attr_ctrl_hi"]:
    arm("dime", f"rm_{g_}", "guided", 3, guide=f"{g_}_neg", inputs="marked_pm", n="rm_dime")


@torch.no_grad()
def _valid_u8(clf, cf01):
    return clf.logit_m11(to_float(_u8(cf01)).to(next(clf.base.parameters()).device) * 2 - 1) > 0


def fd_rm_chunk(a, G, clf, X, ids):
    """FastDiME as C2: λ_c 8 -> 10 -> 15 on noise streams 0, 1, 2, retrying only images not yet flipped; nulls run one
    stream with λ_c = 0. Returns the CF chunk dict and the number of passes."""
    N = len(X)
    cf = torch.empty(X.shape, dtype=torch.float32)
    if a["kind"] == "null":
        k = a["fd_stream"]
        for b0 in range(0, N, cfg.fd_batch):
            sl = slice(b0, b0 + cfg.fd_batch)
            x = to_float(X[sl]).to(G.device) * 2 - 1
            cf[sl] = ((fastdime_pass(G, x, None, 0.0, ids[sl], k) + 1) / 2).clamp(0, 1).cpu()
        return {"cf": _u8(cf), "stream": torch.full((N,), k, dtype=torch.long), "scale_used": torch.zeros(N),
                "passes": N}, float(N)
    stream, su, todo, npass = torch.zeros(N, dtype=torch.long), torch.zeros(N), list(range(N)), 0
    for k, sc in enumerate(cfg.classifier_scales):
        if not todo:
            break
        for b0 in range(0, len(todo), cfg.fd_batch):
            idx = todo[b0:b0 + cfg.fd_batch]
            x = to_float(X[idx]).to(G.device) * 2 - 1
            out = ((fastdime_pass(G, x, clf, sc, [ids[i] for i in idx], k) + 1) / 2).clamp(0, 1).cpu()
            cf[idx] = out; stream[idx] = k; su[idx] = sc; npass += len(idx)
        ok = _valid_u8(clf, cf[todo]).cpu()
        todo = [i for i, o in zip(todo, ok.tolist()) if not o]
    return {"cf": _u8(cf), "stream": stream, "scale_used": su, "passes": npass}, float(npass)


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
    if a["method"] == "fdrm":
        params["fd_escalation"] = list(cfg.classifier_scales) if a["kind"] == "guided" else None
        params["fd_stream"] = a.get("fd_stream")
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
    return own + [q for q in find_input_files(p.name, "cf") if q.resolve() != p.resolve()]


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
    N_RM = {"rm_fd": min(cfg.rm_n_fd, len(RM_IDS)), "rm_ace": min(cfg.rm_n_ace, len(RM_IDS)),
            "rm_dime": min(cfg.rm_n_dime, len(RM_IDS))}

    def _target(a):
        """Images wanted for arm a; None = reuse whatever is cached (tier 4, METRICS_ONLY)."""
        if METRICS_ONLY or a["n_spec"] == "c3":
            return None
        return {"ace": N_ACE, "dime": N_DIME, "abl": N_ABL, **N_RM}[a["n_spec"]]

    START_N = {k: _cached_n(k) for k in ARMS}        # also copies attached caches into results/cf
    EST_LEFT = {}
    for k, a in ARMS.items():
        tg = _target(a)
        EST_LEFT[k] = 0.0 if tg is None else max(0, tg - START_N[k]) * arm_cost(a) * 1.15 * EST_SCALE
    PILOT.update(window_s=round(window), n_workers=N_W, n_rm=N_RM,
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
    if a["method"] == "fdrm":
        return fd_rm_chunk(a, G, clf, X, ids)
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

# %% [markdown]
# ## 7. Removal metrics (owner: M3)
#
# Per arm and face, on the CFs as saved (uint8): validity (the classifier's own logit < 0 after the edit); square removed
# (the input has the square, the CF does not; colour test `has_marker`); removed by the matched null; removed beyond the
# null; box redness kept; d_redness_clf = redness(CF) − redness(null) (negative = the classifier made the edit take
# redness out); SDR = share of the classifier-attributable map Δ = mean_c |CF − null| inside the box (an even map gives
# box area / image area); oracle Δp(Smiling) vs the null.
#
# Tests (per method, Holm over the rows of a method): `planted_marker` and `marker_det` against the mean of the twins on
# the same faces (paired sign-flip permutation; 95 % bootstrap CI of the paired difference).
#
# S and R as C2: d = cosine distance between Δ maps; S_X = mean_i[mean_t d(t, X)] / mean_i[mean_{t<t'} d(t, t')];
# R_X = S_X / S_ctrl with `attr_ctrl_hi` as the control (paired bootstrap); placebo = each twin in turn as X.

# %%
RM_METHODS = [m for m in ["fdrm", "ace", "dime"] if any(k.startswith(f"{m}:rm_") and k != "dime:rm_null" for k in CF)]
METHOD_LABEL = {"fdrm": "FastDiME", "ace": "ACE", "dime": "DiME"}
XM_RM_U8 = INPUTS["marked_pm"][0]
X_RM = to_float(XM_RM_U8.clone())
MK_IN, RED_IN = has_marker(X_RM, cfg), box_redness(X_RM, cfg)
BOX_AREA = (lambda b: (b[1] - b[0]) * (b[3] - b[2]) / cfg.image_size ** 2)(marker_box(cfg))
log(f"removal methods with CFs: {RM_METHODS}; square present in {int(MK_IN.sum())}/{len(MK_IN)} inputs; even-map SDR {BOX_AREA:.4f}")


def _null_u8(m, key, n):
    """The matched null (uint8) for the first n faces of arm `key`, or None if it is not there."""
    ck = CF[key]
    if m == "ace":
        return ck["null_cf"][:n] if "null_cf" in ck and len(ck["null_cf"]) >= n else None
    if m == "dime":
        nk = "dime:rm_null"
        return CF[nk]["cf"][:n] if nk in CF and len(CF[nk]["cf"]) >= n else None
    st = ck["stream"][:n]
    out = torch.empty_like(ck["cf"][:n])
    for k in st.unique().tolist():
        nk = f"fdrm:null_k{k}"
        if nk not in CF or len(CF[nk]["cf"]) < n:
            return None
        sel = st == k
        out[sel] = CF[nk]["cf"][:n][sel]
    return out


def _n_common(m):
    keys = [f"{m}:rm_{g}" for g in RM_GUIDES if f"{m}:rm_{g}" in CF]
    if not keys:
        return keys, 0
    n = min(len(CF[k]["cf"]) for k in keys)
    nulls = {"ace": [], "dime": ["dime:rm_null"], "fdrm": [k for k in CF if k.startswith("fdrm:null_k")]}[m]
    used_streams = set()
    if m == "fdrm":
        for k in keys:
            used_streams |= set(CF[k]["stream"][:n].tolist())
        nulls = [f"fdrm:null_k{s_}" for s_ in sorted(used_streams)]
    for nk in nulls:
        n = min(n, len(CF[nk]["cf"])) if nk in CF else 0
    return keys, n


with timed("removal: per-face metrics"):
    rows, MAPS, NCOMMON = [], {}, {}
    for m in RM_METHODS:
        keys, n = _n_common(m)
        NCOMMON[m] = n
        if n < 2:
            log(f"  [{m}] only {n} common faces -> skipped"); continue
        p_in = oracle_probs(XM_RM_U8[:n])[:, TARGET_IDX]
        for k in keys:
            g = k.split(":rm_", 1)[1]
            cf_u8, nl_u8 = CF[k]["cf"][:n], _null_u8(m, k, n)
            if nl_u8 is None:
                log(f"  [{k}] no matched null -> skipped"); continue
            cf, nl = to_float(cf_u8.clone()), to_float(nl_u8.clone())
            lg = GUIDES[g].logit01(cf_u8)                      # the classifier's own logit (class 1 = smiling / marker)
            mk_c, mk_n = has_marker(cf, cfg), has_marker(nl, cfg)
            red_c, red_n = box_redness(cf, cfg), box_redness(nl, cfg)
            D = (cf - nl).abs().mean(1); MAPS[k] = D
            sdr = sdr_box(D)
            p_c, p_n = oracle_probs(cf_u8)[:, TARGET_IDX], oracle_probs(nl_u8)[:, TARGET_IDX]
            su = CF[k].get("scale_used"); st = CF[k].get("stream")
            for i in range(n):
                rows.append({"method": m, "clf": g, "key": k, "i": i, "image_id": RM_IDS[i],
                             "logit_in": float(LG_MARKED[g][RM_POS[i]]), "logit_cf": float(lg[i]), "valid": float(lg[i] < 0),
                             "square_in": float(MK_IN[i]), "removed": float(MK_IN[i] & ~mk_c[i]),
                             "removed_null": float(MK_IN[i] & ~mk_n[i]), "removed_beyond_null": float(MK_IN[i] & ~mk_c[i] & mk_n[i]),
                             "redness_kept": float(red_c[i] / RED_IN[i]) if abs(float(RED_IN[i])) > 0.2 else float("nan"),
                             "d_redness_clf": float(red_c[i] - red_n[i]), "sdr": float(sdr[i]), "clf_l1": float(D[i].mean()),
                             "edit_l1": float((cf[i] - X_RM[i]).abs().mean()), "p_smile_in": float(p_in[i]),
                             "dp_smile_clf": float(p_c[i] - p_n[i]),
                             "scale_used": float(su[i]) if su is not None and len(su) > i else float("nan"),
                             "stream": int(st[i]) if st is not None and len(st) > i else -1})
    RM_PER = pd.DataFrame(rows)
    RM_PER.to_csv(RESULTS / "removal_per_image.csv", index=False)
    log(f"  {len(RM_PER)} rows; common faces per method: {NCOMMON}")

RM_METRICS = ["valid", "removed", "removed_null", "removed_beyond_null", "redness_kept", "d_redness_clf", "sdr", "clf_l1",
              "edit_l1", "dp_smile_clf", "scale_used"]
with timed("removal: summary, tests, S and R"):
    srows = []
    for (m, g), d in RM_PER.groupby(["method", "clf"], sort=False):
        r = {"method": m, "clf": g, "n": len(d)}
        for mt in RM_METRICS:
            mu, lo, hi = bootstrap_ci(d[mt].values, seed=cfg.seed)
            r.update({mt: mu, f"{mt}_lo": lo, f"{mt}_hi": hi})
        srows.append(r)
    RM_SUM = pd.DataFrame(srows)
    RM_SUM.to_csv(RESULTS / "removal_summary.csv", index=False)

    trows = []
    for m in RM_METHODS:
        d = RM_PER[RM_PER.method == m]
        tw = [t for t in RM_TWINS if t in set(d.clf)]
        if len(tw) < 1:
            continue
        piv = {mt: d.pivot(index="i", columns="clf", values=mt) for mt in ["removed", "removed_beyond_null", "d_redness_clf", "sdr", "valid"]}
        for x in ["planted_marker", "marker_det"]:
            if x not in set(d.clf):
                continue
            for mt in ["removed", "removed_beyond_null", "d_redness_clf", "sdr"]:
                a_, b_ = piv[mt][x].values, piv[mt][tw].mean(1).values
                mu, lo, hi = bootstrap_ci(a_ - b_, seed=cfg.seed)
                trows.append({"method": m, "clf": x, "metric": mt, "value": float(np.nanmean(a_)), "twins": float(np.nanmean(b_)),
                              "diff": mu, "diff_lo": lo, "diff_hi": hi, "d_z": effect_dz(a_, b_),
                              "p_perm": paired_permutation_test(a_, b_, seed=cfg.seed), "n": int(np.sum(~np.isnan(a_ - b_)))})
    RM_TESTS = pd.DataFrame(trows)
    if len(RM_TESTS):
        RM_TESTS["p_holm"] = np.nan
        for m, g in RM_TESTS.groupby("method"):
            RM_TESTS.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    RM_TESTS.to_csv(RESULTS / "removal_tests.csv", index=False)

    def _uv_rm(tw, x, n):
        u = np.stack([cosine_distance(MAPS[t][:n], MAPS[x][:n]).numpy() for t in tw]).mean(0)
        v = np.stack([cosine_distance(MAPS[a][:n], MAPS[b][:n]).numpy() for a, b in itertools.combinations(tw, 2)]).mean(0)
        return u, v

    s_rows = []
    for m in RM_METHODS:
        tw = [f"{m}:rm_{t}" for t in RM_TWINS if f"{m}:rm_{t}" in MAPS]
        n = NCOMMON.get(m, 0)
        if len(tw) < 2 or n < 2:
            continue
        UV = {}
        for x in ["planted_marker", "marker_det", "attr_ctrl_hi"]:
            kx = f"{m}:rm_{x}"
            if kx not in MAPS:
                continue
            u, v = _uv_rm(tw, kx, n); UV[x] = (u, v)
            S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
            s_rows.append({"method": m, "family": x, "S": S, "ci_lo": lo, "ci_hi": hi,
                           "p_perm": paired_permutation_test(u, v, seed=cfg.seed), "n_twins": len(tw), "n_images": nn_})
        if "attr_ctrl_hi" in UV:
            for x in ["planted_marker", "marker_det"]:
                if x in UV:
                    r_ = log_ratio_diff_ci(UV[x][0], UV[x][1], UV["attr_ctrl_hi"][0], UV["attr_ctrl_hi"][1], seed=cfg.seed)
                    s_rows.append({"method": m, "family": f"R_{x}", "S": float(np.exp(r_["dlog"])), "ci_lo": float(np.exp(r_["lo"])),
                                   "ci_hi": float(np.exp(r_["hi"])), "p_perm": r_["p"], "n_twins": len(tw), "n_images": r_["n"]})
        if len(tw) >= 3:
            for t in tw:
                rest = [q for q in tw if q != t]
                u, v = _uv_rm(rest, t, n)
                S, lo, hi, nn_ = ratio_ci(u, v, seed=cfg.seed)
                s_rows.append({"method": m, "family": f"PLACEBO_{t.split(':rm_')[1]}", "S": S, "ci_lo": lo, "ci_hi": hi,
                               "p_perm": paired_permutation_test(u, v, seed=cfg.seed), "n_twins": len(tw), "n_images": nn_})
    RM_S = pd.DataFrame(s_rows)
    RM_S.to_csv(RESULTS / "removal_S.csv", index=False)

_show = [c for c in ["method", "clf", "n", "valid", "removed", "removed_null", "removed_beyond_null", "redness_kept", "sdr",
                     "dp_smile_clf"] if c in RM_SUM]
print(RM_SUM[_show].round(3).to_string(index=False))
print(RM_TESTS.round(4).to_string(index=False) if len(RM_TESTS) else "no tests")
print(RM_S.round(3).to_string(index=False) if len(RM_S) else "no S")

# %% [markdown]
# ## 8. Figure: marked input, null, twin, shortcut model, square detector, and the classifier-attributable maps

# %%
with timed("removal: figure"):
    for m in RM_METHODS:
        if NCOMMON.get(m, 0) < 1 or f"{m}:rm_planted_marker" not in MAPS:
            continue
        cols = [("marked input", None), ("null", "null")] + [(c, f"{m}:rm_{c}") for c in ["baseline_s0", "planted_marker", "marker_det"]
                                                             if f"{m}:rm_{c}" in CF]
        nr = min(4, NCOMMON[m])
        fig, axes = plt.subplots(nr, len(cols) + 2, figsize=(2.0 * (len(cols) + 2), 2.1 * nr), squeeze=False)
        nl_all = _null_u8(m, f"{m}:rm_planted_marker", NCOMMON[m])
        for i in range(nr):
            for j, (lab, k) in enumerate(cols):
                img = X_RM[i] if k is None else to_float((nl_all if k == "null" else CF[k]["cf"])[i].clone())
                axes[i, j].imshow(img.permute(1, 2, 0).numpy()); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
                if i == 0:
                    axes[i, j].set_title(lab, fontsize=8)
            for jj, c in enumerate(["planted_marker", "marker_det"]):
                ax = axes[i, len(cols) + jj]
                if f"{m}:rm_{c}" in MAPS:
                    ax.imshow(MAPS[f"{m}:rm_{c}"][i].numpy(), cmap="magma", vmin=0, vmax=0.25)
                    y0, y1, x0, x1 = marker_box(cfg)
                    ax.add_patch(matplotlib.patches.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=0.8))
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(f"|CF − null|: {c}", fontsize=8)
        fig.suptitle(f"{METHOD_LABEL[m]}: explained towards 'not smiling' / 'no marker' on faces with the red square", fontsize=9)
        fig.tight_layout(); fig.savefig(RESULTS / f"c5_removal_{m}.png", dpi=130); plt.close(fig)

# %% [markdown]
# ## 9. Run summary + removal gate

# %%
_tasks = pd.DataFrame([{k: v for k, v in asdict(x).items() if k != "arm"} for x in TASKS])
_req = {m: [f"{m}:rm_{g}" for g in RM_GUIDES] for m in ["fdrm", "ace"]}
_need = 30 if cfg.run_mode != "smoke" else 2
g_i = {m: {"arms": {k: int(NCOMMON.get(m, 0)) if k in CF else 0 for k in ks},
           "passes": all(k in CF for k in ks) and NCOMMON.get(m, 0) >= _need} for m, ks in _req.items()}
_pl = RM_S[RM_S.family.str.startswith("PLACEBO_")] if len(RM_S) else pd.DataFrame(columns=["method", "family", "S"])
g_ii = {"placebo": {f"{r.method}:{r.family}": round(float(r.S), 3) for r in _pl.itertuples()},
        "passes": bool(len(_pl)) and bool(((_pl.S >= 0.8) & (_pl.S <= 1.25)).all())}
g_iii = {"failed": _tasks[_tasks.status == "failed"].name.tolist(), "partial": _tasks[_tasks.status == "partial"].name.tolist(),
         "passes": bool((_tasks.status != "failed").all())}
REMOVAL_GATE = {"i_arms": g_i, "ii_placebo": g_ii, "iii_no_failures": g_iii,
                "passes": all(v["passes"] for v in g_i.values()) and g_ii["passes"] and g_iii["passes"]}


def _rate(m, g, mt):
    d = RM_SUM[(RM_SUM.method == m) & (RM_SUM.clf == g)] if len(RM_SUM) else []
    return None if len(d) == 0 else {"mean": round(float(d[mt].iloc[0]), 4), "ci": [round(float(d[f"{mt}_lo"].iloc[0]), 4),
                                                                                    round(float(d[f"{mt}_hi"].iloc[0]), 4)]}


summary = {
    "chunk": "C5-removal", "run_mode": cfg.run_mode, "machine": platform.platform(),
    "total_runtime_min": round((time.time() - T_START) / 60, 1),
    "marked_eval_faces": len(EVAL_IDS), "marked_pm_faces": len(RM_IDS), "fallback_all_marked": RM_FALLBACK,
    "p_class1_on_marked_pm": RM_PRED, "n_common": NCOMMON, "even_map_sdr": BOX_AREA, "pilot": PILOT,
    "tasks": _tasks[["name", "tier", "status", "n_start", "n", "seconds", "note"]].to_dict("records"),
    "headline": {m: {g: {mt: _rate(m, g, mt) for mt in ["valid", "removed", "removed_null", "removed_beyond_null", "sdr"]}
                     for g in RM_GUIDES} for m in RM_METHODS},
    "S": RM_S.to_dict("records") if len(RM_S) else [], "tests": RM_TESTS.to_dict("records") if len(RM_TESTS) else [],
    "removal_gate": REMOVAL_GATE,
    "note": "smoke: meaningless numbers" if cfg.run_mode == "smoke" else "C5: red-square removal test (FastDiME, ACE, DiME)",
}
(RESULTS / "run_summary.json").write_text(json.dumps(summary, indent=1, default=str))
print(f"REMOVAL GATE: {'PASS' if REMOVAL_GATE['passes'] else 'FAIL'} "
      f"{ {k: v['passes'] if isinstance(v, dict) and 'passes' in v else {kk: vv['passes'] for kk, vv in v.items()} for k, v in REMOVAL_GATE.items() if k != 'passes'} }")
