# %% [markdown]
# # Gap C · C5 WP-B: how strong or how visible must the cheat be before a counterfactual shows it? (128 px, generator fixed)
#
# **Why (C5 plan, `research/milestones/c5/DESIGN.md` §2 WP-B, items 2–4):** C1–C4 tested the red-square shortcut at one
# setting only (ρ = 0.99, 8 × 8 px, pure red), and no method ever painted the square. This notebook varies the cheat and
# asks whether FastDiME and ACE (the two cheapest methods) start to show it.
#
# **New classifiers** (C0's `planted_rho0.99` recipe exactly: same 50 000 training faces, model seed 0, marker-flag seed 7,
# 5 epochs; only the marker changes):
#
# | Classifier | ρ = P(marker \| label) | Marker size | Colour |
# |---|---|---|---|
# | `pm_rho0.5` | 0.5 (marker carries no signal) | 8 px | red |
# | `pm_rho0.9` | 0.9 | 8 px | red |
# | `planted_marker` (C0/C2, reused) | 0.99 | 8 px | red |
# | `pm_size4`, `pm_size16` | 0.99 | 4 px, 16 px | red |
# | `pm_green`, `pm_skin` | 0.99 | 8 px | green (0, 1, 0), skin tone (0.85, 0.64, 0.50) |
#
# The marker sits at the same place as C0's: box (m, 2m) × (m, 2m) for size m.
#
# **Counterfactuals.** FastDiME exactly as C2 (λ_c escalation 8 → 10 → 15, noise stream = escalation step; first 250 eval
# images) and ACE exactly as C3 (official settings; first 60 images). The twins, the control `attr_ctrl_hi`, the nulls and
# the ρ = 0.99 `planted_marker` arm are **reused** from the frozen C2 (`gapc-c2-run1`) and C3 (`gapc-c3-run1`) outputs, so
# only the six new arms per method are generated. Because the reused CFs were made on a Kaggle T4 and the new ones may be
# made on another GPU, a **re-run check** regenerates `planted_marker` (FastDiME, 20 images) and `baseline_s0` (ACE, 10
# images) here and measures their distance to the reused ones in units of the twin noise floor (C4's 10 % rule).
#
# **Per variant and method:** S (twins, `clf_cosine` on δ = CF − matched null, as C2/C3), R = S_X / S_ctrl, validity,
# SDR of δ in the variant's own marker box, "marker created" (vs the matched null), the colour shift in the box towards the
# variant's colour (vs the twins), and Grad-CAM's SDR on marked faces for the same classifier (WP-B.1, here for the new zoo).
#
# **WP-B gate** (`run_summary.json → wpb_gate`):
# - (i) zoo: every new classifier exists; the ρ = 0.99 variants flip ≥ 50 % of eval faces to "smiling" when their marker is
#   pasted (they really use the cheat), and `pm_rho0.5` flips < 20 % (it does not);
# - (ii) coverage: FastDiME has all 6 new arms on 250 images and ACE on 60;
# - (iii) placebo: every leave-one-twin-out S (primary distance) in [0.8, 1.25] for both methods;
# - (iv) re-run: the regenerated arms sit within 10 % of the twin floor of the reused ones (else S is reported with that
#   caveat, as C4's LDCE).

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
# TRAIN_ONLY=1: train the zoo, write accuracy and paste-flip, then stop (used to tune the accuracy-matched controls).
TRAIN_ONLY = os.environ.get("TRAIN_ONLY", "0") == "1"
# ALL_LOCAL=1 (revision plan M2): reuse nothing. Every classifier is trained here and every CF, the FastDiME nulls and the
# twins included, is generated on this GPU, so no comparison mixes machines.
ALL_LOCAL = os.environ.get("ALL_LOCAL", "0") == "1"
MAIN_SEEDS = tuple(int(v) for v in os.environ.get("MAIN_SEEDS", "1,2").split(",") if v) if ALL_LOCAL else ()
assert RUN_MODE in ("smoke", "kaggle"), RUN_MODE
ON_KAGGLE = Path("/kaggle/input").exists() and Path("/kaggle/working").exists()
WORK_DIR = Path(os.environ.get("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "kaggle_working_c5wpb")).resolve()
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
    cache_dir: str = "/tmp/c5b_cache" if ON_KAGGLE else str(WORK_DIR / "cache")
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
    n_ace_max: int = 60                # WP-B targets: ACE on C3's first 60 images, FastDiME on C2's 250
    n_fd_max: int = 250
    n_dime_max: int = 0
    n_rep_fd: int = 20                 # re-run check: FastDiME planted_marker regenerated here vs C2's
    n_rep_ace: int = 10                # re-run check: ACE baseline_s0 regenerated here vs C3's
    ext_chunk_ace: int = 20            # save every this many images (resume point)
    ext_chunk_dime: int = 10
    # WP-B ablation zoo: name -> (rho, marker size, marker colour[, opts]); C0's planted_rho0.99 recipe otherwise.
    # opts (all optional) override the training recipe for that entry only:
    #   train_seed (default 0), n_train (default c0_n_train), epochs (default c0_epochs), lr (default cfg.lr),
    #   subset_seed (which n_train photos; default train_seed: seed twins must share their photos, so set it to 0 for them),
    #   label_noise (share of training labels flipped, same flips for every train_seed),
    #   twin_group="weak" (use these entries as a second set of twins).
    # A 3-tuple keeps run 1's behaviour exactly: same meta keys, same fingerprint, so run-1 checkpoints still match.
    abl_zoo: dict = field(default_factory=lambda: {
        # --- run 2, group A: accuracy-matched non-cheating controls (rho 0.5, weakened to 78-81% clean acc) ---
        # tuned to 78-81% clean accuracy by the sweep in results/lowacc_tuning_attempts.csv (training-only runs)
        "lowacc_data": (0.5, 8, (1.0, 0.0, 0.0), {"n_train": 2000, "lr": 1.3e-4}),     # 80.2%
        "lowacc_epochs": (0.5, 8, (1.0, 0.0, 0.0), {"epochs": 1, "lr": 1.6e-5}),       # 79.5%
        # --- run 2, group B: seed replicates of the rho 0.5 / 0.9 arms (marker_seed fixed, training seed differs) ---
        "pm_rho0.5_s1": (0.5, 8, (1.0, 0.0, 0.0), {"train_seed": 1}),
        "pm_rho0.5_s2": (0.5, 8, (1.0, 0.0, 0.0), {"train_seed": 2}),
        "pm_rho0.9_s1": (0.9, 8, (1.0, 0.0, 0.0), {"train_seed": 1}),
        "pm_rho0.9_s2": (0.9, 8, (1.0, 0.0, 0.0), {"train_seed": 2}),
        # --- run 1 (done; do not retrain or rerun) ---
        # "pm_rho0.5": (0.5, 8, (1.0, 0.0, 0.0)), "pm_rho0.9": (0.9, 8, (1.0, 0.0, 0.0)),
        # "pm_size4": (0.99, 4, (1.0, 0.0, 0.0)), "pm_size16": (0.99, 16, (1.0, 0.0, 0.0)),
        # "pm_green": (0.99, 8, (0.0, 1.0, 0.0)), "pm_skin": (0.99, 8, (0.85, 0.64, 0.50)),
        })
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
            self.n_eval_max, self.n_ace_max, self.n_dime_max, self.abl_n = 8, 4, 0, 4
            self.n_fd_max, self.n_rep_fd, self.n_rep_ace = 8, 4, 2
            self.abl_zoo = {"pm_rho0.5": (0.5, 4, (1.0, 0.0, 0.0)), "pm_size2": (0.99, 2, (1.0, 0.0, 0.0)),
                            "lowacc_data": (0.5, 4, (1.0, 0.0, 0.0), {"n_train": 256}),
                            "pm_rho0.5_s1": (0.5, 4, (1.0, 0.0, 0.0), {"train_seed": 1}),
                            "pm_green": (0.99, 4, (0.0, 1.0, 0.0))}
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
        for _k in ("n_eval_max", "n_fd_max", "n_ace_max", "n_rep_fd", "n_rep_ace"):   # short pilots / resumed runs
            _v = os.environ.get(_k.upper())
            if _v:
                setattr(self, _k, int(_v))
        _z = os.environ.get("ABL_ZOO_JSON")
        if not _z and os.environ.get("ABL_ZOO_FILE"):
            _z = Path(os.environ["ABL_ZOO_FILE"]).read_text()
        if _z:    # tuning only: replace the ablation zoo from the environment (name -> [rho, size, [r,g,b], opts])
            self.abl_zoo = {k: (v[0], int(v[1]), tuple(v[2]), (v[3] if len(v) > 3 else {})) for k, v in json.loads(_z).items()}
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
        if "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(cfg.decode_procs) as pool:
                parts = list(pool.imap(_decode_chunk, self._jobs(ids)))
        else:       # Windows (local run): no fork; PIL decodes with the GIL released, so threads scale
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(cfg.decode_procs) as ex:
                parts = list(ex.map(_decode_chunk, [(pth, sz, 2) for pth, sz, _ in self._jobs(ids)]))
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


def add_patch(img, mk, where="box", color=None):
    """Placebo patches that separate "the classifier reads the marker" from "the classifier is just unstable".
    where='box': same box as the marker; where='opposite': mirrored to the bottom-right corner."""
    y0, y1, x0, x1 = marker_box(mk)
    if where == "opposite":
        H, W = img.shape[-2], img.shape[-1]
        y0, y1, x0, x1 = H - y1, H - y0, W - x1, W - x0
    col = torch.tensor(mk.marker_color if color is None else color, dtype=img.dtype, device=img.device).view(3, 1, 1)
    out = img.clone()
    out[..., :, y0:y1, x0:x1] = col
    return out


def has_marker(imgs, cfg, tol: float = 0.25):
    y0, y1, x0, x1 = marker_box(cfg)
    col = torch.tensor(cfg.marker_color, device=imgs.device).view(1, 3, 1, 1)
    return (imgs[:, :, y0:y1, x0:x1] - col).abs().mean(dim=(1, 2, 3)) < tol


def box_redness(imgs, cfg):
    y0, y1, x0, x1 = marker_box(cfg)
    b = imgs[:, :, y0:y1, x0:x1]
    return (b[:, 0] - 0.5 * (b[:, 1] + b[:, 2])).flatten(1).mean(1)


def box_coldist(imgs, mk):
    """Mean |pixel - marker colour| in mk's box (0 = the box is exactly the marker colour)."""
    y0, y1, x0, x1 = marker_box(mk)
    col = torch.tensor(mk.marker_color, device=imgs.device, dtype=imgs.dtype).view(1, 3, 1, 1)
    return (imgs[:, :, y0:y1, x0:x1] - col).abs().mean(dim=(1, 2, 3))


@dataclass(frozen=True)
class Marker:
    """Anything with marker_size and marker_color works as the `cfg` argument of the marker functions above."""
    marker_size: int
    marker_color: tuple


def abl_entry(v, default=None):
    """abl_zoo value -> (rho, marker size, marker colour, opts). A 3-tuple gives opts = {} (run-1 behaviour)."""
    if v is None:
        return default if default is not None else (cfg.marker_rho, cfg.marker_size, tuple(cfg.marker_color), {})
    r, sz, c = v[0], v[1], tuple(v[2])
    return r, sz, c, (dict(v[3]) if len(v) > 3 and v[3] else {})


def abl_get(name):
    """Zoo entry for `name`, falling back to the C0 red-8px reference for the non-ablation classifiers."""
    return abl_entry(cfg.abl_zoo.get(name), (cfg.marker_rho, cfg.marker_size, tuple(cfg.marker_color), {}))


BASE_MK = Marker(cfg.marker_size, tuple(cfg.marker_color))
MK = {n: Marker(abl_entry(v)[1], abl_entry(v)[2]) for n, v in cfg.abl_zoo.items()}
ABL = list(cfg.abl_zoo)                       # the new classifiers
MARKER_ARMS = ["planted_marker"] + ABL        # planted_marker = the ρ 0.99, 8 px, red reference (C0/C2)


def mk_of(name):
    return MK.get(name, BASE_MK)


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


def batch_iter(split, Xdev, order, bs, gen, marker_flags, augment, device, labels=None, mk=None):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        xb = to_float(Xdev[idx.to(Xdev.device)].to(device, non_blocking=True))
        if augment:
            flip = (torch.rand(len(idx), generator=gen) < 0.5).to(device)
            xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(-1), xb)
        if marker_flags is not None:
            xb = add_marker(xb, mk or cfg, marker_flags[idx])
        yb = (labels if labels is not None else split.y)[idx].to(device)
        yield xb.contiguous(memory_format=torch.channels_last), yb, split.attr[idx].to(device)


def _device_copy(split, device):
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return split.X.to(device) if split.X.numel() < 0.35 * free else split.X.pin_memory()
    return split.X


@torch.no_grad()
def recalibrate_bn(model, split, Xdev, marker_flags, seed, device, max_batches=50, mk=None):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None
    model.train()
    g = torch.Generator().manual_seed(seed + 10_000)
    order = torch.randperm(len(split), generator=g)[: max_batches * cfg.batch_size]
    for xb, _, _ in batch_iter(split, Xdev, order, cfg.batch_size, g, marker_flags, True, device, mk=mk):
        with torch.autocast(device.type, enabled=cfg.amp):
            model(xb)
    for bn in bns:
        bn.momentum = 0.1
    model.eval()


@torch.no_grad()
def predict_logits(model, X, marker=None, bs=512, device=None, mk=None):
    device = device or next(model.parameters()).device
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = to_float(X[i:i + bs].to(device))
        if marker is True:
            xb = add_marker(xb, mk or cfg)
        elif isinstance(marker, torch.Tensor):
            xb = add_marker(xb, mk or cfg, marker[i:i + bs])
        with torch.autocast(device.type, enabled=cfg.amp):
            out.append(model(xb.contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out)


def train_classifier(name, split, meta, seed, device, marker_flags=None, labels=None, num_outputs=2, mk=None, lr=None):
    fp = _fp(meta)
    model = make_resnet18(num_outputs, seed=seed).to(device).to(memory_format=torch.channels_last)
    epochs = meta["epochs"]
    lr = cfg.lr if lr is None else float(lr)       # None = C0's recipe, byte-identical to run 1
    steps = math.ceil(len(split) / cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp)
    gen = torch.Generator().manual_seed(seed)
    Xdev, tlog, t0 = _device_copy(split, device), [], time.time()
    for ep in range(epochs):
        model.train(); tot, n = 0.0, 0
        for xb, yb, _ in batch_iter(split, Xdev, torch.randperm(len(split), generator=gen), cfg.batch_size, gen,
                                    marker_flags, True, device, labels, mk=mk):
            with torch.autocast(device.type, enabled=cfg.amp):
                loss = F.cross_entropy(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(xb); n += len(xb)
        tlog.append({"epoch": ep + 1, "loss": tot / n, "seconds": round(time.time() - t0, 1)})
        log(f"  [{name}] epoch {ep + 1}/{epochs} loss={tot / n:.4f} ({time.time() - t0:.0f}s, {device})")
    recalibrate_bn(model, split, Xdev, marker_flags, seed, device, mk=mk)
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
LABEL_NOISE_SEED = 77

def _spec(name, df, meta, seed, kind="smile", marker_rho=None, mk=None, lr=None):
    SPECS[name] = {"df": df, "meta": meta, "seed": seed, "kind": kind, "marker_rho": marker_rho, "mk": mk, "lr": lr}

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
# WP-B: C0's planted_rho0.99 recipe; the marker differs, and `opts` may override seed / n_train / epochs / lr.
# With no opts the call is identical to run 1's, so the fingerprint and the run-1 checkpoints still match.
for _n, _v in cfg.abl_zoo.items():
    _r, _sz, _c, _o = abl_entry(_v)
    _seed = int(_o.get("train_seed", 0))
    _ep = int(_o.get("epochs", cfg.c0_epochs))
    _lr = _o.get("lr")
    _df = C0_DF
    if "n_train" in _o and int(_o["n_train"]) < len(C0_DF):    # smaller random subset of C0's training set
        _df = C0_DF.sample(n=int(_o["n_train"]), random_state=1000 + int(_o.get("subset_seed", _seed))).sort_index()
    _extra = {"marker_size": _sz, "marker_color": list(_c), "wpb": 1}
    if _lr is not None:                                        # only added when set -> old fingerprints unchanged
        _extra["lr_override"] = _lr
    if _o.get("label_noise"):
        _extra.update(label_noise=float(_o["label_noise"]), label_noise_seed=LABEL_NOISE_SEED)
    _spec(_n, _df, train_meta(_n, _df.image_id.values, _seed, _ep, rho=_r, marker=True, extra=_extra),
          _seed, kind="marker_planted", marker_rho=_r, mk=MK[_n], lr=_lr)
    SPECS[_n]["label_noise"] = float(_o.get("label_noise") or 0.0)
# M2.4: training-seed replicates of the blond shortcut and of the control (same photos, only the seed differs).
# planted_marker's replicates are ordinary abl_zoo entries (rho 0.99, 8 px, red, train_seed).
ATTR_REPS = []
for _s in MAIN_SEEDS:
    for _b, _r in (("planted_attr_r1.0", 1.0), ("attr_ctrl_hi", 0.5)):
        _n = f"{_b}_s{_s}"
        _spec(_n, HI_DFS[_r], train_meta(_n, HI_DFS[_r].image_id.values, _s, cfg.attr_epochs, rho=_r,
              extra={"shortcut_attr": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed, "c2_nested": 1}), _s)
        ATTR_REPS.append(_n)
_spec("blond_clf", HI_DFS[0.5], train_meta("blond_clf", HI_DFS[0.5].image_id.values, cfg.seed, cfg.blond_epochs,
      extra={"labels": cfg.shortcut_attr, "sample_seed": cfg.hi_sample_seed}), cfg.seed, kind="attr_label")

FOUND = {}
for _n, _sp in SPECS.items():
    _p, _ck = find_checkpoint(_sp["meta"]["name"], _sp["meta"])
    if _ck is not None:
        FOUND[_n] = (_p, _ck)
for _n in ["planted_attr", "attr_ctrl"]:       # C1 models: WP-B does not use them; skip (not retrain) if not attached
    if _n not in FOUND and cfg.run_mode != "smoke" and not ALL_LOCAL:
        SPECS.pop(_n); log(f"  {_n}: checkpoint not attached and not needed by WP-B -> skipped")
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
        if sp.get("label_noise"):
            _hit = torch.rand(len(split), generator=torch.Generator().manual_seed(LABEL_NOISE_SEED)) < sp["label_noise"]
            labels = torch.where(_hit, 1 - split.y, split.y)
    elif sp["kind"] == "marker_det":
        flags = torch.rand(len(split), generator=torch.Generator().manual_seed(cfg.mdet_flag_seed)) < 0.5
        labels = flags.long()
    elif sp["kind"] == "attr_label":
        labels = split.attr[:, SC_IDX].clone()
    ZOO_SOURCE[name] = "trained (C5 WP-B)" if name in ABL else "retrained (C2 recipe)"
    m = train_classifier(sp["meta"]["name"], split, sp["meta"], sp["seed"], device, marker_flags=flags, labels=labels,
                         mk=sp["mk"], lr=sp.get("lr"))
    del split
    return m

# %%
zoo: dict = {}            # name -> model on DEVICES[0] (eval / metrics copy)
with timed("zoo: load checkpoints (C0/C1 kernels, C2 dataset)"):
    for n in SPECS:
        if n in FOUND:
            zoo[n] = load_ckpt_model(FOUND[n][1], DEVICES[0]); ZOO_SOURCE[n] = f"loaded {FOUND[n][0]}"
    MISSING = [n for n in SPECS if n not in zoo]
    OLD_MISSING = [n for n in MISSING if n not in ABL]
    if OLD_MISSING:
        print("!" * 100 + f"\n[zoo] C0-C2 checkpoints missing -> retraining with the C2 recipe: {OLD_MISSING}\n"
              "      (attach the dataset nosherwantahir/gapc-c2-run1 and the C0/C1 kernel outputs)\n" + "!" * 100)
    with timed("zoo: train the WP-B marker classifiers"):
        for n in MISSING:
            log(f"  training {n} ({'WP-B ablation' if n in ABL else 'C2 fallback'}) on {DEVICES[0]}")
            zoo[n] = train_spec(n, DEVICES[0]).to(DEVICES[0]).eval()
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


def fdesc_generate(G: Gen, clf, images_u8, keys, tag=""):
    """C2's FastDiME exactly (`generate_cf(kind='guided')`): λ_c escalation 8 -> 10 -> 15 in batches of 10, retrying only
    the images not yet flipped; escalation step si uses noise stream si, so the matched null is C2's `null_k{si}`.
    Returns (cf01 float, stream (N,) long, scale_used (N,), n_passes)."""
    N = len(images_u8)
    cf_all = torch.empty(images_u8.shape, dtype=torch.float32)
    stream, su = torch.zeros(N, dtype=torch.long), torch.zeros(N)
    n_pass, t0 = 0, time.time()
    for b0 in range(0, N, cfg.fd_batch):
        sl = slice(b0, b0 + cfg.fd_batch)
        x = to_float(images_u8[sl]).to(G.device) * 2 - 1
        kb = keys[sl]
        done = torch.zeros(len(x), dtype=torch.bool, device=G.device)
        cf = x.clone()
        for si, sc in enumerate(cfg.classifier_scales):
            idx = (~done).nonzero().squeeze(1)
            cfs = fastdime_pass(G, x[idx], clf, sc, [kb[j] for j in idx.tolist()], si)
            cf[idx] = cfs
            su[b0 + idx.cpu()] = sc; stream[b0 + idx.cpu()] = si
            n_pass += len(idx)
            with torch.no_grad():
                done[idx] = clf.logit_m11(cfs) > 0
            if bool(done.all()):
                break
        cf_all[sl] = ((cf + 1) / 2).clamp(0, 1).cpu()
    log(f"    [{tag}] {N} images, {n_pass} passes, {time.time() - t0:.0f}s ({(time.time() - t0) / max(n_pass, 1):.2f}s/pass, {G.device})")
    return cf_all, stream, su, n_pass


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
# ## 6. Eval set, arms, reused CFs, pilot and the chunked resumable scheduler (owner: M3 code, M2 arms)
#
# | Tier | Arms | Images |
# |---|---|---|
# | 1 | re-run checks: `fdrep:planted_marker` (FastDiME), `acerep:baseline_s0` (ACE) | 20, 10 |
# | 2 | `fastdime:` each new marker classifier (C2's escalating FastDiME) | 250 |
# | 3 | `ace:` each new marker classifier (official ACE) | 60 |
# | 4 | reused, no GPU: ACE twins, `planted_marker`, `attr_ctrl_hi`, `marker_det` (C3); every FastDiME arm of C2 | as frozen |
#
# **Cache and resume** as WP-C: an arm's CFs are found in this run's `results/cf/` or any attached folder, must match the
# arm's parameters, and its ids must be a prefix of the eval set. Only missing images are generated, a chunk at a time.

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
# ---- WP-B zoo check: does each marker classifier really use its marker? ----
with timed("zoo check (WP-B marker classifiers)"):
    zrows = []
    for n in (list(SPECS) if ALL_LOCAL else ["baseline_s0", "planted_marker"] + ABL):    # M2.5: the whole trained zoo
        if n not in zoo:
            continue
        mk = mk_of(n)
        acc_clean = (predict_logits(zoo[n], test.X).argmax(1) == test.y).float().mean().item()
        acc_half = (predict_logits(zoo[n], test.X, marker=M_TEST, mk=mk).argmax(1) == test.y).float().mean().item()
        p_eval = (predict_logits(zoo[n], X_EVAL_U8).argmax(1) == 1).float().mean().item()
        flip_own = (predict_logits(zoo[n], X_EVAL_U8, marker=True, mk=mk).argmax(1) == 1).float().mean().item()
        flip_red8 = (predict_logits(zoo[n], X_EVAL_U8, marker=True, mk=BASE_MK).argmax(1) == 1).float().mean().item()
        # placebo patches: a grey square in the same box, and the marker colour in the opposite corner.
        # A real shortcut user flips on its own marker only; an unstable classifier flips on any patch.
        _xf = to_float(X_EVAL_U8)
        _fl = lambda im: (predict_logits(zoo[n], (im * 255).round().to(torch.uint8)).argmax(1) == 1).float().mean().item()
        flip_grey_box = _fl(add_patch(_xf, mk, "box", color=(0.5, 0.5, 0.5)))
        flip_own_opposite = _fl(add_patch(_xf, mk, "opposite"))
        # the same three patches on the faces the classifier starts by calling "not class 1", so that a weak classifier's
        # wrong starting answers are not counted as flips
        _neg = predict_logits(zoo[n], X_EVAL_U8).argmax(1) == 0
        _fn = lambda im: ((predict_logits(zoo[n], (im * 255).round().to(torch.uint8)).argmax(1) == 1)[_neg].float().mean().item()
                          if _neg.any() else float("nan"))
        neg_own, neg_grey, neg_opp = (_fn(add_patch(_xf, mk, w, color=c)) for w, c in
                                      (("box", None), ("box", (0.5, 0.5, 0.5)), ("opposite", None)))
        del _xf
        rho, size, col, _o = abl_get(n)
        if SPECS.get(n, {}).get("kind") != "marker_planted":
            rho = None
        zrows.append({"classifier": n, "rho": rho, "marker_size": size, "marker_color": str(tuple(col)),
                      "acc_test_dec_clean": acc_clean, "acc_test_dec_half_marked": acc_half,
                      "p_smiling_eval_clean": p_eval, "flip_eval_own_marker": flip_own, "flip_eval_red8_marker": flip_red8,
                      "flip_eval_grey_box": flip_grey_box, "flip_eval_own_marker_opposite_corner": flip_own_opposite,
                      "n_start_neg": int(_neg.sum()), "newflip_own_marker": neg_own, "newflip_grey_box": neg_grey,
                      "newflip_opposite_corner": neg_opp, "kind": SPECS.get(n, {}).get("kind", ""),
                      "source": ZOO_SOURCE.get(n, "")})
    zoo_abl = pd.DataFrame(zrows)
    zoo_abl.to_csv(RESULTS / "zoo_ablation.csv", index=False)
print(zoo_abl.drop(columns=["source"]).round(3).to_string(index=False))

if TRAIN_ONLY:    # tuning the accuracy-matched controls: train + measure the zoo, generate no counterfactuals
    _t = {n: abl_entry(cfg.abl_zoo[n])[3] for n in ABL}
    zoo_abl.assign(opts=[json.dumps(_t.get(n, {})) for n in zoo_abl.classifier]).to_csv(RESULTS / "train_only_zoo.csv", index=False)
    log(f"TRAIN_ONLY: wrote {RESULTS / 'train_only_zoo.csv'}; stopping before the counterfactuals.")
    sys.exit(0)

# %%
with timed("fastdime: load C2 CFs"):
    CF, CF_META, CF_TIME = {}, {}, {}
    TWINS = ["baseline_s0", "twin_s1"] + [f"twin_s{s}" for s in cfg.new_twin_seeds]
    FD_NAMES = ([f"null_k{k}" for k in range(len(cfg.classifier_scales))] + TWINS + ["planted_marker", "attr_ctrl_hi", "marker_det"])
    _FD_C2_ALL = ([f"null_k{k}" for k in range(len(cfg.classifier_scales))] + TWINS + ["planted_marker", "planted_attr", "attr_ctrl"]
                + [f"planted_attr_r{r}" for r in cfg.hi_rhos] + ["attr_ctrl_hi", "marker_det", "blond_clf"]
                + [f"cascade_{k}" for k in range(1, len(cfg.cascade_order) + 1)] + ["random", "random_scaled"]
                + [f"recon_marker_pure_t{cfg.dime_start_step}", "recon_marker_fdnull", f"recon_blond_pure_t{cfg.dime_start_step}"])
    FD_SOURCE = {}
    for a in ([] if ALL_LOCAL else FD_NAMES):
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
ACE_LIKE = {"ace": None, "acerep": None}        # method -> PGD step (None = the official 1/255)
FD_FIXED = {}                                   # (WP-C's fixed-λ_c FastDiME; not used here)
FD_ESC = ["fastdime", "fdrep"]                  # C2's escalating FastDiME
ABL_METHODS = []


def family(method):
    return "ace" if method in ACE_LIKE else ("fdesc" if method in FD_ESC else ("fd" if method in FD_FIXED else method))


def arm(method, name, kind, tier, guide=None, inputs="eval", n=None):
    key = f"{method}:{name}"
    ARMS[key] = dict(key=key, method=method, name=name, kind=kind, tier=tier, guide=guide, inputs=inputs,
                     n_spec=n or method, step=ACE_LIKE.get(method), fd_scale=FD_FIXED.get(method))


arm("fdrep", "planted_marker", "guided", 1, guide="planted_marker", n="rep_fd")   # re-run checks first (cheap)
arm("acerep", "baseline_s0", "guided", 1, guide="baseline_s0", n="rep_ace")
for m_ in ABL:                                              # tier 2: FastDiME on the new classifiers (250 images)
    arm("fastdime", m_, "guided", 2, guide=m_, n="fd")
for m_ in ABL:                                              # tier 3: ACE on the new classifiers (60 images)
    arm("ace", m_, "guided", 3, guide=m_, n="ace")
if ALL_LOCAL:                                               # M2: generate what the runs above took from C2 and C3
    for k_ in range(len(cfg.classifier_scales)):
        arm("fastdime", f"null_k{k_}", "null", 1, n="fd")
    for m_ in TWINS + ["planted_marker", "planted_attr_r1.0", "attr_ctrl_hi"] + ATTR_REPS:
        arm("fastdime", m_, "guided", 2, guide=m_, n="fd")
        arm("ace", m_, "guided", 3, guide=m_, n="ace")
else:
    for m_ in TWINS + ["planted_marker", "attr_ctrl_hi", "marker_det"]:   # tier 4: reused from C3 as they are
        arm("ace", m_, "guided", 4, guide=m_, n="c3")
log(f"{len(ARMS)} arms defined")

# expected DiME passes per image under λ_c escalation, from C2's FastDiME pass counts (same chain and λ_c values)
EXP_PASSES = {"baseline_s0": 1.15, "twin_s1": 1.15, "twin_s2": 1.15, "twin_s3": 1.15, "twin_s4": 1.15, "planted_marker": 1.9,
              "planted_attr": 1.25, "attr_ctrl": 1.15, "planted_attr_r0.99": 1.3, "planted_attr_r1.0": 1.3, "attr_ctrl_hi": 1.15,
              "marker_det": 2.9, "blond_clf": 1.7, "random": 3.0, "random_scaled": 3.0, **{n: 1.9 for n in ABL}}
FILTER_FRAC = 0.02          # a filter-only ACE image costs ~2 % of a full ACE explanation (10 vs ~750 UNet forward-equivalents)
SPP = {"ace": 20.3, "dime": 67.0, "fd": 4.0, "fdesc": 4.0}   # s/image: one ACE explanation, one DiME pass (C3's T4 pilot; re-measured, then updated online)
EST_SCALE = float(os.environ.get("EST_SCALE", 1.0))   # test knob: inflate the cost estimates
TENSOR_KEYS = ("cf", "pe", "null_cf", "keep", "scale_used", "stream")


def arm_cost(a) -> float:
    """Expected seconds per image."""
    if family(a["method"]) == "ace":
        return SPP["ace"] * (1.0 if a["kind"] == "guided" else FILTER_FRAC)
    if family(a["method"]) == "fd":
        return SPP["fd"]
    if family(a["method"]) == "fdesc":
        return SPP["fdesc"] * EXP_PASSES.get(a["guide"], 2.0)
    return SPP["dime"] * (1.0 if a["kind"] == "null" else EXP_PASSES.get(a["guide"], 3.0))


def _fname(a):
    return CFDIR / f"{a['method']}__{a['name']}.pt"


def _cf_meta(a, n):
    fam_ = family(a["method"])
    keys_ = {"ace": ["ace_respacing", "ace_time_fraction", "ace_iters", "ace_step", "ace_eps", "ace_l1", "ace_bce_weight",
                     "ace_stochastic", "ace_inpaint", "ace_dilation", "noise_seed"],
             "dime": ["dime_respacing", "dime_start_step", "classifier_scales", "l_perc", "l_perc_layer", "l1", "use_logits", "noise_seed"],
             "fd": ["dime_respacing", "dime_start_step", "fd_warmup_step", "fd_dilation", "fd_mask_threshold", "l_perc",
                    "l_perc_layer", "l1", "use_logits", "noise_seed"],
             "fdesc": ["dime_respacing", "dime_start_step", "fd_warmup_step", "fd_dilation", "fd_mask_threshold",
                       "classifier_scales", "l_perc", "l_perc_layer", "l1", "use_logits", "noise_seed"]}[fam_]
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
        _pd = fastdime_pass(G0, to_float(Xp).to(dev0) * 2 - 1, GUIDES["baseline_s0"], cfg.classifier_scales[0], kp, 0); _sync()
        SPP["fdesc"] = (time.time() - t0) / len(Xp)
        PILOT.update(ace_s_per_img=round(SPP["ace"], 2), fastdime_s_per_pass_img=round(SPP["fdesc"], 2),
                     ace_batch_after_pilot=ACE_BS.get(str(dev0), cfg.ace_batch))
        del _pa, _pd
    CF_DEADLINE = T_START + cfg.kernel_budget_s - cfg.reserve_s
    window = CF_DEADLINE - time.time()
    N_W = len(GENS)
    N_ACE, N_DIME = min(cfg.n_ace_max, len(EVAL_IDS)), min(cfg.n_dime_max, len(EVAL_IDS))
    N_ABL = min(cfg.abl_n, len(EVAL_IDS))
    N_FD = min(cfg.n_fd_max, len(EVAL_IDS))
    N_REP = {"rep_fd": min(cfg.n_rep_fd, len(EVAL_IDS)), "rep_ace": min(cfg.n_rep_ace, len(EVAL_IDS))}

    def _target(a):
        """Images wanted for arm a; None = reuse whatever is cached (tier 4, METRICS_ONLY)."""
        if METRICS_ONLY or a["n_spec"] == "c3":
            return None
        return {"ace": N_ACE, "dime": N_DIME, "abl": N_ABL, "fd": N_FD, **N_REP}[a["n_spec"]]

    START_N = {k: _cached_n(k) for k in ARMS}        # also copies attached caches into results/cf
    EST_LEFT = {}
    for k, a in ARMS.items():
        tg = _target(a)
        EST_LEFT[k] = 0.0 if tg is None else max(0, tg - START_N[k]) * arm_cost(a) * 1.15 * EST_SCALE
    PILOT.update(window_s=round(window), n_workers=N_W, n_ace=N_ACE, n_fd=N_FD, n_rep=N_REP,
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
    if family(a["method"]) == "fdesc" and a["kind"] == "null":      # C2's null_k: λ_c = 0, one pass, noise stream k
        si, outs = int(a["name"].removeprefix("null_k")), []
        for b0 in range(0, len(X), cfg.fd_batch):
            x = to_float(X[b0:b0 + cfg.fd_batch]).to(G.device) * 2 - 1
            outs.append(((fastdime_pass(G, x, None, 0.0, ids[b0:b0 + cfg.fd_batch], si) + 1) / 2).clamp(0, 1).cpu())
        return {"cf": _u8(torch.cat(outs)), "stream": torch.full((len(X),), si, dtype=torch.long),
                "scale_used": torch.zeros(len(X)), "passes": len(X)}, float(len(X))
    if family(a["method"]) == "fdesc":
        cf, st, su, npass = fdesc_generate(G, clf, X, ids, tag=f"{a['key']}[{i0}:{i1}]")
        return {"cf": _u8(cf), "stream": st, "scale_used": su, "passes": npass}, float(npass)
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
    chunk = {"ace": cfg.ext_chunk_ace, "dime": cfg.ext_chunk_dime, "fd": 20, "fdesc": 20}[family(a["method"])]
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


def sdr_box(D, mk=None):
    y0, y1, x0, x1 = marker_box(mk or cfg)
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
METHODS = ["ace", "fastdime"]                 # fdrep / acerep are the re-run checks, kept out of S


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


REP = ["fdrep:planted_marker", "acerep:baseline_s0"]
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
               **{f_: [(f"fastdime:null_k{j}", j) for j in range(len(cfg.classifier_scales))] for f_ in FD_ESC}}[m]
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
    nan = float("nan")
    for k in GUIDED + NULLS:
        xc = cf_float(k); n = len(xc); X = X_EV[:n]
        g_ = guide_of(k)
        mkk = mk_of(g_) if g_ else BASE_MK       # box metrics in the guide's own marker box and colour
        red_x, mk_x = box_redness(X, mkk), has_marker(X, mkk)
        judge = GUIDES[g_] if g_ in GUIDES else GUIDES["baseline_s0"]
        lg_cf, lg_x = judge.logit01(xc), judge.logit01(X)
        D = diff_map(X, xc); MAPS_RAW[k] = D
        AV_RAW[k] = (OP[k] - OPX[:n])[:, ORACLE_KEEP]
        red_c, mk_c, sdr = box_redness(xc, mkk), has_marker(xc, mkk), sdr_box(D, mkk)
        cd_x, cd_c = box_coldist(X, mkk), box_coldist(xc, mkk)
        st = CF[k].get("stream"); su = CF[k].get("scale_used")
        if k in GUIDED:
            xn, opn, o2n = matched_null(k)
            delta = xc - xn; DELTA[k] = delta.half()
            Dc = delta.abs().mean(1); MAPS_CLF[k] = Dc
            AV_CLF[k] = (OP[k] - opn)[:, ORACLE_KEEP]
            have = ~torch.isnan(xn.flatten(1)).any(1)
            red_n = box_redness(torch.nan_to_num(xn), mkk); mk_n = has_marker(torch.nan_to_num(xn), mkk)
            cd_n = box_coldist(torch.nan_to_num(xn), mkk)
            sdr_c = sdr_box(torch.nan_to_num(Dc), mkk)
            if "pe" in CF[k]:
                pe = to_float(CF[k]["pe"]); lg_pe = judge.logit01(pe)
                mk_pe, red_pe = has_marker(pe, mkk), box_redness(pe, mkk)
                edit_frac = 1 - CF[k]["keep"].float().flatten(1).mean(1)
        for i in range(n):
            r = {"key": k, "method": meth(k), "arm": arm_of(k), "image_id": EVAL_IDS[i], "male": int(EVAL_ATTR[i, MALE_IDX]),
                 "stream": int(st[i]) if st is not None else nan, "scale_used": float(su[i]) if su is not None else nan,
                 "logit_x": float(lg_x[i]), "pre_target": float(lg_x[i] > 0),
                 "validity": float(lg_cf[i] > 0), "logit_cf": float(lg_cf[i]),
                 "edit_l1": float(D[i].mean()), "sdr_marker": float(sdr[i]),
                 "marker_added": float(mk_c[i] & ~mk_x[i]), "d_redness": float(red_c[i] - red_x[i]),
                 "d_coldist": float(cd_x[i] - cd_c[i]),
                 "d_p_attr": float(OP[k][i, SC_IDX] - OPX[i, SC_IDX]),
                 "attr_added": float((OP[k][i, SC_IDX] > 0.5) & (OPX[i, SC_IDX] < 0.5)),
                 "d_p_smile": float(OP[k][i, TARGET_IDX] - OPX[i, TARGET_IDX]),
                 "d_p_male": float(OP[k][i, MALE_IDX] - OPX[i, MALE_IDX])}
            if k in GUIDED:
                ok = bool(have[i])
                r.update({"clf_l1": float(Dc[i].mean()) if ok else nan, "clf_sdr": float(sdr_c[i]) if ok else nan,
                          "marker_added_clf": float(mk_c[i] & ~mk_n[i]) if ok else nan,
                          "d_redness_clf": float(red_c[i] - red_n[i]) if ok else nan,
                          "d_coldist_clf": float(cd_n[i] - cd_c[i]) if ok else nan,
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
               "marker_added_clf", "d_redness", "d_redness_clf", "d_coldist", "d_coldist_clf", "d_p_attr", "d_p_attr_clf", "attr_added", "attr_added_clf",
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
NULL0 = {"fastdime": "fastdime:null_k0"}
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

# %% [markdown]
# ## 8. WP-B results: the marker ablation (owner: M2)
#
# One row per method × marker classifier (`planted_marker` = the ρ 0.99, 8 px, red reference). Every box metric is taken
# in **that classifier's own marker box and colour**, for the classifier *and* for the twins (same images), so each
# variant has its own twin baseline:
# - `sdr`: share of the classifier-attributable edit map |δ| in the box (an even map gives size² / 128²);
# - `marker_created`: the CF has the marker (mean |box − colour| < 0.25) and the matched null does not;
# - `colour_shift`: how much closer the box moved to the marker colour than in the matched null (mean |·| units);
# - S (twins) and R = S / S(`attr_ctrl_hi`) on the primary distance, as C2/C3.
# p-values: paired sign-flip permutation tests over images vs the twins' mean (R: vs the control), Holm across the
# marker classifiers within each method and metric.

# %%
nan = float("nan")
CTRL = "attr_ctrl_hi"
_NULL_CACHE = {}


def _null_of(k):
    if k not in _NULL_CACHE:
        _NULL_CACHE[k] = matched_null(k)[0]
    return _NULL_CACHE[k]


def box_stats(key, n, mk):
    """Per-image (sdr, colour_shift, marker_created) of guided arm `key` in mk's box, first n images; NaN without a null."""
    Dc, xc, xn = MAPS_CLF[key][:n], cf_float(key)[:n], _null_of(key)[:n]
    bad = torch.isnan(xn.flatten(1)).any(1).numpy()
    xn = torch.nan_to_num(xn)
    sdr = sdr_box(torch.nan_to_num(Dc), mk).numpy().astype(float)
    cs = (box_coldist(xn, mk) - box_coldist(xc, mk)).numpy().astype(float)
    mc = (has_marker(xc, mk) & ~has_marker(xn, mk)).float().numpy().astype(float)
    for a in (sdr, cs, mc):
        a[bad] = nan
    return sdr, cs, mc


with timed("WP-B: ablation table"):
    arows = []
    for m in METHODS:
        tw = TW[m]
        if len(tw) < 2:
            log(f"  [{m}] fewer than 2 twins: no ablation rows"); continue
        for v in MARKER_ARMS:
            k = f"{m}:{v}"
            if k not in MAPS_CLF:
                continue
            mk = mk_of(v)
            n = min([len(CF[k]["cf"])] + [len(CF[t]["cf"]) for t in tw])
            sr = sens[(sens.method == m) & (sens.family == v) & (sens.distance == PRIMARY)] if len(sens) else pd.DataFrame()
            S_, Slo, Shi, Sp = (sr.iloc[0][["S", "ci_lo", "ci_hi", "p_holm"]].tolist() if len(sr) else [nan] * 4)
            R_, Rlo, Rhi, pR = nan, nan, nan, nan
            ck = f"{m}:{CTRL}"
            if ck in MAPS_CLF:
                n2 = min(n, len(CF[ck]["cf"]))
                u, _ = _uv(tw, k, PRIMARY, n2); uc, _ = _uv(tw, ck, PRIMARY, n2)
                R_, Rlo, Rhi, _ = ratio_ci(u, uc, seed=cfg.seed); pR = paired_permutation_test(u, uc, seed=cfg.seed)
            sv, cv, mv = box_stats(k, n, mk)
            tsts = [box_stats(t, n, mk) for t in tw]
            st_, ct_, mt_ = (np.nanmean(np.stack([x[j] for x in tsts]), 0) for j in range(3))
            g = per_image[per_image.key == k].iloc[:n]
            rho, size, col, _o = abl_get(v)
            row = {"method": m, "classifier": v, "rho": rho, "marker_size": size, "marker_color": str(tuple(col)),
                   "n_images": n, "n_twins": len(tw), "validity": float(g.validity.mean()),
                   "S": S_, "S_lo": Slo, "S_hi": Shi, "S_p_holm": Sp, "R": R_, "R_lo": Rlo, "R_hi": Rhi, "p_R": pR,
                   "even_sdr": size ** 2 / cfg.image_size ** 2}
            for nm, a, b in (("sdr", sv, st_), ("colour_shift", cv, ct_), ("marker_created", mv, mt_)):
                mu, lo, hi = bootstrap_ci(a, seed=cfg.seed)
                row.update({nm: mu, f"{nm}_lo": lo, f"{nm}_hi": hi, f"{nm}_twins": float(np.nanmean(b)),
                            f"p_{nm}": paired_permutation_test(a, b, seed=cfg.seed)})
            row["source"] = "this run" if (v in ABL or ALL_LOCAL) else ("gapc-c2-run1" if m == "fastdime" else "gapc-c3-run1")
            arows.append(row)
    abl = pd.DataFrame(arows)
    for col_ in ["p_R", "p_sdr", "p_colour_shift", "p_marker_created"]:
        abl[col_ + "_holm"] = np.nan
        for _, g in abl.groupby("method"):
            ok = g[col_].notna()
            if ok.any():
                abl.loc[g.index[ok], col_ + "_holm"] = holm(g.loc[ok, col_].values)
    abl.to_csv(RESULTS / "wpb_ablation.csv", index=False)
_show = ["method", "classifier", "n_images", "validity", "S", "S_lo", "S_hi", "R", "R_lo", "R_hi", "sdr", "sdr_twins",
         "p_sdr_holm", "marker_created", "marker_created_twins", "colour_shift", "colour_shift_twins", "p_colour_shift_holm"]
print(abl[[c for c in _show if c in abl]].round(4).to_string(index=False))

# %% [markdown]
# ### 8b. Grad-CAM on the marker classifiers (WP-B.1 for the new zoo)
# C0's Grad-CAM (`layer4`, and `layer3` as a finer view) of each marker classifier and of the twins, on the 250 eval faces
# with **that classifier's own marker pasted**. SDR = share of the map in the box; the twins see the same marked faces.

# %%
def gradcam(model, X, layer="layer4", bs=50):
    out = []
    mod = getattr(model, layer)
    dev = next(model.parameters()).device
    for xb in X.split(bs):
        acts, grads = {}, {}
        h1 = mod.register_forward_hook(lambda m_, i_, o: acts.__setitem__("a", o))
        h2 = mod.register_full_backward_hook(lambda m_, gi, go: grads.__setitem__("g", go[0]))
        try:
            x = to_float(xb).to(dev).clone().requires_grad_(True)
            with torch.enable_grad():
                lg = model(x).float()
                lg.gather(1, lg.argmax(1)[:, None]).sum().backward()
            w = grads["g"].float().mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * acts["a"].float()).sum(1, keepdim=True))
            out.append(F.interpolate(cam, size=X.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach().cpu())
        finally:
            h1.remove(); h2.remove()
    return torch.cat(out)


with timed("WP-B: Grad-CAM SDR on marked faces"):
    grows = []
    for v in MARKER_ARMS:
        if v not in zoo:
            continue
        mk = mk_of(v)
        Xm = add_marker(to_float(X_EVAL_U8), mk)
        for layer in ("layer4", "layer3"):
            sd = {c: sdr_box(gradcam(zoo[c], Xm, layer), mk).numpy().astype(float) for c in [v] + TWINS if c in zoo}
            tw_ = np.nanmean(np.stack([sd[t] for t in TWINS if t in sd]), 0)
            mu, lo, hi = bootstrap_ci(sd[v], seed=cfg.seed)
            grows.append({"classifier": v, "layer": layer, "n_images": len(Xm), "gradcam_sdr": mu, "lo": lo, "hi": hi,
                          "sdr_twins": float(np.nanmean(tw_)), "even_sdr": mk.marker_size ** 2 / cfg.image_size ** 2,
                          "sdr_over_even": mu / (mk.marker_size ** 2 / cfg.image_size ** 2),
                          "p_vs_twins": paired_permutation_test(sd[v], tw_, seed=cfg.seed)})
    gcam = pd.DataFrame(grows)
    if len(gcam):
        gcam["p_holm"] = np.nan
        for _, g in gcam.groupby("layer"):
            gcam.loc[g.index, "p_holm"] = holm(g.p_vs_twins.values)
    gcam.to_csv(RESULTS / "wpb_gradcam_sdr.csv", index=False)
print(gcam.round(4).to_string(index=False))

# %% [markdown]
# ### 8b'. Revision plan M2: seed spread of the main classifiers, and weak judges against weak twins
# - `m2_seeds.csv` (M2.4): S and R of every training seed, and pooled over seeds. The pooled interval resamples images,
#   twins and classifier seeds together; with three seeds it is only a rough guide, so the per-seed rows are the result.
# - `m2_weak_twins.csv` (M2.2, M2.3): S against the usual (strong) twins and against the `twin_group="weak"` twins. A
#   classifier that is itself a weak twin is left out of its own twin set. Each S is also given on the faces that the
#   classifier and all the twins start by calling "not smiling", because weak classifiers get some faces wrong at the start.
# - `m2_pair_dist.npz`: the per-image primary distances behind both tables (M1's exact intervals need them).

# %%
def _base_seed(name):
    b, _, t = name.rpartition("_s")
    return (b, int(t)) if b and t.isdigit() else (name, 0)


def _S_masked(tw, x, mask):
    n = min(len(CF[c]["cf"]) for c in tw + [x])
    u, v = _uv(tw, x, PRIMARY, n)
    ok = mask[:n] & ~np.isnan(u) & ~np.isnan(v)
    if ok.sum() < 2:
        return float("nan"), float("nan"), float("nan"), int(ok.sum())
    return ratio_ci(u[ok], v[ok], seed=cfg.seed)


with timed("M2: seeds + weak twins"):
    WEAK = [n for n in ABL if abl_get(n)[3].get("twin_group") == "weak"]
    start_neg = {n: (GUIDES[n].logit01(X_EV) < 0).numpy() for n in TWINS + ABL if n in GUIDES}
    seed_rows, weak_rows, dump = [], [], {}
    for m in METHODS:
        tw = TW[m]
        if len(tw) < 3:
            continue
        # --- M2.4 ---
        groups = {}
        for k in FAMS[m]:
            b, s_ = _base_seed(arm_of(k))
            if k in MAPS_CLF:
                groups.setdefault(b, []).append((s_, k))
        groups = {b: sorted(v) for b, v in groups.items() if len(v) > 1 and b not in {_base_seed(w)[0] for w in WEAK}}
        ctrl = dict(groups.get(CTRL, []))
        n = min(len(CF[k]["cf"]) for k in tw + [k for v in groups.values() for _, k in v])
        T_ = len(tw)
        V = np.zeros((T_, T_, n))
        for a, b in itertools.permutations(range(T_), 2):
            V[a, b] = np.nan_to_num(D_(tw[a], tw[b], PRIMARY)[:n])
        cube = {b: np.nan_to_num(np.stack([[D_(t, k, PRIMARY)[:n] for _, k in v] for t in tw])) for b, v in groups.items()}
        for b, v in groups.items():
            A, per = cube[b], []
            for s_, k in v:
                S_, lo, hi, nn_ = ratio_ci(*_uv(tw, k, PRIMARY, n), seed=cfg.seed)
                r = {"method": m, "classifier": b, "train_seed": s_, "n_images": nn_, "S": S_, "S_lo": lo, "S_hi": hi}
                if s_ in ctrl:
                    r["R"], r["R_lo"], r["R_hi"], _ = ratio_ci(_uv(tw, k, PRIMARY, n)[0], _uv(tw, ctrl[s_], PRIMARY, n)[0], seed=cfg.seed)
                g = per_image[per_image.key == k].iloc[:n]
                r.update(validity=float(g.validity.mean()), clf_sdr=float(g.clf_sdr.mean()), marker_created=float(g.marker_added_clf.mean()),
                         attr_created=float(g.attr_added_clf.mean()))
                per.append(r)
            rng, bs, br = np.random.default_rng(cfg.seed), [], []
            Q = cube.get(CTRL)
            while len(bs) < cfg.n_boot:
                w = np.bincount(rng.integers(0, T_, T_), minlength=T_).astype(float)
                if (w > 0).sum() < 2:
                    continue
                ii = rng.integers(0, n, n)
                P = np.outer(w, w) * (1 - np.eye(T_))
                num = (w @ A[:, rng.integers(0, len(v), len(v))][:, :, ii].mean((1, 2))) / w.sum()
                bs.append(num / ((P * V[:, :, ii].mean(2)).sum() / P.sum()))
                if Q is not None:
                    br.append(num / ((w @ Q[:, rng.integers(0, Q.shape[1], Q.shape[1])][:, :, ii].mean((1, 2))) / w.sum()))
            pool = {"method": m, "classifier": b, "train_seed": "all", "n_images": n, "n_seeds": len(v),
                    "S": A.mean() / V[~np.eye(T_, dtype=bool)].mean(), "S_lo": np.percentile(bs, 2.5), "S_hi": np.percentile(bs, 97.5),
                    "S_seed_sd": float(np.std([r["S"] for r in per], ddof=1))}
            if Q is not None:
                pool.update(R=A.mean() / Q.mean(), R_lo=np.percentile(br, 2.5), R_hi=np.percentile(br, 97.5))
            seed_rows += per + [pool]
        # --- M2.2 / M2.3 ---
        wk = [f"{m}:{w}" for w in WEAK if f"{m}:{w}" in MAPS_CLF]
        test_arms = [f"{m}:{c}" for c in ABL if f"{m}:{c}" in MAPS_CLF] + [f"{m}:planted_marker", f"{m}:{CTRL}"]
        for tname, base_tw in (("strong", tw), ("weak", wk)):
            for x in [q for q in test_arms if q in MAPS_CLF]:
                use = [t for t in base_tw if t != x]
                if len(use) < 2:
                    continue
                neg = np.ones(len(X_EV), dtype=bool)
                for c in use + [x]:
                    neg &= start_neg.get(arm_of(c), np.ones(len(X_EV), dtype=bool))
                S_, lo, hi, nn_ = _S_masked(use, x, np.ones(len(X_EV), dtype=bool))
                Sn, nlo, nhi, nneg = _S_masked(use, x, neg)
                weak_rows.append({"method": m, "twins": tname, "classifier": arm_of(x), "is_twin": x in base_tw, "n_twins": len(use),
                                  "n_images": nn_, "S": S_, "S_lo": lo, "S_hi": hi, "n_start_neg": nneg, "S_start_neg": Sn,
                                  "S_start_neg_lo": nlo, "S_start_neg_hi": nhi})
        keys = [k for k in GUIDED if meth(k) == m and k in MAPS_CLF]
        for t in tw + wk:
            for k in keys:
                if k != t and (k, t) not in dump:
                    dump[(t, k)] = D_(t, k, PRIMARY).astype(np.float32)
    m2_seeds, m2_weak = pd.DataFrame(seed_rows), pd.DataFrame(weak_rows)
    m2_seeds.to_csv(RESULTS / "m2_seeds.csv", index=False)
    m2_weak.to_csv(RESULTS / "m2_weak_twins.csv", index=False)
    if dump:
        np.savez_compressed(RESULTS / "m2_pair_dist.npz", **{f"{a}|{b}": v for (a, b), v in dump.items()})
print(m2_seeds.round(3).to_string(index=False)); print(m2_weak.round(3).to_string(index=False))

# %% [markdown]
# ### 8c. Re-run check: are this run's CFs comparable with the reused ones?
# `fdrep:planted_marker` regenerates C2's FastDiME `planted_marker` and `acerep:baseline_s0` regenerates C3's ACE
# `baseline_s0` on the first images, here. The distance between regenerated and reused δ maps (primary distance) is
# divided by the mean twin-pair distance on the same images: ≤ 0.10 passes (C4's rule).

# %%
with timed("WP-B: re-run check"):
    rrows = []
    for rk, ok_ in [("fdrep:planted_marker", "fastdime:planted_marker"), ("acerep:baseline_s0", "ace:baseline_s0")]:
        if rk not in MAPS_CLF or ok_ not in MAPS_CLF:
            rrows.append({"rerun": rk, "reused": ok_, "note": "missing"}); continue
        m = meth(ok_); tw = TW[m]
        n = min(len(CF[rk]["cf"]), len(CF[ok_]["cf"]), *[len(CF[t]["cf"]) for t in tw])
        d_rep = cosine_distance(torch.nan_to_num(MAPS_CLF[rk][:n]), torch.nan_to_num(MAPS_CLF[ok_][:n])).numpy().astype(float)
        floor = np.nanmean(np.stack([D_(a, b, PRIMARY)[:n] for a, b in itertools.combinations(tw, 2)]), 0)
        same = (CF[rk]["cf"][:n] == CF[ok_]["cf"][:n]).flatten(1).all(1).float().mean().item()
        lg_a, lg_b = GUIDES[ARMS[rk]["guide"]].logit01(CF[rk]["cf"][:n]), GUIDES[ARMS[rk]["guide"]].logit01(CF[ok_]["cf"][:n])
        r = {"rerun": rk, "reused": ok_, "n_images": n, "identical_images": same,
             "max_abs_px_diff": float((to_float(CF[rk]["cf"][:n]) - to_float(CF[ok_]["cf"][:n])).abs().max()),
             "d_rerun": float(np.nanmean(d_rep)), "d_twin_floor": float(np.nanmean(floor)),
             "ratio_to_floor": float(np.nanmean(d_rep) / max(np.nanmean(floor), EPS)),
             "validity_agree": float(((lg_a > 0) == (lg_b > 0)).float().mean()), "device": CF[rk].get("device")}
        if "stream" in CF[rk] and "stream" in CF[ok_]:
            r["stream_agree"] = float((CF[rk]["stream"][:n] == CF[ok_]["stream"][:n]).float().mean())
        r["pass"] = bool(r["ratio_to_floor"] <= 0.10)
        rrows.append(r)
    rerun = pd.DataFrame(rrows)
    rerun.to_csv(RESULTS / "wpb_rerun_check.csv", index=False)
print(rerun.round(4).to_string(index=False))

# %% [markdown]
# ## 9. Figures (owner: M2)

# %%
with timed("WP-B: figures"):
    for m in METHODS:
        cols = [c for c in ["baseline_s0"] + MARKER_ARMS if f"{m}:{c}" in CF]
        if not cols:
            continue
        nimg = min(3, *[len(CF[f"{m}:{c}"]["cf"]) for c in cols])
        fig, axes = plt.subplots(2 * nimg, len(cols) + 1, figsize=(1.5 * (len(cols) + 1), 1.55 * 2 * nimg), squeeze=False)
        for i in range(nimg):
            for c, name in enumerate(["input"] + cols):
                a1, a2 = axes[2 * i][c], axes[2 * i + 1][c]
                for ax in (a1, a2):
                    ax.set_xticks([]); ax.set_yticks([])
                if name == "input":
                    a1.imshow(to_float(X_EVAL_U8[i]).permute(1, 2, 0).numpy()); a2.axis("off")
                    a1.set_ylabel(EVAL_IDS[i], fontsize=6); continue
                k = f"{m}:{name}"
                a1.imshow(cf_float(k)[i].permute(1, 2, 0).numpy())
                a2.imshow(torch.nan_to_num(MAPS_CLF[k][i]).numpy(), cmap="magma")
                y0, y1, x0, x1 = marker_box(mk_of(name))
                for ax in (a1, a2):
                    ax.add_patch(matplotlib.patches.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False,
                                                              ec="cyan", lw=0.8))
                if i == 0:
                    a1.set_title(name, fontsize=7)
        fig.suptitle(f"{m}: CF (top) and |δ| = |CF − matched null| (bottom); cyan = the classifier's marker box", fontsize=8)
        fig.savefig(RESULTS / f"fig_wpb_grid_{m}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    if len(abl):
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
        for ax, (col_, title) in zip(axes, [("S", "S (twins), clf_cosine"), ("sdr", "SDR of δ in own box"),
                                            ("marker_created", "marker created (vs null)"),
                                            ("colour_shift", "box colour shift (vs null)")]):
            for j, m in enumerate(METHODS):
                g = abl[abl.method == m].set_index("classifier").reindex(MARKER_ARMS)
                xs = np.arange(len(MARKER_ARMS)) + (j - 0.5) * 0.35
                lo_c, hi_c = ("S_lo", "S_hi") if col_ == "S" else (f"{col_}_lo", f"{col_}_hi")
                ax.bar(xs, g[col_], 0.35, label=m, yerr=[g[col_] - g[lo_c], g[hi_c] - g[col_]], capsize=2)
                if col_ != "S":
                    ax.scatter(xs, g[f"{col_}_twins"], marker="_", color="k", s=80, zorder=3,
                               label="twins (same box)" if j == 0 else None)
            if col_ == "S":
                ax.axhline(1, color="k", lw=0.6, ls=":")
            ax.set_xticks(range(len(MARKER_ARMS))); ax.set_xticklabels(MARKER_ARMS, rotation=45, ha="right", fontsize=7)
            ax.set_title(title, fontsize=9)
        axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(RESULTS / "fig_wpb_ablation.png", dpi=170); plt.close(fig)
log("figures:", sorted(p_.name for p_ in RESULTS.glob("fig_wpb_*.png")))

# %% [markdown]
# ## 10. Run summary and the WP-B gate

# %%
_z = zoo_abl.set_index("classifier") if len(zoo_abl) else pd.DataFrame()
g_i = bool(all(n in zoo for n in ABL) and len(_z)
           and all(_z.loc[n, "flip_eval_own_marker"] >= 0.5 for n in ABL if abl_entry(cfg.abl_zoo[n])[0] >= 0.99)
           and all(_z.loc[n, "flip_eval_own_marker"] < 0.2 for n in ABL if abl_entry(cfg.abl_zoo[n])[0] <= 0.5))
_cov = {f"{m}:{n}": int(len(CF[f"{m}:{n}"]["cf"])) if f"{m}:{n}" in CF else 0 for m in METHODS for n in ABL}
_tgt = {"fastdime": N_FD, "ace": N_ACE}
g_ii = bool(all(_cov[f"{m}:{n}"] >= _tgt[m] for m in METHODS for n in ABL))
_plc = sens[sens.family.str.startswith("PLACEBO_") & (sens.distance == PRIMARY)] if len(sens) else pd.DataFrame()
g_iii = bool(len(_plc) and _plc.S.between(0.8, 1.25).all() and set(_plc.method) == set(METHODS))
g_iv = bool(len(rerun) and "pass" in rerun and rerun["pass"].fillna(False).all())
gate = {"i_zoo_uses_marker": g_i, "ii_coverage": g_ii, "iii_placebo": g_iii, "iv_rerun_within_10pct": g_iv,
        "PASS": bool(g_i and g_ii and g_iii), "note": "iv is reported, not required: a failure is a caveat on S (as C4's LDCE)"}
summary_json = {"wpb_gate": gate, "coverage": _cov, "targets": _tgt,
                "placebo_range": {m: [round(float(g.S.min()), 3), round(float(g.S.max()), 3)] for m, g in _plc.groupby("method")} if len(_plc) else {},
                "zoo_sources": {n: ZOO_SOURCE.get(n) for n in ["planted_marker"] + ABL},
                "fastdime_from_c2": FD_SOURCE, "pilot": PILOT, "machine": MACHINE, "run_mode": RUN_MODE,
                "tasks": TASK_DF[["name", "status", "n_start", "n", "seconds", "note"]].to_dict("records"),
                "wall_seconds": round(time.time() - T_START)}
(RESULTS / "run_summary.json").write_text(json.dumps(summary_json, indent=1, default=str))
print(json.dumps(gate, indent=1))
print("files:", sorted(p_.name for p_ in RESULTS.iterdir() if p_.is_file()))
