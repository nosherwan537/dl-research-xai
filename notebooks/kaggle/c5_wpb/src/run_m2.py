"""Runs on rapids2: label-noise sweep (training only), pick the level nearest 80 % clean accuracy, then the full M2 run."""
import json, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
R = Path("E:/cache/gapc"); W = R / "m2_work"; RES = W / "results"
env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", RUN_MODE="kaggle", WORK_DIR=str(W), INPUT_ROOT=str(R / "input"),
           DIME_DIR=str(R / "dime_models"), TORCH_HOME=str(R / "torch_home"), KERNEL_BUDGET_S=str(24 * 3600))

def go(log, **kw):
    print("START", log, flush=True)
    with open(R / "logs" / log, "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, str(R / "c5_wpb.py")], env={**env, **kw}, stdout=f, stderr=subprocess.STDOUT).returncode
    print("END", log, "exit", rc, flush=True)
    if rc:
        sys.exit(rc)

allr = []
def sweep(ps, i):
    zf = R / f"noise_sweep{i}.json"
    zf.write_text(json.dumps({f"noise_p{p}": [0.5, 8, [1.0, 0.0, 0.0], {"label_noise": p}] for p in ps}))
    go(f"sweep{i}.log", TRAIN_ONLY="1", ABL_ZOO_FILE=str(zf))
    d = pd.read_csv(RES / "train_only_zoo.csv"); d = d[d.classifier.str.startswith("noise_p")].copy()
    d["label_noise"] = d.classifier.str.replace("noise_p", "").astype(float); allr.append(d)
    a = pd.concat(allr).sort_values("label_noise"); a.to_csv(R / "noise_sweep_results.csv", index=False)
    print(a[["label_noise", "acc_test_dec_clean"]].to_string(index=False), flush=True)
    return a

a = sweep([0.35, 0.40, 0.43, 0.45, 0.47], 1)
for i in (2, 3):
    if a.acc_test_dec_clean.between(0.78, 0.81).any():
        break
    hi, lo = a[a.acc_test_dec_clean > 0.81].label_noise, a[a.acc_test_dec_clean < 0.78].label_noise
    l, h = (hi.max() if len(hi) else 0.25), (lo.min() if len(lo) else 0.495)
    if l > h: l, h = h, l
    a = sweep([round(l + (h - l) * f, 4) for f in (0.25, 0.5, 0.75)], i)
best = a.iloc[(a.acc_test_dec_clean - 0.80).abs().argmin()]
print("PICK", best.label_noise, best.acc_test_dec_clean, flush=True)
if not 0.78 <= best.acc_test_dec_clean <= 0.81:
    print("NO LEVEL IN 78-81 %: using the nearest; report this", flush=True)
z = json.loads((R / "m2_zoo.json").read_text()); z["lowacc_noise"][3]["label_noise"] = float(best.label_noise)
(R / "m2_zoo_final.json").write_text(json.dumps(z, indent=1))
go("main.log", ALL_LOCAL="1", ABL_ZOO_FILE=str(R / "m2_zoo_final.json"))
print("ALL DONE", flush=True)
