"""Generate c5_removal.py (the red-square REMOVAL test) from the tested C5 WP-C source.

Usage (repo root): python3 notebooks/kaggle/c5_removal/src/make_removal.py && python3 notebooks/kaggle/c5_removal/src/build_notebook.py

The C5 WP-C source (notebooks/kaggle/c5_wpc/src/c5_wpc.py) is kept up to its metric helpers ("metric unit checks
passed"), i.e. setup, data, zoo, oracle, ACE, DiME, FastDiME, eval set, chunked multi-GPU scheduler and the statistics
helpers, with these patches:
  * header and WORK_DIR;
  * a new input set `marked_pm`: eval faces with the red square pasted, kept only where `planted_marker` says "smiling";
  * negated guides (`<clf>_neg`, logit x -1), so every method explains towards "not smiling" / "no marker";
  * the WP-C arms are replaced by the removal arms (FastDiME with C2's λ_c escalation, official ACE, DiME);
  * new removal metrics, figure, gate and run summary appended.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "c5_wpc" / "src" / "c5_wpc.py"
DST = HERE / "c5_removal.py"

s = SRC.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:120])
    s = s.replace(old, new)


# ---------------------------------------------------------------- header
head_end = s.index("# %% [markdown]\n# ## 1. Setup")
s = '''# %% [markdown]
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

''' + s[head_end:]

rep('"/kaggle/working" if ON_KAGGLE else "kaggle_working_c5wpc"', '"/kaggle/working" if ON_KAGGLE else "kaggle_working_c5rm"')
rep('"/tmp/c5_cache" if ON_KAGGLE', '"/tmp/c5rm_cache" if ON_KAGGLE')

# ---------------------------------------------------------------- config: removal sizes
rep("    n_ace_max: int = 250               # C5: extension targets\n",
    "    n_ace_max: int = 250               # C5: extension targets\n"
    "    rm_n_fd: int = 100                 # removal test: faces per arm (FastDiME / ACE / DiME)\n"
    "    rm_n_ace: int = 60\n"
    "    rm_n_dime: int = 24\n")
rep("            self.n_eval_max, self.n_ace_max, self.n_dime_max, self.abl_n = 8, 8, 6, 4\n",
    "            self.n_eval_max, self.n_ace_max, self.n_dime_max, self.abl_n = 8, 8, 6, 4\n"
    "            self.rm_n_fd, self.rm_n_ace, self.rm_n_dime = 6, 4, 3\n")

# ---------------------------------------------------------------- new input set + negated guides (new cell after the eval cell)
rep('\n# %%\nwith timed("fastdime: load C2 CFs"):',
    '''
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
with timed("fastdime: load C2 CFs"):''')

# ---------------------------------------------------------------- family: fdrm is FastDiME
rep('    return "ace" if method in ACE_LIKE else ("fd" if method in FD_FIXED else method)',
    '    return "ace" if method in ACE_LIKE else ("fd" if (method in FD_FIXED or method == "fdrm") else method)')

# ---------------------------------------------------------------- arms: replace the WP-C arm list
a0 = s.index('T1_ARMS = ["baseline_s0"')
a1 = s.index('log(f"{len(ARMS)} arms defined; ablation methods {ABL_METHODS}")')
s = s[:a0] + '''T1_ARMS = []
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


''' + s[a1:]

# cache metadata: FastDiME escalation / stream
rep('''    if a.get("fd_scale") is not None:
        params["fd_scale"] = a["fd_scale"]
''', '''    if a.get("fd_scale") is not None:
        params["fd_scale"] = a["fd_scale"]
    if a["method"] == "fdrm":
        params["fd_escalation"] = list(cfg.classifier_scales) if a["kind"] == "guided" else None
        params["fd_stream"] = a.get("fd_stream")
''')
# generation dispatch
rep('''    if family(a["method"]) == "fd":
        cf = fd_generate(''', '''    if a["method"] == "fdrm":
        return fd_rm_chunk(a, G, clf, X, ids)
    if family(a["method"]) == "fd":
        cf = fd_generate(''')
# sizes
rep('''    N_ABL = min(cfg.abl_n, len(EVAL_IDS))
''', '''    N_ABL = min(cfg.abl_n, len(EVAL_IDS))
    N_RM = {"rm_fd": min(cfg.rm_n_fd, len(RM_IDS)), "rm_ace": min(cfg.rm_n_ace, len(RM_IDS)),
            "rm_dime": min(cfg.rm_n_dime, len(RM_IDS))}
''')
rep('''        return {"ace": N_ACE, "dime": N_DIME, "abl": N_ABL}[a["n_spec"]]''',
    '''        return {"ace": N_ACE, "dime": N_DIME, "abl": N_ABL, **N_RM}[a["n_spec"]]''')
rep('''    PILOT.update(window_s=round(window), n_workers=N_W, n_ace=N_ACE, n_dime=N_DIME, n_abl=N_ABL,''',
    '''    PILOT.update(window_s=round(window), n_workers=N_W, n_rm=N_RM,''')

# ---------------------------------------------------------------- cut after the metric helpers, append the removal analysis
cut = s.index('print("metric unit checks passed")\n') + len('print("metric unit checks passed")\n')
s = s[:cut] + (HERE / "removal_metrics.py").read_text()
DST.write_text(s)
print(f"wrote {DST} ({len(s.splitlines())} lines)")
