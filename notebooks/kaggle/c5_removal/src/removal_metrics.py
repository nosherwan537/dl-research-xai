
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
