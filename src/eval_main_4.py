#!/usr/bin/env python
"""Table 1 evaluation + ablations + gate sensitivity + paired statistics, from cached main-benchmark forecasts.
All mixture / metric computation runs on the GPU."""
import os, sys, json, time
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import *
import gpu_eval as GE

ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("DHTTI_CACHE", os.path.join(ROOT, "cache")); OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
MODELS4 = MODELS3 + ["sundial"]
MET = ["crps24", "mae24", "rmse24", "crps96", "mae96", "rmse96"]
T0 = time.time()

def mixw(q1, q2, w): return GE.mix_cdf(q1, q2, GE.T(w))

def methods_for(Z, F, scen):
    q1 = GE.T(Z[f"{scen}__qraw"]); q2 = GE.T(Z[f"{scen}__qh2"]); Y = GE.T(Z[f"{scen}__y"])
    sig = GE.T(F.sigma.values)
    n = len(F)
    gate = F.gate.values.astype(bool)
    wp = np.where(gate, F.p_prior.values, 1.0)   # p_prior already 1 when gate off
    out = {}
    def add(name, p, q): out[name] = GE.metrics(p, q, Y, sig)
    add("Raw(H1)", GE.T(Z[f"{scen}__praw"]), q1)
    add("CleanMedian(H2)", GE.T(Z[f"{scen}__ph2"]), q2)
    add("Hampel", GE.T(Z[f"{scen}__phampel"]), GE.T(Z[f"{scen}__qhampel"]))
    add("LinearInterp", GE.T(Z[f"{scen}__plin"]), GE.T(Z[f"{scen}__qlin"]))
    add("Credal-TTA", GE.T(Z[f"{scen}__pcred"]), GE.T(Z[f"{scen}__qcred"]))
    wh = np.where(wp >= 0.5, 1.0, 0.0)
    qh = mixw(q1, q2, wh); add("HardSwitch", GE.median_of(qh), qh)
    wt = GE.T(wp)
    qm = wt[:, None, None] * q1 + (1 - wt)[:, None, None] * q2
    add("DH-TTI-Mean", GE.median_of(qm), qm)
    q5 = mixw(q1, q2, np.full(n, 0.5)); add("DHTTI-Mix(0.5)", GE.median_of(q5), q5)
    qd = mixw(q1, q2, wp); add("DH-TTI", GE.median_of(qd), qd)
    orc = GE.oracle(q1, q2, Y, sig)
    out["Oracle"] = {k: orc[k] for k in MET}
    # ablations
    abl = {}
    wng = F.p_if_gated.values.astype(float)
    q = mixw(q1, q2, wng); abl["DH-TTI w/o Gate"] = GE.metrics(GE.median_of(q), q, Y, sig)
    wm = np.where(gate, F.p_morph.values, 1.0)
    q = mixw(q1, q2, wm); abl["DH-TTI w/o Cross-channel coherence"] = GE.metrics(GE.median_of(q), q, Y, sig)
    wc = np.where(gate, F.p_coh.values, 1.0)
    q = mixw(q1, q2, wc); abl["DH-TTI w/o Morphology prior"] = GE.metrics(GE.median_of(q), q, Y, sig)
    abl["HardSwitch (binary prior)"] = out["HardSwitch"]
    abl["DH-TTI-Mean (quantile averaging)"] = out["DH-TTI-Mean"]
    abl["DH-TTI (full)"] = out["DH-TTI"]
    return out, abl, wp

rows = []; arows = []; diag = []
for mdl in MODELS4:
    for ds in DATASETS6:
        Z = np.load(os.path.join(CACHE, f"main_cache_{mdl}_{ds}.npz"))
        FA = pd.read_csv(os.path.join(CACHE, f"main_feats_{mdl}_{ds}.csv"))
        for scen in SCEN:
            F = FA[FA.scenario == scen].reset_index(drop=True)
            out, abl, wp = methods_for(Z, F, scen)
            base = pd.DataFrame(dict(model=mdl, dataset=ds, scenario=scen, window=F.window.values, ch=F.ch.values))
            for nm, mm in out.items():
                b = base.copy(); b["method"] = nm
                for k in MET: b[k] = mm[k]
                rows.append(b)
            for nm, mm in abl.items():
                b = base.copy(); b["ablation"] = nm
                for k in MET: b[k] = mm[k]
                arows.append(b)
            d = base.copy(); d["gate"] = F.gate.values; d["p_prior"] = wp; d["n_nb"] = F.n_nb.values; d["tag"] = F.tag.values
            d["flat"] = F.h2_or_flat.values; d["h2_trig"] = F.h2_trig.values
            diag.append(d)
PW = pd.concat(rows, ignore_index=True); AB = pd.concat(arows, ignore_index=True); DG = pd.concat(diag, ignore_index=True)
print("eval main done", time.time() - T0, flush=True)

def agg(df, keys, methods_col="method"):
    """window-mean within (model,dataset), then macro-average over the grouping keys."""
    g = df.groupby([methods_col, "model", "dataset"] + keys)[MET].mean().reset_index()
    return g

cell = agg(PW, ["scenario"])
cell.to_csv(os.path.join(OUT, "table1_per_model_dataset_4models.csv"), index=False)
macro = cell.groupby(["scenario", "method"])[MET].mean().reset_index()
# summary rows
def add_summary(cell):
    parts = []
    f = cell[cell.scenario.isin(FAULTS)].groupby(["method", "model", "dataset"])[MET].mean().reset_index(); f["scenario"] = "FAULT_MEAN(5)"
    a = cell.groupby(["method", "model", "dataset"])[MET].mean().reset_index(); a["scenario"] = "ALL9_MEAN"
    return pd.concat([f, a])
summ = add_summary(cell)
summ_macro = summ.groupby(["scenario", "method"])[MET].mean().reset_index()
macro_all = pd.concat([macro, summ_macro], ignore_index=True)
macro_all.to_csv(os.path.join(OUT, "table1_macro_4models.csv"), index=False)
cell.groupby(["scenario", "method", "model"])[MET].mean().reset_index().to_csv(os.path.join(OUT, "table1_per_model_4models.csv"), index=False)
cell.groupby(["scenario", "method", "dataset"])[MET].mean().reset_index().to_csv(os.path.join(OUT, "table1_per_dataset_4models.csv"), index=False)
# relative change vs Raw
raw = macro_all[macro_all.method == "Raw(H1)"].set_index("scenario")
rel = macro_all.copy()
for k in MET: rel[k + "_vs_raw_pct"] = 100 * (rel[k] / rel.scenario.map(raw[k]) - 1)
rel.to_csv(os.path.join(OUT, "table1_macro_with_rel_4models.csv"), index=False)

# ---------------- ablations
acell = AB.groupby(["ablation", "model", "dataset", "scenario"])[MET].mean().reset_index()
acell.to_csv(os.path.join(OUT, "table4_ablation_per_model_dataset_4models.csv"), index=False)
am = acell.groupby(["scenario", "ablation"])[MET].mean().reset_index()
af = acell[acell.scenario.isin(FAULTS)].groupby(["ablation", "model", "dataset"])[MET].mean().reset_index(); af["scenario"] = "FAULT_MEAN(5)"
aa = acell.groupby(["ablation", "model", "dataset"])[MET].mean().reset_index(); aa["scenario"] = "ALL9_MEAN"
am = pd.concat([am, pd.concat([af, aa]).groupby(["scenario", "ablation"])[MET].mean().reset_index()], ignore_index=True)
am.to_csv(os.path.join(OUT, "table4_ablation_macro_4models.csv"), index=False)

# ---------------- diagnostics: gate trigger, prior, flat detection
dg = DG.groupby(["dataset", "scenario"])[["gate", "flat", "h2_trig", "p_prior"]].mean().reset_index()
dg.to_csv(os.path.join(OUT, "diag_gate_prior_by_dataset_4models.csv"), index=False)
DG.groupby(["scenario", "tag"]).size().rename("n").reset_index().to_csv(os.path.join(OUT, "diag_prior_tags_4models.csv"), index=False)

# ---------------- paired statistics: DH-TTI vs baselines, per (model, dataset, window) units
COMP = ["Raw(H1)", "CleanMedian(H2)", "Credal-TTA", "DHTTI-Mix(0.5)"]
rng = np.random.default_rng(0)
def paired_stats(df, scen_list, label):
    res = []
    sub = df[df.scenario.isin(scen_list)]
    # average over the scenarios in the list within each window unit so each unit appears once
    piv = sub.groupby(["model", "dataset", "window", "method"])[["crps24", "mae24"]].mean().reset_index()
    for met in ("crps24", "mae24"):
        w = piv.pivot_table(index=["model", "dataset", "window"], columns="method", values=met)
        for b in COMP:
            d = (w["DH-TTI"] - w[b]).dropna().values
            try:
                p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
            except Exception:
                p = np.nan
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            lo, hi = np.quantile(bs, [0.025, 0.975])
            res.append(dict(scope=label, metric=met, baseline=b, n_pairs=len(d), mean_DHTTI=float(w["DH-TTI"].mean()), mean_baseline=float(w[b].mean()),
                            mean_diff=float(d.mean()), rel_diff_pct=float(100 * (w["DH-TTI"].mean() / w[b].mean() - 1)),
                            ci95_low=float(lo), ci95_high=float(hi), wilcoxon_p=p,
                            win_rate=float(np.mean(d < 0)), tie_rate=float(np.mean(d == 0))))
    return res
stats = []
for scen in SCEN: stats += paired_stats(PW, [scen], scen)
stats += paired_stats(PW, FAULTS, "FAULT_MEAN(5)")
stats += paired_stats(PW, SCEN, "ALL9_MEAN")
ST = pd.DataFrame(stats); ST.to_csv(os.path.join(OUT, "stats_paired_wilcoxon_bootstrap_4models.csv"), index=False)
# per-model stats on ALL9 and faults
stats_m = []
for mdl in MODELS4:
    for lab, sl in (("ALL9_MEAN", SCEN), ("FAULT_MEAN(5)", FAULTS)):
        for r in paired_stats(PW[PW.model == mdl], sl, lab): r["model"] = mdl; stats_m.append(r)
for ds in DATASETS6:
    for lab, sl in (("ALL9_MEAN", SCEN), ("FAULT_MEAN(5)", FAULTS)):
        for r in paired_stats(PW[PW.dataset == ds], sl, lab): r["dataset"] = ds; stats_m.append(r)
# fix labeling: rows have either model or dataset
pdm = pd.DataFrame(stats_m)
pdm.to_csv(os.path.join(OUT, "stats_paired_by_model_or_dataset_4models.csv"), index=False)
PW.to_csv(os.path.join(OUT, "main_per_window_4models.csv.gz"), index=False, compression="gzip")
print("main eval finished", time.time() - T0, flush=True)
