#!/usr/bin/env python
"""Table 7: dense (3x) test-window validation over the 4 models, paired Wilcoxon and Diebold-Mariano tests.
Same computation as eval_dense.py, only the model list is extended and outputs carry the _4models suffix."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, norm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import gpu_eval as GE

ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("DHTTI_CACHE", os.path.join(ROOT, "cache")); OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
MET = ["crps24", "mae24", "rmse24", "crps96", "mae96", "rmse96"]
DENSE_SCEN = ["clean", "dropout12", "offset8", "regime8_sync", "regime8_partial", "real_jump"]
MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["chronos2", "timesfm25", "boltbase", "sundial"]

def mixw(q1, q2, w): return GE.mix_cdf(q1, q2, GE.T(w))

def methods_for(Z, F, scen):
    q1 = GE.T(Z[f"{scen}__qraw"]); q2 = GE.T(Z[f"{scen}__qh2"]); Y = GE.T(Z[f"{scen}__y"]); sig = GE.T(F.sigma.values)
    n = len(F); wp = np.where(F.gate.values.astype(bool), F.p_prior.values, 1.0)
    out = {}
    def add(name, p, q): out[name] = GE.metrics(p, q, Y, sig)
    add("Raw(H1)", GE.T(Z[f"{scen}__praw"]), q1)
    add("CleanMedian(H2)", GE.T(Z[f"{scen}__ph2"]), q2)
    add("Hampel", GE.T(Z[f"{scen}__phampel"]), GE.T(Z[f"{scen}__qhampel"]))
    add("LinearInterp", GE.T(Z[f"{scen}__plin"]), GE.T(Z[f"{scen}__qlin"]))
    add("Credal-TTA", GE.T(Z[f"{scen}__pcred"]), GE.T(Z[f"{scen}__qcred"]))
    q5 = mixw(q1, q2, np.full(n, 0.5)); add("DHTTI-Mix(0.5)", GE.median_of(q5), q5)
    qd = mixw(q1, q2, wp); add("DH-TTI", GE.median_of(qd), qd)
    orc = GE.oracle(q1, q2, Y, sig); out["Oracle"] = {k: orc[k] for k in MET}
    return out

rows = []
for mdl in MODELS:
    for ds in CORE4:
        Z = np.load(os.path.join(CACHE, f"dense_cache_{mdl}_{ds}.npz"))
        FA = pd.read_csv(os.path.join(CACHE, f"dense_feats_{mdl}_{ds}.csv"))
        for scen in DENSE_SCEN:
            F = FA[FA.scenario == scen].reset_index(drop=True)
            out = methods_for(Z, F, scen)
            base = pd.DataFrame(dict(model=mdl, dataset=ds, scenario=scen, window=F.window.values, ch=F.ch.values, origin=F.origin.values))
            for nm, mm in out.items():
                b = base.copy(); b["method"] = nm
                for k in MET: b[k] = mm[k]
                rows.append(b)
PW = pd.concat(rows, ignore_index=True)
PW.to_csv(os.path.join(OUT, "dense_per_window_4models.csv.gz"), index=False, compression="gzip")
cell = PW.groupby(["method", "model", "dataset", "scenario"])[MET].mean().reset_index()
macro = cell.groupby(["scenario", "method"])[MET].mean().reset_index()
fa = cell[cell.scenario.isin(["dropout12", "offset8"])].groupby(["method", "model", "dataset"])[MET].mean().reset_index(); fa["scenario"] = "FAULT_MEAN(2)"
al = cell.groupby(["method", "model", "dataset"])[MET].mean().reset_index(); al["scenario"] = "ALL6_MEAN"
macro = pd.concat([macro, pd.concat([fa, al]).groupby(["scenario", "method"])[MET].mean().reset_index()], ignore_index=True)
raw = macro[macro.method == "Raw(H1)"].set_index("scenario")
for k in ("crps24", "mae24"):
    macro[k + "_vs_raw_pct"] = 100 * (macro[k] / macro.scenario.map(raw[k]) - 1)
cnt = PW[PW.method == "Raw(H1)"].groupby(["model", "dataset", "scenario"]).size().rename("n_windows").reset_index()
print(cnt.pivot_table(index=["model", "dataset"], columns="scenario", values="n_windows"))

def nw_lrv(d, L):
    d = d - d.mean(); n = len(d)
    s = np.dot(d, d) / n
    for k in range(1, L + 1):
        g = np.dot(d[k:], d[:-k]) / n
        s += 2 * (1 - k / (L + 1)) * g
    return max(s, 1e-18)

def dm_test(df, met, base, lag_mult=1):
    a = df[df.method == "DH-TTI"].sort_values(["model", "dataset", "ch", "origin"])
    b = df[df.method == base].sort_values(["model", "dataset", "ch", "origin"])
    d_all = b[met].values - a[met].values
    num = 0.0; var = 0.0; n = 0
    tmp = a[["model", "dataset", "ch", "origin"]].copy(); tmp["d"] = d_all
    for _, g in tmp.groupby(["model", "dataset", "ch"]):
        d = g.d.values; m = len(d)
        if m < 3: continue
        og = np.diff(np.sort(g.origin.values)); step = np.median(og) if len(og) else 1
        L = int(max(0, np.ceil(96 / max(step, 1)) - 1)) * lag_mult
        L = min(L, m - 2)
        num += d.sum(); var += m * nw_lrv(d, L); n += m
    dm = (num / n) / np.sqrt(var / n ** 2)
    p = 2 * (1 - norm.cdf(abs(dm)))
    return float(dm), float(p), int(n)

rng = np.random.default_rng(0)
COMP = ["Raw(H1)", "CleanMedian(H2)", "Hampel", "LinearInterp", "Credal-TTA", "DHTTI-Mix(0.5)"]
stats = []
scopes = [(s, [s]) for s in DENSE_SCEN] + [("FAULT_MEAN(2)", ["dropout12", "offset8"]), ("ALL6_MEAN", DENSE_SCEN)]
for lab, sl in scopes:
    sub = PW[PW.scenario.isin(sl)]
    piv_units = sub.groupby(["model", "dataset", "window", "method"])[["crps24", "mae24"]].mean().reset_index()
    for met in ("crps24", "mae24"):
        w = piv_units.pivot_table(index=["model", "dataset", "window"], columns="method", values=met)
        for b in COMP:
            d = (w["DH-TTI"] - w[b]).dropna().values
            p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            lo, hi = np.quantile(bs, [0.025, 0.975])
            dm, dmp, ndm = dm_test(sub, met, b)
            stats.append(dict(scope=lab, metric=met, baseline=b, n_pairs=len(d), mean_DHTTI=float(w["DH-TTI"].mean()), mean_baseline=float(w[b].mean()),
                              mean_diff=float(d.mean()), rel_diff_pct=float(100 * (w["DH-TTI"].mean() / w[b].mean() - 1)),
                              ci95_low=float(lo), ci95_high=float(hi), wilcoxon_p=p, dm_stat=dm, dm_p=dmp,
                              win_rate=float(np.mean(d < 0)), tie_rate=float(np.mean(d == 0))))
ST = pd.DataFrame(stats)
macro.to_csv(os.path.join(OUT, "table7_dense_validation_4models.csv"), index=False)
ST.to_csv(os.path.join(OUT, "table7_dense_stats_4models.csv"), index=False)
cell.to_csv(os.path.join(OUT, "table7_dense_per_model_dataset_4models.csv"), index=False)
print("models:", sorted(cell.model.unique()))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(macro[["scenario", "method", "crps24", "mae24", "crps96", "mae96", "crps24_vs_raw_pct"]].round(4).to_string())
print(ST[["scope", "metric", "baseline", "n_pairs", "rel_diff_pct", "ci95_low", "ci95_high", "wilcoxon_p", "dm_stat", "dm_p", "win_rate"]].round(5).to_string())
