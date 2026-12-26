#!/usr/bin/env python
"""Evaluation of the real unmodified external benchmark. Overall + naturally occurring fault / anomaly subsets,
paired Wilcoxon tests and bootstrap CIs."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dhtti as D
from common import *
import gpu_eval as GE
from run_stress import STRIDE
def traj_weights(g, l1, l2, eta=None, xi=None):
    K = len(g); gate = g.gate.values.astype(bool); pr = g.p_prior.values.astype(float)
    out = {k: np.ones(K) for k in ("prior", "online", "full_logodds", "full_anchor")}
    fs_on = D.FixedShare(eta, xi); fs_an = D.FixedShare(eta, xi); active = False
    for k in range(K):
        if k >= 1:
            fs_on.update(l1[k-1], l2[k-1]); fs_an.update(l1[k-1], l2[k-1])
        if not gate[k]:
            fs_on.p = 0.5; fs_an.p = 0.5; active = False; continue
        p_prior = pr[k]
        if not active:
            fs_an.p = p_prior; fs_on.p = 0.5; active = True
        out["prior"][k] = p_prior; out["online"][k] = fs_on.p
        out["full_logodds"][k] = D.combine(p_prior, fs_on.p); out["full_anchor"][k] = fs_an.p
    return out

ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("DHTTI_CACHE", os.path.join(ROOT, "cache")); OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
MET = ["crps24", "mae24", "rmse24", "crps96", "mae96", "rmse96"]
MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["chronos2", "timesfm25", "boltbase", "sundial"]
EXTDS = ["AirQualityUCI", "SKAB"]
def mixw(q1, q2, w): return GE.mix_cdf(q1, q2, GE.T(w))

rows = []
for mdl in MODELS:
    for ds in EXTDS:
        Z = np.load(os.path.join(CACHE, f"ext_cache_{mdl}_{ds}.npz"))
        F = pd.read_csv(os.path.join(CACHE, f"ext_feats_{mdl}_{ds}.csv")).reset_index(drop=True)
        q1 = GE.T(Z["qraw"]); q2 = GE.T(Z["qh2"]); Y = GE.T(Z["y"]); sig = GE.T(F.sigma.values)
        n = len(F)
        cr1 = (GE.crps_per_step(q1, Y)[:, :STRIDE].mean(1) / sig).cpu().numpy()
        cr2 = (GE.crps_per_step(q2, Y)[:, :STRIDE].mean(1) / sig).cpu().numpy()
        l1 = cr1 / (1 + cr1); l2 = cr2 / (1 + cr2)
        Wd = {k: np.ones(n) for k in ("prior", "online", "full_logodds", "full_anchor")}
        for ti, g in F.groupby("traj"):
            g = g.sort_values("k"); ix = g.index.values
            o = traj_weights(g, l1[ix], l2[ix])
            for k in Wd: Wd[k][ix] = o[k]
        wp = np.where(F.gate.values.astype(bool), F.p_prior.values, 1.0)
        assert np.allclose(wp, Wd["prior"]), "prior mismatch"
        out = {}
        def add(name, p, q): out[name] = GE.metrics(p, q, Y, sig)
        add("Raw(H1)", GE.T(Z["praw"]), q1)
        add("CleanMedian(H2)", GE.T(Z["ph2"]), q2)
        add("Hampel", GE.T(Z["phampel"]), GE.T(Z["qhampel"]))
        add("LinearInterp", GE.T(Z["plin"]), GE.T(Z["qlin"]))
        add("Credal-TTA", GE.T(Z["pcred"]), GE.T(Z["qcred"]))
        q5 = mixw(q1, q2, np.full(n, 0.5)); add("DHTTI-Mix(0.5)", GE.median_of(q5), q5)
        for k, nm in (("prior", "DH-TTI(Prior-only)"), ("full_anchor", "DH-TTI(Full-anchor)"), ("full_logodds", "DH-TTI(Full-logodds)")):
            qq = mixw(q1, q2, Wd[k]); add(nm, GE.median_of(qq), qq)
        orc = GE.oracle(q1, q2, Y, sig); out["Oracle"] = {k: orc[k] for k in MET}
        # subsets
        js_thr = F.groupby("ch").jump_score.transform(lambda s: s.quantile(0.90))
        F["nat_jump"] = F.jump_score >= js_thr
        if ds == "AirQualityUCI":
            F["nat_fault"] = F.sentinel_tail.astype(bool)
        else:
            F["nat_fault"] = F.label_tail.fillna(0) > 0
            F["nat_fault_fut"] = F.label_fut24.fillna(0) > 0
        base = F[["model", "dataset", "series", "traj", "ch", "k", "origin", "gate", "nat_jump", "nat_fault"] + (["nat_fault_fut"] if ds == "SKAB" else [])].copy()
        base["window"] = np.arange(n)
        for nm, mm in out.items():
            b = base.copy(); b["method"] = nm
            for kk in MET: b[kk] = mm[kk]
            rows.append(b)
        print(mdl, ds, "n", n, "gate rate", round(F.gate.mean(), 3), "nat_fault", int(F.nat_fault.sum()), flush=True)
PW = pd.concat(rows, ignore_index=True)
PW.to_csv(os.path.join(OUT, "ext_per_window_4models.csv.gz"), index=False, compression="gzip")

subs = {"ALL": lambda d: np.ones(len(d), bool), "natural_fault_or_anomaly_tail": lambda d: d.nat_fault.values.astype(bool),
        "natural_top10pct_jump": lambda d: d.nat_jump.values.astype(bool), "gate_fired": lambda d: d.gate.values.astype(bool)}
res = []
for ds in EXTDS + ["POOLED"]:
    dd = PW if ds == "POOLED" else PW[PW.dataset == ds]
    ss = dict(subs)
    if ds == "SKAB": ss["labeled_anomaly_in_next24"] = lambda d: d.nat_fault_fut.fillna(0).values > 0
    for sn, fn in ss.items():
        s = dd[fn(dd)]
        if len(s) == 0: continue
        # macro: mean within (model, dataset), then across
        cell = s.groupby(["method", "model", "dataset"])[MET].mean().reset_index()
        m = cell.groupby("method")[MET].mean().reset_index()
        m["dataset"] = ds; m["subset"] = sn; m["n_windows_per_model"] = s[s.method == "Raw(H1)"].groupby("model").size().mean()
        res.append(m)
T6 = pd.concat(res, ignore_index=True)
raw = T6[T6.method == "Raw(H1)"].set_index(["dataset", "subset"])
for k in ("crps24", "mae24"):
    T6[k + "_vs_raw_pct"] = [100 * (r[k] / raw.loc[(r.dataset, r.subset), k] - 1) for _, r in T6.iterrows()]
cols = ["dataset", "subset", "method", "n_windows_per_model", "crps24", "mae24", "crps96", "mae96", "crps24_vs_raw_pct", "mae24_vs_raw_pct"]
T6[cols].to_csv(os.path.join(OUT, "table6_real_external_4models.csv"), index=False)

rng = np.random.default_rng(0)
COMP = ["Raw(H1)", "CleanMedian(H2)", "Hampel", "LinearInterp", "Credal-TTA", "DHTTI-Mix(0.5)", "DH-TTI(Prior-only)"]
stats = []
for ds in EXTDS + ["POOLED"]:
    dd = PW if ds == "POOLED" else PW[PW.dataset == ds]
    ss = dict(subs)
    if ds == "SKAB": ss["labeled_anomaly_in_next24"] = lambda d: d.nat_fault_fut.fillna(0).values > 0
    for sn, fn in ss.items():
        s = dd[fn(dd)]
        if len(s) == 0: continue
        for ours in ("DH-TTI(Full-anchor)", "DH-TTI(Prior-only)"):
            for met in ("crps24", "mae24"):
                w = s.pivot_table(index=["model", "dataset", "window"], columns="method", values=met)
                for b in COMP:
                    if b == ours: continue
                    d = (w[ours] - w[b]).dropna().values
                    if len(d) < 5: continue
                    p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
                    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                    lo, hi = np.quantile(bs, [0.025, 0.975])
                    stats.append(dict(dataset=ds, subset=sn, metric=met, method=ours, baseline=b, n_pairs=len(d), mean_method=float(w[ours].mean()),
                                      mean_baseline=float(w[b].mean()), mean_diff=float(d.mean()), rel_diff_pct=float(100 * (w[ours].mean() / w[b].mean() - 1)),
                                      ci95_low=float(lo), ci95_high=float(hi), wilcoxon_p=p, win_rate=float(np.mean(d < 0)), tie_rate=float(np.mean(d == 0))))
ST = pd.DataFrame(stats); ST.to_csv(os.path.join(OUT, "table6_real_external_stats_4models.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(T6[cols].round(4).to_string())
print(ST[(ST.metric == "crps24")][["dataset", "subset", "method", "baseline", "n_pairs", "rel_diff_pct", "wilcoxon_p", "win_rate"]].round(5).to_string())
