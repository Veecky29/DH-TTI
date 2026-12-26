#!/usr/bin/env python
"""Tables 2 (stress), 3 (severity), 4 (stress ablations, gate sensitivity, Fixed-Share grid). GPU evaluation from caches."""
import os, sys, time, itertools
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import *
import gpu_eval as GE
from run_stress import STRIDE, clean_target_matrix

ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("DHTTI_CACHE", os.path.join(ROOT, "cache")); OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
MODELS4 = MODELS3 + ["sundial"]
MET = ["crps24", "mae24", "rmse24", "crps96", "mae96", "rmse96"]
T0 = time.time()
def mixw(q1, q2, w): return GE.mix_cdf(q1, q2, GE.T(w))

# ===================================================================== stress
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

srows = []; grows = []; wrows = []
ETA = [0.5, 1.0, 3.0, 5.0, 10.0]; XI = [0.02, 0.05, 0.10, 0.20, 0.40]
for mdl in MODELS4:
    for ds in CORE4:
        Z = np.load(os.path.join(CACHE, f"stress_cache_{mdl}_{ds}.npz"))
        F = pd.read_csv(os.path.join(CACHE, f"stress_feats_{mdl}_{ds}.csv")).reset_index(drop=True)
        q1 = GE.T(Z["qraw"]); q2 = GE.T(Z["qh2"]); sig = GE.T(F.sigma.values)
        Yobs = GE.T(Z["y"])   # observed (possibly fault-corrupted) readings, consumed by the causal online update
        # evaluation target: fault-free, shift-preserving ground truth (simulated sensor faults removed)
        Y = GE.T(Z["y_clean"] if "y_clean" in Z.files else clean_target_matrix(ds, F, Z["y"]))
        sgn = F.sigma.values
        cr1 = (GE.crps_per_step(q1, Yobs)[:, :STRIDE].mean(1) / sig).cpu().numpy()
        cr2 = (GE.crps_per_step(q2, Yobs)[:, :STRIDE].mean(1) / sig).cpu().numpy()
        l1 = cr1 / (1 + cr1); l2 = cr2 / (1 + cr2)
        groups = [(ti, g.sort_values("k")) for ti, g in F.groupby("traj")]
        def all_weights(eta=None, xi=None):
            Wd = {k: np.ones(len(F)) for k in ("prior", "online", "full_logodds", "full_anchor")}
            for ti, g in groups:
                ix = g.index.values; o = traj_weights(g, l1[ix], l2[ix], eta, xi)
                for k in Wd: Wd[k][ix] = o[k]
            return Wd
        Wd = all_weights()
        methods = {"Raw(H1)": (GE.T(Z["praw"]), q1), "CleanMedian(H2)": (GE.T(Z["ph2"]), q2), "Credal-TTA": (GE.T(Z["pcred"]), GE.T(Z["qcred"]))}
        names = {"prior": "DH-TTI(Prior-only)", "online": "DH-TTI(Online-only)", "full_logodds": "DH-TTI(Full-logodds)", "full_anchor": "DH-TTI(Full-anchor)"}
        for k, nm in names.items():
            qq = mixw(q1, q2, Wd[k]); methods[nm] = (GE.median_of(qq), qq)
        base = F[["model", "dataset", "scenario", "traj", "start_id", "ch", "k", "rel", "phase", "gate", "p_prior"]].copy()
        for nm, (pp, qq) in methods.items():
            mm = GE.metrics(pp, qq, Y, sig); b = base.copy(); b["method"] = nm
            for kk in MET: b[kk] = mm[kk]
            srows.append(b)
        orc = GE.oracle(q1, q2, Y, sig); b = base.copy(); b["method"] = "Oracle"
        for kk in MET: b[kk] = orc[kk]
        srows.append(b)
        bb = base.copy()
        for k in Wd: bb["w_" + k] = Wd[k]
        wrows.append(bb)
        # Fixed-Share grid
        for eta, xi in itertools.product(ETA, XI):
            Wg = all_weights(eta, xi)
            for k in ("online", "full_logodds", "full_anchor"):
                qq = mixw(q1, q2, Wg[k]); mm = GE.metrics(GE.median_of(qq), qq, Y, sig)
                b = base[["model", "dataset", "scenario", "phase"]].copy(); b["variant"] = names[k]; b["eta"] = eta; b["xi"] = xi
                b["crps24"] = mm["crps24"]; b["mae24"] = mm["mae24"]; grows.append(b)
SW = pd.concat(srows, ignore_index=True)
SW.to_csv(os.path.join(OUT, "stress_per_window_4models.csv.gz"), index=False, compression="gzip")
pd.concat(wrows, ignore_index=True).to_csv(os.path.join(OUT, "stress_weights_4models.csv.gz"), index=False, compression="gzip")
cell = SW.groupby(["method", "model", "dataset", "scenario", "phase"])[MET].mean().reset_index()
cell.to_csv(os.path.join(OUT, "table2_per_model_dataset_4models.csv"), index=False)
cell.groupby(["scenario", "phase", "method"])[MET].mean().reset_index().to_csv(os.path.join(OUT, "table2_macro_by_phase_4models.csv"), index=False)
# overall per scenario (all origins) and post-onset
ov = SW.groupby(["method", "model", "dataset", "scenario"])[MET].mean().reset_index().groupby(["scenario", "method"])[MET].mean().reset_index()
ov.to_csv(os.path.join(OUT, "table2_macro_overall_4models.csv"), index=False)
po = SW[SW.phase != "pre"].groupby(["method", "model", "dataset", "scenario"])[MET].mean().reset_index().groupby(["scenario", "method"])[MET].mean().reset_index()
po.to_csv(os.path.join(OUT, "table2_macro_post_onset_4models.csv"), index=False)
cell.groupby(["scenario", "phase", "method", "model"])[MET].mean().reset_index().to_csv(os.path.join(OUT, "table2_per_model_by_phase_4models.csv"), index=False)
# recovery trajectory: mean weight and CRPS by rel for regime8_solo_online
wt = pd.concat(wrows, ignore_index=True)
wt.groupby(["scenario", "rel"])[["w_prior", "w_online", "w_full_logodds", "w_full_anchor", "gate"]].mean().reset_index().to_csv(os.path.join(OUT, "stress_weight_trajectory_4models.csv"), index=False)
SW.groupby(["scenario", "rel", "method"])[["crps24"]].mean().reset_index().to_csv(os.path.join(OUT, "stress_crps_trajectory_4models.csv"), index=False)
GR = pd.concat(grows, ignore_index=True)
gc = GR.groupby(["variant", "eta", "xi", "model", "dataset", "scenario", "phase"])[["crps24", "mae24"]].mean().reset_index()
# macro over model/dataset, average over all phases excluding pre, plus overall
g_all = GR.groupby(["variant", "eta", "xi", "model", "dataset"])[["crps24", "mae24"]].mean().reset_index().groupby(["variant", "eta", "xi"])[["crps24", "mae24"]].mean().reset_index()
g_all.to_csv(os.path.join(OUT, "table4_fixedshare_grid_4models.csv"), index=False)
g_ph = GR.groupby(["variant", "eta", "xi", "model", "dataset", "scenario", "phase"])[["crps24"]].mean().reset_index().groupby(["variant", "eta", "xi", "scenario", "phase"])["crps24"].mean().reset_index()
g_ph.to_csv(os.path.join(OUT, "table4_fixedshare_grid_by_phase_4models.csv"), index=False)
print("stress eval done", time.time() - T0, flush=True)

# ===================================================================== severity sweep
MAGS = [2.0, 3.0, 5.0, 6.0]; SW_SCEN = ["spike_k1", "burst4", "offset8", "regime8_sync"]
wrows = []
for mdl in ["chronos2", "timesfm25"]:
    for ds in CORE4:
        Z = np.load(os.path.join(CACHE, f"sweep_cache_{mdl}_{ds}.npz"))
        FA = pd.read_csv(os.path.join(CACHE, f"sweep_feats_{mdl}_{ds}.csv"))
        for scen in SW_SCEN:
            for mag in MAGS:
                key = f"{scen}_m{mag:g}"
                F = FA[(FA.scenario == scen) & (FA.mag == mag)].reset_index(drop=True)
                q1 = GE.T(Z[f"{key}__qraw"]); q2 = GE.T(Z[f"{key}__qh2"]); Y = GE.T(Z[f"{key}__y"]); sig = GE.T(F.sigma.values)
                wp = np.where(F.gate.values.astype(bool), F.p_prior.values, 1.0)
                qd = mixw(q1, q2, wp)
                methods = {"Raw(H1)": (GE.T(Z[f"{key}__praw"]), q1), "CleanMedian(H2)": (GE.T(Z[f"{key}__ph2"]), q2),
                           "Credal-TTA": (GE.T(Z[f"{key}__pcred"]), GE.T(Z[f"{key}__qcred"])), "DH-TTI": (GE.median_of(qd), qd)}
                for nm, (pp, qq) in methods.items():
                    mm = GE.metrics(pp, qq, Y, sig)
                    wrows.append(pd.DataFrame(dict(model=mdl, dataset=ds, scenario=scen, mag=mag, method=nm, window=F.window.values, gate=F.gate.values, **{k: mm[k] for k in MET})))
                orc = GE.oracle(q1, q2, Y, sig)
                wrows.append(pd.DataFrame(dict(model=mdl, dataset=ds, scenario=scen, mag=mag, method="Oracle", window=F.window.values, gate=F.gate.values, **{k: orc[k] for k in MET})))
SS = pd.concat(wrows, ignore_index=True)
cell = SS.groupby(["method", "model", "dataset", "scenario", "mag"])[MET].mean().reset_index()
cell.to_csv(os.path.join(OUT, "table3_severity_per_model_dataset_4models.csv"), index=False)
cell.groupby(["scenario", "mag", "method"])[MET].mean().reset_index().to_csv(os.path.join(OUT, "table3_severity_macro_4models.csv"), index=False)
SS.groupby(["scenario", "mag", "dataset"])["gate"].mean().reset_index().to_csv(os.path.join(OUT, "table3_severity_gate_rate_4models.csv"), index=False)
print("sweep eval done", time.time() - T0, flush=True)

# ===================================================================== gate sensitivity (recompute causal gate/prior per gate_q; reuse cached forecasts)
QS = [0.85, 0.90, 0.95, 0.975]
grows = []
for ds in DATASETS6:
    P, period, tr_end, te_start, chans = panel_of(ds)
    R = D.train_corr(P, period, tr_end)
    items, period, _, _ = rp.build_windows(ds, NO_ORIGINS[ds], 0); N = len(items)
    for qq in QS:
        D.HP["gate_q"] = qq
        gate = D.Gate(P, period, tr_end, te_start, ref_fn)
        for scen in SCEN:
            rng = np.random.default_rng(1234); rng_nb = np.random.default_rng(777)
            for i in range(N):
                it = items[i]
                if scen == "real_jump" and not it["is_real_jump"]: continue
                c = chans.index(it["ch"]); t = it["origin"]
                x, y = inject_target(it["ctx"], it["fut"], scen, it["sigma"], rng)
                nb = D.neighbours(R, c); nbctx, _ = neighbour_contexts(P, t, nb, scen, rng_nb)
                fe = window_features(x, c, nbctx, nb, R, gate, period)
                grows.append(dict(dataset=ds, gate_q=qq, scenario=scen, window=i, gate=fe["gate"], p_if_gated=fe["p_if_gated"]))
D.HP["gate_q"] = 0.95
GS = pd.DataFrame(grows)
ev = []
for mdl in MODELS4:
    for ds in DATASETS6:
        Z = np.load(os.path.join(CACHE, f"main_cache_{mdl}_{ds}.npz"))
        FA = pd.read_csv(os.path.join(CACHE, f"main_feats_{mdl}_{ds}.csv"))
        for scen in SCEN:
            F = FA[FA.scenario == scen].reset_index(drop=True)
            q1 = GE.T(Z[f"{scen}__qraw"]); q2 = GE.T(Z[f"{scen}__qh2"]); Y = GE.T(Z[f"{scen}__y"]); sig = GE.T(F.sigma.values)
            for qq in QS:
                s = GS[(GS.dataset == ds) & (GS.scenario == scen) & (GS.gate_q == qq)].sort_values("window").reset_index(drop=True)
                assert (s.window.values == F.window.values).all()
                w = np.where(s.gate.values.astype(bool), s.p_if_gated.values, 1.0)
                q = mixw(q1, q2, w); mm = GE.metrics(GE.median_of(q), q, Y, sig)
                ev.append(pd.DataFrame(dict(model=mdl, dataset=ds, scenario=scen, gate_q=qq, window=F.window.values, gate=s.gate.values.astype(bool), crps24=mm["crps24"], mae24=mm["mae24"])))
EV = pd.concat(ev, ignore_index=True)
EV.to_csv(os.path.join(OUT, "gate_sens_per_window_4models.csv.gz"), index=False, compression="gzip")
cellg = EV.groupby(["gate_q", "model", "dataset", "scenario"])[["crps24", "mae24", "gate"]].mean().reset_index()
rows = []
for qq in QS:
    c = cellg[cellg.gate_q == qq]
    clean = c[c.scenario == "clean"]; 
    rows.append(dict(gate_q=qq,
        clean_crps24=clean.crps24.mean(), clean_gate_trigger_rate=clean.gate.mean(),
        fault_mean_crps24=c[c.scenario.isin(FAULTS)].groupby(["model", "dataset"]).crps24.mean().mean(),
        regime_sync_crps24=c[c.scenario == "regime8_sync"].crps24.mean(),
        regime_partial_crps24=c[c.scenario == "regime8_partial"].crps24.mean(),
        real_jump_crps24=c[c.scenario == "real_jump"].crps24.mean(),
        all9_mean_crps24=c.groupby(["model", "dataset"]).crps24.mean().mean(),
        fault_gate_trigger_rate=c[c.scenario.isin(FAULTS)].gate.mean()))
GT = pd.DataFrame(rows)
# clean degradation vs Raw
raw_clean = pd.read_csv(os.path.join(OUT, "table1_macro_4models.csv"))
rc = raw_clean[(raw_clean.scenario == "clean") & (raw_clean.method == "Raw(H1)")].crps24.values[0]
GT["clean_degradation_vs_raw_pct"] = 100 * (GT.clean_crps24 / rc - 1)
GT.to_csv(os.path.join(OUT, "table4_gate_sensitivity_4models.csv"), index=False)
cellg.to_csv(os.path.join(OUT, "table4_gate_sensitivity_cells_4models.csv"), index=False)
print("gate sens done", time.time() - T0, flush=True)
