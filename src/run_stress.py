#!/usr/bin/env python
"""Rolling online stress tests (stride 8) on the 4 core datasets, 3 scenarios. Caches branch forecasts
Raw / H2 / Credal-TTA and causal features per origin. Resumable per (model, dataset)."""
import os, sys, time, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import *

STRIDE = 8
NSTARTS = {"ETTh1": 4, "Electricity": 3, "Weather": 3, "Traffic": 3}
K_REG, K_COMP = 10, 14
STRESS_SCEN = [("regime8_solo_online", K_REG), ("compound_fault_to_shift", K_COMP), ("compound_shift_to_fault", K_COMP)]

def build_traj(ds):
    P, period, tr_end, te_start, chans = panel_of(ds); n = len(P)
    trajs = []
    for scen, K in STRESS_SCEN:
        starts = np.linspace(te_start + 8, n - H - (K - 1) * STRIDE - 8, NSTARTS[ds]).round().astype(int)
        for si, S0 in enumerate(starts):
            for c in range(len(chans)):
                trajs.append(dict(scen=scen, start_id=si, S0=int(S0), c=c, K=K))
    return P, period, tr_end, te_start, chans, trajs

def modified_series(P, c, tr, sig):
    """Single-channel modifications; neighbours untouched.
    regime8_solo_online     : persistent +3 sigma shift from S0+16.
    compound_fault_to_shift : offset8 fault (+3 sigma) on [S0+16, S0+24) that reverts, then persistent shift from S0+64.
    compound_shift_to_fault : persistent +3 sigma shift from S0+16, then dropout fault (set to 0) on [S0+64, S0+76)."""
    s = P[:, c].copy(); S0 = tr["S0"]
    if tr["scen"] == "regime8_solo_online":
        s[S0 + 16:] += 3.0 * sig
    elif tr["scen"] == "compound_fault_to_shift":
        s[S0 + 16:S0 + 24] += 3.0 * sig
        s[S0 + 64:] += 3.0 * sig
    else:
        s[S0 + 16:] += 3.0 * sig
        s[S0 + 64:S0 + 76] = 0.0
    return s

def clean_series(P, c, tr, sig):
    """Fault-free, shift-preserving physical ground truth of the same trajectory, used only as the evaluation target.
    The simulated sensor faults (reverting offset, dropout zeros) are removed, the genuine persistent shifts are kept.
    The online weight update never sees this series, it consumes the observed (fault-corrupted) readings."""
    s = P[:, c].copy(); S0 = tr["S0"]
    if tr["scen"] in ("regime8_solo_online", "compound_shift_to_fault"):
        s[S0 + 16:] += 3.0 * sig
    else:
        s[S0 + 64:] += 3.0 * sig
    return s

def clean_target_matrix(ds, F, y_obs):
    """Rebuild clean evaluation targets for a cached feature table F (rows aligned with the cache) whose cache has no
    y_clean entry. Only the time steps covered by a simulated sensor fault are replaced."""
    P, period, tr_end, te_start, chans, trajs = build_traj(ds)
    Yc = np.array(y_obs, dtype=np.float64, copy=True)
    for i, r in F.reset_index(drop=True).iterrows():
        tr = trajs[int(r.traj)]; c = tr["c"]; t = int(r.origin); sig = float(r.sigma)
        so = modified_series(P, c, tr, sig)[t:t + H]; sc = clean_series(P, c, tr, sig)[t:t + H]
        fm = np.abs(sc - so) > 1e-9
        Yc[i, fm] = sc[fm]
    return Yc.astype(np.float32)

def phase_of(scen, S0, t):
    if scen == "regime8_solo_online":
        return "pre" if t <= S0 + 16 else "shift"
    if scen == "compound_fault_to_shift":
        if t <= S0 + 16: return "pre"
        if t <= S0 + 24: return "fault"
        if t <= S0 + 64: return "gap"
        return "shift"
    if t <= S0 + 16: return "pre"
    if t <= S0 + 64: return "shift"
    if t <= S0 + 76: return "fault"
    return "post"

def run(model_name, datasets, outdir):
    os.makedirs(outdir, exist_ok=True)
    todo = [ds for ds in datasets if not (os.path.exists(os.path.join(outdir, f"stress_cache_{model_name}_{ds}.npz")) and os.path.exists(os.path.join(outdir, f"stress_feats_{model_name}_{ds}.csv")))]
    if not todo:
        print(f"[{model_name}] stress: all cached"); return
    model = load_model(model_name)
    for ds in todo:
        t0 = time.time()
        P, period, tr_end, te_start, chans, trajs = build_traj(ds)
        R = D.train_corr(P, period, tr_end); gate = D.Gate(P, period, tr_end, te_start, ref_fn)
        train_std = P[:tr_end].std(0)
        rows = []; ctx = {k: [] for k in ("raw", "h2", "cred")}; ys = []; ycs = []
        for ti, tr in enumerate(trajs):
            c = tr["c"]; S0 = tr["S0"]
            sig = float(np.std(P[S0 - W:S0, c][:W - 24]))
            if sig < 1e-8: sig = float(train_std[c])
            s = modified_series(P, c, tr, sig); sclean = clean_series(P, c, tr, sig); nb = D.neighbours(R, c)
            for k in range(tr["K"]):
                t = S0 + k * STRIDE
                x = s[t - W:t].copy(); y = s[t:t + H].copy(); ycs.append(sclean[t:t + H].copy())
                nbctx = {j: P[t - W:t, j].copy() for j in nb}
                fe = window_features(x, c, nbctx, nb, R, gate, period)
                o, fl, trig = rp.h2_sanitize(x, period)
                rc = rp.credal_tta_context_start(x)
                ctx["raw"].append(x); ctx["h2"].append(o); ctx["cred"].append(np.asarray(x)[rc["paper"]["start"]:]); ys.append(y)
                fe.update(model=model_name, dataset=ds, scenario=tr["scen"], traj=ti, start_id=tr["start_id"], ch=int(chans[c]),
                          k=k, origin=int(t), rel=int(t - S0), phase=phase_of(tr["scen"], S0, t), sigma=sig)
                rows.append(fe)
        n = len(ys); keys = list(ctx)
        Pt, Q = model.predict(sum([ctx[k] for k in keys], []))
        st = {}
        for bi, k in enumerate(keys):
            st[f"p{k}"] = Pt[bi*n:(bi+1)*n].astype(np.float32); st[f"q{k}"] = Q[bi*n:(bi+1)*n].astype(np.float32)
        st["y"] = np.stack(ys).astype(np.float32)            # observed readings, used by the causal online update
        st["y_clean"] = np.stack(ycs).astype(np.float32)     # fault-free, shift-preserving evaluation target
        np.savez(os.path.join(outdir, f"stress_cache_{model_name}_{ds}.npz"), **st)
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"stress_feats_{model_name}_{ds}.csv"), index=False)
        print(f"[{model_name}] {ds} stress: {len(trajs)} trajectories, {n} origins, {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default=",".join(CORE4)); ap.add_argument("--out", default=os.path.join(ROOT, "cache"))
    a = ap.parse_args(); run(a.model, a.datasets.split(","), a.out)
