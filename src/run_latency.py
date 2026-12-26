#!/usr/bin/env python
"""Table 5: per-window wall-clock latency (ms), GPU-synchronised, batch size 1.
Raw(H1): one TSFM forward on the raw context.
Credal-TTA: credal change-point scan of the context (CPU) + one TSFM forward on the truncated context.
DH-TTI: gate + neighbour features + prior (CPU); if the gate fires, additionally H2 sanitisation + one TSFM forward
        on the sanitised context + CDF mixture of the two branches; otherwise the raw forecast is returned.
Measured on clean windows and on fault windows (burst4) separately."""
import os, sys, time, json, argparse
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import *
import gpu_eval as GE

def sync(): torch.cuda.synchronize()

def measure(model_name, n_win=64):
    model = load_model(model_name)
    rows = []
    for ds in CORE4:
        P, period, tr_end, te_start, chans = panel_of(ds)
        R = D.train_corr(P, period, tr_end); gate = D.Gate(P, period, tr_end, te_start, ref_fn)
        items, _, _, _ = rp.build_windows(ds, NO_ORIGINS[ds], 0)
        sel = np.linspace(0, len(items) - 1, n_win).round().astype(int)
        for scen in ("clean", "burst4"):
            rng = np.random.default_rng(1234)
            allx = []
            for i in range(len(items)):
                x, y = inject_target(items[i]["ctx"], items[i]["fut"], scen, items[i]["sigma"], rng); allx.append(x)
            # warm-up
            for _ in range(3): model.predict([allx[0]])
            for i in sel:
                it = items[i]; c = chans.index(it["ch"]); t = it["origin"]; x = allx[i]
                # Raw
                sync(); t0 = time.perf_counter(); p1, q1 = model.predict([x]); sync(); t_raw = time.perf_counter() - t0
                # Credal-TTA
                sync(); t0 = time.perf_counter(); rc = rp.credal_tta_context_start(x); model.predict([np.asarray(x)[rc["paper"]["start"]:] ]); sync(); t_cr = time.perf_counter() - t0
                # DH-TTI
                sync(); t0 = time.perf_counter()
                p1, q1 = model.predict([x])
                nb = D.neighbours(R, c); nbctx = {j: P[t - W:t, j] for j in nb}
                fe = window_features(x, c, nbctx, nb, R, gate, period)
                fired = fe["gate"]
                if fired:
                    o, fl, trig = rp.h2_sanitize(x, period)
                    p2, q2 = model.predict([o])
                    w = fe["p_prior"]
                    if 0.0 < w < 1.0:
                        GE.mix_cdf(GE.T(q1), GE.T(q2), GE.T([w]))
                sync(); t_dh = time.perf_counter() - t0
                rows.append(dict(model=model_name, dataset=ds, scenario=scen, window=int(i), gate=bool(fired),
                                 raw_ms=t_raw * 1e3, credal_ms=t_cr * 1e3, dhtti_ms=t_dh * 1e3))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"latency_{a.model}.csv")
    if os.path.exists(fp): print("cached"); sys.exit(0)
    pd.DataFrame(measure(a.model)).to_csv(fp, index=False); print("latency done", a.model)
