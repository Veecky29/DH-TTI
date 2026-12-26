#!/usr/bin/env python
"""Severity sweep: magnitudes {2,3,5,6} sigma for spike_k1, burst4, offset8, regime8_sync on 4 core datasets.
Branches: Raw, H2, Credal-TTA. Resumable per (model, dataset)."""
import os, sys, time, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import *
MAGS = [2.0, 3.0, 5.0, 6.0]
SW_SCEN = ["spike_k1", "burst4", "offset8", "regime8_sync"]

def run(model_name, datasets, outdir):
    os.makedirs(outdir, exist_ok=True)
    todo = [ds for ds in datasets if not (os.path.exists(os.path.join(outdir, f"sweep_cache_{model_name}_{ds}.npz")) and os.path.exists(os.path.join(outdir, f"sweep_feats_{model_name}_{ds}.csv")))]
    if not todo:
        print(f"[{model_name}] sweep: all cached"); return
    model = load_model(model_name)
    for ds in todo:
        t0 = time.time()
        P, period, tr_end, te_start, chans = panel_of(ds)
        R = D.train_corr(P, period, tr_end); gate = D.Gate(P, period, tr_end, te_start, ref_fn)
        items, period, _, _ = rp.build_windows(ds, NO_ORIGINS[ds], 0)
        N = len(items); store = {}; meta = []
        for scen in SW_SCEN:
            for mag in MAGS:
                key = f"{scen}_m{mag:g}"
                rng = np.random.default_rng(1234); rng_nb = np.random.default_rng(777)
                br = {k: [] for k in ("raw", "h2", "cred")}; ys = []
                for i in range(N):
                    it = items[i]; c = chans.index(it["ch"]); t = it["origin"]
                    x, y = inject_target(it["ctx"], it["fut"], scen, it["sigma"], rng, mag=mag)
                    nb = D.neighbours(R, c)
                    nbctx, _ = neighbour_contexts(P, t, nb, scen, rng_nb, mag=mag)
                    fe = window_features(x, c, nbctx, nb, R, gate, period)
                    o, fl, trig = rp.h2_sanitize(x, period)
                    rc = rp.credal_tta_context_start(x)
                    br["raw"].append(np.asarray(x)); br["h2"].append(o); br["cred"].append(np.asarray(x)[rc["paper"]["start"]:]); ys.append(y)
                    fe.update(model=model_name, dataset=ds, scenario=scen, mag=mag, window=int(i), ch=int(it["ch"]), sigma=float(it["sigma"]))
                    meta.append(fe)
                n = len(ys); keys = list(br)
                Pt, Q = model.predict(sum([br[k] for k in keys], []))
                for bi, k in enumerate(keys):
                    store[f"{key}__p{k}"] = Pt[bi*n:(bi+1)*n].astype(np.float32); store[f"{key}__q{k}"] = Q[bi*n:(bi+1)*n].astype(np.float32)
                store[f"{key}__y"] = np.stack(ys).astype(np.float32)
        np.savez(os.path.join(outdir, f"sweep_cache_{model_name}_{ds}.npz"), **store)
        pd.DataFrame(meta).to_csv(os.path.join(outdir, f"sweep_feats_{model_name}_{ds}.csv"), index=False)
        print(f"[{model_name}] {ds} sweep finished {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default=",".join(CORE4)); ap.add_argument("--out", default=os.path.join(ROOT, "cache"))
    a = ap.parse_args(); run(a.model, a.datasets.split(","), a.out)
