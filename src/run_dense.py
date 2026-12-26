#!/usr/bin/env python
"""3x denser test-window main benchmark on the 4 core datasets.
Same construction as run_main.py, only the number of origins per channel is tripled.
Scenarios: clean, dropout12, offset8, regime8_sync, regime8_partial, real_jump. Resumable per (model, dataset)."""
import os, sys, time, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import *

DENSE_ORIGINS = {ds: 3 * NO_ORIGINS[ds] for ds in CORE4}
DENSE_SCEN = ["clean", "dropout12", "offset8", "regime8_sync", "regime8_partial", "real_jump"]

def run(model_name, datasets, outdir):
    os.makedirs(outdir, exist_ok=True)
    todo = [ds for ds in datasets if not (os.path.exists(os.path.join(outdir, f"dense_cache_{model_name}_{ds}.npz")) and os.path.exists(os.path.join(outdir, f"dense_feats_{model_name}_{ds}.csv")))]
    if not todo:
        print(f"[{model_name}] dense: all cached"); return
    model = load_model(model_name)
    for ds in todo:
        t0 = time.time()
        P, period, tr_end, te_start, chans = panel_of(ds)
        R = D.train_corr(P, period, tr_end)
        gate = D.Gate(P, period, tr_end, te_start, ref_fn)
        items, period, _, _ = rp.build_windows(ds, DENSE_ORIGINS[ds], 0)
        N = len(items); store = {}; meta = []
        for scen in DENSE_SCEN:
            rng = np.random.default_rng(1234); rng_nb = np.random.default_rng(777)
            idx = [i for i in range(N) if (scen != "real_jump" or items[i]["is_real_jump"])]
            br = {k: [] for k in ("raw", "h2", "hampel", "lin", "cred")}; ys = []
            for i in idx:
                it = items[i]; c = chans.index(it["ch"]); t = it["origin"]
                x, y = inject_target(it["ctx"], it["fut"], scen, it["sigma"], rng)
                nb = D.neighbours(R, c)
                nbctx, shifted = neighbour_contexts(P, t, nb, scen, rng_nb)
                fe = window_features(x, c, nbctx, nb, R, gate, period)
                o, fl, trig = rp.h2_sanitize(x, period)
                rc = rp.credal_tta_context_start(x)
                li, _ = linear_interp_repair(x, period)
                br["raw"].append(np.asarray(x)); br["h2"].append(o); br["hampel"].append(hampel_tail(x))
                br["lin"].append(li); br["cred"].append(np.asarray(x)[rc["paper"]["start"]:]); ys.append(np.asarray(y))
                fe.update(model=model_name, dataset=ds, scenario=scen, window=int(i), ch=int(it["ch"]), origin=int(t),
                          sigma=float(it["sigma"]), h2_trig=bool(trig), n_nb_shifted=len(shifted), credal_start=int(rc["paper"]["start"]))
                meta.append(fe)
            n = len(ys); keys = list(br)
            Pt, Q = model.predict(sum([br[k] for k in keys], []))
            for bi, k in enumerate(keys):
                store[f"{scen}__p{k}"] = Pt[bi*n:(bi+1)*n].astype(np.float32); store[f"{scen}__q{k}"] = Q[bi*n:(bi+1)*n].astype(np.float32)
            store[f"{scen}__y"] = np.stack(ys).astype(np.float32)
            print(f"[{model_name}] {ds} {scen}: n={n} ({time.time()-t0:.1f}s)", flush=True)
        np.savez(os.path.join(outdir, f"dense_cache_{model_name}_{ds}.npz.tmp.npz"), **store)
        os.replace(os.path.join(outdir, f"dense_cache_{model_name}_{ds}.npz.tmp.npz"), os.path.join(outdir, f"dense_cache_{model_name}_{ds}.npz"))
        pd.DataFrame(meta).to_csv(os.path.join(outdir, f"dense_feats_{model_name}_{ds}.csv"), index=False)
        print(f"[{model_name}] {ds} dense finished {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default=",".join(CORE4)); ap.add_argument("--out", default=os.path.join(ROOT, "cache"))
    a = ap.parse_args(); run(a.model, a.datasets.split(","), a.out)
