#!/usr/bin/env python
"""Real-world unmodified external benchmark (zero synthetic injection).
Datasets
  AirQualityUCI : hourly, 12 channels (NMHC(GT) dropped, 90% missing). The raw -200 missing-value sentinel is kept
                  in the model input x exactly as recorded. A window is kept only if its future y (target channel) has
                  no -200. Rolling origins, stride 8, over the last 20% of the series.
  SKAB          : 1 Hz water-circulation testbed, 8 sensors, 34 experiments with real valve/pump faults and labeled
                  anomalies. Train correlations and gate calibration use the anomaly-free run. Each experiment is a
                  trajectory per channel, rolling origins from index 256 to len-24, stride 8.
Branches cached: raw, H2 (seasonal-median sanitisation), Hampel, LinearInterp, Credal-TTA. Evaluation is separate."""
import os, sys, time, glob, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_premise as rp, dhtti as D
from common import load_model, ref_fn, hampel_tail, linear_interp_repair, window_features

ROOT = os.path.dirname(HERE)
# External CSVs (see scripts/download_data.sh). Override with the DHTTI_EXT_DATA environment variable.
EXT = os.environ.get("DHTTI_EXT_DATA", os.path.join(ROOT, "data", "external"))
Wr, Hr, STRIDE = 512, 96, 8

def load_aq():
    aq = pd.read_csv(os.path.join(EXT, "AirQualityUCI.csv"), sep=";", decimal=",")
    aq = aq.dropna(how="all").dropna(axis=1, how="all")
    cols = [c for c in aq.columns[2:] if c != "NMHC(GT)"]
    P = aq[cols].values.astype(np.float64)
    n = len(P)
    return dict(name="AirQualityUCI", period=24, P=P, tr_end=int(n * 0.7), te_start=int(n * 0.8), sentinel=-200.0,
                series=[dict(sid="aq", P=P, label=None, t0=int(n * 0.8))])

def load_skab():
    af = pd.read_csv(os.path.join(EXT, "SKAB-master", "data", "anomaly-free", "anomaly-free.csv"), sep=";")
    cols = list(af.columns[1:9])
    P = af[cols].values.astype(np.float64); n = len(P)
    series = []
    for f in sorted(glob.glob(os.path.join(EXT, "SKAB-master", "data", "*", "*.csv"))):
        grp = f.split(os.sep)[-2]
        if grp == "anomaly-free": continue
        d = pd.read_csv(f, sep=";")
        series.append(dict(sid=f"{grp}/{os.path.basename(f)[:-4]}", P=d[cols].values.astype(np.float64),
                           label=d["anomaly"].values.astype(float), cp=d["changepoint"].values.astype(float), t0=Wr))
    return dict(name="SKAB", period=60, P=P, tr_end=int(n * 0.7), te_start=int(n * 0.8), sentinel=None, series=series)

LOADERS = {"AirQualityUCI": load_aq, "SKAB": load_skab}

def sigma_of(x, sent, fallback):
    b = x[:Wr - 24]
    if sent is not None: b = b[b != sent]
    s = float(np.std(b)) if len(b) > 2 else 0.0
    return s if s > 1e-8 else float(fallback)

def jump_score(x, period):
    ref = ref_fn(x, period)
    r = x - ref; base = r[:Wr - 16]
    mad = 1.4826 * np.median(np.abs(base - np.median(base)))
    scale = max(mad, 1e-3 * np.std(base), 1e-9)
    zt = np.abs(r[Wr - 8:]) / scale
    lvl = abs(np.median(x[Wr-8:]) - np.median(x[Wr-56:Wr-8])) / scale
    return float(max(zt.max(), lvl))

def run(model_name, datasets, outdir):
    os.makedirs(outdir, exist_ok=True)
    todo = [ds for ds in datasets if not (os.path.exists(os.path.join(outdir, f"ext_cache_{model_name}_{ds}.npz")) and os.path.exists(os.path.join(outdir, f"ext_feats_{model_name}_{ds}.csv")))]
    if not todo:
        print(f"[{model_name}] ext: all cached"); return
    model = load_model(model_name)
    for ds in todo:
        t0 = time.time()
        Dd = LOADERS[ds]()
        P, period, sent = Dd["P"], Dd["period"], Dd["sentinel"]
        R = D.train_corr(P, period, Dd["tr_end"])
        gate = D.Gate(P, period, Dd["tr_end"], Dd["te_start"], ref_fn)
        train_std = np.nanstd(np.where(P[:Dd["tr_end"]] == sent, np.nan, P[:Dd["tr_end"]]) if sent is not None else P[:Dd["tr_end"]], axis=0)
        C = P.shape[1]
        rows = []; ctx = {k: [] for k in ("raw", "h2", "hampel", "lin", "cred")}; ys = []
        traj = 0
        for s in Dd["series"]:
            Ps = s["P"]; n = len(Ps)
            for c in range(C):
                origins = list(range(s["t0"], n - Hr + 1, STRIDE))
                k = 0
                for t in origins:
                    x = Ps[t - Wr:t, c].copy(); y = Ps[t:t + Hr, c].copy()
                    if np.isnan(x).any() or np.isnan(y).any(): continue
                    if sent is not None and (y == sent).any(): continue
                    nb = D.neighbours(R, c); nbctx = {j: Ps[t - Wr:t, j].copy() for j in nb}
                    fe = window_features(x, c, nbctx, nb, R, gate, period)
                    o, fl, trig = rp.h2_sanitize(x, period)
                    rc = rp.credal_tta_context_start(x)
                    li, _ = linear_interp_repair(x, period)
                    ctx["raw"].append(x); ctx["h2"].append(o); ctx["hampel"].append(hampel_tail(x)); ctx["lin"].append(li)
                    ctx["cred"].append(np.asarray(x)[rc["paper"]["start"]:]); ys.append(y)
                    sig = sigma_of(x, sent, train_std[c])
                    lab_tail = float(s["label"][t - 16:t].max()) if s["label"] is not None else np.nan
                    lab_fut = float(s["label"][t:t + 24].max()) if s["label"] is not None else np.nan
                    sent_tail = bool((x[-16:] == sent).any()) if sent is not None else False
                    sent_hist = bool((x[:-16] == sent).any()) if sent is not None else False
                    fe.update(model=model_name, dataset=ds, series=s["sid"], traj=traj, ch=c, k=k, origin=int(t), sigma=sig,
                              h2_trig=bool(trig), label_tail=lab_tail, label_fut24=lab_fut, sentinel_tail=sent_tail, sentinel_hist=sent_hist,
                              jump_score=jump_score(x, period), credal_start=int(rc["paper"]["start"]))
                    rows.append(fe); k += 1
                traj += 1
        n = len(ys); keys = list(ctx)
        Pt, Q = model.predict(sum([ctx[k] for k in keys], []))
        st = {}
        for bi, k in enumerate(keys):
            st[f"p{k}"] = Pt[bi*n:(bi+1)*n].astype(np.float32); st[f"q{k}"] = Q[bi*n:(bi+1)*n].astype(np.float32)
        st["y"] = np.stack(ys).astype(np.float32)
        np.savez(os.path.join(outdir, f"ext_cache_{model_name}_{ds}.npz.tmp.npz"), **st)
        os.replace(os.path.join(outdir, f"ext_cache_{model_name}_{ds}.npz.tmp.npz"), os.path.join(outdir, f"ext_cache_{model_name}_{ds}.npz"))
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"ext_feats_{model_name}_{ds}.csv"), index=False)
        print(f"[{model_name}] {ds} ext: {traj} trajectories, {n} origins, {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default="AirQualityUCI,SKAB"); ap.add_argument("--out", default=os.path.join(ROOT, "cache"))
    a = ap.parse_args(); run(a.model, a.datasets.split(","), a.out)
