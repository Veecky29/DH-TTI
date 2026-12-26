#!/usr/bin/env python
"""Summarise Table 5 latency: ms/window (batch size 1, GPU-synchronised) per model, split by clean vs fault."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["chronos2", "timesfm25", "boltbase"]
outname = sys.argv[2] if len(sys.argv) > 2 else "table5_latency.csv"
rows = []
for m in models:
    fp = os.path.join(OUT, f"latency_{m}.csv")
    if not os.path.exists(fp): print("missing", fp); continue
    d = pd.read_csv(fp)
    for scen in ["clean", "burst4"]:
        s = d[d.scenario == scen]
        g = s.gate.astype(bool)
        r = dict(model=m, scenario="clean" if scen == "clean" else "fault(burst4)", n_windows=len(s),
                 gate_fire_rate=float(g.mean()),
                 raw_ms=s.raw_ms.mean(), credal_ms=s.credal_ms.mean(), dhtti_ms=s.dhtti_ms.mean(),
                 raw_ms_median=s.raw_ms.median(), credal_ms_median=s.credal_ms.median(), dhtti_ms_median=s.dhtti_ms.median(),
                 dhtti_ms_gate_off=s.dhtti_ms[~g].mean() if (~g).any() else np.nan,
                 dhtti_ms_gate_on=s.dhtti_ms[g].mean() if g.any() else np.nan)
        r["dhtti_overhead_vs_raw_pct"] = 100 * (r["dhtti_ms"] / r["raw_ms"] - 1)
        r["credal_overhead_vs_raw_pct"] = 100 * (r["credal_ms"] / r["raw_ms"] - 1)
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, outname), index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string())
