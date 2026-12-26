#!/usr/bin/env python
"""Table 3 severity sweep aggregation over the 4 models (chronos2, timesfm25, boltbase, sundial).
Same computation as the sweep section of eval_rest_4.py, only the model list is extended."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import gpu_eval as GE

ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("DHTTI_CACHE", os.path.join(ROOT, "cache")); OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
MET = ["crps24", "mae24", "rmse24", "crps96", "mae96", "rmse96"]
MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["chronos2", "timesfm25", "boltbase", "sundial"]
def mixw(q1, q2, w): return GE.mix_cdf(q1, q2, GE.T(w))

MAGS = [2.0, 3.0, 5.0, 6.0]; SW_SCEN = ["spike_k1", "burst4", "offset8", "regime8_sync"]
wrows = []
for mdl in MODELS:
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
# gate rate per model as well (gate can differ across models)
SS[SS.method == "Raw(H1)"].groupby(["model", "scenario", "mag", "dataset"])["gate"].mean().reset_index().to_csv(os.path.join(OUT, "table3_severity_gate_rate_per_model_4models.csv"), index=False)
print("models:", sorted(cell.model.unique()), "rows:", len(cell))
