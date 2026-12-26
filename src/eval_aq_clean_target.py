#!/usr/bin/env python
"""Table 6 addendum: AirQualityUCI clean-target evaluation (4 models).
Checks, for every evaluated window, whether the future target y (next 24 and next 96 steps) contains the -200
missing-value sentinel, and whether the context near-origin tail (last 16 steps) contains it.
run_external.py already drops any candidate window whose 96-step future contains -200, so the evaluated set is
already clean-target. The script verifies this from the raw data and reports how many candidates were dropped."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_external import load_aq, Wr, Hr, STRIDE

ROOT = os.path.dirname(HERE)
CACHE = os.environ.get("DHTTI_CACHE", os.path.join(ROOT, "cache")); OUT = os.environ.get("DHTTI_RESULTS", os.path.join(ROOT, "results")); os.makedirs(OUT, exist_ok=True)
MODELS = ["chronos2", "timesfm25", "boltbase", "sundial"]
MET = ["crps24", "mae24", "rmse24", "crps96", "mae96", "rmse96"]
SENT = -200.0

Dd = load_aq(); P = Dd["P"]; n_all = len(P)
# candidate accounting (same loop as run_external.run)
cand = 0; drop_fut96 = 0; drop_fut24 = 0; kept = 0
for c in range(P.shape[1]):
    for t in range(Dd["series"][0]["t0"], n_all - Hr + 1, STRIDE):
        cand += 1
        x = P[t - Wr:t, c]; y = P[t:t + Hr, c]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        if (y == SENT).any():
            drop_fut96 += 1
            drop_fut24 += int((y[:24] == SENT).any())
            continue
        kept += 1

flags = []
for mdl in MODELS:
    F = pd.read_csv(os.path.join(CACHE, f"ext_feats_{mdl}_AirQualityUCI.csv")).reset_index(drop=True)
    Z = np.load(os.path.join(CACHE, f"ext_cache_{mdl}_AirQualityUCI.npz"))
    Yc = Z["y"]
    for i, r in F.iterrows():
        t = int(r.origin); c = int(r.ch)
        x = P[t - Wr:t, c]; y = P[t:t + Hr, c]
        assert np.abs(y - Yc[i]).max() < 1e-3, (mdl, i)
        flags.append(dict(model=mdl, window=int(i), ch=c, origin=t,
                          fut_has_sentinel=bool((y[:24] == SENT).any()),
                          fut96_has_sentinel=bool((y == SENT).any()),
                          ctx_tail_has_sentinel=bool((x[-16:] == SENT).any()),
                          ctx_has_sentinel=bool((x == SENT).any()),
                          sentinel_tail_feat=bool(r.sentinel_tail),
                          n_fut24_sentinel=int((y[:24] == SENT).sum()),
                          n_tail16_sentinel=int((x[-16:] == SENT).sum())))
FL = pd.DataFrame(flags)
assert (FL.ctx_tail_has_sentinel == FL.sentinel_tail_feat).all(), "sentinel_tail mismatch"
FL.to_csv(os.path.join(OUT, "airquality_window_sentinel_flags_4models.csv"), index=False)

PW = pd.read_csv(os.path.join(OUT, "ext_per_window_4models.csv.gz"), low_memory=False)
PW = PW[(PW.dataset == "AirQualityUCI") & (PW.model.isin(MODELS))].copy()
PW = PW.merge(FL.drop(columns=["ch", "origin", "sentinel_tail_feat"]), on=["model", "window"], how="left", validate="many_to_one")
assert PW.fut_has_sentinel.notna().all()

n_fut = int(FL.fut_has_sentinel.sum()); n_fut96 = int(FL.fut96_has_sentinel.sum())
print("flags per model:", FL.groupby("model")[["fut_has_sentinel", "fut96_has_sentinel", "ctx_tail_has_sentinel", "ctx_has_sentinel"]].sum().to_string())
print(dict(candidates=cand, dropped_future96_sentinel=drop_fut96, dropped_future24_sentinel=drop_fut24, kept=kept))

clean = ~PW.fut_has_sentinel.astype(bool)
subs = {
    "ALL_clean_future": clean,
    "ctx_sentinel_clean_future": clean & PW.ctx_tail_has_sentinel.astype(bool),
    "no_ctx_sentinel_clean_future": clean & ~PW.ctx_tail_has_sentinel.astype(bool),
    "gate_fired_clean_future": clean & PW.gate.astype(bool),
    "top10pct_jump_clean_future": clean & PW.nat_jump.astype(bool),
    "sentinel_in_future": PW.fut_has_sentinel.astype(bool),
}
res = []
for sn, m in subs.items():
    s = PW[m.values]
    nwin = s[s.method == "Raw(H1)"].groupby("model").size()
    if len(s) == 0:
        res.append(pd.DataFrame([dict(dataset="AirQualityUCI", subset=sn, method="(none)", n_windows_per_model=0.0,
                        n_windows_total_4models=0)]))
        continue
    cell = s.groupby(["method", "model"])[MET].mean().reset_index()
    mm = cell.groupby("method")[MET].mean().reset_index()
    mm["dataset"] = "AirQualityUCI"; mm["subset"] = sn
    mm["n_windows_per_model"] = float(nwin.mean()); mm["n_windows_total_4models"] = int(nwin.sum())
    res.append(mm)
T = pd.concat(res, ignore_index=True)
raw = T[T.method == "Raw(H1)"].set_index("subset")
for k in ("crps24", "mae24"):
    T[k + "_vs_raw_pct"] = [100 * (r[k] / raw.loc[r.subset, k] - 1) if r.subset in raw.index and r.method != "(none)" else np.nan for _, r in T.iterrows()]
# documentation rows for the candidate windows excluded before evaluation
doc = pd.DataFrame([
    dict(dataset="AirQualityUCI", subset="candidate_windows_before_filter", method="(count)", n_windows_per_model=float(cand)),
    dict(dataset="AirQualityUCI", subset="candidates_dropped_sentinel_in_future96", method="(count)", n_windows_per_model=float(drop_fut96)),
    dict(dataset="AirQualityUCI", subset="candidates_dropped_sentinel_in_future24", method="(count)", n_windows_per_model=float(drop_fut24)),
    dict(dataset="AirQualityUCI", subset="evaluated_windows_with_sentinel_in_future24", method="(count)", n_windows_per_model=n_fut / len(MODELS)),
    dict(dataset="AirQualityUCI", subset="evaluated_windows_with_sentinel_in_future96", method="(count)", n_windows_per_model=n_fut96 / len(MODELS)),
    dict(dataset="AirQualityUCI", subset="evaluated_windows_with_sentinel_in_ctx_tail16", method="(count)", n_windows_per_model=float(FL.groupby("model").ctx_tail_has_sentinel.sum().mean())),
])
cols = ["dataset", "subset", "method", "n_windows_per_model", "n_windows_total_4models", "crps24", "mae24", "crps96", "mae96", "crps24_vs_raw_pct", "mae24_vs_raw_pct"]
T = pd.concat([T, doc], ignore_index=True)
for c in cols:
    if c not in T.columns: T[c] = np.nan
T[cols].to_csv(os.path.join(OUT, "table6_airquality_clean_target_4models.csv"), index=False)

rng = np.random.default_rng(0)
BASE = ["Raw(H1)", "CleanMedian(H2)", "Hampel", "Credal-TTA"]
stats = []
for sn, m in subs.items():
    s = PW[m.values]
    if len(s) == 0:
        continue
    for ours in ("DH-TTI(Full-anchor)", "DH-TTI(Prior-only)"):
        for met in ("crps24", "mae24"):
            w = s.pivot_table(index=["model", "window"], columns="method", values=met)
            for b in BASE:
                d = (w[ours] - w[b]).dropna().values
                if len(d) < 5: continue
                p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
                bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                lo, hi = np.quantile(bs, [0.025, 0.975])
                stats.append(dict(dataset="AirQualityUCI", subset=sn, metric=met, method=ours, baseline=b, n_pairs=len(d),
                                  mean_method=float(w[ours].mean()), mean_baseline=float(w[b].mean()), mean_diff=float(d.mean()),
                                  rel_diff_pct=float(100 * (w[ours].mean() / w[b].mean() - 1)),
                                  ci95_low=float(lo), ci95_high=float(hi), wilcoxon_p=p,
                                  win_rate=float(np.mean(d < 0)), tie_rate=float(np.mean(d == 0))))
ST = pd.DataFrame(stats)
ST.to_csv(os.path.join(OUT, "table6_airquality_clean_target_stats_4models.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(T[cols].round(4).to_string())
print(ST[ST.metric == "crps24"][["subset", "method", "baseline", "n_pairs", "mean_method", "mean_baseline", "rel_diff_pct", "ci95_low", "ci95_high", "wilcoxon_p", "win_rate"]].round(5).to_string())
print(ST[ST.metric == "mae24"][["subset", "method", "baseline", "n_pairs", "mean_method", "mean_baseline", "rel_diff_pct", "wilcoxon_p"]].round(5).to_string())
