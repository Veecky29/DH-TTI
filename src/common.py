"""DH-TTI: shared data, scenario, baseline and feature code.
All features / gates / priors are strictly causal (use only observations up to the forecast origin)."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_premise as rp
import dhtti as D

W, H = 512, 96
ref_fn = rp.reference
rp.DATASETS["Exchange"] = ("exchange_rate/exchange_rate.csv", 7, None, None, 8)   # daily, weekly seasonality
NO_ORIGINS = {"ETTh1": 32, "ETTm2": 32, "Electricity": 10, "Weather": 14, "Traffic": 10, "Exchange": 28}
DATASETS6 = ["ETTh1", "ETTm2", "Electricity", "Weather", "Traffic", "Exchange"]
CORE4 = ["ETTh1", "Electricity", "Weather", "Traffic"]
MODELS3 = ["chronos2", "timesfm25", "boltbase"]
SCEN = ["clean", "spike_k1", "burst4", "dropout12", "flatline12", "offset8", "regime8_sync", "regime8_partial", "real_jump"]
FAULTS = ["spike_k1", "burst4", "dropout12", "flatline12", "offset8"]

def panel_of(ds):
    vals, period, tr_end, te_start, chans = rp.load_dataset(ds)
    return vals[:, chans], period, tr_end, te_start, list(chans)

def load_model(name):
    if name == "chronos2": return rp.Chronos2()
    if name == "timesfm25": return rp.TimesFM25()
    if name == "boltbase": return BoltBase()
    if name == "sundial": return Sundial()
    raise ValueError(name)

class BoltBase:
    name = "boltbase"
    def __init__(self):
        import torch
        from chronos import BaseChronosPipeline
        self.torch = torch
        self.p = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda")
    def predict(self, ctxs, batch_size=256):
        torch = self.torch
        inp = [torch.tensor(np.asarray(c, dtype=np.float32)) for c in ctxs]
        QS, MS = [], []
        bs = 256
        for st in range(0, len(inp), bs):
            qs, ms = self.p.predict_quantiles(inp[st:st+bs], prediction_length=H, quantile_levels=list(rp.QLEV), limit_prediction_length=False)
            q = qs.float().cpu().numpy() if torch.is_tensor(qs) else np.stack([a.float().cpu().numpy() for a in qs])
            m = ms.float().cpu().numpy() if torch.is_tensor(ms) else np.stack([a.float().cpu().numpy() for a in ms])
            if q.ndim == 4: q = q[:, 0]
            if m.ndim == 3: m = m[:, 0]
            QS.append(q); MS.append(m)
        return np.concatenate(MS).astype(np.float64), np.concatenate(QS).astype(np.float64)

class Sundial:
    """thuml/sundial-base-128m (Tsinghua University), frozen. Probabilistic samples (num_samples=100) are converted to
    the same 9-level quantile grid QLEV (0.1..0.9) used by the other TSFMs; point forecast = sample median."""
    name = "sundial"
    NS = 100
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.m = AutoModelForCausalLM.from_pretrained("thuml/sundial-base-128m", trust_remote_code=True).to("cuda").eval()
    def predict(self, ctxs, batch_size=64):
        torch = self.torch
        n = len(ctxs)
        PS = [None] * n; QS = [None] * n
        groups = {}
        for i, c in enumerate(ctxs):
            groups.setdefault(len(c), []).append(i)
        for L, ids in groups.items():
            for st in range(0, len(ids), batch_size):
                sub = ids[st:st + batch_size]
                x = torch.tensor(np.stack([np.asarray(ctxs[i], dtype=np.float32) for i in sub]), device="cuda")
                with torch.no_grad():
                    o = self.m.generate(x, max_new_tokens=H, num_samples=self.NS)
                s = o[:, :, :H].float().cpu().numpy()          # (b, NS, H)
                q = np.quantile(s, rp.QLEV, axis=1).transpose(1, 2, 0)   # (b, H, 9)
                pmed = np.median(s, axis=1)                                # (b, H)
                for j, i in enumerate(sub):
                    QS[i] = q[j]; PS[i] = pmed[j]
        return np.stack(PS).astype(np.float64), np.stack(QS).astype(np.float64)

# ------------------------------------------------------------------ scenarios (target channel)
def inject_target(ctx, fut, scen, sigma, rng, mag=None):
    x = ctx.copy(); y = fut.copy()
    if scen in ("clean", "real_jump"):
        pass
    elif scen == "spike_k1":
        m = 6.0 if mag is None else mag
        x[-1] += rng.choice([-1.0, 1.0]) * m * sigma
    elif scen == "burst4":
        m = 6.0 if mag is None else mag
        x[-4:] += m * sigma
    elif scen == "dropout12":
        x[-12:] = 0.0
    elif scen == "flatline12":
        x[-12:] = x[-13]
    elif scen == "offset8":
        m = 3.0 if mag is None else mag
        x[-8:] += m * sigma
    elif scen in ("regime8_sync", "regime8_partial"):
        m = 3.0 if mag is None else mag
        x[-8:] += m * sigma; y += m * sigma
    else:
        raise ValueError(scen)
    return x, y

def neighbour_contexts(P, t, nb, scen, rng, mag=None):
    """Neighbour contexts at origin t, modified only for the synchronised / partial regime scenarios."""
    out = {}; shifted = []
    part = set()
    if scen == "regime8_partial" and len(nb) > 0:
        k = len(nb) // 2
        if k >= 1:
            part = set(rng.choice(nb, size=k, replace=False).tolist())
    for j in nb:
        xj = P[t - W:t, j].copy()
        sj = float(np.std(xj[:W - 24]))
        if sj < 1e-8: sj = 1.0
        if scen == "regime8_sync":
            m = 3.0 if mag is None else mag
            xj[-8:] += m * sj; shifted.append(j)
        elif scen == "regime8_partial" and j in part:
            xj[-8:] += rng.uniform(1.5, 4.0) * sj; shifted.append(j)
        out[j] = xj
    return out, shifted

# ------------------------------------------------------------------ extra baselines
def hampel_tail(x, tail=16, half=3, n_sig=3.0):
    """Standard rolling Hampel / MAD filter applied on the near-origin tail x[-tail:].
    Window = 2*half+1 centred at each tail point (truncated at the origin), outliers replaced by the local median."""
    x = np.asarray(x, dtype=np.float64); L = len(x); out = x.copy()
    for i in range(L - tail, L):
        lo = max(0, i - half); hi = min(L, i + half + 1)
        wdw = x[lo:hi]; med = np.median(wdw)
        mad = 1.4826 * np.median(np.abs(wdw - med))
        if mad <= 1e-12:
            mad = 1e-3 * (np.std(x[:L - tail]) + 1e-12)
        if abs(x[i] - med) > n_sig * mad:
            out[i] = med
    return out

def linear_interp_repair(x, period):
    """Same causal anomaly flags as H2 (h2_sanitize), repaired by linear interpolation between the nearest
    unflagged points; flagged points at the end of the context are carried forward from the last clean point."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    _, flag, trig = rp.h2_sanitize(x, period)
    out = x.copy()
    if not flag.any():
        return out, False
    idx = np.arange(L); good = ~flag
    if good.sum() == 0:
        return out, True
    gi = idx[good]
    for i in idx[flag]:
        left = gi[gi < i]; right = gi[gi > i]
        if len(left) and len(right):
            a, b = left[-1], right[0]
            out[i] = x[a] + (x[b] - x[a]) * (i - a) / (b - a)
        elif len(left):
            out[i] = x[left[-1]]
        else:
            out[i] = x[right[0]]
    return out, True

# ------------------------------------------------------------------ causal DH-TTI features for one window
def window_features(x, c, nbctx, nb, R, gate, period):
    f = D.chan_stats(x, ref_fn, period)
    g, reasons = gate(f, c)
    nbs = {j: D.chan_stats(nbctx[j], ref_fn, period) for j in nb}
    coh = D.coherence(f, nb, R, c, nbs)
    p_raw, tag = D.prior_h1(f, reasons, coh, len(nb))      # prior as if the gate were on
    p_prior = p_raw if g else 1.0
    # ablations of the prior (computed with gate on; gate handled separately)
    if f["flat"]:
        p_morph = D.HP["morph_flat_p"]
    else:
        spike_sig = ("iso" in reasons) and (f["end_run"] <= 2) and (f["m4"] <= 0.5 * max(f["iso"], 1e-9) + 1.5) and not f["flat"]
        p_morph = D.HP["morph_spike_p"] if spike_sig else D.HP["neutral_p"]
    if len(nb) == 0 or not np.isfinite(coh):
        p_coh = D.HP["neutral_p"]
    else:
        p_coh = float(D.sigmoid(D.HP["coh_slope"] * (coh - D.HP["coh_mid"])))
        p_coh = min(max(p_coh, D.HP["prior_floor"]), D.HP["prior_ceil"])
    return dict(gate=bool(g), reasons="|".join(reasons), n_nb=len(nb), coh=float(coh) if np.isfinite(coh) else np.nan,
                p_prior=float(p_prior), p_if_gated=float(p_raw), p_morph=float(p_morph), p_coh=float(p_coh), tag=tag,
                h2_or_flat=bool(f["flat"]), m4=f["m4"], m8=f["m8"], iso=f["iso"], end_run=f["end_run"])
