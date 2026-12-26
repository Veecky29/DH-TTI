#!/usr/bin/env python
"""Shared data loading, scenario injection, baseline context construction and frozen TSFM wrappers for DH-TTI.
Frozen TSFMs: Chronos-2 (amazon/chronos-2), TimesFM-2.5-200M (google/timesfm-2.5-200m-pytorch).
Univariate, context W=512, horizon H=96. Metrics MAE/RMSE/CRPS on h=1..24 and h=1..96.
"""
import os, sys, json, time, math, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)   # repository root
# Benchmark CSVs (see scripts/download_data.sh). Override with the DHTTI_DATA environment variable.
DATA = os.environ.get("DHTTI_DATA", os.path.join(ROOT, "data"))
W, H = 512, 96
QLEV = np.round(np.arange(0.1, 0.91, 0.1), 2)
NQ = len(QLEV)
UGRID = (np.arange(999) + 0.5) / 999.0  # sample grid for mixture inversion

DATASETS = {
    # name: (path, period, train_end, test_start, n_channels)
    "ETTh1":       ("ETT-small/ETTh1.csv", 24, 12*30*24, 12*30*24 + 4*30*24, 7),
    "ETTm2":       ("ETT-small/ETTm2.csv", 96, 12*30*24*4, (12*30*24 + 4*30*24)*4, 7),
    "Electricity": ("electricity/electricity.csv", 24, None, None, 24),
    "Weather":     ("weather/weather.csv", 144, None, None, 16),
    "Traffic":     ("traffic/traffic.csv", 24, None, None, 24),
}

def load_dataset(name):
    path, period, tr_end, te_start, nch = DATASETS[name]
    df = pd.read_csv(os.path.join(DATA, path))
    vals = df.drop(columns=["date"]).values.astype(np.float64)
    n = len(vals)
    if tr_end is None:
        tr_end = int(n * 0.7); te_start = int(n * 0.8)
    C = vals.shape[1]
    if C > nch:
        chans = np.unique(np.linspace(0, C - 1, nch).round().astype(int))
    else:
        chans = np.arange(C)
    return vals, period, tr_end, te_start, chans

# ---------------------------------------------------------------- scenarios
SCENARIOS = ["clean", "spike_k1", "spike_k3", "spike_k6", "burst4", "dropout12",
             "offset8", "regime8", "real_jump"]

def inject(ctx, fut, scen, sigma, rng):
    """ctx: (W,) clean context, fut: (H,) clean future. Returns modified copies."""
    x = ctx.copy(); y = fut.copy()
    if scen == "clean" or scen == "real_jump":
        pass
    elif scen.startswith("spike_k"):
        k = int(scen[-1])
        sgn = rng.choice([-1.0, 1.0])
        x[-k] += sgn * 6.0 * sigma
    elif scen == "burst4":
        x[-4:] += 6.0 * sigma
    elif scen == "dropout12":
        x[-12:] = 0.0
    elif scen == "offset8":
        x[-8:] += 3.0 * sigma
    elif scen == "regime8":
        x[-8:] += 3.0 * sigma
        y += 3.0 * sigma
    else:
        raise ValueError(scen)
    return x, y

# ---------------------------------------------------------------- H2 sanitizer
def _fill_nan_linear(a):
    a = a.copy(); idx = np.arange(len(a)); m = np.isnan(a)
    if m.all():
        return np.zeros_like(a)
    a[m] = np.interp(idx[m], idx[~m], a[~m])
    return a

def reference(x, period, guard=16):
    """Robust seasonal reference estimated ONLY from the pre-tail history x[:-guard].
    Seasonal profile = per-phase median over complete cycles in the clean history;
    local level = median of de-seasonalised residuals in the last clean steps.
    The near-origin tail is never used, so sustained tail corruptions cannot contaminate it."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    hist = x[:L - guard].copy()
    Lh = len(hist)
    if period > 1 and Lh >= 3 * period:
        ncyc = Lh // period
        tailh = hist[Lh - ncyc * period:]
        ph0 = (Lh - ncyc * period) % period
        phases = (np.arange(len(tailh)) + ph0) % period
        prof_phase = np.array([np.nanmedian(tailh[phases == p]) if np.any(phases == p) else np.nan for p in range(period)])
        prof_phase = _fill_nan_linear(prof_phase)
        prof = prof_phase[np.arange(L) % period]
    else:
        prof = np.full(L, np.nanmedian(hist))
    r = hist - prof[:Lh]
    recent = max(period, 24)
    lvl = np.nanmedian(r[-recent:])
    return prof + lvl

def h2_sanitize(x, period, w=16, tau=5.0, force_window=None, expand=True):
    """H2 = artifact hypothesis: robust seasonal-median sanitisation of the near-origin tail.
    Flags tail points whose deviation from the pre-tail reference exceeds tau robust scales,
    plus dropout (exact zeros / flatlines unusual for the channel). If >=50% of the last 8 steps
    are flagged, the flagged block is expanded back to the start of the deviation (up to w steps).
    Flagged points are imputed by the reference."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    ref = reference(x, period, guard=w)
    r = x - ref
    base = r[:L - w]
    mad = 1.4826 * np.median(np.abs(base - np.median(base)))
    scale = max(mad, 1e-3 * (np.std(base) + 1e-12), 1e-9)
    z = np.abs(r) / scale
    tail = np.zeros(L, dtype=bool); tail[L - w:] = True
    flag = tail & (z > tau)
    zero_hist = np.mean(x[:L - w] == 0.0)
    if zero_hist < 0.05:
        flag |= tail & (x == 0.0)
    rep_hist = np.mean(np.diff(x[:L - w]) == 0.0)
    if rep_hist < 0.05:
        for i in range(L - w + 2, L):
            if x[i] == x[i-1] == x[i-2]:
                flag[i-2:i+1] = True
    # stuck-at-constant freeze (flatline) whose frozen value is not far from the reference:
    # flag the frozen run touching the origin when it is unusually long versus the pre-tail history.
    try:
        import dhtti as _D
        st_, er_ = _D.stuck_signature(x, tail=w)
        if st_:
            flag[L - er_:] = True
    except ImportError:
        pass
    if force_window is not None:
        flag[:] = False; flag[L - force_window:] = True
    if not flag.any():
        return x.copy(), flag, False
    if expand and force_window is None:
        last8 = flag[L - 8:]
        if last8.mean() >= 0.5:
            i = np.where(flag)[0].min()
            j = i - 1
            while j >= L - w and z[j] > tau / 2:
                flag[j] = True; j -= 1
            ii = np.where(flag)[0]
            flag[ii.min():ii.max() + 1] = True
    out = x.copy(); out[flag] = ref[flag]
    return out, flag, True

# ---------------------------------------------------------------- Credal-TTA (Du & Tang 2026)
class _G:
    __slots__ = ("mu", "sigma", "s")
    def __init__(self, mu, sigma, s): self.mu = mu; self.sigma = max(sigma, 1e-6); self.s = s

def _upd(g, x, sn):
    es = sn * g.s; eps = 1e-8
    kinv = 1.0 / (g.sigma**2 + eps) + 1.0 / (es**2 + eps)
    k = 1.0 / (kinv + eps)
    mu = k * (g.mu / (g.sigma**2 + eps) + x / (es**2 + eps))
    sg = max(math.sqrt(k), sn * 0.2)
    return _G(mu, sg, g.s)

def _init_cs(data):
    m = float(np.mean(data)); s = float(np.std(data))
    return [_G(m - s, 0.5 * s, 0.1), _G(m + s, 0.5 * s, 5.0), _G(m, s, 1.0)]

def _diam(cs):
    d = 0.0
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            d = max(d, math.hypot(cs[i].mu - cs[j].mu, cs[i].sigma - cs[j].sigma))
    return d

def credal_tta_context_start(x, L_min=10, eps=0.5, lam_fixed=1.2, lam_hard=2.5, T0=50):
    """Run HCA + Reset-and-Grow over the context x (length W). Returns dict with
    context start index for the 'code' variant (fixed lambda=1.2, official repo defaults)
    and the 'paper' variant (adaptive lambda = mu_rho + 3 sigma_rho from burn-in)."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    burn = x[:T0]
    sn = 0.1 * np.std(np.diff(burn)) if len(burn) > 10 else 0.1 * np.std(burn)
    sn = max(sn, 1e-9)
    # burn-in health check (official code), collect burn-in ratios
    cs = _init_cs(burn[:5]); prev = _diam(cs); ratios = [1.0]; restarted = False
    burn_used = burn
    for t in range(5, len(burn)):
        cs = [_upd(g, burn[t], sn) for g in cs]
        cd = _diam(cs); rho = cd / (prev + eps); ratios.append(rho)
        if rho > lam_hard and not restarted:
            restarted = True
            lb = min(t, 10); recent = burn[t - lb + 1:t + 1]
            xb = float(np.mean(recent)); sh = float(np.std(recent)) + 1e-8
            cs = [_G(xb - 3*sh, sh, 0.1), _G(xb + 3*sh, sh, 5.0), _G(xb, 3*sh, 1.0)]
            prev = _diam(cs)
            rem = burn[t:]
            burn_used = rem if len(rem) >= 20 else burn[max(0, t - 10):]
            break
        prev = cd
    lam_adapt = float(np.mean(ratios) + 3 * np.std(ratios)) if len(ratios) > 5 else lam_fixed
    out = {}
    for variant, lam in (("code", lam_fixed), ("paper", lam_adapt)):
        cs = _init_cs(burn_used); prev = _diam(cs)
        S = 0; resets = []
        for t in range(L):
            cs = [_upd(g, x[t], sn) for g in cs]
            cd = _diam(cs); rho = cd / (prev + eps); prev = cd
            if t < 5 and variant:
                pass
            if rho > lam and t >= 5:
                S = t; resets.append(t)
                # reset credal set with recent context (official code: context[-20:] if len>=10)
                start_tmp = min(max(S, t - L_min + 1), t)
                ctx_len = t - start_tmp + 1
                if ctx_len >= 10:
                    cs = _init_cs(x[max(0, t - 19):t + 1]); prev = _diam(cs)
        t = L - 1
        # Reset-and-Grow with minimum-context safeguard (paper Eq. 25 prose / official code intent)
        start = max(S, t - L + 1)
        if t - start + 1 < L_min:
            start = max(0, t - L_min + 1)
        recent_resets = [r for r in resets if r >= L - 16]
        out[variant] = dict(start=int(start), n_resets=len(resets), last_reset=(int(resets[-1]) if resets else -1),
                            reset_near_origin=bool(len(recent_resets) > 0), lam=float(lam))
    return out

# ---------------------------------------------------------------- distributions / metrics
def qfunc_samples(q):
    """q: (..., NQ) quantile values at QLEV -> samples on UGRID via linear interp (flat extrap)."""
    q = np.asarray(q)
    idx = np.clip(np.searchsorted(QLEV, UGRID, side="right") - 1, 0, NQ - 2)
    x0 = QLEV[idx]; x1 = QLEV[idx + 1]
    wgt = np.clip((UGRID - x0) / (x1 - x0), 0.0, 1.0)
    return q[..., idx] * (1 - wgt) + q[..., idx + 1] * wgt

MIX_G = 399  # samples per quantile function for mixture inversion (set below)

MIX_G = 999  # samples per quantile function for mixture inversion

def _mix_grid(G):
    ug = (np.arange(G) + 0.5) / G
    qi = np.clip(np.searchsorted(QLEV, ug, side="right") - 1, 0, NQ - 2)
    x0 = QLEV[qi]; x1 = QLEV[qi + 1]
    wgt = np.clip((ug - x0) / (x1 - x0), 0.0, 1.0)
    return qi, wgt

_GPU_OK = None
def _gpu_ok():
    global _GPU_OK
    if _GPU_OK is None:
        try:
            import torch
            _GPU_OK = bool(torch.cuda.is_available())
        except Exception:
            _GPU_OK = False
    return _GPU_OK

def mix_quantiles(q1, q2, w1, G=None):
    """Quantiles of the mixture w1*F1 + (1-w1)*F2.
    Vectorised O(G log G): pool G samples of each quantile function with weights
    w1/G and (1-w1)/G, sort the pooled samples, take the weighted cumulative mass (CDF),
    and read off the first pooled value whose CDF reaches each requested level.
    Runs on the GPU (torch) when CUDA is available (~0.03 s for (300,96,9)), else on CPU in row chunks."""
    G = MIX_G if G is None else G
    if _gpu_ok():
        return _mix_quantiles_gpu(q1, q2, w1, G)
    return _mix_quantiles_cpu(q1, q2, w1, G)

def _mix_quantiles_gpu(q1, q2, w1, G):
    import torch
    dev = "cuda"
    qi, wgt = _mix_grid(G)
    qi_t = torch.tensor(qi, device=dev); w_t = torch.tensor(wgt, device=dev, dtype=torch.float64)
    A = torch.as_tensor(np.asarray(q1, dtype=np.float64), device=dev)
    B = torch.as_tensor(np.asarray(q2, dtype=np.float64), device=dev)
    shp = tuple(A.shape[:-1])
    A = A.reshape(-1, NQ); B = B.reshape(-1, NQ)
    out = torch.empty((A.shape[0], NQ), device=dev, dtype=torch.float64)
    CH = 16384
    for st in range(0, A.shape[0], CH):
        Aa = A[st:st+CH]; Bb = B[st:st+CH]
        s1 = torch.sort(Aa[:, qi_t] * (1 - w_t) + Aa[:, qi_t + 1] * w_t, dim=-1).values
        s2 = torch.sort(Bb[:, qi_t] * (1 - w_t) + Bb[:, qi_t + 1] * w_t, dim=-1).values
        vals = torch.cat([s1, s2], dim=-1)
        vals_s, order = torch.sort(vals, dim=-1, stable=True)
        w_s = torch.where(order >= G, torch.full((), (1.0 - w1) / G, device=dev, dtype=torch.float64),
                          torch.full((), w1 / G, device=dev, dtype=torch.float64))
        cdf = torch.cumsum(w_s, dim=-1)
        P = 2 * G
        for k, ql in enumerate(QLEV):
            ge = cdf >= float(ql) - 1e-12
            first = ge.to(torch.uint8).argmax(dim=-1)
            idx = torch.where(ge.any(dim=-1), first, torch.full_like(first, P - 1))
            out[st:st+CH, k] = vals_s.gather(-1, idx[:, None])[:, 0]
    return out.reshape(shp + (NQ,)).cpu().numpy()

def _mix_quantiles_cpu(q1, q2, w1, G):
    qi, wgt = _mix_grid(G)
    q1 = np.asarray(q1, dtype=np.float64); q2 = np.asarray(q2, dtype=np.float64)
    shp = q1.shape[:-1]
    a_ = q1.reshape(-1, NQ); b_ = q2.reshape(-1, NQ)
    out = np.empty((a_.shape[0], NQ))
    CH = 4096
    for st in range(0, a_.shape[0], CH):
        A = a_[st:st+CH]; B = b_[st:st+CH]
        s1 = np.sort(A[:, qi] * (1 - wgt) + A[:, qi + 1] * wgt, axis=-1)
        s2 = np.sort(B[:, qi] * (1 - wgt) + B[:, qi + 1] * wgt, axis=-1)
        vals = np.concatenate([s1, s2], axis=-1)
        order = np.argsort(vals, axis=-1, kind="stable")
        vals_s = np.sort(vals, axis=-1)
        w_s = np.where(order >= G, (1.0 - w1) / G, w1 / G)
        cdf = np.cumsum(w_s, axis=-1)
        P = 2 * G
        for k, ql in enumerate(QLEV):
            ge = cdf >= ql - 1e-12
            idx = np.where(ge.any(axis=-1), ge.argmax(axis=-1), P - 1)
            out[st:st+CH, k] = vals_s[np.arange(len(vals_s)), idx]
    return out.reshape(shp + (NQ,))

def pinball_crps(q, y):
    """q: (..., H, NQ), y: (..., H). Returns per-item CRPS approx = 2*mean_q pinball, per horizon step."""
    yb = y[..., None]
    d = yb - q
    pb = np.maximum(QLEV * d, (QLEV - 1) * d)
    return 2.0 * pb.mean(axis=-1)

def metrics_from(point, q, y):
    """point: (N,H), q: (N,H,NQ), y:(N,H) -> dict of per-window arrays"""
    e = point - y
    crps = pinball_crps(q, y)
    return dict(
        mae24=np.abs(e[:, :24]).mean(1), rmse24=np.sqrt((e[:, :24]**2).mean(1)), crps24=crps[:, :24].mean(1),
        mae96=np.abs(e).mean(1), rmse96=np.sqrt((e**2).mean(1)), crps96=crps.mean(1),
    )

# ---------------------------------------------------------------- models
class Chronos2:
    name = "chronos2"
    def __init__(self):
        import torch
        from chronos import BaseChronosPipeline
        self.torch = torch
        self.p = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    def predict(self, ctxs, batch_size=256):
        torch = self.torch
        inp = [torch.tensor(np.asarray(c, dtype=np.float32))[None, :] for c in ctxs]
        qs, ms = self.p.predict_quantiles(inp, prediction_length=H, quantile_levels=list(QLEV), batch_size=batch_size)
        q = np.stack([a[0].float().cpu().numpy() for a in qs]); m = np.stack([a[0].float().cpu().numpy() for a in ms])
        return m.astype(np.float64), q.astype(np.float64)

class TimesFM25:
    name = "timesfm25"
    def __init__(self):
        import timesfm
        self.m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        self.m.compile(timesfm.ForecastConfig(max_context=W, max_horizon=128, normalize_inputs=True,
                       use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=False,
                       fix_quantile_crossing=True, per_core_batch_size=256))
    def predict(self, ctxs, batch_size=256):
        pts, qs = [], []
        for i in range(0, len(ctxs), 1024):
            chunk = [np.asarray(c, dtype=np.float32) for c in ctxs[i:i+1024]]
            pt, qt = self.m.forecast(horizon=H, inputs=chunk)
            pts.append(np.asarray(pt)[:, :H]); qs.append(np.asarray(qt)[:, :H, 1:10])
        return np.concatenate(pts).astype(np.float64), np.concatenate(qs).astype(np.float64)

# ---------------------------------------------------------------- main experiment
def build_windows(name, n_origins=48, seed=0):
    vals, period, tr_end, te_start, chans = load_dataset(name)
    n = len(vals)
    train_std = vals[:tr_end].std(0)
    origins = np.linspace(te_start, n - H, n_origins).round().astype(int)
    rng = np.random.default_rng(seed)
    items = []  # each: dict(ds, ch, origin, ctx, fut, sigma)
    for c in chans:
        s = vals[:, c]
        for t in origins:
            ctx = s[t - W:t].copy(); fut = s[t:t + H].copy()
            if np.isnan(ctx).any() or np.isnan(fut).any():
                continue
            sig = np.std(ctx[:W - 24])
            if sig < 1e-8: sig = train_std[c]
            items.append(dict(ch=int(c), origin=int(t), ctx=ctx, fut=fut, sigma=float(sig)))
    # real high-jump windows: top 10% by near-origin jump score on clean data
    scores = []
    for it in items:
        x = it["ctx"]
        ref = reference(x, period)
        r = x - ref; base = r[:W - 16]
        mad = 1.4826 * np.median(np.abs(base - np.median(base)))
        scale = max(mad, 1e-3 * np.std(base), 1e-9)
        zt = np.abs(r[W - 8:]) / scale
        # level change: |median(last 8) - median(previous 48)| / scale
        lvl = abs(np.median(x[W-8:]) - np.median(x[W-56:W-8])) / scale
        it["jump_score"] = float(max(zt.max(), lvl))
        # persistence of the jump into the future (diagnostic only)
        fut_lvl = abs(np.median(it["fut"][:24]) - np.median(x[W-56:W-8])) / scale
        it["fut_shift"] = float(fut_lvl)
        scores.append(it["jump_score"])
    scores = np.array(scores)
    thr = np.quantile(scores, 0.90)
    for it in items:
        it["is_real_jump"] = bool(it["jump_score"] >= thr)
    return items, period, train_std, chans

def run(model_name, datasets, n_origins, outdir, seed=0):
    os.makedirs(outdir, exist_ok=True)
    model = Chronos2() if model_name == "chronos2" else TimesFM25()
    t_all = time.time()
    rows = []
    diag_rows = []
    for ds in datasets:
        t0 = time.time()
        items, period, train_std, chans = build_windows(ds, n_origins, seed)
        N = len(items)
        rng = np.random.default_rng(1234)
        scale = np.array([it["sigma"] for it in items])
        real_mask = np.array([it["is_real_jump"] for it in items])
        print(f"[{model_name}] {ds}: {N} windows, {len(chans)} channels, period={period}, real-jump windows={real_mask.sum()}", flush=True)
        for scen in SCENARIOS:
            if scen == "real_jump":
                idx = np.where(real_mask)[0]
                xs = [items[i]["ctx"] for i in idx]; ys = [items[i]["fut"] for i in idx]
            else:
                idx = np.arange(N)
                xs, ys = [], []
                for i in idx:
                    x, y = inject(items[i]["ctx"], items[i]["fut"], scen, items[i]["sigma"], rng)
                    xs.append(x); ys.append(y)
            Y = np.stack(ys); sc = scale[idx]
            # H2 contexts
            h2_ctx, h2_trig, h2f_ctx = [], [], []
            for x in xs:
                o, fl, trig = h2_sanitize(x, period)
                h2_ctx.append(o); h2_trig.append(trig)
                of, _, _ = h2_sanitize(x, period, force_window=16)
                h2f_ctx.append(of)
            # Credal contexts
            cred = {"code": [], "paper": []}
            cred_info = {"code": [], "paper": []}
            for x in xs:
                r = credal_tta_context_start(x)
                for v in ("code", "paper"):
                    cred[v].append(np.asarray(x)[r[v]["start"]:])
                    cred_info[v].append(r[v])
            # forecasts (batched together)
            allctx = [np.asarray(x) for x in xs] + h2_ctx + h2f_ctx + cred["code"] + cred["paper"]
            P, Q = model.predict(allctx)
            n = len(xs)
            branches = {
                "Raw(H1)": (P[:n], Q[:n]),
                "CleanMedian(H2)": (P[n:2*n], Q[n:2*n]),
                "H2-forced16": (P[2*n:3*n], Q[2*n:3*n]),
                "CredalTTA(code)": (P[3*n:4*n], Q[3*n:4*n]),
                "CredalTTA(paper)": (P[4*n:5*n], Q[4*n:5*n]),
            }
            p1, q1 = branches["Raw(H1)"]; p2, q2 = branches["CleanMedian(H2)"]
            qm = mix_quantiles(q1, q2, 0.5)
            pm = np.median(qfunc_samples(qm), axis=-1)
            branches["DHTTI-Mix(0.5)"] = (pm, qm)
            branches["DHTTI-Mean(0.5)"] = (0.5 * (p1 + p2), 0.5 * (q1 + q2))  # quantile-average (secondary)
            # oracle over mixture weights 0..1 step 0.1 (per window, per horizon slice, by CRPS)
            wgrid = np.round(np.arange(0, 1.01, 0.1), 2)
            mix_crps = []
            mix_store = []
            for w in wgrid:
                qw = q1 if w == 1.0 else (q2 if w == 0.0 else mix_quantiles(q1, q2, w))
                mix_store.append(qw)
                mix_crps.append(pinball_crps(qw, Y))
            mix_crps = np.stack(mix_crps)  # (nw, n, H)
            oracle = {}
            for hs, Hn in (("24", 24), ("96", 96)):
                c = mix_crps[:, :, :Hn].mean(-1)  # (nw, n)
                bw = c.argmin(0)
                oracle[hs] = (bw, c.min(0))
            for mname, (pp, qq) in branches.items():
                mm = metrics_from(pp, qq, Y)
                for j in range(n):
                    i = idx[j]
                    row = dict(model=model_name, dataset=ds, scenario=scen, method=mname, window=int(i),
                               ch=items[i]["ch"], origin=items[i]["origin"], sigma=float(sc[j]))
                    for k, v in mm.items():
                        row[k] = float(v[j]); row[k + "_n"] = float(v[j] / sc[j])
                    rows.append(row)
            # oracle rows
            for j in range(n):
                i = idx[j]
                row = dict(model=model_name, dataset=ds, scenario=scen, method="DHTTI-Oracle", window=int(i),
                           ch=items[i]["ch"], origin=items[i]["origin"], sigma=float(sc[j]))
                for hs in ("24", "96"):
                    bw, cmin = oracle[hs]
                    row["crps" + hs] = float(cmin[j]); row["crps" + hs + "_n"] = float(cmin[j] / sc[j])
                    row["oracle_w" + hs] = float(wgrid[bw[j]])
                    qw = mix_store[bw[j]]
                    pmed = np.median(qfunc_samples(qw[j]), axis=-1)
                    Hn = int(hs)
                    row["mae" + hs] = float(np.abs(pmed[:Hn] - Y[j, :Hn]).mean()); row["mae" + hs + "_n"] = row["mae" + hs] / sc[j]
                    row["rmse" + hs] = float(np.sqrt(((pmed[:Hn] - Y[j, :Hn])**2).mean())); row["rmse" + hs + "_n"] = row["rmse" + hs] / sc[j]
                rows.append(row)
            # diagnostics
            for j in range(n):
                i = idx[j]
                diag_rows.append(dict(model=model_name, dataset=ds, scenario=scen, window=int(i),
                    h2_trigger=bool(h2_trig[j]),
                    credal_code_ctxlen=int(len(cred["code"][j])), credal_code_reset_near=cred_info["code"][j]["reset_near_origin"],
                    credal_code_last_reset=cred_info["code"][j]["last_reset"],
                    credal_paper_ctxlen=int(len(cred["paper"][j])), credal_paper_reset_near=cred_info["paper"][j]["reset_near_origin"],
                    credal_paper_last_reset=cred_info["paper"][j]["last_reset"], credal_paper_lam=cred_info["paper"][j]["lam"],
                    jump_score=items[i]["jump_score"], fut_shift=items[i]["fut_shift"]))
            print(f"   {scen}: done ({time.time()-t0:.1f}s)", flush=True)
        print(f"[{model_name}] {ds} finished in {time.time()-t0:.1f}s", flush=True)
    df = pd.DataFrame(rows); dd = pd.DataFrame(diag_rows)
    df.to_csv(os.path.join(outdir, f"per_window_{model_name}_{'-'.join(datasets)}.csv"), index=False)
    dd.to_csv(os.path.join(outdir, f"diagnostics_{model_name}_{'-'.join(datasets)}.csv"), index=False)
    print(f"[{model_name}] ALL done in {time.time()-t_all:.1f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default="ETTh1,Electricity,Weather,Traffic")
    ap.add_argument("--origins", type=int, default=48)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    run(a.model, a.datasets.split(","), a.origins, a.out)
