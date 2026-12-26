"""GPU mixture and metric evaluation utilities for DH-TTI."""
import numpy as np, torch
QLEV = np.round(np.arange(0.1, 0.91, 0.1), 2); NQ = len(QLEV)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
G = 999
ug = (np.arange(G) + 0.5) / G
qi = np.clip(np.searchsorted(QLEV, ug, side="right") - 1, 0, NQ - 2)
x0 = QLEV[qi]; x1 = QLEV[qi + 1]
wgt = np.clip((ug - x0) / (x1 - x0), 0.0, 1.0)
QI = torch.tensor(qi, device=DEV); WT = torch.tensor(wgt, device=DEV, dtype=torch.float32)
UG_T = torch.tensor(ug, device=DEV, dtype=torch.float32)
QL = torch.tensor(QLEV, device=DEV, dtype=torch.float32)

def T(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=DEV)

def _samples(Q):
    """Q (..., NQ) -> samples (..., G) of the piecewise-linear quantile function."""
    return Q[..., QI] * (1 - WT) + Q[..., QI + 1] * WT

def mix_cdf(q1, q2, w):
    """Quantiles of mixture w*F1 + (1-w)*F2 with per-row weight w. q1,q2: (n,H,NQ) tensors; w: (n,) tensor."""
    n, Hh, _ = q1.shape
    w = w.clamp(0, 1)
    out = torch.empty_like(q1)
    CH = max(1, 2_000_000 // (Hh * 2 * G) * 64)
    CH = 2048
    for st in range(0, n, CH):
        A = q1[st:st+CH]; B = q2[st:st+CH]; ww = w[st:st+CH]
        s1 = torch.sort(_samples(A), dim=-1).values
        s2 = torch.sort(_samples(B), dim=-1).values
        vals = torch.cat([s1, s2], dim=-1)
        vals_s, order = torch.sort(vals, dim=-1, stable=True)
        w_s = torch.where(order >= G, ((1 - ww) / G)[:, None, None], (ww / G)[:, None, None])
        cdf = torch.cumsum(w_s, dim=-1)
        P = 2 * G
        for k in range(NQ):
            ge = cdf >= float(QLEV[k]) - 1e-6
            first = ge.to(torch.uint8).argmax(dim=-1)
            idx = torch.where(ge.any(dim=-1), first, torch.full_like(first, P - 1))
            out[st:st+CH, :, k] = vals_s.gather(-1, idx[..., None])[..., 0]
    # exact endpoints
    out[w >= 1.0] = q1[w >= 1.0]; out[w <= 0.0] = q2[w <= 0.0]
    return out

def median_of(q):
    """Median from the quantile function via the same linear interpolation grid (level 0.5)."""
    s = _samples(q)
    j = int(np.searchsorted(ug, 0.5))
    # interpolate between grid points around 0.5
    j0 = max(j - 1, 0)
    u0, u1 = ug[j0], ug[min(j0 + 1, G - 1)]
    a = 0.0 if u1 == u0 else float((0.5 - u0) / (u1 - u0))
    return s[..., j0] * (1 - a) + s[..., min(j0 + 1, G - 1)] * a

def metrics(point, q, y, sig):
    """point (n,H), q (n,H,NQ), y (n,H), sig (n,) -> dict of normalised per-window arrays (numpy)."""
    e = point - y
    d = y[..., None] - q
    pb = torch.maximum(QL * d, (QL - 1) * d)
    crps = 2.0 * pb.mean(-1)
    r = dict(
        crps24=crps[:, :24].mean(1), mae24=e[:, :24].abs().mean(1), rmse24=(e[:, :24] ** 2).mean(1).sqrt(),
        crps96=crps.mean(1), mae96=e.abs().mean(1), rmse96=(e ** 2).mean(1).sqrt())
    return {k: (v / sig).cpu().numpy() for k, v in r.items()}

def crps_per_step(q, y):
    d = y[..., None] - q
    pb = torch.maximum(QL * d, (QL - 1) * d)
    return 2.0 * pb.mean(-1)

WGRID = np.round(np.arange(0, 1.01, 0.1), 2)

def oracle(q1, q2, y, sig):
    """Hindsight best mixture weight per window, chosen separately for the 24-step and 96-step CRPS."""
    cs = []; qs = []
    for wv in WGRID:
        qw = mix_cdf(q1, q2, torch.full((q1.shape[0],), float(wv), device=DEV))
        qs.append(qw); cs.append(crps_per_step(qw, y))
    cs = torch.stack(cs); qs = torch.stack(qs)
    res = {}
    n = q1.shape[0]
    for hs, Hn in (("24", 24), ("96", 96)):
        c = cs[:, :, :Hn].mean(-1); bw = c.argmin(0)
        qw = qs[bw, torch.arange(n, device=DEV)]
        pm = median_of(qw)
        e = pm - y
        res["crps" + hs] = (c.min(0).values / sig).cpu().numpy()
        res["mae" + hs] = (e[:, :Hn].abs().mean(1) / sig).cpu().numpy()
        res["rmse" + hs] = ((e[:, :Hn] ** 2).mean(1).sqrt() / sig).cpu().numpy()
        res["w" + hs] = WGRID[bw.cpu().numpy()]
    return res
