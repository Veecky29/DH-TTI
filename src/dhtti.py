"""Causal DH-TTI components.

Every function only reads observations up to the forecast origin t (context x = series[t-W:t]).
Neighbour correlations are estimated on the TRAINING split (deseasonalised first differences),
i.e. clean historical data far before any test origin.
"""
import numpy as np

TAIL = 16          # near-origin tail inspected by the gate / prior
PERIODS = {"ETTh1": 24, "Electricity": 24, "Weather": 144, "Traffic": 24}
NO_ORIGINS = {"ETTh1": 32, "Electricity": 10, "Weather": 14, "Traffic": 10}   # same windows as premise run

# Fixed hyper-parameters (identical for all datasets and both models)
HP = dict(
    gate_q=0.95,          # per-channel clean-validation quantile for gate thresholds
    gate_floor_lvl=1.5,   # minimum threshold for level statistics (robust-z units)
    gate_floor_iso=2.0,   # minimum threshold for isolated-spike statistic
    flat_zero_run=4,      # >=4 consecutive exact zeros in tail (if zeros rare in history) -> dropout signature
    flat_const_run=6,     # >=6 consecutive identical values in tail (if repeats rare) -> stuck-sensor signature
    nb_topk=5, nb_min_corr=0.3,
    coh_mid=0.40, coh_slope=8.0,     # prior from coherence: sigmoid(slope*(ratio-mid))
    prior_floor=0.03, prior_ceil=0.97,
    morph_spike_p=0.05,   # p(H1) when isolated 1-2 step spike signature
    morph_flat_p=0.02,    # p(H1) when flatline/dropout signature
    neutral_p=0.5,
    fs_eta=3.0, fs_xi=0.10,   # Fixed-Share step size and sharing rate
    spike_iso_mult=1.0,
)

def zseries(x, ref_fn, period, tail=TAIL):
    """Robust residual series in robust-scale units, reference = seasonal median from pre-tail history
    (same reference as run_premise.reference / H2 sanitizer)."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    ref = ref_fn(x, period, guard=tail)
    r = x - ref; base = r[:L - tail]
    mad = 1.4826 * np.median(np.abs(base - np.median(base)))
    scale = max(mad, 1e-3 * (np.std(base) + 1e-12), 1e-9)
    return r / scale, scale, ref

def _run_lengths(v):
    out = []; cur = 1
    for i in range(1, len(v)):
        if v[i] == v[i - 1]: cur += 1
        else: out.append(cur); cur = 1
    out.append(cur)
    return np.array(out)

def end_const_run(x, tail=TAIL):
    """Length of the run of identical values touching the forecast origin (searched inside the tail)."""
    xt = np.asarray(x, dtype=np.float64)[len(x) - tail:]
    k = 1
    for i in range(len(xt) - 1, 0, -1):
        if xt[i] == xt[i - 1]: k += 1
        else: break
    return k

def stuck_signature(x, tail=TAIL):
    """Stuck-at-constant (sensor freeze) signature that also works on quantised / naturally repeating channels.
    The run of identical values touching the origin must be >= flat_const_run AND longer than the 99% quantile of
    identical-run lengths in the pre-tail history (and > 3). Causal: uses only x."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    er = end_const_run(x, tail)
    if er < HP["flat_const_run"]:
        return False, er
    q = float(np.quantile(_run_lengths(x[:L - tail]), 0.99))
    return bool(er > max(q, 3.0)), er

def chan_stats(x, ref_fn, period, tail=TAIL):
    """Causal tail statistics for one channel."""
    x = np.asarray(x, dtype=np.float64); L = len(x)
    z, scale, ref = zseries(x, ref_fn, period, tail)
    tl = z[L - tail:]; a = np.abs(tl); xt = x[L - tail:]
    iso = np.array([a[i] - max(a[i-1] if i > 0 else 0.0, a[i+1] if i < tail-1 else 0.0) for i in range(tail)])
    # flatline / dropout runs
    zero_hist = np.mean(x[:L - tail] == 0.0)
    zrun = cur = 0
    for v in xt:
        cur = cur + 1 if v == 0.0 else 0; zrun = max(zrun, cur)
    flat_zero = (zrun >= HP["flat_zero_run"]) and (zero_hist < 0.05)
    rep_hist = np.mean(np.diff(x[:L - tail]) == 0.0)
    crun = cur = 1
    for i in range(1, tail):
        cur = cur + 1 if xt[i] == xt[i-1] else 1; crun = max(crun, cur)
    flat_const = (crun >= HP["flat_const_run"]) and (rep_hist < 0.05)
    # length of anomalous excursion touching the origin: consecutive tail steps (from the end) with |z|>3
    k = 0
    for i in range(tail - 1, -1, -1):
        if a[i] > 3.0: k += 1
        else: break
    d = dict(z=z, tl=tl, scale=scale, ref=ref,
                m4=float(abs(np.median(tl[-4:]))), m8=float(abs(np.median(tl[-8:]))),
                iso=float(iso.max()), iso_idx=int(iso.argmax()),
                lvl8=float(np.median(tl[-8:])), lvl4=float(np.median(tl[-4:])),
                flat=bool(flat_zero or flat_const), flat_zero=bool(flat_zero), flat_const=bool(flat_const),
                end_run=int(k), zero_run=int(zrun), const_run=int(crun), stuck=False, stuck_run=0)
    st_, er_ = stuck_signature(x)
    d["stuck"] = st_; d["stuck_run"] = int(er_)
    d["flat"] = bool(d["flat"] or st_)
    return d

class Gate:
    """Per-channel thresholds calibrated on CLEAN validation-split windows (between train and test)."""
    def __init__(self, panel, period, tr_end, te_start, ref_fn, W=512, H=96, n_val=60):
        C = panel.shape[1]
        vo = np.linspace(tr_end + W, te_start - H, n_val).round().astype(int)
        self.thr = {}
        self.val_ftr = {}
        for c in range(C):
            S = {k: [] for k in ("m4", "m8", "iso")}
            for t in vo:
                x = panel[t - W:t, c]
                if np.isnan(x).any(): continue
                f = chan_stats(x, ref_fn, period)
                for k in S: S[k].append(f[k])
            q = HP["gate_q"]
            self.thr[c] = dict(m4=max(np.quantile(S["m4"], q), HP["gate_floor_lvl"]),
                               m8=max(np.quantile(S["m8"], q), HP["gate_floor_lvl"]),
                               iso=max(np.quantile(S["iso"], q), HP["gate_floor_iso"]))

    def __call__(self, f, c):
        th = self.thr[c]
        reasons = []
        if f["m4"] > th["m4"]: reasons.append("lvl4")
        if f["m8"] > th["m8"]: reasons.append("lvl8")
        if f["iso"] > th["iso"]: reasons.append("iso")
        if f["flat"]: reasons.append("flat")
        return (len(reasons) > 0), reasons

def train_corr(panel, period, tr_end):
    """Pearson correlation of first differences on the TRAINING split (clean history)."""
    tr = panel[:tr_end].astype(np.float64)
    D = np.nan_to_num(np.diff(tr, axis=0))
    R = np.nan_to_num(np.corrcoef(D.T))
    np.fill_diagonal(R, 0.0)
    return R

def neighbours(R, c):
    rr = R[c]
    order = np.argsort(-np.abs(rr))
    nb = [int(j) for j in order[:HP["nb_topk"]] if abs(rr[j]) >= HP["nb_min_corr"]]
    return nb

def coherence(target_stats, nb, R, c, nb_stats):
    """Cross-channel coherence ratio: |r|-weighted mean |level shift| of neighbours (last 8 steps, robust-z)
    divided by |level shift| of the target channel. ~1 => neighbours moved as much as the target (coherent),
    ~0 => neighbours calm while target moved (isolated)."""
    if len(nb) == 0:
        return np.nan
    w = np.array([abs(R[c, j]) for j in nb])
    v = np.array([abs(nb_stats[j]["lvl8"]) for j in nb])
    nbmag = float(np.sum(w * v) / np.sum(w))
    return nbmag / (abs(target_stats["lvl8"]) + 0.5)

def sigmoid(u): return 1.0 / (1.0 + np.exp(-u))
def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6); return np.log(p / (1 - p))

def prior_h1(f, reasons, coh, n_nb):
    """Instantaneous prior p(H1 = real regime shift | context). Returns (p, tag)."""
    # morphology signatures
    spike_sig = ("iso" in reasons) and (f["end_run"] <= 2) and (f["m4"] <= 0.5 * max(f["iso"], 1e-9) + 1.5) and not f["flat"]
    if f["flat"]:
        return HP["morph_flat_p"], "morph_flat"
    if spike_sig:
        return HP["morph_spike_p"], "morph_spike"
    if n_nb == 0 or not np.isfinite(coh):
        return HP["neutral_p"], "neutral_nonb"
    p = sigmoid(HP["coh_slope"] * (coh - HP["coh_mid"]))
    p = min(max(p, HP["prior_floor"]), HP["prior_ceil"])
    return float(p), "coherence"

class FixedShare:
    """Two-expert Fixed-Share over {H1, H2}. State p = weight on H1.
    Update: p~ ∝ p exp(-eta*loss), renormalise, p <- (1-xi) p~ + xi/2."""
    def __init__(self, eta=None, xi=None):
        self.eta = HP["fs_eta"] if eta is None else eta
        self.xi = HP["fs_xi"] if xi is None else xi
        self.p = 0.5
    def update(self, l1, l2):
        a1 = self.p * np.exp(-self.eta * l1); a2 = (1 - self.p) * np.exp(-self.eta * l2)
        p = a1 / (a1 + a2 + 1e-300)
        self.p = (1 - self.xi) * p + self.xi * 0.5
        return self.p

def combine(p_prior, p_online):
    """Log-odds (product-of-experts) combination; if online is uninformative (0.5) result = prior."""
    return float(sigmoid(logit(p_prior) + logit(p_online)))
