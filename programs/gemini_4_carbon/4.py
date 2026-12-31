import math
import numpy as np
from scipy import signal

QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
REF_Q = np.array([-2.111, -1.285, -0.757, -0.349, 0.0, 0.349, 0.757, 1.285, 2.111], dtype=np.float64)

MAX_HIST = 8192
ABS_MAX_HIST = 12288
MAX_FLOAT = 1.79e308
CONST_TOL = 1e-14
SMALL_RNG = 1e-3
ZERO_FLOOR_RATIO = 0.35
CEIL_FRAC = 0.05

SPIKE_WIN = 5
SPIKE_SIGMA = 6.0

SEAS_MIN = 0.03
FFT_RATIO = 12.0
ACF_MIN = 0.25
SEAS_GAMMA = 0.25
SEAS_EWMA_W = 0.65
HIER_K = 2.5
LONG_MIN_FRAC = 0.90
MAX_HARM = 3

ETS_GRID = (
    (0.03, 0.0, 1.0), (0.10, 0.0, 1.0), (0.28, 0.0, 1.0),
    (0.60, 0.0, 1.0), (0.88, 0.0, 1.0),
    (0.16, 0.03, 0.86), (0.28, 0.05, 0.90), (0.20, 0.04, 0.96),
)
LOG_GRID = (
    (0.06, 0.0, 1.0), (0.20, 0.0, 1.0), (0.55, 0.0, 1.0),
    (0.18, 0.03, 0.84), (0.28, 0.05, 0.86),
)
HOLT_PEN = 1.02
THETA_DAMP = 0.985
BASE_ALPHA = 0.03
AR_LAGS = (1, 2, 3, 4)
AR_RIDGE = 0.05
AR_MAX_L1 = 0.97
ANCHOR_DECAY = 0.55
LOG_MAX_PHI = 0.86

ZI_ZERO_MIN = 0.20
TSB_ALPHAS = (0.04, 0.12)
BETA_K = 4.0

ENS_TEMP = 0.12
ENS_CUT = 0.35

VOL_ALPHA = 0.06
VOL_REVERT = 0.97
EMP_PRIOR_N = 25.0
PH_VOL_K = 3.0
CAL_PRIOR_N = 12.0
EPIST_W = 0.75

_UMAP = {
    'SEC': 'S', 'SECOND': 'S', 'MIN': 'T', 'MINUTE': 'T',
    'HR': 'H', 'HOUR': 'H', 'DAY': 'D', 'BD': 'B', 'C': 'B',
    'WK': 'W', 'WEEK': 'W', 'ME': 'M', 'MS': 'M', 'BM': 'M',
    'BMS': 'M', 'MON': 'M', 'MONTH': 'M', 'QE': 'Q', 'QS': 'Q',
    'BQ': 'Q', 'BQE': 'Q', 'BQS': 'Q', 'QUARTER': 'Q',
    'Y': 'A', 'YE': 'A', 'YS': 'A', 'AS': 'A', 'YEAR': 'A',
}
_FBASE = {
    'S': (60.0, 3600.0, 86400.0, 604800.0),
    'T': (60.0, 1440.0, 10080.0),
    'H': (24.0, 168.0, 8766.0),
    'D': (7.0, 365.25),
    'B': (5.0, 260.89),
    'W': (52.1775,),
    'M': (12.0,),
    'Q': (4.0,),
}


def _freq_periods(freq, m):
    out = [float(m)] if m > 1 else []
    if isinstance(freq, str) and freq.strip():
        b = freq.strip().split('-')[0].strip()
        i = 0
        while i < len(b) and (b[i].isdigit() or b[i] == '.'):
            i += 1
        try:
            mult = float(b[:i]) if i > 0 else 1.0
        except ValueError:
            mult = 1.0
        if mult <= 0.0 or not math.isfinite(mult):
            mult = 1.0
        u = b[i:].upper()
        if len(u) > 2 and u.endswith('S') and u not in _UMAP:
            u = u[:-1]
        for p in _FBASE.get(_UMAP.get(u, u), ()):
            if p / mult >= 2.0:
                out.append(p / mult)
    return out


def _ses(x, alpha, init=None):
    if init is None:
        init = float(np.median(x[:min(x.size, 5)]))
    a = float(alpha)
    res, _ = signal.lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * float(init)])
    return res, float(init)


def _cma(x, w):
    n, w = x.size, int(w)
    if w <= 1 or n < 2:
        return x.copy()
    w = min(w, n)
    ke = min(n, max(3, w // 2))
    vl, vr = float(np.median(x[:ke])), float(np.median(x[-ke:]))
    left = w // 2
    xp = np.pad(x, (left, w - 1 - left), mode='constant', constant_values=(vl, vr))
    cs = np.empty(xp.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(xp, out=cs[1:])
    ma = (cs[w:] - cs[:-w]) * (1.0 / float(w))
    if w % 2 == 0 and ma.size >= 2:
        ma[:-1] = 0.5 * (ma[:-1] + ma[1:])
    return ma


def _acf(x, lag):
    if lag <= 0 or lag >= x.size - 2:
        return 0.0
    xm = x - float(np.mean(x))
    den = float(np.dot(xm, xm))
    return float(np.dot(xm[lag:], xm[:-lag])) / den if den > 1e-18 else 0.0


def _hampel(z, p_hint, is_inter):
    n = z.size
    if n < 6:
        return z.copy()
    if is_inter:
        pos = z[z > 1e-12]
        if pos.size >= 5:
            q50, q95 = np.quantile(pos, [0.50, 0.95])
            cap = max(float(q95) * 5.0, float(q50) * 15.0, 1e-6)
            sc = max(float(q95 - q50), float(q50), 1e-6)
            return np.where(z > cap, cap + sc * np.log1p(np.maximum(z - cap, 0.0) / sc), z)
        return z.copy()
    if p_hint > 1 and n >= 3 * p_hint:
        k = min(16, n // p_hint)
        s0 = np.median(z[n - k * p_hint:].reshape(k, p_hint), axis=0)
        s0 -= float(np.median(s0))
        sf = s0[(np.arange(n) - n) % p_hint]
        r = z - sf
    else:
        sf, r = None, z
    hw = SPIKE_WIN // 2
    rp = np.pad(r, hw, mode='reflect')
    loc = np.partition(np.vstack([rp[j : j + n] for j in range(SPIKE_WIN)]), hw, axis=0)[hw]
    d = r - loc
    ad = np.abs(d)
    q50, q75, q90 = np.quantile(ad, [0.50, 0.75, 0.90])
    sig = max(1.4826 * float(q50), 0.8693 * float(q75), 0.55 * float(q90), 1e-6)
    thr = SPIKE_SIGMA * sig
    mask = ad > thr
    if np.any(mask):
        rc = loc + np.where(mask, np.sign(d) * (thr + sig * np.log1p(np.maximum(ad - thr, 0.0) / sig)), d)
        return (rc + sf) if sf is not None else rc
    return z.copy()


def _huber_ridge(X, y, lam=1e-2, pen_diag=None):
    m_rows, d = X.shape
    lam = max(float(lam), 1e-9)
    reg = np.diag(pen_diag * lam) if pen_diag is not None else (np.eye(d) * lam)
    w = np.ones(m_rows, dtype=np.float64)
    beta = np.zeros(d, dtype=np.float64)
    for _ in range(3):
        Xw = X * w[:, None]
        A = Xw.T @ X + reg
        b = Xw.T @ y
        try:
            beta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, b, rcond=None)[0]
        r = np.abs(y - X @ beta)
        s = max(1.4826 * float(np.median(r)), 0.8 * float(np.mean(r)), 1e-9)
        dl = 1.345 * s
        w = np.where(r <= dl, 1.0, dl / np.maximum(r, 1e-12))
    return beta


def _fit_profile(det, p):
    n = det.size
    k = n // p
    if k >= 2:
        M = det[n - k * p:].reshape(k, p)
        w = (1.0 - SEAS_GAMMA) ** np.arange(k - 1, -1, -1, dtype=np.float64)
        w /= np.sum(w)
        prof = SEAS_EWMA_W * (w @ M) + (1.0 - SEAS_EWMA_W) * np.median(M[-min(k, 12):], axis=0)
        if k <= 3 and p >= 24:
            prof = 0.2 * np.roll(prof, -1) + 0.6 * prof + 0.2 * np.roll(prof, 1)
        prof -= float(np.mean(prof))
        return prof, k
    ov = n - p
    prof = det[-p:].copy()
    if ov > 0:
        prof[-ov:] = 0.60 * det[-ov:] + 0.40 * det[:ov]
    prof *= 0.85
    if p >= 16:
        prof = 0.15 * np.roll(prof, -1) + 0.70 * prof + 0.15 * np.roll(prof, 1)
    prof -= float(np.mean(prof))
    return prof, 1


def _eval_hier(z, ps, pm):
    det_m = z - _cma(z, pm)
    pr_s, _ = _fit_profile(det_m, ps)
    pr_m, km = _fit_profile(det_m, pm)
    doff = np.median(pr_m.reshape(pm // ps, ps) - pr_s[None, :], axis=1, keepdims=True)
    prior = (pr_s[None, :] + doff).ravel()
    prior -= float(np.mean(prior))
    wh = float(km) / (float(km) + HIER_K)
    pr_h = wh * pr_m + (1.0 - wh) * prior
    pr_h -= float(np.mean(pr_h))
    return det_m, pr_s, pr_h


def _fourier(t_idx, period, nh):
    ang = (2.0 * math.pi / float(period)) * t_idx
    s1, c1 = np.sin(ang), np.cos(ang)
    cols = [s1, c1]
    if nh >= 2:
        s2, c2 = 2.0 * s1 * c1, c1 * c1 - s1 * s1
        cols.extend((s2, c2))
        if nh >= 3:
            cols.extend((s2 * c1 + c2 * s1, c2 * c1 - s2 * s1))
    return np.column_stack(cols)


def _fit_long_fourier(rem, H, pf):
    n = rem.size
    if n < LONG_MIN_FRAC * pf or n < 12:
        return None
    sc_flag = n < 1.5 * pf
    nh = 1 if sc_flag else min(MAX_HARM, max(1, int((pf - 1.0) // 2.0)))
    st = max(1, n // 1536)
    th_all = np.arange(n, dtype=np.float64)
    th, rs = th_all[::st], rem[::st]
    ms = th.size
    Fs = _fourier(th, pf, nh)
    Xs = np.column_stack((np.ones(ms), (th - 0.5 * float(n)) / float(n), Fs))
    pen = np.ones(2 + 2 * nh, dtype=np.float64)
    pen[0], pen[1] = 1e-6, (0.25 if sc_flag else 0.05)
    bf = _huber_ridge(Xs, rs, lam=(0.20 if sc_flag else 0.03) * float(ms), pen_diag=pen)
    rdt = rs - (Xs[:, :2] @ bf[:2])
    mb = float(np.mean(np.abs(rdt - float(np.median(rdt)))))
    if mb <= 1e-12:
        return None
    if 1.0 - float(np.mean(np.abs(rdt - (Fs @ bf[2:])))) / mb < SEAS_MIN + (0.05 if sc_flag else 0.01):
        return None
    sh = (_fourier(th_all, pf, nh) if st > 1 else Fs) @ bf[2:]
    sf = _fourier(np.arange(n, n + H, dtype=np.float64), pf, nh) @ bf[2:]
    return sh, sf


def _decompose_seasonal(z, H, m, freq, spec=None):
    n = z.size
    sh = np.zeros(n, dtype=np.float64)
    sf = np.zeros(H, dtype=np.float64)
    p_eff = 1
    if n < 6:
        return sh, sf, p_eff, (None, None)
    idx_n = np.arange(n) - n

    if spec is not None:
        int_info, pf_l = spec
        prof_u = None
        if int_info is not None:
            mode, val = int_info
            if mode == 'hier':
                ps, pm = val
                if n >= 2 * pm:
                    _, _, prof_u = _eval_hier(z, ps, pm)
                    p_eff = pm
                elif n >= ps:
                    prof_u, _ = _fit_profile(z - _cma(z, ps), ps)
                    p_eff = ps
            elif n >= val:
                prof_u, _ = _fit_profile(z - _cma(z, val), val)
                p_eff = val
        if prof_u is not None and p_eff > 1:
            sh = prof_u[idx_n % p_eff]
            sf = prof_u[np.arange(H) % p_eff]
        if pf_l is not None:
            lf = _fit_long_fourier(z - sh, H, pf_l)
            if lf is not None:
                sh, sf = sh + lf[0], sf + lf[1]
                if p_eff == 1:
                    p_eff = max(2, int(round(pf_l)))
        return sh, sf, p_eff, spec

    raw = _freq_periods(freq, m)
    if n >= 16:
        L = min(n, 4096)
        seg = z[-L:]
        ke = max(2, L // 6)
        sl = float(np.median(seg[-ke:]) - np.median(seg[:ke])) / (5.0 / 6.0)
        sdt = seg - sl * np.linspace(-0.5, 0.5, L)
        sdt -= float(np.mean(sdt))
        nfft = 1 << int(math.ceil(math.log2(max(L, 16))))
        sp = np.abs(np.fft.rfft(sdt, n=nfft)) ** 2
        k_lo = max(3, int(math.ceil(2.0 * nfft / float(L))))
        k_hi = nfft // 2
        if k_hi > k_lo + 2:
            sub = sp[k_lo : k_hi + 1]
            msp = float(np.median(sub))
            if msp > 1e-18:
                pk = int(np.argmax(sub)) + k_lo
                if float(sp[pk]) > FFT_RATIO * msp:
                    pe = int(round(float(nfft) / float(pk)))
                    cands = [c for c in (pe - 1, pe, pe + 1) if 2 <= c <= L // 2]
                    if cands:
                        bp = max(cands, key=lambda c: _acf(sdt, c))
                        if _acf(sdt, bp) > ACF_MIN:
                            raw.append(float(bp))
                            if 2 * bp <= n // 2 and _acf(sdt, 2 * bp) > ACF_MIN:
                                raw.append(float(2 * bp))

    near = sorted({
        int(round(p)) for p in raw
        if abs(p - round(p)) < 0.05 and 2 <= round(p) and (
            round(p) <= n // 2 or (round(p) <= 400 and n >= round(p) + max(6, round(p) // 4))
        )
    })
    sdivs = [q for q in near if q <= 400]
    int_cands = [p for p in near if p == m or p <= 400 or any(p % q == 0 for q in sdivs)]
    long_cands = [
        p for p in raw
        if p >= 4.0 and n >= LONG_MIN_FRAC * p and (
            abs(p - round(p)) >= 0.05 or round(p) not in int_cands
        )
    ]

    scores = {}
    for p in int_cands:
        det = z - _cma(z, p)
        if n >= 2 * p:
            bm = float(np.mean(np.abs(det - float(np.mean(det)))))
            if bm > 1e-12:
                prof, _ = _fit_profile(det, p)
                st = 1.0 - float(np.mean(np.abs(det - prof[idx_n % p]))) / bm
                if st >= SEAS_MIN:
                    scores[p] = st + (0.015 if p == m else 0.0)
        else:
            ov = n - p
            bm = float(np.mean(np.abs(det[-ov:] - float(np.median(det)))))
            if ov >= 6 and bm > 1e-12:
                st = 1.0 - float(np.mean(np.abs(det[-ov:] - det[:ov]))) / bm
                if st >= SEAS_MIN + 0.04:
                    scores[p] = st + (0.015 if p == m else 0.0)

    int_info = None
    if scores:
        pb = max(scores, key=scores.get)
        mults = [q for q in int_cands if q > pb and n >= 2 * q and q % pb == 0 and q // pb <= 28]
        divs = [q for q in scores if q < pb and n >= 2 * pb and pb % q == 0 and pb // q <= 28]
        pair = (pb, max(mults)) if mults else ((max(divs), pb) if divs else None)
        if pair is not None:
            ps, pm = pair
            det_m, pr_s, pr_h = _eval_hier(z, ps, pm)
            if float(np.mean(np.abs(det_m - pr_h[idx_n % pm]))) < (1.0 - SEAS_MIN) * float(np.mean(np.abs(det_m - pr_s[idx_n % ps]))):
                p_eff, prof_u, int_info = pm, pr_h, ('hier', (ps, pm))
            else:
                p_eff = ps
                prof_u, _ = _fit_profile(z - _cma(z, ps), ps)
                int_info = ('single', p_eff)
        else:
            p_eff = pb
            prof_u, _ = _fit_profile(z - _cma(z, p_eff), p_eff)
            int_info = ('single', p_eff)
        sh = prof_u[idx_n % p_eff]
        sf = prof_u[np.arange(H) % p_eff]

    pf_acc = None
    if long_cands:
        pf_list = sorted(
            [p for p in long_cands if p_eff == 1 or (abs(p - p_eff) / p > 0.08 and (p_eff < p or p_eff % max(2, int(round(p))) != 0))],
            reverse=True,
        )
        if pf_list:
            lf = _fit_long_fourier(z - sh, H, pf_list[0])
            if lf is not None:
                pf_acc = pf_list[0]
                sh, sf = sh + lf[0], sf + lf[1]
                if p_eff == 1:
                    p_eff = max(2, int(round(pf_acc)))

    return sh, sf, p_eff, (int_info, pf_acc)


def _holt_damped(x, H, max_phi=1.0, grid=ETS_GRID):
    n = x.size
    if n < 3:
        v = float(x[-1])
        return np.full(H, v), np.full(n, v), 0.3, 0.0, 1.0, np.full(H, v)
    xs = x[-2048:] if n > 2048 else x
    ns = xs.size
    l0 = float(np.median(xs[:min(ns, 5)]))
    k1 = min(ns // 2, 8)
    b0 = float(np.median(xs[k1 : 2 * k1]) - np.median(xs[:k1])) / float(max(k1, 1)) if ns >= 4 else 0.0
    burn = min(ns - 2, max(1, ns // 8))
    ev = min(ns - burn, 1024)
    w_rec = np.linspace(0.5, 1.0, ev)
    h_seq = np.arange(1, H + 1, dtype=np.float64)
    best_sc, best_cfg = float('inf'), None
    ses_sc, ses_fut = float('inf'), None

    def _run(arr, lv0, bv0, a, b, ph):
        mn = arr.size
        if b <= 0.0:
            la, _ = _ses(arr, a, lv0)
            p1 = np.empty(mn, dtype=np.float64)
            p1[0], p1[1:] = lv0, la[:-1]
            return p1, np.full(H, float(la[-1]), dtype=np.float64)
        oma, omb = 1.0 - a, 1.0 - b
        la, _ = signal.lfilter([a, -a * omb * ph, 0.0], [1.0, -(oma + ph * (1.0 - a * b)), oma * ph], arr, zi=[oma * (lv0 + ph * bv0), -oma * ph * lv0])
        ba, _ = signal.lfilter([b, -b], [1.0, -omb * ph], la, zi=[-b * lv0 + omb * ph * bv0])
        p1 = np.empty(mn, dtype=np.float64)
        p1[0], p1[1:] = lv0 + ph * bv0, la[:-1] + ph * ba[:-1]
        return p1, float(la[-1]) + float(ba[-1]) * np.cumsum(ph ** h_seq)

    for a, b, phi in grid:
        ph = min(phi, max_phi) if b > 0.0 else 1.0
        p1, f_raw = _run(xs, l0, b0, a, b, ph)
        res = xs - p1
        moff = float(np.median(res[-min(ev, 256):]))
        sc = (HOLT_PEN if b > 0.0 else 1.0) * float(np.mean(w_rec * np.abs(res[-ev:] - moff)))
        fut = f_raw + moff
        if b <= 0.0 and sc < ses_sc:
            ses_sc, ses_fut = sc, fut
        if sc < best_sc:
            best_sc, best_cfg = sc, (fut, p1 + moff, a, b, ph)

    fut, p1_c, ab, bb, phb = best_cfg
    if ses_fut is None:
        ses_fut = fut
    if n > 2048:
        lf0 = float(np.median(x[:5]))
        bf0 = float(np.median(x[8:16]) - np.median(x[:8])) / 8.0
        p1_f, f_f = _run(x, lf0, bf0, ab, bb, phb)
        moff_f = float(np.median((x - p1_f)[-256:]))
        p1_c, fut = p1_f + moff_f, f_f + moff_f
    return fut, p1_c, ab, bb, phb, ses_fut


def _theta(x, H, ses_fut):
    wt = min(x.size, 512)
    seg = x[-wt:]
    tn = (np.arange(wt, dtype=np.float64) - 0.5 * float(wt - 1)) / float(max(wt, 1))
    bt = _huber_ridge(np.column_stack((np.ones(wt), tn)), seg, lam=0.02 * float(wt), pen_diag=np.array([1e-6, 1.0]))
    b_step = float(bt[1]) / float(max(wt, 1))
    ds = np.zeros(H, dtype=np.float64)
    if H > 1:
        ds[1:] = np.cumsum(THETA_DAMP ** np.arange(1, H, dtype=np.float64))
    return ses_fut + 0.5 * b_step * ds


def _ar_anom(x, H, p_seas):
    n = x.size
    base, _ = _ses(x, BASE_ALPHA)
    u = x - base
    umed = float(np.median(u[-min(n, 128):]))
    u0 = u - umed
    blvl = float(base[-1]) + umed
    lags = [l for l in AR_LAGS if n > l + 12]
    if 4 < p_seas <= min(366, n // 3) and n > p_seas + 20:
        lags.append(int(p_seas))
    if not lags:
        return np.full(H, blvl, dtype=np.float64)
    ml = lags[-1]
    st = max(ml, n - 1536)
    mr = n - st
    if mr < len(lags) + 4:
        return np.full(H, blvl, dtype=np.float64)
    yar = u0[st:]
    vu = float(np.dot(yar, yar)) / float(mr)
    if vu <= 1e-18:
        return np.full(H, blvl, dtype=np.float64)
    X = np.column_stack([u0[st - l : n - l] for l in lags])
    phi = _huber_ridge(X, yar, lam=AR_RIDGE * float(mr) * vu)
    l1 = float(np.sum(np.abs(phi)))
    if l1 > AR_MAX_L1:
        phi = phi * (AR_MAX_L1 / l1)
    pairs = [(int(lags[j]), float(phi[j])) for j in range(len(lags)) if abs(float(phi[j])) > 1e-12]
    if not pairs:
        return np.full(H, blvl, dtype=np.float64)
    buf = u0[-ml:].tolist() + [0.0] * H
    for t in range(ml, ml + H):
        acc = 0.0
        for lg, c in pairs:
            acc += c * buf[t - lg]
        buf[t] = acc
    return blvl + np.asarray(buf[ml:], dtype=np.float64)


def _snaive(z, H, p_eff):
    n = z.size
    k = min(8, n // p_eff)
    M = z[n - k * p_eff:].reshape(k, p_eff)
    Mal = M - np.median(M, axis=1, keepdims=True) + float(np.median(M[-1]))
    if k == 1:
        prof = Mal[0]
    else:
        w = ANCHOR_DECAY ** np.arange(k - 1, -1, -1, dtype=np.float64)
        w /= np.sum(w)
        prof = 0.70 * (w @ Mal) + 0.30 * np.median(Mal, axis=0)
    return prof[np.arange(H) % p_eff]


def _log_point(z, H, p_eff, zero_z):
    n = z.size
    zp = np.maximum(z - zero_z, 0.0)
    pos = zp[zp > 0.0]
    c0 = max(0.05 * (float(np.median(pos)) if pos.size > 0 else 1.0), 1e-3)
    w = np.log(zp + c0)
    if p_eff > 1 and n >= p_eff + max(6, p_eff // 4):
        pw, _ = _fit_profile(w - _cma(w, p_eff), p_eff)
        swh, swf = pw[(np.arange(n) - n) % p_eff], pw[np.arange(H) % p_eff]
    else:
        swh, swf = np.zeros(n, dtype=np.float64), np.zeros(H, dtype=np.float64)
    xw = w - swh
    xwf, pw1, aw, bw, phw, _ = _holt_damped(xw, H, max_phi=LOG_MAX_PHI, grid=LOG_GRID)
    w_lo, w_hi = float(np.min(w)) - 4.0, min(float(np.max(w)) + 2.5, 40.0)
    wf = np.clip(xwf + swf, w_lo, w_hi)
    return zero_z + np.exp(wf) - c0, (w, xw, wf, pw1 + swh, aw, bw, phw, c0, w_lo, w_hi)


def _cont_quantiles(z_res, x_des, med_fut, pred1, a_e, b_e, phi_e, p_eff, val_mae, hv_val, n_val, epist_h):
    n, H = z_res.size, med_fut.size
    burn = min(n - 2, max(1, min(p_eff, n // 6)))
    e = z_res[burn:] - pred1[burn:]
    e = e - float(np.median(e[-min(e.size, 512):]))
    ae = np.abs(e)
    s_glob = max(float(np.median(ae)), 0.68 * float(np.mean(ae)), 1e-7)
    aec = np.minimum(ae, 5.0 * s_glob)
    s_ser, _ = _ses(aec, VOL_ALPHA, float(np.mean(aec[:min(aec.size, 8)])))
    s_ser *= s_glob / max(float(np.mean(aec)), 1e-12)
    wv = VOL_REVERT ** np.arange(H, dtype=np.float64)
    s_base = wv * float(s_ser[-1]) + (1.0 - wv) * s_glob

    mr = min(e.size, 1024)
    et, st = e[-mr:], s_ser[-mr:]
    sp = np.empty(mr, dtype=np.float64)
    sp[0], sp[1:] = st[0], st[:-1]
    en = et / np.maximum(sp, 1e-9)
    en -= float(np.median(en))
    we = float(mr) / (float(mr) + EMP_PRIOR_N)
    q_sh = we * np.quantile(en, QUANTILES) + (1.0 - we) * REF_Q
    q_sh[4] = 0.0

    if p_eff > 1 and n >= 3 * p_eff:
        kv = min(24, n // p_eff)
        rM = np.abs(z_res - pred1)[n - kv * p_eff:].reshape(kv, p_eff)
        phs = np.maximum(np.median(rM, axis=0), 0.68 * np.mean(rM, axis=0))
        pm = max(float(np.mean(phs)), 1e-9)
        pmult = np.clip((float(kv) * (phs / pm) + PH_VOL_K) / (float(kv) + PH_VOL_K), 0.20, 2.80)
        v_ph = pmult[np.arange(H) % p_eff]
    else:
        v_ph = np.ones(H, dtype=np.float64)

    g_ets = np.ones(H, dtype=np.float64)
    if H > 1:
        j = np.arange(1, H, dtype=np.float64)
        cj = (a_e + a_e * b_e * phi_e * (1.0 - phi_e ** j) / (1.0 - phi_e)) if (b_e > 0.0 and phi_e < 0.999) else np.full(H - 1, a_e)
        g_ets[1:] = np.sqrt(1.0 + np.cumsum(cj * cj))

    d_lags = [1] + [d for d in (2, 4, 16, 64, 256) if d <= n // 3]
    vv = []
    for d in d_lags:
        step = max(1, (n - d) // 512)
        ad_d = np.abs(x_des[d::step] - x_des[:-d:step])
        vv.append(max(float(np.median(ad_d)), 0.68 * float(np.mean(ad_d)), 1e-9))
    rl = np.maximum.accumulate(np.maximum(1.0, np.asarray(vv) / vv[0]))
    hi = np.arange(1, H + 1, dtype=np.float64)
    if len(d_lags) >= 2:
        ld, lr = np.log(np.asarray(d_lags, dtype=np.float64)), np.log(rl)
        g_var = np.exp(np.interp(np.log(hi), ld, lr))
        if H > d_lags[-1]:
            dm = float(d_lags[-1])
            sl = float(np.clip((lr[-1] - lr[-2]) / max(ld[-1] - ld[-2], 1e-6), 0.0, 0.52))
            ov = hi > dm
            g_var[ov] = rl[-1] * ((hi[ov] / dm) ** sl)
    else:
        g_var = g_ets.copy()

    g_h = np.sqrt(g_ets * g_var)
    cal = 1.0
    if n_val >= 3 and hv_val >= 1 and val_mae > 0.0:
        hvv = min(H, hv_val)
        c_en = we * max(float(np.mean(np.abs(en))), 1.0) + (1.0 - we) * 1.26
        p_mae = float(np.mean(s_base[:hvv] * g_h[:hvv] * v_ph[:hvv])) * c_en
        rc = val_mae / max(p_mae, 1e-9)
        cal = float(np.clip((float(n_val) * rc + CAL_PRIOR_N) / (float(n_val) + CAL_PRIOR_N), 0.65, 2.40))

    sc_h = np.hypot(cal * s_base * g_h * v_ph, EPIST_W * epist_h)
    clt = 1.0 / np.sqrt(np.maximum(1.0, g_h))
    smat = q_sh[:, None] * clt[None, :] + REF_Q[:, None] * (1.0 - clt[None, :])
    smat[4, :] = 0.0
    return med_fut[None, :] + smat * sc_h[None, :]


def _zi_quantiles(z_raw, H, p_seas, zero_z):
    n = z_raw.size
    zp = np.maximum(z_raw - zero_z, 0.0)
    pmask = zp > 1e-12
    npos = int(np.sum(pmask))
    if npos == 0:
        return np.full((9, H), zero_z, dtype=np.float64)
    ind = pmask.astype(np.float64)
    pi = float(np.mean(ind[:min(n, max(8, p_seas))]))
    ps1, _ = _ses(ind, TSB_ALPHAS[0], pi)
    ps2, _ = _ses(ind, TSB_ALPHAS[1], pi)
    pc = float(np.clip(0.5 * (ps1[-1] + ps2[-1]), 0.0, 0.999))
    pg = float(np.mean(ind))
    if p_seas > 1 and n >= 2 * p_seas:
        k = min(32, n // p_seas)
        cnt = np.sum(ind[n - k * p_seas:].reshape(k, p_seas), axis=0)
        p_ph = (cnt + BETA_K * pg) / (float(k) + BETA_K)
        rat = pc / max(pg, 1e-6)
        wd = 0.995 ** np.arange(H, dtype=np.float64)
        p_fut = np.clip(p_ph[np.arange(H) % p_seas] * (wd * rat + (1.0 - wd) * (0.7 * rat + 0.3)), 0.0, 0.999)
    else:
        p_fut = np.full(H, pc, dtype=np.float64)

    vp = zp[pmask]
    if npos >= 5:
        q50p, q95p = np.quantile(vp, [0.50, 0.95])
        vc = np.minimum(vp, max(float(q95p) * 5.0, float(q50p) * 15.0, 1e-6))
    else:
        vc = vp
    la, _ = _ses(vc, 0.10, float(np.median(vc[:min(npos, 5)])))
    lr = float(la[-1]) / max(float(np.median(vc[-min(npos, 256):])), 1e-9)
    sp = np.sort(vp[-min(npos, 256):] * np.clip(lr, 0.25, 4.0))
    if sp.size == 1:
        sp = sp[0] * np.array([0.75, 1.0, 1.35])
    gp = np.linspace(0.5 / sp.size, 1.0 - 0.5 / sp.size, sp.size)
    p0 = 1.0 - p_fut
    u = (QUANTILES[:, None] - p0[None, :]) / np.maximum(p_fut[None, :], 1e-9)
    qp = np.interp(np.clip(u, 0.001, 0.999).ravel(), gp, sp).reshape(9, H)
    sm = float(np.median(sp))
    gz = 1.0 + 0.12 * np.log1p(np.arange(H, dtype=np.float64) / max(float(p_seas), 4.0))
    qs = np.maximum(sp[0] * 0.5, sm + gz[None, :] * (qp - sm))
    return zero_z + np.where(u <= 0.0, 0.0, qs)


def _mae_crps(yt, qp):
    df = yt[None, :] - qp
    pin = np.where(df >= 0.0, QUANTILES[:, None] * df, (QUANTILES[:, None] - 1.0) * df)
    return 0.5 * float(np.mean(np.abs(yt - qp[4]))) + float(np.mean(pin))


def _candidates(zc, H, m, freq, allow_log, zero_z, spec=None):
    sh, sf, p_eff, spec_o = _decompose_seasonal(zc, H, m, freq, spec=spec)
    x = zc - sh
    ets_x, p1_x, ab, bb, phb, ses_x = _holt_damped(x, H)
    preds = {
        'ets': ets_x + sf,
        'theta': _theta(x, H, ses_x) + sf,
        'ar': _ar_anom(x, H, p_eff) + sf,
    }
    if p_eff > 1 and zc.size >= p_eff:
        preds['snaive'] = _snaive(zc, H, p_eff)
    lmeta = None
    if allow_log:
        preds['log'], lmeta = _log_point(zc, H, p_eff, zero_z)
    return preds, (x, p1_x + sh, ab, bb, phb, p_eff, spec_o, lmeta)


def predict(y, H, m, freq):
    H = int(H) if H is not None else 0
    if H <= 0:
        return np.zeros((9, 0), dtype=np.float64)
    m = int(m) if (m is not None and m >= 1) else 1

    arr = np.asarray(y, dtype=np.float64).ravel()
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros((9, H), dtype=np.float64)

    fv = int(np.argmax(finite))
    lv = int(arr.size - 1 - np.argmax(finite[::-1]))
    k_trail = int(arr.size - 1 - lv)
    arr = arr[fv : lv + 1]
    finite = finite[fv : lv + 1]

    cap = MAX_HIST if m <= MAX_HIST // 2 else min(ABS_MAX_HIST, max(MAX_HIST, 2 * m))
    if arr.size > cap:
        arr = arr[-cap:]
        finite = finite[-cap:]
        if not finite[0]:
            fv2 = int(np.argmax(finite))
            arr, finite = arr[fv2:], finite[fv2:]

    yf = arr[finite]
    if yf.size <= 1:
        return np.full((9, H), float(np.clip(yf[0], -MAX_FLOAT, MAX_FLOAT)), dtype=np.float64)

    max_abs = float(np.max(np.abs(yf)))
    if max_abs == 0.0:
        return np.zeros((9, H), dtype=np.float64)

    y0 = np.where(finite, arr / max_abs, 0.0)
    y0f = y0[finite]
    ymin0, ymax0 = float(np.min(y0f)), float(np.max(y0f))
    rng0 = ymax0 - ymin0
    if rng0 <= CONST_TOL:
        return np.full((9, H), float(np.clip(yf[-1], -MAX_FLOAT, MAX_FLOAT)), dtype=np.float64)

    k_eff = k_trail if k_trail <= 2048 else (2048 + ((k_trail - 2048) % max(1, m)))
    H_run = H + k_eff

    is_nn = ymin0 >= -1e-12
    ys_sub = yf[-min(yf.size, 1024):]
    is_int = is_nn and (max_abs < 1e15) and bool(np.all(np.abs(ys_sub - np.round(ys_sub)) <= 1e-9 * np.maximum(1.0, np.abs(ys_sub))))
    q05, q10, q50, q90 = np.quantile(y0f, [0.05, 0.10, 0.50, 0.90])
    piled0 = is_nn and (ymin0 < 0.05 * max(ymax0, 1e-12)) and ((q05 - ymin0) <= 0.25 * max(q50 - q05, 1e-15))
    has_zf = is_nn and (bool(np.any(yf == 0.0)) or is_int or piled0 or (ymin0 > ZERO_FLOOR_RATIO * max(ymax0, 1e-12)))

    at_top = float(np.mean(np.abs(y0f - ymax0) <= 1e-11 * max(rng0, 1e-12)))
    no_up = float(np.median(y0f[y0f.size // 2:])) <= float(np.median(y0f[:y0f.size // 2])) + 0.05 * rng0
    has_ceil = (y0f.size >= 40) and (at_top >= CEIL_FRAC) and no_up

    idr0 = float(q90 - q10)
    if idr0 <= 0.0:
        nzd = np.abs(y0f - q50)
        nzp = nzd[nzd > 0.0]
        b_spr = float(np.median(nzp)) if nzp.size > 0 else rng0
    else:
        b_spr = idr0
    rmag = max(abs(float(q90)), abs(float(q10)), abs(float(q50)), b_spr)
    if b_spr >= SMALL_RNG * max(rmag, 1e-30):
        loc1, scale1 = 0.0, max(rmag, 1e-12)
    else:
        loc1, scale1 = float(q50), max(b_spr, rmag * 1e-12, 1e-15)

    z = (y0 - loc1) / scale1
    zero_z = (0.0 - loc1) / scale1
    ceil_z = ((ymax0 - loc1) / scale1) if has_ceil else None
    z_frac = float(np.mean(np.abs(y0f) <= 1e-12 * scale1)) if (has_zf and loc1 == 0.0) else 0.0
    is_inter = has_zf and (z_frac >= ZI_ZERO_MIN)

    if not np.all(finite):
        idx = np.arange(z.size, dtype=np.float64)
        z_raw = np.interp(idx, idx[finite], z[finite])
        if m > 1 and z.size >= 2 * m and int(np.sum(finite)) >= max(2 * m, int(0.4 * z.size)):
            bg = _cma(z_raw, m)
            dg = z_raw - bg
            kg = min(24, z.size // m)
            dM = dg[z.size - kg * m:].reshape(kg, m)
            fM = finite[z.size - kg * m:].reshape(kg, m)
            af = np.any(fM, axis=0)
            if np.any(af):
                pg = np.zeros(m, dtype=np.float64)
                if m <= 256:
                    for c in np.flatnonzero(af):
                        pg[c] = float(np.median(dM[fM[:, c], c]))
                else:
                    pg[af] = np.sum(np.where(fM[:, af], dM[:, af], 0.0), axis=0) / np.sum(fM[:, af], axis=0)
                pg -= float(np.mean(pg))
                ms = ~finite
                z_raw[ms] = bg[ms] + pg[(np.flatnonzero(ms) - z.size) % m]
        if has_zf:
            z_raw = np.maximum(z_raw, zero_z)
    else:
        z_raw = z.copy()
    z_raw = np.clip(z_raw, -1e12, 1e12)

    def _finish(qz):
        if has_zf:
            qz = np.maximum(qz, zero_z)
        if ceil_z is not None:
            qz = np.minimum(qz, ceil_z)
        if k_eff > 0:
            qz = qz[:, k_eff : k_eff + H]
        qz = np.maximum.accumulate(qz, axis=0)
        y1q = qz * scale1 + loc1
        lim = (MAX_FLOAT / max_abs) if max_abs > 1.0 else MAX_FLOAT
        out = np.asarray(np.clip(y1q, -lim, lim) * max_abs, dtype=np.float64)
        if has_zf and loc1 == 0.0:
            out = np.maximum(out, 0.0)
        if not np.all(np.isfinite(out)):
            fb = float(np.clip(yf[-1], -MAX_FLOAT, MAX_FLOAT))
            out = np.nan_to_num(out, nan=fb, posinf=MAX_FLOAT, neginf=-MAX_FLOAT)
        return np.maximum.accumulate(out, axis=0)

    if z_raw.size < 12:
        zc = _hampel(z_raw, m, is_inter) if z_raw.size >= 6 else z_raw.copy()
        ns = zc.size
        lvl = 0.5 * float(zc[-1]) + 0.5 * float(np.median(zc[-min(ns, 4):]))
        dfs = np.diff(zc)
        slp = 0.0
        if ns >= 4:
            md, mn = float(np.median(dfs[-min(dfs.size, 5):])), float(np.mean(dfs[-min(dfs.size, 5):]))
            if md * mn > 0.0:
                slp = 0.35 * (md if abs(md) < abs(mn) else mn)
        mf = lvl + slp * np.cumsum(0.75 ** np.arange(1, H_run + 1, dtype=np.float64))
        s0 = max(float(np.median(np.abs(dfs))), 0.68 * float(np.mean(np.abs(dfs))), 0.35 * float(np.max(zc) - np.min(zc)), 1e-6)
        g = np.sqrt(1.0 + 0.30 * np.arange(H_run, dtype=np.float64))
        return _finish(mf[None, :] + REF_Q[:, None] * (s0 * g)[None, :])

    zc = _hampel(z_raw, m, is_inter)
    allow_log = has_zf and (not is_inter) and (loc1 == 0.0)
    n = zc.size

    hv = min(H_run, max(4, n // 5), 168)
    if m > 1 and m + 4 <= n < 2 * m:
        hv = min(hv, n - m)
    hv = min(hv, n - 10)

    p_full, m_full = _candidates(zc, H_run, m, freq, allow_log, zero_z)
    xf, p1f, af, bf, phf, pef, spec_f, lmeta_f = m_full
    keys = list(p_full.keys())
    val_mae, n_vpts, orig1 = 0.0, 0, None

    if hv >= 3 and n >= 16:
        origins = [(n - hv, 1.0)]
        stp = max(3, hv // 2)
        mtr = max(16, 2 * m if (m > 1 and n >= 2 * m + hv + stp) else (m if (m > 1 and n >= m + hv + stp) else 16))
        if n >= 48 and (n - hv - stp) >= mtr and (n <= 1536 or hv < 48):
            origins = [(n - hv, 0.60), (n - hv - stp, 0.40)]
        losses = {k: 0.0 for k in keys}
        wtot, vkeys, porig = 0.0, set(keys), []
        for ei, wo in origins:
            zci = zc[:ei]
            pri, mti = _candidates(zci, hv, m, freq, allow_log, zero_z, spec=spec_f)
            vm = finite[ei : ei + hv]
            if not np.any(vm):
                vm = np.ones(hv, dtype=bool)
            yt = zc[ei : ei + hv][vm]
            vkeys &= set(pri.keys())
            for k in list(vkeys):
                losses[k] += wo * float(np.mean(np.abs(yt - pri[k][vm])))
            wtot += wo
            porig.append((wo, pri, mti, zci, ei, vm, yt))
        if vkeys and wtot > 0.0:
            for k in vkeys:
                losses[k] /= wtot
            lmin = min(losses[k] for k in vkeys)
            den = max(lmin, 1e-7)
            wts = {k: (math.exp(-((losses[k] - lmin) / den) / ENS_TEMP) if (losses[k] - lmin) / den <= ENS_CUT else 0.0) for k in vkeys}
            sw = sum(wts.values())
            wts = {k: v / sw for k, v in wts.items()} if sw > 0.0 else {k: 1.0 / len(vkeys) for k in vkeys}
            acc = 0.0
            for wo, pri, _, _, _, vm, yt in porig:
                ep = np.sum([wts[k] * pri[k][vm] for k in wts], axis=0)
                acc += wo * float(np.mean(np.abs(yt - ep)))
                n_vpts += int(yt.size)
            val_mae = acc / wtot
            orig1 = porig[0]
        else:
            wts = {k: 1.0 / len(keys) for k in keys}
    else:
        wts = {k: 1.0 / len(keys) for k in keys}

    med_c = np.sum([wts[k] * p_full[k] for k in wts], axis=0)
    epist = np.sum([wts[k] * np.abs(p_full[k] - med_c) for k in wts], axis=0)
    q_add = _cont_quantiles(zc, xf, med_c, p1f, af, bf, phf, pef, val_mae, hv, n_vpts, epist)

    wl = wts.get('log', 0.0)
    if wl > 0.02 and lmeta_f is not None:
        w, xw, wf, pw1s, aw, bw, phw, c0, w_lo, w_hi = lmeta_f
        qw = _cont_quantiles(w, xw, wf, pw1s, aw, bw, phw, pef, 0.0, 0, 0, np.zeros(H_run))
        qw = np.clip(wf[None, :] + np.clip(qw - wf[None, :], -6.0, 3.0), w_lo, min(w_hi + 0.5, 40.5))
        qlog = zero_z + np.exp(qw) - c0
        q_cont = med_c[None, :] + (1.0 - wl) * (q_add - q_add[4:5, :]) + wl * (qlog - qlog[4:5, :])
    else:
        q_cont = q_add
    if has_zf:
        q_cont = np.maximum(q_cont, zero_z)

    if is_inter:
        q_zi = _zi_quantiles(z_raw, H_run, pef, zero_z)
        w_zi = 0.70 if z_frac >= 0.55 else 0.45
        if orig1 is not None:
            _, pr1, mt1, zc1, e1, vm1, yt1 = orig1
            mc1 = np.sum([wts[k] * pr1[k] for k in wts], axis=0)
            ep1 = np.sum([wts[k] * np.abs(pr1[k] - mc1) for k in wts], axis=0)
            x1, p11, a1, b1, ph1, pe1, _, _ = mt1
            qc1 = _cont_quantiles(zc1, x1, mc1, p11, a1, b1, ph1, pe1, 0.0, 0, 0, ep1)
            if has_zf:
                qc1 = np.maximum(qc1, zero_z)
            qz1 = _zi_quantiles(z_raw[:e1], hv, pe1, zero_z)
            sc_c, sc_z = _mae_crps(yt1, qc1[:, vm1]), _mae_crps(yt1, qz1[:, vm1])
            dz = (sc_z - sc_c) / max(min(sc_c, sc_z), 1e-7)
            w_zi = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, dz / ENS_TEMP))))
        if w_zi > 0.85:
            q_z = q_zi
        elif w_zi < 0.15:
            q_z = q_cont
        else:
            q_z = (1.0 - w_zi) * q_cont + w_zi * q_zi
            if w_zi >= 0.55:
                q_z = np.where(q_zi <= zero_z + 1e-12, zero_z, q_z)
    else:
        q_z = q_cont

    return _finish(q_z)
