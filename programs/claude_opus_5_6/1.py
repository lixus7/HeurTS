"""Many simple readings of the past, each replayed at past origins; the blend is
learned per lead time from those replays, and so is the spread."""
import numpy as np
from scipy.signal import lfilter

QS = np.arange(1, 10) / 10.0
# quantiles of an error with unit mean absolute value: midway between Gauss and Laplace
STD = np.array([-1.61, -.985, -.585, -.27, 0, .27, .585, .985, 1.61])
UNIT = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600, 'D': 86400}


def periods(m, freq, n):
    """m plus calendar periods that contain a whole number of m."""
    f = str(freq).split('-')[0].upper()
    u = f.lstrip('0123456789')
    k = int(f[:len(f) - len(u)] or 1)
    ps = [m]
    if u in UNIT and k > 0:
        day = 86400 / (k * UNIT[u])
        for p in (day, 7 * day, 364 * day):
            if p == int(p) and p > ps[-1] and p % ps[-1] == 0 and n >= 1.2 * p and len(ps) < 3:
                ps.append(int(p))
    return [p for p in ps if p > 1]


def fill(y, m):
    bad = np.isnan(y)
    if not bad.any():
        return y
    t = np.arange(len(y))
    s = np.zeros(len(y))
    if m > 1 and (~bad).sum() >= 3 * m:
        ph = t % m
        c = np.bincount(ph[~bad], minlength=m)
        a = np.bincount(ph[~bad], y[~bad], minlength=m)
        s = np.where(c > 0, a / np.maximum(c, 1), np.mean(y[~bad]))[ph]
    r = y - s
    return np.interp(t, t[~bad], r[~bad]) + s


def boxcox_power(x, m):
    """Power that removes the link between local level and local spread."""
    w = m if m >= 4 else 8
    while w * 6 > len(x) and w > 4:
        w = max(4, w // 2)
    k = len(x) // w
    if k < 6:
        return 1.0
    X = x[len(x) - k * w:].reshape(k, w)
    a, s = X.mean(1), X.std(1)
    ok = (a > 0) & (s > 0)
    if ok.sum() < 6:
        return 1.0
    a, s = np.log(a[ok]), np.log(s[ok])
    a = a - a.mean()
    return float(np.clip(1 - (a * (s - s.mean())).mean() / ((a * a).mean() + .02), 0, 1))


def experts(z, cs, O, hs, m, ps, H):
    """Point readings at origins O for leads hs -> list of (K, len(hs)), priors."""
    nh, K = len(hs), len(O)
    M = min(max(m, 12), 96)
    i = np.arange(M)
    off = np.concatenate([hs, -1 - i])
    I = O[:, None] - 1 - i
    v0 = I >= 0
    ZI = z[np.maximum(I, 0)]
    wf = .5 ** i * v0
    wm = .5 ** (i / max(4., m / 4)) * v0
    wf = wf / wf.sum(1, keepdims=True)
    wmn = wm / wm.sum(1, keepdims=True)
    fb = np.repeat((cs[O] / O)[:, None], len(off), 1)
    # mean growth per step, over a look-back twice the horizon, season against season
    q = np.minimum(m, np.maximum(O // 3, 1))
    L = np.minimum(max(2 * H, 2 * m, 8), O - q)
    slope = np.where(L > 0, ((cs[O] - cs[O - q]) - (cs[O - L] - cs[O - L - q])) / q / np.maximum(L, 1), 0)
    ramp = .8 * slope[:, None] * (hs + 1)
    out, pri = [], []
    for p in [1] + ps:
        J = 8 if p <= 60 else 5
        ph = off % p
        idx = (O[:, None] + ph - p)[None] - p * np.arange(J)[:, None, None]
        ok = idx >= 0
        X = z[np.maximum(idx, 0)]
        w = ok * (.85 ** np.arange(J))[:, None, None]
        sw = w.sum(0)
        B = np.where(sw > 0, (X * w).sum(0) / np.maximum(sw, 1e-9), fb)
        A = np.where(ok[0], X[0], fb)
        r = ZI - B[:, nh:]
        b = B[:, :nh]
        cf = b + (r * wf).sum(1, keepdims=True)
        cm = b + (r * wmn).sum(1, keepdims=True)
        out += [A[:, :nh], b, cf, cm]
        if p == 1:
            pri += [1.5, 1, 1, 1.5] if m == 1 else [.3] * 4
        else:
            pri += [.5, 1, 1, 2]
            wg = wm * ok[1][:, nh:]
            g = ((ZI - X[1][:, nh:]) * wg).sum(1, keepdims=True) / np.maximum(wg.sum(1, keepdims=True), 1e-9)
            out.append(A[:, :nh] + g)
            pri.append(.7)
        if p == m:
            out.append(cm + ramp)
            pri.append(1. if m == 1 else .7)
        fb = B
    return out, pri


def climate(z, O, hs, m):
    """Same-phase empirical quantiles over a long window -> (9, K, len(hs))."""
    J = int(np.clip(1024 // m, 8, 64))
    u, inv = np.unique(hs % m, return_inverse=True)
    idx = (O[:, None] + u - m)[None] - m * np.arange(J)[:, None, None]
    X = np.sort(np.where(idx >= 0, z[np.maximum(idx, 0)], np.inf), 0)
    c = (idx >= 0).sum(0)
    pos = np.clip(QS[:, None, None] * (c + 1) - 1, 0, np.maximum(c - 1, 0))
    lo = pos.astype(int)
    hi = np.minimum(lo + 1, np.maximum(c - 1, 0))
    a, b = np.take_along_axis(X, lo, 0), np.take_along_axis(X, hi, 0)
    miss = c == 0
    a = np.where(miss, z[O - 1][:, None], a)
    b = np.where(miss, a, b)
    return (a + (pos - lo) * (b - a))[:, :, inv]


def ar_fit(z, e, lags, p):
    """Ridge autoregression on deviations from the phase mean, data before e."""
    s = max(0, e - 2000)
    t = np.arange(s, e) % p
    c = np.bincount(t, minlength=p)
    mu = z[s:e].mean()
    prof = (np.bincount(t, z[s:e], minlength=p) + mu) / (c + 1)
    d = z - prof[np.arange(len(z)) % p]
    lo, hi = np.quantile(d[s:e], [.005, .995])
    d = np.clip(d, lo, hi)
    coef = np.zeros(len(lags))
    use = [k for k, l in enumerate(lags) if l <= (e - s) // 3]
    use = use[:max(1, (e - s) // 10)]
    Lm = max(lags[k] for k in use) if use else 1
    if not use or e - s - Lm < 5:
        coef[0] = .9
        return coef, prof, d
    x = d[s:e]
    N = len(x)
    X = np.stack([x[Lm - lags[k]:N - lags[k]] for k in use])
    G = X @ X.T
    G[np.diag_indices(len(use))] += 5 * x.var() + 1e-9
    coef[use] = np.linalg.solve(G, X @ x[Lm:])
    return coef, prof, d


def recurse(past, lags, c, H):
    """Iterate the autoregression H steps for every column of past. Short lags go
    through a compiled filter, long ones are fed in as known input block by block."""
    Lm, K = past.shape
    cut = 60
    far = [(l, a) for l, a in zip(lags, c) if l > cut]
    P = max(l for l in lags if l <= cut)  # lag 1 is always there
    a = np.zeros(P + 1)
    for l, v in zip(lags, c):
        if l <= cut:
            a[l] = v
    zi = np.stack([a[i + 1:] @ past[Lm - P + i:][::-1] for i in range(P)])
    den = -a
    den[0] = 1.
    x = np.concatenate([past, np.zeros((H, K))])
    step = min([l for l, _ in far] or [H])
    for s in range(Lm, Lm + H, step):
        e = min(s + step, Lm + H)
        u = np.zeros((e - s, K))
        for l, v in far:
            u += v * x[s - l:e - l]
        x[s:e], zi = lfilter([1.], den, u, axis=0, zi=zi)
    return x[Lm:]


def ar_run(z, O, n, H, m, ps):
    p = m
    for c in ps:
        if c <= 7 * m and n >= 6 * c:
            p = c
    lags = [1]
    cand = [m, 2, m + 1, p, 3, p + 1, m - 1, 2 * m, p - 1, 4, 6]
    if m == 1:
        cand = [2, 3, 4, 5, 6, 7, 8, 10, 12]
    for l in cand:
        if l > 0 and l not in lags and l <= n // 3:
            lags.append(l)
    out = []
    for e, V in ((int(O.min()), O), (n, np.array([n]))):
        c, prof, d = ar_fit(z, e, lags, p)
        I = np.arange(-max(lags), 0)[:, None] + V
        f = recurse(np.where(I >= 0, d[np.maximum(I, 0)], 0), lags, c, H)
        out.append(np.nan_to_num(f.T, nan=0., posinf=1e6, neginf=-1e6)
                   + prof[(V[:, None] + np.arange(H)) % p])
    return out


def core(z, bad, jac, H, m, ps):
    n = len(z)
    cs = np.concatenate([[0.], np.cumsum(z)])
    # --- replay origins
    S = int(max(2, min(n // 2, max(n - 2 * m, n // 4), max(8 * H, 4 * m))))
    K = min(14, S)
    O = np.unique(n - np.round(S * np.arange(1, K + 1) / K).astype(int))
    K = len(O)
    hs = np.unique(np.round(np.concatenate([np.geomspace(1, H, 20), np.linspace(1, H, 28)])).astype(int)) - 1
    T = O[:, None] + hs
    ok = T < n
    Tc = np.minimum(T, n - 1)
    ok &= ~bad[Tc]
    truth, jc = z[Tc], jac[Tc]
    hf = np.arange(H)
    On = np.array([n])
    F, pri = experts(z, cs, O, hs, m, ps, H)
    G, _ = experts(z, cs, On, hf, m, ps, H)
    QB, QBf = climate(z, O, hs, m), climate(z, On, hf, m)[:, 0]
    ar, arf = ar_run(z, O, n, H, m, ps)
    F += [QB[4], ar[:, hs]]
    G += [QBf[4][None], arf]
    pri = np.array(pri + [1., 2.])
    R = np.ptp(z)
    lo, hi = z.min() - R, z.max() + R
    F = np.clip(np.stack(F), lo, hi)
    G = np.clip(np.stack(G)[:, 0], lo, hi)
    # --- lead-time nodes
    nb = 4 if H > 3 else 1
    node = np.linspace(0, np.log(H), nb)
    lh = np.log(hs + 1.)
    sd = max(.5, .5 * (node[-1] / max(nb - 1, 1)))
    dens = np.gradient(lh) if len(lh) > 1 else np.ones(1)
    ker = (np.exp(-.5 * ((lh - node[:, None]) / sd) ** 2) + 1e-6) * dens
    om = ker[:, None, :] * (ok * (.5 ** ((n - O) / S))[:, None])[None]
    tot = om.sum((1, 2), keepdims=True)
    if tot.min() <= 0:
        om = ker[:, None, :] * np.ones((1, K, 1))
        tot = om.sum((1, 2), keepdims=True)
    om = om / tot
    po = om.sum(2)
    neff = 1 / (po ** 2).sum(1)
    st = 4 * np.sqrt(neff)
    # --- exponentiated-gradient stacking on absolute error
    E = len(pri)
    Fm, tv = F.reshape(E, -1), truth.ravel()
    omj = om * np.minimum(jc, 50 * np.median(jc) + 1e-12)
    omj = (omj / np.maximum(omj.sum((1, 2), keepdims=True), 1e-300)).reshape(nb, -1)
    keep = omj.max(0) > 0
    Fk, tk, ok_ = Fm[:, keep], tv[keep], omj[:, keep]
    mae = ok_ @ np.abs(Fk - tk).T
    sc = np.maximum(mae.min(1), 1e-9 * (R + 1e-12))[:, None]
    lw0 = np.log(pri / pri.sum())
    lw = np.repeat(lw0[None], nb, 0)
    W = np.exp(lw)
    acc = np.zeros_like(W)
    IT = 20
    Fk, tk, ok_, FT = [v.astype(np.float32) for v in (Fk, tk, ok_, Fk.T)]
    for k in range(IT):
        g = (np.sign(W.astype(np.float32) @ Fk - tk) * ok_) @ FT / sc
        g -= g.min(1, keepdims=True)
        lw = lw - (st / IT)[:, None] * np.minimum(g, 5)
        lw -= lw.max(1, keepdims=True)
        W = np.exp(lw)
        W /= W.sum(1, keepdims=True)
        if k >= IT // 2:
            acc += W
    W = acc / acc.sum(1, keepdims=True)

    def lead(V, h):
        """interpolate node values (nb, ...) over log lead -> (len(h), ...)"""
        if nb == 1:
            return np.repeat(V, len(h), 0)
        x = np.log(h + 1.) / node[1]
        a = np.minimum(x.astype(int), nb - 2)
        f = np.clip(x - a, 0, 1)[:, None]
        return V[a] * (1 - f) + V[a + 1] * f

    P = np.einsum('ekh,he->kh', F, lead(W, hs))
    Pf = np.einsum('eh,he->h', G, lead(W, hf))
    # --- spread by phase of the season
    pp = 1
    for c in [m] + ps:
        if c <= 7 * m and n >= 5 * c:
            pp = c
    ph = np.ones(pp)
    if pp > 1:
        J = min(n // pp, 12)
        X = z[n - J * pp:].reshape(J, pp)
        a = np.abs(X - X.mean(0)).mean(0)
        if a.mean() > 0:
            ph = np.maximum((J * a / a.mean() + 3) / (J + 3), .05)
    s, sf = ph[(T - n) % pp], ph[hf % pp]
    # --- error quantiles per node
    U = ((truth - P) / s).ravel()
    omf = om.reshape(nb, -1)
    od = np.argsort(U)
    Us, Wo = U[od], omf[:, od]
    cw = np.cumsum(Wo, 1) - .5 * Wo
    D = np.empty((nb, 9))
    grow = np.exp(.25 * (node - omf @ np.tile(lh, K)))
    for b in range(nb):
        e = np.interp(QS, cw[b], Us)
        c, a = neff[b] / (neff[b] + 8), 3 / (3 + neff[b])
        med = e[4]
        spread = (1 - a) * (e - med) + a * (omf[b] @ np.abs(U)) * STD
        D[b] = c * med + spread * (1 + 1 / neff[b]) * grow[b]
    QA = P + s * lead(D, hs).T[:, None, :]
    QAf = Pf + sf * lead(D, hf).T
    # --- share given to the same-phase climate, by replayed quantile loss
    v = np.array([0, .25, .5, .75, 1.])
    Lv = np.empty((nb, 5))
    q = QS[:, None, None]
    for k in range(5):
        e = truth - (QA + v[k] * (QB - QA))
        Lv[:, k] = omj @ np.maximum(q * e, (q - 1) * e).sum(0).ravel()
    rel = Lv / np.maximum(Lv.min(1, keepdims=True), 1e-300) - 1
    wv = np.array([1, 1, .6, .4, .2]) * np.exp(-np.minimum(2 * st[:, None] * rel, 500))
    vv = ((wv @ v) / wv.sum(1))[:, None]
    return QAf + lead(vv, hf)[:, 0] * (QBf - QAf)


def predict(y, H, m, freq):
    H = int(H)
    y = np.array(y, dtype=np.float64).ravel()[-8192:]
    y[~np.isfinite(y)] = np.nan
    good = np.flatnonzero(~np.isnan(y))
    if len(good) == 0:
        return np.zeros((9, H))
    y = y[good[0]:]
    obs = y[~np.isnan(y)]
    top = np.abs(obs).max()
    if top < 1e-290 or obs.min() == obs.max():
        return np.full((9, H), obs[-1])
    y, obs = y / top, obs / top
    lo, hi = obs.min(), obs.max()
    n = len(y)
    rt = np.sqrt(np.arange(1, H + 1.))
    simple = obs[-1] + STD[:, None] * np.abs(np.diff(obs)).mean() * rt
    if n < 6 or len(obs) < 5:
        Q = simple
    else:
        m = max(1, int(m))
        if n < m + 2:
            m = 1
        ps = periods(m, freq, n)
        bad = np.isnan(y)
        x = fill(y, m)
        lam = 1.
        if lo >= 0:
            x = np.maximum(x, 0)
            lam = boxcox_power(x, m)
        if lam < .95:
            u = x / obs.mean() + .02
            lam = max(lam, .25 if (obs == 0).mean() > .01 else 1e-3)
            z, jac = (u ** lam - 1) / lam, u ** (1 - lam)
        else:
            lam, z, jac = 1., x - np.median(obs), np.ones(n)
        k = max(np.abs(z - np.median(z)).mean(), 1e-12)
        with np.errstate(all='ignore'):
            Q = core(z / k, bad, jac, H, m, ps) * k
            if lam < 1:
                Q = (np.maximum(lam * Q + 1, 0) ** (1 / lam) - .02) * obs.mean()
            else:
                Q = Q + np.median(obs)
        Q = np.where(np.isfinite(Q), Q, simple)
        # a phase that has not moved for five or more seasons stays put
        J = min(n // m, 12)
        if m >= 4 and J >= 5:
            X = x[n - J * m:].reshape(J, m)
            flat = np.ptp(X, 0) == 0
            # unless plain chance would produce such a run (sparse demand)
            for c in np.unique(X[-1][flat])[:20]:
                if (X == c).mean() ** J * m > .05:
                    flat &= X[-1] != c
            if 0 < flat.mean() < .8:
                h = np.arange(H) % m
                Q = np.where(flat[h], X[-1][h], Q)
    # --- limits: sign, sanity range, and levels the series keeps bumping into
    a, b = lo - (hi - lo), hi + (hi - lo)
    if lo >= 0:
        a = max(a, 0.)
    if hi <= 0:
        b = min(b, 0.)
    for lim in (lo, hi):
        e = np.concatenate([[0], obs == lim])
        if e.sum() >= max(5, .01 * len(obs)) and (np.diff(e) == 1).sum() >= 3:
            a, b = (lim, b) if lim == lo else (a, lim)
    if lo == 0:  # nothing can lie between zero and the smallest positive value
        Q = np.where(Q < .5 * obs[obs > 0].min(), 0, Q)
    Q = np.sort(np.clip(Q, a, b), 0) * top
    return np.clip(np.nan_to_num(Q), -1.7e308, 1.7e308)
