"""Shrunken cycles + validated oscillations + level deviations that last as long as they are old."""
import math
import numpy as np
from scipy.optimize import nnls

QS = np.arange(1, 10) / 10.0
ZQ = np.array([-1.2816, -.8416, -.5244, -.2533, 0., .2533, .5244, .8416, 1.2816])


def periods(m, freq, N):
    """usable cycles, main cycle D, long cycle W=7D or 0"""
    f = str(freq or '').upper().split('-')[0].strip()
    k = ''.join(c for c in f if c.isdigit())
    u = ''.join(c for c in f if c.isalpha())
    k = max(int(k), 1) if k else 1
    m = int(m) if m and m > 1 else 1
    sec = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600}.get(u)
    c, day = {m}, 0
    if sec:
        day = 86400 // (k * sec)
        c |= {day, 7 * day}
        if k * sec <= 300:
            c.add(3600 // (k * sec))
    elif u == 'D' and k == 1:
        c |= {5, 260} if m == 5 else {7, 365}
    elif u == 'B':
        c |= {5, 260}
    elif u and k == 1:
        c.add({'W': 52, 'M': 12, 'Q': 4}.get(u[0], 1))
    c = sorted(p for p in c if p > 1 and N >= 2 * p)
    D = day if day in c else m if m in c else c[0] if c else 1
    return c, D, 7 * D if (sec and 7 * D in c and D > 1) else 0


def csm(v, k):
    """circular moving average, half width k"""
    n = v.shape[-1]
    k = min(int(k), (n - 1) // 2)
    if k < 1:
        return v
    e = np.concatenate([v[..., :1] * 0, v[..., -k:], v, v[..., :k]], -1).cumsum(-1)
    return (e[..., 2 * k + 1:] - e[..., :-2 * k - 1]) / (2 * k + 1)


def tmpl(x, P, tau=12.):
    """recency-weighted cycle, shrunk per band of harmonics"""
    N = len(x)
    K = min(N // P, 60)
    Z = x[N - K * P:].reshape(K, P)
    mu = Z.mean(1)
    sl = np.gradient(mu) / P
    sl[0] *= .5
    sl[-1] *= .5
    Z = Z - mu[:, None] - sl[:, None] * (np.arange(P) - (P - 1) / 2)
    if K >= 4:
        pm = np.median(Z, 0)
        r = Z - pm
        a = np.abs(r)
        s = np.maximum(csm(1.4826 * np.median(a, 0), P // 24), .3 * a.mean()) * 2.5
        Z = pm + np.clip(r, -s, s)
    w = np.exp(-np.arange(K)[::-1] / tau)
    w /= w.sum()
    ne = 1 / (w @ w)
    T = w @ Z
    F = np.fft.rfft(T)
    R = np.fft.rfft(Z - T, axis=1)
    pw = F.real ** 2 + F.imag ** 2
    er = w @ (R.real ** 2 + R.imag ** 2) / max(ne - 1, .5)
    g = np.zeros(len(F))
    a = 1
    while a < len(F):
        b = min(3 * a + 1, len(F))
        g[a:b] = max(0., 1 - 2 * er[a:b].sum() / (pw[a:b].sum() + 1e-300))
        a = b
    pw[0] = 0
    return np.fft.irfft(F * g, P), float((g * pw).sum() / (pw.sum() + 1e-300)), ne


def fill(z, D, W):
    """same-phase median + level of that time"""
    N = len(z)
    if D > 1 and N >= 3 * D:
        P = W if W and N >= 4 * W else D
        n = -(-N // P) * P
        Z = np.concatenate([np.full(n - N, np.nan), z]).reshape(-1, D)
        good = np.isfinite(Z).sum(1)
        good = good >= max(1, min(D // 4, np.median(good[good > 0])))
        lev = np.full(len(Z), np.nan)
        lev[good] = np.nanmedian(Z[good], 1)
        i = np.arange(len(Z))
        if good.any():
            lev = np.interp(i, i[good], lev[good])
            R = (Z - lev[:, None]).reshape(-1, P)
            has = np.isfinite(R).any(0)
            pm = np.zeros(P)
            pm[has] = np.nanmedian(R[:, has], 0)
            est = (lev[:, None] + np.tile(pm, n // P).reshape(-1, D)).ravel()[n - N:]
            return np.where(np.isfinite(z), z, est)
    i = np.arange(N)
    g = np.isfinite(z)
    return np.interp(i, i[g], z[g])


def tame(z, D, W):
    """pull one-off events back to the usual spread of their phase"""
    N = len(z)
    P = W if W and N >= 6 * W else D
    K = N // P
    if P < 2 or K < 4:
        return z
    Z = z[N - K * P:].reshape(K, P)
    B = Z.reshape(-1, D)
    lev = np.repeat(np.median(B, 1), D).reshape(K, P)
    R = Z - lev
    pm = np.median(R, 0)
    R = R - pm
    a = np.abs(R)
    s = 4 * np.maximum(csm(1.4826 * np.median(a, 0), P // 48 if P >= 20 else 0), .3 * a.mean())
    bad = (a > s).ravel()
    ok = np.flatnonzero(~bad)
    if len(ok) == 0 or bad.mean() > .1:
        return z
    bad[ok[-1] + 1:] = False
    if bad.any():
        z = z.copy()
        z[N - K * P:] = np.where(bad, (lev + pm + np.clip(R, -s, s)).ravel(), z[N - K * P:])
    return z


def sines(v, f, it):
    """joint Gauss-Newton on frequencies and amplitudes"""
    n = len(v)
    t = np.arange(n) - (n - 1) / 2
    for j in range(it + 1):
        E = np.exp(2j * np.pi * t[:, None] * f)
        A = np.hstack([E.real, E.imag])
        k = len(f)
        if j:
            dE = 2 * np.pi * t[:, None] * (E.real * ab[k:] - E.imag * ab[:k])
            A = np.hstack([A, dE])
        G = A.T @ A
        d = np.diag(G).copy()
        c = np.linalg.solve(G + np.diag(1e-3 * d + 1e-12 * d.max() + 1e-300), A.T @ v)
        ab = c[:2 * k]
        if j:
            f = np.clip(f + np.clip(c[2 * k:], -.3 / n, .3 / n), 1e-5, .5)
    return f, ab


def wave(f, ab, t):
    E = np.exp(2j * np.pi * t[:, None] * f)
    return E.real @ ab[:len(f)] + E.imag @ ab[len(f):]


def osc(x, H, L):
    """oscillations, kept only if they predict the last third"""
    v = x[-L:]
    k = L // 16
    e = np.concatenate([[0.], v[k:0:-1], v, v[-2:-k - 2:-1]]).cumsum()
    v = v - (e[2 * k + 1:] - e[:-2 * k - 1]) / (2 * k + 1)
    lim = 4 * np.abs(v).mean()
    v = np.clip(v, -lim, lim)
    n = 2 * L // 3
    a, b = v[:n], v[n:]
    s0 = b @ b
    if s0 <= 1e-12 * L or a @ a <= 1e-12 * L:
        return None
    nf = 2048 if L <= 1024 else 4096
    lo = int(nf * 1.5 / (2 * k + 1)) + 1
    tb = np.arange(n, L) - (n - 1) / 2
    f, r, best = np.zeros(0), a, (.15, None, 0, 0.)
    win = np.hanning(n)
    for q in range(1, 11):
        S = np.abs(np.fft.rfft(r * win, nf))
        S[:lo] = 0
        f, ab = sines(a, np.append(f, S.argmax() / nf), 1)
        r = a - wave(f, ab, np.arange(n) - (n - 1) / 2)
        p = wave(f, ab, tb)
        gain = 1 - ((b - p) ** 2).sum() / s0
        if gain > best[0] + (.01 if best[2] else 0):
            best = (gain, f.copy(), q, min(1., max(0., (b @ p) / (p @ p + 1e-300))))
        if (q >= 2 and gain < .03) or (q >= 4 and not best[2]) or q - best[2] >= 3 and best[2]:
            break
    if not best[2]:
        return None
    f, ab = sines(v, best[1], 1)
    t = np.arange(L + H) - (L - 1) / 2
    w = wave(f, ab, t) * best[3]
    return w[:L], w[L:]


def alike(U, D, H):
    """shape from the days that resemble the target weekday"""
    K = min(len(U) // D, 63)
    Z = U[len(U) - K * D:].reshape(K, D)
    Z = Z - Z.mean(1)[:, None]
    lags = [k for k in list(range(1, 21)) + [21, 28] if k < K]
    C = np.full((7, len(lags), D), np.nan)
    for j, k in enumerate(lags):
        A = np.abs(Z[k:] - Z[:-k])
        al = A.mean(0)
        for e in range(7):               # same weekday as target day K+e
            B = A[(K + e - k) % 7::7]
            C[e, j] = (B.sum(0) + 2 * al) / (len(B) + 2)
    C = csm(C, D // 16)
    C = C + .02 * C.mean() + 1e-12
    idx = K + np.arange(7)[:, None] - np.array(lags)
    nd = np.array([[1 <= k - e <= 14 or k in (21, 28) for k in lags] for e in range(7)])
    good = (idx >= 0) & (idx < K) & nd
    V = Z[np.clip(idx, 0, K - 1)]
    w = np.where(good[:, :, None], (C / C.min(1, keepdims=True)) ** -4., 0.)
    o = V.argsort(1)
    V = np.take_along_axis(V, o, 1)
    w = np.take_along_axis(w, o, 1)
    c = w.cumsum(1)
    tot = c[:, -1:]
    w = np.clip(np.minimum(c, .75 * tot) - np.maximum(c - w, .25 * tot), 0, None)
    return ((w * V).sum(1) / w.sum(1)).ravel()


def krige(x, xr, Dl, ws, M, h):
    """level and spread at distance h derived from the block-mean variogram"""
    N = len(x)
    c1, c2 = np.append(0, x.cumsum()), np.append(0, xr.cumsum())
    Ls, S = [], []
    L = 1
    while L <= max(2, N // 5):
        c = c1 if L <= Dl else c2
        d = (c[2 * L:] - 2 * c[L:-L] + c[:-2 * L]) / L
        S.append(np.abs(d).mean() ** 2 * 1.571)
        Ls.append(L)
        L *= 2
    Ls, S = np.array(Ls, float), np.array(S)
    S = S + 1e-9 * S.max() + 1e-300
    w = np.append(ws, N).astype(float)
    df = np.abs(w[:, None] - w)
    A, Cs, cs, c0 = [], [], [], []
    for tau in [0, 2, 8, 32, 128, 512, 2048, -1]:
        if tau > max(N / 3, 2):
            continue
        if tau < 0:
            V = lambda n: -(n ** 3 - n) / 3
            f = -(h + (w[:, None] - 1) / 2)
        else:
            r = math.exp(-1 / tau) if tau else 0.
            V = lambda n, r=r: n * (1 + r) / (1 - r) - 2 * r * (1 - r ** n) / (1 - r) ** 2
            f = r ** h * ((1 - r ** w) / (1 - r) / w)[:, None]
        A.append((4 * V(Ls) - V(2 * Ls)) / Ls ** 2)
        Cs.append((V(w)[:, None] + V(w) - V(df)) / 2 / (w[:, None] * w))
        cs.append(f)
        c0.append(0. if tau < 0 else 1.)
    g = np.sqrt(np.minimum(N / Ls, 50)) / S
    co, _ = nnls(np.array(A).T * g[:, None], S * g)
    p = len(w)
    G = np.ones((p + 1, p + 1))
    G[p, p] = 0
    G[:p, :p] = np.tensordot(co, np.array(Cs), 1)
    sc = np.abs(G[:p, :p]).max() + 1e-300
    G[:p, :p] = G[:p, :p] / sc + 1e-9 * np.eye(p)
    b = np.ones((p + 1, len(h)))
    b[:p] = np.tensordot(co, np.array(cs), 1) / sc
    s = np.linalg.solve(G, b)
    var = (co @ np.array(c0) / sc - (s[:p] * b[:p]).sum(0) - s[p]) * sc
    return s[:p].T @ M, np.maximum(var, S.min() * .05)


def smooth_exp(v, D, H):
    """damped-trend smoothing averaged over a grid"""
    N = len(v)
    pos = v.min() > 0
    lv = np.log(v) if pos else v
    Th, Tf = 0., np.zeros(H)
    if D > 1 and N >= 2 * D:
        T, _, _ = tmpl(lv, D)
        Th, Tf = T[(np.arange(N) - N) % D], T[np.arange(H) % D]
    a = np.exp(lv - Th) if pos else lv - Th
    al, be, ph = [g.ravel() for g in np.meshgrid([.1, .25, .45, .7, .95], [0., .05, .15, .4],
                                                 [.8, .9, .97, 1.])]
    k = N // 2
    b = np.full(len(al), (np.median(a[-k:]) - np.median(a[:k])) / (N - k))
    l = np.full(len(al), np.median(a[:3])) - b
    LL, BB = np.empty((N, len(al))), np.empty((N, len(al)))
    for t in range(N):
        pb = ph * b
        q = l + pb
        e = a[t] - q
        l = q + al * e
        b = pb + al * be * e
        LL[t], BB[t] = l, b
    cp = np.cumsum(ph ** np.arange(1, H + 1)[:, None], 0)
    hs = np.unique(np.linspace(1, max(1, min(H, N // 2)), 8).astype(int))
    err, t0 = 0., max(2, N // 4)
    for h in hs:
        if N - h - t0 >= 2:
            e = np.abs(LL[t0:N - h] + BB[t0:N - h] * cp[h - 1] - a[t0 + h:, None])
            err = err + e.mean(0)
    w = np.ones(len(al))
    if np.ndim(err):
        w = (err / (err.min() + 1e-300) + 1e-9) ** -8.
    f = (l + cp * b) @ (w / w.sum())
    return np.maximum(f, 0) * np.exp(Tf) if pos else f + Tf


def pin(e, q):
    d = e[..., None] - q
    return (QS * d - np.minimum(d, 0)).mean(-1)


def core(y, H, m, freq):
    y = np.array(y, float).ravel()[-8192:]
    y[~np.isfinite(y)] = np.nan
    ok = np.isfinite(y)
    if not ok.any():
        return np.zeros((9, H))
    y = y[ok.argmax():]
    ok = np.isfinite(y)
    v = y[ok]
    sc = np.quantile(np.abs(v), .9) or np.abs(v).max()
    if v.max() == v.min() or sc == 0:
        return np.full((9, H), v[-1])
    y, v = y / sc, v / sc
    N, hh = len(y), np.arange(1, H + 1)
    nonneg = v.min() >= 0
    if len(v) < 8:
        q = v[-1] + ZQ[:, None] * 1.25 * np.abs(np.diff(v)).mean() * np.sqrt(hh)
        return (np.maximum(q, 0) if nonneg else q) * sc
    s = 0.
    if nonneg and len(v) >= 40:
        lo, hi = np.quantile(v, [.05, .98])
        if hi > 1.5 * lo:
            s = np.median(v[v > 0])
    fwd = (lambda a: np.arcsinh(a / s)) if s else (lambda a: a)
    inv = (lambda a: np.sinh(np.minimum(a, 600)) * s) if s else (lambda a: a)
    z = fwd(y)
    lo, a, hi = np.nanquantile(z, [.025, .5, .975])
    if hi > lo:                          # absurd spikes only
        z = np.clip(z, a - 12 * (hi - lo), a + 12 * (hi - lo))
    zmin, zmax = np.nanmin(z), np.nanmax(z)
    ps, D, W = periods(m, freq, N)
    if not ok.all():
        z = fill(z, D, W)
    z = tame(z, D, W)
    z0 = z
    x, Ts, Tl, Tlh, rho, wide = z.copy(), np.zeros(H), np.zeros(H), np.zeros(N), 0., 0.
    ih = np.arange(N) - N
    for P in ps:
        T, r, ne = tmpl(x, P)
        wide += r / ne
        if P == D:
            rho = r
        if r > 0:
            th = T[ih % P]
            x -= th
            if P <= D:
                Ts += T[(hh - 1) % P]
            else:
                Tl += T[(hh - 1) % P]
                Tlh += th
    wide = min(wide, .4)
    wide = math.sqrt((1 + wide) / (1 - wide))
    wf = np.zeros(H)
    L = min(N, max(1024, min(3 * D, 1600)))
    if L >= 60 and L >= 2 * D:
        o = osc(x, H, L)
        if o:
            x, wf = x[-L:] - o[0], o[1]
            z, Tlh, ok, N = z[-L:] - o[0], Tlh[-L:], ok[-L:], L
            W = W if N >= 2 * W else 0
    # drift and noise
    vg = lambda l: np.abs(x[l:] - x[:-l]).mean() ** 2 + 1e-300
    V1, k = vg(1), min(13, max(2, N // 4))
    Vk = vg(k)
    st = max((Vk - V1) / (k - 1), .002 * V1)
    nz = max(V1 - st, 0.) / 2
    l0 = max(2, min(H, N // 6))
    base = 1.6 * nz
    r = (vg(2 * l0) - base) / max(vg(max(l0 // 2, 1)) - base, 1e-3 * V1)
    g = math.log(max(r, 1e-6)) / math.log(2 * l0 / max(l0 // 2, 1))
    g = min(1., max(0., (g - .2) / .6))
    u = 1 / (1 + (N / 100) ** 2)
    g = (1 - u) * g + u * max(g, .9)
    # typical level for long windows
    Dl = max(5, min(D if D > 1 else 10, max(8, N // 12)))
    nb = N // Dl
    rb = lambda a: max(1.4826 * np.median(np.abs(a)), .3 * np.abs(a).mean())
    w0 = 1 / (1.02 - g)
    bl = np.median(x[N - nb * Dl:].reshape(nb, Dl), 1)
    bm = np.median(bl)
    bb = np.repeat(bl, Dl)
    bb = np.append(np.full(N - len(bb), bl[0]), bb)
    s2 = rb(x - bb) * w0
    lim = 1.5 * rb(bl - bm) * w0
    bb = np.clip(bb, bm - lim, bm + lim)
    xr = np.clip(x, bb - s2, bb + s2)
    ws = [1]
    while ws[-1] * 3 < .7 * N:
        ws.append(ws[-1] * 3)
    ws = np.array(ws)
    p = len(ws)
    c1, c2 = np.append(0, x.cumsum()), np.append(0, xr.cumsum())
    ex = [q for q in (D, W) if q > 1]
    kap = ws ** 2. * st / (ws ** 2. * st + nz + 1e-300)
    dl = 1 / (1 + 3 * ws / N)

    def prior(h):
        return kap * (g + (1 - g) * np.exp(-h[..., None] / (2.5 * ws)) * dl)

    def feats(t, h):
        M = np.empty(t.shape + (p + 1,))
        for i, w in enumerate(ws):
            a = np.maximum(t + 1 - w, 0)
            c = c1 if w <= Dl else c2
            M[..., i] = (c[t + 1] - c[a]) / (t + 1 - a)
        M[..., p] = c2[t + 1] / (t + 1)
        X = np.zeros((t + h).shape + (p + len(ex),))
        X[..., :p] = M[..., :-1] - M[..., 1:]
        for i, q in enumerate(ex):
            a = t + h - q * -(-h // q)
            good = (a >= 0) & (t + 1 >= q)
            a = np.maximum(a, 0)
            X[..., p + i] = np.where(good, x[a] - (c1[t + 1] - c1[np.maximum(t + 1 - q, 0)]) / q, 0)
        return X, M

    # backtest targets: observed, recent ones denser
    obs = np.flatnonzero(ok)
    t0 = max(3, N // 4)
    hm = max(1, min(H, int(.7 * (N - t0))))
    ed = [1]
    while ed[-1] <= hm:
        ed.append(max(ed[-1] + 1, int(ed[-1] * 1.9)))
    seg = [(a, min(b - 1, hm)) for a, b in zip(ed[:-1], ed[1:])]
    n = 260
    kk = np.arange(1, n + 1)
    f1, f2 = kk * .6180339887 % 1, kk * .7548776662 % 1
    sa = np.array(seg)
    h = sa[:, :1] + (f2 * (sa[:, 1:] - sa[:, :1] + 1)).astype(int)
    lo = np.minimum(np.searchsorted(obs, t0 + h), len(obs) - 1)
    tg = obs[lo + ((len(obs) - lo) * (1 - f1 ** 1.3) * .999999).astype(int)]
    h = np.minimum(h, np.maximum(tg - 1, 1))
    tg = np.maximum(tg, h)
    X, M = feats(tg - h, h)
    pr = np.zeros(X.shape)
    pr[..., :p] = prior(h)
    e0 = x[tg] - M[..., p] - (X * pr).sum(-1)
    hc = np.sqrt(sa[:, 0] * sa[:, 1].astype(float))
    ni = (N - t0) / (hc[:, None] + np.append(ws, ex))
    e = e0
    for _ in range(3):
        a = np.abs(e)
        w = 1 / (a + .3 * a.mean(1, keepdims=True) + 1e-12)
        w /= w.mean(1, keepdims=True)
        lam = (w * e * e).mean(1)[:, None] * n / (.09 * ni) + 1e-12
        XW = (X * w[..., None]).transpose(0, 2, 1)
        G = XW @ X
        i = np.arange(G.shape[1])
        G[:, i, i] += lam + 1e-9 * G[:, i, i].max(1, keepdims=True)
        B = np.linalg.solve(G, XW @ e0[..., None])[..., 0]
        e = e0 - (X @ B[..., None])[..., 0]
    lh, lc = np.log(hh), np.log(hc)
    tn = np.array([N - 1])
    X1, M1 = feats(tn, hh)
    B1 = np.stack([np.interp(lh, lc, b) for b in B.T], 1)
    B1[:, :p] += prior(hh)
    lev = M1[:, p] + (X1[:, :p] * B1[:, :p]).sum(1)
    shp = (X1[:, p:] * B1[:, p:]).sum(1)
    hk = np.unique(np.geomspace(1, H, 50).astype(int)) * 1.
    klev, kvar = [np.interp(lh, np.log(hk), a) for a in krige(x, xr, Dl, ws, M1[0], hk)]
    om = hh / (hh + N / 4) * min(1., max(0., (N - 200) / 200))
    lev = lev + om * (klev - lev)
    seas = Ts + Tl
    if W and N >= 14 * D and rho > 0:
        S = alike(z, D, H)
        q = 7 * D
        full = (z - x)[N - q:]
        ds = full - np.repeat(full.reshape(7, D).mean(1), D)
        i = (hh - 1) % q
        lamb = .5 * min(1., 1.2 * rho)
        seas = seas + lamb * (S[i] - ds[i])
        shp = shp * (1 - lamb)
    sp = np.ones(D)
    K = min(N // D, 40)
    if D > 1 and K >= 4:
        Z = x[N - K * D:].reshape(K, D)
        a = csm(np.abs(Z - np.median(Z, 0)).mean(0), max(1, D // 48) if D >= 20 else 0)
        sp = np.maximum((K * a / (a.mean() + 1e-300) + 4) / (K + 4), .05)
    Wv = max(4, min(max(2 * D, 20), N // 4))
    cd = np.append(0, np.abs(np.diff(x, prepend=x[0])).cumsum())
    md = cd[-1] / N + 1e-300

    def scale(t, h):
        a = np.maximum(t + 1 - Wv, 0)
        r = np.clip((cd[t + 1] - cd[a]) / (t + 1 - a) / md, .1, 10)
        return sp[(t + h - N) % D] * r ** (.5 / (1 + h / Wv))

    sd = np.sqrt((1 - u) * kvar + u * V1 * 1.571 * (.5 + .5 * hh))
    st_ = scale(tg - h, h)
    en = e / st_
    qe = np.quantile(en, QS, axis=1).T
    nn = N / (hc + Dl)
    qe = qe - (qe[:, 4] * 8 / (8 + nn))[:, None]
    lm = (pin(en, qe[:, None, :]) * st_).mean(1) * wide
    ref = np.interp(lc, lh, sd)
    qn = np.stack([np.interp(lh, lc, a) for a in (qe / ref[:, None]).T])
    nh = N / (hh + Dl)
    qn = (qn * nh + 3 * ZQ[:, None]) / (nh + 3)
    Q = lev + shp + seas + qn * sd * scale(tn, hh) * wide
    # values really seen at this phase
    K = min(N // D, 28 if D > 1 else 100)
    if K >= (5 if D > 1 else 40):
        Z = (z - Tlh)[N - K * D:].reshape(K, D)

        def dist(A):
            if D >= 20:
                A = np.vstack([A, np.roll(A, 1, 1), np.roll(A, -1, 1)])
            A = np.sort(A, 0)
            i = QS * (len(A) - 1)
            j = i.astype(int)
            return A[j] + (A[np.minimum(j + 1, len(A) - 1)] - A[j]) * (i - j)[:, None]

        k = K // 2
        le = pin(Z[k:], dist(Z[:k]).T).mean()
        sh = np.clip(.4 + 2 * (1 - le / (lm + 1e-300)), 0, .8)
        sh = np.interp(lh, lc, sh)
        Q = Q + sh * (dist(Z)[:, (hh - 1) % D] + Tl - Q)
    Q = Q + wf
    # short histories
    fade = .4 * min(1., max(0., (250 - len(z0)) / 100))
    if fade > 0:
        f = smooth_exp(inv(z0), D, H)
        f = fwd(np.maximum(f, 0) if nonneg else f)
        f = np.clip(f, 2 * zmin - zmax, 2 * zmax - zmin)
        Q = Q + fade * (f - Q[4])
    Q = np.sort(np.clip(Q, 2 * zmin - zmax, 2 * zmax - zmin), 0)
    Q = inv(Q)
    if nonneg:
        Q = np.maximum(Q, 0)
        if v.min() == 0:
            Q[Q < .5 * v[v > 0].min()] = 0
    return Q * sc


def predict(y, H, m, freq):
    H = int(H)
    with np.errstate(all='ignore'):
        try:
            Q = core(y, H, m, freq)
            if Q.shape == (9, H) and np.isfinite(Q).all():
                return Q
        except Exception:
            pass
        v = np.asarray(y, float).ravel()
        v = v[np.isfinite(v)]
        if not len(v):
            return np.zeros((9, H))
        c = np.median(v[-5:])
        d = np.quantile(v[-200:] / 2 - c / 2, QS) * 2
        return np.nan_to_num(np.sort(c + (d - d[4])[:, None] * np.ones(H), 0))
