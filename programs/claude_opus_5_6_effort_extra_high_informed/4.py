"""Reliability-shrunk calendar templates + a level with a priced memory + same-phase empirical quantiles."""
import math
import numpy as np
from scipy.optimize import nnls

mx, mn, cat = np.maximum, np.minimum, np.concatenate
Q = np.arange(1, 10) / 10
ZQ = np.array([-1.2816, -.8416, -.5244, -.2533, 0., .2533, .5244, .8416, 1.2816])


def ramp(x, a, b):
    return min(1., max(0., (x - a) / (b - a)))


def nmed(M, ax=0):
    S = np.sort(M, axis=ax)
    c = np.sum(~np.isnan(S), axis=ax, keepdims=True)
    a = np.take_along_axis(S, mx(c - 1, 0) // 2, ax)
    b = np.take_along_axis(S, mn(c // 2, S.shape[ax] - 1), ax)
    return np.squeeze(np.where(c > 0, (a + b) / 2, np.nan), ax)


def smooth(M, w):
    if w < 3 or M.shape[-1] < w:
        return M
    h = w // 2
    w = 2 * h + 1
    c = np.cumsum(cat([M[..., :1] * 0, M[..., -h:], M, M[..., :h]], -1), -1)
    return (c[..., w:] - c[..., :-w]) / w


def quant(S):
    S = np.sort(S, axis=0)
    p = Q * (len(S) - 1)
    i = mn(p.astype(int), max(len(S) - 2, 0))
    f = (p - i).reshape((9,) + (1,) * (S.ndim - 1))
    return S[i] * (1 - f) + S[mn(i + 1, len(S) - 1)] * f


def pinball(d, ax):
    q = Q.reshape((9,) + (1,) * (d.ndim - 1))
    return mx(q * d, (q - 1) * d).mean(axis=ax)


def calendar(freq, m):
    f = str(freq).upper().split('-')[0]
    i = 0
    while i < len(f) and f[i].isdigit():
        i += 1
    k, u = int(f[:i] or 1), f[i:]
    sec = {'S': 1, 'SEC': 1, 'T': 60, 'MIN': 60, 'H': 3600}
    if u in sec:
        s = k * sec[u]
        P = [86400 / s, 604800 / s]
        if s <= 300:
            P = [3600 / s] + P
    else:
        P = {'D': [7, 365.25], 'B': [5, 261], 'W': [52.18], 'M': [12], 'MS': [12], 'ME': [12],
             'Q': [4], 'QS': [4], 'QE': [4]}.get(u, [])
        P = [a / k for a in P]
    if m > 1 and all(abs(a / m - 1) > .02 for a in P):
        P.append(float(m))
    return sorted(a for a in P if a >= 2)


def phase(i, p, L):
    return mn(np.floor(i % p).astype(int), L - 1)


def template(x, p, hl):
    """recency-weighted cycle shape; coarse and fine parts each shrunk by their own noise"""
    n, P = len(x), int(round(p))
    C = min(int(n / p), int(6 * hl))
    idx = n - np.round(np.arange(C, 0, -1) * p).astype(int)[:, None] + np.arange(P)
    R = x[np.clip(idx, 0, n - 1)]
    mu = R.mean(1)
    R = R - mu[:, None] - np.gradient(mu)[:, None] / P * (np.arange(P) - (P - 1) / 2)
    if C >= 4:
        md = np.median(R, 0)
        s = smooth(np.median(np.abs(R - md), 0), 3)
        s = 1.4826 * mx(s, .5 * s.mean()) * 3
        if s.max() > 0:
            R = np.clip(R, md - s, md + s)
    w = .5 ** (np.arange(C)[::-1] / hl)
    w /= w.sum()
    ne = 1 / np.sum(w * w)
    Rs = smooth(R, int(P / 8) | 1) if P >= 12 else R
    T, rel = np.zeros(P), 0.
    for i, A in enumerate((Rs, R - Rs) if P >= 12 else (R,)):
        t = w @ A
        err = np.mean(w @ (A - t) ** 2) / max(ne - 1, .5)
        k = max(0., 1 - 2 * err / max(np.mean(t * t), 1e-300))
        T += k * t
        rel = max(rel, k)
    return T - T.mean(), rel, ne


def fill(z, p):
    """same-phase median plus the level around the gap"""
    n = len(z)
    bad = np.isnan(z)
    s = np.zeros(n)
    if p > 1 and n >= 2 * p:
        M = cat([np.full(-n % p, np.nan), z]).reshape(-1, p)
        c = np.nan_to_num(nmed(M - nmed(M, 1)[:, None], 0))
        s = c[np.arange(-n, 0) % p]
    r = z - s
    i = np.arange(n)
    r[bad] = np.interp(i[bad], i[~bad], r[~bad])
    return np.where(bad, r + s, z)


def tame(z, p, P2):
    """pull one-off events back to a bound set by the same phase (or by neighbours)"""
    n = len(z)
    if p < 4 or n < 4 * p:
        md = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(z, 2, 'edge'), 5), 1)
        d = z - md
        b = 12 * np.median(np.abs(d))
        hit = np.abs(d) > b
        hit[-2:] = False
        return np.where(hit, md + np.clip(d, -b, b), z) if b > 0 and hit.sum() <= max(1, .05 * n) else z
    C = n // p
    x = z[n - C * p:].reshape(C, p)
    x = (x - np.median(x, 1)[:, None]).ravel()
    P = P2 if P2 and n >= 5 * P2 else p
    C = len(x) // P
    x = x[len(x) - C * P:].reshape(C, P)
    md = np.median(x, 0)
    d = x - md
    s = smooth(np.median(np.abs(d), 0), 5 if P >= 12 else 1)
    b = 4 * 1.4826 * mx(s, .3 * s.mean())
    ex = (d - np.clip(d, -b, b)).ravel()
    hit = ex != 0
    if s.max() <= 0 or hit.mean() > .1 or not hit.any() or hit.all():
        return z
    ex[np.flatnonzero(~hit)[-1] + 1:] = 0
    z = z.copy()
    z[n - len(ex):] -= ex
    return z


def sinus(v, t, om, it):
    """joint Gauss-Newton for amplitudes, phases, frequencies"""
    N, K = len(v), len(om)
    for j in range(it + 1):
        th = t[:, None] * om
        c, s = np.cos(th), np.sin(th)
        B = cat([c, s], 1)
        ab = np.linalg.solve(B.T @ B + 1e-4 * N * np.eye(2 * K), B.T @ v)
        if j < it:
            J = cat([B, (c * ab[K:] - s * ab[:K]) * t[:, None] / N], 1)
            G = J.T @ J
            d = np.linalg.solve(G + np.diag(1e-4 * np.diag(G) + 1e-12), J.T @ v)[2 * K:]
            om = om + np.clip(d, -3, 3) / N
    return om, ab, B @ ab


def oscillate(x):
    """free-frequency sinusoids, kept only if they predict the last third"""
    N = min(len(x), 1400)
    if N < 60:
        return None
    v = x[-N:]
    L = N // 6 | 1
    c = cat([[0.], np.cumsum(v)])
    i = np.arange(N)
    a, b = mx(i - L // 2, 0), mn(i + L // 2 + 1, N)
    v = v - (c[b] - c[a]) / (b - a)
    n1 = 2 * N // 3
    tr, va, t = v[:n1], v[n1:], i - N + 1.
    e0 = np.mean(va * va)
    if e0 <= 1e-14 or np.mean(tr * tr) <= 1e-14:
        return None
    nf = 4 << int(math.ceil(math.log2(n1)))
    w = np.hanning(n1)
    k0, k1 = int(nf * 1.2 / L) + 1, int(nf / 2.05)
    om, r, best, hist = np.zeros(0), tr, (e0, None), 0
    for K in range(1, 11):
        F = np.abs(np.fft.rfft(r * w, nf))[k0:k1]
        k = int(F.argmax())
        if K == 1 and 2 * (F[k] / w.sum()) ** 2 < .1 * np.mean(tr * tr):
            return None
        om = np.append(om, 2 * np.pi * (k + k0) / nf)
        om, ab, f = sinus(tr, t[:n1], om, 1)
        r = tr - f
        th = t[n1:, None] * om
        g = np.cos(th) @ ab[:K] + np.sin(th) @ ab[K:]
        e = np.mean((va - g) ** 2)
        if e < best[0]:
            best, hist = (e, om, (g @ va) / max(g @ g, 1e-300)), 0
        else:
            hist += 1
            if hist >= 3 or (K >= 3 and best[0] > .97 * e0):
                break
    if best[0] > .85 * e0:
        return None
    k = min(1., max(.5, best[2]))
    om, ab, f = sinus(v, t, best[1], 2)
    return N, k * f, om, k * ab


def memory(x, ws, Hm):
    """fit block-mean differences with decays + random walk; best cumulative weights of the tail means"""
    n = len(x)
    c = cat([[0.], np.cumsum(x)])
    Ls = 2 ** np.arange(int(math.log2(n / 5)) + 1)
    V = np.array([np.mean((c[2 * L:] - 2 * c[L:-L] + c[:-2 * L]) ** 2) / L ** 2 for L in Ls])
    if V.min() <= 1e-16:
        return None
    ta = 2. * 3. ** np.arange(9)
    rho = np.exp(-1 / ta[ta < n / 2])

    def G(k):
        k = np.asarray(k, float)[..., None]
        return cat([k, k * (1 + rho) / (1 - rho) - 2 * rho * (1 - rho ** k) / (1 - rho) ** 2,
                               -(k ** 3 - k) / 6], -1)
    A = (4 * G(Ls) - G(2 * Ls)) / (Ls[:, None] ** 2.)
    u = np.sqrt(n / Ls)
    sc = A.max(0)
    th = nnls(A / sc * (u / V)[:, None], u)[0] / sc
    w = mn(np.array(ws, float), n)
    a, b = mn(w[:, None], w), mx(w[:, None], w)
    K = len(w)
    S = np.zeros((K + 1, K + 1))
    S[:K, :K] = ((G(a) + G(b) - G(b - a)) / 2) @ th / (a * b)
    q = np.abs(S).max()
    S[:K, :K] = S[:K, :K] / q + 1e-6 * np.eye(K)
    S[K, :K] = S[:K, K] = 1
    h = np.arange(1, Hm + 1.)
    r = np.ones((K + 1, Hm))
    dec = (1 - rho ** w[:, None]) / (w[:, None] * (1 - rho))
    r[:K] = ((dec * th[1:-1]) @ rho[:, None] ** h - th[-1] * (h + (w[:, None] - 1) / 2) / 2) / q
    return np.cumsum(np.linalg.solve(S, r)[:K], 0)[:-1].T


def likedays(z, p):
    """next 7 day shapes from the days that resemble each target day"""
    D = min(len(z) // p, 84)
    X = z[len(z) - D * p:].reshape(D, p)
    X = (X - X.mean(1)[:, None]).astype('f')
    b = p // 24 if p % 24 == 0 else 1
    lag = np.r_[1:15, 21, 28]
    W = min(D // 7 - 1, 8)
    rows = np.arange(D - 7 * W, D)
    j = rows[:, None] - lag
    ok = j >= 0
    E = np.abs(X[rows][:, None] - X[mx(j, 0)]).reshape(-1, 16, p // b, b).mean(3) * ok[..., None]
    cnt = ok.reshape(W, 7, 16).sum(0)[..., None]
    tot = E.reshape(W, 7, 16, -1).sum(0)
    al = tot.sum(0) / mx(cnt.sum(0), 1)
    cost = smooth((tot + 3 * al) / (cnt + 3), max(3, int(p / b / 8) | 1))
    j = D + np.arange(7)[:, None] - lag
    ok = (j < D) & (j >= 0) & (cnt.sum(0)[:, 0] > 0)
    cost = np.where(ok[..., None], cost, np.inf)
    w = ((cost.min(1, keepdims=True) + 1e-9) / (cost + 1e-9)) ** 2
    w *= w
    w = np.repeat(w / w.sum(1, keepdims=True), b, 2)
    v = X[np.clip(j, 0, D - 1)]
    o = np.argsort(v, 1)
    v, w = np.take_along_axis(v, o, 1), np.take_along_axis(w, o, 1)
    c = np.cumsum(w, 1)
    w = mx(mn(c, .75) - mx(c - w, .25), 0)
    return (v * w).sum(1) / w.sum(1)


def smoothing(y, H, p):
    """87 damped-trend smoothers on seasonally adjusted data, weighted by past error"""
    y = y[-250:]
    n = len(y)
    s = np.zeros(n)
    fut = np.zeros(H)
    ratio = y.min() > 0
    v = np.log(y) if ratio else y
    if p > 1 and n >= 2 * p:
        C = n // p
        R = v[n - C * p:].reshape(C, p)
        mu = np.median(R, 1)
        R = R - mu[:, None] - np.gradient(mu)[:, None] / p * (np.arange(p) - (p - 1) / 2)
        t = np.median(R, 0)
        t = t - t.mean()
        k = max(0., 1 - 2 * np.mean((R - t) ** 2) / max(C - 1, 1) / max(np.mean(t * t), 1e-300))
        s = k * t[np.arange(-n, 0) % p]
        fut = k * t[np.arange(H) % p]
    x = y / np.exp(s) if ratio else y - s
    g = [(a, 0., 0.) for a in (.05, .1, .2, .35, .5, .75, 1.)]
    g += [(a, b, f) for a in (.1, .2, .4, .7, 1.) for b in (0., .05, .15, .4) for f in (.8, .9, .97, 1.)]
    al, be, ph = np.array(g).T
    k = min(n - 1, max(4, n // 4))
    l = np.full(len(al), x[:3].mean())
    b = np.where(ph > 0, (x[k] - x[0]) / k, 0.)
    b[(be == 0) & (ph == 1)] = (x[-1] - x[0]) / (n - 1)
    Ls, Bs = np.empty((n, len(al))), np.empty((n, len(al)))
    for i in range(n):
        f = l + ph * b
        nl = f + al * (x[i] - f)
        b = ph * b + be * (nl - f)
        l = nl
        Ls[i], Bs[i] = l, b
    cp = np.cumsum(ph ** np.arange(1, H + 1)[:, None], 0)
    t0 = max(2, n // 4)
    E = 0
    hs = np.unique(np.round(np.geomspace(1, max(1, min(H, (n - t0) // 2)), 6)).astype(int))
    for h in hs:
        E = E + np.abs(x[t0 + h:, None] - Ls[t0:n - h] - Bs[t0:n - h] * cp[h - 1]).mean(0)
    w = ((E.min() + 1e-12) / (E + 1e-12)) ** 8
    f = (Ls[-1] + Bs[-1] * cp) @ (w / w.sum())
    return f * np.exp(fut) if ratio else f + fut


def simple(y, H):
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return np.zeros((9, H))
    s = np.abs(np.diff(y)).mean() if len(y) > 1 else .1 * abs(y[-1])
    q = y[-1] + ZQ[:, None] * s * np.sqrt(np.arange(1, H + 1.))
    return mx(q, 0) if y.min() >= 0 else q


def core(y, H, m, freq):
    n = len(y)
    mask = ~np.isnan(y)
    yo = y[mask]
    lo, hi = yo.min(), yo.max()
    pos = lo >= 0
    P = [a for a in calendar(freq, m) if n >= 2 * a]
    p = int(m) if m > 1 and n >= 2 * m else (int(round(P[len(P) > 1 and abs(P[1] - 24 * P[0]) < .5])) if P else 1)
    P2 = 7 * p if any(abs(a - 7 * p) < .5 for a in P) and p >= 4 else 0
    # scale
    cs = 0.
    if pos:
        a, b = np.quantile(yo, [.1, .98])
        if b > 1.5 * a:
            cs = np.median(yo[yo > 0]) * (1 + (50 / n) ** 4)
    yf = y if mask.all() else fill(y, p)
    zr = np.arcsinh(yf / cs) if cs else yf
    z = tame(zr, p, P2)
    # calendar templates
    x = z.copy()
    ii = np.arange(-n, 0)
    fh = np.arange(H)
    Sl, Sw, rel, ce = np.zeros(n), np.zeros(n), 0., 60.
    fs, fl, wk = np.zeros(H), np.zeros(H), np.zeros(7 * p)
    for a in P:
        t, k, ne = template(x, a, max(10., 3 * p / a))
        if k <= 0:
            continue
        s = t[phase(ii, a, len(t))]
        x -= s
        f = t[phase(fh, a, len(t))]
        ce = min(ce, ne)
        if a > 1.02 * p:
            Sl += s
            fl += f
        else:
            fs += f
        if a <= 7.01 * p:
            wk += t[phase(np.arange(7 * p), a, len(t))]
            rel = max(rel, k)
            Sw += s
    o = oscillate(x)
    if o:
        N, s, om, ab = o
        n = N
        x, z, zr, mask, Sl = x[-N:] - s, z[-N:], zr[-N:], mask[-N:], Sl[-N:] + s
        th = (fh + 1.)[:, None] * om
        fl += np.cos(th) @ ab[:len(om)] + np.sin(th) @ ab[len(om):]
    xt = x + zr - z  # raw targets, cleaned features
    # drifting? one-step noise?
    df = lambda l: np.abs(x[l:] - x[:-l]).mean() + 1e-12
    l = min(max(H, 2), max(2, n // 5))
    l1 = max(1, l // 2)
    if l1 >= p:
        l1 -= l1 % p
    g = ramp(.5 * math.log2(df(4 * l1) / df(l1)) if 4 * l1 < n - 1 else .5, .12, .42)
    a = n * n / (n * n + 1e4)
    g = a * g + 1 - a
    r2 = min(1., (df(1) / df(max(1, min(16, n // 3)))) ** 2)
    # long-window levels: episodes pulled in
    B = p if p >= 4 else 7
    xr = x
    if n >= 4 * B:
        C = n // B
        mb = np.median(x[n - C * B:].reshape(C, B), 1)
        rob = lambda d: max(1.4826 * np.median(np.abs(d)), .6 * np.abs(d).mean())
        m0, f = np.median(mb), 1 + 9 * g * g
        s = 1.5 * f * rob(mb - m0)
        kk = mx((np.arange(n) - (n - C * B)) // B, 0)
        d = x - mb[kk]
        s2 = f * rob(d)
        xr = np.clip(mb, m0 - s, m0 + s)[kk] + np.clip(d, -s2, s2)
    CC = np.zeros((2, n + 1))
    CC[0, 1:], CC[1, 1:] = np.cumsum(x), np.cumsum(xr)
    ws = [3 ** i for i in range(9) if 3 ** i < .7 * n] + [n]
    wa = np.array(ws)
    sel = (wa > B).astype(int)

    def tails(t):
        t1 = t[..., None] + 1
        w = mn(wa, t1)
        M = (CC[sel, t1] - CC[sel, t1 - w]) / w
        return M[..., :-1] - M[..., 1:], M[..., -1]
    K = len(ws) - 1
    # prior: a deviation of length w fades over 2.5 w
    Hm = int(1.25 * H) + 2
    h_ = np.arange(1, Hm + 1.)[:, None]
    wl = wa[:-1]
    PR = (1 - r2 / wl) * (g + (1 - g) * np.exp(-h_ / (2.5 * wl)) / (1 + 3 * wl / n))
    far = None
    long = ramp(n, 200, 400)
    if long > 0:
        far = memory(x, ws, Hm)
        if far is not None:
            PR = PR + .5 * long * (far - PR)
    # backtest at a few anchor distances
    hs = np.unique(np.round(np.geomspace(1, H, min(H, 8))).astype(int))
    S, N = len(hs), 256
    t0 = max(2, n // 4)
    hb = max(1, n - 1 - t0 - max(3, n // 12))
    ob = np.flatnonzero(mask)
    u = (np.arange(N) * .618034) % 1 * 2 - 1
    hh = np.clip(np.round(mn(hs, hb)[:, None] * 1.25 ** u), 1, hb).astype(int)
    top = len(ob) - 1
    st = mn(np.searchsorted(ob, t0 + hh), top)
    tg = ob[top - ((top - st + 1) * ((np.arange(N) + .5) / N) ** 1.5).astype(int)]
    t = mx(tg - hh, 0)
    D, M0 = tails(t)
    e0 = xt[tg] - M0 - np.einsum('snk,snk->sn', PR[hh - 1], D)
    Dn, Mn = tails(np.array([n - 1]))
    Dn = Dn[0]
    F, Fn = [D], []
    pb = P2 if P2 and n >= 3 * P2 else 2 * p
    if p > 1:
        for a in (p, pb) if n >= 2 * pb else (p,):
            i = tg - a * -(-hh // a)
            w = mn(a, t + 1)
            F.append(np.where(i >= 0, x[mx(i, 0)] - (CC[0, t + 1] - CC[0, t + 1 - w]) / w, 0)[..., None])
            Fn.append((x[n - a:] - x[n - a:].mean())[fh % a])
    nl, e = len(Fn), e0
    sg = np.abs(e0).mean(1) * 1.2533 + 1e-9
    hc = mn(hs, hb)
    F.append((g * sg[:, None] * hh / hc[:, None])[..., None])
    F = cat(F, 2)
    ne = mn(N, mx(1., (n - t0 - hc) / hc))
    pen = np.empty((S, K + nl + 1))
    pen[:, :K] = mx(1, wl / hc[:, None]) / .25 ** 2
    pen[:, K:-1] = 1 / .3 ** 2
    pen[:, -1] = 1 / .5 ** 2
    I = np.eye(K + nl + 1)
    for _ in range(3):
        a = np.abs(e)
        s = a.mean(1, keepdims=True) + 1e-9
        W = 1 / mx(a, .25 * s)
        W *= (ne / N / (1.2533 * s[:, 0]) ** 2 / W.mean(1))[:, None]
        FW = np.swapaxes(F * W[..., None], 1, 2)
        co = np.linalg.solve(FW @ F + pen[:, None] * I, FW @ e0[..., None])
        e = e0 - (F @ co)[..., 0]
    co = co[..., 0]
    # spread follows the phase
    v = np.ones(p)
    C = min(n // p, 40)
    if p > 1 and C >= 4:
        R = xt[n - C * p:].reshape(C, p)
        v = smooth(np.abs(R - np.median(R, 0)).mean(0), 3 if p >= 8 else 1)
        v = mx((C * v / max(v.mean(), 1e-12) + 4) / (C + 4), .05)
    vt = v[(tg - n) % p]
    es = e / vt
    eq = quant(es.T)
    Lm = pinball(e - eq[:, :, None] * vt, (0, 2))
    md = eq[4]
    b = 5 / (5 + ne)
    eq = (1 - b) * (eq - md) + b * ZQ[:, None] * np.abs(es).mean(1) * 1.2533
    eq *= (1 + .5 / ce) * np.sqrt(1 + 1.5 / ne) * (hs / hc) ** (.5 * g)
    eq += md * ne / (ne + 8)
    r = np.sqrt(fh + 1.)
    at = lambda A: np.array([np.interp(r, np.sqrt(hs), a) for a in A])
    c = at(co.T)
    lev = Mn[0] + (PR[:H] + c[:K].T) @ Dn + np.interp(fh + 1., hs, co[:, -1] * g * sg * hs / hc)
    if far is not None:
        u = long * (fh + 1.) / (fh + 1 + n / 4)
        lev += u * (Mn[0] + far[:H] @ Dn - lev)
    shp = sum((c[K + i] * Fn[i] for i in range(nl)), np.zeros(H))
    if P2 and n >= 14 * p and rel > 0:
        k = .5 * rel * ramp(n / p, 10, 20)
        a = wk.reshape(7, p)
        a = likedays(x + Sw[-n:], p) - (a - a.mean(1)[:, None])
        shp = (1 - k) * shp + k * a.ravel()[fh % (7 * p)]
    fp = fh % p
    q = fs + fl + lev + shp + at(eq) * v[fp]
    # what really happened at this phase
    R = min(n // p, max(28, 100 // p))
    if R >= 5:
        U = (zr - Sl)[n - R * p:].reshape(R, p)
        nb = lambda A: cat([A, np.roll(A, 1, 1), np.roll(A, -1, 1)]) if p >= 12 else A
        R1 = R // 2
        Le = pinball(U[R1:] - quant(nb(U[:R1]))[:, None], None)
        w = np.clip(.4 + 2 * ((Lm + 1e-9) / (Le + 1e-9) - 1), 0, .8) * ramp(R, 3, 10)
        w = np.interp(r, np.sqrt(hs), w)
        q += w * (quant(nb(U))[:, fp] + fl - q)
    q = np.sort(q, 0)
    if cs:
        q = np.sinh(np.clip(q, -30, 30)) * cs
    # short histories lean on a classical smoother
    n0 = len(y)
    if n0 < 250:
        w = (.4 + .3 * ramp(-n0, -40, -10)) * (1 - ramp(n0, 150, 250))
        q = q + w * (smoothing(np.sinh(z) * cs if cs else z, H, p) - q[4])
    # support seen in the history
    if pos and (yo == 0).mean() > .02 and R >= 5:
        Z = zr[n - R * p:].reshape(R, p) == 0
        zf = mn(Z.mean(0), Z[-max(7, 25 // p):].mean(0))[fp]
        q = q * np.clip(1 - (zf - Q[:, None] - 1e-9) / .1, 0, 1)
    rg = (hi - lo) * (.5 + min(H / n0, 3.))
    a, b = lo - rg, hi + rg
    for s, w in ((1, hi), (-1, lo)):
        i = np.flatnonzero(yo == w)
        if len(i) >= max(5, .01 * len(yo)) and i[0] < .5 * len(yo) < i[-1]:
            a, b = (a, hi) if s > 0 else (lo, b)
    return np.clip(q, max(a, 0) if pos else a, b if hi > 0 else min(b, 0))


def predict(y, H, m, freq):
    H = int(H)
    y = np.array(y, dtype=float).ravel()[-8192:]
    y[~np.isfinite(y)] = np.nan
    i = np.flatnonzero(~np.isnan(y))
    if len(i) == 0 or H < 1:
        return np.zeros((9, max(H, 0)))
    gap = min(len(y) - 1 - i[-1], 2000)
    y = y[i[0]:i[-1] + 1]
    yo = y[~np.isnan(y)]
    big = np.abs(yo).max()
    if yo.min() == yo.max() or big < 1e-290:
        return np.full((9, H), yo[-1])
    whole = big < 1e12 and np.all(yo == np.round(yo))
    u = y / big
    a = np.abs(u[np.isfinite(u) & (u != 0)])
    ty = np.median(a)
    u /= ty
    m = int(m) if m and np.isfinite(m) and m > 1 else 1
    try:
        q = core(u, H + gap, m, freq) if len(yo) >= 8 else simple(u, H + gap)
        if not np.isfinite(q).all():
            raise ValueError
    except Exception:
        q = simple(u[-max(4 * m, 50):] if np.isfinite(u[-1]) else u, H + gap)
    q = np.sort(q[:, gap:], 0) * ty
    q = np.clip(q, -1e3, 1e3) * big if big < 1e300 else np.clip(q, -1, 1) * big
    return np.round(q) + 0. if whole else q
