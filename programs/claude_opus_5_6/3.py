"""Shape + memory ladder: remove a recurring shape, then learn, from backtests on this very
history, how much of the deviation at each time scale survives h steps; read the quantiles off
the same backtest errors."""
import numpy as np

QS = np.arange(1, 10) / 10
# mean of the normal and Laplace quantiles, both rescaled to mean absolute value 1
SHAPE = np.array([-1.607, -.985, -.584, -.27, 0, .27, .584, .985, 1.607])
K = 7                                   # cycles averaged in a recurring shape
DEC = .8 ** np.arange(K)                # their weights, newest first
CS = np.array([.3, 1, 4, 16, 64, 1e9])  # memory length candidates, in units of the window
UNIT = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600, 'D': 86400, 'B': 86400, 'W': 604800}


def periods(freq, m, n):
    """main period p, second period q (0 if none), whether q is the calendar year, trend prior"""
    f = str(freq).split('-')[0]
    a = f.lstrip('0123456789')
    k = int(f[:len(f) - len(a)] or 1)
    u = 'T' if a == 'min' else a.upper()
    m = max(int(m or 1), 1)
    sec = UNIT.get(u, 0) * k
    q, year, tr = [], False, 0.
    if not sec:
        tr = .4 if u.startswith('M') else .6
        p = m if m > 1 else 12 // k if u.startswith('M') else 4 if u.startswith('Q') else 1
    elif sec < 86400:
        d = 86400 // sec
        p = m if m > 1 else d
        q = [x for x in (d, 7 * d) if x > p and x % p == 0]
        if p == d:
            q = [7 * d]
    elif u == 'W':
        p, tr = (m if m > 1 else 52 // k), .15
    else:
        w, y = (5, 261) if u == 'B' else (7, 365)
        p = m if m > 1 else (w if k == 1 else 1)
        q, year = [y // k], True
    if p < 2 or n < p + 3:
        p = 1
    q = [x for x in q if n >= 2.2 * x and x > p]
    return p, (q[0] if q else 0), year, tr


class Season:
    """Causal recurring shape of period P, shrunk by its own out-of-sample regression slope."""

    def __init__(self, y, P, s):
        n = len(y)
        self.P, self.half = P, s // 2
        C = np.concatenate([[0], np.cumsum(y)])
        tm = np.empty(n)
        tm[P - 1:] = (C[P:] - C[:-P]) / P
        tm[:P - 1] = tm[P - 1]
        x = y - tm
        if s > 1:
            z = np.concatenate([[0], np.cumsum(x)])
            i = np.arange(n)
            a, b = np.maximum(i - s // 2, 0), np.minimum(i + s // 2 + 1, n)
            self.x = (z[b] - z[a]) / (b - a)
        else:
            self.x = x
        num, den = np.zeros(n), np.zeros((n - 1) // P + 1)
        for j in range(K):
            L = P * (j + 1)
            if L >= n:
                break
            num[L:] += DEC[j] * self.x[:-L]
            den[j + 1:] += DEC[j]
        den[0] = 1
        sh = num / np.repeat(den, P)[:n]
        sh[:P] = self.x[:P]
        u, v = x[P:], sh[P:]
        u, v = u - u.mean(), v - v.mean()
        N, vv = (n - P) / P, v @ v
        r = (u @ v) / vv if vv > 1e-12 * n else 0.
        self.rho = min(max((N * r + .5) / (N + 1), 0.), 1.)
        self.e = y - self.rho * sh

    def at(self, t, h):
        v = t + h - 1 - self.P * ((h + self.P - 1) // self.P)
        v = v[..., None] - self.P * np.arange(K)
        w = DEC * (v >= 0)
        if self.half:                   # the smoothed shape must not look past t
            v = np.minimum(v, np.maximum(t - 1 - self.half, 0)[..., None])
        v = np.maximum(v, 0)
        return self.rho * (self.x[v] * w).sum(-1) / np.maximum(w.sum(-1), 1e-9)


class System:
    """season(s) + ladder of trailing means"""

    def __init__(self, y, parts, p, q, H, tr, seen):
        n = len(y)
        self.S, e = [], y
        for i in range(len(parts)):
            key = tuple(parts[:i + 1])
            if key not in seen:
                seen[key] = Season(e, *parts[i])
            self.S.append(seen[key])
            e = seen[key].e
        self.e, self.p, self.tr = e, p, tr
        self.C = np.concatenate([[0], np.cumsum(e)])
        W = [1]
        while W[-1] * 4 <= n // 2:
            W.append(W[-1] * 4)
        for P in (p, q):
            if 1 < P <= n // 2 and P not in W:
                i = int(np.argmin(np.abs(np.log(np.array(W) / P))))
                if i:
                    W[i] = P
                else:
                    W.append(P)
        self.W = np.array(sorted(set(W)))
        self.tw = max(1, min(max(p, H // 2, 4), n // 3))
        self.F = len(self.W) + (p > 1) + 1

    def mean(self, t, w):
        w = np.maximum(np.minimum(w, t), 1)
        return (self.C[t] - self.C[t - w]) / w

    def feats(self, t, h):
        """offset (season + long mean) and features; t and h broadcast together"""
        off = sum((s.at(t, h) for s in self.S), np.zeros(np.broadcast(t, h).shape))
        lv = [self.mean(t, w) for w in self.W] + [self.mean(t, 10 ** 9)]
        X = np.empty(off.shape + (self.F,))
        for k in range(len(self.W)):
            X[..., k] = lv[k] - lv[k + 1]
        if self.p > 1:
            v = t + h - 1 - self.p * ((h + self.p - 1) // self.p)
            X[..., -2] = np.where(v >= 0, self.e[np.maximum(v, 0)] - self.mean(t, self.p), 0)
        w = np.maximum(np.minimum(self.tw, t // 2), 1)
        X[..., -1] = (self.mean(t, w) - self.mean(np.maximum(t - w, 1), w)) / w * h
        return off + lv[-1], X

    def prior(self, h):
        """(candidate, horizon, feature)"""
        A = np.zeros((len(CS), len(h), self.F))
        A[:, :, :len(self.W)] = 1 / (1 + h[None, :, None] / (CS[:, None, None] * self.W))
        if self.p > 1:
            A[:, :, -2] = .15
        A[:, :, -1] = self.tr
        return A


def hats(h, anc):
    """linear interpolation weights in log h: (len(h), len(anc))"""
    if len(anc) == 1:
        return np.ones((len(h), 1))
    lh, la, I = np.log(h), np.log(anc), np.eye(len(anc))
    return np.stack([np.interp(lh, la, c) for c in I], 1)


def soft(loss, ne):
    """loss (members, anchors) -> weights; half own anchor, half all anchors"""
    r = loss / np.maximum(loss.min(0), 1e-12)
    r = np.minimum(r, 50)
    r = .5 * r + .5 * (r * ne).sum(1, keepdims=True) / ne.sum()
    w = np.exp(-4 * np.sqrt(ne) * (r - r.min(0)))
    return w / w.sum(0)


def core(y, ok, H, p, q, year, tr, inv, raw):
    n = len(y)
    s = (max(1, p // 96) | 1) if p != 52 else 3
    sysd = [[(p, s)]] if p > 1 else [[]]
    if q:
        sysd.append(sysd[0] + [(q, 15)] if year else [(q, s)] + sysd[0])
    # backtest grid
    lo = max(3, min(max(p, q) + 1, n // 2), n - max(10 * H, 1500))
    span = n - lo
    if span <= 64:
        T = np.arange(lo, n)
    else:
        i = np.arange(64)
        T = lo + ((i + (i * .618034) % 1) * span / 64).astype(int)
        T = np.minimum(T, n - 1)
    if H <= 20:
        hs = np.arange(1, H + 1)
    else:
        hs = np.unique(np.round(np.concatenate(
            [np.geomspace(1, H, 11), np.linspace(1, H, 10)])).astype(int))
    J = min(7, H, 1 + int(np.ceil(np.log2(H))))
    anc = np.unique(np.round(np.geomspace(1, H, J)))
    J = len(anc)
    B, hf = hats(hs, anc), np.arange(1, H + 1)
    BF = hats(hf, anc)
    t, h = T[:, None], hs[None, :]
    u = t + h - 1
    good = (u < n) & ok[np.minimum(u, n - 1)]
    u = np.minimum(u, n - 1)
    om = good * .5 ** ((n - t) / (.5 * span + H))
    cnt = B.T @ good.sum(0)
    ne = np.maximum(np.minimum(cnt, np.maximum(span - anc, 0) / np.sqrt(anc)), .5)
    tot = B.T @ om.sum(0)
    has = tot > 1e-9
    nrm = np.where(has, tot, 1.)
    yt, rt = y[u], raw[u]

    def pin(Q):                         # Q (9, origins, horizons) in model space
        d = rt - inv(Q[::2])            # five levels are enough to rank members
        l = (QS[::2, None, None] * d - np.minimum(d, 0)).sum(0)
        return (B.T @ (l * om).sum(0)) / nrm

    losses, outs, seen = [], [], {}
    n1 = np.array([n])
    for parts in sysd:
        S = System(y, parts, p, q, H, tr, seen)
        off, X = S.feats(t, h)
        z = yt - off
        A0 = S.prior(hs.astype(float))
        P0 = np.matmul(X.transpose(1, 0, 2), A0.transpose(1, 2, 0)).transpose(2, 1, 0)
        L = (np.abs(z - P0) * om).sum(1) @ B / nrm
        cw = soft(np.where(has, L, 1.) + 1e-9, np.where(has, ne, 1e-6))
        cwm = (cw * has).sum(1) / max(has.sum(), 1) if has.any() else np.ones(len(CS)) / len(CS)
        cw = np.where(has, cw, cwm[:, None])
        a0 = np.einsum('cj,cjf->jf', cw, S.prior(anc))
        a = a0
        Xh = X.transpose(1, 0, 2).copy()
        res = lambda a: z - np.matmul(Xh, (B @ a)[:, :, None])[:, :, 0].T
        up = np.where(np.arange(S.F) < len(S.W), 1.1, 1.)
        dn, dg = np.full(S.F, -.1), np.arange(S.F)
        for _ in range(2):
            r = res(a)
            mr = (np.abs(r) * om).sum() / max(om.sum(), 1e-9) + 1e-12
            w = om * mr / np.maximum(np.abs(r), .1 * mr)
            Xw = (Xh * w.T[:, :, None]).transpose(0, 2, 1)
            G = np.matmul(Xw, Xh)
            c = np.matmul(Xw, z.T[:, :, None])[:, :, 0]
            G = (B.T @ G.reshape(len(hs), -1)).reshape(J, S.F, S.F) / nrm[:, None, None]
            c = B.T @ c / nrm[:, None]
            d = G[:, dg, dg]
            lam = 8 / ne[:, None] * (d + 1e-3 * d.max(1, keepdims=True)) + 1e-12
            G[:, dg, dg] += lam
            a = np.linalg.solve(G, (c + lam * a0)[..., None])[..., 0]
            a = np.minimum(np.maximum(a, dn), up)
        r = res(a)
        # spread by phase of the main cycle
        v = np.ones(n + H)
        if p > 1:
            i = np.arange(p, n)
            dev = np.abs(S.e[i] - S.mean(i, p)) * ok[i]
            num = np.bincount(i % p, dev, p)
            den = np.bincount(i % p, ok[i].astype(float), p)
            if s > 1:
                ker = np.ones(s)
                f = lambda b: np.convolve(np.concatenate([b[-(s // 2):], b, b[:s // 2]]), ker, 'valid')
                num, den = f(num), f(den)
            av = num.sum() / max(den.sum(), 1e-9)
            if av > 0:
                v = ((num / av + 5) / (den + 5))[np.arange(n + H) % p]
                v = np.clip(v, .05, 5)
        rs = (r / v[u]).ravel()
        o = np.argsort(rs)
        rs = rs[o]
        Q = np.zeros((9, J))
        sc = np.zeros(J)
        for j in range(J):
            if has[j]:
                w = (om * B[:, j]).ravel()[o]
                cu = np.cumsum(w)
                Q[:, j] = np.interp(QS * cu[-1], cu - .5 * w, rs)
                sc[j] = max((np.abs(rs) * w).sum() / cu[-1], .9 * sc[j - 1] if j else 0)
                Q[:, j] = (ne[j] * Q[:, j] + 8 * sc[j] * SHAPE) / (ne[j] + 8)
                Q[:, j] = Q[4, j] + (Q[:, j] - Q[4, j]) * min(1 + 1.5 / ne[j], 1.5)
            elif j:
                g = (anc[j] / anc[j - 1]) ** .5
                sc[j], Q[:, j] = sc[j - 1] * g, Q[:, j - 1] * g
        losses.append(pin((yt - r)[None] + v[u] * (Q @ B.T)[:, None, :]))
        off, X = S.feats(n1, hf)
        outs.append(off + (X * (BF @ a)).sum(-1) + v[n:] * (Q @ BF.T))
    # climatology: plain quantiles of a recent and of a long window
    for W, c in ((64, 64), (2048, 256)):
        tt = np.append(T, n)
        st = np.maximum(tt - W, 0)
        ix = st[:, None] + ((np.arange(c) + .5) / c * (tt - st)[:, None]).astype(int)
        V = np.sort(y[ix], 1)
        pos = QS * (c - 1)
        k = pos.astype(int)
        V = V[:, k] + (pos - k) * (V[:, k + 1] - V[:, k])
        losses.append(pin(np.broadcast_to(V[:-1].T[:, :, None], (9, len(T), len(hs)))))
        outs.append(np.repeat(V[-1][:, None], H, 1))
    if not has.any():
        return outs[0]
    L = np.array(losses)
    w = soft(np.where(has, L, 1.) + 1e-9 * (L[:, has].max() + 1e-30), np.where(has, ne, 1e-6))
    last = np.maximum.accumulate(np.where(has, np.arange(J), 0))
    w = w[:, last] @ BF.T
    return np.einsum('kh,kqh->qh', w, np.array(outs))


def predict(y, H, m, freq):
    H = int(H)
    y = np.asarray(y, float).ravel()[-8192:].copy()
    y[~np.isfinite(y)] = np.nan
    ok = ~np.isnan(y)
    if not ok.any():
        return np.zeros((9, H))
    f = int(np.argmax(ok))
    y, ok = y[f:], ok[f:]
    n, obs = len(y), y[ok]
    lo, hi = obs.min(), obs.max()
    unit = max(abs(lo), abs(hi))
    if lo == hi or unit < 1e-280:
        return np.full((9, H), obs[-1])
    p, q, year, tr = periods(freq, m, n)
    # fill gaps: previous cycle if seen, else straight line
    if not ok.all():
        bad = np.flatnonzero(~ok)
        line = np.interp(bad, np.flatnonzero(ok), obs)
        src = bad - p
        use = (src >= 0) & ok[np.maximum(src, 0)] & (p > 1)
        y[bad] = np.where(use, y[np.maximum(src, 0)], line)
    if len(obs) < 6 or n < 8:
        d = np.abs(np.diff(obs / unit)).mean() * unit
        out = obs[-1] + d * SHAPE[:, None] * np.sqrt(np.arange(1, H + 1))
        return np.maximum(out, 0) if lo >= 0 else out
    y, obs = y / unit, obs / unit
    if lo >= 0:                         # between linear and log
        mu = max(.5 * np.median(obs[obs > 0]), 1e-9)
        fw, inv = (lambda a: np.log1p(a / mu)), (lambda a: mu * np.expm1(np.clip(a, 0, 60)))
    else:                               # signed: linear, only absurd spikes are cut
        md = np.median(obs)
        sd = np.abs(obs - md).mean()
        fw, inv = (lambda a: np.clip((a - md) / sd, -30, 30)), (lambda a: md + sd * a)
    g = fw(y)
    G0, G1 = g.min(), g.max()
    if G1 - G0 < 1e-13:
        return np.full((9, H), obs[-1] * unit)
    out = core(g, ok, H, p, q, year, tr, inv, y)
    R = G1 - G0
    out = np.nan_to_num(out, nan=float(np.median(g)))
    out = inv(np.clip(out, G0 - R, G1 + R)) * unit
    obs = obs * unit
    many = max(5, .02 * len(obs))       # a value hit this often at the edge is a hard bound
    if (obs <= lo).sum() >= many:
        out = np.maximum(out, lo)
    if (obs >= hi).sum() >= many:
        out = np.minimum(out, hi)
    if unit < 1e6 and np.all(np.abs(obs - np.round(obs)) < 1e-8):   # counts
        out = np.round(out)
    if lo >= 0:
        out = np.maximum(out, 0)
    return np.sort(np.clip(out, -1.7e308, 1.7e308), 0)
