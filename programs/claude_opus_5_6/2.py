"""Phase-aligned memories, re-weighted per horizon band by shrunken least absolute deviations.

Each classical forecast is a weight vector over the same few memories of the past. Per horizon band
the vectors are scored on past origins and blended; an L1 fit leaves the blend only as far as the
number of independent past windows justifies. Quantiles come from the errors really made.
"""
import math
import numpy as np
from scipy.signal import lfilter

QS = np.arange(1, 10) / 10.0
# mean of the Gaussian and Laplace quantiles, in units of the mean absolute error
SHAPE = np.array([-1.61, -.985, -.584, -.27, 0, .27, .584, .985, 1.61])


def periods(m, freq, n):
    """main period, longer period, yearly period (0 = none), low-frequency flag"""
    f = str(freq).lstrip()
    u = f.lstrip('0123456789')
    k = int(f[:len(f) - len(u)] or 1) or 1
    u = u.lstrip()
    u = u[:next((i for i, c in enumerate(u) if not (c.isascii() and c.isalpha())), len(u))]
    m = max(int(m or 1), 1)
    U = u.upper()
    sec = {'S': 1, 'SEC': 1, 'T': 60, 'MIN': 60, 'H': 3600}.get(U, 0)
    P2 = Y = 0
    low = False
    if sec:
        day = 86400.0 / (sec * k)
        day = int(round(day)) if day >= 2 else 1
        P = m if m > 1 else day
        P2 = day if P < day else 7 * day
        if P2 <= P or P2 % P or n < P2 + 8:
            P2 = 0
    elif U in ('D', 'B', 'C'):
        w = 7 if U == 'D' else 5
        P = m if m > 1 else (w if k == 1 else 1)
        Y = (364 if U == 'D' else 260) // k
    elif U.startswith('W'):
        P, Y = 1, max(52 // k, 1)
    elif U[:1] == 'M' or U in ('BM', 'BMS'):
        P, low = (m if m > 1 else (12 // k if 12 % k == 0 else 1)), True
    elif U[:1] == 'Q' or U[:2] == 'BQ':
        P, low = (m if m > 1 else (4 if k == 1 else 1)), True
    elif U[:1] in ('A', 'Y') or U[:2] in ('BA', 'BY'):
        P, low = m, True
    else:
        P = m
    if n < P + 3:
        P = 1
        if P2 and n >= P2 + 8:
            P, P2 = P2, 0
    if Y and (n < Y + 10 or Y < 4):
        Y = 0
    return P, P2, Y, low


def fill(y, P):
    z = y.copy()
    bad = np.isnan(z)
    if not bad.any():
        return z
    if 1 < P < len(z):
        i = np.arange(len(z))
        last = np.maximum.accumulate(np.where(bad, -1, i))
        nxt = np.minimum.accumulate(np.where(bad, len(z), i)[::-1])[::-1]
        long_ = np.where(bad & (nxt - last > 4))[0]
        for t in long_:
            if t >= P:
                z[t] = z[t - P]
        bad = np.isnan(z)
    ok = np.where(~bad)[0]
    z[bad] = np.interp(np.where(bad)[0], ok, z[ok])
    return z


def ewm(x, span, start):
    a = 2.0 / (span + 1.0)
    return lfilter([a], [1.0, a - 1.0], x, zi=[(1 - a) * start])[0]


def rmean(x, w):
    """trailing mean over w points (fewer at the start)"""
    n = len(x)
    w = min(w, n)
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, n + 1)
    j = np.maximum(i - w, 0)
    return (c[i] - c[j]) / (i - j)


def cmean(x, r):
    """centred mean, radius r"""
    if r < 1:
        return x
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(n)
    a, b = np.maximum(i - r, 0), np.minimum(i + r + 1, n)
    return (c[b] - c[a]) / (b - a)


def smean(x, P, K, decay):
    """weighted mean of x[t], x[t-P], ..., at most K cycles"""
    num, den = x.copy(), np.ones(len(x))
    w = 1.0
    for k in range(1, K):
        if k * P >= len(x):
            break
        w *= decay
        num[k * P:] += w * x[:-k * P]
        den[k * P:] += w
    return num / den


def wquant(v, w, q):
    i = np.argsort(v)
    v, c = v[i], np.cumsum(w[i])
    return np.interp(q, (c - 0.5 * w[i]) / c[-1], v)


def intermittent(z, H, P):
    """many irregular zeros: weighted empirical distribution of the history"""
    n = len(z)
    vs, lv = np.unique(z, return_inverse=True)
    if len(vs) > 300:
        vs = np.unique(np.quantile(vs, np.linspace(0, 1, 300)))
        lv = np.minimum(np.searchsorted(vs, z), len(vs) - 1)
    N, idx = len(vs), np.arange(n)
    phases = 1 < P <= 31 and n >= 4 * P
    cands = [(hl, ph) for hl in (10., 40., 160., 1e9) for ph in ((0, 1) if phases else (0,))]

    def fc(o, hl, ph, L):
        k = idx[:o + 1]
        p = P if ph else 1
        w = np.bincount((k - o - 1) % p * N + lv[:o + 1], 0.5 ** ((o - k) / hl), p * N).reshape(p, N)
        c = np.cumsum(w + 0.18 * w.sum(0) if ph else w, axis=1)
        i = (c[:, None, :] < QS[:, None] * c[:, -1:, None]).sum(2)
        return vs[np.minimum(i, N - 1)].T[:, np.arange(L) % p]
    L = min(H, max(n // 4, 1), 60)
    os_ = np.unique(np.round(np.linspace(max(n // 2, 1), n - 1 - L, 8)).astype(int)) if n - 1 - L >= max(n // 2, 1) else []
    loss = np.full(len(cands), 1e-9)
    for o in os_:
        tgt = z[o + 1:o + 1 + L]
        for i, (hl, ph) in enumerate(cands):
            e = tgt - fc(o, hl, ph, L)
            loss[i] += np.maximum(QS[:, None] * e, (QS[:, None] - 1) * e).mean()
    w = (loss / loss.min()) ** -8.0
    w /= w.sum()
    return sum(a * fc(n - 1, hl, ph, H) for a, (hl, ph) in zip(w, cands) if a > 0.02)


class Memory:
    """rows(o, h) returns anchor, features and local error scale"""

    def __init__(s, z, P, P2, Y, low):
        n = len(z)
        s.z, s.n, s.P, s.P2, s.Y = z, n, P, P2, Y
        s.Lg = rmean(z, max(100, 10 * P))
        if P > 1:
            s.B = smean(z, P, 6, 0.8)
            d = np.zeros(n)
            d[P:] = z[P:] - s.B[:-P]
            s.lev = rmean(z, P)
            s.now = ewm(z, 3, z[0])
            s.d1, s.d2 = ewm(d, 2, 0.0), ewm(d, max(4, P // 4), 0.0)
            s.d3 = rmean(d, P)
            s.r = P // 96 + 1 if P >= 24 else 0
            s.Bs = cmean(s.B, s.r)
            s.W = P * max(1, min(3, n // (3 * P)))
            s.tr = np.zeros(n)
            if n > s.W + P:
                s.tr[s.W + P - 1:] = (s.lev[s.W + P - 1:] - s.lev[P - 1:-s.W]) / s.W
            ad = np.abs(d)
            s.vl = ad[P:].mean()
            ad[:P] = s.vl
            s.rv = max(1, P // 24)
            s.V = cmean(smean(ad, P, 6, 0.8), s.rv)
            s.vo = ewm(ad, max(20, P), s.vl)
            if P2:
                s.C = smean(z, P2, 4, 0.8)
                e = np.zeros(n)
                e[P2:] = z[P2:] - s.C[:-P2]
                s.e2, s.e3 = ewm(e, max(4, P // 4), 0.0), rmean(e, P)
        else:
            s.sm = [ewm(z, k, z[0]) for k in (3, 8, 25)]
            s.all = rmean(z, n)
            s.W = max(1, min(n // 3, 30))
            s.t1, s.t2 = np.zeros(n), np.zeros(n)
            if n > 4:
                s.t1[4:] = (z[4:] - z[:-4]) / 4
            s.t2[s.W:] = (z[s.W:] - z[:-s.W]) / s.W
            ad = np.abs(np.diff(z, prepend=z[0]))
            s.vl = ad[1:].mean() if n > 1 else 0.0
            ad[0] = s.vl
            s.vo = ewm(ad, 20, s.vl)
        s.vl = max(s.vl, 1e-9)
        if Y:
            s.Yr = 7 if Y > 100 else 1
            s.ys = cmean(z, s.Yr)
        # experts: (prior weight, {column: weight})
        if P > 1:
            E = [(1.0, {5: 1}), (.7, {}), (.5, {0: 1}), (1.0, {3: .4, 4: .6}), (.5, {4: 1}), (.3, {1: 1}),
                 (.2, {2: 1}), (.4, {1: 1, 6: 1}), (.8 if low else .1, {5: 1, 7: 1}), (.5, {5: .5, 6: .3})]
            s.q = 8
            if s.r:
                E += [(1.0, {5: 1, s.q: 1}), (.7, {4: 1, s.q: 1})]
                s.q += 1
            if P2:
                c = s.q
                E += [(1.5, {c: 1, c + 3: .7}), (1.0, {c: 1}), (.4, {c + 1: 1}), (1.0, {c: 1, c + 2: 1})]
                s.q += 4
            if Y:
                E += [(.6, {5: 1, s.q: .7}), (.3, {1: 1, s.q: 1})]
                s.q += 1
        else:
            E = [(1.0, {}), (1.0, {0: 1}), (.8, {1: 1}), (.5, {2: 1}), (.3, {3: 1}), (.2, {4: 1}),
                 (.3 if low else .1, {5: .5}), (1.2 if low else .1, {6: .8}), (.6 if low else .1, {0: 1, 6: .5})]
            s.q = 7
            if Y:
                E += [(.6, {0: 1, 7: .7}), (.3, {2: 1, 7: 1})]
                s.q += 1
        s.pi = np.array([e[0] for e in E])
        s.E = np.zeros((s.q, len(E)))
        for j, (_, dct) in enumerate(E):
            for i, v in dct.items():
                s.E[i, j] = v

    def rows(s, o, h):
        z, P = s.z, s.P
        t = o + h
        F = np.zeros((len(t), s.q))
        heff = h / (1.0 + h / (2.0 * s.W))
        if P > 1:
            i = t - P * ((h + P - 1) // P)
            A = s.B[i]
            F[:, 0] = z[i] - A
            F[:, 1] = s.lev[o] - A
            F[:, 2] = s.now[o] - A
            F[:, 3], F[:, 4], F[:, 5] = s.d1[o], s.d2[o], s.d3[o]
            F[:, 6] = s.Lg[o] - s.lev[o]
            F[:, 7] = s.tr[o] * heff
            c = 8
            if s.r:
                F[:, c] = s.Bs[np.minimum(i, np.maximum(o - s.r, 0))] - A
                c += 1
            if s.P2:
                k = t - s.P2 * ((h + s.P2 - 1) // s.P2)
                ok = k >= 0
                k = np.maximum(k, 0)
                F[:, c] = np.where(ok, s.C[k] - A, 0)
                F[:, c + 1] = np.where(ok, z[k] - A, 0)
                F[:, c + 2] = s.e2[o] * ok
                F[:, c + 3] = s.e3[o] * ok
                c += 4
            sc = .25 * s.vo[o] + .25 * s.vl + .5 * s.V[np.minimum(i, np.maximum(o - s.rv, 0))]
        else:
            A = z[o]
            for c in range(3):
                F[:, c] = s.sm[c][o] - A
            F[:, 3], F[:, 4] = s.Lg[o] - A, s.all[o] - A
            F[:, 5] = s.t1[o] * h / (1.0 + h / 4.0)
            F[:, 6] = s.t2[o] * heff
            c = 7
            sc = .5 * s.vo[o] + .5 * s.vl
        if s.Y:
            b = s.Y * ((h + s.Y - 1) // s.Y)
            a, k = o - b, np.minimum(t - b, o - s.Yr)
            F[:, c] = np.where(a >= 0, s.ys[np.maximum(k, 0)] - s.ys[np.maximum(a, 0)], 0)
        return A, F, sc + 1e-9


def core(z, seen, H, P, P2, Y, low):
    n = len(z)
    M = Memory(z, P, P2, Y, low)
    lo = P if P > 1 else min(3, n - 1)
    for big in (P2, Y):
        if big and n >= 2.5 * big:
            lo = max(lo, big + 8)
    edges, a = [], 1
    while a <= H:
        b = min(max(a, int(a * 1.9)), H)
        edges.append((a, b))
        a = b + 1
    grow = 0.2 if P > 1 else 0.5
    beta0 = M.E @ (M.pi / M.pi.sum())
    ctr, Bt, Qo = [], [], []
    prev, pm, ph = beta0, 1.0, 1.0
    for a, b in edges:
        hc = math.sqrt(a * b)
        guess = pm * (hc / ph) ** grow
        hi = n - 1 - b
        span = hi - lo + 1
        shape, be, mae = SHAPE * guess, prev, guess
        if span >= 2:
            os_ = np.unique(np.round(np.linspace(lo, hi, min(span, 80))).astype(int))
            hs = np.unique(np.round(np.linspace(a, b, min(b - a + 1, 5))).astype(int))
            o, h = np.repeat(os_, len(hs)), np.tile(hs, len(os_))
            ok = seen[o + h]
            o, h = o[ok], h[ok]
            if len(o) >= 2:
                ne = min(max(span / (min(hc, P) if P > 1 else hc), 0.5), len(o))
                A, F, sc = M.rows(o, h)
                r = z[o + h] - A
                w = 0.5 ** ((hi - o) / (0.5 * n))
                w /= w.sum()
                err = w @ np.abs(r[:, None] - F @ M.E) + 1e-12
                p = min(12.0, 2.0 * math.sqrt(ne))
                g = M.pi * (err / err.min()) ** -p
                b0 = M.E @ (g / g.sum())
                r0 = r - F @ b0
                mad = float(w @ np.abs(r0)) + 1e-12
                be, res = b0, r0
                lam = mad / (ne * 0.3 ** 2) * np.eye(M.q)
                for _ in range(3):
                    ww = w / np.maximum(np.abs(res), 0.1 * mad)
                    G = F * ww[:, None]
                    G2 = G.T @ F
                    be = b0 + np.linalg.solve(G2 + lam + 1e-9 * (1 + np.trace(G2)) * np.eye(M.q), G.T @ r0)
                    res = r - F @ be
                u = res / sc
                emp = float(w @ np.abs(u))
                mae = (ne * emp * math.sqrt(1 + min(2.0 / ne, 1.0)) + 2.0 * guess) / (ne + 2.0)
                mae = max(mae, 0.9 * pm) if ctr else mae
                k = ne / (ne + 10.0)
                shape = (1 - k) * SHAPE * mae + k * wquant(u, w, QS) * (mae / max(emp, 1e-12) if emp > 1e-9 else 1.0)
        ctr.append(math.log(hc))
        Bt.append(be)
        Qo.append(shape)
        prev, pm, ph = be, mae, hc
    h = np.arange(1, H + 1)
    A, F, sc = M.rows(np.full(H, n - 1), h)
    lh = np.log(h)
    ctr, Bt, Qo = np.array(ctr), np.array(Bt), np.array(Qo)
    j = np.clip(np.searchsorted(ctr, lh) - 1, 0, max(len(ctr) - 2, 0))
    j1 = np.minimum(j + 1, len(ctr) - 1)
    f = np.where(j1 > j, np.clip((lh - ctr[j]) / np.maximum(ctr[j1] - ctr[j], 1e-9), 0, 1), 0)[:, None]
    be = (1 - f) * Bt[j] + f * Bt[j1]
    qo = (1 - f) * Qo[j] + f * Qo[j1]
    return ((A + (F * be).sum(1))[:, None] + qo * np.reshape(sc, (-1, 1))).T


def want_log(z, P):
    """log only if well above zero and spread grows with level"""
    if z.min() <= 0 or z.min() < 0.02 * np.median(z):
        return False
    b = max(P, 4)
    if b > 400 or len(z) < 4 * b:
        return False
    X = z[len(z) % b:].reshape(-1, b)
    a, v = np.log(X.mean(1)), np.log(X.std(1) + 1e-3 * X.mean(1))
    if np.ptp(a) < 0.3:
        return False
    a = a - a.mean()
    return float(a @ (v - v.mean()) / (a @ a)) > 0.6


def _predict(y, H, m, freq):
    y = np.asarray(y, dtype=float).ravel()[-8192:].copy()
    y[~np.isfinite(y)] = np.nan
    ok = np.where(~np.isnan(y))[0]
    if len(ok) == 0:
        return np.zeros((9, H))
    y = y[ok[0]:]
    big = np.nanmax(np.abs(y))
    if len(ok) == 1 or big == 0 or np.nanmax(y) == np.nanmin(y):
        return np.full((9, H), y[ok[-1] - ok[0]])
    y = y / big
    n = len(y)
    P, P2, Y, low = periods(m, freq, n)
    seen = ~np.isnan(y)
    v = y[seen]
    z = fill(y, P)
    nonneg = v.min() >= 0
    zero = float((v == 0).mean())
    raw = v[-500:] * big
    small_int = np.quantile(np.abs(raw), 0.9) <= 20 and np.all(np.abs(raw - np.round(raw)) < 1e-9)
    agree = float(((z[P:] == 0) & (z[:-P] == 0)).sum() / max((z[P:] == 0).sum(), 1)) if n > P else 0.0
    if nonneg and zero >= 0.3 and agree < zero + 0.6 * (1 - zero):
        q = intermittent(z, H, P)
    else:
        lg = nonneg and want_log(z, P)
        x = np.log(z) if lg else z
        q1, q2 = np.quantile(x, [.01, .99])
        rg = max(q2 - q1, 1e-3 * (x.max() - x.min()))
        x = np.clip(x, q1 - 2 * rg, q2 + 2 * rg)
        c, s = float(np.median(x)), float(np.abs(x - np.median(x)).mean()) + 1e-300
        q = core((x - c) / s, seen, H, P, P2, Y, low) * s + c
        r = x.max() - x.min()
        q = np.clip(q, x.min() - r, x.max() + r)
        if lg:
            q = np.exp(q)
        if P > 3 and nonneg and zero > 0.1 and n >= 3 * P:
            # phases that were zero in every recent cycle (night-time) stay zero
            u = z.copy()
            for k in range(1, min(6, n // P)):
                u[k * P:] = np.maximum(u[k * P:], z[:-k * P])
            u = np.maximum(u, np.maximum(np.r_[u[1:], u[-1]], np.r_[u[0], u[:-1]]))
            h = np.arange(1, H + 1)
            q[:, u[n - 1 + h - P * ((h + P - 1) // P)] == 0] = 0.0
    # a long run of one repeated value tends to go on
    dif = np.where(z != z[-1])[0]
    run = max(n - 1 - (dif[-1] if len(dif) else -1) - P, 0)
    a = run / (run + 2.0 * max(P, 10))
    q = (1 - a) * q + a * z[-1]
    if nonneg:
        q = np.maximum(q, 0)
    elif v.max() <= 0:
        q = np.minimum(q, 0)
    if (v == v.max()).mean() > 0.02:
        q = np.minimum(q, v.max())
    if (v == v.min()).mean() > 0.02:
        q = np.maximum(q, v.min())
    q = q * big
    if small_int:
        q = np.round(q)
    return np.sort(q, axis=0)


def predict(y, H, m, freq):
    H = int(H)
    try:
        with np.errstate(all='ignore'):
            q = _predict(y, H, m, freq)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    v = np.asarray(y, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.zeros((9, H))
    b = np.quantile(v[-50:], QS)
    return np.repeat(b[:, None], H, axis=1)
