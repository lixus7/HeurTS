"""每段预测距离解一道带先验的小回归：在一组季节/水平专家的混合权重附近做收缩的中位数回归，
再用同一批历史起点上的真实误差给分位数。"""
import numpy as np
from scipy.signal import lfilter

Q = np.arange(1, 10) / 10.0
# 正态与拉普拉斯各半的形状，已按 q90-q10=1 归一
SHAPE = np.array([-.5, -.306, -.182, -.084, 0, .084, .182, .306, .5])
NS = 240      # 每个距离结点抽多少个历史起点
NK = 8       # 距离结点数
SUB = 4       # 选分布权重时每隔几个样本取一个


def calendar(m, freq, T):
    """返回要用的周期，由短到长。"""
    s = str(freq).split('-')[0]
    u = s.lstrip('0123456789')
    k = max(int(s[:len(s) - len(u)] or 1), 1)
    u = u.lstrip()
    u = u[:len(u) - len(u.lstrip('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'))]
    sec = {'S': 1, 's': 1, 'sec': 1, 'T': 60, 'min': 60, 'H': 3600, 'h': 3600}.get(u, 0) * k
    c = [int(m)] if m and m > 1 else []
    if sec:
        day = 86400 / sec
        c += [int(round(p)) for p in (day, 7 * day) if abs(p - round(p)) < 1e-9]
    elif u == 'D':
        c += [7, 365] if k == 1 else []
    elif u == 'B':
        c += [5, 260]
    elif u == 'W':
        c += [52] if k == 1 else []
    elif u[:1] == 'M':
        c += [12 // k] if 12 % k == 0 else []
    elif u[:1] == 'Q':
        c += [4]
    c = sorted(set(p for p in c if p > 1))
    # 最短的周期只要能看到一遍多一点就用，更长的必须看过两遍
    out = [p for i, p in enumerate(c) if T >= (2 * p if i else p + 2)]
    return out[:3], sec


def acf_period(y):
    """日历给不出周期时，从自相关里找一个明显的峰。"""
    T = len(y)
    if T < 24:
        return []
    t = np.arange(T) - (T - 1) / 2
    x = y - y.mean()
    x = x - t * (x @ t) / (t @ t)
    n = 1 << int(np.ceil(np.log2(2 * T)))
    f = np.fft.rfft(x, n)
    r = np.fft.irfft(f * np.conj(f), n)[:T // 3 + 1]
    if r[0] <= 1e-12:
        return []
    r = r / r[0]
    neg = np.flatnonzero(r < 0)
    if not len(neg):
        return []
    a = max(neg[0], 3)
    pk = np.flatnonzero((r[a:-1] >= r[a - 1:-2]) & (r[a:-1] >= r[a + 1:])) + a if len(r) > a + 2 else []
    if not len(pk):
        return []
    p = int(pk[np.argmax(r[pk])])
    return [p] if r[p] > .35 else []


def ewma(x, a, start=0):
    """去掉起始偏差的指数平均，沿第 0 维。start 之前记 0。"""
    out = np.zeros_like(x)
    z = x[start:]
    if len(z):
        out[start:] = lfilter([a], [1., a - 1], z, axis=0)
        n = min(len(z), int(36 / a))      # 再往后修正量小于机器精度
        w = -np.expm1(np.arange(1, n + 1) * np.log1p(-a))
        out[start:start + n] = (out[start:start + n].T / w).T
    return out


def fold(x, P):
    T = len(x)
    z = np.zeros(-(-T // P) * P)
    z[:T] = x
    return z.reshape(-1, P)


def box(x, k):
    """居中滑动平均，半宽 k，边上自动变窄。"""
    if k < 1:
        return x
    c = np.concatenate([[0.], np.cumsum(x)])
    i = np.arange(len(x))
    a, b = np.maximum(i - k, 0), np.minimum(i + k + 1, len(x))
    return (c[b] - c[a]) / (b - a)


def lagged(x, P):
    z = np.zeros_like(x)
    z[P:] = x[:-P]
    return z


def fill(y, Ps):
    """缺失：先抄整周期前的值，剩下的线性插。"""
    bad = np.isnan(y)
    if not bad.any():
        return y
    y = y.copy()
    for P in Ps[::-1]:
        F = np.full(-(-len(y) // P) * P, np.nan)
        F[:len(y)] = y
        F = F.reshape(-1, P)
        i = np.where(np.isnan(F), 0, np.arange(len(F))[:, None])
        i = np.maximum.accumulate(i, axis=0)
        y = np.take_along_axis(F, i, 0).ravel()[:len(y)]
    b = np.isnan(y)
    if b.any():
        i = np.arange(len(y))
        y[b] = np.interp(i[b], i[~b], y[~b])
    return y


def use_log(y, P):
    """全为正、波动随水平同比例放大时，改在对数上做。"""
    T = len(y)
    if y.min() <= 0:
        return False
    med = np.median(y)
    if np.quantile(y, .02) < .05 * med:
        return False
    L = max(P, T // 24, 4)
    n = T // L
    if n < 5:
        return False
    B = y[T - n * L:].reshape(n, L)
    a = B.mean(1)
    s = np.abs(np.diff(B, axis=1)).mean(1)
    if (s <= 0).any() or a.max() < 1.5 * a.min():
        return False
    la, ls = np.log(a), np.log(s)
    la = la - la.mean()
    return (la @ ls) / (la @ la) > .5


class Experts:
    """所有专家都写成 (起点 t, 距离 h) 的函数，只看 t 及以前。"""

    def __init__(self, y, Ps, sec, H):
        T = len(y)
        self.y, self.Ps, self.T = y, Ps, T
        P0 = Ps[0] if Ps else 1
        self.lev = [y, ewma(y, .3), ewma(y, .06), ewma(y, .01)]
        w = P0 * max(1, int(round(min(2 * H, T / 3) / P0)))
        k = max(P0, 3)
        c = np.concatenate([[0.], np.cumsum(y)])
        i = np.arange(T)
        lo = np.maximum(i + 1 - k, 0)
        M = (c[i + 1] - c[lo]) / (i + 1 - lo)
        self.slope = np.zeros(T)
        if T > w + 1:
            self.slope[w:] = (M[w:] - M[:-w]) / w
        self.g = np.ones(P0)
        self.fam = []
        x = y
        for j, P in enumerate(Ps):
            if j == 0:
                self.g = self.phase_scale(P)
            # 日内/周内按采样密度稍微抹平；一年的形状抹平两周左右
            hw = (P0 // 96) if sec else (7 if P >= 260 else (1 if P == 52 else 0))
            A = box(ewma(fold(x, P), .15).ravel()[:T], hw)
            d = x - lagged(A, P)
            if j == 0:
                d = d / self.g[i % P]
            d[:P] = 0
            self.fam.append((P, A, [d, ewma(d, .3, P), ewma(d, .06, P)]))
            x = d
        e = np.zeros(T)
        e[1:] = np.abs(np.diff(x))
        s = max(Ps) + 1 if Ps else 1
        v, b = ewma(e, .05, min(s, T - 1)), e[s:].mean() if T > s else 0.
        self.vol = np.clip((v + .1 * b) / (1.1 * b), .15, 6) ** .5 if b > 1e-12 else np.ones(T)
        self.vol[:s] = 1.
        pr = np.array([.5, .5, .3, .2, .3]) * (.4 if Ps else 1.)
        self.prior = np.concatenate([pr] + [np.array([.7, .6, .6, 1., .8, .3])] * len(Ps))
        self.prior /= self.prior.sum()

    def phase_scale(self, P):
        y, T = self.y, self.T
        a = np.abs(y[P:] - y[:-P])
        mu = a.mean()
        if mu <= 1e-12:
            return np.ones(P)
        a = np.minimum(a, 8 * mu)
        ph = np.arange(P, T) % P
        n = np.bincount(ph, minlength=P)
        S = np.bincount(ph, a, minlength=P)
        mu = a.mean()
        g = (S + 4 * mu) / (n + 4) / mu
        g[(S <= 0) & (n >= 5)] = .02
        return g

    def __call__(self, t, h):
        y = self.y
        s = t + h
        out = [v[t] for v in self.lev]
        out.append(y[t] + self.slope[t] * h)
        g = self.g[s % len(self.g)]
        off, unit = 0., 1.
        for P, A, L in self.fam:
            c = -(-h // P) * P
            i = s - c
            sn = y[i]
            off = off + unit * A[i]
            unit = g
            out += [sn, off] + [off + g * l[t] for l in L] + [sn + self.slope[t] * c]
        return np.stack(out, -1), g * self.vol[t]


def srt_q(S):
    """最后一维是样本，返回九个分位数。"""
    S = np.sort(S, axis=-1)
    n = S.shape[-1]
    p = np.clip(Q * n - .5, 0, n - 1)
    i = np.minimum(p.astype(int), max(n - 2, 0))
    f = p - i
    return S[..., i] * (1 - f) + S[..., np.minimum(i + 1, n - 1)] * f


def phase_q(y, t, h, P, T):
    """同一相位的往期取值的分位数。"""
    nb = 2 if P >= 96 else (1 if P >= 48 else 0)
    J = max(1, min(20 // (nb + 1), T // P - 1))
    j = np.arange(J) * P
    k = np.arange(-nb, nb + 1)
    i = (t + h - (-(-h // P)) * P)[:, None, None] - j[:, None] + k
    i = np.minimum(i, t[:, None, None])
    i = np.where(i < 0, i % P, i)
    return srt_q(y[i].reshape(len(t), -1))


def recent_q(y, t, W, n=64):
    """最近一段（不分相位）的取值的分位数。"""
    L = np.minimum(t + 1, W)
    i = t[:, None] - (np.arange(n) * L[:, None]) // n
    return srt_q(y[i])


def core(y, ok, H, Ps, sec):
    T = len(y)
    X = Experts(y, Ps, sec, H)
    K = len(X.prior)
    kn = np.unique(np.round(np.geomspace(1, H, min(H, NK))).astype(int))
    nk = len(kn)
    lk = np.log(kn)
    mid = np.exp((lk[1:] + lk[:-1]) / 2)
    lo = np.concatenate([[1], np.floor(mid) + 1])
    hi = np.concatenate([np.floor(mid), [H]])
    # 1. 历史上的起点和距离：黄金分割均匀铺开，距离在结点附近抖动，避免和周期撞上
    i = np.arange(NS)
    u1, u2 = (i + .5) / NS, (i * .6180339887498949 + .5) % 1.
    h = (lo[:, None] + np.floor(u2 * (hi - lo + 1)[:, None])).astype(int)
    t0 = max(Ps) if Ps else min(3, T // 2)
    span = T - h - t0
    t = t0 + np.floor(u1 * np.maximum(span, 1)).astype(int)
    good = (span > 0) & (t + h < T)
    t = np.where(good, t, 0)
    h = np.where(good, h, 1)
    s = np.minimum(t + h, T - 1)
    good &= ok[s]
    rec = good * .5 ** ((T - 1 - s) / (.5 * T))
    neff = np.maximum(T - t0 - kn, 0) / kn * good.mean(1)
    sw = np.maximum(rec.sum(1), 1e-12)
    E, sc = X(t.ravel(), np.maximum(h.ravel(), 1))
    E, sc, Y = E.reshape(nk, NS, K), sc.reshape(nk, NS), y[s]
    # 2. 先验混合：按历史绝对误差给专家权重
    loss = (np.abs(E - Y[..., None]) * rec[..., None]).sum(1) / sw[:, None] + 1e-9
    lr = np.log(loss / loss.min(1, keepdims=True))
    conf = neff / (neff + 8)
    ker = np.exp(-np.abs(lk[:, None] - lk))
    kc = ker * conf
    lr = kc @ lr / np.maximum(kc.sum(1), 1e-12)[:, None]
    p = 8 * np.maximum(conf, kc.sum(1) / ker.sum(1))
    W = X.prior * np.exp(-p[:, None] * lr)
    W /= W.sum(1, keepdims=True)
    # 3. 收缩的中位数回归，修正后的权重和仍为 1
    base = (E @ W[..., None])[..., 0]
    Z, D = Y - base, E - base[..., None]
    B = np.zeros((nk, K))
    for _ in range(2):
        r = Z - (D @ B[..., None])[..., 0]
        ar = np.abs(r)
        w = rec / np.sqrt(r * r + (.1 * (ar * rec).sum(1) / sw)[:, None] ** 2 + 1e-18)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
        s2 = (w * r * r).sum(1)
        Dw = D * w[..., None]
        G = Dw.transpose(0, 2, 1) @ D
        lam = s2 / (.25 ** 2 * np.maximum(neff, 1e-3)) + 1e-12
        G[:, np.arange(K), np.arange(K)] += lam[:, None]
        B = np.linalg.solve(G, (Dw * Z[..., None]).sum(1)[..., None])[..., 0]
    B[neff < 1] = 0
    V = W + B - W * B.sum(1, keepdims=True)
    # 4. 误差分位数：先除以相位和近期波动，再向“随距离幂次增长”的先验收缩
    pred = (E @ V[..., None])[..., 0]
    U = (Y - pred) / sc
    o = np.argsort(U, axis=1)
    U, w = np.take_along_axis(U, o, 1), np.take_along_axis(rec, o, 1)
    cw = (np.cumsum(w, 1) - w / 2) / sw[:, None]
    infl = np.sqrt(1 + 3 / (neff + 3))
    has = neff > 0
    R = np.stack([np.interp(Q, cw[k], U[k]) * infl[k] if has[k] else 0 * Q for k in range(nk)])
    A = R[:, 8] - R[:, 0]
    dy = np.abs(np.diff(y)).mean() * 2.
    use = has & (A > 1e-9)
    if use.any():
        n = conf[use]
        x, a = lk[use], np.log(A[use])
        xm, am = (n @ x) / n.sum(), (n @ a) / n.sum()
        b = np.clip((n @ ((x - xm) * (a - am)) + .25) / (n @ (x - xm) ** 2 + 1.), 0, .5)
        law = np.exp(am + b * (lk - xm))
    else:
        law = np.zeros(nk) if has.any() else dy * kn ** .35
    cq = (neff / (neff + 4))[:, None]
    R = cq * R + (1 - cq) * SHAPE * law[:, None]
    # 5. 三种分布按历史分位数损失加权平均
    fam = [(5 + 6 * j + 1, P) for j, P in enumerate(Ps) if T // P >= 4]
    bestP = min(fam, key=lambda q: conf @ np.log(loss[:, q[0]]))[1] if fam else 0
    WL = max(64, 2 * (Ps[0] if Ps else 1))

    def dists(t, h, pred, sc, R, one=False):
        # one：所有行同一个起点，与距离无关的分布只算一次
        a = pred[:, None] + R * sc[:, None]
        tt = t[:1] if one else t
        c = np.broadcast_to(recent_q(y, tt, WL), a.shape)
        b = phase_q(y, t, h, bestP, T) if bestP else np.broadcast_to(recent_q(y, tt, T), a.shape)
        return np.stack([a, b, c], -1)

    ts, hs = t[:, ::SUB], h[:, ::SUB]
    n1 = ts.shape[1]
    Ds = dists(ts.ravel(), hs.ravel(), pred[:, ::SUB].ravel(), sc[:, ::SUB].ravel(),
               np.repeat(R, n1, 0)).reshape(nk, -1, 3)
    Ys = np.repeat(Y[:, ::SUB].ravel(), 9).reshape(nk, -1)
    tq = np.tile(Q, n1)
    rs = np.repeat(rec[:, ::SUB], 9, 1)
    rs = rs / np.maximum(rs.sum(1, keepdims=True), 1e-12)
    lw = np.log(np.tile([.7, .18, .12], (nk, 1)))
    pool = kc / np.maximum(kc.sum(1), 1e-12)[:, None]
    eta = 2 * np.maximum(conf, kc.sum(1) / ker.sum(1))[:, None]
    for _ in range(8):
        a = np.exp(lw)
        a /= a.sum(1, keepdims=True)
        e = (Ds @ a[..., None])[..., 0] - Ys
        ind = ((e > 0) - tq) * rs
        l0 = (ind * e).sum(1) + 1e-9
        gr = (ind[:, None, :] @ Ds)[:, 0] / l0[:, None]
        gr = pool @ (gr - gr.mean(1, keepdims=True))
        lw = lw - eta * np.clip(gr, -2, 2)
    a = np.exp(lw - lw.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    # 6. 真正的预测：权重和误差分位数按 log 距离插值
    hh = np.arange(1, H + 1)
    lh = np.log(hh)
    j = np.clip(np.searchsorted(lk, lh, 'right') - 1, 0, max(nk - 2, 0))
    j1 = np.minimum(j + 1, nk - 1)
    f = ((lh - lk[j]) / np.maximum(lk[j1] - lk[j], 1e-9))[:, None]
    ip = lambda M: M[j] * (1 - f) + M[j1] * f
    tt = np.full(H, T - 1)
    E, sc = X(tt, hh)
    D = dists(tt, hh, (E * ip(V)).sum(1), sc, ip(R), True)
    return (D * ip(a)[:, None, :]).sum(-1).T


def predict(y, H, m, freq):
    y = np.asarray(y, float).ravel()[-8192:]
    H = int(H)
    y = np.where(np.isfinite(y), y, np.nan)
    ok = ~np.isnan(y)
    if not ok.any():
        return np.zeros((9, H))
    y = y[np.argmax(ok):]
    ok = ~np.isnan(y)
    v = y[ok]
    top = np.abs(v).max()
    if len(v) < 3 or v.max() == v.min():
        c = np.median(v[-1:]) if len(v) < 3 else v[-1]
        wd = np.abs(v[-1] / 2 - v[0] / 2) * 2 if len(v) == 2 else (.1 * abs(c) if len(v) == 1 else 0.)
        return np.clip(c / top + (wd / top) * SHAPE[:, None] * np.arange(1, H + 1) ** .25, -3, 3) * top \
            if top > 0 else np.zeros((9, H))
    y = y / top
    v = y[ok]
    Ps, sec = calendar(m, freq, len(y))
    y = fill(y, Ps)
    if not Ps:
        Ps = acf_period(y)
    lo, hi = v.min(), v.max()
    log = use_log(y, Ps[0] if Ps else 1)
    z = np.log(y) if log else y
    q = np.quantile(z, [.05, .5, .95])
    s = q[2] - q[0]
    if s < 1e-9 * (np.abs(z).max() + 1e-300):
        s = np.abs(z - q[1]).mean() * 2
    z = np.clip((z - q[1]) / s, -50, 50)      # 只压极端到离谱的尖峰
    F = core(z, ok, H, Ps, sec) * s + q[1]
    if log:
        F = np.exp(np.clip(F, -700, 5))
    F = np.where(np.isfinite(F), F, np.median(v))
    # 不越界：历史上贴着某个边界不走的，把它当硬边界；否则最多再走一个历史极差
    rg = hi - lo
    a = lo if np.mean(v == lo) > .02 and np.sum(v == lo) > 2 else lo - rg
    b = hi if np.mean(v == hi) > .02 and np.sum(v == hi) > 2 else hi + rg
    if lo >= 0:
        a = max(a, 0.)
    if hi <= 0:
        b = min(b, 0.)
    F = np.clip(np.sort(F, axis=0), a, b)
    r = v * top
    F = np.clip(F, -1.7e308 / max(top, 1), 1.7e308 / max(top, 1)) * top
    if top < 1e9 and np.abs(r - np.round(r)).max() < 1e-9 * max(top, 1):
        F = np.round(F)
    return F
