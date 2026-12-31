import numpy as np, base
Q = np.arange(1, 10)/10
P = dict(w=.7, tau=4., hl=28., win=2)

def wq(v, W):                            # 每行一组权重的加权分位数，返回 (9, 行数)
    i = np.argsort(v); v = v[i]; W = W[:, i]; c = np.cumsum(W, 1); c = (c-W/2)/c[:, -1:]
    return np.array([np.interp(Q, r, v) for r in c]).T

def twostate(y):                         # 满载/空载来回跳、上面有硬顶的机器；最近一周两种状态都还在出现（停掉的不算）
    f = y[np.isfinite(y)][-504:]
    if len(f) < 200: return False
    lo, hi = np.quantile(f, [.02, .98]); r = hi-lo
    if r <= 0 or hi < 3*abs(lo): return False
    z = (f-lo)/r; u = z[-168:]
    return min((z > .9).mean(), (z < .1).mean()) > .08 and min((u > .9).mean(), (u < .1).mean()) > .05

def snap(y, q):                          # 读数集中在少数刻度上：中位数落到最近的常见刻度
    f = np.round(y[np.isfinite(y)][-168:], 3); v, c = np.unique(f, return_counts=True); c = c/len(f)
    if c.max() < .25: return q
    a = v[c >= .12]; k = a[np.abs(q[4][:, None]-a).argmin(1)]
    gap = np.diff(a).min() if len(a) > 1 else np.ptp(np.quantile(f, [.1, .9]))
    q[4] = np.where(np.abs(q[4]-k) <= gap/2, k, q[4])
    q[:4] = np.minimum(q[:4], q[4]); q[5:] = np.maximum(q[5:], q[4]); return q

def clim(y, H, m, p):                    # 同钟点的历史 + 从现在状态出发的相似起点
    n = len(y); t = np.arange(n); g = np.isfinite(y); v = np.where(g, y, 0.); r = np.ptp(y[g]); h = np.arange(H)[:, None]
    c = np.convolve(g, np.ones(3))[:n]; s = np.convolve(v, np.ones(3))[:n]/np.maximum(c, 1); now = s[c > 0][-1]
    age = .5**((n-t)/(24*p['hl']))*g; d = (t-n-h) % m; W = age*(np.minimum(d, m-d) <= p['win'])
    k = np.exp(-.5*((s-now)/(.25*r))**2)*(c > 0); o = t-h-1; K = np.where(o >= 0, k[o], 0)*age
    a = np.exp(-h/p['tau']); W = W/W.sum(1, keepdims=True)*(1-a)+K/K.sum(1, keepdims=True)*a
    return wq(v[g], W[:, g])

def predict(y, H, m, freq, start, name, p=P):
    y = np.asarray(y, float); q = np.asarray(base.base(y, H, m, freq, start, name), float); b = q
    try:
        g = np.isfinite(y); f = y[g]
        if len(f) < 100: return b
        q = np.clip(q, f.min(), f.max())
        if twostate(y): q = (1-p['w'])*q+p['w']*clim(y, H, m, p)
        else: q = snap(y, q)
        q = np.sort(q, 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception: return b
