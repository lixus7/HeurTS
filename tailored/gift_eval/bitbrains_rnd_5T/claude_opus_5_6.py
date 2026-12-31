import numpy as np, base
QS = np.arange(1, 10)/10
O = dict(wd=.35, h0=48., lev=.5, K=14, dec=.8, side=.2, wa=.4, ha=24.)

def onoff(y, m):
    """开关型机器：平时很低，一开就冲到顶并停留很久。这类起停没有规律，不改 base；每天按点开、不久就关的除外。"""
    v = y[np.isfinite(y)]; top = np.quantile(v, .995); on = y > .4*top; p = on.mean()
    if top <= 8*(np.quantile(v, .2)+1e-9) or np.mean(v > .4*top) <= .025: return False
    k = np.flatnonzero(np.diff(np.r_[0, on, 0])); run = (k[1::2]-k[::2]).max()
    return run > m/2 or np.mean(on[m:] & on[:-m]) < .5*p

def dayq(y, H, m, lev, K, dec, side):
    """前 K 天同一时刻（左右各一步轻一点）的加权分位数；lev 把各天的水平挪到最近一天。"""
    n = len(y); h = np.arange(min(H, m)); C = []; W = []
    L = [np.nanmedian(z) if len(z := y[max(0, n-d*m):max(0, n-(d-1)*m)]) and np.isfinite(z).any() else np.nan for d in range(1, K+1)]
    for d in range(1, K+1):
        a = lev*(L[0]-L[d-1]); a = a if np.isfinite(a) else 0.
        for s in (-1, 0, 1):
            i = n+h-d*m+s; C.append(np.where((i >= 0) & (i < n), y[np.clip(i, 0, n-1)], np.nan)+a); W.append(np.full(len(h), dec**(d-1)*(side if s else 1.)))
    C = np.array(C); g = np.isfinite(C); W = np.where(g, W, 0.); o = np.argsort(np.where(g, C, np.inf), 0)
    v = np.take_along_axis(C, o, 0); w = np.take_along_axis(W, o, 0); c = np.cumsum(w, 0); T = c[-1]
    if T.min() < 1.5: return None
    p = (c-.5*w)/T; r = np.empty((9, len(h)))
    for j in range(len(h)): k = w[:, j] > 0; r[:, j] = np.interp(QS, p[k, j], v[k, j])
    return r[:, np.arange(H) % m]

def ar(y, H, m, L=48, W=3000):
    """现场拟合的自回归（绝对误差，极端值先压住）：接住几步到一小时的短节拍。"""
    y = y[-W-m-2:]; g = np.isfinite(y); v = y[g][-2000:]; lo, hi = np.quantile(v, [.03, .97])
    if not hi > lo: return None
    d = (hi-lo)/2; x = np.clip(np.interp(np.arange(len(y)), np.flatnonzero(g), y[g]), lo-d, hi+d); c = np.median(x[-2000:]); s = np.mean(abs(x[-2000:]-c))+1e-12; x = (x-c)/s; n = len(x)
    lag = np.r_[np.arange(1, L+1), m-1, m, m+1]
    if n < m+400: lag = lag[:L]
    t = np.arange(lag.max(), n); t = t[g[t] & g[t-1] & g[t-2] & g[t-12]]
    if len(t) < 300: return None
    X = np.stack([x[t-l] for l in lag]+[np.ones(len(t))], 1); w0 = np.exp(-(n-t)/1500.); w = w0
    for _ in range(3):
        A = (X*w[:, None]).T@X; A[np.diag_indices(len(A))] += .01*w.sum(); b = np.linalg.solve(A, (X*w[:, None]).T@x[t]); w = w0/np.maximum(abs(x[t]-X@b), .1)
    z = np.r_[x, np.zeros(H)]; lo, hi = x.min(), x.max()
    for h in range(n, n+H): z[h] = min(max(z[h-lag]@b[:-1]+b[-1], lo), hi)
    return z[n:]*s+c

def calm(y, m):
    v = y[np.isfinite(y)]
    return len(v) >= 600 and np.ptp(v[-2000:]) > 0 and not onoff(y, m)

def fix(q, y, H, m, O=O):
    v = y[np.isfinite(y)]; h = np.arange(1, H+1); r = q.copy()
    e = dayq(y, H, m, O['lev'], O['K'], O['dec'], O['side'])          # 两小时以后：多听前几天同一刻
    if e is not None: w = O['wd']*np.clip((h-O['h0']/2)/O['h0'], 0, 1); r = (1-w)*r+w*e
    N = min(H, 96); e = ar(y, N, m)                                    # 头几个小时：多听自回归
    if e is not None: r[:, :N] += O['wa']*np.exp(-h[:N]/O['ha'])*(e-q[4, :N])
    return np.clip(np.sort(r, 0), v.min(), max(v.max(), q.max()))

def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'):
            y = np.asarray(y, float)
            if not calm(y, m): return q
            z = y[-7*m:]; p = q                                        # 水平常换台阶：预测几个小时内时，再问一次只看最近一周的 base，各听一半
            if H <= 96 and len(y) > 9*m and np.isfinite(z).sum() > 3*m and np.nanmax(z) > np.nanmin(z):
                p = base.base(z, H, m, freq, start, name); p = (p+q)/2 if p.shape == q.shape and np.isfinite(p).all() else q
            r = fix(p, y, H, m)
        return r if r.shape == q.shape and np.isfinite(r).all() else q
    except Exception: return q
