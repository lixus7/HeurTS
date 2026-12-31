"""钟被拨过一小时，历史自己看得出来。
冬令时、夏令时，或者记录的时钟被改过，会让每天的形状从某天起整体早一小时或晚一小时。
做法：试每一天当分界，把分界以前的历史挪一小时，看每天的形状是不是明显更像分界以后的。明显才挪，否则原样返回。
用法：y2 = align(y, m)，再把 y2 交给任何程序。m 是一天的点数。只用 NumPy。"""
import numpy as np


def find(y, m, side=5, gain=.1, agree=.65, back=120):
    """返回（分界位置，挪几格，好了几成），没有就返回 None"""
    y = np.asarray(y, float); p = m//24
    if m < 24 or m % 24 or len(y) < 2*side*m: return None
    k = min(len(y)//m, back); X = y[len(y)-k*m:].reshape(k, m)
    ok = np.isfinite(X).mean(1) > .9; g = np.nanmean(X[ok], 0) if ok.sum() >= 2*side else None
    if g is None or not np.isfinite(g).all(): return None
    X = np.where(np.isfinite(X), X, g); X = X-X.mean(1, keepdims=True); s = np.sqrt((X**2).mean(1)); ok &= s > 1e-9*(np.abs(y[np.isfinite(y)]).max()+1e-300)
    X = X/np.maximum(s, 1e-300)[:, None]; X[~ok] = 0; best = None
    for l in (p, -p):
        Z = np.roll(X, l, 1); A = np.r_[np.zeros((1, m)), X.cumsum(0)]; B = np.r_[np.zeros((1, m)), Z.cumsum(0)]; c = np.r_[0, ok.cumsum()]
        for d in range(side, k-side+1):
            if c[d] < side or c[k]-c[d] < side: continue
            T = (A[k]-A[d])/(c[k]-c[d]); P0, P1 = A[d]/c[d], B[d]/c[d]; e0, e1 = ((P0-T)**2).mean(), ((P1-T)**2).mean()
            f = (B[d]+A[k]-A[d])/c[k]; v = (f**2).mean()          # 对齐以后，全部日子的平均形状还剩多少起伏，越大越整齐
            if best is None or v > best[0]: best = (v, d, l, e0, e1)
    if best is None: return None
    v, d, l, e0, e1 = best; T = X[d:].sum(0)/ok[d:].sum(); Z = np.roll(X[:d], l, 1)[ok[:d]]; near = (((Z-T)**2).mean(1) < ((X[:d][ok[:d]]-T)**2).mean(1)).mean()
    v0 = ((X.sum(0)/ok.sum())**2).mean(); spread = 1-v; up = (v-v0)/max(1-v0, 1e-12)
    return (len(y)-(k-d)*m, l, up, near, e1/max(e0, 1e-12)) if up > gain and near > agree and e1 < .5*e0 else None


def align(y, m, **k):
    y = np.asarray(y, float)
    if len(y) == 0 or not np.isfinite(y).any() or np.nanmax(np.abs(y)) > 1e100: return y
    r = find(y, m, **k)
    if r is None: return y
    i, l = r[:2]; o = y.copy(); a = y[:i]; o[:i] = np.r_[np.repeat(a[0], l), a[:-l]] if l > 0 else np.r_[a[-l:], np.repeat(a[-1], -l)]
    return o
