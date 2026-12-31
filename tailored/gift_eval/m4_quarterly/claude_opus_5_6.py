"""M4 季度数据：base 打底。只有长期趋势明显（同比增量的 t 值够大）的序列，才把预测往“去季节后沿长期平均增速走”挪三成。别的原样交 base，出错也退回 base。"""
import numpy as np
import base as B
W = .3        # 往长期趋势挪多少
TMIN = 3.     # 趋势多显著才挪

def season(y, m):
    """季节指数（乘法，经典分解）；自相关检验不显著就全是 1。"""
    n = len(y); one = np.ones(m)
    if n < 3*m or y.min() <= 0: return one
    x = y-y.mean(); d = (x*x).sum()+1e-12; r = np.array([(x[k:]*x[:-k]).sum()/d for k in range(1, m+1)])
    if abs(r[-1]) < 1.645*np.sqrt((1+2*(r[:-1]**2).sum())/n): return one
    t = np.convolve(y, np.r_[.5, np.ones(m-1), .5]/m, 'valid'); z = y[m//2:n-m//2]/t; ix = np.arange(m//2, n-m//2) % m
    s = np.array([z[ix == k].mean() for k in range(m)]); return s/s.mean()

def tval(y, m):
    """同比增量的均值除以标准误；相邻的同比互相重叠，按 n/m 个独立样本算。"""
    d = y[m:]-y[:-m]; return abs(d.mean())/(d.std()+1e-9)*np.sqrt(len(y)/m)

def drift(y, H, m):
    n = len(y); s = season(y, m); z = y/s[np.arange(n) % m]
    return (z[-1]+np.arange(1, H+1)*(z[-1]-z[0])/(n-1))*s[np.arange(n, n+H) % m]

def predict(y, H, m, freq, start, name):
    q = B.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float); g = np.isfinite(x); m = max(int(m), 2)
        if g.sum() < 3*m: return q
        x = np.interp(np.arange(len(x)), np.flatnonzero(g), x[g])
        if tval(x, m) < TMIN: return q
        r = np.sort(q+W*(drift(x, H, m)-q[4]), 0)
        if x.min() >= 0: r = np.maximum(r, np.minimum(q, 0))
        return r if np.isfinite(r).all() and r.shape == (9, H) else q
    except Exception: return q
