"""Saugeen 河月均流量：base 与“分月气候分布 + 前三个月的距平延续”在对数上加权平均。"""
import numpy as np
import base

Q = np.arange(1, 10)/10
W1, W = 0.7, 0.5   # 气候分布的份量：第一步（分月延续最有用）、其余各步
LEADS = 3    # 距平只延续到第三步
PRIOR = 15.  # 分月回归斜率向全年共用斜率收缩，相当于多少年的数据
BW = 0.07    # 经验分位数的平滑宽度（概率单位）


def climate(y, H, s):
    """y: 无 nan 的历史；s: 第一步的月份（0..11）。返回对数流量的 (9,H) 分位数。"""
    L = np.log(y)
    n = len(L)
    i = np.arange(n)
    mo = (s-n+i) % 12
    med = np.array([np.median(L[mo == j]) for j in range(12)])
    A = L-med[mo]
    out = np.empty((9, H))
    for h in range(H):
        j = (s+h) % 12
        T = i[(mo == j) & (i > h)]
        r = A[T]
        sl = 0.
        if h < LEADS:
            x = A[T-h-1]
            a = A[:n-h-1]
            pooled = (a@A[h+1:])/(a@a)
            sl = (x@r+PRIOR*pooled*x.var())/(x@x+PRIOR*x.var())
            r = r-sl*x
        r = np.sort(r)
        p = (np.arange(len(r))+.5)/len(r)
        K = np.exp(-.5*((p-Q[:, None])/BW)**2)
        out[:, h] = med[j]+sl*A[-1]+K@r/K.sum(1)
    return out


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        z = np.asarray(y, float).copy()
        bad = ~np.isfinite(z)
        if len(z) < 120:
            return b
        if bad.any():
            z[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), z[~bad])
        lo = max(.5*z[z > 0].min(), 1e-3)
        c = climate(np.maximum(z, lo), H, start.month-1)
        w = np.full(H, W)
        w[0] = W1
        q = np.sort(np.exp(w*c+(1-w)*np.log(np.maximum(b, lo))), 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
