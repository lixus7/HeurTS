"""索金河日流量。base 和一份“同季节相似日”预测对半平均。
相似日：在历史里找日历上相近的日子，看它们往后 30 天的对数流量变了多少；用水位高低、最近涨落、近月和近季的平均水量做加权回归修正，
余差的加权分位数就是不确定范围。系数每次都从当时的历史现算。"""
import numpy as np, base
QS = np.arange(1, 10)/10
SPRING, OTHER, LEVEL, SLOPE, FAR, RIDGE, STEP, MIX = 13., 22., .8, .35, .1, 5., 2, .5   # 日历宽度（天；3–5 月融雪时间卡得死，窄些）、其余季节的日历宽度、对数水位宽度、日涨落宽度、不像的日子的底权重、收缩、隔几天取一个、混合份额

def feats(x):
    n = len(x); s = np.cumsum(np.r_[0, x]); i = np.arange(1, n+1)
    d = lambda k: np.r_[np.zeros(k), x[k:]-x[:-k]]
    ma = lambda k: (s[i]-s[np.maximum(i-k, 0)])/np.minimum(i, k)-x
    return np.stack([x, d(1), d(3), ma(30), ma(90)], 1)

def analog(y, H, month):
    width = SPRING if 3 <= month <= 5 else OTHER
    y = np.asarray(y, float); g = np.isfinite(y); n = len(y)
    x = np.log(np.maximum(np.interp(np.arange(n), np.flatnonzero(g), y[g]), .1)); F = feats(x); f = F[-1]
    I = np.arange(n-H-1, 200, -STEP); dd = (I-n+1+182.625) % 365.25-182.625
    k = np.abs(dd) < 2.5*width; I = I[k]; dd = dd[k]
    if len(I) < 200: raise ValueError('历史太短')
    X = F[I]-f; Y = x[I[:, None]+np.arange(1, H+1)]-x[I][:, None]
    w = np.exp(-.5*(dd/width)**2)*(np.exp(-.5*(X[:, 0]/LEVEL)**2-.5*np.minimum(np.abs(X[:, 1])/SLOPE, 3)**2)+FAR); w /= w.sum()
    X = X/np.maximum(np.sqrt(w@X**2), .02); Z = np.c_[np.ones(len(I)), X]; A = (Z*w[:, None]).T@Z
    A[np.diag_indices(len(A))] += np.r_[1e-9, np.full(X.shape[1], RIDGE*np.sum(w**2))]
    R = Y-X@np.linalg.solve(A, (Z*w[:, None]).T@Y)[1:]
    o = np.argsort(R, 0); r = np.take_along_axis(R, o, 0); c = np.cumsum(w[o], 0)-.5*w[o]
    return np.exp(x[-1]+np.array([np.interp(QS, c[:, h], r[:, h]) for h in range(H)]).T)

def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        a = analog(y, H, start.month); q = np.sort((1-MIX)*b+MIX*a, 0)
        if q.shape == b.shape and np.isfinite(q).all() and q.max() < 5*np.nanmax(y): return np.maximum(q, 0)
    except Exception: pass
    return b
