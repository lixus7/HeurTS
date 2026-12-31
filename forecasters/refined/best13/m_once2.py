"""出过一次就完的事，别抄到明天。
昨天冒了一次几倍高的尖峰，照“每天同一时刻”去猜的程序，今天同一时刻会再画一个小鼓包。
做法：跟前后几天同一时刻的中间值比，偏得远远超出平时、又很快结束的那一小段，换回平时的样子，再把历史交给程序。
以前在别的日子也出现过同样大的，就当是常有的事，不动。最后还没结束的那一段也不动。
用法：y2 = clean(y, m)。m 是一天（或一季）的点数。只用 NumPy。"""
import numpy as np


def clean(y, m, near=7, big=6., rel=1., longest=.5, often=.02, last=3, info=None):
    y = np.asarray(y, float); n = len(y)
    if len(y) == 0 or not np.isfinite(y).any() or np.nanmax(np.abs(y)) > 1e100: return y
    if m < 12 or n < 6*m: return y
    k = min(n//m, 60); X = y[n-k*m:].reshape(k, m); g = np.isfinite(X)
    if g.mean() < .8: return y
    P = np.full((k+2*near, m), np.nan); P[near:near+k] = X
    Z = np.sort(np.stack([P[near+d:near+d+k] for d in range(-near, near+1) if d]), 0); c_ = np.isfinite(Z).sum(0)       # 前后几天同一时刻，缺的排在最后
    U = (np.take_along_axis(Z, np.maximum(c_-1, 0)[None]//2, 0)[0]+np.take_along_axis(Z, np.minimum(c_//2, 2*near-1)[None], 0)[0])/2
    r = np.where(g, X-U, 0.).ravel(); u = np.nan_to_num(U.ravel()); a = np.abs(r).reshape(k, m)
    s = np.maximum(np.median(a, 0), np.median(a)); s = np.maximum(s, np.maximum(np.roll(s, 1), np.roll(s, -1))); s = np.tile(s, k)+1e-12      # 这个时刻平时偏多少
    amp = np.nanpercentile(X, 95)-np.nanpercentile(X, 5)
    hot = (np.abs(r) > big*1.48*s) & (np.abs(r) > rel*amp)
    if m >= 12 and k >= 8:                                                                       # 上周或下周同一天同一时刻也这样偏（比如周末没有早高峰），就是每周的规律，不是一次性的
        w = 7*m; pad = np.zeros(w); same = lambda v: (v*r > 0) & (np.abs(v) >= .5*np.abs(r)); hot &= ~(same(np.r_[pad, r[:-w]]) | same(np.r_[r[w:], pad]))
    if not hot.any() or hot.mean() > often: return y
    edge = np.abs(r) > 2*1.48*s; o = y.copy(); off = n-k*m; i = 0; c = 0
    while i < len(r):
        if not hot[i]: i += 1; continue
        a0 = i
        while a0 > 0 and edge[a0-1] and r[a0-1]*r[i] > 0: a0 -= 1
        b0 = i+1
        while b0 < len(r) and edge[b0] and r[b0]*r[i] > 0: b0 += 1
        if b0-a0 <= max(2, longest*m) and b0 <= len(r)-last:
            pre = np.median(r[max(0, a0-3):a0]) if a0 else 0.; post = np.median(r[b0:b0+3]); w = np.linspace(0, 1, b0-a0+2)[1:-1]
            o[off+a0:off+b0] = np.where(np.isfinite(y[off+a0:off+b0]), u[a0:b0]+pre*(1-w)+post*w, np.nan); c += b0-a0
        i = b0
    if np.nanmin(y) >= 0: o = np.maximum(o, 0)
    if info is not None: info.append(c)
    return o
