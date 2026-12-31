"""部件：历史上从来不动的钟点，预测就别张着。只用 NumPy，接在任何程序最后一步。
用法：q = still(q, y, m)。q 是 (9, H) 的分位数，y 是原始历史（可以有缺失），m 是一天的点数"""
import numpy as np


def still(q, y, m, cap=1.):
    y = np.asarray(y, float)[-8192:]
    n = len(y)
    if m < 24 or n < 2*m:                     # 一天不到 24 点、不到两天，都不动
        return q
    k = min(n//m, 28)
    a = y[n-k*m:].reshape(k, m)
    lo, hi = np.fmin.reduce(a), np.fmax.reduce(a)
    lo = np.fmin(np.fmin(lo, np.roll(lo, 1)), np.roll(lo, -1))      # 连左右两格一起看
    hi = np.fmax(np.fmax(hi, np.roll(hi, 1)), np.roll(hi, -1))
    if not np.isfinite(lo+hi).all():
        return q
    j = np.arange(q.shape[1]) % m
    lo, hi = lo[j], hi[j]
    tiny = 1e-3*(hi.max()-lo.min()) if hi.max() > lo.min() else 0.
    r = cap*(hi-lo)+tiny
    q = q[4]+np.clip(q-q[4], -r, r)           # 离中位数不超过这个钟点历史上动过的幅度
    v = (lo+hi)/2                             # 从来没动过：收到原值附近，看过的天数越多收得越紧
    return np.where(hi-lo <= tiny, v+(q-v)/(k+1), q)
