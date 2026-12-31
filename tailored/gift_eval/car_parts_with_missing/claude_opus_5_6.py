"""汽车配件月销量：多数月份为零的小整数。不画曲线，直接估“现在平均每月卖几件”，再给出负二项分布的整数分位数。"""
import numpy as np, base
from scipy.special import gammaln

HALF = 5.      # 历史每旧 5 个月，分量减半
K, MU = 3., .3 # 先验：相当于 3 个月、每月 0.3 件，防止全零或刚好爆一单时走极端
DOWN = .9      # 配件随车型变老，往后一年比眼下略低
R = .6         # 负二项的形状数，越小越爱成批、越多零
Q = np.arange(1, 10)/10


def counts(y, H):
    g = np.flatnonzero(np.isfinite(y))
    x = y[g]
    if not len(x): x, g = np.zeros(1), np.zeros(1, int)
    if x.min() < 0 or np.abs(x-np.round(x)).max() > 1e-6: raise ValueError('不是计数')
    w = .5**((g[-1]-g)/HALF)
    lam = DOWN*(w @ x+K*MU)/(w.sum()+K)
    if lam > 10: raise ValueError('卖得多的配件，样本里没见过，交给 base')
    k = np.arange(int(30*lam+50))
    p = np.exp(gammaln(k+R)-gammaln(R)-gammaln(k+1)+R*np.log(R/(R+lam))+k*np.log(lam/(R+lam)))
    q = np.searchsorted(np.cumsum(p/p.sum()), Q-1e-9).astype(float)
    return np.repeat(q[:, None], H, 1)


def predict(y, H, m, freq, start, name):
    try:
        q = counts(np.asarray(y, float), H)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return np.sort(base.base(y, H, m, freq, start, name), 0)
