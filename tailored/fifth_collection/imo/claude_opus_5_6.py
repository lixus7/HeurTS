"""冰岛风速：条件气候分布。头一两天按风的记忆从当前风速出发，之后回到这条序列自己的历史分布（季节折算过），再跟 base 折中。"""
import datetime as dt
import numpy as np
from scipy.stats import norm
import base as B

Q = np.arange(1, 10)/10
P = dict(noise=.06, w=.8, t1=13., t2=48., wb0=.5, wb1=.2, tb=24., season=1.)


def corr(h, p):
    """风的自相关：阵性噪声 + 一天以内的主记忆 + 天气形势的慢记忆"""
    h = np.abs(h); return np.where(h == 0, 1., (1-p['noise'])*(p['w']*np.exp(-h/p['t1'])+(1-p['w'])*np.exp(-h/p['t2'])))


def season(n, H, start, name, p):
    """历史每一步乘多少，才相当于预测那一周的季节水平（base 自带年历里的月度曲线）"""
    try:
        c = B.CARD.get(name); d0 = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400
        s = B._A._season(np.asarray(c['months'], float), d0+np.arange(-n, H)/24.); return np.exp(p['season']*(s[n:].mean()-s[:n]))
    except Exception: return np.ones(n)


def frozen(y, k=12):
    """连续 k 个以上完全相同的读数：风速计冻住或卡住。返回这些位置"""
    y = np.asarray(y, float); out = np.zeros(len(y), bool); e = np.flatnonzero(np.r_[True, y[1:] != y[:-1], True])
    for a, b in zip(e[:-1], e[1:]):
        if b-a >= k: out[a:b] = True
    return out


def clim(y, H, start, name, p=P):
    y = np.asarray(y, float); n = len(y); x = y*season(n, H, start, name, p); g = np.flatnonzero(np.isfinite(x)); v = np.sort(x[g]); N = len(v)
    u = (np.arange(N)+.5)/N; zs = norm.ppf(u)
    k = g[g >= n-72]; h = np.arange(H)
    if len(k):
        z0 = norm.ppf((np.searchsorted(v, x[k], 'left')+np.searchsorted(v, x[k], 'right'))/2/N)
        C = corr(k[:, None]-k[None], p); R = corr(n+h[:, None]-k[None], p); W = np.linalg.solve(C, R.T).T; mu = W@z0; sd = np.sqrt(np.maximum(1-(W*R).sum(1), .02))
    else: mu = np.zeros(H); sd = np.ones(H)
    return np.interp(mu+sd*norm.ppf(Q)[:, None], zs, v)


def blend(b, c, H, p=P):
    h = np.arange(H); w = p['wb1']+(p['wb0']-p['wb1'])*np.exp(-h/p['tb']); return w*b+(1-w)*c


def predict(y, H, m, freq, start, name):
    b = np.asarray(B.base(y, H, m, freq, start, name), float)
    try:
        if np.isfinite(y).sum() < 168: return b
        bad = frozen(y); g = np.flatnonzero(np.isfinite(y))
        if bad[g[-1]]: return b                                  # 眼下正冻着：听 base 的
        y = np.where(bad, np.nan, y)
        if np.isfinite(y).sum() < 168: return b
        q = np.sort(np.maximum(blend(b, clim(y, H, start, name), H), 0), 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception: return b
