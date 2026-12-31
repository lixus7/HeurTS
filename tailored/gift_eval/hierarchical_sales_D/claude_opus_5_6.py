"""底子 base 之外，再从这条序列自己的过去里找“处境相像的日子”，看那之后 30 天卖了多少，两份分位数按处境混合。
处境 = 最近 1-2、3-6、7-13、14-28 天的销量相对平常水平的高低：促销刚开始、做到一半、刚结束、平常，各不相同。"""
import numpy as np
import base

Q = np.arange(1, 10)/10
NEAR = np.array([.5, .5, .4, .1])*4                            # 四段处境差异各算多重
YEARS, SEASON, WIDTH, SAMEDAY, FLOOR = 700., 6., 7., 3., .01   # 旧事淡忘的天数；往年同期加重几倍、多宽（天）；同星期几加重；底重


def weekday(y, d):
    """周一到周日相对平均的销量，从这条序列的历史现算；先压住促销高峰，免得一两次大促带偏"""
    v = np.minimum(y, max(np.nanquantile(y, .95), 1)); a = np.nanmean(v)+.1
    return np.array([(np.nanmean(v[d == k])+.1)/a for k in range(7)])


def analog(y, H, start):
    """返回 (分位数, 热度)。热度大于 0 大致表示正在促销或刚做完"""
    n = len(y); d = (start.weekday()+np.arange(-n, H)) % 7; week = weekday(y, d[:n]); x = y/week[d[:n]]; g = np.isfinite(x); X = np.where(g, x, 0.)
    cum = lambda v: np.r_[0., np.cumsum(v)]
    C, G, K = cum(X), cum(g), cum(np.minimum(X, np.nanquantile(x, .8)))
    t = np.arange(60, n+1)
    def mean(c, a, b): i = np.maximum(t-b, 0); return (c[t-a]-c[i])/np.maximum(G[t-a]-G[i], 1)
    b = mean(K, 0, 140)+1                                      # 平常水平：去掉高峰的近 140 天平均，加 1 免得小数字乱跳
    F = np.stack([np.log((mean(C, a, e)+1)/b) for a, e in ((0, 2), (2, 6), (6, 13), (13, 28))])
    t = t[:-1]; age = n-t; far = np.abs((age+182.6) % 365.25-182.6)
    w = (np.exp(-NEAR@(F[:, :-1]-F[:, -1:])**2)+FLOOR)*np.exp(-age/YEARS)*(1+SEASON*np.exp(-.5*(far/WIDTH)**2))
    r = (b[-1]/b[:-1])**.8; q = np.zeros((9, H))
    for h in range(H):
        i = t+h; ok = i < n; ok[ok] = g[i[ok]]; i = i[ok]; v = X[i]*r[ok]; o = np.argsort(v)
        c = (w[ok]*(1+SAMEDAY*(d[i] == d[n+h])))[o]; s = np.cumsum(c); q[:, h] = np.interp(Q, (s-.5*c)/s[-1], v[o])
    recent = np.log((mean(C, 0, 13)[-1]+1)/b[-1])
    return q*week[d[n:]], max(F[0, -1]-.8, recent-.4)


def mix(b, a, hot, calm=.4, busy=.8):
    w = calm+(busy-calm)/(1+np.exp(-hot/.15))
    return np.sort(np.round(np.maximum((1-w)*np.maximum(b, 0)+w*a, 0)), 0)      # 卖的是整包


def empty(y):
    """一直有人买的东西忽然连着多天一包没卖：多半是缺货，何时补货历史说不准"""
    v = y[np.isfinite(y)][-200:]; k = np.flatnonzero(v[::-1] > 0); k = k[0] if len(k) else len(v)
    return k >= 5 and k*np.log(np.mean(v == 0)) < np.log(.001)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if len(y) < 400 or np.isfinite(y).sum() < 300: return b
        q = mix(b, b, 0) if empty(y) else mix(b, *analog(y, H, start))
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
