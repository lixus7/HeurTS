"""阿拉巴马光伏电站的周发电量。中位数用 base 的，不动；只改区间的形状：
去掉季节以后，一周的天气偏差是歪的（连阴能掉很多，再晴也多不了多少），而且不会越往后越大。
形状从这个电站自己的历史里现算，和 base 的形状各占一半。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10)/10
MIX = .5        # 自己历史的形状占的比重
NOISE = .13     # 一周天气的对数波动
DEPTH = .25     # 各电站季节深浅的差别（年历的深浅算 1；跟踪支架深，固定支架浅）
CUT = .15       # 超过这么多的偏差算坏天气，定季节时少算


def shape(y, start, name):
    """去掉季节以后的对数偏差，九个分位数减去中位数；历史不够时返回 None"""
    n = len(y); g = np.isfinite(y) & (y > 0)
    if g.sum() < 12 or g.mean() < .9: return None
    day = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+7*np.arange(-n, 0.)-3
    x = base._A._season(base.CARD[name]['months'], day)[g]; l = np.log(y[g]); w = np.ones(len(l)); lam = (NOISE/DEPTH)**2
    for _ in range(10):
        c = x-(w*x).sum()/w.sum(); e = l-(w*l).sum()/w.sum()
        b = ((w*c*e).sum()+lam)/((w*c*c).sum()+lam); r = e-b*c
        w = 1/np.maximum(1, np.abs(r)/CUT)
    d = np.quantile(r, Q); return d-d[4]


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        d = shape(np.asarray(y, float), start, name)
        if d is None or not (q > 0).all(): return q
        l = np.log(q); z = np.sort(np.exp(l[4]+(1-MIX)*(l-l[4])+MIX*d[:, None]), 0)
        return z if z.shape == q.shape and np.isfinite(z).all() else q
    except Exception:
        return q
