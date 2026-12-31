"""geonet：各纬度带每日地震次数。背景地震围着稳定水平随机起落，base 追着最近一周跑，这里把它收回长期分布；大震后留一段衰减的余震。"""
import numpy as np
from scipy.special import ndtr
import base as B

Q = np.arange(1, 10)/10
HALF = 120.                                            # 历史的权重每 120 天减半
WB, WB_EVENT = .2, .5                                  # base 的份额：平时，大震之后
DAY = (.2, .05)                                        # 昨天偏高偏低，明天、后天留下多少（对数）
AFTER = (.4, .35, .3, .25, .2, .17, .15)               # 大震超出门槛的部分（对数），之后各天留下多少


def _background(v, w):
    """加权的历史分布，在平方根尺度上稍微磨平，取九个分位数"""
    r = np.sqrt(v); s = max(.2, .02*np.sqrt(np.median(v)))
    g = np.linspace(0, r.max()+1, 800)
    F = (w*ndtr((g[:, None]-r)/s)).sum(1)/w.sum()
    return np.interp(Q, F, g)**2


def _mine(y, H, b):
    y = np.asarray(y, float); ok = np.isfinite(y); n = len(y)
    if ok.sum() < 28: return b
    w = .5**((n-1-np.flatnonzero(ok))/HALF); v = y[ok]
    q = _background(v, w); med = max(q[4], 1.)
    z = np.log(np.maximum(np.where(ok, y, 1.), .7)/med)  # 缺的日子多半是 0 次
    shift = np.full(H, .1*np.mean(np.clip(z[-21:], -.8, .8)))
    k = min(H, len(DAY)); shift[:k] += np.array(DAY[:k])*np.clip(z[-1], -.7, .7)
    gate = med+2.5*np.sqrt(1.3*med)                    # 平常的随机起伏很少越过这里
    u = np.exp(z[-2:])*med; x = max(0., np.log(max(u[-1], np.sqrt(u[0]*u[1]))/gate))
    a = np.array([AFTER[min(h, len(AFTER)-1)] for h in range(H)])
    q = q[:, None]*np.exp(shift+a*x)
    wb = WB+(WB_EVENT-WB)*min(1., x/.4)
    q = (1-wb)*q+wb*b
    return np.maximum(np.round(q), min(1., v.min()))   # 次数是整数


def predict(y, H, m, freq, start, name):
    b = np.asarray(B.base(y, H, m, freq, start, name), float)
    try:
        q = np.sort(_mine(y, H, b), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return b
