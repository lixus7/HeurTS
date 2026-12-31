"""德国伽马剂量率（日均值）。底子是 base.base，外加四处小改：
1 雨后尖峰：雨把氡子体冲到地面，半衰期只有二三十分钟，次日就没了；base 仍留着一部分，再退一点。
2 远端往近六周中位数收：各站的本底很稳，几天的高低留不到一周以后。
3 分布略放宽，下侧多一点：雨后湿土、积雪挡住地面辐射，水平会低于近期。
4 读数只有 1 nSv/h 的整数刻度，分位数取到刻度上（刻度从历史里现认）。"""
import numpy as np
import base

SPIKE, FAR, LOW, UP = .3, .3, 1.1, 1.05


def adjust(q, y):
    H = q.shape[1]; y = np.asarray(y, float); g = np.isfinite(y)
    if g.sum() < 30 or not g[-7:].any(): return q
    x = np.interp(np.arange(len(y)), np.flatnonzero(g), y[g])
    h = np.arange(H)
    s = 1.5*np.median(np.abs(np.diff(x[-60:])))                     # 平常一天的起伏
    d = x[-1]-np.median(x[-8:-1]) if g[-1] else 0.
    d = min(max(d-s, 0.), 8*s)                                      # 只管明显的尖峰
    mid = q[4]-SPIKE*d*np.where(h == 0, .6, 1.)
    mid = mid+FAR*np.minimum(h/6, 1)*(np.median(y[g][-42:])-mid)
    z = q-q[4]
    r = np.sort(mid+np.where(z < 0, LOW, UP)*z, 0)
    v = y[g][-60:]*1000
    if np.mean(np.abs(v-np.round(v)) < .01) > .95: r = np.round(r*1000)/1000
    return np.maximum(r, 0)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        r = adjust(np.asarray(q, float), y)
        if r.shape == q.shape and np.isfinite(r).all(): return r
    except Exception:
        pass
    return q
