"""读数有顶有底、有刻度。放在最后一步：q = snap(q, y)。q 是 9×H 分位数，y 是历史（可含缺失）。只用 NumPy。
① 历史的最高值碰到过十次以上（比如负载到 100 就封顶），预测不越过它；最低值同理。
② 绝大多数读数都落在同一把尺子的刻度上，而且平时一步只动几格，预测就取到最近的刻度。"""
import numpy as np


def snap(q, y, times=10, cells=3.):
    q = np.asarray(q, float); c = np.asarray(y, float); c = c[np.isfinite(c)][-8192:]
    if len(c) < 8 or c.max() <= c.min(): return q
    hi, lo = c.max(), c.min(); e = 1e-9*(abs(hi)+abs(lo)+1)
    if np.sum(c >= hi-e) >= times: q = np.minimum(q, hi)
    if np.sum(c <= lo+e) >= times: q = np.maximum(q, lo)
    c = c[-2048:]; u = np.unique(c); d = np.diff(u); d = d[d > e]
    if not len(d): return q
    g = d[d >= np.quantile(d, .1)*.999].min(); r = (c-u[0])/g
    if np.mean(np.abs(r-np.rint(r)) < 1e-3) < .98 or np.median(np.abs(np.diff(c))) > cells*g: return q
    return np.rint((q-u[0])/g)*g+u[0]
