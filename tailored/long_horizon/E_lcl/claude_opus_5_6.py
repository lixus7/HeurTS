"""伦敦单户用电。时间戳其实是 UTC，人按当地钟过日子：历史和预测都先搬到当地钟上，再交给 base，最后搬回来。
然后往“有人在家的日子的平均日形状”和中位数各靠一点。"""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import base

Z = ZoneInfo('Europe/London')
OCC, MED = .2, .3          # 往日形状、往中位数各靠多少


def offsets(start, a, b):
    """当地钟比索引（UTC）快几个小时"""
    return np.array([int((start+dt.timedelta(hours=i)).replace(tzinfo=dt.timezone.utc).astimezone(Z).utcoffset().total_seconds()//3600) for i in range(a, b)])


def to_wall(y, d):
    """d：每一步比起点那时的钟快几小时。撞在一起的取平均，空出来的用隔天同一时刻补"""
    n = len(y); j = np.arange(n)+d; k = (j >= 0) & (j < n); s = np.zeros(n); c = np.zeros(n)
    np.add.at(s, j[k], y[k]); np.add.at(c, j[k], 1); x = s/np.maximum(c, 1)
    for i in np.flatnonzero(c == 0): x[i] = x[i+24] if i+24 < n else x[i-24]
    return x


def occupied(y, H, start):
    """有人在家的日子的平均日形状，周末和平日各自往总平均收缩"""
    N = len(y)//24; c = y[-N*24:].reshape(N, 24); s = np.sort(c, 1); x = s[:, -6:].mean(1)-np.median(s[:, :6])
    away = x < .25*np.median(np.sort(x)[-(2*N//3):]); ok = ~away if (~away).sum() >= 5 else np.ones(N, bool)
    we = np.array([(start+dt.timedelta(days=i)).weekday() > 4 for i in range(-N, H//24+1)]); m = c[ok].mean(0)
    p = [(c[ok & (we[:N] == k)].sum(0)+3*m)/((ok & (we[:N] == k)).sum()+3) for k in (False, True)]
    return np.concatenate([p[int(k)] for k in we[N:]])[:H], away


def _predict(y, H, m, freq, start, name):
    n = len(y); o = offsets(start, -n, H); d = o-o[n]; move = d.any(); x = y
    if move: x = to_wall(y, d[:n])
    q = base.base(x, H, m, freq, start, name)
    if n >= 240:
        p, away = occupied(x, H, start)
        if not away[-4:].all():                                    # 人已经出门好几天：听 base 的
            q = q+OCC*(p-q.mean(0))+MED*(q[4]-q.mean(0))
    if move:
        j = np.arange(H)+d[n:]; q = q[:, np.maximum(np.where(j >= H, j-24, j), 0)]
    return np.sort(np.maximum(q, 0), 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = _predict(y, H, m, freq, start, name)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
