import datetime as dt
import numpy as np
import base


def days(start, a, b):
    """第 a..b-1 步（0 是起点）各是几号"""
    return np.array([(start+dt.timedelta(hours=h)).day for h in range(a, b)])


def repair(y, start):
    """31 号和长时间一动不动的读数都是补上去的假数：换成前一天慢慢过渡到后一天的样子"""
    y = np.array(y, float); n = len(y)
    s = np.flatnonzero(np.r_[True, np.diff(y) != 0]); L = np.diff(np.r_[s, n])
    bad = np.repeat(L >= 20, L) | (days(start, -n, 0) == 31)
    e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0])); z = y.copy()
    for a, b in zip(e[::2], e[1::2]):
        i = np.arange(a, b); l = a-24+(i-a) % 24; r = b+(i-b) % 24
        L_ok = a >= 24; R_ok = b+24 <= n
        if not (L_ok or R_ok): continue
        w = (i-a+.5)/(b-a) if L_ok and R_ok else np.full(b-a, 0. if L_ok else 1.)
        z[i] = (1-w)*y[l if L_ok else r]+w*y[r if R_ok else l]
    return z


def hold(q, y, start):
    """要预测的 31 号：整天等于 30 号最后的读数"""
    q = q.copy(); last = np.repeat(float(y[np.isfinite(y)][-1]), 9)
    for h, d in enumerate(days(start, 0, q.shape[1])):
        if d == 31: q[:, h] = last
        else: last = q[:, h].copy()
    return q


def warm(start, a, b):
    """气温一年的起伏：一月下旬最冷，-1 到 1"""
    d = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.arange(a, b)/24
    return -np.cos(2*np.pi*(d-22)/365.25)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        z = repair(y, start); s = np.zeros(len(y)+H)
        # 小时值是四个刻钟之和，油温的单位其实是 4 倍摄氏度；年历按摄氏度只加了 ±7.4，这里补上其余的 ±20
        if name == 'oil temperature': s = 20*warm(start, -len(y), H); s = s-s[len(y)]
        q = base.base(z-s[:len(y)], H, m, freq, start, name)+s[len(y):]
        q = hold(q, y, start)
        if q.shape == (9, H) and np.isfinite(q).all(): return np.sort(q, 0)
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
