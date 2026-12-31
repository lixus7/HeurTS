"""ett2/D：油温补上按“日总和”单位的年周期；四条负荷向最近十天的水平收一点；遮掉早已结束的表计卡死段。出错退回 base。"""
import datetime as dt
import numpy as np
import base

AMP, PEAK = 1400., 206        # 油温年振幅（约 14.6 度 x 一天 96 个读数）；最热在 7 月 25 日前后
PHI, MIX = .8, .5             # 油温距平每天留八成；和 base 各占一半
PULL, DAYS = .3, 10           # 负荷向最近 10 天中位数收三成
ANCHOR = ('high useful load', 'high useless load', 'middle useful load', 'middle useless load')
FROZEN = ('middle useful load', 'low useless load')


def season(start, n, H):
    d = np.array([(start+dt.timedelta(i)).timetuple().tm_yday for i in range(-n, H)], float)
    return AMP*np.cos(2*np.pi*(d-PEAK)/365.25)


def unfreeze(y):
    """连续 5 天以上一模一样的非零值是表卡住了；已经结束的遮成 nan，还卡着的不动。"""
    y = y.copy(); n = len(y); i = 0
    while i < n:
        j = i
        while j+1 < n and y[j+1] == y[i]: j += 1
        if j-i >= 4 and y[i] != 0 and j < n-1: y[i:j+1] = np.nan
        i = j+1
    return y


def oil(y, H, m, freq, start, name):
    n = len(y); s = season(start, n, H); z = y-s[:n]
    q = base.base(z, H, m, freq, start, name)+s[n:]
    g = z[np.isfinite(z)]; mu = g[-365:].mean()
    mid = s[n:]+mu+(g[-1]-mu)*PHI**np.arange(1, H+1)
    return q+MIX*(mid-q[4])


def load(y, H, m, freq, start, name):
    q = base.base(unfreeze(y) if name in FROZEN else y, H, m, freq, start, name)
    if name in ANCHOR:
        g = y[np.isfinite(y)]
        q = q+PULL*(np.median(g[-DAYS:])-q[4])
    return q


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = np.sort((oil if name == 'oil temperature' else load)(y, H, m, freq, start, name), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
