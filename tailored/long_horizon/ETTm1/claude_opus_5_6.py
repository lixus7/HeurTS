"""ETTm1：base 之上三处改动：31 号整天冻结；历史里的冻结日剪掉再预测一次；水平（和高、中压有功的日形）往近一周的平均靠。"""
import datetime as dt
import numpy as np
import base

PULL = {'high useful load': .3, 'middle useful load': .3, 'high useless load': .3, 'middle useless load': .2,
        'low useful load': .3, 'low useless load': 0., 'oil temperature': .4}      # 水平往近一周平均靠多少
SHAPE = {'high useful load': .3, 'middle useful load': .3}                         # 光伏日形往近一周平均日形靠多少
NEAR = 288                                                                         # 冻结日过去三天以内才值得剪掉重算
SLOW = ('oil temperature',)                                                        # 油温走得慢，平一天不算反常，不剪
TAU = 1.                                                                           # 天，靠过去的快慢


def on31(start, a, b):
    """第 a..b-1 步（0 是预测第一步）是不是在 31 号"""
    s0 = start.hour*4+start.minute//15
    d = (np.arange(a, b)+s0)//96
    day0 = dt.datetime(start.year, start.month, start.day)
    u = np.arange(d[0], d[-1]+1)
    return np.array([(day0+dt.timedelta(int(x))).day == 31 for x in u])[d-d[0]]


def stuck(y, k=48):
    """连续 k 步以上一动不动的地方（停摆、冻结）"""
    c = np.r_[0, np.flatnonzero(np.diff(y) != 0)+1, len(y)]
    n = np.diff(c)
    return np.repeat(n >= k, n)


def daymean(p):
    v = np.convolve(np.pad(p, (48, 47), 'edge'), np.ones(96)/96, 'valid')
    if len(p) >= 96: v[:48] = p[:96].mean(); v[-48:] = p[-96:].mean()
    return v


def adjust(q, y, bad, H, name):
    """整体平移每一步的分位数，宽度不动"""
    w, s = PULL.get(name, 0.), SHAPE.get(name, 0.)
    n = min(len(y)//96, 7)*96
    x = np.where(bad, np.nan, y)[-n:].reshape(-1, 96)
    ok = np.isfinite(x).sum(0)
    if n < 288 or ok.min() < 2: return q
    p = q.mean(0); prof = np.nanmean(x, 0); lv = daymean(p); d = np.zeros(H)
    d += w*(1-np.exp(-np.arange(H)/96/TAU))*(prof.mean()-lv)
    if s:
        f = np.mean([np.roll(prof, i) for i in range(-2, 3)], 0)-prof.mean()
        d += s*(lv+np.tile(f, H//96+1)[:H]-p)
    return q+d


def work(y, H, m, freq, start, name):
    y = np.asarray(y, float); n = len(y)
    q = base.base(y, H, m, freq, start, name)
    past = on31(start, -n, 0); fut = on31(start, 0, H); rule = True
    if past.any():
        i = np.flatnonzero(past)
        rule = bool(np.ptp(y[i]) == 0)                     # 历史里的 31 号真的冻着才信这条规律
        if rule and n-len(i) >= 480 and n-1-i[-1] < NEAR and name not in SLOW:
            if past[-1]: z = y.copy(); z[i] = y[i-96]      # 起点就在 31 号：用前一天顶上，时刻才对得齐
            else: z = y[~past]
            q = (q+base.base(z, H, m, freq, start, name))/2
    q = adjust(q, y, stuck(y) | (past if rule else False), H, name)
    if rule and fut.any():
        i = np.flatnonzero(fut)
        if i[0] == 0: q[:, i[i < 96]] = y[-1]; i = i[i >= 96]
        if len(i): q[:, i] = q[:, max(i[0]-4, 0):i[0]].mean(1)[:, None]      # 冻在 30 号最后的数上
    return np.sort(q, 0)


def predict(y, H, m, freq, start, name):
    try:
        q = work(y, H, m, freq, start, name)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
