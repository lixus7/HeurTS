"""美国每月出生数：月总数 = 有效工作日数 x 每日水平。去掉月历后，用 近期水平 + 近三年季节形状 + 打折的趋势，再与 base 混合。"""
import datetime as dt
import numpy as np
import base

SAT, SUN, HOL = .16, .22, .15          # 周六、周日、平日里的节假日比普通平日大约少生的比例
YEARS, HALF, TREND, DAMP = 3, 1.5, .2, .9   # 季节用几年；水平权重的半衰期（月）；趋势打折；每月衰减
MIX, WIDTH = .75, .75                  # 自己这份的权重；区间宽度相对 base


def nth(Y, M, w, k):
    d = dt.date(Y, M, 1)
    return d+dt.timedelta((w-d.weekday()) % 7+7*(k-1))


def effective_days(Y, M):
    a = dt.date(Y, M, 1); n = (dt.date(Y+M//12, M % 12+1, 1)-a).days
    w = [(a+dt.timedelta(i)).weekday() for i in range(n)]
    may = dt.date(Y, 5, 31)
    hol = [dt.date(Y, 1, 1), may-dt.timedelta(may.weekday()), dt.date(Y, 7, 4), nth(Y, 9, 0, 1), nth(Y, 11, 3, 4), dt.date(Y, 12, 25)]
    return n-SAT*w.count(5)-SUN*w.count(6)-HOL*sum(h.month == M and h.weekday() < 5 for h in hol)


def own(y, H, start):
    n = len(y); k0 = start.year*12+start.month-1
    e = np.log([effective_days(k//12, k % 12+1) for k in range(k0-n, k0+H)])
    z = np.log(y)-e[:n]
    c = np.convolve(z, np.r_[.5, np.ones(11), .5]/12, 'valid')       # 十二个月的中心平均
    d = np.full(n+(-n) % 12, np.nan); d[6:n-6] = z[6:n-6]-c
    s = np.array([v[np.isfinite(v)][-YEARS:].mean() for v in d.reshape(-1, 12).T]); s -= s.mean()
    r = z-s[np.arange(n) % 12]                                       # 去掉月历和季节后的水平
    lag = np.arange(12); w = .5**(lag/HALF); w /= w.sum()
    growth = (r[-6:].mean()-r[-18:-12].mean())/12
    trend = TREND*growth*(lag@w+np.cumsum(DAMP**np.arange(1, H+1)))
    return np.exp(r[-12:][::-1]@w+trend+s[(n+np.arange(H)) % 12]+e[n:])


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)
        if len(x) < 48 or not np.isfinite(x).all() or (x <= 0).any(): return q
        p = MIX*own(x, H, start)+(1-MIX)*q[4]
        out = np.sort(p*(1+WIDTH*(q/q[4]-1)), 0)
        return out if out.shape == q.shape and np.isfinite(out).all() else q
    except Exception:
        return q
