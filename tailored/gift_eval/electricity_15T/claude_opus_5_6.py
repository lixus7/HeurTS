import datetime as dt
import numpy as np
from scipy.interpolate import PchipInterpolator
import base

# 手写的常识：开着空调和冷柜的商店，用电八月最高、入冬最低（八月 = 1），从七月到次年一月的月中水平
SHOP = np.log([1.0, 1.0, .95, .87, .80, .79, .78])
LAG = 4.                                          # LAG: 底子的水平是过去几天的，平均旧了四天
RUSH = 1.06                                       # 圣诞前后：商店加班加点；通用年历以为 26 日以后要降，其实天天开门的不降


def weekly(y, slot, wd):
    """最近四周：每天的均值、每个钟头的中位数、周日比平日"""
    x = y[len(y)-slot-96*28:len(y)-slot]
    if len(y) < slot+96*28 or np.isfinite(x).mean() < .9: return None
    x = x.reshape(28, 96); d = np.nanmean(x, 1); w = (np.arange(28)+wd) % 7        # 28 天前和今天同一个星期几
    return d, np.nanmedian(x, 0).reshape(24, 4).mean(1), np.nanmean(d[w == 6])/max(np.nanmean(d[w < 5]), 1e-9)


def shop(y, s0):
    """像不像商店：夜里低、白天平、晚上不冲高、周日照开、周周一样"""
    a = weekly(y, *s0)
    if a is None: return False
    d, p, sun = a; mid = p[11:20].mean()
    return bool(mid > 0 and p[2:5].mean() < .62*mid and .78 < sun < 1.25 and p[19:21].mean() < 1.25*p[14:17].mean() and p[10:20].min() > .4*p[10:20].max() and np.nanmedian(np.abs(d[7:]-d[:-7])) < .15*np.nanmean(d))


def season(t):
    """t: 日期（天，datetime 序列）的对数水平"""
    x = np.array([(a.month-7)+(a.day-15)/30.5+(12 if a.month < 4 else 0) for a in t]); return PchipInterpolator(np.arange(7), SHOP)(np.clip(x, 0, 6))


def closed(q, night, keep):
    """关门：白天高出夜里的那部分只留 keep；也可能照开，所以上面留得宽"""
    z = np.linspace(-1, 1, 9)[:, None]; r = np.maximum(q[4]-night, 0); up = np.where(z > 0, .45*z*z, .1*z)
    return np.where(r > 0, night*(1+.1*z)+r*np.clip(keep+up*(1-keep), 0, 1), q)


def adjust(q, y, H, start, name):
    T = [start+dt.timedelta(minutes=15*i) for i in range(H)]
    slot = np.array([t.hour*4+t.minute//15 for t in T]); md = np.array([t.month*100+t.day for t in T])
    s0 = (slot[0], start.weekday()); s = shop(y, s0); a = weekly(y, *s0)
    if a is not None and a[2] > .78 and name != 'MT_370':
        m0 = start.month*100+start.day               # 起点已经在这几天里的，水平里已经有了，不再加
        q = q*np.where((md >= 1226) & (md <= 1231) & (m0 < 1226) | s & (md >= 1222) & (md <= 1224) & (m0 < 1222), RUSH, 1.)
    if s:
        if a[2] > .93: q = q*np.exp(season(T)-season([start-dt.timedelta(LAG)]))      # 周日短开的店不像这条曲线，只管它圣诞关门
        x = y[-96*14-slot[0]:len(y)-slot[0]].reshape(14, 96); night = np.nanmedian(x[:, 8:20])
        for d, a, b, k in ((1224, 72, 80, .5), (1224, 80, 96, .1), (1225, 0, 24, .5), (1225, 24, 96, .1), (1231, 78, 96, .3), (101, 24, 96, .1)):
            g = (md == d) & (slot >= a) & (slot < b)
            if g.any(): q[:, g] = closed(q[:, g], night, k)
    if name == 'MT_370':
        for d, k in ((1224, .55), (1225, .4), (1226, .7)): q[:, md == d] *= k
    else: q = clock(q, T)
    return q


def clock(q, T):
    for i, t in enumerate(T):                        # 十月最后一个周日拨钟，一点那四格记了两小时的电（MT_370 去年没有这样）
        if t.month == 10 and t.day > 24 and t.weekday() == 6 and t.hour == 1: q[:, i] *= 2
    return q


def unclock(y, start):
    """历史里十月末那四格（两小时记在一起）除以二，免得带进后面几夜"""
    d = dt.datetime(start.year, 10, 31); d -= dt.timedelta((d.weekday()+1) % 7); k = len(y)-int((start-d).total_seconds()//900)+4
    if 4 <= k <= len(y)-8:
        a = np.nanmean(y[k:k+4]); b = np.nanmean(np.r_[y[k-4:k], y[k+4:k+8]])
        if a > 1.5*b > 0: y = y.copy(); y[k:k+4] /= 2
    return y


def predict(y, H, m, freq, start, name):
    try: y = unclock(np.asarray(y, float), start)
    except Exception: pass
    b = base.base(y, H, m, freq, start, name)
    try:
        q = np.sort(adjust(b.copy(), np.asarray(y, float), H, start, name), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
