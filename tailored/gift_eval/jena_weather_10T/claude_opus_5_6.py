"""耶拿屋顶气象站，十分钟一步。base 管头几个小时；越往后越向“最近几周、同一时刻、去掉季节之后”的气候分布靠。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10)/10
DAY = 144
LAT, LON = 50.91, 11.57
# 德国中部各月实测辐射相对太阳高度曲线的大致比例（九月到次年一月，常识，手写）：入冬层云多，比几何算出来的还要暗
CLOUD = {9: 1.0, 10: .9, 11: .72, 12: .65, 1: .72}
DAYS = 56
LIGHT = ('short', 'photo', 'maximum photo')
# (名字开头, 最远处气候占的份额, 到一半份额的步数)；最后一行管其余的（温度、水汽、密度、二氧化碳）；气压没有日夜和季节规律，不动
RULE = ((LIGHT, .6, 50), (('rain', 'duration'), .6, 100), (('wind', 'maximum wind'), .5, 150),
        (('relative', 'water vapour pressure deficit'), .3, 200), ('', .5, 200))


def sun(start, a, b):
    """太阳高度（正弦，夜里为零）；start 是 UTC+1 的地方标准时"""
    return base._A._sunlight(start-dt.timedelta(hours=1), 600, np.arange(a, b), LAT, LON)


def cloud(start, idx):
    """月份之间直线过渡的云量系数"""
    d = np.arange(idx[0]//DAY-1, idx[-1]//DAY+2); v = []
    for k in d:
        t = start+dt.timedelta(days=int(k)); f = t.day/30-.5; o = (t+dt.timedelta(days=30 if f > 0 else -30)).month
        a = CLOUD.get(t.month, 1.); v.append(a+(CLOUD.get(o, 1.)-a)*min(abs(f), .5))
    return np.interp(idx/DAY, d, v)


def climate(y, H, start, name, days=DAYS):
    """过去 days 天里同一时刻（前后两小时）的分位数，季节的走势已经扣掉再加回"""
    y = y[-min(len(y)//DAY, days)*DAY:]; n = len(y); g = np.flatnonzero(np.isfinite(y)); y = np.interp(np.arange(n), g, y[g])
    W = n//DAY; idx = np.arange(-n, H); mul, add = 1., 0.; light = name.startswith(LIGHT)
    if light:                                     # 辐射：除以太阳高度，剩下的是天空有多透
        s = sun(start, -n, H); k = (s+.02)*cloud(start, idx); r = np.where(s[:n] > 0, y/k[:n], np.nan); mul = np.where(s[n:] > 0, k[n:], 0.)
    else:
        c = base.CARD[name]; e = base._A._season(c['months'], base._A._doy(start, 600, idx)); e = e-e[n]; ratio = c['scale'] == 'ratio'
        r = y*np.exp(-e[:n]) if ratio else y-e[:n]
        if ratio: mul = np.exp(e[n:])
        else: add = e[n:]
        if not ratio:                             # 日夜起伏随日照变短而变小
            p = r.reshape(W, DAY); p = (p-p.mean(1, keepdims=True)).mean(0); p = np.convolve(np.r_[p[-9:], p, p[:9]], np.ones(19)/19, 'valid')
            E = np.convolve(sun(start, -n-72, H+71), np.ones(DAY)/DAY, 'valid'); p = np.resize(p, n+DAY*(H//DAY+1))[:n+H]*(E/E[:n].mean()-1); r = r-p[:n]; add = add+p[n:]
    z = r.reshape(W, DAY); z = np.sort(np.concatenate([np.roll(z, k, 1) for k in (-12, -6, 0, 6, 12)], 0), 0)       # nan 排到最后
    m = np.maximum(np.isfinite(z).sum(0), 1); k = Q[:, None]*(m-1); f = k.astype(int); j = np.arange(DAY)
    o = z[f, j]+(z[np.minimum(f+1, m-1), j]-z[f, j])*(k-f)
    return np.nan_to_num(o)[:, np.arange(H) % DAY]*mul+add


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    if (y < -900).any() and (y > -900).any(): y = np.where(y < -900, np.nan, y)      # -9999 是缺测
    q = b = base.base(y, H, m, freq, start, name)
    try:
        _, top, half = next(r for r in RULE if name.startswith(r[0]))
        if name.startswith('air pressure') or np.isfinite(y).sum() < 10*DAY: return b
        h = np.arange(1, H+1); w = top*h**2/(h**2+half**2)
        q = (1-w)*b+w*climate(y, H, start, name)
        if np.nanmin(y) >= 0: q = np.maximum(q, 0)
        if name.startswith('relative'): q = np.minimum(q, 100)
        q = np.sort(q, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
