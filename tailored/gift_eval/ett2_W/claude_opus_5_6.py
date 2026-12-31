"""ett2 周合计：base 外面加四样东西：油温的年周期、卡死段清洗、春节、冷暖季负荷。"""
import datetime as dt, numpy as np, base

CNY = [dt.date(2017, 1, 28), dt.date(2018, 2, 16), dt.date(2019, 2, 5)]   # 公历上的春节


def air(d):
    """华东常年气温（摄氏度），一月下旬最冷、七月下旬最热"""
    return 16-12.5*np.cos(2*np.pi*(d.timetuple().tm_yday-22)/365.25)


def clean(y):
    """早已结束的离谱段（表计卡死、满量程）换成两边的平常水平；还没结束的不动"""
    x = y.copy(); n = len(x)
    if n < 16: return x
    bad = np.zeros(n, bool)
    for i in range(n):
        w = y[max(0, i-13):i+14]; c = np.nanmedian(w); s = 1.4826*np.nanmedian(np.abs(w-c)); bad[i] = np.abs(y[i]-c) > 5*s+.02*abs(c)
    if bad[-3:].any() or bad.mean() > .25 or not bad.any(): return x
    x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), y[~bad]); return x


def effect(mid):
    """有功负荷的对数偏离：春节前后停工，加上盛夏制冷和冬天取暖"""
    k = min(((mid-c).days for c in CNY), key=abs)              # 这一周的中点离初一几天
    e = -.11 if -3 <= k <= 5 else -.06 if -10 <= k <= 14 else 0.
    t = air(mid); return e+.02*max(t-25, 0)+.008*max(11-t, 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); b = lambda v: base.base(v, H, m, freq, start, name)
    try:
        n = len(y); day = [(start+dt.timedelta(7*i-3)).date() for i in range(-n, H)]      # 标签是一周的末尾，取中点
        if name == 'oil temperature':
            c = np.array([air(d)-16 for d in day]); h = c[:n]; g = np.isfinite(y); u = h[g]-h[g].mean()
            a = (u@y[g]/672+1.1*1500)/(u@u+1500)*672           # 油温随气温的倍数；一周是 672 个刻钟的合计；历史短时靠近 1.1
            q = b(y-a*(h-c[n]))+a*(c[n:]-c[n])
        else:
            z = clean(y) if name in ('middle useful load', 'low useless load') else y; e = np.zeros(n+H)
            if name in ('high useful load', 'middle useful load'): e = np.array([effect(d) for d in day]); e -= e[n]
            q = b(z*np.exp(-e[:n]))*np.exp(e[n:])
        q = np.sort(q, 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return b(y)
