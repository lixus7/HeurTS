"""安大略分区用电：把“太阳”从历史里拿掉（光伏压低的白天用电、天黑开灯），交给 base，再按要预测那几天的太阳放回去；
中位数再和一个长窗口的钟点平均对半混合：每天的云和天气是随机的，多看几周比紧跟最近几天稳。"""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import base

LL = dict(Bruce=(44.3, -81.4), East=(44.5, -76.3), Essa=(44.4, -79.8), Niagara=(43., -79.2), Northeast=(47., -81.5),
          Northwest=(49., -90.), Ottawa=(45.4, -75.7), Southwest=(43.3, -80.6), Toronto=(43.7, -79.4), West=(42.4, -82.3))
TZ = ZoneInfo('America/Toronto'); UTC = ZoneInfo('UTC')
DARK_PM, DARK_AM = .035, .02          # 天全黑比天亮多用的电（占平均用电的比例），傍晚、清晨
GAIN = .8                             # 光伏改动的力度
MIX = .5                              # 长窗口平均占的份量


def sun(start, a, b, lat, lon):
    """起点前后第 a..b-1 个小时：朝南 30 度光伏板的晴天出力（乘上各月云量），和天黑的程度 0..1。start 是 UTC"""
    P = D = 0.; doy0 = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400
    for f in (1/6, .5, 5/6):
        t = doy0+(np.arange(a, b)+f)/24; g = 2*np.pi*(t-1)/365.25; hr = (t % 1)*24
        dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)
        eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
        h = np.deg2rad(15*(hr+lon/15+eq-12)); la, lb = np.deg2rad(lat), np.deg2rad(lat-30)
        s = np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(h); c = np.sin(lb)*np.sin(dec)+np.cos(lb)*np.cos(dec)*np.cos(h)
        u = np.maximum(s, .02); beam = np.where(s > 0, .7**(u**-.678), 0.)
        P = P+np.where(s > 0, 1.1*beam*np.maximum(c, 0)+.12*np.sqrt(u), 0.)/3
        D = D+1/(1+np.exp(np.clip(np.rad2deg(np.arcsin(np.clip(s, -1, 1)))/2.5, -50, 50)))/3
    cloud = np.interp(doy0+np.arange(a, b)/24, [258, 288, 319, 349, 380], [1.1, 1., .8, .7, .75])     # 十一、十二月比十月阴得多
    return P*cloud, D


def local(start, a, b):
    t = [(start+dt.timedelta(hours=int(i))).replace(tzinfo=UTC).astimezone(TZ) for i in range(a, b)]
    return np.array([x.hour for x in t]), np.array([x.toordinal() for x in t]), np.array([x.weekday() for x in t])


def solar_size(y, P, hr, day, wd):
    """光伏把这个区的用电压低多少：最阴的日子比平均日子高出多少（扣掉夜里同样算法得到的普通起伏）。每单位 P 的兆瓦数"""
    n = len(y); k = slice(max(0, n-56*24), n); y, P, hr, day, wd = y[k], P[k], hr[k], day[k], wd[k]
    d = day-day.min(); T = np.full((d.max()+1, 24), np.nan); T[d, hr] = y; S = np.full(T.shape, np.nan); S[d, hr] = P
    w = np.zeros(len(T), int); w[d] = wd; r = np.full(T.shape, np.nan)
    for g in (w < 5, w >= 5):
        if g.sum() >= 2: r[g] = T[g]-np.nanmean(T[g], 0)
    mid, night = np.arange(10, 16), np.r_[20:24, 0:5]
    up = np.nanquantile(r, .92, axis=0); return max(0., up[mid].mean()-up[night].mean())/np.nanmean(S[:, mid])


def effect(y, H, start, name):
    n = len(y); P, D = sun(start, -n, H, *LL[name]); hr, day, wd = local(start, -n, H); lev = np.nanmean(y[-28*24:])
    g = solar_size(y, P[:n], hr[:n], day[:n], wd[:n]) if GAIN else 0.
    return -GAIN*g*P+lev*D*np.where(hr >= 12, DARK_PM, np.where(hr >= 4, DARK_AM, 0.))+lev*DARK_AM*(hr < 4), g/lev


def longrun(z, hr, day, wd, n, H, name, hl=14., rho=.5, k0=3.):
    """去掉太阳和季节以后：平日/周末各自的钟点平均（近的重一点），星期几的差别收缩着加，再加最近两天水平的偏离，逐日淡出"""
    card = base.CARD[name]['days']; P = np.where(wd >= 5, 1., 0.); f = np.zeros(n+H)
    for d in np.unique(day):
        c = card.get(dt.date.fromordinal(int(d)))
        if c is not None: k = day == d; P[k] = max(P[k][0], min(1., c[0].sum()*1.15)); f[k] = c[1]
    x = z*np.exp(-f[:n]); w = .5**((day[n-1]-day[:n])/hl)*np.isfinite(x); x = np.where(np.isfinite(x), x, 0.)
    M = np.zeros((2, 24))
    for g in (0, 1):
        for h in range(24):
            k = (hr[:n] == h) & ((P[:n] > .5) == g); M[g, h] = (w[k]*x[k]).sum()/w[k].sum()
    o = M[0, hr]*(1-P)+M[1, hr]*P; r = np.where(w > 0, x-o[:n], 0.)
    for u in range(7):                                                      # 星期几：整天的水平差，按见过几次收缩
        k = (wd[:n] == u) & (P[:n] == (u >= 5)); s = w[k].sum()/24
        if s > 0: o[(wd == u) & (P == (u >= 5))] += (w[k]*r[k]).sum()/24/(s+k0)
    e = x-o[:n]; g = w[-48:] > 0; lead = np.arange(H)/24
    return ((o[n:]+(e[-48:][g].mean() if g.any() else 0.)*rho**(lead+1))*np.exp(f[n:]))


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); n = len(y)
    try:
        e, _ = effect(y, H, start, name)
        q = np.asarray(base.base(y-e[:n], H, m, freq, start, name), float)+e[n:]
        if q.shape != (9, H) or not np.isfinite(q).all(): raise ValueError
    except Exception: return base.base(y, H, m, freq, start, name)
    try:
        hr, day, wd = local(start, -n, H)
        c = base._A._season(base.CARD[name]['months'], (day-dt.date(start.year, 1, 1).toordinal()+1).astype(float)); c = np.exp(c-c[n])
        s = longrun((y-e[:n])/c[:n], hr, day, wd, n, H, name)*c[n:]+e[n:]
        if np.isfinite(s).all() and np.abs(s-q[4]).mean() < .3*np.nanmean(np.abs(y)): q = q+MIX*(s-q[4])
    except Exception: pass
    return np.sort(np.maximum(q, 0.), 0)
