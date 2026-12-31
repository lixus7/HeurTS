"""阿拉巴马光伏：出力 = 晴空曲线(太阳几何) × 晴空指数。晴空指数的分布从历史里太阳高度、赤纬相近的日子现算，再和 base 混合。"""
import datetime as dt, warnings
import numpy as np
import base
Q = np.arange(1, 10)/10
LAT, LON = 32.8, -86.8                             # 州中心
S_DEC, W_REC, TAU, FLAT = 8., .6, 45., .15         # 日子的权重：赤纬差(度)、最近的加权、衰减天数、人人有份
S_ELEV, NB = .07, .5                               # 太阳高度(压缩后)要相近；前后一小时算半份
CLIP = .65                                         # 跟踪式电站逆变器限幅（占垂直受光满值）
P_BW, P_FLOOR = .12, .05                           # 第一天：昨天阴晴相近的日子权重大
W1, W2, W3 = .8, .6, .75                           # 晴空模型的份量：第 1 天、第 2 天、以后


def sun(t):                                        # t: 自 1 月 1 日 0 点起的小时（UTC-6）-> 赤纬、高度正弦、东、南
    g = 2*np.pi*(t/24-80)/365.25; dec = np.deg2rad(23.44)*np.sin(g)       # 教科书上的赤纬和时差（分钟）
    eq = (9.87*np.sin(2*g)-7.53*np.cos(g)-1.5*np.sin(g))/60
    a = np.deg2rad(15*(t % 24+(LON+90)/15+eq-12)); la = np.deg2rad(LAT)
    return dec, np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a), -np.cos(dec)*np.sin(a), np.cos(dec)*np.cos(a)*np.sin(la)-np.sin(dec)*np.cos(la)


def clear(t, tilt):                                # 晴空下的相对出力；tilt=None 是单轴跟踪
    o = 0
    for f in (.1, .3, .5, .7, .9):
        _, z, e, s = sun(t+f); p = np.maximum(z, 0)
        b = np.hypot(z, e) if tilt is None else np.maximum(z*np.cos(tilt)+s*np.sin(tilt), 0)
        o = o+np.where(z > 0, np.exp(-.13/(p+.03)**.8)*b+.1*p**.6, 0)/5
    return np.minimum(o, CLIP) if tilt is None else o


def fit(y, t):                                     # 选装法（跟踪或几种倾角）和容量：最贴上包络的那个
    best = None; k = ((t//24) % 4 == 0) & np.isfinite(y); u, v = t[k], y[k]
    for tilt in (None, 0., .3, .45, .6):
        c = clear(u, tilt); g = c > .05; a = np.quantile(v[g]/c[g], .93); e = v[g]-a*c[g]
        s = np.mean(np.maximum(.93*e, (.93-1)*e))/a
        if best is None or s < best[0]: best = (s, tilt, a)
    return best[1:]


def clim(y, H, start):
    n = len(y); t = (start-dt.datetime(start.year, 1, 1)).total_seconds()/3600+np.arange(-n, H)
    tilt, a = fit(y, t[:n]); c = clear(t, tilt)*a; cf = c[n:]; ch = c[:n]
    k = np.minimum(np.where(ch > .004*a, y/np.maximum(ch, 1e-9), np.nan), 1.6)
    hod = np.round(t).astype(int) % 24; day = np.floor(t/24+1e-6).astype(int); d0 = day[0]; day = day-d0; N = day[-1]+1
    dec, z = sun(t+.5)[:2]; z = 1-np.exp(-np.maximum(z, 0)/.2)
    K = np.full((N, 24), np.nan); K[day[:n], hod[:n]] = k; E = np.zeros((N, 24)); E[day, hod] = z; dd = np.zeros(N); dd[day] = np.rad2deg(dec)
    near = lambda A: np.concatenate([A[:, (np.arange(24)+o) % 24] for o in (-1, 0, 1)])
    V, E3 = near(K), near(E); ok = np.isfinite(V); o = np.argsort(V, 0); D = np.arange(N); q = np.zeros((9, H))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); r = np.nanmean(K[:, 9:16], 1)
    f0 = day[n]
    for i in [0, 1]+list(range(3, N-f0+1, 3)):        # 头两天各算一次，以后三天一组用中间那天的权重
        d = min(f0+i, N-1); I = np.flatnonzero((day[n:] == d if i < 2 else abs(day[n:]-f0-i) < 2) & (day[n:] >= f0+min(i, 2)) & (cf > 0))
        w = np.exp(-.5*((dd-dd[d])/S_DEC)**2)+W_REC*np.exp(-np.abs(d-D)/TAU)+FLAT
        L = d-f0+1
        if L < 3 and f0 > 0 and np.isfinite(r[f0-1]):
            w = w*(np.nan_to_num(np.exp(-.5*((np.r_[np.full(L, np.nan), r[:-L]]-r[f0-1])/P_BW)**2))+P_FLOOR*L)
        W = np.concatenate([NB*w, w, NB*w])[:, None]*ok
        for h in np.unique(hod[n+I]):
            j = I[hod[n+I] == h]; b = o[:, h]; x = W[b, h]*np.exp(-.5*((E3[b, h]-E[day[n+j], h].mean())/S_ELEV)**2); g = x > 1e-9
            if g.sum() < 20: q[:, j] = np.outer(Q, cf[j]); continue
            x = x[g]; q[:, j] = np.outer(np.interp(Q, (np.cumsum(x)-.5*x)/x.sum(), V[b, h][g]), cf[j])
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if len(y) < 24*60: return b
        q = clim(y, H, start); l = np.arange(H)//24
        w = np.where(l == 0, W1, np.where(l == 1, W2, W3))
        q = np.sort(np.clip(w*q+(1-w)*b, 0, np.nanmax(y)), 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
