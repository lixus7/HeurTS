"""耶拿气象站，日数据。先调 base，再随步数增加向“季节曲线 + 当时历史里的水平和分布”收缩；水汽类序列换算成露点（气温）再预测。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10)/10
# 名字开头 -> 收缩的最大比重（远端）。没列出的（相对湿度、水汽压亏缺）直接用 base
W = {'air pressure': .5, 'air density': .3, 'air temp': .5, 'potential': .5, 'dew': .5, 'logger': .5, 'wind speed': .7, 'maximum wind': .7,
     'wind dir': .8, 'rain': .8, 'duration': .8, 'short': .9, 'photo': .9, 'maximum photo': .9, 'carbon': .8}
# 水汽类：除以这个系数约等于水汽压 mbar（站上气压约 989），再反解成露点或气温
V = {'saturation': (1., 'air temperature (degC)'), 'actual': (1., 'dew point (degC)'), 'specific': (.629, 'dew point (degC)'), 'water vapour conc': (1.011, 'dew point (degC)')}
SWING = .35                                              # 气压、密度的起伏冬大夏小：一月中约 1.35 倍，七月中约 0.65 倍
TAU, MIX, LEAD = 60., .5, 4.                             # 近期权重的衰减天数、近期所占比重、收缩起作用的步数


def pick(d, name): return next((v for k, v in d.items() if name.startswith(k)), None)
def magnus(t): return 6.1094*np.exp(17.625*t/(t+243.04))
def dew(e): u = np.log(np.maximum(e, .3)/6.1094); return 243.04*u/(17.625-u)


def climate(y, H, start, name):
    """去掉季节以后，全年和近两个月的历史各占一半，取加权分位数，再把季节加回去"""
    c = base.CARD[name]; n = len(y); lg = c['scale'] == 'ratio'
    y = y.copy(); a, b, d = np.nanpercentile(y, [10, 50, 90]); y[np.abs(y-b) > 12*(d-a)] = np.nan      # 混进 -9999 的坏日子
    doy = (start-dt.datetime(start.year, 1, 1)).days+np.arange(-n, H); s = base._A._season(c['months'], doy)
    e = .05*np.nanmean(np.abs(y)) if lg else 0.
    z = (np.log(np.maximum(y, 0)+e) if lg else y)-s[:n]; g = np.isfinite(z)
    w = np.exp(-np.arange(n, 0, -1)/TAU)[g]; w = MIX*w/w.sum()+(1-MIX)/g.sum(); z = z[g]
    k = 1+(SWING if name.startswith(('air pressure', 'air density')) else 0)*np.cos(2*np.pi*(doy-15)/365.25)

    def quant(x):
        o = np.argsort(x); p = np.cumsum(w[o]); return np.interp(Q, p-w[o]/2, x[o])
    m = quant(z)[4]; q = m+quant((z-m)/k[:n][g])[:, None]*k[n:]+s[n:]
    return np.maximum(np.exp(q)-e, 0) if lg else q


def shrink(y, H, m, freq, start, name, w):
    q = base.base(y, H, m, freq, start, name)
    v = w*(1-np.exp(-(np.arange(H)+.5)/LEAD))
    return (1-v)*q+v*climate(y, H, start, name)


def adjust(y, H, m, freq, start, name):
    t = pick(V, name)
    if t: return magnus(shrink(dew(y/t[0]), H, m, freq, start, t[1], .5))*t[0]
    w = pick(W, name)
    return shrink(y, H, m, freq, start, name, w) if w else base.base(y, H, m, freq, start, name)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        with np.errstate(all='ignore'): q = np.asarray(adjust(y, H, m, freq, start, name), float)
        if q.shape != (9, H) or not np.isfinite(q).all(): raise ValueError
    except Exception:
        q = base.base(y, H, m, freq, start, name)
    if '(degC)' not in name: q = np.maximum(q, 0)        # 除了温度都不会是负的
    if name.startswith('relative'): q = np.minimum(q, 100)
    return np.sort(q, 0)
