"""耶拿气象站（小时）：先调 base，再按物理常识改。数值都由当时的历史现算，手写的只有下面几个份额。"""
import datetime as dt, numpy as np, base

Q = np.arange(1, 10)/10
LAT, LON = 50.91, 11.57
DAMP = 0.8                       # 日夜温差随白天日照缩小的幂次
TAU = 0.8                        # 气候分布里“季节像不像”的宽度
FAST, SLOW = 1., 6.              # 气候份额升到一半要几天：风、气压快；气温慢，而且头两天不掺（冷暖空气会赖几天）
TEMP = ('air temp', 'potential', 'saturation', 'water vapour pressure deficit', 'air density', 'logger')
TWICE = 0.8                      # 辐射：base 的太阳高度和月份曲线把入冬变暗算了两遍，退掉第二遍的八成（剩两成留给冬天云多）
LIGHT = ('short wave', 'photosyn', 'maximum photo')
CYCLE = TEMP+('relative', 'carbon')
CLIM = {'air pressure': (.6, FAST), 'wind dir': (.6, FAST), 'wind speed': (.5, FAST), 'maximum wind': (.5, FAST), 'carbon': (.3, FAST), **{k: (.4, SLOW) for k in TEMP}}


def doy(start, i): return (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.asarray(i, float)/24


def daylight(start, i):
    """太阳高度角的正弦，夜里为零（时间戳是 UTC+1）"""
    d = doy(start, i)+.5/24; g = 2*np.pi*(d-1)/365.25; la = np.deg2rad(LAT)
    dec = np.deg2rad(-23.44*np.cos(2*np.pi*(d+9)/365.25)); a = np.deg2rad(15*((d % 1)*24-1+LON/15-12))
    return np.maximum(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a), 0)


def quant(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return np.interp(Q*c[-1], c, v[o])


def alike(d, e, lag):
    """一年里的位置像不像：离冬至一样远的日子算一样"""
    p = lambda x: np.cos(2*np.pi*(x-10-lag)/365.25); return np.exp(-.5*((p(d)-p(e))/TAU)**2)+1e-3


def clim(y, H, start, name):
    """气候分布：整份历史里同一钟点（前后一小时），按年历搬到要预测的季节"""
    n = len(y); i = np.arange(-n, 0); d = doy(start, i); hh = (start.hour+i) % 24; g = np.isfinite(y); out = np.empty((9, H))
    c = base.CARD.get(name); s = (lambda x: base._A._season(c['months'], np.atleast_1d(x))) if c else (lambda x: 0*np.atleast_1d(x))
    ratio = bool(c) and c['scale'] == 'ratio'; sd = s(d)
    for a in range(0, H, 120):
        m = np.arange(a, min(a+120, H)); e = float(doy(start, m.mean())); w = alike(d, e, 25); f = s(e)[0]-sd; z = y*np.exp(f) if ratio else y+f
        for h in range(24):
            j = (start.hour+m) % 24 == h
            if j.any(): k = g & (np.minimum((hh-h) % 24, (h-hh) % 24) <= 1); out[:, m[j]] = quant(z[k], w[k])[:, None]
    return out


def damp(q, start):
    """白天越短，日夜起伏越小：把中位数里的日夜形状按日照比例缩放"""
    H = q.shape[1]; s = daylight(start, np.arange(-240, H+24)); E = np.convolve(s, np.ones(24)/24, 'same')
    r = (E[240:240+H]/E[:240].mean())**DAMP; k = np.r_[.5, np.ones(23), .5]/24; v = np.convolve(q[4], k, 'valid'); lev = np.r_[np.full(12, v[0]), v, np.full(12, v[-1])]
    return q+(q[4]-lev)*(r-1)


def rain(y, H, start):
    """雨：多数钟点是零。刚才在不在下，决定后两天；再往后用季节相近的老历史"""
    y = np.maximum(np.nan_to_num(y), 0); n = len(y); k = np.convolve(y > 0, [1, 1, 1])[:n]; s = (k > 0)*1+(k > 2); d = doy(start, np.arange(-n, 0)); out = np.zeros((9, H)); e = [b for b in (0, 1, 2, 3, 6, 12, 24, 48) if b < H]+[H]
    for a, b in zip(e[:-1], e[1:]):
        w = alike(d, float(doy(start, (a+b)/2)), 0); L = (a+1+b)//2 if a < 48 else 0
        j = np.flatnonzero(s[:n-L] == s[-1]) if L else np.arange(n)
        if len(j) < 40: L = 0; j = np.arange(n)
        out[:, a:b] = quant(y[j+L], w[j+L])[:, None]
    return out


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); x = y
    if name.startswith(('wind speed', 'maximum', 'carbon')) and (y < -1).any(): x = np.where(y < -1, np.nan, y)      # -9999 一类的坏读数
    try:
        if np.isfinite(x).sum() > 1000 and np.isfinite(x[-24:]).any(): q = np.asarray(base.base(x, H, m, freq, start, name), float)
        else: q = np.full((9, H), np.nan)
    except Exception: q = np.full((9, H), np.nan)
    if not np.isfinite(q).all(): return base.base(y, H, m, freq, start, name)
    b = q
    try:
        if name.startswith(('rain', 'duration')): q = rain(x, H, start)
        if name.startswith(LIGHT) and base.CARD.get(name): c = base._A._season(base.CARD[name]['months'], doy(start, np.arange(H))); q = q*np.exp(-TWICE*(c-c[0]))
        if name.startswith(CYCLE): q = damp(q, start)
        for k, (w, half) in CLIM.items():
            if name.startswith(k): r = np.maximum(np.arange(1, H+1)/24-(2 if half == SLOW else 0), 0); u = w*r/(r+half); q = (1-u)*q+u*clim(x, H, start, name); break
        if not name.startswith(('air temp', 'dew', 'logger')): q = np.maximum(q, 0)
        if name.startswith('relative'): q = np.minimum(q, 100)
        q = np.sort(q, 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return np.sort(b, 0)
