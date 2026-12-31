import math, datetime as dt, numpy as np, base
from functools import lru_cache
# 新英格兰八个负荷区。底子看得到一整年，但只见过一次的季节它认不出是季节还是天气；这里从 past 逐钟点回归出“常年天气”下的负荷，几天以后主要听它的。
# COOL 盛夏比春秋高多少（对数）、heat 隆冬、light 天黑照明、we 周末：只作回归的弱先验，past 不满一年时才起主要作用
COOL = {'Connecticut': .30, 'Maine': .11, 'New Hampshire': .22, 'Rhode Island': .33, 'Vermont': .12,
        'Northeast Massachusetts and Boston': .27, 'Southeast Massachusetts': .37, 'West and Central Massachusetts': .24}
# bal 取暖平衡点（华氏）；rl、rs 最近一月（720 步）的水平偏差、日内形状偏差各留几成；keep、tau base 的权重从 1 降到 keep，约 tau 天
# lam 先验的分量（天）；drift 每年的节电和屋顶光伏；sh 前一年夏天偏热，制冷打的折
P = dict(heat=.17, bal=50., light=.08, we=-.1, rl=.4, rs=.3, keep=.3, tau=4., lam=1., drift=-.01, sh=.95)


def _over(m, s):                                         # E max(T, 0)，T 是均值 m、标准差 s 的正态
    z = m/s; return s*math.exp(-z*z/2)/math.sqrt(2*math.pi)+m*(1+math.erf(z/math.sqrt(2)))/2


@lru_cache(8)
def _year(bal):                                          # 从常年日均气温推出一年里制冷、取暖的强弱，最高为 1
    t = 51+22*np.cos(2*np.pi*(np.arange(367)-205)/365.25)
    c = np.array([_over(x-63, 7.5) for x in t]); h = np.array([_over(bal-x, 7.5) for x in t]); return c/c.max(), h/h.max()


@lru_cache(64)
def _dst(year):                                          # 夏令时的起止
    a = dt.datetime(year, 3, 8, 2); a += dt.timedelta((6-a.weekday()) % 7); b = dt.datetime(year, 11, 1, 2); b += dt.timedelta((6-b.weekday()) % 7); return a, b


@lru_cache(16)
def _clock(start, n, H):
    t = [start+dt.timedelta(hours=i) for i in range(-n, H)]
    hr = np.array([x.hour for x in t]); doy = np.array([x.timetuple().tm_yday for x in t]); wd = np.array([x.weekday() for x in t])
    sol = hr+.5+(75-71.5)/15-np.array([_dst(x.year)[0] <= x < _dst(x.year)[1] for x in t])                                   # 当地太阳时
    d = np.deg2rad(-23.44*np.cos(2*np.pi*(doy+10)/365.25)); la = math.radians(42.3)
    alt = np.sin(la)*np.sin(d)+np.cos(la)*np.cos(d)*np.cos(np.pi*(sol-12)/12)
    dark = np.clip(.5-alt/.3, 0, 1)*((hr >= 5) & (hr < 23))                                   # 天黑、人醒着
    return hr, doy, wd, [x.date() for x in t], dark


def feats(name, start, n, H, P):
    """每小时一行：1、制冷、取暖、天黑、周末、周日；另给是否周末、节假日的固定增减"""
    hr, doy, wd, day, dark = _clock(start, n, H); c, h = _year(P['bal']); D = base.CARD[name]['days']; E = {}
    for d in set(day):                                                                        # 节假日按年历换成它像的星期几
        e = np.eye(7)[d.weekday()]; o = 0.
        if d in D: p, o = D[d]; e = e*(1-p.sum())+p
        E[d] = np.r_[e, o]
    W = np.array([E[d] for d in day])
    return hr, (wd >= 5)*1, np.c_[np.ones(n+H), c[doy], h[doy], dark, W[:, 5]+W[:, 6], W[:, 6]], W[:, 7]


_M = {}


def fit(past, name, P):
    """每个钟点一个岭回归，先验是常识"""
    k = past['key'], name
    if k in _M: return _M[k]
    if any(a[0] != k[0] for a in _M): _M.clear()                                              # 历史换了新的，旧的扔掉
    v = np.asarray(past['series'][name], float); n = len(v); hr, we, X, o = feats(name, past['first'][name]+dt.timedelta(hours=n), n, 0, P)
    L = np.log(np.maximum(v, 1.))-o; g = np.isfinite(L); B = np.zeros((24, X.shape[1])); a0 = math.log(np.nanmean(v))
    lam = P['lam']*np.array([1e-3, 1, 1, 1, 1, 1]); b0 = np.array([a0, COOL[name], P['heat'], P['light'], P['we'], 0])
    for h in range(24):
        i = g & (hr == h); Z = X[i]; B[h] = b0+np.linalg.solve(Z.T@Z+np.diag(lam), Z.T@(L[i]-Z@b0))
    _M[k] = B
    return B


def climate(y, H, start, name, past, P=P):
    n = len(y); hr, we, X, o = feats(name, start, n, H, P); B = fit(past, name, P).copy(); B[:, 1] *= P['sh']
    f = (X*B[hr]).sum(1)+o+P['drift']; r = np.log(np.maximum(y, 1.))-f[:n]
    k = we[:n]*24+hr[:n]; S = (np.bincount(k, r, 48)/np.bincount(k, minlength=48)).reshape(2, 24); now = (5*S[0].mean()+2*S[1].mean())/7
    return np.exp(f[n:]+P['rl']*now+P['rs']*(S-now)[we[n:], hr[n:]])


def mix(q, y, H, start, name, past, P=P):
    f = climate(y, H, start, name, past, P); w = P['keep']+(1-P['keep'])*np.exp(-(np.arange(H)+.5)/24/P['tau'])
    return q+(1-w)*(f-q.mean(0))


def second(y, H, m, freq, start, name, past, P=P):
    """底子再算一遍：整段历史先除掉常年负荷，只让它看天气和近况，算完乘回来。跟第一遍各占一半"""
    u = round((start-past['first'][name]).total_seconds()/3600); a = max(0, u-8192)
    z = np.r_[np.asarray(past['series'][name][a:u-len(y)], float), y]; n = len(z)
    if n != u-a or not np.isfinite(z).all(): raise ValueError
    hr, we, X, o = feats(name, start, n, H, P); f = np.exp((X*fit(past, name, P)[hr]).sum(1)+o); k = z.mean()
    return base.refined(z/f[:n]*k, H, m, freq, name)*f[n:]/k


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name); y = np.asarray(y, float); b = q
    try:
        e = second(y, H, m, freq, start, name, past)
        if e.shape == q.shape and np.isfinite(e).all() and e.min() > 0: b = (q+e)/2
    except Exception: pass
    try:
        r = np.sort(mix(b, y, H, start, name, past), 0)
        if r.shape == q.shape and np.isfinite(r).all() and r.min() > 0: return r
    except Exception: pass
    return q
