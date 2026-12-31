"""蒙特利尔自行车计数。自己的一份：按当地时间把历史切成天，工作日、周末分开，同一时刻附近的格子按“像不像、近不近”加权取分位数；再跟 base 掺。"""
import datetime as dt, functools, numpy as np
from zoneinfo import ZoneInfo
import base
Z = ZoneInfo('America/Toronto'); U = dt.timezone.utc; QS = np.arange(1, 10)/10
OPT = dict(hl=10., bw=1.5, pbw=1., cross=.7, we=.03, seas=1., mix=.75, rnd=True)

def clock(start, a, b):
    """第 a..b-1 步的当地日期（序数）和一天里的第几格；自动过夏令时"""
    sec = np.arange(a, b)*900; h = sec//3600; u = np.unique(h)
    f = np.array([(start+dt.timedelta(hours=int(x))).replace(tzinfo=U).astimezone(Z).utcoffset().total_seconds()/900 for x in u]).astype(int)
    o = start.toordinal()*96+(start.hour*60+start.minute)//15+np.arange(a, b)+f[np.searchsorted(u, h)]
    return o//96, o % 96

def wq(v, w):
    i = np.argsort(v); v = v[i]; w = w[i]; c = np.cumsum(w); return np.interp(QS, (c-.5*w)/c[-1], v)

def own(y, H, start, name, o):
    y = np.asarray(y, float)[-96*84:]; n = len(y); d, s = clock(start, -n, H); D0 = d[0]; nd = d[-1]-D0+1; days = np.arange(D0, D0+nd)
    T = np.full((nd, 96), np.nan); T[d[:n]-D0, s[:n]] = y; ok = np.isfinite(T).any(1)
    card = base.CARD.get(name) or {}; year = lambda x: x-dt.date(dt.date.fromordinal(int(x)).year, 1, 1).toordinal()+.5
    c = np.zeros(nd) if not card else o['seas']*base._A._season(card['months'], np.array([year(x) for x in days]))
    c = c.copy(); J = T+np.random.default_rng(0).random(T.shape)-.5                                    # 计数是整数，抖开半格再取分位数
    V = np.zeros((nd, 7)); V[np.arange(nd), (days-1) % 7] = 1                                            # 每天算星期几；节日按年历的票数算
    for e, (p, l) in (card.get('days') or {}).items():
        i = e.toordinal()-D0
        if 0 <= i < nd: V[i] = V[i]*(1-min(p.sum(), 1))+p; c[i] += l
    a = np.arange(7); G = np.where(a[:, None] == a, 1., np.where((a[:, None] >= 5) == (a >= 5), o['cross'], o['we'])); G = V@G@V.T
    off = np.arange(-4, 5); K = np.exp(-.5*(off/o['bw'])**2); PK = np.exp(-.5*(np.arange(-8, 9)/o['pbw'])**2); PK /= PK.sum()
    e = np.full((1, 4), np.nan); F = np.c_[np.r_[e, J[:-1, -4:]], J, np.r_[J[1:, :4], e]]; Q = np.zeros((9, H))
    for f in np.unique(d[n:]):
        i = f-D0; w = G[i]*.5**((i-np.arange(nd))/o['hl'])*ok; r = np.exp(c[i]-c)[:, None]; g = np.isfinite(J)
        A = (np.where(g, J*r, 0)*w[:, None]).sum(0)/np.maximum((g*w[:, None]).sum(0), 1e-9)
        P = np.maximum(np.convolve(np.r_[A[-8:], A, A[:8]], PK, 'valid'), .05); PP = np.r_[P[-4:], P, P[:4]]
        for k in np.flatnonzero(d[n:] == f):
            j = s[n+k]; v = F[:, j:j+9]*r*np.clip(P[j]/PP[j:j+9], .3, 3); g = np.isfinite(v); Q[:, k] = wq(v[g], (w[:, None]*K)[g])
    return np.maximum(np.sort(Q, 0), 0)

def blend(q, b, o):
    z = np.sort(np.maximum(o['mix']*q+(1-o['mix'])*b, 0), 0)
    return np.where(z < 12, np.round(z), z) if o['rnd'] else z

def predict(y, H, m, freq, start, name):
    b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        if np.isfinite(np.asarray(y, float)[-96*14:]).sum() < 96*9: return b
        with np.errstate(all='ignore'): z = blend(own(y, H, start, name, OPT), b, OPT)
        return z if z.shape == (9, H) and np.isfinite(z).all() else b
    except Exception: return b
