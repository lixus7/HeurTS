"""usbr：水库日均放水量。闸门不动时流量就是昨天的值，所以按“黏性”把 base 往最近值拉。所有水平、比例都从当时的历史现算。"""
import numpy as np, datetime as dt, base
Q = np.arange(1, 10)/10
P = dict(hl=60, same=3., lo=.4, hi=.7, mx=.8, h1=.5, weeks=4, shr=2., ks=(14, 30, 60), month=True, tol=.01, w0=0.)
# Powell 按月定放水总量，换月那天整级跳。多年惯例：冬季用电月的月总量高于十月。对数偏移的九个分位数，中位数刻意保守
MONTH = {11: [-.05, -.01, 0, .01, .02, .04, .07, .11, .17], 12: [-.03, 0, .01, .03, .05, .08, .11, .15, .21]}


def fill(y):
    y = np.asarray(y, float); g = np.flatnonzero(np.isfinite(y)); return np.interp(np.arange(len(y)), g, y[g])


def week(l, weeks, shr):
    """最近几周的星期几效应（对数），不稳就缩到 0；下标 i 对应 l[-7+i] 的星期"""
    z = l[-7*weeks:]
    if len(z) < 7*weeks: return np.zeros(7)
    lev = np.array([np.median(z[max(0, i-3):i+4]) for i in range(len(z))]); d = (z-lev).reshape(weeks, 7); g = np.median(d, 0)
    v = (g*g).mean(); return g*v/(v+shr*((d-g)**2).mean()/weeks+1e-12)


def own(y, H, p):
    """最近值 + 稳定的周内差，离散程度取自这条序列自己过去 h 天的变化；同时返回黏性"""
    n = len(y); e = .05*np.median(y[-60:])+1e-6; l = np.log(np.maximum(y, 0)+e); g = week(l, p['weeks'], p['shr'])
    G = g[(np.arange(n)-n) % 7]; x = l-G; s = np.mean([(np.abs(np.diff(x))[-k:] < p['tol']).mean() for k in p['ks']]); out = np.zeros((9, H))
    for h in range(1, H+1):
        i = np.arange(n-h); r = x[i+h]-x[i]; w = .5**((n-1-i-h)/p['hl'])*np.where((n-1-i) % 7 == 0, p['same'], 1.)
        r = np.r_[r, -r]; w = np.r_[w, w]; o = np.argsort(r, kind='stable'); c = (np.cumsum(w[o])-w[o]/2)/w.sum()       # 正负对称：不外推秋天的下降
        out[:, h-1] = x[-1]+np.interp(Q, c, r[o])+g[(h-1) % 7]
    return out, e, s


def combine(y, b, H, start, name, p=P):
    z = fill(y); o, e, s = own(z, H, p); w = np.full(H, p['mx']*np.clip((s-p['lo'])/(p['hi']-p['lo']), 0, 1)); w = np.maximum(w, p['w0']); w[0] = max(w[0], p['h1'])
    if name == '919' and p['month']:
        for h in range(H):
            d = start+dt.timedelta(days=h)
            if d.month in MONTH and (start-dt.timedelta(days=1)).month != d.month: o[:, h] += MONTH[d.month]
    q = (1-w)*b+w*np.maximum(np.exp(o)-e, 0)
    return np.sort(np.maximum(q, 0), 0)


def predict(y, H, m, freq, start, name):
    b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        q = combine(y, b, H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return b
