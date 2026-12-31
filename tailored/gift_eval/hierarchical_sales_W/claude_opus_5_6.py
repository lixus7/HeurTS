"""一家意大利超市的意面周销量。平常周很稳，促销一来翻几倍，多半连着一两周，然后歇一个多月。
base 管水平和季节；这里另算一份“平常周 + 促销周”的混合分布，按每一步离上次促销多久、去年同期有没有促销给概率。
越常促销的产品掺得越多，从不促销的原样交 base。"""
import datetime as dt
import numpy as np
import base
Q = np.arange(1, 10)/10
MON = np.ones(12); MON[5:8] = .88, .78, .75; MON[11] = 1.05               # 常识：夏天少煮面，八月最少，圣诞前略多
MID = 365.25*(np.arange(12)+.5)/12                                        # 每月中间是一年的第几天
P = dict(tau=12., ks=30., ann=.55, tp=104., b=.75, d=.7, r0=.08)


def wq(v, w):
    i = np.argsort(v); v = v[i]; w = w[i]
    return np.interp(Q, (np.cumsum(w)-.5*w)/w.sum(), v)


def promo(y, H, start, o=P):
    """返回混合分布的分位数，和最近两年促销周的比例"""
    n = len(y); day = (start-dt.datetime(2012, 12, 31)).days; doy = (day+7.*np.arange(-n, H)-3) % 365.25
    S = np.exp(np.interp(doy, np.r_[MID[-1]-365.25, MID, MID[0]+365.25], np.log(np.r_[MON[-1], MON, MON[0]])))
    k = min(52, n); at = np.clip(np.arange(n)-39, 0, n-k); age = np.arange(n)[::-1]
    for it in range(2):
        z = y/S[:n]; med = np.median(np.lib.stride_tricks.sliding_window_view(z, k), 1)[at]; sp = z > 2.2*np.maximum(med, 2)
        if it == 0:                                                       # 这个产品自己的季节，向共同的季节收缩
            r = np.where(sp, 0, np.log((z+.5)/(med+.5))); d = np.abs((doy[:, None]-doy[None, :n]+182.6) % 365.25-182.6)
            w = np.exp(-.5*(d/18)**2)*~sp; S = S*np.exp(w@r/(w.sum(1)+o['ks']))
    share = sp[-104:].mean()
    if not sp.any(): return None, 0.
    z = y/S[:n]; f = ~sp; w = np.exp(-age/o['tau'])*f; w2 = np.exp(-age/80.)*f; lev = (w@z+3*(w2@z)/w2.sum())/(w.sum()+3)
    lv = np.empty(n); c = np.exp(-1/o['tau']); A = B = 0.; m0 = np.median(z[:26])     # 过去每一周当时看到的平常水平
    for i in range(n):
        lv[i] = (A+3*m0)/(B+3); A = A*c+z[i]*f[i]; B = B*c+f[i]
        if f[i]: m0 = .97*m0+.03*z[i]
    r = z/np.maximum(lv, .5); ok = np.arange(n) >= 20; wo = np.exp(-age/60.)*f*ok; e = np.exp(-age/o['tp'])*ok; ws = e*sp
    if ws.sum() <= 0: return None, 0.
    rate = (ws.sum()+.4)/(e.sum()+20); on = np.flatnonzero(sp & ~np.r_[False, sp[:-1]]); g = n-1-on[-1]; q = np.empty((9, H))
    for h in range(1, H+1):
        a = g+h                                                           # 离上次促销开头几周：紧接着的一周多半还在，之后歇一阵
        u = (3.6 if a == 1 else .7 if a == 2 else .45 if a <= 5 else .8 if a == 6 else 1.05)
        l = np.array([n-1+h-L for L in (51, 52, 53, 103, 104, 105)]); j = l >= 0; c = np.tile([.6, 1, .7], 2)[j]
        if j.any(): u *= 1-o['ann']+o['ann']*(c@sp[l[j]]/c.sum()+.1*rate)/(1.1*rate)      # 去年、前年同期有没有促销
        p = min(rate*u, .85)
        q[:, h-1] = wq(np.r_[r[f], r[sp]], np.r_[wo[f]*(1-p)/wo.sum(), ws[sp]*p/ws.sum()]+1e-12)*lev*S[n-1+h]
    return q, share


def blend(b, y, H, start, o=P):
    q, s = promo(y, H, start, o)
    if q is None: return b
    w = o['b']*min(1., s/o['r0'])*np.where(np.arange(1, H+1) <= 3, 1, o['d'])
    r = np.sort((1-w)*b+w*q, 0)
    return r if r.shape == b.shape and np.isfinite(r).all() else b


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float); g = np.isfinite(x)
        if g.sum() < 104: return b
        x = np.interp(np.arange(len(x)), np.flatnonzero(g), x[g])
        with np.errstate(all='ignore'): return blend(b, np.maximum(x, 0), H, start)
    except Exception:
        return b
