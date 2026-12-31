"""英国 PM2.5（aurn）专用。先调 base，再做三件事：
1. 污染过程一般两三天就散：越往后越收回这个站自己的“常态分布”（全部历史的分位数，现算）。
2. 入冬抬升：历史里十月的日子按季节折算（中间小抬、上尾多抬），十一月以后的数据原样用，历史越长折算越淡。
3. 篝火夜（11-05 及前后周末、排灯节）的晚上单独抬，上尾抬得多；乡村站不动。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10)/10
U = np.clip((Q-.5)/.4, 0, 1)                      # 0 在中位数及以下，1 在 0.9 分位
P = dict(wmax=.8, t0=30., k=12., mid=.15, up=.25, amp=.7)
RURAL = {'HM', 'LN', 'YW'}
FIRE = {(11, 5): (.30, .35), (11, 6): (.15, .25), (11, 7): (.30, .35), (11, 8): (.12, .15)}   # 对数：中位数抬多少，0.9 分位再多抬多少


def _normal(y, H, start):
    """这个站的常态：每一步的九个分位数"""
    n = len(y); t = [start+dt.timedelta(hours=int(i)) for i in range(-n, H)]
    hour = np.array([x.hour for x in t]); octo = np.array([x.month == 10 for x in t[:n]])
    g = np.isfinite(y); lo = max(.05, .1*np.nanmedian(y)); L = np.log(np.maximum(y, lo))
    # 日夜起伏：两个谐波，往零收
    w = 2*np.pi*hour/24; X = np.stack([np.cos(w), np.sin(w), np.cos(2*w), np.sin(2*w)], 1)
    A = np.c_[np.ones(g.sum()), X[:n][g]]; r = np.ones(len(A)); x = L[g]
    for _ in range(4):
        b = np.linalg.lstsq(A*r[:, None], x*r, rcond=None)[0]; e = np.abs(x-A@b); r = np.sqrt(1/np.maximum(e, .5*np.median(e)+1e-9))
    prof = P['amp']*np.clip(X@b[1:], -.6, .6)
    z = (L-prof[:n]); s = octo[g].mean()
    q = np.quantile(z[g], Q)+s*(P['mid']+P['up']*U)
    return q[:, None]+prof[n:]


def _fix(q, y, H, start, name):
    c = _normal(y, H, start); h = np.arange(H)+1.; a = np.log(np.maximum(q, .05))
    w = P['wmax']/(1+np.exp(-(h-P['t0'])/P['k']))
    a = (1-w)*a+w*c
    if name not in RURAL:
        for i in range(H):
            x = start+dt.timedelta(hours=i); d = x-dt.timedelta(hours=6)            # 夜里的烟算在前一天
            f = FIRE.get((d.month, d.day))
            if f:
                k = np.interp((x.hour-6) % 24, [11, 14, 17, 20, 23], [0, 1, 1, .5, 0]); a[:, i] += k*(f[0]+f[1]*U)
    return np.sort(np.exp(a), 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); q = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        if np.isfinite(y).sum() < 120 or not str(freq).upper().startswith('H'): return q
        r = _fix(q, y, H, start, name)
        return r if r.shape == q.shape and np.isfinite(r).all() else q
    except Exception:
        return q
