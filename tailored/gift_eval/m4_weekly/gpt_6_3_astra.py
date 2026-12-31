"""Weekly forecasts. All scale and season estimates use the current prefix."""
import numpy as np
from scipy.signal import lfilter
import base

P = np.arange(1, 10) / 10
YEAR = 365.25 / 7


def short(y, H, b):
    # Only one previous year. Smooth its profile and shrink the YoY change.
    ratio = y[52:].mean() / y[:-52].mean()
    smooth = np.convolve(y, np.ones(5)/5, 'same')
    i = len(y) - 52
    center = smooth[i:i+H] * np.clip(ratio, .25, 4)**.6
    center = .85*center + .15*np.median(y[-8:])
    spread = .85 * (.6 + .4*center/b[4])
    return .25*b + .75*(center + spread*(b-b[4]))


def cycles(x, H, lags, width):
    # Match the level before each historical window to the current one.
    parts = x[np.arange(-width, H) - np.asarray(lags)[:, None]]
    diff = x[-width:] - parts[:, :width]
    offset = (diff.mean(1) + np.median(diff, 1))/2
    paths = parts[:, width:] + offset[:, None]
    q = np.quantile(paths, P, axis=0)
    q += .4*(paths.mean(0)-q[4])
    return np.exp(q)


def corr(d, lag):
    a, b = d[:-lag], d[lag:]
    return (a@b) / np.sqrt((a@a)*(b@b) + 1e-24)


def harmonics(x, H):
    # A fractional year keeps monthly and quarterly peaks in phase.
    x = x[-624:]
    n = len(x)
    j = np.arange(-n, H)
    k = np.r_[1:27, 28:52:4, 60, 72]
    angle = (2*np.pi/YEAR) * j[:, None]*k
    F = np.c_[np.sin(angle), np.cos(angle)]
    f = np.tile(k, 2)
    group = np.where(f%12==0, 0, np.where(f%4==0, 1, np.where(f<=6, 2, 3)))
    labels = np.eye(4)[group]
    w = np.exp(j[1:n]/180)
    w /= w.sum()
    wt2 = w@w
    best = np.inf
    changes = np.diff(np.c_[x, F[:n]], axis=0)
    for a in (.1, .3, .6, .9, 1.15):
        # Apply the same level filter to the response and the harmonics.
        R = lfilter([1], [1, a-1], changes, axis=0)
        R -= w@R
        X, d = R[:, 1:], R[:, 0]
        V = (X.T*w)@X
        d = d - np.median(d)
        top = 4*(w@abs(d))
        d = np.clip(d, -top, top)
        d -= w@d
        t = (w*d)@X
        D = V.diagonal()
        var = (d*w)@d
        # Ridge shrinkage by power of the frequency group and sin/cos pair.
        for _ in range(3):
            power = t*t / np.maximum(D*var*wt2, 1e-22)
            pooled = (power@labels) / labels.sum(0)
            pair = np.tile(power.reshape(2, -1).mean(0), 2)
            sig = .08 + .5*np.maximum(pooled[group]-1.1, 0) + .1*np.maximum(pair-2, 0)
            co = np.linalg.solve(V + np.diag(D/sig), t)
            res = d - X@co
            var = (res*w)@res
        df = wt2*np.sum(sig/(1+sig))
        score = var/(1-df)**2
        if score < best:
            best = score
            opt = a, co, df

    a, co, df = opt
    season = F@co
    e = x - season[:n]
    level = lfilter([a], [1, a-1], e-e[0]) + e[0]
    trend = np.diff(level)@w
    out = season[n:] + level[-1] + trend*(np.arange(H)+1/a)
    # Estimate marginal spreads separately at each horizon.
    windows = np.lib.stride_tricks.sliding_window_view(e, H+1)
    errors = windows[:, 1:] - level[:-H, None]
    q = np.quantile(errors[-156:]/(1-df), P, axis=0)
    return np.exp(out + q - q[4])


def repeats(y, x, d, z, b):
    changes = np.flatnonzero(abs(d) > 1e-5)
    if len(changes) >= 7 and (np.diff(changes[-7:]) == 13).all():
        # The spread jumps on the next quarterly release.
        due = 13 - (len(d)-changes[-1])
        if 0 < due < 13:
            r = b[4] + (b[:, -1:] - b[4, -1])
            r[:, :due] = y[-1]
            return .1*b + .9*r

    if (d[-104::2] == 0).all() or (d[-103::2] == 0).all():
        r = b.copy()
        if corr(z, 26) > .2:
            q = cycles(x, 13, [26, 52, 78, 104], 6)
            anchor = y[-10:].mean()
            r = .4*b + .35*q + .25*(anchor+b-b[4])
        first = int(d[-1] != 0)
        r[:, :first] = y[-1]
        pair = r[:, first:first+12].reshape(9, 6, 2)
        pair[:] = pair.mean(-1, keepdims=True)
        return r
    return b


def reversal(x, d):
    # A spike must extend beyond the levels on BOTH sides, repeatedly.
    t = -13*np.arange(1, 8)[:, None]
    pre = np.median(x[t+np.arange(-11, -3)], 1, keepdims=True)
    post = np.median(x[t+np.arange(8)], 1, keepdims=True)
    edge = x[t+np.arange(-2, 0)]
    spikes = edge - np.clip(edge, np.minimum(pre, post), np.maximum(pre, post))
    scale = abs(d[-104:]).mean()
    return (abs(pre-post).mean() < 2.5*scale and
            abs(np.median(spikes, axis=0)).max() > 1.2*scale)


def adjust(y, H, b):
    n = len(y)
    if 54 <= n < 100:
        return short(y, H, b)
    if n < 208:
        return b
    x = np.log(y)
    d = np.diff(x[-208:])
    u = abs(d).mean()
    if u == 0:
        return b
    z = np.clip(d, -5*u, 5*u)
    if np.mean(d[-104:] == 0) > .2:
        return repeats(y, x, d, z, b)
    if abs(d[-1]) > 20*u and np.median(abs(d)) < .6*u:
        # Anchor at the new level if past large jumps persisted.
        jumps = np.flatnonzero(abs(d[:-6]) > 6*u)
        if len(jumps) >= 2 and np.median(1+d[jumps+1]/d[jumps]) > .7:
            return y[-1] + .1*(b[4]-y[-1]) + .65*(b-b[4])

    yr = corr(z, 52)
    qt = np.mean([corr(z, j) for j in (13, 26, 39)])
    if yr > .35 and yr-qt > .25:
        lags = np.rint(np.arange(1, 7)*YEAR).astype(int)
        q = cycles(x, H, lags[lags+13 <= n], 13 if u > .08 else 3)
        weight = .75 if u > .08 else .25
    elif qt > .2 or yr > .4:
        if qt < .75 and u < .2 and reversal(x, d):
            q = cycles(x, H, [13, 26, 39, 52], 10)
            weight = .7
        elif u < .06 or qt > .75:
            q = harmonics(x, H)
            weight = .85 if qt > .75 else .5
            weight *= min(1, (b[8]-b[0]).mean()/max((q[8]-q[0]).mean(), 1e-12))
        else:
            return b
    else:
        return b
    band = (b[8]-b[0])*.7
    return b + weight*np.clip(q-b, -band, band)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if H == 13 and y.size and np.all(np.isfinite(y)) and y.min() > 0:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                q = adjust(y, H, b)
            if q.shape == b.shape and np.isfinite(q).all():
                return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return b
