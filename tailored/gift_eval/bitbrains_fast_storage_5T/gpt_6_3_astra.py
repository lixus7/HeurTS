import numpy as np
import base

Q = np.arange(1, 10) / 10


def corr(x, lag):
    a, b = x[:-lag], x[lag:]
    a, b = a - a.mean(), b - b.mean()
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20)


def analog(x, h, peak):
    # Compare current and trailing loads on several time scales.
    n = len(x)
    a = x / peak
    s = np.r_[0, np.cumsum(a)]
    d = np.zeros(n)
    for lag, w in ((1, 4), (3, 2), (12, 1), (48, .4)):
        v = (s[lag:] - s[:-lag]) / lag
        d[lag-1:] += w * abs(v - v[-1])
    d += .2 * abs(np.log((.01 + a) / (.01 + a[-1])))
    d[:48] = np.inf
    d = d[:-h]
    bandwidth = max(.07, np.partition(d, 48)[48])
    age = np.arange(n-h) + 1 - n
    score = -d / bandwidth + age / 6000 + .75 * np.cos(2 * np.pi * age / 288)
    i = np.argpartition(-score, 400)[:400]
    # Weighted quantiles of the following paths.
    z = x[i[:, None] + np.arange(1, h+1)]
    order = z.argsort(0)
    w = np.exp(score[i] - score[i].max())[order]
    p = (w.cumsum(0) - .5*w) / w.sum(0)
    v = np.take_along_axis(z, order, axis=0)
    return np.array([np.interp(Q, a, b) for a, b in zip(p.T, v.T)]).T


def daily(x, H):
    # Broad time-of-day kernel. Evaluate the weighted CDF once per hour.
    ix = x.argsort()
    age = ix - len(x)
    w = np.exp(age / 6000)
    phase = age * (2*np.pi / 288)
    a, b, c = np.cumsum([w, w*np.cos(phase), w*np.sin(phase)], axis=1)
    hours = np.arange(0, 289, 12)
    curves = []
    for t in hours * (2*np.pi / 288):
        p = a + b*np.cos(t) + c*np.sin(t)
        curves.append(x[ix[np.searchsorted(p, Q*p[-1])]])
    return np.array([np.interp(np.arange(H) % 288, hours, v)
                     for v in np.array(curves).T])


def busy(x, H, b, peak):
    h = min(96, H)
    a = analog(x, h, peak)
    # A quiet plateau can persist, even part way through a drop.
    r = b.copy()
    u = b[:, :h]
    if np.ptp(x[-4:]) < .05 * peak:
        q = (a + u) / 2
        q += (x[-1]-q) * .25 * np.exp(-np.arange(h)/48)
        # Dampen departures from a steady state unsupported by base.
        r[:, :h] = q.clip(np.minimum(u, x[-1]), np.maximum(u, x[-1]))
    else:
        r[:, :h] = .8*a + .2*u
    if H > h:
        target = daily(x, H)
        long = b + .8 * (target-b)
        f = np.clip((np.arange(H)-24)/72, 0, 1)
        r += (long-r) * f
    return r


def alternating(x, H, z):
    if corr(z, 12) > .5:
        r = np.quantile(x[-1152:].reshape(-1, 12), Q, axis=0)
        return r[:, np.arange(H) % 12]
    h = min(36, H)
    s = x[-2304:]
    i = np.arange(6, len(s)-h)
    dist = sum(abs(s[i-j]-s[-1-j]) / (4+j) for j in range(6))
    k = i[np.argpartition(dist, 100)[:100]]
    v = s[k[:, None] + np.arange(1, h+1)]
    a = np.quantile(v, Q, axis=0)
    r = np.repeat(np.quantile(s[-1152:], Q)[:, None], H, 1)
    r[:, :h] += (a-r[:, :h]) * np.exp(-np.arange(h)/30)
    return r


def adjust(y, H, b, start=None):
    g = np.isfinite(y)
    if g.sum() < 1440 or not g[-48:].any() or g[-1440:].mean() < .8:
        return b
    x = np.interp(np.arange(g.argmax(), len(y)), np.flatnonzero(g), y[g])
    if np.ptp(x[-1152:]) == 0:
        return np.full_like(b, x[-1])
    if (x[-48:] == 0).all() and np.mean(x == 0) < .25:
        return np.full_like(b, x[-1])
    b = np.clip(b, x.min(), x.max())
    lo, hi, peak = np.quantile(x, [.1, .9, .99])
    if lo < peak/8 and hi > .8*peak and corr(x, 1) > .7:
        if np.mean(x[-864:] > peak*.6) < .03:
            return b
        return busy(x, H, b, peak)

    v = x[-1152:]
    z = v.clip(*np.quantile(v, [.05, .95]))
    i = np.arange(H) % 288
    if corr(z, 1) < -.1:
        q = alternating(x, H, z)
    elif np.mean(v == np.median(v)) >= .5 and max(corr(z, 288), corr(v, 288)) > .3:
        q = None
    else:
        q = smooth_profile(x, H, b, start)

    # Daily jobs stand out even on machines with little other seasonality.
    d = x[-1440:].reshape(5, 288)
    a = np.quantile(d, Q, axis=0)
    diff = np.diff(d, axis=0)
    drift = (diff.min(0) > 0) | (diff.max(0) < 0)
    t = np.clip(d[-1] + np.median(diff, axis=0), x.min(), x.max())
    r = np.where(drift, t, a)[:, i]
    hi, top = np.quantile(d, [.95, .99])
    spike = ((a[4] > top) & (a[2] > hi) & (d[-2:].max(0) > hi))[i]
    if q is None:
        q = .25*b + .75*r
    q = np.where(spike, .75*r + .25*q, q)
    return weekly(x, H, q)


def weekly(x, H, q):
    # Sparse sustained runs that agree across weeks but not adjacent days.
    week = 7*288
    if len(x) < 2*week:
        return q
    med, high = np.quantile(x, [.5, .99])
    flag = x > max(2.5*med, high/4)
    if flag.mean() > .2:
        return q
    on = np.convolve(flag, np.ones(9), 'same') >= 5
    a, c = on[-2*week:].reshape(2, week)
    both = a & c
    overlap = both.sum()
    if overlap < 12 or overlap < .4*(a | c).sum():
        return q
    if np.sum(c & on[-week-288:-288]) > overlap/2:
        return q
    j = np.flatnonzero(both[:H])
    if len(j):
        ix = j[:, None] + np.arange(-3, 4)
        v = np.hstack([x[np.maximum(len(x)-d+ix, 0)] for d in (week, 2*week)])
        r = np.quantile(v, Q, axis=1)
        q[:, j] += .8*np.maximum(r-q[:, j], 0)
    return q


def smooth_profile(x, H, b, start):
    i = np.arange(H) % 288
    n = 14
    if len(x) < n*288:
        return b
    d = x[-n*288:].reshape(n, 288)
    z = d.clip(*np.quantile(d, [.05, .95]))
    z = (z - z.mean(1, keepdims=True)).ravel()
    if corr(z, 1) > .75 and corr(z, 12) > .5 and corr(z, 288) > .3:
        a = d[:, (np.arange(288)[:, None]+np.arange(-5, 6)) % 288]
        r = np.quantile(a, Q, axis=(0, 2))[:, i]
        if start is not None:
            # Pool nearby slots from the same weekday/weekend class.
            offset = (start.hour*60 + start.minute)//5
            dow = start.weekday()
            target = (dow + (np.arange(H)+offset)//288) % 7
            past = (dow + (i+offset)//288 + np.arange(-n, 0)[:, None]) % 7
            for weekend in (True, False):
                j = np.flatnonzero((target >= 5) == weekend)
                if len(j):
                    ok = (past[:, j] >= 5) == weekend
                    rows = np.nonzero(ok.T)[1].reshape(len(j), -1)
                    local = np.quantile(a[rows, i[j, None]], Q, axis=(1, 2))
                    r[:, j] = .25*r[:, j] + .75*local
        # Track changes in the daily floor and short-lived level offsets.
        floor = np.quantile(d, .25, axis=1)
        shift = floor[-2:].mean() - np.median(floor)
        spread = np.ptp(np.quantile(d, [.1, .9]))
        offset = np.median(x[-24:]) - np.median(d[:, -24:])
        drift = np.clip(offset, -.4*spread, .4*spread)
        r += .5*(shift + drift*np.exp(-np.arange(H)/30))
        r = np.clip(r, x.min(), x.max())
        return b + .5*(1-np.exp(-np.arange(H)/12)) * (r-b)
    return b


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = adjust(np.asarray(y, float), H, b, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
