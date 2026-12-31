"""Hourly Madrid traffic. All levels and weekly profiles come from this sensor."""
import datetime as dt

import numpy as np
import base


def profiles(x, wd):
    """Weighted hourly quantiles for an ordinary week, shape (7, 9, 24)."""
    hour = np.arange(24)
    recency = np.exp(-np.arange(len(x))[::-1] / 35)
    prob = np.arange(1, 10) / 10
    out = np.empty((7, 9, 24))
    for i in range(7):
        # Mon-Thu share the commute. Night traffic depends more on the weekday.
        use = wd < 4 if i < 4 else wd == i
        weight = np.ones((use.sum(), 24))
        if i < 4:
            weight = (wd[use, None] == i) + np.where((hour >= 5) & (hour < 21), 1., .09)
        weight *= recency[use, None]
        data = x[use]
        order = np.argsort(data, axis=0)
        values = np.take_along_axis(data, order, 0)
        w = np.take_along_axis(weight, order, 0)
        mid = (w.cumsum(0) - .5*w) / w.sum(0)
        for h in hour:
            out[i, :, h] = np.interp(prob, mid[:, h], values[:, h])
    return out


def recent(x, j, wd, prof, p, offset):
    # Borrow residuals from nearby hours on the last ten ordinary days.
    j = j[-10:]
    gap = len(x) - 1 - j[-1]
    ref = prof[wd[j], 4]
    eps = .5*ref.mean() + 1
    err = np.clip((x[j] - ref) / (ref + eps), -.9, 2)
    window = np.clip(np.arange(24)[:, None] + np.arange(-2, 3), 0, 23)
    a = err[:, window].transpose(1, 0, 2).reshape(24, -1)
    q = np.quantile(a, np.arange(1, 10)/10, axis=1)
    step = np.arange(p.shape[1])
    delta = (p[4] + eps)*q[:, (step + offset) % 24] + p[4] - p
    noise = np.clip((np.mean(abs(err)) - .08)*4, 0, 1)
    adj = (.3 + .5*noise) * np.exp(-step/200 - gap/7) * delta

    # Carry an unusual last reading over the first few hours only.
    if gap == offset == 0:
        level = (2*err[-1, -1] + err[-1, -2]) / 3
        shock = np.clip((abs(level) - .25)*2, 0, 1)
        gain = .4 + .4*max(noise, shock)
        adj += level*(p[4] + eps)*gain*np.exp(-step/(3 + 4*shock))
    return np.maximum(0, p + adj)


def calendar(prof, dates, days):
    # Use the Madrid calendar in base. Its Sunday vote marks public holidays.
    def off(d):
        return d in days and days[d][0][6] > .4

    day = dt.timedelta(days=1)
    fri, sat, sun = prof[4:]
    p = prof[[d.weekday() for d in dates]]
    weight = np.full(len(p), .65)
    for i, d in enumerate(dates):
        t = d.month*100 + d.day
        w = d.weekday()
        r = p[i]
        if d.month in (7, 8):
            weight[i] = 0
            continue
        if t in (1224, 1231):
            # Shopping, early trips home, then a quiet dinner hour.
            r[:] = sat
            r[:, :6] = fri[:, :6]
            r[:, 6:10] = .8*sat[:, 6:10] + .2*prof[2, :, 6:10]
            r[:, 19:21] = prof[2, :, 19:21]
            r[:, 22:] *= .5
        elif t in (1225, 101):
            r[:] = sun
            r[:, 1:5] *= 1.8
            r[:, 6:13] *= .6
            r[:, 13:18] *= .75
        elif off(d):
            # A late night like Saturday, followed by a Sunday-like afternoon.
            r[:] = .9*sun
            r[:, :9] = .9*sat[:, :9]
            r[:, 9:11] = .5*(r[:, 9:11] + .8*sat[:, 9:11])
            if w == 5:
                r[:, :6] = sat[:, :6]
                r[:, 20:] = sat[:, 20:]
            if d.month in (3, 4, 5):
                weight[i] = .4
        elif d in days:
            # Bridge days lose more commuter traffic than midday trips.
            change = days[d][1]
            if change < -.1:
                r[:, 6:11] = .5*(r[:, 6:11] + sat[:, 6:11])
                r[:, 14:21] = .65*r[:, 14:21] + .35*sat[:, 14:21]
            else:
                r *= np.exp(change)
        elif w < 4 and off(d + day):
            r[:, 13:17] = .5*(r[:, 13:17] + fri[:, 13:17])
            r[:, 21:] = fri[:, 21:]
        elif w == 5 and (off(d - day) or off(d - 2*day)):
            r *= .9

        if w == 6 and d.day >= 25 and d.month in (3, 10):
            # Some Sunday morning trips still follow the previous clock.
            k = 1 if d.month == 10 else -1
            r[:, 9:13] = .5*(r[:, 9:13] + sun[:, 9+k:13+k])
        if t >= 1224 or t <= 105 or off(d):
            if d.month in (12, 1):
                weight[i] = .8
            r[:] = np.maximum(0, r[4] + (r - r[4])*1.4)
    return p.transpose(1, 0, 2).reshape(9, -1), np.repeat(weight, 24)


def adjust(y, H, start, name, b):
    # Align complete days to local midnight, including for intraday origins.
    end = len(y) - start.hour
    n = end // 24
    if n < 35:
        return b
    x = y[end - n*24:end].reshape(n, 24)
    stop = (H + start.hour + 23) // 24
    dates = [start.date() + dt.timedelta(days=i) for i in range(-n, stop)]
    days = base.CARD[str(name)]['days']
    wd = np.array([d.weekday() for d in dates[:n]])
    keep = np.array([d.month not in (7, 8) and d not in days for d in dates[:n]])
    keep &= np.isfinite(x).all(1)
    if np.bincount(wd[keep], minlength=7).min() < 5:
        return b
    prof = profiles(x[keep], wd[keep])
    p, w = calendar(prof, dates[n:], days)
    sl = slice(start.hour, start.hour + H)
    p = recent(x, np.flatnonzero(keep), wd, prof, p[:, sl], start.hour)
    return (1 - w[sl])*b + w[sl]*p


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        r = adjust(np.asarray(y, float), H, start, name, b)
        if r.shape == (9, H) and np.isfinite(r).all():
            return np.maximum(0, np.sort(r, axis=0))
    except Exception:
        pass
    return b
