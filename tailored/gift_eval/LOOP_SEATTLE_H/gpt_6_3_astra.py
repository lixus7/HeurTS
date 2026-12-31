"""Seattle hourly freeway speed quantiles, in local time."""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10) / 10
# 2015 US holiday calendar, local month and day
MAJOR = (101, 525, 704, 907, 1126, 1225)
BRIDGE = (102, 703, 1127, 1224, *range(1228, 1232))
LIGHT = (119, 216, 1111, 1221, 1222)
EVE = (522, 702, 904, 1125, 1223)


def quantiles(v, w):
    # For each hour sort once, reuse the order across all days of week.
    ix = v.argsort(0)
    speeds = np.take_along_axis(v, ix, 0).T
    p = np.take_along_axis(w, ix[None], 1).transpose(0, 2, 1).copy()
    p /= p.sum(2, keepdims=True)
    cdf = p.cumsum(2) - p / 2
    # Smooth over rank uncertainty. Avoid extreme observations for small n.
    se = np.sqrt((p*p).sum(2)[..., None] * (Q*(1-Q)))
    grid = Q[:, None] + se[..., None] * np.linspace(-.8, .8, 5)
    grid = np.clip(grid, .03, .97)
    ans = []
    for i in range(7):
        row = []
        for h in range(24):
            ok = p[i, h] > 0
            row.append(np.interp(grid[i, h], cdf[i, h, ok], speeds[h, ok]))
        ans.append(row)
    return np.mean(ans, axis=-1).transpose(2, 0, 1)


def regimes(v, day, off):
    # Look for sustained shifts at a given hour across working days.
    x = v.reshape(-1, 7, 24)
    r = x - np.median(x, 0)
    z = np.clip(r / (.5 + np.median(abs(r), 0)), -2.5, 2.5)
    z[off.reshape(-1, 7)] = 0
    z = z[:, day[:7] < 5].mean(1)
    z = (2*z + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 4
    penalty = np.zeros_like(z)
    for k in (1, 2, 4, 8, 12):
        old = z[-k-12:-k]
        if len(old) >= 3:
            gap = abs(z[-k:].mean(0) - old.mean(0))
            score = gap / np.sqrt(1/k + 1/len(old))
            penalty[:-k] = np.maximum(penalty[:-k], score - .7)
    return np.exp(-penalty.repeat(7, 0) * np.where(day < 5, 1., .25)[:, None])


def forecast(y, H, start, b):
    end = len(y) - start.hour
    n = end // 168 * 7
    v = y[end-24*n:end].reshape(n, 24)
    age = np.arange(n, 0, -1)
    day = (start.weekday() - age) % 7
    dates = [start.date() + dt.timedelta(days=i)
             for i in range(-n, (H+start.hour+23)//24)]
    md = np.array([d.month*100+d.day for d in dates])
    off = np.isin(md[:n], MAJOR + BRIDGE + LIGHT + EVE)
    # Partial pooling, especially for Tue-Thu.
    d = np.arange(7)[:, None]
    mid = (d >= 1) & (d <= 3) & (day >= 1) & (day <= 3)
    w = np.where(d == day, 1., np.where(mid, .5, np.where(
        (d < 5) & (day < 5), .07, np.where((d >= 5) & (day >= 5), .04, 0.))))
    # Also borrow from weeks with similar day length.
    angle = (start.timetuple().tm_yday + 10) * 2*np.pi/365
    dist = np.cos(angle - age*2*np.pi/365) - np.cos(angle + H/48*2*np.pi/365)
    time = np.exp(-age/49) + .25*np.exp(-age/365 - (dist/.4)**2)
    w = (w * time * ~off)[:, :, None] * regimes(v, day, off)
    week = quantiles(v, w)
    j = np.arange(H)
    h = (start.hour + j) % 24
    dow = (start.weekday() + (start.hour+j)//24) % 7
    q = week[:, dow, h]
    # Short memory for weather and current traffic anomalies.
    hist = y[-7*168:].reshape(7, 168)
    err = hist[-1] - np.median(hist[:-1], 0)
    shock = np.clip(err[-2:], -8, 8)
    move = (shock.mean() + shock[-1]) * .2 * np.exp(-j/3)
    trend = np.clip(np.median(err[-24:]), -3, 3) * np.exp(-j/48)
    if off[-1]:
        trend *= 0
    # Free-flow speed is bounded. The local upper tail is more informative
    # than scaling a generic symmetric interval around the median.
    weight = (.35 if H == 48 else .5) + .5*np.maximum(Q[:, None] - .5, 0)
    out = (1-weight)*b + weight*q + .4*trend + move

    # A major holiday has little commuting even compared with a Sunday.
    fri, sat, sun = week[:, 4], week[:, 5], week[:, 6]
    free = np.quantile(v[(day == 6) & ~off, 6:10], Q)[:, None]
    quiet = .5*(sun + free)
    for i, key in enumerate(md[n:]):
        if key in MAJOR:
            profile = quiet
        elif key in BRIDGE:
            profile = .75*sat + .25*fri
            if key in (703, 1224, 1231):
                profile[:, 16:] = .5*(profile[:, 16:] + quiet[:, 16:])
        elif key in LIGHT:
            profile = .5*(week[:, 0] + sat)
        elif key in EVE:
            profile = fri.copy()
            profile[:, :10] = .75*fri[:, :10] + .25*sat[:, :10]
            profile[:, 17:] = .5*(fri[:, 17:] + sat[:, 17:])
        else:
            continue
        mask = (j+start.hour)//24 == i
        f = 1. if key in MAJOR else .75
        out[:, mask] = (1-f)*out[:, mask] + f*profile[:, h[mask]]
    return np.maximum(out, 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        if len(y) >= 9*168 and np.isfinite(y).all():
            q = forecast(y, H, start, b)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return b
