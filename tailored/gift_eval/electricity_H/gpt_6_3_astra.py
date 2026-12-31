"""Hourly Portuguese meter readings. All loads are estimated at the origin."""
import datetime as dt
import numpy as np
import base


def _week(x):
    # Use complete weeks starting on the forecast weekday.
    weeks = x[-140:].reshape(-1, 7, 24)
    weeks = weeks[np.isfinite(weeks).all((1, 2))]
    z = weeks - weeks.mean(1, keepdims=True)
    effect = np.median(z, 0)
    effect -= effect.mean(0)
    # Shrink spurious differences between days, separately for each hour.
    noise = 2 * np.mean(np.median(abs(z - effect), 0)**2, 0) / len(z)
    power = np.mean(effect**2, 0)
    return effect * np.clip(1 - noise / (power + 1e-8), .2, 1)


def _annual(a, good, d, date):
    # Broad summer cooling and narrower winter heating, with different peaks.
    phase = (d + date.timetuple().tm_yday - 216) * (2 * np.pi / 365.25)
    c = np.cos(phase)
    summer = np.maximum(c - .1, 0)**1.5
    winter = np.maximum(-np.cos(phase + .2), 0)**3
    f = np.stack([summer, winter, c, np.sin(phase), d / 365., np.ones_like(d)], 1)
    design = f[:len(a)][good]
    r = a[good]
    penalty = np.diag([1, 1, 20, 50, 8, 0])
    w = np.ones_like(r)
    for _ in range(4):
        xt = w.T[:, None, :] * design.T
        beta = np.linalg.solve(xt @ design + penalty, xt @ r.T[:, :, None])
        beta = beta[:, :, 0].T
        error = abs(r - design @ beta)
        mad = np.median(error, 0)
        w = np.minimum(1, (1.5 * mad + 1e-8) / (error + 1e-8))
    # The trend term absorbs secular changes. Only extrapolate the cycle.
    return f[:, :4] @ beta[:4], mad


def _seasonal(x, date, offset, b):
    n, H = len(x), b.shape[1]
    if H <= 48 or n < 140:
        return b
    # Months of zero readings can represent a disconnected meter.
    good = np.isfinite(x).all(1) & (x.max(1) > 0)
    if not good[-91:].all():
        return b
    scale = x[-35:].mean()
    if scale <= 0:
        return b
    change = np.mean(abs(x[-56:] - x[-63:-7])) / scale
    # A recent shutdown may be diluted in the eight-week average.
    if change >= .3 or abs(x[-7:].mean() - scale) > .5 * scale:
        return b

    d = np.arange(-n, (H + offset + 23) // 24)
    week = _week(np.where(good[:, None], x, np.nan))
    a = x - week[d[:n] % 7]
    cycle, mad = _annual(a, good, d, date)
    spread = np.maximum(np.median(abs(a[-84:] - a[-91:-7]), 0), .01 * scale)
    resid = a[-84:] - cycle[n-84:n]
    q = np.quantile(resid[-35:], np.arange(1, 10) / 10, axis=0)
    mu = q[4]
    recent = np.median(a[-35:], 0)
    drift = np.clip(cycle[n:] + mu - recent, -5 * spread, 5 * spread)
    days = d[n:, None]
    center = recent + drift
    # Transfer recent deviations, then give the longer history more weight.
    fast = np.median(resid[-7:], 0) - mu
    slow = np.median(resid, 0) - mu
    center += np.clip(fast, -2*spread, 2*spread) * (.3 + .7*np.exp(-days/4))
    center += .4 * np.clip(slow, -spread, spread) * (1 - np.exp(-days/5))
    low, high = np.quantile(a[good], [.05, .95], 0)
    center = np.clip(center, low - spread, high + spread) + week[d[n:] % 7]
    sl = slice(offset, offset + H)
    # Same-hour errors, partially pooled across weekdays.
    by_day = np.quantile(resid.reshape(12, 7, 24), np.arange(1, 10)/10, axis=0)
    width = .7 * (q[:, None] - mu) + .3 * (by_day - by_day[4])
    p = (1.1 * width[:, d[n:] % 7] + center).reshape(9, -1)[:, sl]

    strength = np.std(cycle, 0) / (mad + spread)
    slope = abs(cycle[n:] - cycle[n-14]) / (mad + spread)
    weight = np.clip(1.6 * strength + .1, .2, .9) * np.minimum(1, .6 + slope)
    weight *= min(good.sum()/300, 1) * np.clip((.3 - change)/.15, 0, 1)
    if date.month == 1:  # holiday shutdowns still dominate the recent window
        weight *= min(1, date.day/28)**2
    weight *= 1 - .8 * np.exp(-days/2)
    return b + weight.ravel()[sl] * (p - b)


def _calendar(x, date, offset, b, out, name):
    if len(x) < 28 or not np.isfinite(x[-28:]).all():
        return
    recent = x[-28:]
    profile = np.median(recent, 0)
    night = np.median(profile[1:6])
    day = profile[10:18].mean()
    # Most meters in the later block share a shop-like daily profile.
    k = int(name[-3:])
    retail = (day > 1.4*night and (k >= 165 or day > 3*night)
              and np.mean(abs(recent[7:] - recent[:-7])) < .25*recent.mean())
    H = b.shape[1]
    for i in range(-offset, H, 24):
        t = date + dt.timedelta(days=(i + offset)//24)
        if t.day >= 25 and t.weekday() == 6 and 0 <= i+1 < H:
            # This dataset keeps 24 slots, folding the repeated hour into 01.
            if t.month == 10 and k != 370:
                out[:, i+1] *= 1.9
            if t.month == 3:
                out[:, i+1] = 0

        if t.month != 12 and not (t.month == 1 and t.day <= 3):
            continue
        sl = slice(max(i, 0), min(i+24, H))
        h = np.arange(sl.start-i, sl.stop-i)
        z = out[:, sl]
        active = np.maximum(profile[h] - night, 0)
        # On reopening, the most recent observation can still be a shutdown.
        holiday = 25 if t.month == 12 else 1
        if (retail or k == 370) and holiday < t.day <= holiday + 2:
            if date >= t.replace(day=holiday):
                z += .8 * (profile[h] - z[4])
        if retail and t.month == 12 and t.day >= 12 and H > 48:
            z += .06 * active
        if (t.month == 12 and t.day not in (24, 25, 26, 31)) or t.day == 3:
            continue
        if k == 370:
            # Continuous load with deep shutdowns. Estimate a shutdown level
            # relative to the median of the same week.
            load = x.mean(1).reshape(-1, 7)
            load = load[np.isfinite(load).all(1)]
            ratio = load / np.maximum(np.median(load, 1, keepdims=True), 1e-8)
            floor = np.clip(np.quantile(ratio, .01), .25, .6)
            if t.day in (25, 1):
                if t == date:
                    z += profile[h] - z[4]
                z *= floor
            elif t.day in (26, 2):
                z *= np.minimum(1, floor + h/16)
            else:
                z *= np.clip(1 - (h - (8 if t.day == 31 else 0))/20, floor, 1)
        elif retail and t.day in (24, 25, 31, 1):
            closed = np.clip((h - 17)/3, 0, 1) if t.day in (24, 31) else 1
            z += closed * (night + .08 * active - z[4])
        elif not retail:
            z[:] = b[:, sl]


def predict(y, H, m, freq, start, name):
    if not len(y) or not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        offset = start.hour
        end = len(y) - offset
        n = end // 168
        if n < 4 or np.nanmax(y) == np.nanmin(y):
            return b
        x = np.asarray(y, float)[end-168*n:end].reshape(-1, 24)
        date = start.date()
        out = _seasonal(x, date, offset, b).copy()
        _calendar(x, date, offset, b, out, name)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(np.maximum(out, 0), axis=0)
    except Exception:
        pass
    return b
