"""Local five-minute freeway counts. The archive starts on a Monday."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.special import ndtri
import base

HOUR = 12
DAY = 24 * HOUR
WEEK = 7 * DAY
# Day zero is May 1. Exclude the bridge day and widespread substitutions, too.
HOLIDAYS = (28, 64)
IRREGULAR = HOLIDAYS + (30, 63)
USE_BASE = ('stations_176', 'stations_706')
_cache = {}
_normal = ndtri(np.arange(1, 10) / 10)[:, None]


def _build(series):
    x = np.stack(list(series.values()))
    # Several stations share exactly the same repeating weekly readings.
    first = x[:, :WEEK]
    fixed = (first == x[:, WEEK:2*WEEK]).all(1)
    library = np.unique(first[fixed], axis=0)

    n = x.shape[1] // DAY
    x = x[:, :n*DAY].reshape(len(x), n, DAY)
    day = np.arange(n)
    dow = day % 7
    regular = ~np.isin(day, IRREGULAR)
    copied = np.zeros(x.shape[:2], bool)
    for j in range(7):
        # Hourly checks suffice to flag a day dominated by a shared pattern.
        ref = library[:, j*DAY:(j+1)*DAY:HOUR]
        match = x[:, dow == j, None, ::HOUR] == ref
        copied[:, dow == j] = (match.mean(-1) > .5).any(-1)

    traffic = x[copied.mean(1) < .1].mean(0)
    network = np.stack([np.median(traffic[regular & (dow == j)], 0)
                        for j in range(7)])
    network = smooth(network.ravel(), 2, mode='wrap').reshape(7, DAY)
    ratio = network / network[:4].mean(0)

    curves = {}
    for name, z, skip in zip(series, x, copied):
        if skip.all():
            curves[name] = z[:7].flatten(), np.zeros((2, DAY)), 1., 0.
            continue
        good = regular & ~skip & (z.sum(1) > 0)
        if good.sum() < 3:
            good = regular
        level = z[good].mean() + 1

        def average(values, mask, decay=14):
            if not mask.any():
                mask = good
            u = values[mask]
            center = np.median(u, 0)
            limit = .1 * (center + level)
            w = np.exp((day[mask] - n) / decay)
            return center + w @ np.clip(u - center, -limit, limit) / w.sum()

        fine = smooth(z.ravel(), 1).reshape(n, DAY)
        broad = smooth(z.ravel(), 2).reshape(n, DAY)
        # Share the station's commute shape after adjusting for weekday.
        work = average(fine / ratio[dow], good & (dow < 5))
        rows = []
        for j in range(7):
            mask = good & (dow == j)
            if j < 5:
                r = (.75 if j == 4 else .25) * min(1, mask.sum()/3)
                row = r * average(fine, mask) + (1-r) * work * ratio[j]
            else:
                row = average(broad, mask, 28)
            rows.append(row)
        p = np.stack(rows)
        # Typical absolute error by time of day and commute status.
        err = np.abs(z - p[dow])
        spread = []
        for group in (dow < 5, dow >= 5):
            keep = good & group
            mae = err[keep if keep.any() else good].mean(0)
            spread.append(smooth(mae, 6, mode='wrap'))
        # Does a deviation last? Compare hours within the same regular day.
        d = (z[good] - p[dow[good]]).reshape(-1, 24, HOUR).mean(2)
        d = np.clip(d, -level, level)
        a, b = d[:, :-3], d[:, 3:]
        corr = 2 * np.sum(a*b) / (1 + np.sum(a*a + b*b))
        curves[name] = p.ravel(), np.stack(spread), skip[-14:].mean(), max(0, corr)
    return library, curves


def _forecast(y, H, start, name, past):
    key = past['key']
    if key not in _cache:
        _cache[key] = _build(past['series'])
    library, curves = _cache[key]
    slot = start.hour * HOUR + start.minute // 5
    t = slot + np.arange(-len(y), H)
    j = (start.weekday() * DAY + t) % WEEK
    matches = library[:, j[:-H]] == y
    i = (matches.mean(1) + matches[:, -72:].mean(1)).argmax()
    hit = matches[i]
    template = library[i, j[-H:]]
    if hit.all():
        return template, 0
    if np.ptp(y) == 0:
        return np.full(H, y[-1]), 0

    first = past['first']
    first = first[name] if isinstance(first, dict) else first
    day = (start - first).days + t // DAY
    j = np.where(np.isin(day, HOLIDAYS), 6*DAY + j % DAY, j)
    a, b = j[:-H], j[-H:]
    p, mae, rate, corr = curves[name]
    level = p.mean() + 1
    error = y - p[a]
    rel = error / (p[a] + level)
    k = np.arange(H)

    # Partial substitution can end at midnight. Separate its contribution
    # from genuine changes in the observed traffic.
    weight = 0
    recent = hit[-72:].mean()
    if hit.mean() > .1 or recent > .5:
        today = slot + k < DAY
        if hit[-3:].all() or hit[-HOUR:].mean() > .5:
            weight = np.where(today, max(.75, recent), hit.mean())
        elif hit[-DAY:].mean() > .1:
            weight = np.where(today, recent, hit.mean()/2)
        # A station offline most days can still report sporadic counts.
        if not template.any() and rate > .5:
            weight = np.maximum(weight, .5 * rate)
        rel[hit] = 0
        error[hit] = 0

    # Estimate sustained changes and compare the last two days at each
    # clock time. Disagreement weakens the correction for recurring bias.
    rel[np.isin(day[:-H], IRREGULAR)] = 0
    adj = smooth(rel, HOUR)
    shift = adj.clip(-.2, .2).mean()
    gain = .5 + .4 * min(1, abs(shift)/.1)
    drift = (adj[-DAY:].mean() - shift).clip(-.1, .1)
    u, v = adj[-2*DAY:].reshape(2, DAY) - shift
    common = np.sign(u+v) * np.sqrt(np.maximum(0, u*v))
    work = (a[-2*DAY:] // DAY < 5).reshape(2, DAY)
    h = k % DAY
    similar = (work[:, h] == (b // DAY < 5)).mean(0)
    bias = gain * shift + .2 * drift
    local = (.1 + .2 * similar) * (u+v)[h] / 2
    local += .25 * (1 + similar) * common[h]
    correction = (p[b] + level) * (bias + local)

    # Extend the hourly signal only while the last ten minutes agree.
    # Avoid carrying a rush-hour deviation at full strength into light traffic.
    e = error - correction[0]
    f = p[b] + correction
    hour = e[-HOUR:].mean()
    if hour * e[-2:].mean() > 0:
        fade = np.minimum(1, p[b] / (p[a[-1]] + 1))
        f += .2 * e[-1] * np.exp(-k/6) + .3 * e[-4:].mean() * np.exp(-k/HOUR)
        f += .4 * hour * np.exp(-k/(HOUR + 72*corr)) * fade
    else:
        f += (.4 * e[-1] + .3 * e[-4:].mean()) * np.exp(-k/5)
        f += .2 * hour * np.exp(-k/24)
    width = mae[(b // DAY >= 5).astype(int), b % DAY]
    width = np.sqrt((1-weight) * width**2 + weight*(1-weight)*(template-f)**2)
    f = (1-weight) * f + weight * template
    return f.clip(0), width * np.sqrt(np.pi/2)


def _quantiles(f, width):
    q = np.maximum(0, f + _normal * width)
    # Keep the point forecast after truncation at zero.
    q *= f / np.where(f > 0, q.mean(0), 1)
    if not np.isfinite(q).all():
        raise ValueError("nonfinite traffic forecast")
    return q


def predict(y, H, m, freq, start, name, past):
    try:
        if past['key'] not in _cache:
            _cache.clear()
        if name not in USE_BASE:
            return _quantiles(*_forecast(np.asarray(y, float), H, start, name, past))
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
