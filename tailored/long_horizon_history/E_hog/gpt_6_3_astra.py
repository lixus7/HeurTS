"""Minneapolis hourly demand. All levels are estimated at the forecast origin."""
import datetime
import numpy as np
import base

W = 7 * 24
COOL = (1, 8, 22)
RELATIVE = (7, 13)
_CACHE = {}


def _curve(d, j):
    phase = 2 * np.pi / 365.25
    cold = ((1 + np.cos(phase * (d - 18))) / 2) ** 2.5
    cols = [np.ones_like(d), cold]
    if j in COOL:
        shift, power = (6 * 7, 2.5) if j == 22 else (4 * 7, 8)
        cols.append(((1 - np.cos(phase * (d - shift))) / 2) ** power)
    return np.stack(cols, -1)


def _fit(v, first, j):
    if j in RELATIVE:
        return np.array([.4, 1.]), None
    v = np.asarray(v, float)
    y = v[:len(v) // 24 * 24].reshape(-1, 24).mean(1)
    x = _curve(first.timetuple().tm_yday + np.arange(len(y)) + .5, j)
    keep = np.isfinite(y)
    if j == 2:
        keep &= y > 0
    x, y = x[keep], y[keep]
    if not len(y) or y.mean() <= 0:
        return None, None
    # Early origins may have seen only one season.
    if np.ptp(x[:, 1]) < .5 or (j in COOL and x[:, 2].max() < .8):
        b = np.array([.4, 1.])
        if j in COOL:
            b = np.array([.4, .2, 1.]) if j == 22 else np.array([.65, 1., .65])
        b *= y.mean() / (x @ b).mean()
    else:
        b = np.linalg.lstsq(x, y, rcond=None)[0].clip(0)

    if j != 5:
        return b, None
    v = v[(-first.weekday() % 7) * 24:]
    weeks = v[:len(v) // W * W].reshape(-1, W)
    weeks = weeks[weeks.mean(1) > 0]
    if not len(weeks):
        return b, None
    means = weeks.mean(1)
    return b, (weeks / means[:, None], means)


def _closed(d):
    m, a, w = d.month, d.day, d.weekday()
    # Fourth Thursday in November and the Friday immediately after it.
    thanksgiving = m == 11 and w in (3, 4) and (a - 1 - (w - 3)) // 7 == 3
    return (m == 5 and w == 0 and a >= 25 or m == 7 and a == 4
            or m == 9 and w == 0 and a <= 7
            or thanksgiving or m == 12 and a == 25)


def _office(y, start, h, weekly):
    weeks, means = weekly
    recent = y[-4 * W:].reshape(4, W)
    near = np.argsort(abs(means - recent.mean()))[:8]
    hist = recent.mean() * np.median(weeks[near], axis=0)
    offset = start.weekday() * 24 + start.hour
    idx = (offset + h) % W
    local = np.median(recent, axis=0)
    target = (local[h % W] + hist[idx]) / 2
    days = (start.hour + h) // 24
    closed = [_closed(start.date() + datetime.timedelta(k)) for k in range(days[-1] + 1)]
    return np.where(np.array(closed)[days], hist[6 * 24 + idx % 24], target)


def _lodging(y, center, start, h):
    low, high = np.percentile(y, [10, 97])
    if high <= 4 * low:
        return center
    idle = np.median(y) < high / 4
    weight = 1 - np.exp(-h / 24)
    if 5 <= start.month <= 8:
        if not idle and np.median(y[-24:]) > high / 4:
            return center
        hour = (start.hour + h) % 24
        day = (start.weekday() + (start.hour + h) // 24) % 7
        daytime = (hour >= 9) & (hour < 20)
        use = .15 * (day < 5) * (.5 + (day >= 2) + .8 * daytime)
        target = low + (high - low) * use
        left = (datetime.date(start.year, 9, 1) - start.date()).days
        weight *= .8 * np.clip((left - (start.hour + h) / 24) / 14, 0, 1)
    elif idle and y[-3 * 24:].mean() > high / 2:
        target = y[-3 * 24:].reshape(-1, 24).mean(0)[h % 24]
        weight *= .5
    else:
        return center
    return center + weight * (target - center)


def _anchor(a):
    return (a.mean() + a[-W:].mean()) / 2


def _forecast(y, c, start, j, b, weekly, d):
    h = np.arange(len(c))
    if j == 0:
        return _lodging(y, c, start, h)
    if b is None or np.ptp(y[-W:]) == 0:
        return c
    x = _curve(d + np.arange(-len(y), len(h)) / 24, j)
    normal = x @ b
    heat = x[len(y):, 1]
    ref, level = _anchor(normal[:len(y)]), _anchor(y)
    if ref <= 0:
        return c
    ratio = level / ref
    change = normal[len(y):] - ref
    fall = min(1., y[-W:].mean() / y.mean())
    tail = c[-2 * W:].mean()
    if j in RELATIVE:
        drift = ratio * change
        if j == 13:
            # Highly variable winter loads: shrink towards recent usage.
            drift = (1 - heat[0]) * drift + .5 * (level - tail)
    else:
        # A mild autumn week need not imply a small winter peak.
        gain = np.where(change < 0, ratio, heat + (1 - heat) * min(1., ratio))
        pull = .65 if j in COOL else heat
        spread = y.std()
        drift = gain * change + np.clip(pull * (ref - level), -spread, spread)
    if j in (6, 18):
        # Both buildings can stay almost idle well into the autumn.
        drift *= np.where(drift > 0, np.sqrt(heat), 1.)
    if j not in COOL:
        strength = .5 + (heat + heat[0]) / 2
        drift *= np.where(drift < 0, fall * np.minimum(1, strength), strength)
    decay = np.exp(-h / ((4 if j == 22 else 2) * 24))
    adjusted = c + (1 - decay) * np.maximum(drift, -.4 * c)
    if j in COOL:
        # During cooling season, anchor the base's distant weeks to metered load.
        adjusted += (1 - decay) * x[len(y):, 2] * (level - tail)
    if j in RELATIVE or j == 6:
        return adjusted
    if weekly is not None:
        return adjusted + .65 * (1 - decay) * (_office(y, start, h, weekly) - c)

    # Preserve the base's hourly schedule, particularly in mild weather.
    shape = y.reshape(-1, 24).mean(0) - y.mean()
    now = (y[-6:] - shape[-6:]).mean()
    model = shape[h % 24] + decay * now + (1 - decay) * (level + drift).clip(0)
    model += (y[-1] - shape[-1] - now) * np.exp(-h / 6)
    weight = .5 if j in COOL else heat / 2
    return adjusted + weight * fall * (model - adjusted)


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        key = past['key']
        if key not in _CACHE:
            _CACHE.clear()
            _CACHE[key] = {}
        cache = _CACHE[key]
        j = int(name[-3:])
        if j == 4:
            return q
        if name not in cache and j:
            first = past['first']
            if isinstance(first, dict):
                first = first[name]
            v = past['series'][name]
            # Use the same continuous time axis on both sides of New Year.
            day = first.timetuple().tm_yday + len(v) / 24
            cache[name] = (*_fit(v, first, j), day)
        b, weekly, day = cache.get(name, (None, None, 0))
        center = q.mean(0)
        target = _forecast(np.asarray(y, float), center, start, j, b, weekly,
                           day + start.hour / 24).clip(0)
        out = (q + (target - center)).clip(0)
        pos = out.mean(0)
        out *= np.divide(target, pos, out=np.ones_like(pos), where=pos > 0)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q
