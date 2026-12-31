"""Bay Area freeway counts, local days starting on Monday 2018-01-01."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.special import stdtrit
import base


_cache = {}
_Q = stdtrit(5, np.arange(1, 10) / 10)[:, None] / stdtrit(5, .75)
_MLK, _SUPER_BOWL, _PRES = 14, 34, 49


def smooth(x, width):
    return gaussian_filter1d(x, width, axis=-1, mode="nearest")


def prepare(past):
    """Build all stations' profiles from complete days before this midnight."""
    size = past["per_day"]
    series = past["series"]
    x = np.stack(list(series.values()))
    n = x.shape[1] // size
    a = x[:, :n*size].reshape(len(x), n, size).transpose(1, 0, 2)
    day = np.arange(n)
    w = np.exp((day - n) / 14)
    w[day < 7] /= 3
    w[np.isin(day, [0, _MLK, _PRES])] = 0
    profiles, spread = [], []
    for types in (range(5), range(5, 7)):
        use = np.isin(day % 7, types) & (w > 0)
        v = a[use]
        which = day[use] % 7
        weight = w[use, None, None]
        if types.start == 5:
            # Fewer comparable days on weekends. Super Bowl Sunday was atypical.
            weight = np.sqrt(weight)
            weight[day[use] == _SUPER_BOWL] /= 4

        # Estimate the shared demand curve first so a station's own profile
        # does not have to learn every weekday from just a few observations.
        level = np.median(v, axis=0)
        floor = level.mean(1, keepdims=True) / 10
        ratios = (v + floor) / (level + floor)
        network = smooth(np.median(ratios, axis=1), 4)[:, None, :]
        z = v / network
        mid = np.median(z, axis=0)
        lim = (mid + floor) / 4
        trimmed = mid + (z - mid).clip(-lim, lim)
        common = smooth((trimmed * weight).sum(0) / weight.sum(), 1)
        mad = smooth(np.median(np.abs(z - common), axis=0), 4)

        for k in types:
            same = which == k
            wk = weight[same] / weight[same].sum()
            factor = (network[same] * wk).sum(0)
            dev = (wk * (z[same] - common).clip(-lim, lim)).sum(0)
            blend = 2/3 if k >= 4 else 1/6
            profiles.append((common + blend * smooth(dev, 2)) * factor)
            spread.append(mad * factor * np.sqrt(1 + 1/len(v)))

    mon, sun = profiles[0], profiles[6]
    holiday = (mon + sun) / 2
    if n > _MLK:
        holiday = (holiday + smooth(a[_MLK], 2)) / 2
    profiles.append(holiday)
    spread.append(spread[0] + np.abs(mon - sun) / 4)

    # Some stations switch to one of the same exact weekly templates.
    week = 7 * size
    last = x[:, -week:]
    repeats = (last == x[:, -2*week:-week]).all(1)
    fixed = np.unique(last[repeats], axis=0)

    # At busy hours look for at least five zeros in a half hour.
    # Ignore extended outages and use a third of the observed gap frequency.
    zero = a[-3:] == 0
    gaps = (uniform_filter1d(zero.astype(float), 6) > .8)
    gaps &= zero.sum(2, keepdims=True) < size / 2
    busy = np.min(profiles[:7], axis=0) > np.mean(profiles[:7], axis=(0, 2))[:, None] / 2
    count = gaps.sum(0)
    risk = smooth(np.where(busy & (count >= 2), count / (3 * len(zero)), 0), 2)
    return (dict(zip(series, range(len(x)))), fixed, x.shape[1],
            np.maximum(profiles, 0), np.array(spread), risk)


def forecast(y, H, start, name, past):
    size = past["per_day"]
    key = past["key"]
    if key not in _cache:
        _cache.clear()
        _cache[key] = prepare(past)
    names, fixed, end, profile, scale, risk = _cache[key]
    j = names[name]
    pos = round((start - past["first"][name]).total_seconds() / 300)
    t = np.arange(-len(y), H)
    idx = (pos - end + t) % (7 * size)
    for row in fixed:
        if np.mean(y[-size:] == row[idx[:-H][-size:]]) > .8:
            return np.tile(row[idx[-H:]], (9, 1))

    day, slot = divmod(pos + t, size)
    kind = np.where((day == _MLK) | (day == _PRES), 7, day % 7)
    p = profile[kind, j, slot]
    ref, future = p[:-H], p[-H:]
    diff = y - ref
    good = (y > 0) | (ref < ref.mean() / 3)
    weights = np.exp(t[:-H] / (size / 2)) * good
    shift = np.clip(weights @ diff / (weights @ ref + 1), -.5, 1)
    # A level change is more likely to persist within the current day.
    today = day[-H:] == day[-H]
    offset = shift * future * (1 + 2 * today) / 6

    lag = smooth(diff * good, 8)
    group = (kind >= 5).astype(int) + (kind == 7)
    k = np.arange(H)
    prev = k % size - size
    for i in (prev, prev - size):
        offset += lag[i] * (group[:-H][i] == group[-H:]) / 6

    recent = np.average(diff, weights=np.exp(t[:-H] / 4))
    pred = future + offset + (recent - offset[0]) * np.exp(-(k + 1) / 24)
    if not good[-3:].any():
        pred = future * (1 - np.exp(-k / 48))
    pred *= 1 - risk[j, slot[-H:]]
    width = scale[kind[-H:], j, slot[-H:]]
    return np.maximum(0, pred + _Q * width)


def predict(y, H, m, freq, start, name, past):
    try:
        q = forecast(np.asarray(y, float), H, start, name, past)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
