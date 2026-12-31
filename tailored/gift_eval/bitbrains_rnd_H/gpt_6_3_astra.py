"""Hourly Bitbrains R&D load. All level and shape estimates are per history."""
import numpy as np
import base

Q = np.arange(1, 10) / 10


def weighted(values, weights):
    """Quantiles of each row of weights on a common set of observations."""
    order = values.argsort()
    v = values[order]
    out = []
    for row in weights[:, order]:
        keep = row > 0
        w = row[keep]
        if w.size:
            pos = w.cumsum() - w / 2
            out.append(np.interp(Q * w.sum(), pos, v[keep]))
        else:
            out.append(np.quantile(v, Q))
    return np.array(out).T


def bursts(x, t, h, same_type, same_day, weekend, high, boost):
    # t is a negative index of a historical outcome. Its last known
    # observation for lead h+1 was at t-h-1. Compare both load and activity.
    a = np.sqrt(np.clip(x / high, 0, 1))
    def total(z):
        return np.convolve(z, np.ones(48))[:len(x)]

    avg = total(np.nan_to_num(a)) / np.maximum(total(np.isfinite(a)), 1)
    i = t - h - 1
    j = np.maximum(i, -len(x))
    d = (10 * abs(a[j] - a[-1]) * np.exp(-h / 6)
         + 5 * abs(avg[j] - avg[-1]) * np.exp(-h / 24))
    known = (i >= -len(x)) & np.isfinite(d)
    w = np.where(known, np.exp(-d), .2 * (1 - np.exp(-h / 10)))
    delta = (t - h + 12) % 24 - 12
    w *= (.03 + np.exp(-delta**2 / 24)) * np.exp(t / 288)
    w *= np.where(same_type, 1., .5) * (1 + boost * same_day)

    # If idle, distinguish new weekend jobs from long runs already underway.
    idle = np.clip(1 - 3 * np.nanmean(a[-3:]), 0, 1)
    w *= np.where(weekend & ~same_type, 1 - .8 * idle, 1.)
    run = np.minimum.accumulate(np.nan_to_num(a[j]), axis=0)
    sustained = np.minimum(run, a[t])
    w *= np.exp(-4 * np.maximum(0, sustained - a[-1]) * weekend)
    q = weighted(x[t], w)

    # Ease back towards recent quantiles after a long quiet spell.
    recent = x[t[t >= -48]]
    peak = max(np.quantile(recent, .95), recent[-1])
    strength = min(1, 2 * np.sqrt(peak / high))
    return strength * q + (1 - strength) * np.quantile(recent, Q)[:, None]


def hourly(v, t, h, same_type, same_day, scale):
    hour = (h - t) % 24 == 0
    w = hour * np.exp(t / 96) * np.where(same_type, 1., .35) * (1 + same_day)
    # Compare a candidate weekly job to the same hour on OTHER days.
    week = same_day & hour
    n = week.sum(1)
    mu = (week @ v) / np.maximum(n, 1)
    spread = np.max(abs(v - mu[:, None]) * week, axis=1)
    q = weighted(v, w * ~week)
    shift = abs(mu - q[4])
    stable = (n >= 2) & (shift > 4 * spread + (q[6] - q[2]) + .1 * scale)
    w += week * stable[:, None] * 8
    return weighted(v, w), stable


def modify(y, H, start, b):
    x = np.asarray(y, float)[-28 * 24:]
    t = np.flatnonzero(np.isfinite(x)) - len(x)
    v = x[t]
    if len(v) < 72 or t[-1] != -1 or np.ptp(v[-48:]) == 0:
        return b

    def diff(k):
        z = abs(x[k:] - x[:-k])
        z = z[np.isfinite(z)]
        return z.mean() if len(z) >= 24 else np.inf

    one, day, week = diff(1), diff(24), diff(168)
    if not np.isfinite(one + day):
        return b
    lo, center, hi = np.quantile(v, [.25, .5, .95])
    if hi <= 0:  # Too few nonzero observations to estimate the upper tail.
        return b
    scale = np.mean(abs(v - center))

    # Keep gaps on the clock. Use 22:00 on the source clock as day boundary.
    h = np.arange(H)[:, None]
    offset = start.weekday() * 24 + start.hour + 2
    past, future = (offset + t) // 24 % 7, (offset + h) // 24 % 7
    same_type = (past < 5) == (future < 5)
    same_day = past == future

    if hi > 10 * lo and one < .8 * day and week > .6 * day:
        boost = 1 + 3 * np.clip(4 * (1 - week / day), 0, 1)
        q = bursts(x, t, h, same_type, same_day, future >= 5, hi, boost)
        weight = .75
    elif day < .85 * one or week < .6 * day or one > scale:
        q, stable = hourly(v, t, h, same_type, same_day, scale)
        seasonal = day < .85 * one or week < .8 * day
        weight = np.where(stable, .9, .8 if seasonal else .5)
        # Clock patterns that drift from week to week deserve less weight.
        if day < .85 * one and week >= day and day >= .5 * scale:
            weight *= .4
    else:
        return b
    return weight * q + (1 - weight) * b


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = modify(y, H, start, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return b
