"""Forecast cumulative totals by modelling new reports, in weeks."""
import numpy as np
from scipy.special import ndtri
import base

_Z = ndtri(np.arange(1, 10) / 10)[:, None]


def _forecast(y, H):
    # Remove downward revisions from the earlier totals. Limit the influence
    # of large batches on rates, while keeping the actual last total.
    y = np.minimum.accumulate(y[::-1])[::-1]
    d = np.diff(y)
    d = np.minimum(d, 3 * np.partition(d[-21:], -6)[-6] + 6)
    weeks = d.reshape(5, 7)[::-1]
    totals = weeks.sum(axis=1)
    a, b, c, e, f = totals
    if a + b + c == 0:
        return np.full((9, H), y[-1])

    # Each row starts on the same weekday as the forecast. Normalize each
    # week separately so a peak week does not dominate the weekday pattern.
    weekday = ((weeks + 1) / (totals[:, None] / 7 + 1)).mean(axis=0)
    regular = min(1., np.count_nonzero(d[-14:]) / 10)
    avg = (a + b + c) / 3
    small = 1 / (1 + avg / 100)

    # Smoothed log growth per week. Bring earlier weeks up to the level
    # of the latest week before pooling. Sparse reports use a longer mean.
    g = .4 * np.log((a + 5) / (c + 5)) + .2 * np.log((a + 5) / (b + 5))
    g = np.clip(g, -.4, .4)
    rate = .6 * a + .3 * b * np.exp(g) + .1 * c * np.exp(2 * g)
    rate = regular * rate + (1 - regular) * avg
    rate *= np.clip((a + b + c - 1) / 3, 0, 1)

    # Sustained rapid growth tends to slow. Look for turns in the last
    # few days after adjusting for reporting delays by weekday.
    slope = g
    if g > 0:
        rise = np.clip(np.log((b + c + 10) / (e + f + 10)), 0, 1)
        slope *= regular**2 * (.5 + small) * (1 - .5 * rise)
    recent = (d[-3:] + 1) / weekday[-3:]
    change = 2 * (np.sqrt(recent / (1 + (a + b) / 14)).mean() - 1)
    slope += regular * (.25 + .5 * small) * (np.clip(change, -.5, .5) - .4 * g)
    past = (c + e + f) / 3
    slow = np.clip(np.log((avg + 3) / (past + 3)), -.5, .5)
    slope += (1 - regular) * slow / (1 + past / 3)

    # Rate is centred on last week's midpoint. Dampen growth exponentially.
    t = np.arange(1, H + 1)
    elapsed = .5 + 1.5 * (1 - np.exp(-(t - .5) / 10.5))
    inc = rate / 7 * np.exp(slope * elapsed) * weekday[(t - 1) % 7]
    m = np.cumsum(inc)

    # Combine multiplicative uncertainty in the rate with count noise.
    # Even an isolated recent report can recur in the upper quantiles.
    vol = np.abs(np.diff(np.log(totals[:4] + 5))).mean()
    sigma = (.04 + .005 * t) * (1 + 2 * min(.5, vol) + 10 / np.sqrt(avg + 10))
    count = np.maximum(m, np.minimum(avg, 1) * t / 7)
    extra = np.sqrt(count + (m * sigma)**2) - m * sigma
    q = m * np.exp(_Z * sigma) + _Z * extra
    q = np.maximum.accumulate(np.maximum(0, np.rint(q)), axis=1)
    return y[-1] + q


def predict(y, H, m, freq, start, name):
    try:
        v = np.asarray(y, dtype=float)
        x = v[-36:]
        if not x.size or not np.isfinite(x).all():
            valid = np.flatnonzero(np.isfinite(v))
            if not valid.size:
                return np.zeros((9, H))
            x = np.interp(np.arange(v.size - x.size, v.size), valid, v[valid])
        if len(x) < 36:
            x = np.pad(x, (36 - len(x), 0), mode="edge")
        q = _forecast(x, H)
        if np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
