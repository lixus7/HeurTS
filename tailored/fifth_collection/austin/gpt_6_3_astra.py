"""Austin city service requests, daily counts by district."""
import datetime as dt

import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]


def _root(count):
    return 2 * np.sqrt(np.maximum(count, 0) + 3 / 8)


def _counts(z):
    return np.maximum((np.maximum(z, 0) / 2) ** 2 - 3 / 8, 0)


def _calendar(start, n, card):
    # The index labels whole service dates. Do not shift midnight UTC back a day.
    dates = [start.date() + dt.timedelta(days=i) for i in range(-n, 7)]
    doy = np.array([d.timetuple().tm_yday for d in dates])
    mid = np.array([16, 45, 75, 106, 136, 167, 197, 228, 258, 289, 319, 350])
    season = np.interp(doy, mid, card['months'], period=365).reshape(-1, 7)
    events = card['days']
    # July 5 was still part of the Independence Day weekend.
    special = np.array([
        (d.month, d.day) == (7, 5) or
        (d in events and (events[d][0].sum() > 0 or abs(events[d][1]) > .04))
        for d in dates[:-7]
    ]).reshape(-1, 7)
    return np.exp(season[-1] - season[:-1]), special, dates[-7:]


def _profile(x, valid):
    # Rows run from Sunday to Saturday, oldest first. Estimate one robust
    # mean per column, but pool recent changes in level across the whole week.
    age = np.arange(len(x) - 1, -1, -1)[:, None]
    w = valid * 2. ** (-age / 10)
    mu = (x * w).sum(0) / w.sum(0)
    for _ in range(4):
        clipped = np.clip(x, mu - 2.2, mu + 2.2)
        mu = (clipped * w).sum(0) / w.sum(0)

    # A short history gives a noisy estimate of what a normal week looks like.
    recent = valid * .4 ** age
    support = min(1., w.sum() / (7 * 7))
    level = .7 * support * np.sum(recent * (clipped - mu)) / recent.sum()

    # The most recent week is the opposite phase to the forecast.
    same_phase = age % 2 == 1
    same, other = valid & same_phase, valid & ~same_phase
    pairs = np.minimum(same.sum(0), other.sum(0))
    weights = 2. ** (-age / 6)

    def mean(mask):
        v = weights * mask
        return (clipped * v).sum(0) / np.maximum(v.sum(0), 1e-9)

    alternate = .25 * np.minimum(1., pairs / 4) * (mean(same) - mean(other)) / 2
    center = mu + level + alternate
    center[1:6] += .10 * (mu[1:6].mean() - mu[1:6])

    # Shrink noisy day-specific dispersions toward a common count-noise scale.
    spread = np.sqrt((w * (x - mu) ** 2).sum(0) / w.sum(0))
    spread = .75 * 1.5 + .25 * np.clip(spread, 1., 2.5)
    return center, spread


def _holidays(center, spread, dates, events):
    # Use the district's typical weekend as the reference for city closures.
    normal = _counts(center)
    for j, date in enumerate(dates):
        if date not in events:
            continue
        like, log_scale = events[date]
        mix = like.sum()
        target = normal[j]
        if mix:
            weekend = (like[6] * normal[0] + like[5] * normal[6]) / mix
            if log_scale < -.15:  # major closure
                mix = max(mix, .85)
            target += mix * (weekend - target)
        target *= np.exp(log_scale)

        # Some deferred weekday requests arrive on reopening.
        if j and not mix and log_scale > 0 and dates[j - 1] in events:
            prev = events[dates[j - 1]][0].sum()
            target += .2 * prev * max(normal[j - 1] - normal[0], 0)
        center[j] = _root(target)
        spread[j] *= 1 + .25 * min(1., mix + 3 * abs(log_scale))


def _forecast(y, start, name):
    n = min(16, len(y) // 7) * 7
    card = base.CARD[name]
    factor, off, dates = _calendar(start, n, card)
    counts = np.asarray(y[-n:], float).reshape(-1, 7)
    valid = np.isfinite(counts) & ~off
    if np.min(valid.sum(0)) < 3:
        return None
    x = _root(np.where(valid, counts, 0) * factor)
    center, spread = _profile(x, valid)
    _holidays(center, spread, dates, card['days'])
    return _counts(center + spread * _Z)


def predict(y, H, m, freq, start, name):
    try:
        if H == 7 and m == 7 and freq == 'D' and start.weekday() == 6 and len(y) >= 28:
            q = _forecast(y, start, name)
            if q is not None and q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
