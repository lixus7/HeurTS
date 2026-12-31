"""Boston service requests by opening date. Each call uses only one district."""
from datetime import date, timedelta

import numpy as np
from scipy.special import ndtri

import base


# Monday first. Summer starting values, before fitting the district's weekend gap.
_WEEK = np.array([1., 1., 1., 1., .94, .68, .65])
_Z = ndtri(np.arange(1, 10) / 10.)[:, None]
_FALL = date(2026, 9, 1)

# These days do not represent the ordinary level. In particular the annual
# apartment turnover raises requests well beyond the first day of September.
_OMIT = {(7, 3), (7, 4), (9, 7), (10, 12), (11, 11), (11, 25),
         (11, 26), (11, 27), (11, 28), (12, 24), (12, 25), (12, 26)}


def _location(x, weights):
    """Exponentially weighted Huber location on log counts."""
    mu = np.average(x, weights=weights)
    for _ in range(5):
        w = weights / np.maximum(1., np.abs(x - mu) / .18)
        mu = np.average(x, weights=w)
    return mu


def _calendar(days, ordinary, sunday):
    # Closures are compared with a *typical* Sunday, independent of a spike
    # on the Saturday just observed. Other effects multiply the usual day.
    closures = {(9, 7): 1.10, (10, 12): 1.10, (11, 11): 1.20,
                (11, 26): .65, (12, 25): .55}
    nearby = {(9, 6): .92, (10, 11): .92, (9, 8): 1.05, (10, 13): 1.05,
              (11, 12): 1.03, (11, 25): .90, (11, 27): .75,
              (11, 28): .90, (11, 29): .95, (11, 30): 1.05,
              (12, 21): .95, (12, 22): .95, (12, 23): .85,
              (12, 24): .65, (12, 26): .85}
    for i, d in enumerate(days):
        key = (d.month, d.day)
        if key in closures:
            ordinary[i] = sunday[i] * closures[key]
        else:
            ordinary[i] *= nearby.get(key, 1.)


def _adjust(y, start, b):
    n, h = len(y), b.shape[1]
    offsets = np.arange(-n, h)
    dow = (start.weekday() + offsets) % 7
    weekend = dow >= 5
    fall_days = (start - _FALL).days + offsets
    days = [start + timedelta(days=i) for i in range(-n, h)]
    keep = np.array([(d.month, d.day) not in _OMIT for d in days[:n]])
    keep &= (fall_days[:n] < -3) | (fall_days[:n] > 3)
    keep &= np.isfinite(y) & (y > 0)
    we = weekend[:n][keep]
    if we.sum() < 5 or (~we).sum() < 12 or keep[-14:].sum() < 5:
        return b

    # A weak autumn decline, with slightly less weekend activity as days
    # shorten. Both history and horizon use the same seasonal adjustment.
    season = -.003 * np.maximum(fall_days, 0)
    weekend_shift = -.08 * np.clip((fall_days + 10) / 42., 0., 1.)
    profile = np.log(_WEEK[dow]) + season + weekend * weekend_shift
    x = np.log(y[keep]) - profile[:n][keep]
    age = -offsets[:n][keep]

    # Estimate the district effect slowly, shrinking small samples towards
    # the shared profile. Estimate the current level much faster.
    w = np.exp2(-age / 35.)
    gap = _location(x[we], w[we]) - _location(x[~we], w[~we])
    gap *= w[we].sum() / (w[we].sum() + 7.)
    residual = x - gap * we
    level = _location(residual, np.exp2(-age / 5.))
    center = np.exp(level + profile[n:] + gap * weekend[n:])
    sunday = _WEEK[6] * np.exp(level + season[n:] + weekend_shift[n:] + gap)
    _calendar(days[n:], center, sunday)
    if dow[n] == 6 and keep[-1]:
        center[0] *= np.exp(.25 * np.clip(residual[-1] - level, -.45, .45))

    # Mix quantiles. The count component allows both sampling noise and
    # proportional fluctuations in demand. Retain some of base's asymmetry.
    spread = np.sqrt(center + (.14 * center) ** 2)
    local = center + _Z * spread
    return .75 * local + .25 * b


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, dtype=float)
    good = y[np.isfinite(y)]
    if not good.size:
        return np.zeros((9, H))
    try:
        b = base.base(y, H, m, freq, start, name)
        if b.shape != (9, H) or not np.isfinite(b).all():
            raise ValueError("invalid baseline")
    except Exception:
        b = np.repeat(np.quantile(good, np.arange(1, 10) / 10.)[:, None], H, axis=1)
    try:
        q = _adjust(y, start.date(), b)
        if q.shape == b.shape and np.isfinite(q).all():
            return np.maximum(0., np.sort(q, axis=0))
    except Exception:
        pass
    return b
