"""Seven local calendar days of NYC service requests, starting on Sunday."""
import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]
_END = [0, 6]  # weeks stored Sunday through Saturday


def _calendar(start, n, card):
    """Daily log adjustments and exclusions for estimating ordinary weeks."""
    effect = np.zeros(n + 7)
    sunday = np.zeros(n + 7)
    omit = np.zeros(n, dtype=bool)
    for date, (like, change) in card['days'].items():
        j = n + (date - start.date()).days
        if not 0 <= j < n + 7:
            continue
        effect[j] = change
        sunday[j] = like[6]
        # Labor Day, the October Monday holiday and Veterans Day share
        # a modest office-closure effect, even in areas with busy Sundays.
        if (date.month, date.day) in ((9, 7), (10, 12), (11, 11)):
            effect[j], sunday[j] = -.16, 0.
        if j < n and (abs(effect[j]) >= .13 or sunday[j] > .4
                      or (date.month, date.day) == (7, 5)):
            omit[j] = True

    # The recent level already includes most of the seasonal movement.
    # Apply half of the card's change since the effective age of that level.
    day = start.timetuple().tm_yday + np.arange(7)
    mid = np.arange(12) * (365.25 / 12) + 15.5
    curve = np.interp(np.r_[day, day[0] - 15], mid, card['months'], period=365.25)
    effect[n:] += .5 * (curve[:-1] - curve[-1])
    return effect, sunday, omit


def _average(x, age, weeks):
    w = np.exp(-age / weeks)
    return np.nansum(w * x, axis=0) / (w * np.isfinite(x)).sum(axis=0)


def _spread(x):
    """Partially pool weekly differences of log counts across days."""
    d = np.clip(np.diff(x, axis=0), -.5, .5)
    var = .5 * d ** 2
    work = np.sqrt(np.nanmean(var[:, 1:6]))
    all_days = np.sqrt(np.nanmean(var))
    # Counting variation plus overdispersion from weather, events, etc.
    prior = np.sqrt(np.exp(-np.nanmedian(x)) + .12 ** 2)
    pooled = .4 * work + .25 * all_days + .35 * prior
    typical = pooled * np.array([1.45, 1.05, 1., 1., 1., 1.05, 1.2])
    return .85 * typical + .15 * np.sqrt(np.nanmean(var, axis=0))


def _ordinary(x):
    age = np.arange(len(x) - 1, -1, -1)[:, None]
    # A single spike should not set the level of the following week.
    center = np.nanmedian(x, axis=0)
    x = center + np.clip(x - center, -.45, .45)
    work = np.nanmean(x[:, 1:6], axis=1, keepdims=True)
    level = _average(work, age, 2)[0]
    delta = _average(x - work, age, 8)
    # Weekday offsets are noisy with only a few observations per weekday.
    common = np.array([.04, 0., 0., -.02, -.02])
    loc = np.empty(7)
    loc[1:6] = level + .4 * delta[1:6] + .6 * common

    # Weekend activity can move independently of business-day volume.
    end = _average(x[:, _END], age, 4)
    end += .5 * (level - _average(work, age, 4)[0])
    target = level - np.array([.20, .15])
    loc[_END] = end + .25 * np.clip(target - end, -.25, .25)

    shock = np.clip(x[-1, 6] - loc[6], -.4, .4) if np.isfinite(x[-1, 6]) else 0.
    return loc, level, shock


def _nyc(y, start, card):
    n = (len(y) // 7) * 7
    change, sunday, omit = _calendar(start, n, card)
    log_y = np.log(np.maximum(y[-n:], 1.)) - change[:n]
    log_y[omit] = np.nan
    x = log_y.reshape(-1, 7)
    valid = np.isfinite(x)
    if (valid.sum(axis=0).min() < 4 or valid[:, 1:6].sum(axis=1).min() < 2
            or not (valid[1:] & valid[:-1]).any(axis=0).all()):
        return None

    loc, level, shock = _ordinary(x)
    # For major holidays use the local Sunday deficit, with limits because
    # nightlife and holiday closures need not have the same effect.
    gap = np.clip(loc[0] - level, -.35, -.10)
    event = change[n:] + sunday[n:] * gap
    # Let yesterday's surprise carry into Sunday, fading quickly thereafter.
    loc += shock * np.array([.35, .10, .05, .025, 0., 0., 0.])
    sigma = _spread(x)
    # Partially compensate for averaging in log space.
    loc += .35 * sigma ** 2 + event
    sigma *= 1 + np.minimum(.30, np.abs(event))
    return np.exp(loc + _Z * sigma)


def predict(y, H, m, freq, start, name):
    original = base.base(y, H, m, freq, start, name)
    try:
        if H != 7 or start.weekday() != 6 or len(y) < 35 or freq != 'D':
            return original
        q = _nyc(np.asarray(y, float), start, base.CARD[name])
        if q is not None and np.isfinite(q).all():
            return .7 * q + .3 * original
    except Exception:
        pass
    return original
