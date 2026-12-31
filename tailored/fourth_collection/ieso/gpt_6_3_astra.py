"""Seven days of IESO hourly demand, indexed in UTC."""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np

import base


_TORONTO = ZoneInfo("America/Toronto")
_Z = np.array([-1.282, -.842, -.524, -.253, 0., .253, .524, .842, 1.282])
_PROBS = np.arange(1, 10) / 10
_STRONG = {"Toronto", "Southwest", "Ottawa"}
_WEAK = {"East", "Northeast", "Northwest"}


def _calendar(start, n, H, name):
    """Keep both UTC observations of the repeated local hour in autumn."""
    t = np.arange(-n, H)
    origin = start.replace(tzinfo=dt.timezone.utc)
    local = [(origin + dt.timedelta(hours=int(i))).astimezone(_TORONTO) for i in t]
    hour = np.array([x.hour for x in local])
    dates = [x.date() for x in local]
    card = base.CARD[name]

    # Use the same seasonal prior as base. The weekly cycle in Northeast
    # is weak and its relatively flat load warrants a smaller seasonal tilt.
    doy = (start - dt.datetime(start.year, 1, 1)).days + (start.hour + t) / 24
    season = base._A._season(card["months"], doy)
    season = (season - season[n]) * (.5 if name == "Northeast" else 1.)
    day_types = {}
    one_day = dt.timedelta(days=1)
    for d in set(dates) | {dates[0] - one_day}:
        weekday = np.eye(7)[d.weekday()]
        factor = 0.
        if d in card["days"]:
            mixture, factor = card["days"][d]
            weekday = (1 - mixture.sum()) * weekday + mixture
            # Thanksgiving and Christmas have Sunday-like activity even
            # when the observed history has too few matching weekdays.
            if (d.month, d.day) in ((10, 12), (12, 25)):
                weekday = np.eye(7)[6]
        day_types[d] = (weekday, factor)
    scale = np.exp(season + np.array([day_types[d][1] for d in dates]))
    weekday = np.array([day_types[d][0] for d in dates])
    off = weekday[:, 5:].sum(axis=1)
    prev = np.array([day_types[d - one_day][0][5:].sum() for d in dates])

    # Partial pooling within the working week and within the weekend.
    # The preceding day's activity still matters after midnight.
    X = np.column_stack((
        np.ones(len(t)), off, prev * np.clip((8 - hour) / 4, 0, 1),
        weekday[:, 5], weekday[:, 4] * np.clip((hour - 7) / 6, 0, 1),
        weekday[:, 0] * np.clip((14 - hour) / 6, 0, 1),
    ))
    penalties = np.array([0., .45, 1., 1.5, 3., 4.])
    if name in _STRONG:
        penalties[1] = .06
        penalties[2:] *= .6
        # Allow a small recent change in each hourly profile, then hold it.
        X = np.column_stack((X, np.exp2(np.minimum(t, 0) / (5 * 24))))
        penalties = np.r_[penalties, 4.]
    elif name in _WEAK:
        penalties[1] = 2.
        penalties[2:] *= 2
    return hour, scale, X, np.diag(penalties)


def _fit(y, hour, X, penalty, weights):
    """One regularized regression per local hour with robust reweighting."""
    n = len(y)
    h = hour[:n]
    by_hour = np.arange(24)[:, None] == h
    A = X[:n]
    products = (A[:, :, None] * A[:, None, :]).reshape(n, -1)
    w = weights
    for _ in range(3):
        groups = by_hour * w
        gram = (groups @ products).reshape(24, len(penalty), len(penalty))
        rhs = (groups * y) @ A
        beta = np.linalg.solve(gram + penalty, rhs[:, :, None])[:, :, 0]
        fit = (beta[hour] * X).sum(axis=1)
        err = y - fit[:n]
        rms = np.sqrt(((by_hour * weights) @ (err ** 2)) / (by_hour @ weights))
        # Adjacent hours share information on the scale of weather shocks.
        sigma = .2 * (np.roll(rms, 1) + 2 * rms + np.roll(rms, -1) + rms.mean())
        w = weights / np.maximum(1., np.abs(err) / (2 * sigma[h] + 1e-8))
    return fit[n:], err, sigma


def _distribution(err, h, weights, sigma):
    # Pool adjacent residuals with a 1:2:1 kernel. Shrink the empirical
    # tails toward a smooth symmetric distribution for short histories.
    quantiles = np.empty((9, 24))
    order = np.argsort(err)
    for k in range(24):
        distance = np.abs((h - k + 12) % 24 - 12)
        w = weights * np.maximum(0, 2 - distance)
        idx = order[w[order] > 0]
        mass = w[idx]
        cdf = (np.cumsum(mass) - .5 * mass) / mass.sum()
        quantiles[:, k] = np.interp(_PROBS, cdf, err[idx])
    return .6 * quantiles + .4 * _Z[:, None] * sigma


def _forecast(y, H, start, name):
    n = len(y)
    hour, scale, X, penalty = _calendar(start, n, H, name)
    h = hour[:n]
    valid = np.isfinite(y)
    if np.bincount(h[valid], minlength=24).min() < 5:
        return None
    weights = np.exp2(np.arange(-n, 0) / (12 * 24)) * valid
    adjusted = np.where(valid, y / scale[:n], 0.)
    level, err, sigma = _fit(adjusted, hour, X, penalty, weights)
    offsets = _distribution(err, h, weights, sigma)
    # A warm/cold spell can persist into the next morning. Limit the
    # influence of a single reading and decay it over the first day.
    shock = np.where(valid[-3:], err[-3:], 0.) @ np.array([.15, .3, .55])
    limit = 2 * sigma[h[-1]]
    persistence = np.exp(-np.arange(1, H + 1) / 12)
    level += np.clip(shock, -limit, limit) * persistence
    width = 1.1 * (1 - .35 * persistence * valid[-1])
    return scale[n:] * (level + width * offsets[:, hour[n:]])


def predict(y, H, m, freq, start, name):
    reference = base.base(y, H, m, freq, start, name)
    if name == "Bruce":
        return reference
    try:
        custom = _forecast(np.asarray(y, float), H, start, name)
        if custom is not None and custom.shape == (9, H) and np.isfinite(custom).all():
            weight = .85 if name in _STRONG else .75
            if name in ("Northeast", "Northwest"):
                weight = .6
            return np.maximum(0., weight * custom + (1 - weight) * reference)
    except Exception:
        pass
    return reference
