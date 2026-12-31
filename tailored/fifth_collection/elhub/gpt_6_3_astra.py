"""Weekly forecasts for Elhub's hourly electricity consumption (UTC index)."""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import ndtri

import base


_PROBS = np.arange(1, 10) / 10
_NORMAL = ndtri(_PROBS)[:, None]
_MID_MONTH = [15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5]

# Season strength, level memory (days), persistence of latest deviation (hours),
# and a weak prior for residual standard deviation relative to recent consumption.
_SETTINGS = {
    'household': (.8, 7, 72, .08),
    'tertiary': (1., 6, 72, .045),
    'cabin': (.5, 10, 55, .10),
    'primary': (.6, 5, 54, .035),
    'secondary': (.8, 10, 35, .04),
}


def _calendar(start, n, H, card):
    """Map each UTC observation to its own wall-clock slot, including both 02:00s."""
    tz = ZoneInfo('Europe/Oslo')
    origin = start.replace(tzinfo=dt.timezone.utc)
    t = np.arange(-n, H)
    offset = np.array([
        int((origin + dt.timedelta(hours=int(i))).astimezone(tz).utcoffset().total_seconds() / 3600)
        for i in t
    ])
    local = t + start.hour + offset
    slot = (local + 24 * start.weekday()) % 168
    day = local // 24
    doy = start.timetuple().tm_yday - 1 + local / 24
    log_level = np.interp(doy, _MID_MONTH, card['months'], period=365.25)
    events = {(d - start.date()).days: v for d, v in card['days'].items()}
    return slot, day, offset, log_level - log_level[n], events


def _pool(labels):
    """Penalty on deviations from the mean of days with the same label."""
    equal = np.equal.outer(labels, labels)
    return np.eye(7) - equal / equal.sum(axis=1, keepdims=True)


def _weekly_profile(x, slot, weight, kind, name):
    # Pool similar days at the same hour. Keep the start of cabin visits on
    # Thursday/Friday and the end of visits on Sunday distinct.
    groups, strength, extra, slope = {
        'household': ('AAAABCD', 12, 1.5, 60),
        'tertiary': ('AAAABCD', 15, 1.5, 32),
        'cabin': ('AAABCDE', 12, .3, 80),
        'primary': ('AAAAAAA', 18, 0, 6),
        'secondary': ('AAAABCD', 7.5, .6, 24),
    }[kind]
    if name in ('NO4_primary', 'NO5_primary'):
        groups = 'AAAAABB'
    if name in ('NO1_secondary', 'NO5_secondary'):
        groups = 'AAAABCC'
    if name == 'NO5_secondary':
        extra = 6
    penalty = strength * _pool(list(groups)) + extra * _pool(list('AAAAABB'))
    penalty = np.kron(penalty, np.eye(24))

    # Robust least squares on levels AND hourly differences. The latter preserve
    # the morning ramp even if a cold spell shifts several whole days together.
    a, b = slot[1:], slot[:-1]
    dx = np.diff(x)
    v = weight
    edge = slope * np.minimum(weight[:-1], weight[1:])
    u = edge
    for step in range(5):
        # Each difference has one +1 and one -1 in its design row.
        cross = np.bincount(a * 168 + b, u, minlength=168**2).reshape(168, 168)
        matrix = penalty - cross - cross.T
        matrix[np.diag_indices(168)] += (
            np.bincount(slot, v, minlength=168) + cross.sum(0) + cross.sum(1)
        )
        rhs = (np.bincount(slot, v*x, minlength=168)
               + np.bincount(a, u*dx, minlength=168)
               - np.bincount(b, u*dx, minlength=168))
        curve = np.linalg.solve(matrix, rhs)
        residual = x - curve[slot]
        if step == 0:
            scale = max(1.5 * np.median(abs(residual)), .01)
            change = max(2 * np.median(abs(np.diff(residual))), .005)
        v = weight / np.hypot(1, residual / scale)
        u = edge / np.hypot(1, np.diff(residual) / change)
    return curve


def _holiday_curve(curve, slots, days, events):
    """Use the calendar's weekday mixture and log change on local dates."""
    profile = curve[slots].copy()
    factor = np.ones(len(slots))
    for d, (mix, log_ratio) in events.items():
        mask = days == d
        if mask.any():
            other = mix @ curve.reshape(7, 24)
            profile[mask] += other[slots[mask] % 24] - mix.sum() * profile[mask]
            factor[mask] = np.exp(log_ratio)
    return profile, factor


def _hour_quantiles(errors, weight, slots):
    # Daylight hours can have a much broader, asymmetric distribution.
    q = np.empty((9, 24))
    for hour in range(24):
        k = np.flatnonzero((slots % 24 == hour) & (weight > 0))
        k = k[np.argsort(errors[k])]
        w = weight[k]
        q[:, hour] = np.interp(_PROBS, (np.cumsum(w) - .5*w) / w.sum(), errors[k])
    return q - np.median(q[4])


def _forecast(y, H, start, name):
    kind = name.split('_')[1]
    trend, memory, persistence, prior = _SETTINGS[kind]
    steady_industry = kind == 'secondary' and name not in ('NO1_secondary', 'NO5_secondary')
    if steady_industry:
        memory, persistence = 6, 50
    if name == 'NO5_secondary':
        persistence = 16
    if name in ('NO1_secondary', 'NO1_primary'):
        prior = .08

    y = np.asarray(y, float)[-56*24:]
    n = len(y)
    good = np.isfinite(y)
    if n < 168 or good.sum() < .8*n:
        raise ValueError('insufficient recent observations')
    y = np.interp(np.arange(n), np.flatnonzero(good), y[good])
    unit = np.median(y[-336:])
    if unit <= 0:
        raise ValueError('nonpositive typical load')
    slot, day, offset, season, events = _calendar(start, n, H, base.CARD[name])
    background = np.exp(trend * season)
    x = y / unit - background[:n]
    hours_ago = np.arange(n, 0, -1)
    age = hours_ago / 24
    w = good * np.exp(-age / (10 if kind == 'primary' else 18))
    level_w = good * np.exp(-age / memory)
    if name in ('NO1_primary', 'NO2_primary'):
        w[offset[:n] != offset[n]] *= .45
    if kind == 'cabin':
        for d, (_, size) in events.items():
            w[day[:n] == d] /= 1 + 10 * abs(size)
    if name == 'NO5_secondary':
        # Short upward steps can dominate an entire weekend. Estimate the
        # ordinary dispersion from the lower half, away from those steps.
        lower, mid = np.quantile(x[-336:], [.25, .5])
        spread = max(mid - lower, .01)
        regular = 1 / (1 + (np.maximum(x - mid - 2*spread, 0) / (3*spread))**2)
        w *= regular
        level_w *= regular

    curve = _weekly_profile(x, slot[:n], w, kind, name)
    errors = x - curve[slot[:n]]
    observed = errors[good]
    sigma = 1.13 * np.quantile(abs(observed - np.median(observed)), .65)
    sigma = .6 * sigma + .4 * prior

    level = np.average(errors, weights=level_w)
    for _ in range(4):
        level = np.average(errors, weights=level_w / np.hypot(1, (errors - level) / sigma))
    # Separate a multi-day load anomaly from the last few hours of noise.
    recent = np.flatnonzero(good)[-10:]
    last = np.average(errors[recent], weights=np.exp(-hours_ago[recent] / 3))
    if steady_industry:
        recent = np.flatnonzero(good)[-48:]
        last = .5 * last + .5 * np.average(errors[recent], weights=np.exp(-hours_ago[recent] / 18))
    h = np.arange(1, H+1)
    delta = (last - level) * np.exp(-h / persistence) + (errors[-1] - last) * np.exp(-h / 3)
    profile, factor = _holiday_curve(curve, slot[n:], day[n:], events)
    center = (background[n:] + profile + level + delta) * factor

    width = sigma * np.sqrt(1 - np.exp(-h / min(.46*persistence, 21)))
    if kind == 'secondary':
        width *= 1.1
    width *= 1 + np.minimum(.3, abs(factor - 1))
    deviations = _NORMAL * width
    if kind == 'primary':
        hourly = _hour_quantiles(errors, w, slot[:n])
        deviations = .3 * deviations + .7 * hourly[:, slot[n:] % 24] * np.sqrt(1 - np.exp(-h/5))
    return unit * (center + deviations)


def predict(y, H, m, freq, start, name):
    try:
        # A missing tail is extra forecast time. Do not treat a forward-filled
        # value as an observation of the current hour's heating demand.
        end = int(np.flatnonzero(np.isfinite(y))[-1]) + 1
        gap = len(y) - end
        origin = start - dt.timedelta(hours=gap)
        q = _forecast(y[:end], H + gap, origin, name)[:, gap:]
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(0., np.sort(q, axis=0))
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
