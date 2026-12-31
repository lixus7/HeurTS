"""Weekly MTA forecasts. Rows of the local history run from Sunday to Saturday."""
import datetime as dt
import numpy as np
import base


def _location(x, weights, limit):
    """Recency-weighted log level with bounded response to an unusual week."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.nan
    x, w = x[ok], weights[ok]
    center = np.median(x[:4])
    for _ in range(6):
        center += np.average(np.clip(x - center, -limit, limit), weights=w)
    return center


def _weekdays(x, weight, shape_weight):
    # Fit a level for each week and a stable within-week pattern.
    # Mondays can be holidays, so only Tue-Fri determine a week's level.
    shape = np.array([_location(col, weight, .03) for col in x[:, 1:6].T])
    for _ in range(2):
        deviations = x[:, 2:6] - shape[1:]
        level = np.array([np.nanmedian(row) if np.isfinite(row).sum() >= 2
                          else np.nan for row in deviations])
        shape = np.array([_location(col - level, shape_weight, .03)
                          for col in x[:, 1:6].T])
    return shape + _location(level, weight, .03)


def _history(y, origin, days, name):
    weeks = min(8, len(y) // 7)
    values = y[-weeks * 7:].reshape(weeks, 7)[::-1]
    x = np.log(np.where(values > 0, values, np.nan))
    for i, j in np.ndindex(x.shape):
        d = origin - dt.timedelta(days=7 * (i + 1) - j)
        if d in days:
            like, effect = days[d]
            if d.month == 12 and d.day <= 20 and j in (0, 6):
                # Retain the recurring Christmas shopping weekends on a common scale.
                x[i, j] -= effect
            elif like.sum() > 0 or abs(effect) > .025:
                x[i, j] = np.nan

    age = np.arange(weeks)
    weight = .5 ** age
    shape_weight = .8 ** age
    september = dt.date(origin.year, 9, 1)
    labor = september + dt.timedelta(days=(-september.weekday()) % 7)
    fall_weeks = (origin - labor).days // 7 + 1
    if fall_weeks > 0 and name != 'BT':
        # The summer level becomes stale when school and commuting resume.
        weight[fall_weeks:] *= .05
        if fall_weeks >= 2:
            shape_weight[fall_weeks:] *= .15
    usual = np.empty(7)
    usual[1:6] = _weekdays(x, weight, shape_weight)
    usual[0] = _location(x[:, 0], .5 ** age, .08)
    usual[6] = _location(x[:, 6], weight, .08)
    return x, usual, 0 <= (labor - origin).days < 7


def _forecast(y, start, name, b):
    days = base.CARD[name]['days']
    origin = start.date()
    x, usual, transition = _history(y, origin, days, name)
    local = usual.copy()
    mix = np.full(7, .5)
    mix[0] = .30
    if transition:
        # The base calendar has a forward-looking seasonal adjustment.
        mix[:] = 0

    # A disruption can persist across the same weekend. Avoid projecting it
    # onto the next workweek, especially when Saturday was exceptionally low.
    if origin not in days and np.isfinite(x[0, 6]) and not transition:
        weights = .65 ** np.arange(len(x) - 1)
        ratio = _location(x[:-1, 0] - x[1:, 6], weights, .08)
        if np.isfinite(ratio):
            local[0] += .6 * np.clip(x[0, 6] + ratio - usual[0], -.25, .15)
        prior = _location(x[1:, 6], weights, .08)
        shock = x[0, 6] - prior
        if shock < -.10:
            severity = min(1., (-shock - .10) / .20)
            local[0] += severity * (usual[0] + .65 * shock - local[0])
            local[6] += severity * (prior - local[6])
            mix[0] += .6 * severity
            mix[1] -= .35 * severity
            mix[2:] += .4 * severity

    # Estimate ordinary weekday uncertainty from same-day weekly changes.
    change = np.abs(np.diff(x[:6, 2:6], axis=0))
    width = np.ones(7)
    min_span = np.zeros(7)
    if np.isfinite(change).sum() >= 8 and not transition:
        half = np.median((b[8, 2:6] - b[0, 2:6]) / (2 * b[4, 2:6]))
        if half > 0:
            width[2:6] = np.clip(1.6 * np.nanmedian(change) / half, .65, 1.1)
            width[1] = (1 + width[2]) / 2

    for j in range(7):
        d = origin + dt.timedelta(days=j)
        if d not in days:
            continue
        # The calendar's weekday votes run Mon-Sun, unlike the data rows.
        like, effect = days[d]
        width[j] = 1.
        if like[6] > .7:
            # Major closures are close to Sunday service. The gap to a normal
            # weekday is much larger than a typical week-to-week fluctuation.
            local[j] = usual[0] + effect
            if name == 'AAR':
                # Fewer scheduled rides even than on a Sunday. Estimate the
                # additional decline on Independence Day vs nearby Sundays.
                july = dt.date(d.year, 7, 4)
                i = len(y) + (july - origin).days
                if 0 <= i < len(y) and y[i] > 0:
                    first = i + 7 - (july.weekday() + 1) % 7
                    sundays = y[first:first+28:7]
                    valid = sundays[np.isfinite(sundays) & (sundays > 0)]
                    if valid.size >= 2:
                        relative = y[i] / np.median(valid)
                        local[j] += np.log(np.clip(relative, .65, 1.))
            mix[j] = .8
            width[j] = 1.5
            min_span[j] = .20
        elif like[5] > .1:
            local[j] += like[5] * (usual[6] - usual[j]) + effect
            mix[j] = .55
            width[j] = 1.4
        elif abs(effect) > .025:
            # School closures affect commuter rail less than school transport.
            school = (d.month, d.day) in ((9, 21), (10, 12), (11, 3), (11, 11))
            if school and name in ('MNR', 'LIRR'):
                effect *= .45
                mix[j] = .65
            else:
                mix[j] = 0. if transition else .35
            local[j] += effect
            width[j] = 1.3
        else:
            local[j] += effect

    target = b[4] + mix * (np.exp(local) - b[4])
    # A major holiday has uncertainty beyond that of a regular workday.
    width = np.maximum(width, min_span * target / np.maximum(b[8] - b[0], 1.))
    return target + width * (b - b[4])


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if H == m == 7 and freq == 'D' and start.weekday() == 6 and len(y) >= 28:
            q = _forecast(np.asarray(y, float), start, name, b)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.maximum(q, 0.)
    except Exception:
        pass
    return b
