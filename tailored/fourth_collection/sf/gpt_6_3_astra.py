"""San Francisco daily service requests, by supervisor district."""
from datetime import timedelta

import numpy as np
from scipy.special import ndtri

import base


# Mon..Sun, relative to a district's own scale. Smoothed from the shape
# across districts before the September backtests. The seven offsets sum to 0.
_WEEK = np.array([.10, .05, .02, .00, .00, -.06, -.11])
_Z = ndtri(np.arange(1, 10) / 10.)[:, None]

# Local request dates in 2026. Each entry gives an analogous weekday,
# how far to move towards it, and a remaining volume multiplier.
# The large family-holiday multipliers approximate the base calendar.
_CALENDAR = {
    '07-03': (5, 1., .90), '07-04': (6, 1., .85),
    '09-05': (5, 0., .90), '09-06': (6, 0., .90),
    '09-07': (6, 1., 1.),  '09-08': (1, 0., 1.04),
    '10-12': (6, .5, 1.),  '10-13': (1, 0., 1.02),
    '11-11': (6, .5, 1.),  '11-12': (3, 0., 1.02),
    '11-25': (2, 0., .93), '11-26': (6, 1., .78),
    '11-27': (5, 1., .95), '11-28': (5, 0., .95),
    '11-29': (6, 0., .95), '11-30': (0, 0., 1.05),
    '12-21': (0, 0., .97), '12-22': (1, 0., .95),
    '12-23': (2, 0., .90), '12-24': (3, 0., .80),
    '12-25': (6, 1., .72), '12-26': (5, 0., .90),
}


def _forecast(y, H, start):
    n = len(y)
    idx = np.arange(-n, 0)
    dow = (start.weekday() + idx) % 7
    # These daily labels already denote the local service date.
    events = [_CALENDAR.get((start + timedelta(days=i)).strftime('%m-%d'))
              for i in range(-n, H)]
    valid = np.isfinite(y)
    scale = np.median(y[valid])
    if scale <= 0:
        raise ValueError('no typical positive count')
    # A closure or a long weekend is weak evidence for an ordinary week.
    normal = np.array([.1 if e and (e[1] or e[2] <= .90) else 1.
                       for e in events[:n]])
    normal[~valid] = 0.
    z = np.where(valid, y / scale - 1., 0.) - _WEEK[dow]

    # A district can have a much larger weekend drop than its neighbours.
    # Shrink isolated day effects more strongly than the joint weekend effect.
    design = np.column_stack((np.ones(7), (np.arange(7) >= 5) - 2/7, np.eye(7)))
    x = design[dow]
    penalty = np.diag([0., 4.] + [28.] * 7)
    resid = np.zeros(n)
    for _ in range(5):
        weight = normal * (.20 / np.maximum(.20, np.abs(resid)))
        xtw = x.T * weight
        coef = np.linalg.solve(xtw @ x + penalty, xtw @ z)
        resid = z - x @ coef

    # Update only the level quickly. Keep the full history for weekly contrasts.
    shift = np.average(resid, weights=weight * np.exp2(idx / 7.))
    week = scale * (1. + _WEEK + design @ coef + shift)
    mu = week[(start.weekday() + np.arange(H)) % 7]
    for j, event in enumerate(events[n:]):
        if event:
            day, share, factor = event
            mu[j] = ((1. - share) * mu[j] + share * week[day]) * factor

    # Pool noisy district spreads with a count variance model. Before
    # September, typical excess variance / level**2 was about 0.016.
    level = max(week.mean(), 1.)
    local_sd = scale * np.sqrt(np.average(resid**2, weights=weight))
    count_sd = np.sqrt(level + (.125 * level)**2)
    delta = _Z * (.5 * local_sd + .5 * count_sd)
    # Allow for bursts on the upper side (second-order lognormal expansion).
    return np.maximum(0., mu + delta + np.maximum(delta, 0.)**2 / (2 * level))


def predict(y, H, m, freq, start, name):
    try:
        a = np.asarray(y, dtype=float)
        if np.isfinite(a).sum() >= 35:
            q = _forecast(a, H, start)
            if q.shape == (9, H) and np.isfinite(q).all():
                return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
