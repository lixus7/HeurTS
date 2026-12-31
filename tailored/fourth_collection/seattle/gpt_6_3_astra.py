"""Seattle daily dispatch counts, one ZIP area at a time."""

from datetime import date, timedelta

import numpy as np
from scipy.stats import nbinom

import base


_Q = np.arange(1, 10)[:, None] / 10
# Monday to Sunday. A weak common pattern for areas with few weekly repeats.
_WEEK = np.array([-.02, .02, .02, .02, .02, 0., -.06])


def _calendar(year):
    # Dates label local dispatch days even though the daily index is UTC.
    sep = date(year, 9, 1)
    nov = date(year, 11, 1)
    labor = sep + timedelta(days=(-sep.weekday()) % 7)
    thanksgiving = nov + timedelta(days=21 + (3 - nov.weekday()) % 7)
    fall_back = nov + timedelta(days=(6 - nov.weekday()) % 7)
    closures = {labor, thanksgiving, date(year, 12, 25)}
    busy = {date(year, 7, 4): 1.06, date(year, 10, 31): 1.05,
            fall_back: 25 / 24}
    return closures, busy


def _counts(y, H, start):
    day = start.date()
    closures, busy = _calendar(day.year)
    omitted = {(day - d).days for d in closures | busy.keys()}
    age = np.arange(len(y), 0, -1)
    keep = np.isfinite(y) & ~np.isin(age, list(omitted))
    x, age = y[keep], age[keep]
    if len(x) < 28 or np.any(x < 0) or x.mean() == 0:
        raise ValueError("Insufficient dispatch history")

    # Limit the influence of single incidents, then estimate the local rate.
    weights = np.exp2(-age / 42.)
    pilot = np.average(x, weights=weights)
    radius = 2.5 * np.sqrt(pilot)
    x = np.clip(x, pilot - radius, pilot + radius)
    level = np.average(x, weights=weights)

    # Each weekday borrows 40 observations from the common weekly pattern.
    dow = (day.weekday() - age) % 7
    n = np.bincount(dow, minlength=7)
    delta = np.bincount(dow, weights=x - x.mean(), minlength=7)
    effect = (delta + 40 * level * _WEEK) / (n + 40)
    rates = level + effect - effect.mean()
    mu = np.empty(H)
    for h in range(H):
        d = day + timedelta(days=h)
        rate = rates[d.weekday()]
        if d in closures:
            rate = (rate + rates[6]) / 2
        mu[h] = rate * busy.get(d, 1.)

    # A shared dispersion keeps tail estimates stable with only a few months.
    # Var(count) = mu + mu**2 / 50.
    mu = np.maximum(mu, 0.)
    return nbinom.ppf(_Q, 50, 50 / (50 + mu))


def predict(y, H, m, freq, start, name):
    try:
        q = _counts(np.asarray(y, dtype=float), H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
