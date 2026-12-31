"""Weekly US births. A changing annual cycle around a local log level."""
import datetime as dt

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtri

import base


def _easter(year):
    # Gregorian computus for 1900-2099.
    a = year % 19
    b = (19 * a + 24) % 30
    c = (2 * (year % 4) + 4 * (year % 7) + 6 * b + 5) % 7
    days = b + c
    if days == 35 or (days == 34 and b == 28 and a > 10):
        days -= 7
    return dt.date(year, 3, 22) + dt.timedelta(days=days)


def _design(n, H, start):
    # The supplied timestamps are Wednesdays. Also accept week-end labels.
    first = start.date() - dt.timedelta(days=7*n + (start.weekday()-2) % 7)
    years = range(first.year - 1, start.year + 2)
    t = np.arange(-n, H) * (7 / 365.2425)
    k = np.arange(1, 19)
    phase = 2 * np.pi * np.outer(k, t)
    cols, penalty = [], []
    for wave in (np.cos(phase), np.sin(phase)):
        # Penalize curvature and allow gradual changes in the broad seasons.
        cols.extend(wave)
        penalty.extend(k**4 / 400)
        cols.extend(wave[:2] * t)
        penalty.extend(50 * k[:2]**2)

    def dates(month, day, weekday=None):
        days = [dt.date(y, month, day) for y in years]
        if weekday is None:
            return days
        return [d + dt.timedelta(days=(weekday-d.weekday()) % 7) for d in days]

    def event(days, shift, ridge, values=1.):
        x = np.zeros(n + H)
        for day, value in zip(days, np.broadcast_to(values, len(days))):
            i = (day - first).days // 7 + shift
            if 0 <= i < len(x):
                x[i] = value
        cols.append(x)
        penalty.append(ridge)

    # How early in the Wed-Tue window does the holiday fall?
    def early(days):
        pos = np.array([(d.weekday()-2) % 7 for d in days])
        return np.maximum(3-pos, 0) / 3

    july = dates(7, 4)
    for days in (dates(5, 25, 0), dates(9, 1, 0), dates(11, 22, 3), july):
        event(days, 0, .12)
        event(days, -1, 1)
        event(days, 1, 1)
    event(july, 0, .5, early(july))
    easter = [_easter(y) for y in years]
    for shift in (-1, 0, 1):
        event(easter, shift, 2 if shift else .5)

    # Christmas Eve can be in the preceding week. New Year follows by 7 days.
    xmas = dates(12, 25)
    for shift in (-1, 0, 1):
        event(xmas, shift, .08)
        event(xmas, shift, .08, early(xmas))
        event(xmas, shift, .5, [d.weekday() == 2 for d in xmas])
    event(xmas, 2, .35)
    return np.array(cols).T, np.diag(penalty)


def _forecast(y, H, start):
    y = np.asarray(y, float)
    n = len(y)
    ok = np.flatnonzero(np.isfinite(y) & (y > 0))
    if len(ok) < 6*52 or n - len(ok) > n // 20:
        raise ValueError("Insufficient weekly observations")
    z = np.interp(np.arange(n), ok, np.log(y[ok]))
    X, ridge = _design(n, H, start)

    # Remove the same exponentially smoothed level from response and features.
    # At week i the level only includes observations through i-1.
    data = np.column_stack((X[:n], z))
    alpha = .45
    smooth = data[0] + lfilter([alpha], [1, alpha-1], data-data[0], axis=0)
    diff = data[1:] - smooth[:-1]
    weight = np.exp(np.arange(1-n, 0) / (6*52))

    def fit(end):
        rows = diff[:end-1]
        w = weight[:end-1] / weight[end-2]
        gram = rows.T @ (rows * w[:, None])
        return np.linalg.solve(gram[:-1, :-1] + ridge, gram[:-1, -1])

    # Historical forecast errors. Refit the calendar twice a year for
    # calibration, updating the local level at every weekly origin.
    errors = []
    steps = np.arange(H)
    for left in range(max(4*52, n-6*52), n-H+1, 26):
        origins = np.arange(left, min(left+26, n-H+1))
        coef = np.r_[-fit(left), 1.]
        obs = data @ coef
        level = smooth[origins-1] @ coef
        errors.append(obs[origins[:, None] + steps] - level[:, None])
    sd = np.std(np.vstack(errors), axis=0)

    b = fit(n)
    center = smooth[-1, -1] + (X[n:] - smooth[-1, :-1]) @ b
    return np.exp(center + ndtri(np.arange(1, 10)[:, None]/10) * sd)


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(y, H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
