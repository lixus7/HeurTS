"""Seven-day forecasts for Edmonton ward service requests."""
from datetime import date, timedelta

import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]
_HOLIDAYS = {date(2026, m, d) for m, d in
             [(7, 1), (8, 3), (9, 7), (9, 30), (10, 12), (11, 11)]}


def _calendar(start, n, H, name):
    # Each daily index names a local calendar day, even on the DST boundary.
    days = [start.date() + timedelta(days=i) for i in range(-n, H)]
    weekday = np.eye(7)
    X = weekday[[d.weekday() for d in days]]
    offset = np.zeros(len(days))
    for i, d in enumerate(days):
        w = d.weekday()
        if d in _HOLIDAYS:
            X[i] = weekday[6]
            offset[i] = np.log(1.10)
        elif d - timedelta(days=1) in _HOLIDAYS:
            offset[i] = np.log(1.09)
        elif w >= 5 and d + timedelta(days=7-w) in _HOLIDAYS:
            offset[i] = np.log(.85)
        elif d.month == 12 and d.day >= 21:
            # No Christmas in the sample. Keep the supplied calendar's
            # weekday mixture and multiplicative adjustment on these dates.
            special = base.CARD[name]['days'].get(d)
            if special is not None:
                mix, offset[i] = special
                X[i] = (1 - mix.sum()) * weekday[w] + mix

    # Weak prior from July/August. Fit all seven deviations separately.
    offset += X @ np.log([1, 1, 1, 1, 1, .55, .45])
    return X, offset


def _ward(y, H, start, name):
    n = len(y)
    days, offset = _calendar(start, n, H, name)
    weeks = np.arange(-n, H) / 7
    design = np.column_stack((np.ones(n + H), weeks, days))
    A = design[:n]
    good = np.isfinite(y) & (y >= 0)
    z = np.log(np.where(good, y, 0) + .5) - offset[:n]

    # Robust log-linear trend with ridge shrinkage of weekday effects.
    # Weekends have smaller counts and larger relative fluctuations.
    weight = good * np.exp2(weeks[:n] / 13) * (1 - .4 * days[:n, 5:].sum(axis=1))
    penalty = np.diag([0, 25] + [2] * 7)
    w = weight
    for _ in range(7):
        atw = A.T * w
        coef = np.linalg.solve(atw @ A + penalty, atw @ z)
        residual = z - A @ coef
        w = weight * (.25 / np.maximum(.25, np.abs(residual)))

    # Limit the slope beyond the middle of the last observed week.
    lead = np.arange(H)
    slope = np.clip(coef[1], -.04, .04)
    log_med = design[n:] @ coef + offset[n:] + (slope - coef[1]) * (weeks[n:] + .5)

    # Persistent level changes and short-lived bursts operate on two scales.
    recent = np.clip(residual[-7:], -.35, .35)
    level = np.average(recent, weights=weight[-7:])
    fast = np.average(recent, weights=good[-7:] * np.exp(np.arange(-7, 0) / 2))
    log_med += .25 * level + .35 * fast * np.exp(-lead / 2)

    med = np.maximum(np.exp(log_med) - .5, 1.)
    # Count noise plus roughly proportional day-to-day variation.
    sigma = np.sqrt(1 / med + .13 ** 2)
    return med * np.exp(_Z * sigma)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, dtype=float)
    b = base.base(y, H, m, freq, start, name)
    try:
        valid = y[np.isfinite(y)]
        if valid.size < 28 or np.ptp(valid) == 0 or np.isfinite(y[-7:]).sum() < 4:
            return b
        q = .85 * _ward(y, H, start, name) + .15 * b
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(q, 0)
    except Exception:
        pass
    return b
