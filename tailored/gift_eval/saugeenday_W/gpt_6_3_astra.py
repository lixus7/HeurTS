"""Eight-week forecasts for the Saugeen River weekly mean flow."""
import numpy as np
import base

YEAR = 365.2425 / 7
Q = np.arange(1, 10) / 10


def _flow(y):
    # The low-flow envelope changes over decades. Estimate it on multi-year
    # windows, and taper its correction to zero at the overall median.
    a = np.log(y)
    typical = np.median(a)
    span = 5 * 52
    stops = np.arange(len(y), span - 1, -26)
    samples = a[stops[:, None] - np.arange(1, span + 1)]
    lows = np.quantile(samples, .1, axis=1)
    level = np.interp(np.arange(len(y)), stops[::-1], lows[::-1])
    taper = np.clip((typical - a) / np.log(2), 0, 1)
    return a + .75 * taper * (lows[0] - level)


def _analog(y, H):
    a = _flow(y)
    n = len(a)
    # Compare the same season in all previous years. The fractional part
    # of the period matters over six decades of weekly observations.
    i = np.arange(5, n - H + 1)
    d = (i - n + YEAR / 2) % YEAR - YEAR / 2
    keep = np.abs(d) < 8
    i, d = i[keep], d[keep]
    past = a[np.r_[i, n][:, None] - np.arange(1, 6)]
    future = a[i[:, None] + np.arange(H)]
    level, high, flood = np.quantile(a, [.5, .75, .9])

    # Compare recent flows and whether a large pulse has already passed.
    peak = np.maximum(past[:, :4].max(axis=1), high)
    x = np.column_stack((past[:, 0], past[:, 1:].mean(axis=1)))
    dx = x[:-1] - x[-1]
    dist = dx[:, 0]**2 + (peak[:-1] - peak[-1])**2
    age = (i - n) / (60 * YEAR)
    season = np.exp(age - .5 * (d / 1.5)**2)
    normal = (season @ future) / season.sum()

    # Local ridge fit for each lead. Control for the steep seasonal slope
    # and curvature when estimating the response to antecedent discharge.
    w = np.exp(age - .5 * (d / 2)**2 - .25 * dist)
    X = np.column_stack((dx, d, d*d))
    X -= (w @ X) / w.sum()
    xtw = X.T * w
    slope = np.linalg.solve(xtw @ X + 15 * np.eye(X.shape[1]), xtw @ future)
    adjusted = future - dx @ slope[:2]

    # Keep the asymmetric distribution of the historical trajectories.
    weights = season * np.exp(-.5 * dist)
    q = np.empty((9, H))
    for j, col in enumerate(adjusted.T):
        order = col.argsort()
        mass = weights[order]
        cdf = (mass.cumsum() - .5 * mass) / mass.sum()
        q[:, j] = np.interp(Q, cdf, col[order])

    strength = np.clip((normal - level) / max(flood - level, 1e-12), 0, 1)
    return np.exp(q), strength


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, dtype=float)
        good = np.isfinite(y) & (y > 0)
        if good.sum() < 10 * 52:
            return b
        if not good.all():
            y = np.interp(np.arange(len(y)), np.flatnonzero(good), y[good])
        q, strength = _analog(y, H)
        # Favor seasonal analogs in the freshet, particularly beyond week 1.
        lead = np.minimum(1, np.arange(1, H + 1) / 3)
        weight = .5 + .5 * strength * lead
        result = np.maximum(0, (1 - weight) * b + weight * q)
        if np.isfinite(result).all():
            return result
    except Exception:
        pass
    return b
