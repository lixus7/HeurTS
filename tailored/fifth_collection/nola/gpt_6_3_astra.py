"""Hourly New Orleans calls. Fit each district anew at the forecast origin."""
from datetime import timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import betainc, pdtr

import base


def _calendar(start, n, H, name):
    """Local time features and log rate offsets from the supplied calendar."""
    zone = ZoneInfo('America/Chicago')
    origin = start.replace(tzinfo=timezone.utc)
    local = [(origin + timedelta(hours=i)).astimezone(zone) for i in range(-n, H)]
    h = np.array([t.hour for t in local])
    dow = np.array([t.weekday() for t in local])
    weekday = np.eye(7)[dow]
    card = base.CARD.get(str(name), {})
    events = card.get('days', {})
    # Interpolate the log seasonal factors between mid-months.
    month = np.array([t.month - 1 + (t.day - 15) / 31 for t in local])
    offset = np.interp(month, np.arange(12), card.get('months', np.zeros(12)), period=12)
    for i, t in enumerate(local):
        event = events.get(t.date())
        if event is not None:
            p, log_factor = event
            weekday[i] = (1 - p.sum()) * weekday[i] + p
            offset[i] += log_factor

    weekend = weekday[:, 5:].sum(axis=1)
    # After midnight, the Friday/Saturday night effect is on Saturday/Sunday.
    party = np.where(h < 4, weekend, weekday[:, 4:6].sum(axis=1))
    evening = (h >= 19) & (h < 22)
    features = np.column_stack((
        np.eye(24)[h],
        .32 * weekend * ((h >= 6) & (h < 19)),
        .32 * party * ((h >= 22) | (h < 4)),
        .15 * weekend * ((h >= 4) & (h < 6)),
        .10 * weekend * evening,
        .10 * party * evening,
        .08 * weekday[:, 6] * (h >= 6),
    ))
    return features, offset


def _rates(y, H, start, name):
    n = len(y)
    X, offset = _calendar(start, n, H, name)
    x = X[:n]
    # Regularize log rates across midnight as well. Allow sharper changes
    # at the early morning trough and near the observed shifts in activity.
    diff = np.eye(24) - np.roll(np.eye(24), 1, axis=0)
    scale = np.full(24, .11)
    scale[[6, 7, 8, 16, 19, 22]] = .28
    penalty = np.eye(X.shape[1])
    penalty[:24, :24] = (diff.T / scale**2) @ diff

    # Empty hourly bins look like zero counts. Exclude sustained gaps in
    # publication from both the shape and the recent level estimate.
    gap = ~np.isfinite(y)
    a = np.where(gap, 0., y)
    bounds = np.flatnonzero(np.diff(np.r_[False, gap, False]))
    age = np.arange(n - 1, -1, -1) / 24
    weight = np.exp2(-age / 28)
    recent = np.exp2(-age / 7)
    for left, right in bounds.reshape(-1, 2):
        if right - left >= 6:
            weight[left:right] = recent[left:right] = 0
    count = np.count_nonzero(weight)
    if count < 72 or a.sum() <= 0:
        raise ValueError('Insufficient observations')
    weight *= count / weight.sum()

    # Penalized Poisson fit. Limit the leverage of isolated bursts.
    beta = np.zeros(X.shape[1])
    beta[:24] = np.log(np.average(a, weights=weight))
    for i in range(7):
        fitted = np.exp(x @ beta + offset[:n])
        residual = a - fitted
        if i >= 2:
            residual = np.minimum(residual, 3 * np.sqrt(fitted))
        info = (x.T * (weight * fitted)) @ x
        step = np.linalg.solve(info + penalty, x.T @ (weight * residual) - penalty @ beta)
        beta += step
        if i >= 2 and np.max(np.abs(step)) < 1e-6:
            break

    mu = np.exp(X @ beta + offset)
    # Track level changes faster than the daily shape, after removing the
    # expected weekday and time-of-day mix from the recent observations.
    ratio = (recent @ a) / (recent @ mu[:n])
    future = mu[n:] * np.clip(ratio, .75, 1.25)**.75
    df = np.trace(np.linalg.solve(info + penalty, info))
    pearson = weight @ ((a - mu[:n])**2 / mu[:n]) / (count - df)
    dispersion = np.clip(1.04 + .7 * (pearson - 1), 1., 2.5)
    return future, dispersion


def _quantiles(mu, dispersion):
    # Score only published (positive) counts. Invert the discrete CDF
    # conditional on N >= 1, allowing variance larger than the mean.
    k = np.arange(int(np.ceil(np.max(mu + 8 * np.sqrt(mu * dispersion)))) + 2)[:, None]
    if dispersion <= 1.001:
        cdf = pdtr(k, mu)
    else:
        size = mu / (dispersion - 1)
        cdf = betainc(size, k + 1, 1 / dispersion)
    targets = cdf[0] + (1 - cdf[0]) * (np.arange(1, 10)[:, None] / 10)
    return np.sum(cdf[:, None, :] < targets, axis=0, dtype=float)


def predict(y, H, m, freq, start, name):
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            mu, dispersion = _rates(np.asarray(y, float), H, start, name)
            q = _quantiles(mu, dispersion)
            if (q.shape == (9, H) and np.isfinite(q).all()
                    and (q >= 1).all() and (np.diff(q, axis=0) >= 0).all()):
                return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
