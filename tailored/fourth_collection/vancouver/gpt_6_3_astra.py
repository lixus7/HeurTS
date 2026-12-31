"""Vancouver 311 daily counts. Fit one area at a time, on the opening date."""
from datetime import date, timedelta

import numpy as np
import base


# BC holidays and Boxing Day in the observation and forecast window.
_HOLIDAYS = {date(2026, m, d) for m, d in (
    (7, 1), (8, 3), (9, 7), (9, 30), (10, 12), (11, 11), (12, 25), (12, 26)
)}
# Rounded common weekday profile, before fitting each area's deviations.
_WEEK = np.array([1.04, 1.05, 1.01, .96, .94, .61, .50])
_Z = np.array([-1.28155, -.84162, -.52440, -.25335, 0.,
               .25335, .52440, .84162, 1.28155])


def _calendar(t, start, name):
    # The index date already labels a Vancouver opening day.
    dates = [start.date() + timedelta(days=int(i)) for i in t]
    day = np.array([d.weekday() for d in dates])
    holiday = np.array([d in _HOLIDAYS for d in dates])
    work = (day < 5) & ~holiday
    # Only the relative phase matters. A holiday shifts the cycle forward.
    phase = np.cumsum(work) % 10
    week = np.sqrt(np.where(holiday, .51, _WEEK[day]))

    # Weak annual prior for outdoor activity, flattening near the solstice.
    days = np.array([(d - date(2026, 6, 21)).days for d in dates])
    level = week * (1 + .032 * np.cos(2 * np.pi * days / 365.25))
    weekend = np.where(holiday, .65, ~work)
    contrast = np.where(holiday, 0., (day == 5).astype(float) - (day == 6))
    x = [10 * level, .004 * t * week, .32 * weekend, .075 * contrast]
    x.extend(.09 * work * ((day == j) - .2) for j in range(5))

    # Regularise more strongly in the high-rise downtown peninsula.
    strength = .4 if name in ('Downtown', 'West End') else 1.
    weight = strength * work
    angle = 2 * np.pi * phase / 5
    x.extend([.24 * weight * np.cos(angle), .24 * weight * np.sin(angle)])
    x.extend(.24 * weight * ((phase % 5 == j) - .2) for j in range(5))
    x.extend(.12 * weight * ((phase == j) - .1) for j in range(10))
    X = np.column_stack(x)
    # Covariance of the regularised regression plus a slowly varying level.
    elapsed = t - t[0]
    K = X @ X.T + .045**2 * np.outer(week, week) * np.minimum.outer(elapsed, elapsed)

    # Possible extra peak every ten workdays, tapering the next workday.
    lag = (phase[:, None] - np.arange(10)) % 10
    pulse = np.where(lag == 0, 1., np.where(lag == 1, .3, 0.))
    R = weight[:, None] * (pulse - pulse.mean(axis=1, keepdims=True))
    return K, R, dates


def _fit(y, H, start, name):
    n = len(y)
    keep = np.flatnonzero(np.isfinite(y))
    if len(keep) < 28 or np.min(y[keep]) < 0:
        raise ValueError("insufficient count history")
    K, R, dates = _calendar(np.arange(-n, H), start, name)
    z = np.sqrt(y[keep] + .25)
    hist = K[np.ix_(keep, keep)]
    cross = K[n:, keep]
    pulses = R[keep]

    # Compare each candidate peak against the no-peak model. Conditional on
    # having one, its amplitude has a N(1, .5^2) prior on the square-root scale.
    noise = .65
    weights = np.ones_like(z)
    for _ in range(3):
        system = hist + np.diag(noise**2 / weights)
        solution = np.linalg.solve(system, np.column_stack((z, pulses)))
        a, B = solution[:, 0], solution[:, 1:]
        precision = 4. + (pulses * B).sum(axis=0)
        score = 4. + pulses.T @ a
        amplitude = score / precision
        log_bf = .5 * (score * amplitude - 4. - np.log(precision / 4.))
        # Prior probability 1/2 for no peak, 1/20 for each phase.
        log_prob = np.r_[np.log(10.), log_bf]
        prob = np.exp(log_prob - log_prob.max())
        prob /= prob.sum()
        beta = prob[1:] * amplitude
        coef = a - B @ beta
        err = z - hist @ coef - pulses @ beta
        weights = 1. / np.maximum(1., np.abs(err) / 1.35)

    center = cross @ coef + R[n:] @ beta
    # Pool residual variance towards a common scale. Add the uncertainty of
    # extrapolating the fitted level and of choosing the peak's phase.
    variance = (1.15 * (weights @ (err**2)) + 25 * noise**2) / (weights.sum() + 25)
    latent = np.diag(K[n:, n:]) - (cross * np.linalg.solve(system, cross.T).T).sum(1)
    effect = R[n:] - cross @ B
    extra = effect**2 @ (prob[1:] * (amplitude**2 + 1. / precision)) - (effect @ beta)**2
    sd = np.sqrt(variance + np.maximum(0., latent + extra))

    # Approximate the source calendar's Christmas effects. The 24th also
    # shifts partly towards Saturday; the 25th and 26th already use holiday levels.
    for j, d in enumerate(dates[n:]):
        if d.month == 12 and 21 <= d.day <= 26:
            factor = (.95, .93, .88, .70, .65, .88)[d.day - 21]
            center[j] *= np.sqrt(factor)
            sd[j] *= 1. + .35 * (1. - factor)
    q = np.maximum(0., center + _Z[:, None] * sd)
    return np.maximum(0., q**2 - .25)


def predict(y, H, m, freq, start, name):
    try:
        q = _fit(np.asarray(y, dtype=float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
