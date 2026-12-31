"""USCRN hourly temperatures. All phases are measured on the UTC index."""
from datetime import datetime

import numpy as np
import base


# Rough geographic priors from the station descriptions, not observations.
# Latitude, degrees west, annual mean (C), weather SD (C), time scale (hours).
_STATIONS = {
    '1001': (48, 105,  6,   6,   20),
    '1008': (65, 147, -2,   6,   40),
    '1014': (41, 105,  9,   5.5, 22),
    '1022': (43, 117, 11,   4,   30),
    '1028': (38,  85, 13.5, 5.5, 22),
    '1035': (47,  68,  5,   5,   19),
    '1041': (43,  71,  9,   4.5, 20),
    '1050': (37, 121, 16.5, 3.5, 38),
    '1106': (39, 114,  9,   4.5, 30),
    '1114': (44,  90,  8,   5.5, 22),
    '1120': (31,  81, 20,   4,   27),
    '1129': (36,  92, 15,   5.5, 22),
    '1142': (40,  93, 12,   6,   22),
    '1233': (47, 124, 10,   3,   32),
    '1346': (38,  78, 14,   5,   21),
    '1446': (46,  99,  7,   6,   21),
    '1508': (38, 120,  9,   4.5, 33),
    '1532': (42, 119,  7,   4.5, 30),
    '1613': (36, 112, 10.5, 4,   30),
    '1787': (55, 132,  8,   3,   32),
    '1794': (64, 149, -3,   6,   40),
    '1801': (59, 159,  2,   5,   40),
}
_MID = [15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5]
_Z = np.array([-1.28155, -.84162, -.52440, -.25335, 0.,
               .25335, .52440, .84162, 1.28155])[:, None]


def _diurnal(profile, days, weights, lat, west):
    """Move the observed heating/cooling cycle with sunrise and sunset."""
    g = 2 * np.pi * (days - 1) / 365.25
    dec = -.409 * np.cos(g + .17)
    eq = 3.82 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)
                 - .014615 * np.cos(2*g) - .040849 * np.sin(2*g))
    noon = 12 + west / 15 - eq
    phi = np.deg2rad(lat)
    angle = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    half_day = angle * 12 / np.pi
    energy = (angle * np.sin(phi) * np.sin(dec)
              + np.cos(phi) * np.cos(dec) * np.sin(angle))

    def reference(v):
        return weights @ v[:len(weights)]

    hour = np.arange(24)
    phase = np.sin((hour - noon[:, None]) * np.pi / 12)
    shift = ((reference(noon) - noon)[:, None]
             + (reference(half_day) - half_day)[:, None] * phase)
    cycle = np.interp(hour + shift, hour, profile, period=24)
    cycle -= cycle.mean(axis=1, keepdims=True)
    gain = np.sqrt(np.maximum(energy, 0) / reference(energy))
    return cycle * np.clip(gain, .3, 1.4)[:, None]


def _condition(residual, amplitude, H, tau):
    """Condition the weather and daily amplitude on up to 72 recent hours."""
    observed = np.flatnonzero(np.isfinite(residual[-72:])) - 72
    t = np.r_[observed, np.arange(H)]
    a = amplitude[t + len(residual)]
    n = len(observed)
    lag = np.abs(t[:, None] - observed)

    def matern(scale):
        r = lag / scale
        return (1 + r) * np.exp(-r)

    # A persistent air mass, short fluctuations, and variable daily range.
    # Opposite signs of a by day and night permit a warm day and cold night.
    cov = (.83 * matern(tau) + .05 * matern(3) + .03 * np.exp(-lag / 2)
           + .09 * a[:, None] * a[:n] * matern(24))
    prior_var = .91 + .09 * a[n:]**2
    if not n:
        return np.zeros(H), np.sqrt(prior_var)
    cross = cov[n:]
    coef = np.linalg.solve(cov[:n], cross.T).T
    mean = coef @ residual[observed]
    var = prior_var - (coef * cross).sum(axis=1)
    return mean, np.sqrt(np.maximum(var, 1e-8))


def _forecast(y, H, start, name):
    lat, west, annual, sigma, tau = _STATIONS[name]
    # Keep complete days, aligned to the forecast origin at 00 UTC.
    D = len(y) // 24
    n = D * 24
    y = np.asarray(y[-n:], dtype=float)
    valid = np.isfinite(y)
    usable = valid.reshape(D, 24).sum(axis=1) >= 18
    if usable.sum() < 5 or start.hour != 0:
        raise ValueError('Insufficient complete UTC days')

    day0 = (start - datetime(start.year, 1, 1)).days
    days = day0 + np.arange(-n, H) / 24
    normal = annual + np.interp(days, _MID, base.CARD[name]['months'], period=365.25)
    anomaly = y - normal[:n]

    # Interpolate holes only for daily summaries. Missing observations never
    # enter the conditional forecast as measurements.
    filled = np.interp(np.arange(n), np.flatnonzero(valid), anomaly[valid])
    daily = filled.reshape(D, 24)
    weights = usable * np.exp(np.arange(1-D, 1) / 21)
    weights /= weights.sum()
    average = weights @ daily
    offset = .5 * average.mean()
    profile = average - average.mean()
    profile = .6 * profile + .2 * (np.roll(profile, 1) + np.roll(profile, -1))
    cycle = _diurnal(profile, days[::24], weights, lat, west).ravel()[:n+H]
    level = normal + offset + cycle

    rel = cycle / (.5 * profile.std() + .35 * sigma)
    update, sd = _condition(y - level[:n], rel, H, tau)
    # Estimate the weather scale after removing seasonality. A short, quiet
    # spell can hide much of the variance, so pool with the geographic prior.
    sample = (daily - profile)[usable][-42:]
    empirical = sample.std() * np.sqrt(1 + 3 / len(sample))
    scale = .55 * sigma + .45 * empirical
    return level[n:] + update + _Z * (scale * sd)


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(y, H, start, str(name))
        if q.shape == (9, H) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
