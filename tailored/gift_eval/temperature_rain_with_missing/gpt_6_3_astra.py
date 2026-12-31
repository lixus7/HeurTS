"""Daily station forecasts from the available observations at each origin."""

import numpy as np
from scipy.special import ndtr, ndtri
import base

P = np.arange(1, 10) / 10
YEAR = 365.25
SUMMER_CENTER = 31  # Feb 1, zero-based day of year


def quantiles(x, w, p=P):
    """One weighted empirical CDF per forecast day, keeping ties at zero."""
    order = np.argsort(x)
    values = x[order]
    w = w[:, order]
    cdf = (np.cumsum(w, axis=1) - w / 2) / w.sum(axis=1, keepdims=True)
    p = np.broadcast_to(p, (len(w), len(P)))
    return np.array([np.interp(q, c, values) for c, q in zip(cdf, p)]).T


def seasonal(delta, width):
    distance = (delta + YEAR / 2) % YEAR - YEAR / 2
    return np.exp(-0.5 * (distance / width)**2)


def temperature(j, x, n, h):
    # Annual and semiannual cycles. Model short spells on the residuals.
    phase = 2 * np.pi / YEAR * np.arange(n + len(h))[:, None] * np.arange(1, 3)
    X = np.column_stack((np.ones(len(phase)), np.cos(phase), np.sin(phase)))
    trend = X @ np.linalg.lstsq(X[j], x, rcond=None)[0]
    e = x - trend[j]
    age = n - 1 - j
    pairs = np.diff(j) == 1
    a, b = e[:-1][pairs], e[1:][pairs]
    rho = np.clip((a @ b) / (a @ a + 1e-10), 0, .95)**(h + age[-1])
    shift = .5 * np.average(e, weights=np.exp(-age / 18))
    q = quantiles(e, seasonal(age + h[:, None], 45) + .05)
    return trend[n:] + shift + rho * (e[-1] - shift) + q * np.sqrt(1 - rho**2)


def rain(j, x, n, h, start):
    age = n - 1 - j
    dt = age + h[:, None]
    # Long, coherent wet spells are much more common at some stations.
    v = np.sqrt(x)
    v -= v.mean()
    pairs = np.diff(j) == 1
    ac = np.mean((v[:-1] * v[1:])[pairs]) / (np.mean(v*v) + 1e-12)
    # Pool the same season across years. Also borrow from the opposite
    # side of midsummer (or midwinter), favouring the current season.
    day = (start - start.replace(month=1, day=1)).days
    offset = day - 1 - SUMMER_CENTER  # date of the last slot, even if missing
    mirror = 2 * offset + h[:, None] - age
    if ac > .6:
        # The recent spell has its own shorter time scale here.
        w = seasonal(dt, 25) * (dt > YEAR / 2)
        w += seasonal(mirror, 25) * np.exp(-2 * age / YEAR)
        w += 8 * np.exp(-age / 7 - h[:, None] / 15)
    else:
        w = seasonal(dt, 40) + 3 * np.exp(-age / 30)
        w += 2 * seasonal(mirror, 40) * np.exp(-2 * age / YEAR)

    # Condition the seasonal distribution on the last reading in normal
    # score space. Use the whole probability interval for ties, especially 0.
    ordered = np.sort(x)
    left = np.searchsorted(ordered, x)
    right = np.searchsorted(ordered, x, side="right")
    z = ndtri((left + right) / (2 * len(x)))
    z -= z.mean()
    lag = np.mean((z[:-1]*z[1:])[pairs]) / (np.mean(z*z) + 1e-12)
    r = np.clip(lag, 0, .85)**(h[:, None] + age[-1])
    w0 = w[0] / w[0].sum()
    lo, hi = w0[x < x[-1]].sum(), w0[x <= x[-1]].sum()
    center = ndtri(np.clip((lo + hi)/2, 1e-8, 1 - 1e-8))
    # A large tied mass makes the latent rank less informative.
    scale = np.sqrt(1 - r**2 * (1 - (hi - lo)**1.5))
    p = ndtr(center*r + ndtri(P)*scale)
    return quantiles(x, w, p)


def predict(y, H, m, freq, start, name):
    try:
        y = np.asarray(y, float)
        j = np.flatnonzero(np.isfinite(y))
        x = y[j]
        if not len(x) or x.max() == x.min():
            return np.full((9, H), x[0] if len(x) else 0.)
        # Both seasonal models need at least one year of calendar coverage.
        if len(y) >= 365 and len(x) >= 90 and np.any(np.diff(j) == 1):
            h = np.arange(1, H + 1)
            # Detect the level-like temperature series without station IDs.
            if x.min() < 0 or (np.median(x) > x.std() and np.mean(x == 0) < .01):
                q = temperature(j, x, len(y), h)
            else:
                q = rain(j, x, len(y), h, start)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
