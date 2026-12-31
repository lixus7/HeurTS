"""GeoNet daily counts by latitude band."""

import numpy as np
import scipy

import base


def _quantiles(rate, positive_only):
    # Fixed shape pools the dispersion assumption across short histories.
    # Before truncation the variance is mu + mu**2 / shape.
    shape = 10.0
    levels = np.arange(1, 10)[:, None] / 10.0
    mu = rate
    if positive_only:
        # The fitted rate is the mean of *observed* days. Solve
        # mu / (1 - P(X=0)) = rate before conditioning the CDF on X>0.
        lo, hi = np.zeros_like(rate), rate
        for _ in range(24):
            mid = (lo + hi) / 2
            prob_positive = -np.expm1(-shape * np.log1p(mid / shape))
            below = mid < rate * prob_positive
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        mu = hi
        p_zero = (shape / (shape + mu)) ** shape
        levels = p_zero + (1 - p_zero) * levels
    return scipy.stats.nbinom.ppf(levels, shape, shape / (shape + mu))


def _forecast(y, H):
    good = np.isfinite(y)
    x = y[good]
    if not x.size:
        return np.zeros((9, H))
    if np.all(x == x[0]):
        return np.full((9, H), x[0])

    # A swarm should have limited influence on the background for later weeks.
    center = np.median(x)
    scale = np.sqrt(max(center, 1.0))
    age = np.arange(y.size - 1, -1, -1)[good]
    background = np.average(
        np.minimum(x, center + 2 * scale), weights=np.exp2(-age / 90.0)
    )

    # Keep calendar lags intact across missing days. Ordinary deviations
    # fade quickly. For a burst, use a single decaying peak to avoid counting
    # consecutive high days as independent shocks.
    recent = y[::-1][:3]
    excess = np.where(np.isfinite(recent), recent - background, 0.0)
    h = np.arange(H)
    short = 0.2 * min(excess[0], 3 * scale) * 0.3 ** h
    peak = np.max(np.maximum(excess - 3 * scale, 0) / np.arange(1, recent.size + 1))
    rate = background + short + 0.4 * peak / (1 + 0.5 * h)
    return _quantiles(rate, np.all(x > 0))


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, dtype=float), H)
        if q.shape == (9, H) and np.isfinite(q).all() and np.all(np.diff(q, axis=0) >= 0):
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
