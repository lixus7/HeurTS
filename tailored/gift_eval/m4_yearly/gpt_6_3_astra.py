"""Six annual forecasts for M4. Dates and series identifiers carry no trend."""
import numpy as np
from scipy.special import ndtri
import base

_Z = ndtri(np.arange(1, 10)[:, None] / 10)


def _annual(y, h, b):
    # Use log growth so that drift and volatility scale with the current level.
    d = np.diff(np.log(y))
    age = np.arange(len(d))[::-1]
    w = np.exp(-age / 6)
    w /= w.sum()
    center = np.median(d)
    dev = np.mean(abs(d - center)) + 1e-10
    r = np.clip(d, center - 3 * dev, center + 3 * dev)
    recent = w @ r
    drift = (2 * recent + r.mean()) / 3
    coherence = abs(r.mean()) / (np.mean(abs(r)) + 1e-10)

    # Alternating growth suggests level noise. Smooth the last observation
    # after removing drift, and discount part of an exceptional final jump.
    z = r - drift
    rho = (z[1:] @ z[:-1]) / (z @ z + 1.5 * dev**2)
    smooth = np.clip(.2 - rho, 0, .7)
    adjust = -(smooth ** (age + 1)) @ (d - drift)
    adjust -= (1 - smooth) * (d[-1] - r[-1]) / 2

    # Persistent growth gives more weight to the last three years. Decay
    # the last year's deviation and damp trends with frequent reversals.
    phi = max(rho, 0)
    trend = drift + phi * (r[-3:].mean() - drift)
    change = h * trend * (1 + coherence) / 2
    change += (r[-1] - trend) * np.cumsum(phi**h)
    limit = .15 * h
    path = y[-1] * np.exp(adjust + limit * np.tanh(change / limit))
    weight = .85 / (1 + (abs(d).mean() / .18)**2 + ((d[-1] - drift) / .6)**2)
    median = b[4] + weight * (path - b[4])

    # Convert absolute deviations to a normal scale. Positive correlation
    # raises the variance of cumulative growth. Allow for disagreement too.
    sd = np.sqrt(np.pi / 2) * (dev + w @ abs(d - recent)) / 2
    corr = max(0, .2 + .4 * rho)
    spread = sd * np.sqrt(h * (1 + (h - 1) * corr))
    spread = np.hypot(spread, (path - b[4]) / (2 * median))
    width = median * np.tanh(spread)
    q = median + .7 * width * _Z + .3 * (b - b[4])
    return np.maximum(q, 0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, dtype=float)
        if len(y) < 8 or not np.isfinite(y).all() or y.min() <= 0 or np.ptp(y) == 0:
            return b
        with np.errstate(all="ignore"):
            q = _annual(y, np.arange(1, H + 1), b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        return b
    return b
