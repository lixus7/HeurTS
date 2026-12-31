"""Fourteen-day forecasts for M4 daily series."""
import numpy as np
from scipy.special import ndtri
import base


LEVELS = np.arange(1, 10) / 10
NORMAL = ndtri(LEVELS)[:, None]


def _forecast(x, H):
    if len(x) < 4 * H or not np.isfinite(x).all():
        return None
    h = np.arange(1, H + 1)
    a = np.abs(np.diff(x))
    if not a.any():
        return np.full((9, H), x[-1])

    # A change of scale can make even years of old increments irrelevant.
    jump = np.flatnonzero((a > 15 * np.median(a)) &
                          (a > .25 * np.maximum(abs(x[1:]), abs(x[:-1]))))
    if jump.size:
        x = x[jump[-1] + 1:]
        if len(x) < 2:
            return None

    d = np.diff(x)
    a = abs(d)
    if np.mean(a == 0) > .5:
        # Keep the mass at zero and the asymmetry of jumps at each horizon.
        v = x[-200:]
        if len(v) < 4 * H:
            return None
        return v[-1] + np.column_stack([
            np.quantile(v[i:] - v[:-i], LEVELS) for i in h])

    # Strongly periodic or stationary levels need a different model.
    if len(x) >= 4 * H:
        step = np.mean(abs(x[7:] - x[:-7]))
        if step < 1.5 * a.mean():
            return None

    # Estimate the current scale at several speeds. Cap isolated shocks.
    capped = np.minimum(a, 6 * a[-60:].mean())
    scale = (.15 * capped[-5:].mean() + .50 * capped[-20:].mean()
             + .35 * capped[-100:].mean())
    if scale == 0:
        return None

    # Weak drift relative to local volatility, with substantial shrinkage.
    # A small lag-one covariance also changes how variance grows over time.
    drift = rho = 0.
    if len(d) >= 4 * H:
        window = np.ones(31)
        local = np.convolve(a, window, 'same') / np.convolve(
            np.ones_like(a), window, 'same')
        u = np.clip(d / np.maximum(local, .001 * scale), -4, 4)
        drift = .2 * u[-250:].mean()
        u -= u.mean()
        rho = (u[1:] @ u[:-1]) / (u @ u + 500)

    center = x[-1] + drift * scale * h
    width = scale * np.sqrt(np.pi / 2 * h) * (1 + rho * (1 - 1 / h))
    q = center + NORMAL * width
    return q


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, dtype=float)
        q = _forecast(x, H)
        if q is not None and q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(q, 0) if x.min() >= 0 else q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
