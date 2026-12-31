"""Seven-day forecasts for the daily mean relative humidity at XEMA stations."""

import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]
_OFFSET = 2.0
# Inland basins and sheltered valleys can retain cool, moist air for days.
_INLAND = {"C6", "VK", "WB", "XM", "X6", "CI", "WV", "V4", "DN", "YA"}
_MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])


def _humidity(y, H, start, name):
    n = len(y)
    valid = np.isfinite(y)
    last = np.flatnonzero(valid)[-1]
    rho = 0.70 if name in _INLAND else 0.62

    # Translate past days to the season of the forecast origin. The card
    # describes monthly departures in percentage points, not humidity levels.
    day = start.timetuple().tm_yday - 1
    months = base.CARD[name]["months"]
    seasonal = np.interp(day + np.arange(-n, H), _MID, months, period=365.25)
    shift = 1.25 * (seasonal - seasonal[n])
    adjusted = np.clip(y - shift[:n], 0, 100)

    # A square root of the saturation deficit allows a longer dry tail near
    # 100%. The small offset keeps the transform smooth at saturation.
    x = -np.sqrt(100.0 + _OFFSET - adjusted)
    age = n - 1 - np.arange(n)
    weight = np.exp2(-age[valid] / 12.0)
    level = np.average(x[valid], weights=weight)
    persistence = rho ** (age[last] + np.arange(1, H + 1))
    center = level + persistence * (x[last] - level)

    # Under AR(1), Var(X_t - X_{t-k}) = 2 Var(X) (1 - rho**k).
    # Use several lags so a single quiet week has limited influence.
    estimates = []
    for k in (1, 4, 7):
        pairs = valid[k:] & valid[:-k]
        if pairs.any():
            delta = (x[k:] - x[:-k])[pairs]
            w = np.exp2(-age[k:][pairs] / 30.0)
            estimates.append(np.average(delta**2, weights=w) / (2 * (1 - rho**k)))
    if not estimates:
        raise ValueError("No observed pairs at the selected lags")

    # Include uncertainty in the estimated local level.
    spread = 1.1 * np.sqrt(np.mean(estimates) * (1 - persistence**2))
    z = np.minimum(center + _Z * spread, 0.0)
    return np.clip(100.0 + _OFFSET - z**2 + shift[n:], 0.0, 100.0)


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, dtype=float)
        if np.isfinite(x).sum() >= 28:
            q = _humidity(x, H, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return q
    except Exception:
        pass
    return np.clip(base.base(y, H, m, freq, start, name), 0.0, 100.0)
