"""Hourly wind-speed quantiles for Icelandic automatic weather stations."""

import numpy as np
from scipy.special import gamma, ndtri
import base


_P = np.arange(1, 10)[:, None] / 10
_GAUSS = ndtri(_P)


def _season(start, name, n, H):
    # The station cards give log wind-speed factors at mid-month.
    card = base.CARD.get(str(name))
    if not card or card.get("scale") != "ratio":
        return np.ones(n + H)
    mid = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5,
                    258, 288.5, 319, 349.5])
    day = start.timetuple().tm_yday - 1 + (start.hour + np.arange(-n, H)) / 24
    return np.exp(np.interp(day, mid, card["months"], period=365.25))


def _wind(y, H, start, name):
    n = len(y)
    scale = _season(start, name, n, H)
    idx = np.flatnonzero(np.isfinite(y) & (y >= 0))
    wind = y[idx] / scale[idx]

    # Smooth noisy station quantiles towards a Weibull fit by moments.
    avg = wind.mean()
    shape = np.clip((wind.std() / avg) ** -1.086, 0.9, 3.0)
    weibull = avg * (-np.log1p(-_P)) ** (1 / shape) / gamma(1 + 1 / shape)
    climate = 0.6 * np.quantile(wind, _P) + 0.4 * weibull

    # The square root reduces skew and makes hourly increments more stable.
    root = np.sqrt(wind)
    center, sd = root.mean(), root.std()
    x = (root - center) / sd
    # Estimate persistence from adjacent hours only, shrinking toward the
    # pooled station estimate. A trailing gap advances the forecast lead.
    diff = np.diff(x)[np.diff(idx) == 1]
    r1 = 1 - 0.5 * np.mean(diff**2) if diff.size else 0.85
    h = n - 1 - idx[-1] + np.arange(H)
    # Smoothing the last three readings raises the one-step regression
    # slope slightly compared with the raw lag-one correlation.
    slope = 0.4 * 0.87 + 0.6 * np.clip(r1 + 0.025, 0.68, 0.95)
    rho = slope * np.exp(-h / 12)
    recent = np.interp(idx[-1] - np.arange(9), idx, x)
    level = recent[:3] @ [0.75, 0.20, 0.05]
    trend = level - recent[4:].mean()
    # Strong winds tend to persist longer than equally unusual lulls.
    asymmetry = np.clip(level**2 - 1, -1, 4)
    location = rho * level + 0.05 * np.exp(-h / 16) * (trend + asymmetry)

    # Short-lead errors are nearly symmetric. As memory fades, recover
    # the full skewed station distribution, including the upper tail.
    near = np.exp(-h / 7)
    local = _GAUSS * (1 - 0.1 * np.exp(-h / 3))
    distant = (np.sqrt(climate) - center) / sd
    z = location + np.sqrt(1 - rho**2) * (near * local + (1 - near) * distant)
    return np.maximum(center + sd * z, 0)**2 * scale[n:]


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, dtype=float)
    obs = y[np.isfinite(y) & (y >= 0)]
    if not obs.size:
        return np.zeros((9, H))
    if np.ptp(obs) == 0:
        return np.full((9, H), obs[0])
    try:
        if obs.size >= 48:
            q = _wind(y, H, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
