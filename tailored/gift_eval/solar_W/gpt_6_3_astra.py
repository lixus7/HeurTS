"""Weekly solar generation in Alabama, with Friday as the week end."""
import datetime as dt

import numpy as np
from scipy.special import ndtri

import base


_LEVELS = np.arange(1, 10) / 10
_NORMAL = ndtri(_LEVELS)


def _forecast(y, H, start, months):
    n = len(y)
    # Tuesday is the middle day. Assume the first total starts on
    # January 1 (Sunday), giving six days through Friday.
    first = start - dt.timedelta(weeks=n)
    if first.date() == dt.date(2006, 1, 6):
        y[0] *= 7 / 6
    day = start.timetuple().tm_yday - 3 + 7 * np.arange(-n, H)
    keep = np.isfinite(y)
    obs = y[keep]
    if len(obs) < 12 or obs.min() < 0 or np.ptp(obs) == 0:
        raise ValueError("Insufficient solar history")

    # Use the same log-seasonality as base. Summer heat and humidity
    # lag the solstice. Allow both effects to vary from plant to plant.
    season = np.exp(base._A._season(months, day))
    winter = np.cos(2 * np.pi * (day + 10) / 365.25)
    heat = np.exp(-0.5 * ((day - 220) / 35) ** 2)
    prior = season * (1 - 0.10 * heat)
    ratio = obs / prior[:n][keep]
    level = ratio.mean()
    features = np.column_stack((winter, heat))
    features -= features[:n][keep].mean(axis=0)
    x = features[:n][keep]
    coef = np.linalg.solve(x.T @ x + np.diag([3., 2.]), x.T @ (ratio - level))
    curve = prior * (level + features @ coef)
    residual = obs - curve[:n][keep]

    # Model absolute weekly deviations. Shrink the summer change in
    # spread toward a modest reduction when few summer weeks are known.
    h = x[:, 1]
    size = np.abs(residual)
    if size.mean() == 0:
        return np.tile(curve[n:], (9, 1))
    reduction = (5 * 0.30 - h @ (size / size.mean())) / (5 + h @ h)
    spread = 1 - np.clip(reduction, 0, 0.6) * features[:, 1]
    errors = residual / spread[:n][keep]
    # Shrink noisy quantiles while retaining part of the cloudy-week tail.
    std = np.sqrt((errors @ errors) / (len(obs) - 2))
    offsets = (np.quantile(errors, _LEVELS) + std * _NORMAL) / 2
    return curve[n:] + offsets[:, None] * spread[n:]


def predict(y, H, m, freq, start, name):
    if not len(y) or not np.isfinite(y).any():
        return np.zeros((9, H))
    try:
        q = _forecast(np.array(y, dtype=float, copy=True), H, start,
                      base.CARD[name]["months"])
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(q, 0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
