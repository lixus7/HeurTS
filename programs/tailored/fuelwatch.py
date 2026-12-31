"""FuelWatch, forecast every Sunday. Prices and differences are in Australian cents per litre."""

import numpy as np
import base


_Q = np.arange(1, 10) / 10
_H = np.arange(1, 8)
_REGIONAL = {"6220", "6239", "6330", "6450"}


def _quantiles(x, w):
    """Interpolate at the midpoints of the cumulative weights, which keeps the plateau made by many equal prices."""
    order = np.argsort(x)
    weights = w[order]
    p = (weights.cumsum() - weights / 2) / weights.sum()
    return np.interp(_Q, p, x[order])


def _metro(y, b, changes, age):
    # Each row starts from last Saturday, and the columns run from Sunday to Saturday. The rise on Wednesday shows how strong the weekly cycle is.
    jump = changes[:, 3] - changes[:, 2]
    typical = 0.7 * np.median(jump[:6]) + 0.3 * jump[:2].mean()
    cycle = np.clip((typical - 5) / 8, 0, 1)

    # Stations with a strong cycle use last week's price on the same day and the recent typical path from this Saturday.
    w = 2.0 ** (-age / 2)
    path = np.array([_quantiles(col, w) for col in changes.T]).T + y[-1]
    strong = b.copy()
    strong[:, 2] = (b[:, 2] + path[:, 2]) / 2
    center = (y[-4:] + path[4, 3:]) / 2
    strong[:, 3:] += 0.8 * (center - b[4, 3:])

    # For stations with a weak cycle, first remove the straight rise or fall over each week, then estimate the short trend.
    shape = changes - changes[:, -1:] * (_H / 7)
    profile = np.average(shape, axis=0, weights=2.0 ** (-age / 4))
    speed = y[-1] - y[-4:-1].mean()
    # The fall after Wednesday may only be the routine decline, so halve it when extending it downwards.
    drift = np.clip(min(speed, 0) / 2 + max(speed, 0), -5, 6)
    shift = drift * np.minimum((_H - 1) / 3, 1.2)
    weak = b + 0.5 * (y[-1] + profile - b[4]) + shift
    return cycle * strong + (1 - cycle) * weak


def _regional(y, b):
    # After a single change the price is expected to stay. Only repeated changes in one direction over four or five days continue a part of the trend.
    d = np.diff(y[-6:])
    direction = np.sign(d) * (np.abs(d) > 0.5)
    drift = 0.0
    for n in (4, 5):
        count = abs(direction[-n:].sum())
        strength = np.clip(0.8 * (count - 1), 0, 1)
        drift += 0.5 * strength * np.clip(d[-n:].sum(), -8, 8)
    if not direction[-2:].any():
        drift *= 0.25
    center = y[-1] + 0.75 * drift * np.minimum(_H / 6, 1)

    # Estimate the spread from past differences and their opposites, so that an old rise is not added to the centre again.
    spread = np.empty_like(b)
    for j, h in enumerate(_H):
        delta = y[h:] - y[:-h]
        valid = np.isfinite(delta)
        w = 2.0 ** (-np.arange(len(delta))[::-1][valid] / 21)
        delta = delta[valid]
        spread[:, j] = _quantiles(np.r_[delta, -delta], np.r_[w, w])
    return center + 0.55 * spread + 0.25 * (b - b[4])


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, dtype=float)
        if H != 7 or start.weekday() != 6 or len(y) < 22 or not np.isfinite(y[-7:]).all():
            return b

        # Use only complete windows from Saturday to Saturday. Missing reports do not shift the weekdays.
        weeks = np.lib.stride_tricks.sliding_window_view(y, 8)[::-7]
        age = np.flatnonzero(np.isfinite(weeks).all(axis=1))
        if len(age) < 3:
            return b
        changes = weeks[age, 1:] - weeks[age, :1]
        if name.split()[0] in _REGIONAL:
            q = _regional(y, b)
        else:
            q = _metro(y, b, changes, age)

        # Sunday and Monday often keep the price of Saturday. One more sample without a change steadies the quantiles of a small sample.
        w = np.r_[2.0 ** (-age / 5), 1.0]
        for j in (0, 1):
            q[:, j] = y[-1] + _quantiles(np.r_[changes[:, j], 0.0], w)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        return b
    return b
