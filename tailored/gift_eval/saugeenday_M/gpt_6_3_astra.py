"""Monthly flow of the Saugeen River at Walkerton."""
import numpy as np
import base

_LEVELS = np.arange(1, 10) / 10


def _correlation(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 10:
        raise ValueError("Too few paired observations")
    return np.corrcoef(x[keep], y[keep])[0, 1]


def _forecast(y, start_month, baseline):
    # Column j holds earlier observations of target month j.
    n = len(y) // 12
    a = np.asarray(y[-12*n:], dtype=float).reshape(n, 12)
    month = (start_month - 1 + np.arange(12)) % 12 + 1
    valid = np.isfinite(a) & (a > 0)
    if valid.sum(axis=0).min() < 12:
        return baseline
    a = np.where(valid, a, np.nan)
    q = np.nanquantile(a, _LEVELS, axis=0)
    x = np.log(a)
    delta = x - np.nanmean(x, axis=0)
    scale = np.nanstd(x, axis=0)
    if scale.min() <= 0:
        return baseline
    z = delta / scale

    # Pool ordinary month-to-month transitions. Snowmelt disrupts
    # persistence going into March and can reverse it going into April.
    ordinary = (month != 3) & (month != 4)
    if valid[-1, -1]:
        rho = _correlation(np.roll(z, 1)[1:, ordinary], z[1:, ordinary])
        for j in range(2):
            if ordinary[:j+1].all():
                r = rho ** (j+1)
            elif j == 0 and start_month == 4:
                r = _correlation(z[:-1, -1], z[1:, 0])
            else:
                continue
            # Translate past outcomes to the observed starting flow,
            # preserving the empirical distribution of the residuals.
            adjusted = x[1:, j] + scale[j]*r*(z[-1, -1] - z[:-1, -1])
            q[:, j] = np.exp(np.nanquantile(adjusted, _LEVELS))

    # March has changed substantially. Keep the baseline location and
    # estimate the spread around it from the last two decades.
    j = (3 - start_month) % 12
    recent = a[-20:, j]
    if np.isfinite(recent).sum() >= 12:
        march = np.nanquantile(recent, _LEVELS)
        q[:, j] = baseline[4, j] + (march - march[4])
    else:
        q[:, j] = baseline[:, j]

    # During the freshet give more weight to historical spring flows.
    # Allow a small adjustment for a sustained wet or dry period.
    spring = (month == 4) | (month == 5)
    weights = 0.5 ** (np.arange(n)[::-1, None] / 2)
    wetness = np.nansum(weights * delta) / np.sum(weights * valid)
    q[:, spring] *= np.exp(wetness / 3)
    w = np.where(spring, .75, .5)
    return (1-w)*baseline + w*q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if H == m == 12 and len(y) >= 12*12:
            q = _forecast(y, start.month, b)
            if q.shape == b.shape and np.isfinite(q).all():
                return np.maximum(0, np.sort(q, axis=0))
    except Exception:
        pass
    return b
