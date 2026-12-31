"""Hospital monthly counts. Fit each series independently at the forecast origin."""
import datetime
import numpy as np
from scipy.special import ndtri, stdtrit
import base


_PROBS = np.arange(1, 10)[:, None] / 10


def _calendar(start, n, H):
    ix = np.arange(-n, H + 1) + start.month - 1
    dates = [datetime.date(start.year + i // 12, i % 12 + 1, 1) for i in ix]
    days = np.array([(b - a).days for a, b in zip(dates, dates[1:])])
    work = np.array([sum((a.weekday() + j) % 7 < 5 for j in range(d))
                     for a, d in zip(dates, days)])
    month = np.eye(12)[ix[:-1] % 12]
    design = np.column_stack((month, work / days - 5 / 7))
    return ix[:n] // 12, days / (365.25 / 12), design


def _counts(y, H, start, b):
    good = np.isfinite(y)
    if good.sum() < 24 or np.min(y[good]) < 0 or np.ptp(y[good]) == 0:
        return b
    year, days, design = _calendar(start, len(y), H)
    y, year = y[good], year[good]
    d, x = days[:-H][good], design[:-H][good]
    group = (year[:, None] == np.unique(year)).astype(float)
    exposure = group.T @ d
    rate = (group.T @ y) / exposure
    if len(rate) < 2 or np.min(rate) <= 0:
        return b

    # Remove each calendar year's own level before learning relative effects.
    typical = group @ rate
    target = y / (typical * d) - 1
    X = x - group @ ((group.T @ (x * d[:, None])) / exposure[:, None])
    var = 1 / (typical * d) + .02**2
    weight = 1 / var

    # The first annual harmonic shares information across neighboring months.
    # Leave room for a separate effect in every month and for weekday mix.
    phase = np.arange(12) * np.pi / 6
    kernel = (np.eye(12) + np.cos(phase[:, None] - phase)) / 2
    penalty = np.eye(13) / .5**2
    precision = np.linalg.inv(kernel)
    amplitude = .04
    for _ in range(3):
        penalty[:12, :12] = precision / amplitude**2
        xtw = X.T * weight
        coef = np.linalg.solve(xtw @ X + penalty, xtw @ target)
        residual = target - X @ coef
        weight = 1 / (var + residual**2 / 9)
        amplitude = max(.04, coef[:12].std())

    # Use recent exposure, borrowing from the preceding year if incomplete.
    adj = d * np.maximum(.1, 1 + x @ coef)
    levels = (group.T @ y) / (group.T @ adj)
    months = group[:, -1].sum()
    borrow = 2 * (1 - months / 12)
    level = (months * levels[-1] + borrow * levels[-2]) / (months + borrow)
    future = design[-H:]
    center = level * days[-H:] * np.maximum(.1, 1 + future @ coef)

    # Estimate excess count variance within years. Pool sparse month estimates.
    fitted = adj * (group @ levels)
    sq = (y - fitted)**2 / fitted
    dispersion = max(1., np.minimum(sq, 9).sum() / (len(y) - len(levels)))
    month = x[:, :12]
    pooled = (month.T @ np.minimum(sq, 9 * dispersion) + 6 * dispersion) / (
        month.sum(0) + 6)
    phi = np.maximum(1., future[:, :12] @ pooled)
    sd = np.sqrt(phi * center + (.04 * center)**2)

    # A short series gives few independent years. Use heavy tails and let
    # the upper interval be longer for low counts via the square root scale.
    z = stdtrit(2 + len(y) / 12, _PROBS)
    z[4] = 0
    root = np.sqrt(center)
    custom = np.maximum(0, root + z * sd / (2 * root))**2

    # Retain more of the baseline's level than its seasonality. An unusually
    # wide baseline interval often reflects a past step between years.
    width = (b[-1] - b[0]).mean() / (2 * ndtri(.9))
    share = .2 * min(1., (2 * sd.mean() / max(width, 1e-9))**2)
    q = (1 - share) * custom + share * b
    q += share * (b[4].mean() - center.mean())
    return np.maximum(q, 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        q = _counts(y, H, start, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
