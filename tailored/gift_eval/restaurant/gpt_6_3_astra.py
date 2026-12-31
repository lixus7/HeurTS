"""Daily visitor quantiles conditional on a restaurant reporting a count."""
from datetime import timedelta

import numpy as np
import base


def _quantiles(x, w):
    order = np.argsort(x)
    v = w[order]
    positions = (v.cumsum() - v / 2) / v.sum()
    return np.interp(np.arange(1, 10) / 10, positions, x[order])


def _calendar(start, n, H, name):
    card = base.CARD.get(name, {})
    events = card.get('days', {})
    days = [start.date() + timedelta(days=k) for k in range(-n, H)]
    dow = (start.weekday() + np.arange(-n, H)) % 7
    mix = np.zeros((n + H, 7))
    for k, d in enumerate(days):
        if d in events:
            mix[k] = events[d][0]

    # Holidays and the year-end party season give weak evidence about
    # ordinary weekdays. Use the supplied calendar for holiday analogues.
    md = np.array([d.month * 100 + d.day for d in days])
    special = (md >= 1210) | (md <= 105)
    weight = np.where(mix.sum(1) > .15, .2, np.where(special, .4, 1.))

    # Only one previous spring at most. Allow short peaks around the
    # turnover of the Japanese fiscal year and December gatherings.
    month = np.array([d.month - 1 + (d.day - 15) / 30.5 for d in days])
    annual = np.interp(month, np.arange(12), card.get('months', np.zeros(12)),
                       period=12)
    spring = np.maximum(0, 1 - abs(month - 2.45) / .6)
    winter = np.maximum(0, 1 - abs(month - 11.3) / .5)
    factor = 1 + 1.4 * annual + .05 * spring + .07 * winter
    return dow, weight[:n], factor, mix[n:]


def _forecast(y, H, start, name, baseline):
    n = len(y)
    idx = np.flatnonzero(np.isfinite(y))
    if len(idx) < 28:
        return baseline
    dow, reliability, factor, mix = _calendar(start, n, H, name)
    age = n - idx
    j = dow[idx]
    v = np.sqrt(y[idx] / factor[idx])
    u = reliability[idx]
    w = u * np.exp(-age / 240)
    mass = np.bincount(j, w, minlength=7)
    typical = np.median(v)
    centers = np.bincount(j, w * np.minimum(v, np.quantile(v, .95)), 7)
    centers = np.where(mass > 1, centers / (mass + 1e-8), typical)

    # Estimate a changing common level and long-lived weekday differences
    # alternately. Week 0 is the last seven days before the forecast.
    week = (age - 1) // 7
    grid = np.arange(week.max() + 1)
    kernel = np.exp(-7 * abs(grid[:, None] - grid) / 15)
    level = 0.
    for _ in range(4):
        residual = v - centers[j] - level
        scale = np.average(abs(residual), weights=w) + 1e-6
        robust = np.minimum(1, 1.6 * scale / (abs(residual) + 1e-8))
        count = np.bincount(j, w * robust, 7) + 1e-8
        raw = np.bincount(j, w * robust * (v - level), 7) / count

        # Pool similar Mon-Thu estimates. A distinct day or one with
        # abundant data keeps more of its own estimate.
        mid = np.average(raw[:4], weights=count[:4])
        penalty = 15 / (1 + ((raw[:4] - mid) / scale) ** 2)
        mid = np.average(raw[:4], weights=count[:4] * penalty)
        raw[:4] += (mid - raw[:4]) * penalty / (count[:4] + penalty)
        centers = np.where(mass > 1, raw, typical)

        smooth = kernel @ np.bincount(week, u * robust * (v - centers[j]))
        smooth /= kernel @ np.bincount(week, u * robust) + 1e-8
        smooth -= np.average(smooth[week], weights=w)
        drift = np.sqrt(np.average(smooth[week] ** 2, weights=w)) / scale
        gain = .8 + .5 * np.clip(drift - .35, -.3, .3)
        level = gain * smooth[week]

    # Share the residual distribution across weekdays, while retaining
    # weekday-specific skew and dispersion.
    residual = v - centers[j] - level
    pooled = _quantiles(residual, w)
    local = np.array([_quantiles(residual[j == k], w[j == k])
                      if mass[k] > 1 else pooled for k in range(7)])
    shift = gain * smooth[0]
    median = centers + shift + .8 * pooled[4] + .2 * local[:, 4]
    spread = .65 * (pooled - pooled[4]) + .35 * (local - local[:, 4, None])
    profile = median[:, None] + 1.05 * spread
    h = dow[n:]
    analog = 1.3 * mix * (mass > 3)
    pred = (1 - analog.sum(1)[:, None]) * profile[h] + analog @ profile

    # Recent surprises should matter most for the first few days.
    last = np.clip(v - centers[j] - shift, -2 * scale, 2 * scale)
    surprise = np.average(last, weights=u * np.exp(-age / 5))
    pred += .35 * surprise * np.exp(-np.arange(H)[:, None] / 10)
    counts = np.maximum(pred.T, 1) ** 2 * factor[n:]
    share = np.where(mass[h] < 2, .16, .8)
    return np.maximum(1, np.rint(baseline + share * (counts - baseline)))


def predict(y, H, m, freq, start, name):
    if not len(y):
        return np.zeros((9, H))
    baseline = base.base(y, H, m, freq, start, name)
    try:
        q = _forecast(np.asarray(y, float)[-730:], H, start, name, baseline)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return baseline
