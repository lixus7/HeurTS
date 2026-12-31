import datetime as dt

import numpy as np
from scipy.special import ndtr, ndtri

import base


P = np.arange(1, 10) / 10
CHANGE = dt.datetime(2015, 1, 11)
DAY = 96
# First block for weekdays, second for weekends.
slot = np.arange(2 * DAY)
clock = slot % DAY
gap = (clock[:, None] - clock + DAY // 2) % DAY - DAY // 2


def kernel(width):
    return np.exp(-.5 * (gap / width) ** 2)


daily = .6 * kernel(3) + .3 * kernel(9) + .1 * kernel(1)
weekend = slot // DAY - 2 / 7
peak = ((24 <= clock) & (clock < 40)) | ((64 <= clock) & (clock < 80))
contrast = weekend * (1 + peak)
weekly = np.outer(contrast, contrast) * (kernel(4) + .25)
local = kernel(4)[:DAY]


def scores(x):
    _, group, counts = np.unique(x, return_inverse=True, return_counts=True)
    mid = counts.cumsum() - .5 * counts
    return ndtri(mid[group] / x.size)


def prior(old):
    # Only transfer the shape across the break. Jan 4 was a working Sunday.
    if old.size < 10 * DAY or not np.isfinite(old[-10 * DAY:]).all():
        return np.zeros(slot.size)
    z = scores(old[-10 * DAY:]).reshape(10, DAY)
    work = z[3:9].mean(0)
    diff = z[[1, 2, 9]].mean(0) - work

    def smooth(v, width):
        k = kernel(width)[:, :DAY]
        return k @ v / k.sum(1)

    return (smooth(work + 2 / 7 * diff, 1.5) + weekend * smooth(diff, 2.5)) / 3


def quantiles(x, weights):
    j = np.argsort(x)
    z = x[j]
    w = weights[:, j]
    cdf = w.cumsum(1) - .5 * w
    return np.array([np.interp(P * t, c, z) for t, c in zip(w.sum(1), cdf)]).T


def continue_line(x, knots, q):
    # Linear interpolation between sparse reports. Estimate the time until
    # the next knot conditional on the observed slope and elapsed duration.
    if not knots.size:
        return q
    mean = len(x) / (knots.size + 1)
    age = len(x) - 1 - knots[-1]
    slope = (x[-1] - x[knots[-1]]) / age
    r = np.arange(min(2 * DAY, int(6 * mean)))
    end = x[-1] + r * slope
    y = x[knots]
    scale = np.median(y) / 10 + 1e-6
    dist = np.arcsinh(end[:, None] / scale) - np.arcsinh(y / scale)
    density = np.exp(-.5 * (dist / .35) ** 2).mean(1) / np.hypot(end, scale)
    # Geometric duration prior. Changing variables from endpoint to
    # slope contributes a factor equal to the total segment length.
    prob = (age + r) * (1 - 1 / mean) ** r * density
    prob[end < 0] = 0
    if prob.sum() == 0:
        return q
    prob /= prob.sum()
    for h in range(1, min(q.shape[1], int(4 * mean), DAY) + 1):
        w = np.exp(-np.maximum(h - r, 0) / mean)
        pos = x[-1] + np.minimum(h, r) * slope
        v = ((pos * w)[:, None] + (1 - w[:, None]) * q[:, h - 1]).ravel()
        j = v.argsort()
        a = prob[j // len(P)] / len(P)
        q[:, h - 1] = np.interp(P, a.cumsum() - .5 * a, v[j])
    return q


def forecast(y, H, start):
    n = int((start - CHANGE).total_seconds() // 900)
    if n < 2 * DAY or n > len(y):
        raise ValueError("history outside the post-change window")
    x = y[-n:]
    ok = np.isfinite(x)
    if not ok.all():
        x = np.interp(np.arange(n), np.flatnonzero(ok), x[ok])
    if x.max() == x.min():
        return np.full((9, H), x[-1])

    knots = np.flatnonzero(np.abs(np.diff(x, 2)) > 1e-5) + 1
    linear = 1 - knots.size / (n - 2)
    z = scores(x)
    t = np.arange(n + H)
    phase = t % DAY + DAY * ((t // DAY + CHANGE.weekday()) % 7 >= 5)
    g, f = phase[:n], phase[n:]
    weight = np.where(t[:n] < 4 * DAY, .35, 1.)

    # Smooth the normal scores over the daily cycle. Reduce the effective
    # sample size on roads with long chains of interpolated observations.
    corr = 0.
    if np.ptp(z[DAY:]) and np.ptp(z[:-DAY]):
        corr = np.corrcoef(z[DAY:], z[:-DAY])[0, 1]
    strength = np.clip((corr + .025) / .2, .3, 3)
    trust = (1 - linear) ** 2
    cov = 1 + trust * (.14 * strength * daily + .035 * weekly)
    off = trust * prior(y[:-n])
    count = np.bincount(g, weight, slot.size)
    sums = np.bincount(g, weight * (z - off[g]), slot.size)
    avg = off + np.linalg.solve(np.eye(slot.size) + cov * count, cov @ sums)

    # Pool residuals near the same time of day to retain changing spread.
    res = z - avg[g]
    keys, j = np.unique(f % DAY, return_inverse=True)
    mix = .35 + .65 * linear
    mat = ((1 - mix) * local[keys[:, None], g] + mix * .1) * weight
    q = quantiles(res, mat)[:, j] + avg[f]
    # Require two consecutive days of consistent deviations before
    # following a new level. Count interpolated observations less.
    recent = res[-2 * DAY:].reshape(2, DAY).mean(1)
    evidence = recent.prod() * DAY * trust
    q += .8 * recent.mean() * np.clip((evidence - 2) / 10, 0., 1.)
    if linear <= .2:
        ac = np.array([res[k:] @ res[:-k] for k in (1, 2, 3)]) / (res @ res)
        rho = max(0., ac.mean())
        k = np.arange(H)
        q += 1.5 * rho * res[-3:].mean() * np.exp(-k / 5)
        q += (ac[0] - rho) * res[-1] * np.exp(-k)
    q = np.interp(ndtr(q) * n - .5, np.arange(n), np.sort(x))
    if linear > .2:
        q = continue_line(x, knots, q)
    return q


def predict(y, H, m, freq, start, name):
    try:
        if not np.isfinite(y).any():
            return np.zeros((9, H))
        q = forecast(np.asarray(y, float), H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(0., np.sort(q, axis=0))
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
