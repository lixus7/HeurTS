import numpy as np
from scipy.special import ndtr, ndtri
import base

Q = np.arange(1, 10) / 10


def _short(x):
    # Same time of day, one training example per day.  Work in deviations
    # from the daily profile that was available at that example's origin.
    n = 14
    history = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)
    profile = history.mean(axis=2)
    r = (history.transpose(0, 2, 1) - profile[:, None]).reshape(len(profile), -1)
    features = np.column_stack([
        r[:, -1], r[:, -2], r[:, -1] - r[:, -2],
        r[:, -1] - r[:, -4:].mean(1),
        *[r[:, -k:].mean(1) for k in (3, 6, 12, 24, 48, 96, 168)],
        r[:, -24:].reshape(-1, 4, 6).mean(2),
        r[:, -72:].reshape(-1, 3, 4, 6).mean((1, 3))])
    features /= features.std(0) + 1e-8
    F = np.column_stack([np.ones(len(r)), np.clip(features, -4, 4)])
    targets = np.hstack([x[n:-1], x[n+1:]]) - np.tile(profile[:-2], 2)
    A = F[:-2]
    W = A.T * np.exp(np.arange(-len(A), 0) / 90)
    coef = np.linalg.solve(W @ A + 10 * np.eye(A.shape[1]), W @ targets)
    err = targets - A @ coef
    return np.tile(profile[-1], 2) + F[-1] @ coef + np.quantile(err[-90:], Q, axis=0)


def _oil(x, day, step, b):
    t = np.arange(-len(x), 0) + .5
    future = step / 24
    def cycle(d):
        return np.cos((day + d - 195) * 2 * np.pi / 365.25)
    daily = x.mean(1)
    season = cycle(t)
    features = np.column_stack([t, season, np.ones(len(t))])
    drift, amp, _ = np.linalg.lstsq(features, daily, rcond=None)[0]
    # Shrink the amplitude when the observed arc is almost linear.
    residual = season - np.polyval(np.polyfit(t, season, 1), t)
    strength = residual @ residual
    amp *= strength / (strength + 8)

    # Dampen secular drift and re-anchor the level to the most recent month.
    def trend(d):
        return amp * cycle(d) + .25 * drift * d
    if len(step) == 48:
        times = np.arange(-x.size, 0).reshape(x.shape) / 24
        raw = _short(x - trend(times)) + trend(future)
        return b + .4 * (raw - b)
    center = trend(future) + (daily - trend(t))[-28:].mean()
    old = np.interp(future, future[12::24], b[4].reshape(-1, 24).mean(1))
    return b + .9 * (1 - np.exp(-step / 48)) * (center - old)


def _sun(day, hour):
    # Equation of time in minutes and an approximate effective solar window.
    a = (day - 81) * 2 * np.pi / 365.25
    e = 9.87 * np.sin(2*a) - 7.53 * np.cos(a) - 1.5 * np.sin(a)
    phase = (hour - 12 + e / 60) / (5.4 + np.sin(a))
    return np.maximum(0, np.cos(np.clip(phase, -1, 1) * np.pi / 2))


def _active(x, day, hour, step, b):
    n = 24
    x = x[-n:]
    h = hour[:24]
    # Estimate clear and overcast envelopes at the same clock hour.
    lo, hi = np.quantile(x, [.05, .95], axis=0)
    power = max(0, np.median(x[:, (h >= 18) & (h <= 20)]) - lo[h == 12][0])
    old = _sun(day - n/2, h)
    delta = power * (_sun(day + step / 24, hour) - old[step % 24])
    low = lo[step % 24] - delta
    high = np.maximum(low, hi[step % 24] - .1 * delta)

    # Condition the probability of cloud cover on the latest daylight hours.
    k = np.flatnonzero((h >= 8) & (h <= 16))[-4:]
    change = power * (_sun(day - 1 + k / 24, h[k]) - old[k])
    fraction = (x[-1, k] - lo[k] + change) / np.maximum(hi[k] - lo[k] + .9*change, 1e-8)
    cloud = np.average(np.clip(fraction, 0, 1), weights=np.exp((k-24)/2))
    rho = np.exp(-(step + 24 - k[-1]) / 24)
    u = ndtr(ndtri(Q[:, None]) * np.sqrt(1 - rho**2) + rho * 2.4 * (cloud - .45))
    # More mass near either extreme than a Gaussian load model.
    p = (1 - np.cos(np.pi * u)) / 2
    p -= .2 * p * (1-p)
    solar = low + p * (high - low)
    emp = np.quantile(x, Q, axis=0)[:, step % 24]
    solar = .85 * solar + .15 * (emp - (1.1 - Q[:, None]) * delta)
    daylight = (hour >= 7) & (hour <= 17)
    recent = np.quantile(x[-10:], Q, axis=0)
    recent += .5 * (np.median(x[-3:], axis=0) - recent[4])
    target = np.where(daylight, solar, recent[:, step % 24])
    weight = np.where(daylight, .8, .6 * np.exp(-step / 72))
    return b + weight * (1 - np.exp(-(step + 1) / 5)) * (target - b)


def _low(x, hour, step, b):
    # Intermittent night load. A single intermediate level is unlikely.
    q = np.quantile(x[-28:], Q, axis=0)
    night = (hour < 8) | (hour == 23)
    width = q[8] - q[0]
    ratio = np.median(width[hour[:24] < 5]) / (np.median(width[~night[:24]]) + 1e-8)
    weight = .8 * np.clip(ratio - 1.5, 0, 1) * night
    if hour[0] < 8:
        weight[:8-hour[0]] = 0
    return b + weight * (1 - np.exp(-(step + 1) / 5)) * (q[:, step % 24] - b)


def predict(y, H, m, freq, start, name):
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)[-8192:]
        good = np.isfinite(y)
        if H not in (48, 480, 720) or good.sum() < 24 * 180 or m != 24:
            return b
        if not good[-24*28:].all() or np.ptp(y[-8:]) == 0:
            return b
        if not good.all():
            y = np.interp(np.arange(len(y)), np.flatnonzero(good), y[good])
        x = y[-(len(y)//24)*24:].reshape(-1, 24)
        step = np.arange(H)
        hour = (start.hour + step) % 24
        day = start.timetuple().tm_yday + start.hour / 24
        if name == 'oil temperature':
            q = _oil(x, day, step, b)
        elif name in ('high useful load', 'middle useful load'):
            q = _active(x, day, hour, step, b)
        elif name == 'low useful load':
            q = _low(x, hour, step, b)
        else:
            return b
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        return b
    return b

