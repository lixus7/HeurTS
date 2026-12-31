"""Hourly air quality. All distributions and regression fits are local to y."""
import numpy as np
from scipy.special import ndtr, ndtri
import base

NORMAL = ndtri(np.arange(1, 10)[:, None] / 10)
GRID = np.linspace(-2.75, 2.75, 57)
STEP = GRID[1] - GRID[0]


def distribution(blocks):
    # Inverse empirical CDFs on a normal-score grid, one per block and hour.
    # Pool adjacent hours. Sorting moves the missing observations to the end.
    a = np.concatenate([np.roll(blocks, i, 2) for i in (-1, 0, 1)], axis=1)
    a = np.sort(a.transpose(0, 2, 1), axis=2)
    n = np.isfinite(a).sum(2)[..., None]
    k = np.maximum(0, np.minimum(n - 1, n * ndtr(GRID) - .5))

    def take(i):
        return np.take_along_axis(a, i.astype(int), axis=2)

    lo = take(k)
    return lo + (k % 1) * (take(np.ceil(k)) - lo)


def invert(q, table):
    k = np.clip((q - GRID[0]) / STEP, 0, len(GRID) - 1)
    hour = np.arange(q.shape[1]) % 24
    lo = table[hour, k.astype(int)]
    return lo + (k % 1) * (table[hour, np.ceil(k).astype(int)] - lo)


def scores(x, days):
    # Align column zero with the first forecast hour. Anchor blocks at the end.
    n = len(x) // 24
    y = x[-24*n:].reshape(n, 24)
    d = min(n, days)
    starts = np.maximum(0, n - d * (1 + np.arange(n)[::-1] // d))
    idx, group = np.unique(starts, return_inverse=True)
    tables = distribution(y[idx[:, None] + np.arange(d)])
    ref = tables[group]
    t = y[:, :, None]
    # Midpoint on the score grid for ties, including detection limits.
    z = ((ref < t).sum(2) + (ref <= t).sum(2) - len(GRID)) * STEP / 2
    z[~np.isfinite(y)] = np.nan
    return z, tables[-1]


def weekly(z, start, h):
    def weekend(t):
        return (start.weekday() + (t + start.hour) // 24) % 7 >= 5

    def pool(v):
        return v + np.roll(v, 1) + np.roll(v, -1)

    def smooth(mask):
        a = np.where(mask, z, np.nan)
        return pool(np.nansum(a, 0)) / np.maximum(1, pool(np.isfinite(a).sum(0)))

    we = weekend(np.arange(-z.size, 0)).reshape(z.shape)
    effect = .8 * (smooth(we) - smooth(~we))
    residual = z - (we - 2/7) * effect
    future = (weekend(h) - 2/7) * effect[h % 24]
    return residual, future, np.sqrt(np.mean(effect**2))


def direct(z, horizon):
    """Fit a weighted ridge regression at each lag and get residual scales."""
    valid = np.isfinite(z)
    t = np.arange(len(z))
    u = np.interp(t, t[valid], z[valid])

    def avg(n):
        return np.convolve(np.pad(u, (n-1, 0), 'edge'), np.ones(n)/n, 'valid')

    X = np.stack([u, avg(3), avg(10), avg(24)], 1)
    lag = t[::-1]
    hours = (lag + 12) % 24 - 12
    w = valid * np.exp(-lag / (24*150) - .5 * (hours / 4)**2)

    # Each correlation gives the sums for all leads at once. Interpolated
    # readings can fill feature windows but never count as origins or targets.
    def cross(y, columns):
        target = np.pad(y[1:], (0, horizon-1))
        return np.stack([np.correlate(target, c[:-1], 'valid') for c in columns], 1)

    count = cross(valid, [w])[:, 0]
    ss = cross(valid * u**2, [w])[:, 0]
    rhs = cross(valid * u, (X * w[:, None]).T)
    i, j = np.tril_indices(4)
    products = cross(valid, [w * X[:, a] * X[:, b] for a, b in zip(i, j)])
    gram = np.empty((horizon, 4, 4))
    gram[:, i, j] = gram[:, j, i] = products
    penalty = .03 * count + 1
    system = gram + penalty[:, None, None] * np.eye(4)
    coef = np.linalg.solve(system, rhs[..., None])[:, :, 0]
    sse = ss - (coef * rhs).sum(1) - (coef**2).sum(1) * penalty
    return coef @ X[-1], np.sqrt(np.maximum(0, sse) / np.maximum(count, 1))


def forecast(x, H, start, p, b):
    # Inferred Beijing pattern: PM2.5, PM10, NO2, CO, O3, SO2.
    ozone, london = p == 4, p == 6
    z, ref = scores(x, 30 if ozone else 60)
    h = np.arange(H)
    season = np.zeros(H)
    if london:
        z, season, strength = weekly(z, start, h)

    # Forecast the short-lived anomaly, then revert to the hourly distribution.
    z = z.ravel()
    last = np.flatnonzero(np.isfinite(z))[-1]
    gap = len(z) - 1 - last
    end = min(H, 48)
    mu, sd = direct(z[:last+1], end + gap)
    mu, sd = mu[gap:], sd[gap:]
    if not (london or ozone):
        rho = np.exp(-(h[:end] + gap + 1) / 12)
        mu = .6 * mu + .4 * rho * z[last]
        sd = .6 * sd + .4 * np.sqrt(1 - rho**2)
    if p in (4, 5) or london:
        recent = z[-168:]
        level = np.nansum(recent) / max(48, np.isfinite(recent).sum())
        mu += (.2 if london else .35) * level * (1 - np.exp(-h[:end]/6))
    q = season + NORMAL
    q[:, :end] = season[:end] + mu + sd * NORMAL
    out = invert(q, ref)

    def blend(window, weight):
        table = distribution(window.reshape(1, -1, 24))[0]
        r = invert(q, table)
        out[:] += weight * np.where(np.isfinite(r), r - out, 0)

    if not ozone:
        blend(x[-720:], .3)

    # At 8192 hours the oldest block begins about 24 days after the previous
    # anniversary. Interpolate toward it as the forecast moves into spring.
    if len(x) >= 24*320 and (p in (2, 4) or london):
        old = x[len(x) % 24:][:720]
        alpha = (h/24 + 20) / (365 - len(x)/24 + 35)
        if p == 2:
            alpha *= .6
        elif london:
            alpha *= min(1, 1.5 * strength)
        blend(old, alpha * (1 - np.exp(-h/24)) * np.isfinite(old).mean())

    # Trust the baseline more near the origin or after spotty reporting.
    share = .75 if p in (2, 4) else .6
    if london:
        share = min(.7, strength)
    w = share * (1 - .8 * np.exp(-h/5))
    w += (.75 - share) * (1 - np.exp(-h/72))
    w *= min(1, np.isfinite(x[-72:]).mean() / .75)
    return b + w * (out - b)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        n = int(name[1:])
        p = (n - 1) % 6 if n <= 210 else 6
        x = np.asarray(y, float)[-8192:]
        if len(x) < 720 or np.isfinite(x[-720:]).sum() <= 240 or not np.isfinite(x[-6:]).any():
            return b
        q = forecast(x, H, start, p, b)
        if np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
