import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtri
import base

Z = ndtri(np.arange(1, 10) / 10)[:, None]


def summer(x, H, start):
    """Estimate shutdowns only when the dip and recovery recur in August."""
    n = len(x)
    mid = start.replace(month=8, day=15)
    k = n + ((mid - start).days + 6) // 7
    if k < n - 3 or k >= n + H + 2 or k < 58:
        return None
    dips = []
    for j in (k - 52, k - 104):
        if j < 6:
            break
        before = np.median(x[max(j-7, 0):j-2])
        after = np.median(x[j+3:j+8])
        if min(before, after) <= .6 * max(before, after):
            return None
        dips.append(x[j-2:j+3] / ((before + after) / 2))
    shape = np.mean(dips, axis=0)
    end = min(k-2, n)
    level = np.median(x[end-5:end])
    if level <= 0 or shape.min() > .65:
        return None
    seen = x[k-2:n]
    confirmed = len(seen) and np.min(seen) < .65 * level
    if not confirmed and (len(dips) < 2 or np.max(dips, axis=0).min() > .7):
        return None
    factors = np.ones(H)
    for i, ratio in enumerate(shape):
        j = k - 2 + i
        if n <= j < n + H:
            factors[j-n] = min(ratio, 1)
    return level, factors


def curve(x, H, start, s):
    n = len(x)
    t = np.arange(-n, H)
    loc = np.median(x)
    v = (x - loc) / s
    year = 365.25 / 7
    phase = t + (start.timetuple().tm_yday - 4) / 7

    def distance(week):
        return (phase - week + year/2) % year - year/2

    # The heating and cooling seasons can vary in timing and amplitude.
    bumps = np.array([np.exp(-.5 * (distance(c) / 6)**2)
                      for c in (0, 5, 27, 32)])
    lag = abs(t[:, None] - t)
    a = 2 * np.pi * np.arange(n + H) / year
    K = 100 + 3 * (bumps.T @ bumps)
    harmonics = sum(np.cos(i*a) / i**2 for i in range(1, 5))
    K += .6 * harmonics[lag]
    # Separate effects for Christmas week, New Year and August holidays.
    for month, day, shifts in [(12, 25, (-1, 0, 1)), (8, 15, (0, 1, 2))]:
        idx = [((start.replace(year=yr, month=month, day=day) - start).days + 6) // 7
               for yr in range(start.year-4, start.year+1)]
        for shift in shifts:
            w = np.isin(t - shift, idx)
            strength = .5 if month == 8 else (1 if shift < 0 else 2)
            K += strength * np.outer(w, w)

    # Local level, allowing a larger move at observed jumps.
    steps = np.full(n + H, .18**2)
    steps[1:n] += .3 * np.maximum(abs(np.diff(v)) - 4, 0)**2
    clock = np.cumsum(steps)
    K += np.minimum.outer(clock, clock)
    R = (.3**np.arange(n + H))[lag]
    noise = np.zeros(n)
    noise[0] = 4
    C = cho_factor(K[:n,:n] + R[:n,:n] + np.diag(noise))
    e = cho_solve(C, v)
    noise += np.maximum(abs(e) - 2, 0)**2

    # Shrink local weather variability towards the full-year estimate.
    weights = np.exp(-9 * np.sin(a/2)**2)[lag[:,:n]]
    h = np.sqrt((weights @ np.minimum(e*e, 6) + 10) /
                (weights.sum(axis=1) + 10))
    K += R * np.outer(h, h) / h.mean()**2
    C = cho_factor(K[:n,:n] + np.diag(noise))
    e = cho_solve(C, v)
    cross = K[n:,:n]
    mean = cross @ e
    var = np.diag(K[n:,n:] - cross @ cho_solve(C, cross.T))
    sd = np.sqrt(np.maximum(var * (v @ e / n), 0))
    return loc + s * (mean + 1.15 * Z * sd)


def adjust(y, H, start, b):
    y = y[-4*52:]
    g = np.flatnonzero(np.isfinite(y))
    if len(g) < 26 or g[-1] != len(y)-1:
        return b
    x = np.interp(np.arange(g[0], len(y)), g, y[g])
    off = np.flatnonzero(x == 0)
    if len(off) and len(x) - off[-1] >= 5 and np.mean(x == 0) > .25:
        x = x[off[-1]+1:]
        if len(x) < 26:
            return np.median(x[-4:]) + b - b[4]
    dip = summer(x, H, start)
    if dip is not None:
        level, shape = dip
        return level * shape + b - b[4]
    if np.median(x[-3:]) < .4 * np.median(x) or x[-1] == 0:
        return b
    d = abs(np.diff(x))
    s = min(d.mean(), 2 * np.median(d))
    if s <= 0:
        return b
    q = curve(x, H, start, s)
    # Phase is hard to identify with only part of a seasonal cycle.
    history = min(1, (len(x) - 26) / 13)
    regularity = min(1, np.median(d) / (.65*d.mean()), .15*np.median(x)/s)
    weight = .9 * history * regularity
    return b + weight * (q - b)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = adjust(np.asarray(y, float), H, start, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(0, np.sort(q, axis=0))
    except Exception:
        pass
    return b
