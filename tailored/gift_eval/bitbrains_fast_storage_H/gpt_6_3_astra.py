"""Hourly VM loads. Estimate the load scale separately at each origin."""
import numpy as np
import base

P = np.arange(1, 10) / 10


def unit(w):
    return w / w.sum(axis=1, keepdims=True)


def switching(x, z, H, start):
    # Empirical distribution near the target hour, shrunk towards all hours.
    # Use the original loads as support, including the idle and saturated modes.
    t = np.arange(-len(x), 0)[None, :]
    h = np.arange(H)[:, None]
    offset = start.weekday() * 24 + start.hour

    def work(u):
        return (u + offset) % 168 < 5 * 24

    r = np.where(work(t) == work(h), 1., .5)
    delta = (h - t + 12) % 24 - 12
    w = .25 * unit(r) + .75 * unit(r * np.exp(-.5 * (delta / 2)**2))

    # Smooth over several hours on business days. On weekends use the
    # immediate serial dependence to allow longer uninterrupted runs.
    def retention(lag):
        change = np.mean((z[lag:] - z[:-lag])**2)
        rho = 1 - change / (2 * np.var(z))
        return np.clip(rho, .1, .95)**(1 / lag)

    persistence = np.cumprod(np.where(work(h), retention(3), retention(1)), axis=0)
    # The last hourly average may include only part of a newly started job.
    state = np.clip(z[-1] + .5 * (z[-1] - z[-3]), 0, 1)
    near = unit(np.exp(-.5 * ((z - state) / .2)**2)[None, :])
    w = (1 - persistence) * w + persistence * near

    order = x.argsort()
    v = x[order]
    w = w[:, order]
    ranks = w.cumsum(axis=1) - .5 * w
    q = np.array([np.interp(P, row, v) for row in ranks]).T
    # With two modes the sample median can jump across the entire range.
    q[4] = np.clip(q[2:7].mean(axis=0), q[3], q[5])
    return q


def adjust(y, b, start):
    H = b.shape[1]
    # Keep clock alignment across missing prefixes. Avoid crossing gaps.
    missing = np.flatnonzero(~np.isfinite(y))
    x = y[missing[-1] + 1:] if missing.size else y
    if len(x) < 168 or np.ptp(x) == 0:
        return b
    s = np.mean(abs(x[24:] - x[:-24]))
    if s == 0:
        return b

    # A new, uninterrupted idle plateau is different from an ordinary lull.
    if np.ptp(x[-12:]) == 0:
        j = np.flatnonzero(x != x[-1])[-1] + 1
        if (j >= 120 and x[-1] < .1 * np.quantile(x[:j], .75)
                and np.mean(x[:j] == x[-1]) < .05):
            q = np.full_like(b, x[-1])
            if len(x) - j < H:
                q[-1] = np.maximum(b[-1], x[-1])
            return q

    top = np.quantile(x, .98)
    if top > 0:
        z = np.minimum(x / top, 1.)
        if (np.mean(z < .1) > .1 and np.mean(z > .8) > .25
                and s > .25 * top and z[-72:].max() > .5):
            return switching(x, z, H, start)

    q = b.copy()
    recent = x[-168:]
    med = np.median(recent)
    days = recent.reshape(7, 24)
    hours = np.median(days, axis=0)
    # Preserve a frequently repeated level when daily variation is small
    # and the latest observations still agree with that level.
    if (np.mean(abs(recent - med) <= .02 * s) > .25
            and np.mean(abs(hours - med)) < .3 * s
            and np.median(abs(x[-48:] - med)) < .5 * s
            and abs(np.median(x[-12:]) - med) < .5 * s):
        q[4] = med
        q[:4] = np.minimum(q[:4], med)
        q[5:] = np.maximum(q[5:], med)

    # A rare burst extrapolated through most of the horizon. Let its
    # influence fade towards the recent same-hour distribution.
    high = med + 6 * s
    if np.median(b[4]) > high and np.mean(x > high) < .1:
        typical = np.quantile(days, P, axis=0)[:, np.arange(H) % 24]
        lead = np.arange(1, H + 1)
        q -= np.maximum(q - typical, 0) * (lead / (lead + 24))

    # Scheduled weekly peaks must recur in both weeks, be rare and stand
    # above the normal reading for that hour of the day.
    if len(x) >= 336:
        weeks = x[-336:].reshape(2, 168)
        peaks = weeks > med + 2 * s
        repeated = peaks.all(axis=0)
        if (np.mean(abs(weeks[0] - weeks[1])) < .75 * s
                and peaks.mean() < 1 / 6
                and repeated.sum() > .25 * peaks.sum()):
            ix = np.arange(H) % 168
            a = weeks[:, ix]
            mask = repeated[ix] & (a.min(axis=0) > hours[ix % 24] + s)
            if mask.any():
                event = np.quantile(a[:, mask], P, axis=0)
                q[:, mask] = .75 * event + .25 * b[:, mask]
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = adjust(np.asarray(y, float), b, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return b
