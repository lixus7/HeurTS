"""Quarter-hour transformer forecasts. All profiles are relative to the origin."""
import datetime as dt
import numpy as np
import base

P = np.arange(1, 10) / 10


def quantiles(x, w):
    """Weighted empirical quantiles, independently for each quarter-hour."""
    order = x.argsort(axis=0)
    z = np.take_along_axis(x, order, axis=0)
    w = np.take_along_axis(np.broadcast_to(w, x.shape), order, axis=0)
    cdf = (np.cumsum(w, axis=0) - .5*w) / w.sum(axis=0)
    return np.array([np.interp(P, a, b) for a, b in zip(cdf.T, z.T)]).T


def smooth(x):
    return (np.roll(x, 1, -1) + 2*x + np.roll(x, -1, -1)) / 4


def profile(x, tau, soften=False):
    w = np.exp(-np.arange(len(x))[:, None] / tau)
    q = smooth(smooth(quantiles(x, w)))
    if soften:
        # Stabilize the median when there are two separate clusters.
        mu = smooth((w*x).sum(0) / w.sum(0))
        q[2:7] += .3*(mu - q[4])
        q.sort(axis=0)
    return q


def near(x, tau, center, slopes):
    # Each row ends at the same clock time. Row 0 is the current history.
    last, half, hour, h3, h6, h12, day = [
        x[:, -k:].mean(1) for k in (1, 2, 4, 12, 24, 48, 96)
    ]
    v = np.column_stack([last, hour, h3, h12, day])
    # Each past input v[1:] is paired with the following 24 hours x[:-1].
    y = x[:-1]
    if center:
        v -= day[:, None]
        y = y - day[1:, None]
    if slopes:
        v = np.column_stack([v, half-h3, hour-h6])
    gap = (v[1:] - v[0]) / (v.std(0) + 1e-6)
    w = np.exp(-np.arange(len(y))[:, None] / tau)
    w /= w.sum()
    # Local ridge adjustment of historical continuations, one fit per lead.
    z = gap - w.T @ gap
    beta = np.linalg.solve(z.T @ (w*z) + .25*np.eye(z.shape[1]), z.T @ (w*y))
    paths = y - gap @ beta
    w /= (1 + .5*(gap[:, :3]**2).mean(1, keepdims=True))**2
    q = quantiles(paths, w)
    return q + day[0] if center else q


def estimate(x, b, slot, name):
    low = name.startswith('low')
    reactive = 'useless' in name
    solar = not (low or reactive)
    i = np.arange(b.shape[1])
    t = i % 96
    clock = (slot + np.arange(96)) % 96
    if reactive:
        # Allow an entire day's curve to move vertically.
        p = profile(x - x.mean(1, keepdims=True), 12)
        offset = np.mean(x[0, -12:] - p[4, -12:])
        q = (.5*(profile(x, 2) + p + offset))[:, t]
        q = q[4] + .5*(b-b[4] + q-q[4])
        weight = .4
    else:
        # The midday trough varies much more than the evening load.
        # Use a longer memory there to sample different weather conditions.
        day = solar & (clock >= 32) & (clock < 68)
        q = profile(x, np.where(day, 16, 4), True)[:, t]
        weight = .75

    r = near(x, 24, False, solar)
    if solar and 24 <= slot < 68:
        # Morning ramp carries information about the rest of the day.
        r = .5*(r + near(x, 12, False, True))
    else:
        centered = near(x, 24, True, False)
        r = .5*(r + centered)
        if reactive and not low:
            r = .5*(r + centered)
    if solar:
        r = np.clip(r, x.min(0), x.max(0))
    # Taper the influence of the starting conditions over the first day.
    k = i[:96]
    fade = np.minimum((96-k)/80, 1)
    q[:, k] += fade*(r[:, k]-q[:, k])
    return weight*q + (1-weight)*b


def model(y, H, start, name, b):
    slot = start.hour*4 + start.minute//15
    skip = min(H, 96-slot) if start.day == 31 else 0
    q = b.copy()
    if skip < H and name != 'oil temperature':
        # Drop the 31st, including any observed part of it.
        day = (np.arange(-len(y), 0) + slot)//96
        keep = np.array([(start + dt.timedelta(days=k)).day != 31
                         for k in range(int(day[0]), 1)])
        z = y[keep[day-day[0]]]
        # Keep ordinary days only. After a long freeze, fill the missing
        # portion of the current block with the recent same-slot median.
        edges = np.r_[0, np.flatnonzero(np.diff(z)) + 1, len(z)]
        lengths = np.diff(edges)
        frozen = np.repeat(lengths >= 24, lengths)
        x = z[len(z)%96:].reshape(-1, 96)[::-1]
        mask = frozen[len(z)%96:].reshape(-1, 96)[::-1]
        clean = x[~mask.any(axis=1)]
        if len(clean) >= 12 and not frozen[-1]:
            if mask[0].any():
                current = np.where(mask[0], np.median(clean[:12], axis=0), x[0])
                clean = np.vstack([current, clean])
            q[:, skip:] = estimate(clean, b[:, skip:], (slot+skip)%96, name)
    # On every observed 31st, the previous 23:45 reading was carried forward.
    i = 0
    while i < H:
        stamp = start + dt.timedelta(minutes=15*i)
        j = i + 96 - (slot+i)%96
        if stamp.day == 31:
            q[:, i:j] = q[:, i-1:i] if i else y[-1]
        i = j
    return q


def predict(y, H, m, freq, start, name):
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)[-8192:]
        ok = np.isfinite(y)
        if not ok.all():
            y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
        q = model(y, H, start, name, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
