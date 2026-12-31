import datetime as dt

import numpy as np
from scipy.special import ndtri

import base


P = np.arange(1, 10)[:, None] / 10
Z = ndtri(P)
NEW_YEAR = (dt.datetime(2017, 1, 28), dt.datetime(2018, 2, 16))


def oil(y, q, phase, h):
    # Shrink the phase toward a late July peak for short histories.
    n = len(y)
    x = np.column_stack((np.ones_like(phase), np.cos(phase), np.sin(phase)))
    a = x[:n]
    c = np.linalg.solve(a.T @ a + np.diag([0, 0, 13]), a.T @ y)
    e = y - a @ c
    bias = e[-13:].mean()
    med = x[n:] @ c + bias + (e[-1] - bias) * .25**h
    pred = med + Z * np.sqrt((e @ e) / (n - 3))
    return (q + pred) / 2 if n < 26 else pred


def level_drop(y, level):
    # Locate a step by comparing adjacent two-week blocks, limiting spikes.
    sm = np.convolve(np.minimum(y, 1.25 * level), [.5, .5], 'valid')
    drops = sm[:-2] - sm[2:]
    if drops.max() <= .25 * level:
        return None
    j = drops.argmax() + 2
    return j - 1 + np.diff(y[j-2:j+2]).argmin()


def active(y, q, phase, h, start, high):
    n = len(y)
    level = np.median(y)
    if level <= 0:
        return q
    # Heating and cooling peaks, with a flatter shoulder for middle load.
    peak = np.maximum(-.5 if high else 0, np.cos(2 * phase))
    step = np.zeros_like(phase)
    mix = .15
    if high:
        j = level_drop(y, level)
        if j is not None:
            step[j:] = 1
            if n - j < 13:
                mix = .6

    # Thursday labels the end of the week. Measure from its midpoint.
    holiday = np.zeros_like(phase)
    for day in NEW_YEAR:
        weeks = ((start - day).days - 3) / 7 + np.arange(-n, len(h))
        holiday += np.exp(-.5 * weeks**2)

    x = np.column_stack((np.ones_like(phase), peak, step, -holiday))
    a = x[:n]
    prior = np.array([0., 0., 0., .15 * level])
    penalty = np.diag([0., 3., .5, 2.])
    # Omit extreme plateaus. Iteratively downweight isolated outliers.
    valid = y < 1.5 * level
    w = valid.astype(float)
    for _ in range(3):
        aw = a.T * w
        c = np.linalg.solve(aw @ a + penalty, aw @ y + penalty @ prior)
        e = y - a @ c
        sd = np.sqrt(np.mean(np.minimum(e[valid]**2, (.2 * level)**2)))
        if sd == 0:
            return q
        w = valid * (1.5 * sd / np.maximum(1.5 * sd, np.abs(e)))

    bias = .25 * (e[-6:] @ w[-6:]) / max(3., w[-6:].sum())
    last = e[-1] if valid[-1] else 0.
    med = x[n:] @ c + bias + (last - bias) * .5**h
    if not valid[-1]:
        # Point mass at the plateau plus a return to the seasonal curve.
        stay = .75**h
        p = np.where(P < 1 - stay, P / (1 - stay), .5)
        ordinary = np.minimum(y[-1], med + ndtri(p) * sd)
        return np.where(P < 1 - stay, ordinary, y[-1])
    if y[-1] > 1.25 * level and y[-1] - y[-2] > .25 * level:
        return q
    return (1 - mix) * (med + Z * sd) + mix * q


def spread(y, h):
    noise = np.median(np.abs(np.diff(y[-26:])))
    return noise, Z * 1.5 * noise * h**.4


def reactive(y, q, h):
    # Only damp an upward drift when the last month was low and stable.
    recent = y[-4:]
    level = recent.mean()
    noise, width = spread(y, h)
    if level > np.median(y) / 3 or np.ptp(recent) > 3 * noise:
        return q
    if q[4].mean() <= level + noise:
        return q
    med = level + (y[-1] - level) * .5**h
    return (q + 2 * (med + width)) / 3


def low(y, q, h, useful):
    # Both low channels can change sign. Give the last observation less
    # influence at longer horizons, using recent empirical quantiles.
    neg = np.flatnonzero(y < 0)
    if not len(neg) or len(y) - neg[0] < 4:
        return q
    if useful:
        recent = y[neg[0]:][-26:]
        near = y[-1] + (q - q[4])
    else:
        recent = y[-26:]
        _, width = spread(y, h)
        near = q[4] + width
    weight = .8 * (1 - .9**h)
    return (1 - weight) * near + weight * np.quantile(recent, P)


def adjust(y, q, H, start, name):
    if len(y) < 13 or not np.isfinite(y).all() or np.ptp(y) == 0:
        return q
    h = np.arange(1, H + 1)
    t = np.arange(-len(y), H)
    days = (start - dt.datetime(start.year, 7, 23)).days + 7 * t
    phase = days * (2 * np.pi / 365.25)
    if name == 'oil temperature':
        return oil(y, q, phase, h)
    useful = name.endswith(' useful load')
    if name.startswith('low '):
        return low(y, q, h, useful)
    if useful:
        return active(y, q, phase, h, start, name.startswith('high '))
    return reactive(y, q, h)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    q = base.base(y, H, m, freq, start, name)
    try:
        pred = adjust(y, q, H, start, name)
        if pred.shape == (9, H) and np.isfinite(pred).all():
            return np.sort(pred, axis=0)
    except Exception:
        pass
    return q
