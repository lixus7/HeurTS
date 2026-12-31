"""Seven daily quantile forecasts for USBR releases."""
from datetime import timedelta

import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]


def _powell(x, b, start, h):
    # Estimate separate weekday and weekend set points. A large midweek
    # transition can invalidate both levels, even within a calendar month.
    x = x[-14:]
    dow = (start.weekday() + np.arange(-len(x), len(h))) % 7
    jumps = np.flatnonzero((abs(np.diff(x)) > .035 * x[:-1])
                           & ~np.isin(dow[1:len(x)], [0, 5]))
    cut = jumps[-1] + 1 if jumps.size else 0
    past = dow[cut:len(x)] >= 5
    future = dow[len(x):] >= 5
    recent = x[cut:]
    levels = np.array([np.median(recent[past == g]) if (past == g).any()
                       else np.median(recent) for g in (False, True)])
    residual = recent - levels[past.astype(int)]
    center = levels[future.astype(int)] + .35 * np.median(residual[-3:])
    sigma = np.clip(1.48 * np.median(abs(residual)), .003 * x[-1], .018 * x[-1])
    spread = sigma * (.85 + .12 * h)
    if start.weekday() == 6:
        center[0] = .7 * x[-1] + .3 * center[0]
        spread[0] = .0035 * x[-1]

    # New monthly water allocations can move the entire distribution.
    prev = (start - timedelta(days=1)).month
    new_month = np.array([(start + timedelta(days=i)).month != prev
                          for i in range(len(h))])
    share = np.where(new_month, .35, .10)
    local = center + _Z * np.hypot(spread, .05 * x[-1] * new_month)
    return (1 - share) * local + share * b


def _mohave(x, b, start):
    # Recent weekly volume is more stable than individual daily releases.
    week = x[-7:]
    center = .55 * week.mean() + .45 * b[4]
    # Retain daily uncertainty, including disagreement about the new level.
    spread = np.hypot(week.std(), week.mean() - b[4])
    q = center + (b - b[4]) + .18 * _Z * spread
    if start.weekday() == 6:
        # Saturday and Sunday usually share the same dispatch.
        q[:, 0] = x[-1] + .4 * (b[:, 0] - b[4, 0])
    return q


def _regulated(x, b, name, h):
    # Confidence in a held gate setting, from short and week-long ranges.
    last = x[-1]
    scale = max(last, .1 * x[-7:].mean(), 1e-8)
    short = 1 / (1 + (np.ptp(x[-3:]) / (.04 * scale)) ** 2)
    week = 1 / (1 + (np.ptp(x[-7:]) / (.10 * scale)) ** 2)
    weight = .5 * short + .45 * week
    anchor = last
    # Distinguish sustained low releases from short summer interruptions.
    high = max(np.quantile(x[np.isfinite(x)], .9), 1e-8)
    low = np.clip(2 * (1 - np.median(x[-14:]) / high), 0, 1)
    if name == '915':
        weight = .7 + .25 * short
    elif name == '956':
        anchor = (last + np.median(x[-7:])) / 2
        weight = .9 / (1 + (x[-7:].std() / (.09 * scale)) ** 3)
    elif name in ('932', '944', '3607'):
        # A brief pause between weekly adjustments is weak evidence.
        if np.ptp(x[-14:]) > .25 * scale or np.median(x[-14:]) > .25 * high:
            return b
    elif name in ('912', '928', '953', '2002'):
        weight *= low

    center = weight * anchor + (1 - weight) * b[4]
    d = np.diff(x[-5:])
    if name in ('928', '953', '2688', '2002') and d[-1] < 0 and d[-2] < 0:
        # Dampen an ongoing recession over the next few days.
        rate = max(-.35, d[-1] / max(x[-2], scale))
        decay = last * np.exp(1.7 * rate * (1 - .55 ** h))
        strength = low if name == '953' else 1.
        if name == '2688':
            strength = min(last / high, 1.)
        center -= .75 * strength * np.maximum(center - decay, 0)

    # Even on a plateau, allow for increasingly likely gate changes.
    noise = np.clip(np.median(abs(d)), .002 * scale, .04 * scale)
    local = 1.2 * noise * np.sqrt(h) * _Z
    w = weight * (1 - .45 * (h - 1) / 6)
    return center + w * local + (1 - w) * (b - b[4])


def predict(y, H, m, freq, start, name):
    x = np.asarray(y, dtype=float)
    good = np.isfinite(x)
    if not good.any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        if len(x) < 14 or not good[-14:].all():
            return b
        h = np.arange(1, H + 1)
        if name == '919':
            q = _powell(x, b, start, h)
        elif name == '922':
            q = _mohave(x, b, start)
        else:
            q = _regulated(x, b, name, h)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(0, np.sort(q, axis=0))
    except Exception:
        pass
    return b
