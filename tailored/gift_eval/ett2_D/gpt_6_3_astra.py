"""Daily forecasts for the seven transformer series."""
import datetime
import numpy as np
import base

P = np.arange(1, 10) / 10


def _phase(start, days):
    peak = datetime.datetime(start.year, 7, 18)
    return (days + (start - peak).days) * (2 * np.pi / 365.25)


def _oil(y, start, h):
    # Stabilize the phase until a full year of history is available.
    n = len(y)
    a = _phase(start, np.arange(-n, len(h)))
    x = np.column_stack((np.ones_like(a), np.cos(a), np.sin(a)))
    X = x[:n]
    beta = np.linalg.solve(X.T @ X + np.diag([0, 3, 30]), X.T @ y)
    cycle = x @ beta
    err = y - cycle[:n]
    rho = np.clip(err[1:] @ err[:-1] / (err[:-1] @ err[:-1]), 0, .9)
    bias = err[-30:].mean() / 4
    center = cycle[n:] + bias + rho**h * (err[-1] - bias)
    return center + np.quantile(err, P)[:, None] * np.sqrt(1 - rho**(2*h))


def _stuck(y, h):
    # An extreme reading that repeats may persist or revert in one jump.
    if not np.all(y[-3:] == y[-1]):
        return None
    mid = np.median(y)
    dev = np.abs(y - mid)
    bad = dev > 6 * np.median(dev)
    if not bad[-1]:
        return None
    run = np.cumprod(bad[::-1]).sum()
    normal = y[~bad][-90:]
    # Conditional survival for a repair time on the scale of one month.
    stay = np.exp(-h * (2*run + h) / 30**2)
    p = (P[:, None] - stay * (y[-1] < mid)) / (1 - stay)
    return np.where((p > 0) & (p < 1),
                    np.quantile(normal, np.clip(p, 0, 1)), y[-1])


def _limit_width(q, y):
    # A few large jumps can dominate the long-horizon prediction intervals.
    typical = np.median(np.abs(y[14:] - y[:-14]))
    width = np.maximum(q[-1] - q[0], 1e-8)
    factor = np.minimum(1, 4 * typical / width)
    return q[4] + (.3 + .7 * factor) * (q - q[4])


def _load(y, start, name, h, q):
    stuck = _stuck(y, h)
    if stuck is not None:
        return .9 * stuck + .1 * q
    if name == 'low useless load':
        return _limit_width(q, y)
    if name == 'low useful load':
        z = q + .5 * (np.median(y[-3:]) - q[4])
        lo, hi = np.quantile(y[-180:], [.02, .98])
        return .4 * z + .6 * np.clip(z, np.minimum(z[4], lo), np.maximum(z[4], hi))

    # Keep the baseline holiday adjustment around Lunar New Year.
    if start.month in (1, 2):
        return q
    reactive = 'useless' in name
    k = 21
    w = .7
    if reactive and np.median(np.abs(y[-10:])) < np.median(np.abs(np.diff(y))):
        return w * np.quantile(y[-10:], P)[:, None] + (1-w) * q

    # Summer cooling peak. Active loads also show a winter peak.
    amp = 2 * np.median(np.abs(y[28:] - y[:-28]))
    c = np.cos(_phase(start, np.arange(-k, len(h))))
    if reactive:
        c = np.maximum(c, 0)
    season = amp * c**10
    e = y[-k:] - season[:k]
    # Require agreement across windows to reject temporary dips.
    level = np.median([np.median(e[-window:]) for window in (3, 10, k)])
    point = season[k:] + level + (e[-1] - level) * np.exp(-h/2)
    z = q + w * (point - q[4])
    return _limit_width(z, y) if name == 'middle useful load' else z


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    valid = np.isfinite(y)
    if not valid.any():
        return np.zeros((9, H))
    if not valid.all() or len(y) < 90 or np.ptp(y) == 0:
        return base.base(y, H, m, freq, start, name)

    q = None
    try:
        h = np.arange(1, H + 1)
        if name == 'oil temperature':
            out = _oil(y, start, h)
        else:
            q = base.base(y, H, m, freq, start, name)
            out = _load(y, start, name, h, q)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q if q is not None else base.base(y, H, m, freq, start, name)
