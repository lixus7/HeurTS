"""Hourly Shenzhen taxi speeds, January 2015."""
import datetime as dt

import numpy as np

import base


_HOUR = np.arange(24)
_D = np.abs(_HOUR[:, None] - _HOUR)
_D = np.minimum(_D, 24 - _D)
_NEAR = np.exp(-_D / 1.5)
_NEAR /= _NEAR.sum(axis=1, keepdims=True)
_PROB = np.arange(1, 10) / 10


def _profile(level, signal):
    # Common clock curve plus a partially pooled weekend contrast. Allow
    # bigger differences near rush hours, especially on faster roads.
    common = 2 + signal * np.exp(-_D / 2)
    am = np.exp(-((_HOUR - 8.5) / 2) ** 2)
    pm = np.exp(-((_HOUR - 17.5) / 2) ** 2)
    amp = np.clip(level / 16, .2, 1) * (1/3 + am + pm/2)
    contrast = np.outer(amp, amp) * np.exp(-_D / 1.5)
    day = np.arange(2) - 2/7
    return np.tile(common, (2, 2)) + np.kron(np.outer(day, day), contrast)


def _continue_line(x, q):
    # Some series contain runs of exactly equal first differences.
    # Mix the current line with the ordinary forecast until the next knot.
    same = np.abs(np.diff(x, 2)) < 1e-4
    if not same[-1]:
        return q
    runs = np.count_nonzero(same[1:] & ~same[:-1]) + int(same[0])
    length = same.sum() / runs
    k = np.arange(1, q.shape[1] + 1)
    delta = (x[-1] - x[-2]) * k
    prob = np.exp(-k / (length + 1) - np.abs(delta) / (2*x.std() + 1e-8))
    line = np.clip(x[-1] + delta, 0, x.max())
    # Move each quantile towards the line by the corresponding probability
    # mass, using the empirical spacing between adjacent quantiles.
    def lookup(p):
        v = np.clip(10*p - 1, 0, 8)
        i = np.minimum(v.astype(int), 7)
        return q[i, k-1] * (1 - (v-i)) + q[i+1, k-1] * (v-i)
    lo = lookup((_PROB[:, None] - prob) / (1-prob))
    hi = lookup(_PROB[:, None] / (1-prob))
    return np.clip(line, lo, hi)


def _forecast(y, H, start):
    # Regime change on Jan 11. Treat the four transition days as a
    # separate level, and use only the later period for residuals.
    elapsed = (start.date() - dt.date(2015, 1, 11)).days * 24 + start.hour
    n = min(len(y), elapsed)
    recent = min(n, elapsed - 4*24)
    if recent < 4*24:
        raise ValueError("insufficient post-change history")
    x = np.array(y[-n:], dtype=float)
    ok = np.isfinite(x)
    if not ok.all():
        if not ok[-recent:].any():
            raise ValueError("missing post-change history")
        j = np.flatnonzero(ok)
        x = np.interp(np.arange(n), j, x[j])
    v = x[-recent:]
    level = v.mean()
    if v.max() == v.min():
        return np.full((9, H), level)
    z = x - level
    weights = np.ones(n)
    if n > recent:
        z[:-recent] -= z[:-recent].mean()
        weights[:-recent] = .25

    t = np.arange(-n, H) + start.hour
    weekend = (start.weekday() + t // 24) % 7 >= 5
    state = t % 24 + 24 * weekend
    past, future = state[:n], state[n:]
    hour = past[-recent:] % 24
    counts = np.bincount(hour)
    avg = np.bincount(hour, v) / counts
    noise = np.sum((v - avg[hour])**2) / (recent - 24) + 1e-8
    signal = max(.02, avg.var() / noise - 24/recent)
    kernel = _profile(level, signal)

    def fit(w):
        # Aggregate repeated observations into 48 sufficient statistics.
        count = np.bincount(past, w, minlength=48)
        total = np.bincount(past, w*z, minlength=48)
        cov = np.linalg.solve(np.eye(48) + kernel * count, kernel)
        return cov @ total, cov.diagonal()

    def spread(resid):
        s = np.bincount(hour, np.abs(resid[-recent:])) / counts
        return (2*s + _NEAR @ s + s.mean()) / 4 + 1e-8

    mu, _ = fit(weights)
    e = z - mu[past]
    s = spread(e)
    # One robust re-fit limits the effect of isolated spikes.
    local = s[past % 24]
    w = np.minimum(1, 2*local / (np.abs(e) + 1e-8))
    mu, uncertainty = fit(weights * w * s.mean() / local)
    e = z - mu[past]
    s = spread(e)
    # Pool more across hours for slow, noisy roads. Preserve asymmetry.
    s = s.mean() + np.clip(level / 16, .2, 1) * (s - s.mean())
    r = (e / s[past % 24])[-recent:]
    phi = r[:-1] @ r[1:] / (r[:-1] @ r[:-1] + 1e-8)
    decay = np.clip(phi, 0, .99) ** np.arange(1, H+1)
    center = level + mu[future] + decay * e[-1]
    scale = s[future % 24] * (1 + uncertainty[future]) * np.sqrt(1 - decay**2)
    q = center + np.quantile(r, _PROB)[:, None] * scale
    return _continue_line(v, q) if ok[-3:].all() else q


def predict(y, H, m, freq, start, name):
    try:
        if not np.isfinite(y).any():
            return np.zeros((9, H))
        q = _forecast(y, H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.maximum(0, np.sort(q, axis=0))
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
