"""Loads the forecasting programs and runs them on one series.

build.py and the page use this same file, so both call the programs in the same way.
"""
import types
import numpy as np

np.seterr(all='ignore')


def load(source, name):
    module = types.ModuleType(name)
    exec(compile(source, name, 'exec'), module.__dict__)
    return module


def repeat_last_cycle(y, H, m):
    """Used only if a program raises an error or returns an unusable array."""
    x = np.asarray(y, float)
    i = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x)), 0))
    x = np.where(np.isfinite(x[i]), x[i], 0.) if len(x) else np.zeros(1)
    return np.tile(np.resize(x[-m:], H) if len(x) >= m else np.full(H, x[-1]), (9, 1))


def one(program, y, H, m, freq):
    try:
        q = np.asarray(program.predict(y.copy(), H, m, freq), float)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, 0), False
    except Exception:
        pass
    return repeat_last_cycle(y, H, m), True


def run(programs, y, H, m, freq):
    """Returns (programs, 9 quantiles, H steps) and the number of failed programs."""
    y = np.asarray(y, float)[-8192:]
    out = [one(p, y, H, m, freq) for p in programs]
    return np.stack([q for q, _ in out]), sum(bad for _, bad in out)


def brief(Q):
    """Keeps the 10%, 50% and 90% lines of each program and the mean of its nine lines."""
    return np.concatenate([Q[:, [0, 4, 8]], Q.mean(1, keepdims=True)], 1)


def distant(combine, y, H, m, freq):
    """The distant level of the last step, computed by the combination file itself.

    Returns the level for each step, how strongly it counts, and the length of the shortest cycle.
    """
    y = np.asarray(y, float)[-8192:]
    n = len(y)
    g = min(1, max(0, n / 200 - 1))
    u = combine.far(y, H, m, freq) if g else None
    p = min(min([p for p in combine.periods(m, freq, n) if p >= 4], default=1), H)
    return np.zeros(H) if u is None else u, 0. if u is None else g, p


def mix(rows, weights, level, strength, p, n, floor):
    """The last step on the short form. The page does the same in JavaScript when a pen is lifted."""
    w = np.asarray(weights, float)
    q = np.tensordot(w / w.sum(), rows, 1)
    H = q.shape[1]
    if strength:
        d = level - q[3]
        if p > 1:
            s = np.r_[0., np.cumsum(d)]
            i = np.arange(H)
            a, b = np.maximum(0, i - p // 2), np.minimum(H, i - p // 2 + p)
            d = (s[b] - s[a]) / (b - a)
        h = np.arange(1, H + 1)
        q = q + d * h / (h + n / 8) * strength
        if floor:
            q = np.maximum(q, 0)
    return q[:3]
