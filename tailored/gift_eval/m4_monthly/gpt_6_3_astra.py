"""Monthly distributions. All adjustments use the current history only."""
import numpy as np
import base

PROBS = np.arange(1, 10) / 10


def _smooth(y, q, weight):
    # Extrapolate the monthly increments of very smooth curves.
    H = q.shape[1]
    d = np.diff(y[-120:])
    h = np.arange(1, H + 1)
    forecasts = []
    for k in (2, 4):
        windows = np.lib.stride_tricks.sliding_window_view(d, k + 1)
        X = windows[:, :k]
        gram = X.T @ X
        penalty = .01 * gram.trace() / k
        coef = np.linalg.solve(gram + penalty * np.eye(k), X.T @ windows[:, k])
        path = np.zeros(k + H)
        path[:k] = d[-k:]
        for j in range(H):
            path[j+k] = path[j:j+k] @ coef
        forecasts.append(np.cumsum(path[k:]))
    delta = np.mean(forecasts, axis=0) * 12 / (12 + h)
    limit = h * np.max(abs(d))
    mid = y[-1] + np.clip(delta, -limit, limit)
    width = .25 + .75 * h / H
    return q + weight * (mid - q[4] + (width - 1) * (q - q[4]))


def _copies(y, q):
    # Find positions that reproduce an earlier reading in every 7-point block.
    n = len(y)
    copies = {}
    for phase in range(7):
        for lag in (2, 3):
            idx = np.arange(n + phase - 7, lag - 1, -7)
            if (len(idx) >= 4 and np.all(y[idx] == y[idx-lag])
                    and len(np.unique(y[idx])) >= 4):
                copies[phase] = lag
    if len(copies) != 3:
        return None
    blocks = y[-21:].reshape(3, 7)
    local = np.quantile(blocks, PROBS, axis=0)
    local += y[-14:].mean() - blocks.mean()
    out = q.copy()
    for j in range(q.shape[1]):
        pos = j % 7
        if pos in copies:
            src = j - copies[pos]
            out[:, j] = y[src] if src < 0 else out[:, src]
        else:
            out[:, j] = (2 * q[:, j] + local[:, pos]) / 3
    return out


def _adjust(y, q):
    x = y[-48:]
    d = np.diff(x)
    if np.all(d == d[0]):
        return q
    if np.any(x[2:] == x[:-2]):
        result = _copies(y, q)
        if result is not None:
            return result

    roughness = np.mean(abs(np.diff(d))) / np.mean(abs(d))
    if roughness < .5:
        return _smooth(y, q, 1 - 2 * roughness)

    # A few extreme highs, with the bulk still around the old level.
    med = np.median(x)
    tail = x[-12:]
    mad = np.median(abs(x - med))
    cap = med + max(med / 4, 4 * mad)
    high = x > max(3 * med, med + 12 * mad)
    # Don't suppress a peak that recurs in the same month every year.
    yearly = high[24:] & high[12:-12] & high[:-24]
    if high.any() and not yearly.any() and y[-1] <= cap:
        stable = max(0, 1 - 2 * abs(np.median(tail) - med) / med)
        old = np.quantile(x, PROBS)
        new = np.quantile(tail, PROBS)
        empirical = np.minimum(cap, (old + new) / 2)
        q = q + .75 * stable * (empirical[:, None] - q)

    # Very wide intervals on short histories can reflect a past level shift.
    if len(y) < 120:
        z = x[-18:]
        level = np.median(z)
        half = (q[8] - q[0]).mean() / 2
        if half > level / 4:
            recent = max(3 * np.mean(abs(np.diff(z))),
                         2 * np.mean(abs(z[6:] - z[:-6])),
                         2 * np.mean(abs(z - level)))
            if recent < half:
                w = min(.75, 4 * half / level - 1, 2 - len(y) / 60)
                q = q[4] + (q - q[4]) * (1 - w * (1 - recent / half))
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, dtype=float)
        if len(x) < 36 or not np.isfinite(x).all() or np.min(x) <= 0:
            return b
        with np.errstate(all='ignore'):
            q = _adjust(x, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return b
