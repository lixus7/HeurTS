import numpy as np


def _mean(s, w):
    """Trailing mean from inclusive prefix sums."""
    w = min(w, len(s))
    a = np.empty_like(s)
    a[:w] = s[:w] / np.arange(1, w+1)
    a[w:] = (s[w:] - s[:-w]) / w
    return a


def _cov(x):
    # Use a bounded recent window for the covariance estimates.
    x = x[-2048:]
    mu = x.mean()
    x = x - mu
    f = np.fft.rfft(x, 1 << (2 * len(x) - 1).bit_length())
    c = np.fft.irfft(f.real**2 + f.imag**2)[:len(x)]
    c = np.append(c, [0., 0.])
    c /= max(c[0], 1e-30)
    # Covariance of increments from the same zero-padded signal.
    d = 2*c[:-1] - c[1:]
    d[1:] -= c[:-2]
    d[0] -= c[1]
    d /= max(d[0], 1e-30)
    return mu, c[:-2], d[:-1]


def _periods(x, m, freq, cov):
    n = len(x)
    ps = []

    def add(p):
        if 2 <= p <= n // 2 and p not in ps:
            # Require evidence before paying for an extra calendar model.
            if cov is not None and p != m and p < len(cov[1]):
                if max(cov[1][p], cov[2][p]) < 2 / np.sqrt(len(cov[1])):
                    return
            ps.append(p)

    add(m)
    tag = str(freq).split('-')[0].strip()
    unit = tag.lstrip('0123456789')
    step = int(tag[:len(tag)-len(unit)] or 1) or 1
    if unit == 'm' and m == 12:
        unit = 'M'
    cycles = {'s': (60, 3600, 86400), 'min': (60, 1440, 10080),
              'h': (24, 168), 'd': (7, 365), 'b': (5, 260), 'w': (52,),
              'ms': (12,), 'me': (12,), 'q': (4,), 'qe': (4,)}
    unit = {'T': 'min', 'M': 'me', 'm': 'min'}.get(unit, unit.lower())
    for k in cycles.get(unit, ()):
        if k % step == 0:
            add(k // step)

    # Differences distinguish sharp recurrences from slowly decaying correlation.
    if cov is not None:
        _, levels, changes = cov
        c = .5 * (levels + changes)
        n = len(c)
        p = np.arange(2, n // 3 + 1)
        peaks = p[(c[p] > c[p-1]) & (c[p] >= c[p+1])]
        if len(peaks):
            k = peaks[c[peaks].argmax()]
            threshold = max(.1, 2 / np.sqrt(n))
            if c[k] > threshold and max(changes[k], levels[k]-levels[:k].min()) > threshold:
                add(int(k))
    return ps


def _phase(x, p, count):
    """Causal average of the last count observations of the same phase."""
    s = np.zeros(((len(x) + p - 1) // p, p))
    s.ravel()[:len(x)] = x
    np.cumsum(s, axis=0, out=s)
    s[count:] -= s[:-count]
    s /= np.minimum(count, np.arange(1, len(s)+1))[:, None]
    return s.ravel()[:len(x)]


def _linear(x, cov, t, h, future=False):
    # Direct projection from the most recent lag vector. A small ridge
    # stabilizes both the level and increment projections.
    mean, level, change = cov
    end = len(level)
    p = min(16, end // 6)
    i = np.arange(p)
    lags = np.abs(i[:, None] - i)
    k = min(h.max(), end)
    idx = np.minimum(h, k)-1
    hist = x[(t[0] if future else t[:, None]) - np.arange(p+1)]
    offsets = np.arange(1, k+1)[:, None] + i
    result = []
    for diff, c in enumerate((level, change)):
        a = c[lags]
        a.flat[::p+1] += .01
        b = np.append(c, np.zeros(p))[offsets]
        z = hist[..., :-1] - (hist[..., 1:] if diff else mean)
        if future:
            # All horizons share a single origin.
            y = b @ np.linalg.solve(a, z)
            v = (y.cumsum() if diff else y)[idx]
        else:
            coef = b @ np.linalg.inv(a)
            if diff:
                np.cumsum(coef, axis=0, out=coef)
            v = np.einsum('ij,ij->i', z, coef[idx])
        result.append(x[t]+v if diff else mean + np.where(h > end, 0., v))
    return result


def _origins(n, horizon, valid):
    # Stratify pairs by distance. Use all pairs in small blocks and
    # systematically sample large blocks without locking to a fixed phase.
    ends, ts, hs = [], [], []
    start = n // 3
    limit = min(horizon, max(1, n // 3))
    lo = 1
    while lo <= limit:
        hi = min(limit, lo * 3 - 2)
        size = hi - lo + 1
        steps = n - start - lo
        num = min(128, size * steps)
        i = np.arange(num)
        if num == size * steps:
            h = lo + i % size
            t = start + i // size
            keep = t + h < n
            t, h = t[keep], h[keep]
        else:
            h = lo + i * size // num
            t = start + ((i * .61803398875 % 1) * (n - start - h)).astype(int)
        keep = valid[t] & valid[t+h]
        if keep.sum() >= 4:
            ts.append(t[keep])
            hs.append(h[keep])
            ends.append((lo + hi) * .5)
        lo = hi + 1
    return ts, hs, ends


def _models(x, t, h, m, freq, horizon, split):
    n = len(x)
    last = x[t]
    sums = np.cumsum(x)
    out = [last, _mean(sums, 4)[t], _mean(sums, 16)[t], _mean(sums, 64)[t],
           sums[t] / (t+1)]
    # The median is a robust alternative on roughly the 16-point scale.
    if n // 3 >= 15:
        local = x[t[:split+1, None] - np.arange(15)]
        local.partition(7, axis=1)
        out.append(np.append(local[:split, 7], np.full(len(t)-split, local[-1, 7])))
    positive = x.min() >= 0
    if positive and np.count_nonzero(x) < .75*n:
        out.append(np.zeros_like(last))
    # Two time scales for a local line, limiting extrapolation to two blocks.
    for w in (3, min(n // 5, max(6, m, horizon // 2))):
        a = _mean(sums, w)
        slope = (a[t] - a[t-w]) / w
        out.append(a[t] + slope * ((w-1)/2 + np.minimum(h, 2*w)))

    cov = _cov(x) if n >= 24 else None
    if n >= 72:
        v = _linear(x, _cov(x[:n//3]), t[:split], h[:split])
        f = _linear(x, cov, t[split:], h[split:], True)
        out.extend(np.concatenate(pair) for pair in zip(v, f))

    for p in _periods(x, m, freq, cov):
        j = t - (-h % p)
        level = _mean(sums, p)
        level[:p-1] = level[p-1]
        base = level[t]
        pattern = _phase(x - level, p, 8)
        raw = _phase(x, p, 4)
        seasonal = [x[j], raw[j], _phase(x, p, 32)[j],
                    base + pattern[j], last + pattern[j] - pattern[t]]
        slope = (base - level[np.maximum(0, t-p)]) / p
        seasonal.append(base + pattern[j] + slope * np.minimum(h, 2*p))
        if p > 8:
            local = _mean(np.cumsum(x - pattern), 8)
            seasonal.append(local[t] + pattern[j])
        if positive:
            ratio = base / np.maximum(_mean(sums, 4*p)[t], 1e-15)
            seasonal.append(raw[j] * np.clip(ratio, .5, 2))
        if p > n // 3:
            for f in seasonal:
                f[t < p-1] = last[t < p-1]
        out.extend(seasonal)
    return np.asarray(out).T


def _calibrate(err, pred, counts, effective, floor):
    # Batch all horizon groups. Pad short groups with zero loss, then
    # exclude the padding from the order statistics.
    size = counts.max()
    mask = None
    if counts.min() == size:
        e = err.reshape(len(counts), size, -1)
        fitted = pred.reshape(e.shape)
    else:
        cols = np.arange(size)
        mask = cols >= counts[:, None]
        idx = (counts.cumsum()-counts)[:, None] + cols
        idx[mask] = 0
        e, fitted = err[idx], pred[idx]
        e[mask] = 0.
    power = np.minimum(12., 4 + np.sqrt(effective))[:, None]
    loss = np.abs(e).mean(axis=1) + 1e-14
    w = (loss.min(axis=1, keepdims=True) / loss)**power
    w /= w.sum(axis=1, keepdims=True)
    # One more pass rewards forecasts that correct the mixture's errors.
    loss = np.abs(e + e @ w[..., None]).mean(axis=1) + 1e-14
    v = (loss.min(axis=1, keepdims=True) / loss)**(2*power)
    w = .5 * (w + v / v.sum(axis=1, keepdims=True))
    r = (e @ w[..., None])[..., 0]
    if floor is not None:
        r /= np.sqrt((fitted @ w[..., None])[..., 0] + floor)
    if mask is not None:
        r[mask] = np.inf
    r.sort(axis=1)
    rank = (counts[:, None]-1) * np.arange(1, 10) / 10
    a = rank.astype(int)
    rows = np.arange(len(counts))[:, None]
    q = r[rows, a] + (rank-a) * (r[rows, a+1] - r[rows, a])
    q -= q[:, 4:5] * (8 / (8 + effective[:, None]))
    return w, q


def _forecast(x, valid, H, gap, m, freq):
    n = len(x)
    future = np.arange(gap+1, gap+H+1)
    ts, hs, centers = _origins(n, gap+H, valid) if valid.sum() >= 10 else ([], [], [])
    if not ts:
        q = np.quantile(x[valid], np.arange(1, 10) / 10)
        return q[:, None] + (x[-1] - q[:, None]) / (1 + future)
    t = np.concatenate(ts + [np.full(H, n-1)])
    h = np.concatenate(hs + [future])
    split = len(t)-H
    pred = _models(x, t, h, m, freq, gap+H, split)
    if x.min() >= 0:
        np.maximum(pred, 0, out=pred)
    err = x[t[:split] + h[:split], None] - pred[:split]

    # Partial scale adjustment for changing volatility and positive levels.
    vol = _mean(np.cumsum(np.abs(np.diff(x, prepend=x[0]))), min(64, max(16, m)))
    scale = np.sqrt(vol[t] + .25 * vol.mean() + 1e-15)
    positive = x.min() >= 0
    floor = .25 * np.abs(x).mean() + 1e-15
    err /= scale[:split, None]
    counts = np.array([len(o) for o in ts])
    effective = np.minimum(counts, n / np.array(centers))
    w, q = _calibrate(err, pred[:split], counts, effective, floor if positive else None)

    # Interpolate both the forecast mixture and the residual distribution.
    ix = np.interp(np.log(future), np.log(centers), np.arange(len(centers)))
    a = ix.astype(int)
    b = np.minimum(a+1, len(centers)-1)
    u = (ix-a)[:, None]
    mid = np.einsum('ij,ij->i', pred[split:], w[a]*(1-u) + w[b]*u)
    delta = q[a]*(1-u) + q[b]*u
    if future[-1] > n//3 and len(q) > 1:
        # Continue observed spread growth, at most like a random walk.
        spread = q[:, -1] - q[:, 0] + 1e-14
        growth = np.log(spread[-1]/spread[0]) / np.log(centers[-1]/centers[0])
        factor = np.clip(future / centers[-1], 1., 4.) ** np.clip(growth, 0., .5)
        delta += (delta-delta[:, 4:5]) * (factor[:, None]-1)
    s = scale[split:]
    if positive:
        s = s * np.sqrt(mid + floor)
    return (mid[:, None] + delta * s[:, None]).T


def predict(y, H, m, freq):
    """Rows are the conditional deciles 0.1 through 0.9."""
    if H <= 0:
        return np.empty((9, 0))
    y = np.asarray(y, dtype=float)
    good = np.flatnonzero(np.isfinite(y))
    if not len(good):
        return np.zeros((9, H))
    gap = len(y) - 1 - good[-1]
    y = y[good[0]:good[-1]+1]
    n = len(y)
    valid = np.isfinite(y)
    obs = y[valid]
    if obs.min() == obs.max():
        return np.full((9, H), obs[0])

    with np.errstate(all='ignore'):
        # Trim one percent (at least one observation for n >= 10)
        # on each side to estimate a wide fence for extreme spikes.
        k = max(int(len(obs) >= 10), len(obs) // 100)
        lo, hi = np.partition(obs, [k, len(obs)-1-k])[[k, len(obs)-1-k]]
        if lo == hi and np.count_nonzero(obs != lo) == 1:
            return np.full((9, H), lo)
        if hi > lo:
            pad = 2 * (hi - lo)
            obs = np.clip(obs, lo-pad, hi+pad)
        norm = np.max(np.abs(obs))
        x = obs / norm
        if len(obs) < n:
            x = np.interp(np.arange(n), np.flatnonzero(valid), x)
        sign = -1 if x.max() <= 0 else 1
        x *= sign
        f = _forecast(x, valid, H, gap, max(1, int(m)), freq)
        width = np.ptp(x)
        low = max(0. if x.min() >= 0 else -np.inf, x.min() - 2*width)
        f = np.clip(f, low, x.max() + 2*width)
        if sign < 0:
            f = -f[::-1]
        f = np.nan_to_num(f * norm, nan=y[-1])
        return np.maximum.accumulate(f, axis=0)
