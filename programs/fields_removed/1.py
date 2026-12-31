import numpy as np


_Q = np.arange(1, 10) / 10


def _calendar(freq):
    s = str(freq).strip()
    unit = s.lstrip("0123456789")
    step = int(s[:len(s)-len(unit)] or 1) or 1
    # Pandas distinguishes month starts (MS) from milliseconds (ms).
    if unit == "ms":
        return []
    unit = unit.lower().split("-")[0]
    if unit in ("s", "sec", "min", "t", "h", "hr"):
        day = 86400 if unit in ("s", "sec") else 24 if unit in ("h", "hr") else 1440
        periods = (day, day * 7)
    elif unit in ("d", "b"):
        periods = (7, 365) if unit == "d" else (5, 260)
    elif unit == "w":
        periods = (52,)
    elif unit in ("m", "me", "ms"):
        periods = (12,)
    elif unit in ("q", "qe", "qs"):
        periods = (4,)
    else:
        return []
    return [p // step for p in periods if p % step == 0]


def _periods(x, m, freq):
    n = len(x)
    periods = []
    for p in [int(m)] + _calendar(freq):
        if 2 <= p <= n // 2 and p not in periods:
            periods.append(p)
    if n < 16 or len(periods) >= 3:
        return periods

    # Remove the slowly varying level before looking for periodicity.
    w = min(32, n // 4)
    c = np.cumsum(np.r_[0., x])
    z = x[w-1:] - (c[w:] - c[:-w]) / w
    z -= z.mean()
    size = 1 << (2 * len(z) - 1).bit_length()
    ac = np.fft.irfft(abs(np.fft.rfft(z, size))**2, size)[:n//3+2]
    if ac[0] <= 0:
        return periods
    ac /= ac[0]
    peaks = np.flatnonzero((ac[2:-1] > .2) & (ac[2:-1] > ac[1:-2]) &
                           (ac[2:-1] >= ac[3:])) + 2
    for a in periods:
        peaks = peaks[(peaks % a != 0) & (abs(peaks-a) > 1)]
    while len(peaks):
        p = peaks[np.argmax(ac[peaks])]
        periods.append(int(p))
        if len(periods) == 3:
            break
        peaks = peaks[(peaks % p != 0) & (abs(peaks-p) > 1)]
    return periods


def _phase(x, p, cycles):
    # Each column is one seasonal phase. Prefix sums only use past values.
    n = len(x)
    a = np.zeros(((n+p-1)//p, p))
    a.ravel()[:n] = x
    np.cumsum(a, axis=0, out=a)
    a[cycles:] -= a[:-cycles].copy()
    a /= np.minimum(np.arange(1, len(a)+1), cycles)[:, None]
    return a.ravel()[:n]


def _features(x, periods, t, h):
    a = x[t]
    n = len(x)
    spans = [w for w in (4, 16, 64, 256) if 2*w < n]
    X = np.empty((4+len(spans)+3*len(periods), len(t)))
    X[0] = a
    c = np.empty(n+1)
    c[0] = 0
    np.cumsum(x, out=c[1:])
    j = t+1
    for i, w in enumerate(spans, 1):
        X[i] = (c[j] - c[np.maximum(j-w, 0)]) / np.minimum(w, j)
    i = 1 + len(spans)
    X[i] = c[j] / j
    X[i+1] = a + np.minimum(h, 4) * (a - x[t-1])
    w = np.minimum(np.maximum(4, h), j//2)
    if periods:
        p = periods[0]
        cycles = np.minimum((w+p-1)//p, j//(2*p))
        w = np.where(cycles, cycles*p, w)
    d = (c[j] - 2*c[j-w] + c[j-2*w]) / w
    X[i+2] = a + np.minimum(h/w, 2) * d

    for p in periods:
        i += 3
        # Most recent observed instance of the target phase.
        s = t - ((-h) % p)
        avg = _phase(x, p, 8)
        X[i] = np.where(s >= 0, x[s], a)
        X[i+1] = np.where(s >= 0, avg[s], a)
        # Transfer a seasonal change to the latest level.
        prev = np.maximum(s-h, 0)
        X[i+2] = np.where(s >= h, a + avg[s] - avg[prev], X[i+1])
    return X


def _weights(err, overlap):
    # Each row is a candidate's past errors. Work in units of its MAE.
    # Constraining the original weights to sum to one gives b.T @ w = 1.
    _, k, count = err.shape
    scale = np.mean(abs(err), axis=2, keepdims=True) + 1e-14
    unit = scale.min(axis=1, keepdims=True)
    b = unit / scale
    err /= scale
    zt = err.transpose(0, 2, 1)
    ridge = np.eye(k) * (.03 + 4 * overlap[:, :, None])
    w = b / (b*b).sum(axis=1, keepdims=True)
    for _ in range(3):
        v = 1 / (abs(w.transpose(0, 2, 1) @ err) + .1)
        gram = (err*v) @ zt / count
        w = np.linalg.solve(gram + ridge, b)
        w /= (w*b).sum(axis=1, keepdims=True)
    r = -unit * (w.transpose(0, 2, 1) @ err)
    return (w*b)[:, :, 0], r[:, 0, :]


def _offsets(pred, r, overlap):
    # Estimate the dependence of dispersion on forecast magnitude.
    u = abs(pred)
    v = abs(r)
    mu = u.mean(axis=1, keepdims=True)
    mv = v.mean(axis=1, keepdims=True)
    u -= mu
    slope = (u*v).mean(axis=1, keepdims=True)
    slope /= (u*u).mean(axis=1, keepdims=True) + (.1*mu)**2 + 1e-28
    slope = np.clip(slope, 0., mv / (mu + 1e-14)) / (mv + 1e-14)
    r /= np.clip(1 + slope*u, .2, 5.)
    r.sort(axis=1)
    at = _Q * (r.shape[1]-1)
    j = at.astype(int)
    q = r[:, j] + (at-j)*(r[:, j+1] - r[:, j])
    # Long-horizon errors share innovations, so discount their median shift.
    center = q[:, 4:5]
    q = (q-center) * (1 + overlap) + center / (1 + 4*overlap)
    return q, mu, slope


def _sample(n, anchors, idx):
    # Jittered strata avoid locking the origins to one seasonal phase.
    rng = np.random.default_rng(0)
    count = min(n, 256)
    shape = (len(anchors), count)
    a = anchors[:, None]
    half = np.rint(a/3).astype(int)
    h = a - half + (rng.random(shape)*(2*half+1)).astype(int)
    first = max(2, n//5)
    frac = (np.arange(count) + rng.random(shape)) / count
    t = first + (frac*(n-h-first)).astype(int)
    if len(idx) != n:
        # Snap both endpoints to observations and use the actual distance.
        j = np.minimum(np.searchsorted(idx, t), len(idx)-2)
        t = idx[j]
        h = idx[np.minimum(np.searchsorted(idx, t+h), len(idx)-1)] - t
    return t, h


def _forecast(x, H, gap, periods, idx):
    n = len(x)
    steps = np.arange(gap+1, gap+H+1)
    limit = min(H+gap, n//4)
    anchors = [1]
    while anchors[-1] < limit:
        anchors.append(min(limit, 2*anchors[-1]+1))
    anchors = np.array(anchors)
    t, h = _sample(n, anchors, idx)
    target = x[t+h]
    X = _features(x, periods, np.concatenate((t.ravel(), np.full(H, n-1))),
                  np.concatenate((h.ravel(), steps)))
    design = X[:, :-H].reshape(len(X), *t.shape).transpose(1, 0, 2)
    design -= target[:, None, :]
    overlap = anchors[:, None] / n
    weights, r = _weights(design, overlap)
    q, mu, slope = _offsets(target-r, r, overlap)

    # Beyond the last anchor, only one set of coefficients is needed.
    future = X[:, -H:]
    out = np.empty((9, H))
    cut = max(0, limit - gap) if len(anchors) > 1 else 0
    if cut < H:
        mid = weights[-1] @ future[:, cut:]
        width = np.clip(1 + slope[-1]*(abs(mid)-mu[-1]), .2, 5.)
        out[:, cut:] = mid + q[-1, :, None] * width
    if not cut:
        return out

    # Interpolate the full quantile curves at adjacent horizon anchors.
    mid = weights @ future[:, :cut]
    width = np.clip(1 + slope*(abs(mid)-mu), .2, 5.)
    pos = np.interp(steps[:cut], anchors, np.arange(len(anchors)))
    lo = np.minimum(pos.astype(int), len(anchors)-2)
    frac = pos - lo
    col = np.arange(cut)

    def curve(i):
        return mid[i, col] + q.T[:, i] * width[i, col]

    out[:, :cut] = curve(lo)*(1-frac) + curve(lo+1)*frac
    return out


def predict(y, H, m, freq):
    """Return the nine increasing marginal deciles, one column per step."""
    y = np.asarray(y, dtype=float)
    H = int(H)
    idx = np.flatnonzero(np.isfinite(y))
    if H <= 0 or not len(idx):
        return np.zeros((9, max(H, 0)))
    v = y[idx]
    if np.all(v == v[0]):
        return np.full((9, H), v[0])
    gap = len(y)-1-idx[-1]
    last = v[-1]
    idx -= idx[0]
    n = idx[-1]+1
    with np.errstate(all="ignore"):
        k = max(int(len(v) >= 5), len(v)//100)
        part = np.partition(v, (k, len(v)-1-k))
        lo, hi = part[k], part[-1-k]
        if lo == hi and len(v) >= 10:
            return np.full((9, H), lo)
        scale = max(abs(lo), abs(hi)) or np.max(abs(v))
        v = v / scale
        if hi > lo:
            lo, hi = lo/scale, hi/scale
            pad = 3*(hi-lo)
            v = np.clip(v, lo-pad, hi+pad)
        else:
            v = np.clip(v, -4., 4.)
        if n != len(v):
            x = np.interp(np.arange(n), idx, v)
        else:
            x = v
        if len(v) < 6:
            q = np.quantile(v, _Q)
            f = q[:, None] + .5*(v[-1] - q[4])
            out = np.repeat(f, H, axis=1)
        else:
            periods = _periods(x, m, freq)
            out = _forecast(x, H, gap, periods, idx)
        if v.min() >= 0:
            np.maximum(out, 0., out=out)
        if v.max() <= 0:
            np.minimum(out, 0., out=out)
        out = np.nan_to_num(out*scale, nan=last)
        return np.maximum.accumulate(out, axis=0)
