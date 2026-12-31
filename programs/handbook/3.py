"""Direct multi-step forecasts from a single univariate history."""
import numpy as np
import numpy.fft


_grid = np.arange(512)
_offset = _grid * ((np.sqrt(5)-1)/2) % 1 - .5
_position = _grid + (_grid + .5)*np.sqrt(2) % 1
_dec = np.arange(1, 10)/10


def _mean(s, w):
    v = np.empty_like(s)
    v[w:] = (s[w:]-s[:-w])/w
    v[:w] = s[:w]/np.arange(1, w+1)
    return v


def _high(x, p):
    # Remove slow variation for period screening only.
    a = p // 2
    y = np.concatenate((x[a:0:-1], x, x[-2:a-p-1:-1]))
    s = np.concatenate(([0.], y.cumsum()))
    return x - (s[p:]-s[:-p])/p


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    k = int(''.join(c for c in f if c.isdigit()) or 1) or 1
    unit = f.lstrip('0123456789')
    if unit in ('S', 'SEC'):
        cycles = [60, 3600, 86400, 604800]
    elif unit in ('T', 'MIN'):
        cycles = [60, 1440, 10080]
    elif unit in ('H', 'HR'):
        cycles = [24, 168, 8766]
    elif unit == 'D':
        cycles = [7, 365]
    elif unit == 'B':
        cycles = [5, 260]
    elif unit.startswith('W'):
        cycles = [52]
    elif unit.startswith('M'):
        cycles = [12]
    elif unit.startswith('Q'):
        cycles = [4]
    else:
        cycles = []
    periods = {int(m)} | {round(p/k) for p in cycles}
    ranks = {}
    for p in sorted(periods):
        if not 2 <= p <= n//2:
            continue
        r = _high(x, p)
        a, b = r[p:], r[:-p]
        score = 2*(a@b) / (a@a + b@b + 1e-24)
        if score > min(.25, 1.5/np.sqrt(n-p)):
            ranks[p] = score

    # Search for one additional peak, discounting broad autocorrelation.
    if n >= 48:
        r = _high(x, n//4)
        size = 1 << (2*n-1).bit_length()
        s = np.fft.rfft(r, size)
        ac = np.fft.irfft(s*s.conj())
        lag = np.arange(2, n//3+1)
        d = np.maximum(lag//4, 1)
        peak = ac[lag] - (ac[lag-d]+ac[lag+d])/2
        ok = (ac[lag] > ac[lag-1]) & (ac[lag] >= ac[lag+1])
        i = (peak * ok).argmax()
        p = int(lag[i])
        if ok[i] and min(peak[i], ac[p]) > max(.18, 4/np.sqrt(n))*ac[0]:
            if not any(p % q == 0 for q in ranks):
                ranks[p] = ac[p] / ac[0]
    return sorted(ranks, key=ranks.get, reverse=True)[:3]


def _drift(x):
    n = len(x)
    if n < 8:
        return 0.
    t = np.arange(n) - (n-1)*.5
    b = (t@x) / (t@t)
    if not b:
        return 0.
    a = n//2
    u = t[:a] + (n-a)*.5
    slopes = min((u@x[:a])/b, (u@x[-a:])/b) / (u@u)
    strength = abs(b)*n / (np.std(x-b*t) + 1e-12)
    return b * np.clip(slopes, 0., 1.) * np.clip((strength-2)/4, 0., 1.)


def _align(x):
    # Shift the old history only for an abrupt, sustained level break.
    w = int(np.sqrt(len(x)))
    if w < 4:
        return x
    diff = np.abs(np.diff(x))
    j = len(x)-w + diff[-w:-2].argmax()
    jump = x[j]-x[j-1]
    floor = 3*diff.mean()
    if abs(jump) <= floor:
        return x
    old, new = x[j-w:j], x[j:]
    if (jump > 0 and new.min()-old.max() > floor or
            jump < 0 and old.min()-new.max() > floor):
        x[:j] += np.median(new)-np.median(old)
    return x


def _features(x, periods):
    # A telescoping basis. Zero coefficients give persistence, ones on
    # the level differences give the slowest trailing average.
    n = len(x)
    levels, span, shapes = [], [], []
    prev = x
    sums = x.cumsum()
    for w in (2, 4, 16, 64, 256, 1024, 4096):
        slow = _mean(sums, min(w, n))
        levels.append(slow-prev)
        span.append(w)
        prev = slow
        if w >= n:
            break
    for p in periods:
        # Same-phase observations available as of each possible origin.
        a = np.zeros(n+(-n % p))
        a[:n] = x
        a = a.reshape(-1, p)
        f = a.cumsum(axis=0)
        f[12:] -= f[:-12]
        f /= np.minimum(np.arange(1, len(f)+1), 12)[:, None]
        f = f.ravel()[:n]
        fs = np.concatenate(([0.], f.cumsum()))
        center = _mean(fs[1:], p)
        raw = _mean(sums, p)
        radius = p//24
        shapes.append((p, f, center, raw, radius, fs))
        span.extend([np.sqrt(p), np.sqrt(p), np.sqrt(p)])
        if radius:
            span.append(np.sqrt(p))

    def design(o, h):
        cols = [v[o] for v in levels]
        for p, f, center, raw, r, sums in shapes:
            j = o - ((-h) % p)
            season = f[j]-center[o]
            cols.extend([season, center[o]-f[o], x[j]-raw[o]-season])
            if r:
                # Circular smoothing within the last available profile.
                lo, hi = j-r, j+r+1
                left = lo < o-p+1
                right = hi > o+1
                mass = sums[o+1]-sums[o-p+1]
                total = sums[hi-right*p]-sums[lo+left*p]+(left|right)*mass
                cols.append(total/(2*r+1)-center[o])
        return np.moveaxis(np.array(cols), 0, -1)
    return design, np.array(span)


def _fit(X, z, weight, span, h, sparse, total):
    # Ridge towards the last observation. Adjacent multi-step errors
    # share innovations, especially for slow predictors.
    Xt = X.swapaxes(1, 2)
    G = Xt @ (weight[:, :, None]*X)
    energy = (weight*z*z).sum(1, keepdims=True)
    mass = weight.sum(1, keepdims=True)
    frac = np.minimum(1., len(_grid)/total)
    lam = 2*np.maximum(1., np.minimum(h, span)*frac)/mass
    ii = _grid[:len(span)]
    penalty = lam*(G[:, ii, ii] + .1*energy) + 1e-22
    w = weight
    for i in range(1 if sparse else 2):
        if i:
            err = np.abs(z-est)
            mae = (weight*err).sum(1, keepdims=True)/mass
            w = weight/(err + .2*mae + 1e-12)
            w *= mass/w.sum(1, keepdims=True)
            G = Xt @ (w[:, :, None]*X)
        G[:, ii, ii] += penalty
        coef = np.linalg.solve(G, Xt @ (w*z)[:, :, None])
        est = (X@coef)[:, :, 0]
    return coef[:, :, 0], est


def _histories(x, valid, design, span, anchors, start, sparse):
    # One batch of small systems. Pad shorter histories with zero weights.
    h = np.asarray(anchors)[:, None]
    rows = np.flatnonzero(valid)
    first = np.searchsorted(rows, start+h)
    total = len(rows)-first
    size = min(len(_grid), total[0, 0])
    ix = np.where(total > size, (_position[:size]*(total/size)).astype(int),
                  _grid[:size])
    t = rows[np.minimum(len(rows)-1, first+ix)]
    # Vary lead and target separately to avoid aliasing seasonal lags.
    lead = h + np.rint(_offset[:size]*h).astype(int)
    o = np.maximum(start, t-lead)
    X = design(o, t-o)
    w = np.exp((t-len(x)+1)*(2/len(x))) * (ix < total)
    w[~valid[o]] *= .25
    y, base = x[t], x[o]
    coef, est = _fit(X, y-base, w, span, h, sparse, total)
    return y, base+est, coef, np.minimum(size, total[:, 0])


def _deciles(x):
    return np.sort(x, axis=-1)[..., np.rint(_dec*(x.shape[-1]-1)).astype(int)].T


def _quantiles(y, fitted, pred, sparse, h, count, width_factor):
    # Conditional empirical deciles. Pool across levels for small histories.
    n = len(y)
    values = y if sparse else y-fitted
    groups = min(12, n//48)
    if sparse and groups < 2:
        # A short series has too few examples to estimate separate tails.
        pos = np.sort(y[y > 0])
        if not len(pos):
            return np.zeros((9, len(pred)))
        rate = .5*(len(pos)/n+np.clip(pred/pos.mean(), 0., 1.))
        ix = np.ceil(len(pos)*(1-((1-_dec[:, None])/rate))).astype(int)
        return np.concatenate(([0.], pos))[np.maximum(0, ix)]
    if groups < 2 or fitted.min() == fitted.max():
        q = _deciles(values)[:, None]
    else:
        order = fitted.argsort()
        width = n//groups
        idx = _grid[:2*groups-1]*(n-width)//(2*groups-2)
        windows = order[idx[:, None]+_grid[:width]]
        centers = fitted[windows].mean(axis=1)
        local = _deciles(values[windows])
        # All nine rows share interpolation weights, including at ties.
        index = np.interp(pred, centers, _grid[:len(centers)])
        i = np.minimum(index.astype(int), len(centers)-2)
        q = local[:, i]+(local[:, i+1]-local[:, i])*(index-i)
        if not sparse:
            q = .5*q + .5*_deciles(values)[:, None]
    if sparse:
        return np.broadcast_to(q, (9, len(pred)))
    # Avoid carrying a single historical excursion into the future.
    return pred + q[4]*(1-min(.85, 3*h/count)) + (q-q[4])*width_factor


def _forecast(x, valid, H, gap, m, freq, sparse):
    n = len(x)
    if not sparse:
        x = _align(x)
    periods = _periods(x, m, freq)
    b = 0. if sparse else _drift(x)
    x = x - b*np.arange(1-n, 1)
    design, span = _features(x, periods)
    steps = gap + np.arange(1, H+1)
    start = max([n//8] + [p-1 for p in periods])
    limit = min(steps[-1], max(1, n//4))
    anchors = [1]
    while anchors[-1] < limit:
        anchors.append(min(anchors[-1]*4, limit))
    count = valid.sum()
    y, fitted, coef, sizes = _histories(x, valid, design, span, anchors, start, sparse)
    out = np.zeros((9, H))
    future = design(np.full_like(steps, n-1), steps)
    for i, h in enumerate(anchors):
        a = anchors[i-1] if i else 0
        c = anchors[i+1] if i+1 < len(anchors) else steps[-1]+1
        if c <= gap+1:
            continue
        part = slice(max(0, a-gap), c-gap-1)
        d = steps[part]
        mix = np.minimum(1., (d-a)/(h-a))
        if h != limit:
            mix = np.minimum(mix, (c-d)/(c-h))
        obs, fit = y[i, :sizes[i]], fitted[i, :sizes[i]]
        pred = x[-1]+future[part]@coef[i]
        width = 1 + min(.25, .5*len(span)/sizes[i])
        if not sparse and h == limit and steps[-1] > h:
            # Beyond the last estimable horizon, continue only the part
            # of the error variance that grew relative to one-step changes.
            mae = np.abs(obs-fit).mean()
            ratio = np.abs(np.diff(x)).mean()/(mae+1e-12)
            width *= np.sqrt(1+max(0., 1-ratio**2)*np.clip(d/h-1, 0, 1))
        q = _quantiles(obs, fit, pred, sparse, h, count, width)
        out[:, part] += q*mix
    return out + b*(-np.expm1(-steps/(n/2)))*(n/2)


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return deciles 0.1 through 0.9 by future step, shape (9, H)."""
    y = np.asarray(y, dtype=float)
    seen = np.flatnonzero(np.isfinite(y))
    if not len(seen):
        return np.zeros((9, H))
    v = y[seen]
    if v.min() == v.max():
        return np.full((9, H), v[-1])
    gap = len(y)-1-seen[-1]
    seen -= seen[0]
    n = seen[-1]+1
    valid = np.zeros(n, bool)
    valid[seen] = True
    positive = v.min() >= 0
    sparse = positive and np.mean(v == 0) >= .25
    # Limit isolated spikes before scaling to avoid underflow elsewhere.
    if len(v) >= 4:
        k = max(1, len(v)//100)
        ordered = np.partition(v, [k, len(v)-1-k])
        lo, hi = ordered[k], ordered[-1-k]
        if hi > lo:
            margin = 3*(hi-lo)
            if v[-1] > hi+margin or v[-1] < lo-margin:
                v[-1] = v[-2]
            v = np.clip(v, lo-margin, hi+margin)
        elif not sparse and np.sign(v[-1]-lo)*np.sign(v[-2]-lo) <= 0:
            return np.full((9, H), lo)
    scale = np.max(np.abs(v)) or 1.
    v /= scale
    if positive:
        unit = max(np.median(v[v > 0]), 1e-6)
        v = np.arcsinh(v/unit)
    x = v if n == len(v) else np.interp(np.arange(n), seen, v)
    q = _forecast(x, valid, H, gap, m, freq, sparse)
    if positive:
        q = unit*np.sinh(np.clip(q, 0., np.arcsinh(3/unit)))
    else:
        q = np.clip(q, -3, 3)
    return np.maximum.accumulate(np.nan_to_num(q*scale), axis=0)
