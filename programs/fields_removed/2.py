import numpy as np


def _periods(x, m, freq):
    n = len(x)
    periods = []

    def add(p):
        if 2 <= p <= n // 2 and p not in periods:
            periods.append(p)

    add(int(m))
    f = str(freq).strip().lower().split('-')[0]
    suffix = f.lstrip('0123456789')
    step = max(1, int(f[:len(f)-len(suffix)] or 1))
    unit = suffix.strip()
    daily = {'s': 86400, 'min': 1440, 't': 1440, 'h': 24, 'd': 1}.get(unit)
    if daily:
        for k in (daily, daily * 7):
            if k % step == 0:
                add(k // step)
        if daily == step:
            add(365)
    elif unit == 'b':
        add(5)
    elif unit in ('w', 'm', 'me', 'ms', 'q', 'qe', 'qs'):
        add((52 if unit == 'w' else 12 if unit.startswith('m') else 4) // step)

    # Search for a peak in autocorrelation after removing a local mean.
    if n >= 32 and len(periods) < 3:
        t = np.arange(n)
        width = min(64, n // 4)
        left, right = np.maximum(0, t - width), np.minimum(n, t + width + 1)
        s = np.concatenate(([0.], x.cumsum()))
        z = x - (s[right] - s[left]) / (right - left)
        size = 1 << (2*n-1).bit_length()
        a = np.fft.rfft(z, size)
        r = np.fft.irfft(a.real**2 + a.imag**2, size)[:n//3+2]
        r /= max(r[0], 1.e-16)
        p = np.arange(2, len(r)-1)
        peaks = (r[p] >= r[p+1]) & (r[p] > r[p-1])
        score = r[p] - (r[p//2] + r[(p+1)//2]) / 4
        for k in periods:
            peaks &= p % k != 0
        i = np.argmax(np.where(peaks, score, -1))
        if peaks[i] and r[p[i]] > max(.2, 3/np.sqrt(n)):
            add(int(p[i]))
    return periods[:3]


def _features(x, o, h, periods, zero):
    # Each row uses the history through origin o, inclusive.
    n = len(x)
    c = np.concatenate(([0.], x.cumsum()))
    end = o + 1

    def mean(w):
        w = np.minimum(end, w)
        return (c[end] - c[end-w]) / w

    last = x[o]
    cols = [last, x[o-1]]
    for window in (4, 16, 64, 256):
        if window < n:
            cols.append(mean(window))
    cols.append(mean(end))
    for window in sorted({min(n, 16), min(n, 128), n}):
        long = np.minimum(end, window)
        short = np.maximum(1, long // 4)
        a = mean(short)
        slope = 2 * (a - mean(long)) / (long - short)
        cols.append(a + slope * ((short-1)/2 + np.minimum(h, long)))

    # Local roughness and same-phase variability for the scale model.
    v = np.concatenate(([0., 0.], np.abs(np.diff(x)).cumsum()))
    w = np.minimum(o, 32)
    scales = [(v[end] - v[end-w]) / w]
    for p in periods:
        # Cumulative sums down each column of a cycles x phases array.
        pad = np.zeros((-n) % p)
        sums = np.concatenate((x, pad)).reshape(-1, p).cumsum(axis=0)
        j = o - (-h % p)
        level = mean(p)
        first = x[j]
        cols.append(first)

        template = sums.copy()
        template[4:] -= sums[:-4]
        template /= np.minimum(4, np.arange(1, len(sums)+1))[:, None]
        template = template.ravel()[:n]
        fast = template[j]
        resid = np.concatenate(([0.], (x-template).cumsum()))
        w = np.minimum(min(4, p), end)
        cols.extend([fast, fast + (last-template[o]),
                     fast + (resid[end] - resid[end-w]) / w])
        scales.append(np.abs(first-fast))

        # Use complete seasons so phase and level have identical support.
        k = np.minimum(end//p, 32)
        prev = j-k*p
        sums = sums.ravel()
        slow = (sums[j] - np.where(prev >= 0, sums[prev], 0.)) / k
        base = mean(k*p)
        shift = level - base
        cols.extend([slow, slow + shift])
        if np.isfinite(zero):
            change = (shift / (base-zero + 1.e-8)).clip(-.75, 3)
            cols.append(slow + (slow-zero) * change)
        ahead = (o+h-j)//p
        cols.append(slow + shift * (1 + 2*np.minimum(ahead, k)/np.maximum(1, k-1)))
    return np.array(cols).T, np.array(scales).T


def _mv(a, x):
    return (a @ x[..., None])[..., 0]


def _combine(d, weight, penalty):
    # One regularized absolute-error fit per lead range, in units of MAE.
    mae = _mv(np.abs(d).transpose(0, 2, 1), weight) + 1.e-8
    best = mae.min(axis=1, keepdims=True)
    inv = best / mae
    prior = inv**4
    prior /= prior.sum(axis=1, keepdims=True)
    a = prior
    z = d / mae[:, None]
    ridge = np.eye(d.shape[2]) * penalty[:, None, None]
    rhs = np.stack((penalty[:, None]*prior/inv, inv), axis=-1)
    for _ in range(3):
        r = _mv(d, a)
        w = weight * best / np.maximum(np.abs(r), .2*best)
        gram = (z.transpose(0, 2, 1) * w[:, None]) @ z
        sol = np.linalg.solve(gram + ridge, rhs)
        b, u = sol[..., 0], sol[..., 1]
        # Lagrange multiplier for sum(a) == 1.
        mult = (1 - (inv*b).sum(axis=1)) / (inv*u).sum(axis=1)
        a = inv * (b + u*mult[:, None])
    return a


def _bands(err, scales, future, weight, idx):
    # Predict absolute error conditional on volatility, phase and level.
    mag = np.abs(err)
    avg = (weight*mag).sum(axis=1, keepdims=True) + 1.e-8
    center = _mv(scales.transpose(0, 2, 1), weight)
    v = scales - center[:, None]
    std = np.sqrt(_mv((v*v).transpose(0, 2, 1), weight)) + 1.e-8
    v = (v / std[:, None]).clip(-4, 4)
    mat = v.transpose(0, 2, 1) * weight[:, None]
    gram = mat @ v + .5*np.eye(v.shape[-1])
    rhs = _mv(mat, np.minimum(mag/avg, 4) - 1)
    coef = np.linalg.solve(gram, rhs[..., None])[..., 0]
    scale = (1 + _mv(v, coef)).clip(.25, 4)
    vf = ((future - center[idx])/std[idx]).clip(-4, 4)
    sf = (1 + (vf*coef[idx]).sum(axis=1)).clip(.25, 4)

    e = err / scale
    order = e.argsort(axis=1)
    es = np.take_along_axis(e, order, axis=1)
    w = np.take_along_axis(weight, order, axis=1)
    cdf = w.cumsum(axis=1) - .5*w
    levels = np.arange(1, 10) / 10
    q = np.array([np.interp(levels, p[ok], row[ok])
                  for p, row, ok in zip(cdf, es, w > 0)])
    return q[idx] * sf[:, None]


def _forecast(x, good, h, periods, zero):
    n = len(x)
    start = max(1, n//5, max(periods, default=1)-1)
    cap = n//3
    # Stratify the origins, mixing different leads around each anchor.
    top = min(h[-1], cap)
    intervals = int(np.ceil(np.log(top)/np.log(3)))
    anchors = np.unique(np.rint(np.geomspace(1, top, 1+intervals)))
    size = min(192, n)
    shape = len(anchors), size
    rng = np.random.default_rng(0)
    leads = np.rint(anchors[:, None] * 3**(rng.random(shape)-.5)).astype(int).clip(1, cap)
    leads[0] = 1
    grid = (np.arange(size) + rng.random(shape)) / size
    orig = start + ((n-start-leads)*grid).astype(int)
    target = orig + leads
    weight = np.exp2((orig-n) / min(n/2, 1024))
    if not good.all():
        # Drop imputed pairs unless fewer than half are usable.
        valid = good[orig] & good[target]
        fallback = .125 * (valid.mean(axis=1, keepdims=True) < .5)
        weight *= np.where(valid, 1., fallback)
    weight /= weight.sum(axis=1, keepdims=True)

    o = np.concatenate((orig.ravel(), np.full(len(h), n-1)))
    lead = np.concatenate((leads.ravel(), h))
    c, scales = _features(x, o, lead, periods, zero)
    train = c[:orig.size].reshape(*shape, -1)
    scale = scales[:orig.size].reshape(*shape, -1)
    test, future = c[orig.size:], scales[orig.size:]
    y = x[target]
    reg = np.minimum(1., .02 + 4*(weight**2).sum(axis=1) + anchors/n)
    a = _combine(train - y[:, :, None], weight, reg)
    fit = _mv(train, a)
    # Blend neighboring forecasts and quantiles in log lead time.
    pos = np.interp(np.log(h), np.log(anchors), np.arange(len(anchors)))
    lower = pos.astype(int)
    frac = (pos-lower)[:, None]
    idx = np.concatenate((lower, np.minimum(lower+1, len(anchors)-1)))
    pred = np.einsum('ij,kij->ki', test, a[idx].reshape(2, len(h), -1)).ravel()
    future = np.vstack((future, future))
    if np.isfinite(zero):
        scale = np.concatenate((scale, fit[..., None]), axis=2)
        future = np.column_stack((future, pred))
    offsets = _bands(y-fit, scale, future, weight, idx)
    q = pred[:, None] + offsets
    return ((1-frac)*q[:len(h)] + frac*q[len(h):]).T


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return deciles 0.1 through 0.9 in ascending rows, one column per lead."""
    y = np.asarray(y, dtype=float)[-8192:]
    good = np.flatnonzero(np.isfinite(y))
    if H <= 0 or not len(good):
        return np.zeros((9, H))
    obs = y[good]
    if np.min(obs) == np.max(obs):
        return np.full((9, H), obs[0])
    h = np.arange(1, H+1) + (len(y)-1-good[-1])
    good = good - good[0]
    n = int(good[-1]+1)

    # Normalize before subtracting, so even the full float range is safe.
    k = min(len(obs)//4, max(1, len(obs)//64))
    lo, hi = np.partition(obs, [k, len(obs)-k-1])[[k, len(obs)-k-1]]
    if lo == hi:
        rare = np.abs(obs[obs != lo])
        if len(rare) == 1:
            return np.full((9, H), lo)
        mid = (len(rare)-1)//2
        unit = max(abs(lo), np.partition(rare, mid)[mid])
    else:
        unit = max(abs(lo), abs(hi))
    x = (obs/unit).clip(-8, 8)
    lo, hi = lo/unit, hi/unit
    if hi > lo:
        margin = 4*(hi-lo)
        x = x.clip(lo-margin, hi+margin)
    center, upper = x.min(), x.max()
    span = upper-center
    if span == 0:
        return np.full((9, H), np.median(x)*unit)
    x = (x-center)/span
    if n < 4 or len(obs) < 3:
        out = np.repeat(np.quantile(x, np.arange(1, 10)/10)[:, None], H, axis=1)
    else:
        mask = np.zeros(n, bool)
        mask[good] = True
        if not mask.all():
            x = np.interp(np.arange(n), good, x)
        zero = -center/span if center >= 0 else np.nan
        out = _forecast(x, mask, h, _periods(x, m, freq), zero)
    out = out.clip(-1, 2)
    if center >= 0:
        out = np.maximum(out, -center/span)
    if upper <= 0:
        out = np.minimum(out, -center/span)
    return np.nan_to_num((out*span + center)*unit)
