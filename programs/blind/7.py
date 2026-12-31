import numpy as np
from numpy import fft


_GRID = np.arange(768)
# Golden-ratio sequence: spread the leads without locking to a calendar.
_FRAC = (_GRID * ((5**.5-1)/2)) % 1
_TENTHS = np.arange(1, 10)
_EPS = 1e-10


def _average(x, k):
    """Trailing mean with shorter windows at the left edge."""
    s = np.cumsum(x)
    s[k:] -= s[:-k]
    return s / np.minimum(np.arange(1, len(x)+1), k)


def _cycles(x, m, freq, spread):
    n = len(x)
    periods = {int(m)}
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    if unit in ('S', 'T', 'MIN', 'H'):
        dt = k * dict(S=1, T=60, MIN=60, H=3600)[unit]
        periods.update(t//dt for t in (60, 3600, 86400, 604800, 31536000)
                       if t % dt == 0)
    else:
        cal = {'D': (7, 365), 'B': (5, 260), 'W': (52,),
               'M': (12,), 'MS': (12,), 'ME': (12,), 'Q': (4,)}
        periods.update(round(t/k) for t in cal.get(unit, ()))

    # A non-calendar peak needs both persistence and an intervening valley.
    if n >= 32:
        recent = x[-4096:]
        w = len(recent)//8
        z = recent - _average(recent, w)
        z[:w] *= np.arange(w)/w
        size = 1 << (2*len(z)-1).bit_length()
        spec = fft.rfft(z, size)
        ac = fft.irfft(spec.real**2 + spec.imag**2, size)[:len(z)//3+1]
        peak = np.minimum(ac, ac-np.minimum.accumulate(ac))
        peak[1:-1] *= (ac[1:-1] >= ac[:-2]) & (ac[1:-1] > ac[2:])
        p = 2 + peak[2:].argmax()
        if peak[p] > .2*ac[0]:
            periods.add(p)

    scores = []
    for p in periods:
        if 2 <= p <= 2*n//3:
            err = np.abs(x[p:] - x[:-p]).mean()
            r = max(1, p//2)
            ref = min(spread, np.abs(x[r:] - x[:-r]).mean())
            strength = max(0., 1 - err/max(ref, _EPS))
            if strength > 1/(n-p)**.5 or p == m:
                scores.append((strength, p))
    cycles = []
    for strength, p in sorted(scores, reverse=True)[:2]:
        # Mean of up to eight observations in the same phase, including x[t].
        a = np.zeros(((n+p-1)//p, p))
        a.ravel()[:n] = x
        np.cumsum(a, axis=0, out=a)
        a[8:] -= a[:-8]
        profile = a.ravel()[:n] / np.minimum(8, 1 + np.arange(n)//p)
        cycles.append((p, strength, profile))
    return cycles


def _quant(x):
    n = x.shape[-1]
    i = _TENTHS*n//10
    return np.sort(x, axis=-1)[..., i].T


def _calibrate(y, fitted, pred, vol, future_vol, band, repeated, effective):
    """Row i holds training predictions for the i-th horizon band."""
    rows, n = y.shape
    error = y-fitted
    bins = min(12, n//64)
    if bins >= 2 or repeated:
        noise = np.abs(error).mean(axis=1)
    if bins >= 2:
        signal = np.abs(fitted-fitted.mean(axis=1, keepdims=True)).mean(axis=1)
        local = np.minimum(1., 2*signal/(noise+_EPS))[band]
        width = n//bins
        order = np.argsort(fitted, axis=1)
        if n % bins:
            order = order[:, _GRID[:bins*width]*(n-1)//(bins*width-1)]
        groups = order.reshape(rows, bins, width)
        row = np.arange(rows)[:, None, None]
        knots = fitted[row, groups].mean(axis=2)
        right = (knots[band] < pred[:, None]).sum(axis=1).clip(1, bins-1)
        left = right-1
        low = knots[band, left]
        a = ((pred-low)/np.maximum(knots[band, right]-low, _EPS)).clip(0, 1)

        def interp(values):
            levels = _quant(values[row, groups])
            lower = levels[:, left, band]
            return lower + a*(levels[:, right, band]-lower)

    if repeated:
        # Use observed quantiles to retain atoms (especially zero demand).
        naive = np.abs(y-y.mean(axis=1, keepdims=True)).mean(axis=1)
        mass = min(1., 3*repeated)*np.minimum(1., noise/(.5*naive+_EPS))
        raw = _quant(y)[:, band]
        if bins >= 2:
            raw += local*(interp(y)-raw)
        if mass.min() == 1:
            return raw

    res = error/vol
    q = _quant(res)
    # Overlapping misses may represent a single long excursion.
    q -= q[4] * (5/(5+effective))
    out = q[:, band]
    if bins >= 2:
        mix = .5 * local * (effective/(effective+12))[band]
        out += mix*(interp(res)-out)
    out *= future_vol[band]
    out += pred
    if repeated:
        out += mass[band]*(raw-out)
    return out


def _fit(A, target, recency, effective):
    """Batched ridge fits. Reweight once towards absolute error."""
    penalty = (.004 + .5/effective)[:, None]
    scale = np.abs(target).mean(axis=1) + _EPS
    diag = np.arange(A.shape[1])

    def solve(w):
        aw = A*w[:, None, :]
        gram = aw @ A.swapaxes(1, 2)
        floor = w.sum(axis=1)*scale**2
        gram[:, diag, diag] += penalty*(gram[:, diag, diag]+floor[:, None])
        return np.linalg.solve(gram, aw @ target[:, :, None])

    initial = solve(recency)
    err = np.abs(target-(A.swapaxes(1, 2) @ initial)[:, :, 0])
    w = recency / (1 + err/(err.mean(axis=1, keepdims=True)+_EPS))
    return solve(w)[:, :, 0]


def _mean_at(s, end, k):
    return (s[end]-s[np.maximum(0, end-k)])/np.minimum(end, k)


def _forecast(x, pos, H, gap, m, freq, repeated):
    n = len(x)
    steps = gap + np.arange(1, H+1)
    # Mean pairwise absolute difference, with the ordered-sample identity.
    spread = max(_EPS, np.sort(x) @ (4*np.arange(n)-2*(n-1)) / n**2)
    dx = np.empty(n)
    dx[0] = 0.
    dx[1:] = np.abs(x[1:]-x[:-1])
    avg_change = dx.mean()
    persistence = max(0., 1 - avg_change/spread)
    cycles = _cycles(x, m, freq, spread)
    season = cycles[0][1] if cycles else 0.
    period = cycles[0][0] if season > .25 else 1
    first = max([3]+[p-1 for p, _, _ in cycles])
    if len(pos) < n:
        first = pos[pos.searchsorted(first)]
    limit = min(steps[-1], max(1, min(n//4, (n-first)//2)))
    centers = [1]
    while centers[-1] < limit:
        centers.append(min(4*centers[-1], limit))

    hs = np.array(centers)
    hs = hs[max(0, hs.searchsorted(steps[0])-1):]
    rows = len(hs)
    # Two adjacent models per future date. Their quantiles will be blended.
    ix = hs.searchsorted(steps)
    left = np.maximum(0, ix-1)
    right = np.minimum(rows-1, ix)
    band = np.concatenate((left, right))
    alpha = np.minimum(1., (steps-hs[left])/np.maximum(1, hs[right]-hs[left]))

    # Spread the target dates across the available history in each band.
    start = pos.searchsorted(first+hs)
    count = min(len(_GRID), len(pos)-start[-1])
    if count < 2:
        return np.repeat(_quant(x[pos])[:, None], H, axis=1)
    t = pos[start[:, None] + (len(pos)-1-start[:, None])*_GRID[:count]//(count-1)]
    span = hs[:, None]//2
    lead = hs[:, None]-span + (_FRAC[:count]*(2*span+1)).astype(int)
    origin = np.maximum(first, t-lead)
    if len(pos) < n:
        # Past interpolations must use only observations up to the origin.
        origin = pos[pos.searchsorted(origin, side='right')-1]
    lead = t-origin
    effective = np.minimum(count, (n-first)/np.maximum(hs, lead.mean(axis=1)))
    train = count*rows
    o = np.concatenate((origin.ravel(), np.full(2*H, n-1)))
    d = np.concatenate((lead.ravel(), steps, steps))
    windows = np.minimum(n//4, np.maximum(max(4, period), hs))
    k = np.concatenate((np.repeat(windows, count), windows[band]))
    sx = np.concatenate(([0.], np.cumsum(x)))
    level = _mean_at(sx, o+1, k)
    trend = 2*(level-_mean_at(sx, o+1, 2*k))*np.minimum(d/k, 1.5)

    # Regress differences from the local level. Shrink towards a mixture
    # of persistence, smoothing, damped drift and phase averages.
    cols = [x[o]-level, _mean_at(sx, o+1, 4)-level,
            _mean_at(sx, o+1, n//2)-level, trend, x[o]-x[o-1]]
    keep = persistence*(1-season)
    prior = [keep*persistence, keep*(1-persistence),
             .5*(1-persistence)*(1-season), .35*keep, 0.]
    for j, (p, strength, profile) in enumerate(cycles):
        phase = o - (-d % p)
        cols.extend([profile[phase]-level, x[phase]-profile[phase],
                     profile[o]-level])
        prior.extend([strength if j == 0 else 0., 0., 0.])
    X = np.array(cols)
    base = level + np.asarray(prior) @ X
    A = X[:, :train].reshape(len(cols), rows, count).swapaxes(0, 1)
    baseline = base[:train].reshape(rows, count)
    y = x[t]
    coef = _fit(A, y-baseline, np.exp((t-n)/n), effective)
    fitted = baseline + (coef[:, None, :] @ A)[:, 0, :]
    pred = base[train:] + np.einsum('ij,ji->i', coef[band], X[:, train:])

    # Temper scale changes by using the square root of relative volatility.
    sd = np.concatenate(([0.], np.cumsum(dx)))
    ends = np.concatenate((origin+1, np.full((rows, 1), n)), axis=1)
    v = _mean_at(sd, ends, np.maximum(16, windows[:, None]))
    vol = np.sqrt(((v+_EPS)/(avg_change+_EPS)).clip(.25, 4))
    q = _calibrate(y, fitted, pred, vol[:, :-1], vol[:, -1], band, repeated, effective)
    q = q[:, :H] + alpha*(q[:, H:]-q[:, :H])
    inflation = 1 + min(.3, 5/count)
    inflation *= np.maximum(1, steps/limit)**(.25*persistence*(1-season))
    return q[4] + inflation*(q-q[4])


def predict(y, H, m, freq):
    """Return ordered predictive deciles with shape (9, H)."""
    y = np.asarray(y, dtype=float)
    pos = np.flatnonzero(np.isfinite(y))
    if not len(pos):
        return np.zeros((9, H))
    raw = y[pos]
    if raw.min() == raw.max():
        return np.full((9, H), raw[-1])
    gap = len(y)-1-pos[-1]
    pos -= pos[0]
    n = pos[-1]+1
    # Scale before subtracting. A single enormous value must not cause
    # the other observations to underflow when scaled to the unit range.
    mag = np.abs(raw)
    j = int(.98*(len(raw)-1))
    factor = np.partition(mag, j)[j]
    if not factor:
        nonzero = mag[mag > 0]
        i = len(nonzero)//2
        factor = np.partition(nonzero, i)[i]
    with np.errstate(over='ignore', under='ignore'):
        z = (raw/factor).clip(-8, 8)
    mid = len(z)//2
    med = np.partition(z, mid)[mid]
    dev = np.abs(z-med)
    tail = np.partition(dev, j)[j]
    if not tail:
        changes = dev[dev > 0]
        if not len(changes):
            return np.full((9, H), raw[-1])
        i = len(changes)//2
        tail = np.partition(changes, i)[i]
    z = z.clip(med-8*tail, med+8*tail)
    lower, upper = z.min(), z.max()
    pad = upper-lower
    bound = np.finfo(float).max/max(1., factor)
    low = max(0. if lower >= 0 else -bound, lower-pad)
    high = min(0. if upper <= 0 else bound, upper+pad)
    repeated = max(np.mean(z == 0), np.mean(z == med))
    if repeated <= 1/len(z):
        repeated = 0.
    scale = max(abs(med), np.abs(z).max()/16)
    curved = lower >= 0 or upper <= 0
    if curved:
        z = np.arcsinh(z/scale)
        low, high = np.arcsinh([low/scale, high/scale])
    center = np.arcsinh(med/scale) if curved else med
    width = np.max(np.abs(z-center))
    if width == 0:
        return np.full((9, H), raw[-1])
    z = (z-center)/width
    if len(pos) < 10:
        w = .5/np.sqrt(1+gap+np.arange(H))
        q = (1-w)*np.quantile(z, _TENTHS/10)[:, None] + w*z[-1]
    else:
        x = z if len(pos) == n else np.interp(np.arange(n), pos, z)
        q = _forecast(x, pos, H, gap, m, freq, repeated)
    q = (center + width*q).clip(low, high)
    if curved:
        q = np.sinh(q)*scale
    with np.errstate(over='ignore', under='ignore'):
        result = np.nan_to_num(q*factor, nan=raw[-1], copy=False)
    return np.maximum.accumulate(result, axis=0)
