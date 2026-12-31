import numpy as np

Q = np.arange(1, 10) / 10
MAX_SAMPLES = 384
KNOTS = 5**np.arange(6)


def prefix_sum(z):
    s = np.empty(len(z)+1)
    s[0] = 0.
    np.cumsum(z, out=s[1:])
    return s


def cycles(x, m, freq):
    # Compare each lag's mean squared increment to its neighbours.
    n = x.size
    size = 1 << (2*n-1).bit_length()
    z = x - x.mean()
    f = np.fft.rfft(z, size)
    cross = np.fft.irfft(f.real**2 + f.imag**2, size)[:n]
    ss = prefix_sum(z*z)
    d = np.maximum(0., ss[:0:-1]+ss[n]-ss[:-1]-2*cross) / np.arange(n, 0, -1)
    lag = np.arange(2, 2*n//3 + 1)
    lo, hi = lag-lag//2, np.minimum(n, lag+lag//2+1)
    s = prefix_sum(d)
    ref = (s[hi]-s[lo]-d[lag])/(hi-lo-1)
    strength = np.zeros(n)
    strength[lag] = 1 - d[lag]/np.maximum(ref, 1e-12)

    unit = str(freq).upper().split('-')[0]
    suffix = unit.lstrip('0123456789')
    step = max(1, int(unit[:len(unit)-len(suffix)] or 1))
    minute = {'S': 1/60, 'T': 1, 'MIN': 1, 'H': 60, 'D': 1440}.get(suffix)
    if minute:
        spans = [60, 1440, 10080]
        if minute*step >= 1440:
            spans.append(365*1440)
        options = [round(a/(minute*step)) for a in spans]
    else:
        year = {'W': 52, 'M': 12, 'MS': 12, 'ME': 12, 'Q': 4, 'QS': 4}
        options = [round(year.get(suffix, 1)/step)]
    candidates = {int(m), *options}
    if n >= 12:
        r = strength[:n//3+1]
        best = np.argmax(r)
        if r[best] > .5:
            # Among comparable peaks prefer the fundamental to its multiples.
            peaks = (r >= r[best] - .03)
            peaks[1:] &= r[1:] > r[:-1]
            peaks[:-1] &= r[:-1] >= r[1:]
            candidates.add(int(np.argmax(peaks)))
    keep = [(p, strength[p]) for p in sorted(candidates)
            if 2 <= p <= 2*n//3 and strength[p] > .05]
    keep.sort(key=lambda a: a[1], reverse=True)
    return keep[:3], d


def design(x, periods, o, h):
    # o is the last visible observation, h the requested lead.
    n = len(x)
    prefix = prefix_sum(x)

    def avg(i, w):
        end = i+1
        length = np.minimum(end, w)
        return (prefix[end]-prefix[end-length])/length

    p = periods[0][0] if periods and periods[0][1] >= .25 else 1
    b = np.minimum(h, max(1, n//4))
    span = np.maximum(4, np.minimum(4*b, n//3))
    span = p * np.maximum(1, (span+p//2)//p)
    base = avg(o, span)
    last = x[o]
    features = [last-base, avg(o, 4)-base, avg(o, b)-base,
                avg(o, 16*b)-base, last-x[np.maximum(0, o-1)],
                avg(o, 2*b)-avg(o, 4*b)]
    for p, _ in periods:
        # A prefix sum along each phase of this seasonal clock.
        table = np.zeros(((n-1)//p+2, p))
        table[1:].flat[:n] = x
        sums = table.cumsum(0).ravel()
        gap = ((h-1)//p+1)*p
        j = o+h-gap
        full = (o+1)//p
        features.append(np.where(j >= 0, x[j]-base, 0.))
        for k in (np.minimum(4, full), full):
            phase = (sums[j+p]-sums[j+p-k*p])/np.maximum(1, k)
            mean = avg(o, np.maximum(1, k*p))
            features.append(np.where(k > 0, phase-mean, 0.))
        past = np.maximum(0, o-gap)
        features.append(np.where(o >= gap, last-x[past], 0.))
        w = np.minimum(p, np.maximum(4, b))
        features.append(np.where(o >= gap, avg(o, w)-avg(past, w), 0.))
        if p >= 24:
            radius = p//24
            right = np.maximum(0, np.minimum(o, j+radius))
            features.append(np.where(j >= 0, avg(right, right-j+radius+1)-base, 0.))
    return base, np.column_stack(features)


def calibrate(y, fit, w, pred, sparse, inflation):
    # Kernel-weighted empirical quantiles at a grid of fitted levels.
    mu = fit.mean(axis=1, keepdims=True)
    scale = fit.std(axis=1, keepdims=True)
    count = y.shape[1]
    radius = 3 if count >= 80 or sparse else 0
    levels = np.arange(-radius, radius+1)
    unit = np.maximum(scale, 1e-6)
    u = (fit-mu)/unit
    weights = w[:, None, :]
    if radius:
        bandwidth = .6*max(1., (80/count)**.25)
        weights = weights / (1+((u[:, None, :]-levels[:, None])/bandwidth)**2)**2
    vals = y if sparse else y-fit
    order = vals.argsort(axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    weights = np.take_along_axis(weights, order[:, None, :], axis=2)
    cdf = weights.cumsum(axis=2)
    cdf = (cdf-.5*weights)/cdf[:, :, -1:]
    q = np.array([[np.interp(Q, row, v) for row in block]
                  for block, v in zip(cdf, vals)])
    if not sparse:
        q += (inflation-1)[:, None, None]*(q-q[:, :, 4:5])
    pos = np.clip((pred-mu)/unit, -radius, radius)+radius
    return q, pos


def forecast(x, H, m, freq, gap, valid, sparse):
    n = x.size
    lead = gap+np.arange(1, H+1)
    # Remove only coherent slow drift. Dampen its continuation.
    k = max(1, n//4)
    delta = x[-k:].mean()-x[:k].mean()
    slope = delta/(n-k)
    time = np.arange(n)-(n-1)/2
    if sparse:
        slope = 0.
    else:
        path = prefix_sum(x-time*slope)
        smooth = (path[k:]-path[:-k])/k
        slope *= delta**2/(delta**2+16*smooth.var()+1e-12)
    x = x - slope*time
    drift = slope*((n-1)/2 - n/2*np.expm1(-2*lead/n))
    periods, d = cycles(x, m, freq)

    # Pool nearby leads. Stratify both target time and lead within a band.
    limit = min(lead[-1], max(1, n//5))
    knots = np.minimum(KNOTS[:KNOTS.searchsorted(limit)+1], limit)
    start = max(n//8, limit+limit//2,
                max((p for p, r in periods if p <= n//3), default=0))
    pool = np.flatnonzero(valid[start:])+start
    count = min(MAX_SAMPLES, len(pool))
    bands = len(knots)
    u = np.arange(bands*count).reshape(bands, count)
    # Two irrational rotations avoid sampling the same seasonal phase.
    jitter = np.modf(u*(np.sqrt(2)-1))[0]
    t = pool[((np.arange(count)+jitter)*(len(pool)/count)).astype(int)]
    frac = np.modf(u*((np.sqrt(5)-1)/2))[0]
    steps = np.maximum(1, np.rint(knots[:, None]*(.5+frac)).astype(int))
    if not valid.all():
        prev = np.maximum.accumulate(np.arange(n)*valid)
        steps = t-prev[t-steps]
    origins = np.concatenate(((t-steps).ravel(), np.full(H, n-1)))
    base, X = design(x, periods, origins, np.concatenate((steps.ravel(), lead)))
    A = X[:-H].reshape(bands, count, -1)
    y = x[t]
    # Shrink towards persistence and a phase mean. Under independent
    # cycle noise, averaging k cycles divides the noise variance by k.
    prior = np.zeros((bands, A.shape[2]))
    r = periods[0][1] if periods else 0.
    persist = np.clip(1-d[1]/(d[np.minimum(n-1, 4*knots)]+1e-12), 0., 1.)
    prior[:, 0] = (1-r)*persist
    if periods:
        repeats = min(4, n//periods[0][0])
        prior[:, 7] = r/(r+(1-r)/repeats)
    e = y-base[:-H].reshape(t.shape)-(A @ prior[..., None])[..., 0]
    weight = np.exp(2*(t-n)/n)
    weight /= weight.sum(axis=1, keepdims=True)
    power = np.einsum('ij,ijk,ijk->ik', weight, A, A)
    noise = (weight*e*e).sum(axis=1, keepdims=True)
    reg = 4/count + knots/n
    penalty = reg[:, None]*(power + noise) + 1e-12
    w = weight
    # Sparse series use the fit only to group observations by expected level.
    # Otherwise two reweightings approximate absolute-error regression.
    for iteration in range(1 if sparse else 3):
        if iteration:
            floor = .25*np.median(np.abs(resid), axis=1, keepdims=True) + 1e-7
            w = weight/np.sqrt(resid**2+floor**2)
            w /= w.sum(axis=1, keepdims=True)
        B = A.transpose(0, 2, 1)*w[:, None, :]
        M = B @ A
        M.reshape(bands, -1)[:, ::M.shape[1]+1] += penalty
        adjust = np.linalg.solve(M, B @ e[..., None])
        resid = e-(A @ adjust)[..., 0]
    pred = base[-H:] + (prior+adjust[..., 0]) @ X[-H:].T
    # Recent absolute errors give a shrunk correction for changing volatility.
    inflation = 1+reg/(1+reg)
    if not sparse and count >= 80:
        recent = np.exp((t-n)/np.maximum(n/16, 2*knots[:, None]))
        err = np.abs(resid)
        local = (recent*err).sum(axis=1)/recent.sum(axis=1)
        global_err = (weight*err).sum(axis=1)
        inflation *= np.sqrt(np.clip((local+1e-6)/(global_err+1e-6), .5, 2))
    q, pos = calibrate(y, y-resid, weight, pred, sparse, inflation)
    loc = np.interp(np.log(lead), np.log(knots), np.arange(bands))
    idx = loc.astype(int)
    col = np.arange(H)

    def interpolate(i):
        z = pos[i, col]
        j = z.astype(int)
        a = q[i, j]
        b = q[i, np.minimum(j+1, q.shape[1]-1)]
        result = a+(z-j)[:, None]*(b-a)
        return result if sparse else result+pred[i, col, None]

    left = interpolate(idx)
    right = interpolate(np.minimum(idx+1, bands-1))
    out = (left + (loc-idx)[:, None]*(right-left)).T
    if not sparse:
        extension = np.maximum(1, np.minimum(n, lead)/limit)
        out = out[4] + (out-out[4])*extension**.25
    return out + drift


def predict(y, H, m, freq):
    """Forecast deciles 0.1 to 0.9, one row per probability."""
    raw = np.asarray(y, dtype=float).ravel()[-8192:]
    ix = np.flatnonzero(np.isfinite(raw))
    if not ix.size:
        return np.zeros((9, H))
    obs = raw[ix]
    if obs.min() == obs.max() or H == 0:
        return np.full((9, H), obs[0])
    gap = len(raw)-1-ix[-1]
    ix = ix-ix[0]
    n = ix[-1].item()+1
    valid = np.zeros(n, bool)
    valid[ix] = True
    with np.errstate(all='ignore'):
        mag = np.sort(np.abs(obs))
        unit = mag[-1-max(1, len(obs)//64)] or mag[-1]
        z = np.clip(obs/unit, -4., 4.)
        sparse = np.mean(obs == 0) >= .25
        positive, negative = obs.min() >= 0, obs.max() <= 0
        scale = max(.125, np.median(np.abs(z))) if positive or negative else 1.
        z = np.arcsinh(z/scale)
        mid = z.mean()
        spread = z.std()
        if spread == 0:
            return np.full((9, H), obs[-1])
        x = (z-mid)/spread
        if len(obs) < 6:
            # Too few innovations for a regression. Fade the last observation.
            carry = 1/(1+gap+np.arange(1, H+1))
            q = carry*x[-1] + (1-carry)*np.quantile(x, Q)[:, None]
        else:
            if n != len(ix):
                x = np.interp(np.arange(n), ix, x)
            q = forecast(x, H, m, freq, gap, valid, sparse)
        q = np.sinh(np.clip(mid+spread*q, z.min()-1, z.max()+1))*scale*unit
        if positive:
            q = np.maximum(q, 0.)
        if negative:
            q = np.minimum(q, 0.)
        if np.all(obs == np.rint(obs)):
            q = np.rint(q)
        return np.maximum.accumulate(np.nan_to_num(q), axis=0)
