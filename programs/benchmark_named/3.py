import numpy as np


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper()
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1)
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24, 'D': 1}.get(unit, 0)
    clocks = [m]
    if day:
        clocks.extend(round(day * d / step) for d in (1, 7, 365.25))
        if day > 24:
            clocks.append(round(day / (24 * step)))
    elif unit:
        clocks.append(round({'W': 52, 'M': 12, 'Q': 4}.get(unit[0], 1) / step))

    # Look for recurring shapes after removing a slow local mean.
    peaks = []
    if n >= 32:
        i = np.arange(n)
        w = min(256, n // 8)
        a, b = np.maximum(i-w, 0), np.minimum(i+w+1, n)
        c = np.r_[0., x.cumsum()]
        z = x - (c[b] - c[a]) / (b-a)
        size = 1 << (2*n-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(z, size))**2, size)[:n//3+1]
        k = np.flatnonzero((ac[1:-1] >= ac[:-2]) & (ac[1:-1] > ac[2:])
                           & (ac[1:-1] > .12*ac[0])) + 1
        peaks = k[np.argsort(-ac[k])[:3]].tolist()

    def gap(p):
        d = x[p:] - x[:-p]
        return np.mean(abs(d - d.mean()))

    scores = []
    for p in set(clocks + peaks):
        if not 2 <= p <= 2*n//3:
            continue
        r = max(1, round(.27*p))
        ref = (gap(p-r) + gap(p+r)) / 2
        gain = (ref-gap(p))/(ref+1e-12)
        if gain > (.025 if p in clocks else .12):
            score = gain * (1-p/n)**.5 + .06*(p == m) + .04*(p in clocks)
            scores.append((score, p, gain))
    result = []
    for _, p, gain in sorted(scores, reverse=True):
        if all(abs(p-q) > .06*q for q, _ in result):
            result.append((p, min(1., 1.6*gain)))
    return result[:3]


def _features(x, t, h, cycles, leads):
    # Each column uses only observations at indices < t.
    cs = np.concatenate(([0.], x.cumsum()))
    end = cs[t]

    def avg(w):
        w = np.minimum(t, w)
        return (end - cs[t-w]) / w

    last = x[t-1]
    p, strength = cycles[0] if cycles else (1, 0.)
    width = p if strength > .2 else np.minimum(16, h+3)
    base = avg(width)
    r = np.minimum(np.maximum(1, t//2), np.maximum(width, np.minimum(64, h+3)))
    trend = 2*(avg(r) - avg(2*r)) * (.5 + np.minimum(h/r, 2.))
    slope = (avg(3) - avg(6)) * np.minimum(h, 5) * (2/3)
    cols = [last-base, avg(4)-base, avg(16)-base, avg(max(64, 4*p))-base,
            last-x[np.maximum(t-2, 0)], slope, trend]
    prior = [.6*(1-strength), .2*(1-strength), 0, 0, 0, 0, .2]

    for j, (p, s) in enumerate(cycles):
        # Profile over complete cycles ending at the origin. Remove the
        # same cycles' level so long-run drift does not change the shape.
        k = t - p + (h-1) % p
        back = p*np.clip(t//p, 1, 6)
        center = avg(back)
        recent = x[np.maximum(k, 0)] - avg(p)
        # Accumulate each seasonal phase once, then subtract two prefixes.
        a = np.zeros(p + len(x) + (-len(x)) % p)
        a[p:p+len(x)] = x
        a = a.reshape(-1, p).cumsum(axis=0).ravel()
        def phase(idx):
            return (a[idx+p]-a[idx+p-back])*(p/back) - center
        shape = np.where(k >= 0, phase(np.maximum(k, 0)), 0.)
        delta = np.where(k >= 0, recent-shape, 0.)
        cols.extend((shape, delta, phase(t-1)))
        prior.extend((s if j == 0 else 0., .25*s if j == 0 else 0., 0.))
        # A shift lasting several observations is stronger evidence of
        # a level change than a single large seasonal innovation.
        if j == 0:
            prev = np.maximum(4, t-p)
            shift = avg(4) - (cs[prev]-cs[prev-4])/4
            cols.append(np.where(t >= p+4, shift, 0.))
            prior.append(0.)
    prior = np.tile(prior, (len(leads), 1))
    prior[:, 0] += .2*(1-strength)/leads
    return base, np.array(cols), prior


def _fit(a, y, prior, penalty, sparse):
    # One small regression per horizon band, batched across bands.
    def dot(b):
        return (b[:, None, :] @ a)[:, 0]
    e = y - dot(prior)
    lam = (np.mean(a*a, axis=2) + .5*np.mean(e*e, axis=1, keepdims=True) + 1e-18)
    lam *= penalty[:, None]
    weight = None
    d = np.arange(a.shape[1])
    for iteration in range(1 if sparse else 3):
        aw = a if weight is None else a * weight[:, None]
        gram = aw @ a.swapaxes(1, 2)
        gram[:, d, d] += lam * a.shape[2]
        beta = prior + np.linalg.solve(gram, aw @ e[..., None])[..., 0]
        err = y - dot(beta)
        if iteration < 2 and not sparse:
            ae = abs(err)
            weight = 1 / (ae + .15*ae.mean(axis=1, keepdims=True) + 1e-12)
            weight /= weight.mean(axis=1, keepdims=True)
    return beta, err


def _quantiles(a):
    z = np.sort(a, axis=-1)
    k = np.arange(1, 10) * ((z.shape[-1]-1)/10.)
    i = k.astype(int)
    return z[..., i]*(1-(k-i)) + z[..., i+1]*(k-i)


def _calibrate(fit, err, pred, g, n, lead, vol, testvol, sparse):
    # g selects the two bracketing models per future step.
    confidence = n/(n + 3*lead)
    if sparse:
        # Calibrate values directly to retain the atom at zero. Subtract
        # only strongly predictable variation, e.g. a rare periodic peak.
        signal = fit.std(axis=1)
        keep = np.maximum(0., 1-2*abs(err).mean(axis=1)/(signal+1e-12))
        data = err + (1-keep[:, None])*fit
    else:
        floor = .2*vol.mean(axis=1) + 1e-12
        data = err/(vol + floor[:, None])**.4
    q = _quantiles(data)[g]
    groups, count = fit.shape
    bins = min(10, min(count, int(n.min()))//48)
    if bins > 1:
        size = count//bins
        ranks = np.linspace(0, count-1, bins*size, dtype=int)
        ix = fit.argsort(axis=1)[:, ranks].reshape(groups, bins, size)
        rows = np.arange(groups)[:, None, None]
        pos = fit[rows, ix].mean(axis=2)
        local = _quantiles(data[rows, ix])
        i = np.clip((pos[g] < pred[..., None]).sum(axis=-1), 1, bins-1)
        l, r = pos[g, i-1], pos[g, i]
        w = np.clip((pred-l)/(r-l+1e-12), 0, 1)[..., None]
        curve = local[g, i-1]*(1-w) + local[g, i]*w
        s = fit.std(axis=1)
        mix = s/(s+.25*err.std(axis=1)+1e-12)
        if sparse:
            mix = np.minimum(1., mix*2)
        else:
            mix *= confidence
        q += mix[g, None]*(curve-q)
    if sparse:
        return q + (keep[g]*pred)[..., None]
    spread = 1 + np.minimum(.2, 6/n)
    scale = (testvol + floor[g])**.4
    med = q[..., 4:5]
    return pred[..., None] + scale[..., None]*(
        confidence[g, None]*med + spread[g, None]*(q-med))


def _forecast(x, obs, future, cycles, sparse):
    n = len(x)
    # Stratify by target time and log horizon, favour recent targets.
    anchors = np.geomspace(1, future[-1], 1+int(np.ceil(np.log(future[-1])/np.log(3))))
    count = min(480, 2*len(obs))
    i = np.arange(count)
    u = ((i + .5)/count)**1.5
    center = np.minimum(anchors, max(1, n//3))
    steps = np.maximum(1, np.rint(center[:, None]*(.55+.9*((i*.618033989)%1)))).astype(int)
    warm = max(24, cycles[0][0] if cycles else 1)
    cut = steps + min(n//4, warm)-1
    start = cut if len(obs) == n else np.searchsorted(obs, cut)
    target = obs[-1 - (u*(len(obs)-start)).astype(int)]
    if len(obs) < n:
        # Stop on an observation: interpolation cannot reach past the origin.
        previous = obs[np.searchsorted(obs, target+1-steps)-1]
        steps = target-previous
    t = np.concatenate(((target+1-steps).ravel(), np.full(len(future), n)))
    h = np.concatenate((steps.ravel(), future))
    base, design, prior = _features(x, t, h, cycles, center)

    v = np.concatenate(([0., 0.], np.cumsum(abs(np.diff(x)))))
    w = np.minimum(t, np.maximum(warm, 2*h))
    vol = (v[t]-v[t-w])/w
    groups = len(center)
    num = target.size
    train = design[:, :num].reshape(-1, groups, count).transpose(1, 0, 2)
    nobs = len(obs)*(1-center/n)
    penalty = (5+.15*center)/np.minimum(nobs, count)
    beta, err = _fit(train, x[target]-base[:num].reshape(target.shape),
                     prior, penalty, sparse)
    pos = np.log(future) * ((groups-1)/max(1e-12, np.log(future[-1])))
    lo = np.minimum(pos.astype(int), groups-1)
    g = np.stack((lo, np.minimum(lo+1, groups-1)))
    pred = base[num:] + (beta @ design[:, num:])[g, np.arange(len(future))]
    q = _calibrate(x[target]-err, err, pred, g, nobs, center,
                   vol[:num].reshape(target.shape), vol[num:], sparse)
    return (q[0] + (pos-lo)[:, None]*(q[1]-q[0])).T


def predict(y, H, m, freq):
    """Return the nine deciles in increasing order, one column per horizon."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs):
        return np.zeros((9, H))
    val = y[obs]
    low, high = val.min(), val.max()
    if low == high or H == 0:
        return np.full((9, H), high)
    future = len(y)-obs[-1] + np.arange(H)
    obs = obs - obs[0]
    # Scale before taking any differences, even for subnormal inputs.
    # Even a short fit should not set its scale from one exceptional point.
    k = min(int(.98*len(val)), len(val)-2) if len(val) >= 5 else len(val)-1
    unit = np.partition(abs(val), k)[k] or max(abs(low), abs(high))
    with np.errstate(under='ignore', over='ignore'):
        z = np.clip(val / unit, -6., 6.)
        mid = np.median(z)
        radius = np.partition(abs(z-mid), k)[k]
        if radius > 0:
            z = np.clip(z, mid-6*radius, mid+6*radius)
        elif mid != 0 and np.any(z[-3:] == mid):
            return np.full((9, H), np.partition(val, len(val)//2)[len(val)//2])
        sparse = (low >= 0 or high <= 0) and np.mean(val == 0) >= .4
        scale = max(np.median(abs(z)), .5*np.mean(abs(z)))
        z = np.arcsinh(z/scale)
        origin = np.arcsinh(mid/scale)
        z -= origin
        span = np.ptp(z)
        if span == 0:
            return np.full((9, H), val[-1])
        z /= span
        n = obs[-1]+1
        x = z if len(obs) == n else np.interp(np.arange(n), obs, z)
        if len(obs) < 5:
            q = np.repeat(np.quantile(z, np.arange(1, 10)/10.)[:, None], H, axis=1)
        else:
            cycles = _periods(x, int(m), freq)
            q = _forecast(x, obs, future, cycles, sparse)
        extra = min(1., np.log(3)/span)
        q = np.clip(q, z.min()-extra, z.max()+extra)
        result = np.sinh(origin + span*q)*scale*unit
        result = np.clip(result, 0. if low >= 0 else -np.finfo(float).max,
                         0. if high <= 0 else np.finfo(float).max)
    return np.sort(result, axis=0)
