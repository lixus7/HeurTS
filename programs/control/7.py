import numpy as np


def _calendar(freq, m):
    f = str(freq).upper().split('-')[0].strip()
    u = f.lstrip('0123456789')
    step = max(1, int(f[:len(f)-len(u)] or 1))
    mult = {'S': 3600, 'SEC': 3600, 'T': 60, 'MIN': 60, 'H': 1}.get(u)
    if mult:
        periods = (mult, 24*mult, 168*mult)
    else:
        periods = {'D': (7, 365), 'B': (5, 261), 'W': (52,),
                   'M': (12,), 'ME': (12,), 'MS': (12,),
                   'Q': (4,), 'QE': (4,), 'QS': (4,)}.get(u, ())
    return {int(m)} | {p//step for p in periods if p % step == 0}


def _cycles(x, m, freq):
    # Mean squared lag differences, with the two ends accounted for.
    n = len(x)
    k = 2*n//3
    y = x - x.mean()
    s = np.r_[0., (y*y).cumsum()]
    size = 1 << (2*n-1).bit_length()
    z = np.fft.rfft(y, size)
    ac = np.fft.irfft(z.real**2 + z.imag**2, size)[1:k+1]
    lag = np.arange(1, k+1)
    d = np.maximum((s[n]-s[lag]+s[n-lag]-2*ac)/(n-lag), 0.)
    floor = max(1.e-28, 1.e-12*d.mean())
    d = np.r_[0., d]
    total = d.cumsum()
    ref = (total[lag-1]-total[np.maximum(0, lag//2-1)])/(lag-lag//2)
    strength = np.r_[0., np.clip(1 - (d[1:]+floor)/(ref+floor), 0., 1.)]
    strength[1] = 0.
    named = {p for p in _calendar(freq, m) if 2 <= p <= k}
    merit = strength/(1 + np.arange(k+1)*2/n)
    extra = int(merit[:n//5+1].argmax())
    if merit[extra] > max(.3, 3/np.sqrt(n)) and all(
            extra % p or merit[p] < .8*merit[extra] for p in named):
        named.add(extra)
    periods = sorted(named, key=lambda p: merit[p], reverse=True)[:3]
    p = periods[0] if periods else 1
    # A partial match needs more repetitions than a nearly exact one.
    s = strength[p]
    return periods, s/(1+2*p*(1-s)/n), d + floor


def _mean(c, t, w):
    end = t + 1
    start = np.maximum(0, end - w)
    return (c[end] - c[start]) / (end - start)


def _profile(x, p):
    # Trailing mean over at most twelve observations of each phase.
    n = len(x)
    z = np.zeros(((n+p-1)//p, p))
    z.ravel()[:n] = x
    z = z.cumsum(axis=0)
    z[12:] -= z[:-12]
    return (z / np.minimum(12, np.arange(1, len(z)+1))[:, None]).ravel()[:n]


def _features(x, o, h, periods, strength, d, positive):
    n = len(x)
    c = np.r_[0., x.cumsum()]
    last = x[o]
    level = last.copy()
    prev = last
    f = [last-x[np.maximum(0, o-1)], last-x[np.maximum(0, o-2)]]
    # At each scale smooth more if the one-step variation is already
    # as large as the average variation over this scale.
    w = 4
    while True:
        a = _mean(c, o, w)
        change = a - prev
        f.append(change)
        level += min(1., d[1]/d[1:min(w+1, n//4+1)].mean()) * change
        prev = a
        if w >= n:
            break
        w *= 4

    p = periods[0] if periods and strength > .25 else 1
    w = max(2, p*max(1, round(min(n/6, max(96, p))/p)))
    t = np.arange(n)
    a = _mean(c, t, w)
    slope = a - a[np.maximum(0, t-w)]
    v, u = slope[o], slope[np.maximum(0, o-w)]
    consistent = np.maximum(0, np.minimum(v, u)) + np.minimum(0, np.maximum(v, u))
    trend = consistent * (-2*np.expm1(-h/(2*w)) + strength*(p-1)/(2*w))
    f.append(trend)
    base = level + trend

    for i, p in enumerate(periods):
        # Last matching phase at or before each origin, for any lead.
        j = o - ((-h) % p)
        valid = o >= p-1
        phase = _profile(x, p)
        pc = np.r_[0., phase.cumsum()]
        center = _mean(pc, o, p)
        recent = _mean(c, o, p)
        effect = (phase[j] - center)*valid
        raw = (x[j] - recent)*valid
        f.extend([effect, raw-effect, (recent-last)*valid,
                  (phase[o]-center)*valid])
        if p >= 8:
            r = max(1, p//32)
            end = j+r - (j+r > o)*p
            smooth = _mean(pc, np.maximum(end, 0), 2*r+1)
            f.append((smooth-phase[j])*(end >= 2*r)*valid)
            f.append((_mean(pc, o, 2*r+1)-center)*valid)
        if positive:
            ratio = (recent-center)/(np.abs(center) + .1*np.mean(x) + 1.e-15)
            f.append(effect*np.clip(ratio, -.8, 2.))
        if i == 0:
            base += strength*valid*(recent + .75*effect + .25*raw - level)
    return base, np.array(f).T.copy()


def _fit(X, y, lead, n, memory):
    # Solve all lead bands at once. Penalize departures from the prior,
    # allowing for overlap in the information carried by nearby targets.
    _, count, dim = X.shape
    overlap = np.minimum(lead, memory) / n
    xt = X.transpose(0, 2, 1)
    yy = y[..., None]
    xx = xt @ X
    penalty = (xx.diagonal(axis1=1, axis2=2)*(.5*overlap[:, None]) +
               np.sum(y*y, axis=1, keepdims=True)*(4/count + overlap[:, None])
               + 1.e-24*count)
    idx = np.arange(dim)
    diag = xx[:, idx, idx]
    complexity = (diag/(diag+penalty)).sum(axis=1)
    xx[:, idx, idx] += penalty
    b = np.linalg.solve(xx, xt @ yy)
    err = y - (X @ b)[..., 0]
    scale = .5*np.abs(err).mean(axis=1, keepdims=True) + 1.e-14
    weights = scale/np.hypot(err, scale)
    weights = .15 + .85*weights/weights.mean(axis=1, keepdims=True)
    weights *= np.linspace(.5, 1.5, count)
    wx = xt * weights[:, None, :]
    xx = wx @ X
    xx[:, idx, idx] += penalty
    b = np.linalg.solve(xx, wx @ yy)
    # Shrink weak corrections whose energy could be explained by fitting
    # noise with this many coefficients.
    change = (X @ b)[..., 0]
    energy = np.sum(change*change, axis=1)
    noise = np.mean((y-change)**2, axis=1)
    shrink = energy/(energy + complexity*noise + 1.e-24)
    return b * shrink[:, None, None]


_Q = np.arange(1, 10)*.1


def _quant(a):
    # Linear interpolation of the order statistics, along the last axis.
    pos = _Q * (a.shape[-1]-1)
    i = pos.astype(int)
    b = np.sort(a, axis=-1)
    return b[..., i] + (pos-i)*(b[..., np.minimum(i+1, a.shape[-1]-1)]-b[..., i])


def _calibrate(y, pred, test, lead, n, atom, band):
    # Residual quantiles pooled over a lead band, then conditioned on
    # forecast level. 'band' indexes only the two neighbors of each lead.
    e = y-pred
    k = y.shape[1]
    q = _quant(e)
    if k >= 40:
        q = .75*q + .25*_quant(e[:, -k//4:])
    med = q[:, 4:5]
    q = (q-med)*(1+min(.2, 5/k)) + med*(n/(n+2*lead[:, None]))
    out = test[:, None] + q[band]
    groups = min(8, k//40)
    if groups >= 2 or atom:
        noise = np.abs(e).mean(axis=1)
        width = pred.std(axis=1)
        trust = width/(width + .25*noise + 1.e-14)
        if groups >= 2:
            size = k//groups
            idx = np.argsort(pred, axis=1)[:, np.linspace(0, k-1, groups*size, dtype=int)]
            idx = idx.reshape(len(y), groups, size)
            rows = np.arange(len(y))[:, None, None]
            centers = pred[rows, idx].mean(axis=2)
            local = _quant((y if atom else e)[rows, idx])
            r = (test[:, None] > centers[band]).sum(axis=1).clip(1, groups-1)
            left = centers[band, r-1]
            frac = np.clip((test-left)/(centers[band, r]-left+1.e-15), 0., 1.)
            low = local[band, r-1]
            cond = low + (local[band, r]-low)*frac[:, None]
        if atom:
            # Keep point mass at zero, but retain the model for clearly
            # predictable nonzero levels or accurate seasonal repetition.
            direct = _quant(y)[band]
            if groups >= 2:
                direct += trust[band, None]*(cond-direct)
            mix = noise[band]/(noise[band]+.25*np.abs(test)+1.e-14)
            out += mix[:, None]*(direct-out)
        else:
            out += (.65*trust[band, None])*(cond-q[band])
    return out


def _forecast(x, H, m, freq, observed, positive, atom, gap):
    n = len(x)
    periods, strength, d = _cycles(x, m, freq)
    if strength > 0 and not observed.all():
        missing = np.flatnonzero(~observed)
        near = missing[:, None] + np.array([-periods[0], periods[0]])
        valid = (near >= 0) & (near < n)
        near = near.clip(0, n-1)
        valid &= observed[near]
        adjust = (x[near] - x[missing, None])*valid
        x[missing] += strength*adjust.sum(axis=1)/valid.sum(axis=1).clip(1)
    memory = max(1., d[1:n//4+1].mean()/d[1])
    future = np.arange(1, H+1) + gap
    bounds = []
    lo, limit = 1, n//3
    while lo <= limit:
        hi = min(limit, round(2.5*lo)-1)
        bounds.append((lo, hi))
        if (lo+hi)/2 >= future[-1]:
            break
        lo = hi+1
    lo, hi = np.array(bounds).T
    mid = (lo+hi)*.5
    # Stratify on observed targets, not on imputed data. Two irrational
    # rotations stagger the lead and the target within each stratum.
    times = np.flatnonzero(observed)
    start = np.searchsorted(times, hi + max(n//10, 1))
    count = min(384, len(times)-start[0])
    i = np.arange(count)
    steps = lo[:, None] + ((i*.61803398875 % 1)*(hi-lo+1)[:, None]).astype(int)
    frac = (i + (i*.41421356237 % 1))/count
    t = times[start[:, None] + (frac*(len(times)-start)[:, None]).astype(int)]
    o = np.concatenate(((t-steps).ravel(), np.full(H, n-1)))
    h = np.concatenate((steps.ravel(), future))
    base, design = _features(x, o, h, periods, strength, d, positive)
    X = design[:-H].reshape(len(mid), count, -1)
    prior = base[:-H].reshape(t.shape)
    y = x[t]
    coef = _fit(X, y-prior, mid, n, memory)
    fitted = prior + (X @ coef)[..., 0]
    pos = np.interp(np.log(future), np.log(mid), np.arange(len(mid)))
    left = pos.astype(int)
    band = np.concatenate((left, np.minimum(left+1, len(mid)-1)))
    test = base[-H:] + (coef[:, :, 0] @ design[-H:].T)
    test = test[band, np.tile(np.arange(H), 2)]
    q = _calibrate(y, fitted, test, mid, n, atom, band)
    result = q[:H] + (pos-left)[:, None]*(q[H:]-q[:H])
    if not atom:
        growth = 1.-1./memory
        inc = np.clip(future/mid[-1], 1., 4.) ** (.5*growth)
        result += (inc-1)[:, None]*(result-result[:, 4:5])
    return result.T


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float).ravel()[-8192:]
    good = np.isfinite(y)
    indices = np.flatnonzero(good)
    vals = y[good]
    if not len(vals):
        return np.zeros((9, H))
    if np.all(vals == vals[-1]) or H == 0:
        return np.full((9, H), vals[-1])
    positive = vals.min() >= 0
    negative = vals.max() <= 0
    atom = (positive or negative) and np.mean(vals == 0) >= .25
    counts = positive and np.all(vals == np.rint(vals))
    # Bound isolated spikes before rescaling, even near floating point limits.
    k = max(1, len(vals)//100)
    if len(vals) >= 4:
        a, b = np.partition(vals, [k, len(vals)-1-k])[[k, len(vals)-1-k]]
        if a == b and np.count_nonzero(vals != a) == 1:
            return np.full((9, H), a)
        if b > a:
            margin = 4*(b-a)
            vals = np.clip(vals, a-margin, b+margin)
    scale = np.abs(vals).max()
    first, last = indices[0], indices[-1]
    gap = len(y)-last-1
    x = np.interp(np.arange(first, last+1), indices, vals/scale)
    lo, hi = x.min(), x.max()
    span = hi-lo
    if span == 0:
        return np.full((9, H), vals[-1])
    if len(x) < 5:
        steps = np.r_[0., np.diff(x), 0.]
        q = x[-1]+_quant(steps)[:, None]*np.sqrt(np.arange(1, H+1)+gap)
    elif span < .25:
        # Preserve small variations around a large offset.
        q = lo + span*_forecast((x-lo)/span, H, m, freq, good[first:last+1],
                                False, False, gap)
    else:
        q = _forecast(x, H, m, freq, good[first:last+1], positive, atom, gap)
    lower = max(0., lo-span) if positive else lo-span
    upper = min(0., hi+span) if negative else hi+span
    q = np.clip(q, lower, upper)
    q = np.nan_to_num(q*scale, nan=vals[-1])
    if counts:
        q = np.rint(q)
    return np.maximum.accumulate(q, axis=0)
