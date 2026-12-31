import numpy as np

_Q = np.arange(1, 10) / 10


def _prefix(x):
    c = np.empty(x.size+1)
    c[0] = 0.
    np.cumsum(x, out=c[1:])
    return c


def _fill(x, valid):
    if valid.all():
        return x
    return np.interp(np.arange(x.size), np.flatnonzero(valid), x[valid])


def _season(x, valid, p, memory, radius):
    """Estimate a repeating component after taking out a local straight line."""
    # Four decay lengths contain over 98% of the exponential mass.
    x = x[-4*memory*p:]
    valid = valid[-x.size:]
    n = x.size
    t = np.arange(-n, 0)
    phase = t % p
    c = _prefix(x)
    level = (c[p:] - c[:-p]) / p
    # Continue the slope of the cycle averages at the two boundaries.
    k = min(p, n - p)
    u = np.arange(n) - (p-1)/2
    base = np.interp(u, np.arange(level.size), level)
    base += (np.minimum(u, 0)*(level[k]-level[0])
             + np.maximum(u - n + p, 0)*(level[-1]-level[-1-k])) / k
    z = x - base
    w = valid * np.exp(t / (memory*p))
    z -= w @ z / w.sum()

    def fold(weights):
        mass = np.bincount(phase, weights)
        total = np.bincount(phase, weights*z)
        good = mass > 0
        if good.all():
            return total/mass, mass
        means = total[good] / mass[good]
        return np.interp(np.arange(p), np.flatnonzero(good), means, period=p), mass

    profile, mass = fold(w)
    power = w @ (z*z)
    if power <= 0:
        return None, 0.
    # Fraction explained by phase means, corrected for fitting noise.
    share = (mass @ (profile*profile)) / power
    null = np.sum(w*w / np.maximum(mass[phase], 1e-30)) / w.sum()
    floor = null * (1 + (1-null)/2)
    if share <= floor or null >= .95:
        return None, 0.
    gain = min(1., (share-floor)/(share*(1-floor)))

    # Limit the leverage of isolated events within each phase.
    dev = abs(z-profile[phase])
    cap = 3*(w @ dev)/w.sum()
    if cap > 0:
        profile, _ = fold(w * np.minimum(1., cap/np.maximum(dev, 1e-30)))
    if radius:
        c = _prefix(np.concatenate((profile[-radius:], profile, profile[:radius])))
        width = 2*radius+1
        smooth = (c[width:]-c[:-width])/width
        profile = smooth + share*(profile-smooth)
    return gain*(profile-profile.mean()), gain


def _dynamics(x, valid, leads, zero):
    """Transport historical pairs to the current level and recent slopes."""
    n = x.size
    # Causal averages on a geometric grid. Differences preserve translation.
    cols = [x]
    s = 2
    c = _prefix(x)
    while s*6 <= n:
        d = np.empty(n)
        d[s-1:] = x[s-1:] - (c[s:]-c[:-s])/s
        d[:s-1] = d[s-1]
        cols.append(d)
        s *= 4
    features = np.array(cols)
    centered = x - x.mean()
    energy = centered @ centered
    var = energy/n
    persistence = max(0., (centered[1:] @ centered[:-1])/(energy+1e-30))
    last = min(int(leads[-1]), max(1, n//4))
    lags = list(range(1, min(4, last)))
    lags.extend(2**j for j in range(2, (last-1).bit_length()))
    lags = np.array(lags+[last])
    h = lags[:, None]
    # Stratify by age, retaining finer resolution at the recent end.
    size = min(n-last, 512)
    tail = np.minimum(n-h, np.maximum(512, 24*h)) - size
    u = np.arange(size)/size
    age = np.arange(size) + (tail*u**2).astype(int)
    step = 1 + 2*tail*u/size
    end = -1-age
    start = end-h
    a = features.T[start].transpose(0, 2, 1)
    z = x[end]
    joint = valid[start] & valid[end]
    weight = np.exp(-age/np.maximum(128, 6*h))*np.where(joint, 1., .05)
    weight *= step
    weight /= weight.sum(axis=1, keepdims=True)
    mu = a @ weight[..., None]
    mz = (z*weight).sum(axis=1, keepdims=True)
    f = a - mu
    cov = (f*weight[:, None, :]) @ f.transpose(0, 2, 1)
    rhs = f @ (weight*(z-mz))[..., None]
    diag = np.arange(len(cols))
    # Slow features supply fewer independent observations.
    scales = 4.**np.arange(len(cols))
    strength = np.maximum(4*h, scales)*np.sum(weight**2/step, axis=1, keepdims=True)
    penalty = strength * (cov[:, diag, diag]+var/32)
    penalty += 1e-12*var + 1e-30
    cov[:, diag, diag] += penalty
    motion = (weight*(z-a[:, 0])**2).sum(axis=1)
    prior = np.maximum(0., 1-motion/(2*var+1e-30))
    rhs[:, 0, 0] += penalty[:, 0]*np.minimum(persistence, prior)
    b = np.linalg.solve(cov, rhs).transpose(0, 2, 1)
    b[:, 0, 0] = np.clip(b[:, 0, 0], -.5, 1.)
    delta = features[:, -1:] - a
    values = z + (b @ delta)[:, 0]
    # Estimate conditional quantiles with more weight on recent pairs.
    weight *= np.exp(-age/np.maximum(48, 4*h))
    weight /= 1 + delta[:, 0]**2/(2*var+1e-30)
    order = values.argsort(axis=1)
    w = np.take_along_axis(weight, order, axis=1)
    v = np.take_along_axis(values, order, axis=1)
    centers = np.cumsum(w, axis=1)-.5*w
    probs = w.sum(axis=1, keepdims=True)*_Q
    rows = np.array([np.interp(p, c, r) for p, c, r in zip(probs, centers, v)])
    drift = np.maximum(0., b[:, 0, :1]) * (mz-mu[:, 0])/h
    rows -= drift*h*h/(n+h)
    result = np.array([np.interp(leads, lags, r) for r in rows.T])
    if leads[-1] > last:
        # Beyond the reliable pair range, damp drift and diffuse persistent levels.
        extra = np.clip(leads-last, 0, n)
        extension = extra/(1+extra/last)
        result += drift[-1] * extension * (n/(n+last))**2
        result += (rows[-1]-rows[-1, 4])[:, None] * (
            np.sqrt(1+persistence*extra/last)-1)
    mass = None
    if zero is not None:
        # Discrete mass must stay at zero even when analogs are shifted.
        w = weight * valid[end] * np.where(zero[start] == zero[-1], 1., .25)
        rate = (w*zero[end]).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-30)
        mass = np.interp(leads, lags, rate)
    return result, mass


def _forecast(x, valid, leads, m, freq, zero, lower):
    n = x.size
    x = _fill(x, valid)
    cycles = []
    if freq in ('D', '1D'):
        cycles = [(7, 8, 0), (365, 4, 7)]
    elif freq.split('-')[0] in ('W', '1W'):
        cycles = [(52, 4, 1)]
    elif m > 1:
        if freq.endswith(('H', 'T', 'MIN')):
            cycles = [(m, 14, m//96), (7*m, 4, m//96)]
        else:
            cycles = [(m, 4, m//96)]
    season = np.zeros(leads.size)
    active = []
    for p, memory, radius in cycles:
        if p <= 1 or n < p*1.5:
            continue
        profile, gain = _season(x, valid, p, memory, radius)
        if profile is not None:
            x = _fill(x-profile[np.arange(-n, 0) % p], valid)
            season += profile[(leads-1) % p]
            active.append((p, memory, gain))

    q, mass = _dynamics(x, valid, leads, zero)
    # Adapt residual spread and asymmetry to the phase of recurring activity.
    for p, memory, gain in active:
        k = min(n//p, 2*memory)
        if k < 4:
            continue
        block = x[-k*p:].reshape(k, p)
        mask = valid[-k*p:].reshape(k, p)
        count = mask.sum(0)
        idx = (leads-1) % p
        if mass is not None:
            hits = zero[-k*p:].reshape(k, p).sum(0)
            mass += gain*(hits[idx]-mass*count[idx])/(count[idx]+4)
        # Interpolate only over observed values, including the two central
        # order statistics when a phase has an even number of observations.
        ordered = np.sort(np.where(mask, block, np.inf), axis=0)
        ordered[0, count == 0] = 0.
        pos = _Q[:, None]*np.maximum(0, count-1)
        left = pos.astype(int)
        low = ordered[left, np.arange(p)]
        high = ordered[np.ceil(pos).astype(int), np.arange(p)]
        local = low+(pos-left)*(high-low)
        overall = np.quantile(block[mask], _Q)
        width = overall[-1]-overall[0]
        if width > 0:
            factor = gain*count/(count+8)
            adj = np.where(count >= 4, local-overall[:, None], 0.) * factor
            q += adj[:, idx]*np.minimum(1., (q[-1]-q[0])/width)
    q = np.sort(q + season, axis=0)
    if mass is not None:
        q[_Q[:, None] <= mass] = lower
    return q


def predict(y, H, m, freq):
    """Return deciles, in ascending order, for each of the next H samples."""
    y = np.asarray(y, dtype=float)[-8192:]
    observed = np.flatnonzero(np.isfinite(y))
    if not observed.size:
        return np.zeros((9, H))
    values = y[observed]
    if values.min() == values.max():
        return np.full((9, H), values[0])
    start, end = observed[0], observed[-1]+1
    leads = np.arange(1, H+1) + (len(y)-end)
    valid = np.isfinite(y[start:end])
    sign = -1 if values.max() <= 0 else 1
    values = values*sign
    positive = values.min() >= 0
    counts = positive and (values == np.rint(values)).all()
    # Scale before subtraction, including for numbers near the float limits.
    mag = abs(values[values != 0])
    i = int(.98*(len(mag)-1))
    scale = np.partition(mag, i)[i]
    with np.errstate(over='ignore', under='ignore'):
        v = np.clip(values/scale, -8., 8.)
        lo, mid, hi = np.quantile(v, [.01, .5, .99])
        if hi > lo:
            v = np.clip(v, lo-2*(hi-lo), hi+2*(hi-lo))
        root = positive and v.min() < v.max()/2
        if root:
            v = np.sqrt(v)
            mid = np.sqrt(mid)
        if values.size == 2:
            # A single transition cannot identify both a trend and a spread.
            q = np.repeat(np.quantile(v, _Q)[:, None], H, axis=1)
        else:
            x = np.zeros(len(valid))
            x[valid] = v-mid
            zero = valid & (x == -mid) if positive and v.min() == 0 else None
            q = _forecast(x, valid, leads, int(m), str(freq).upper(), zero, -mid) + mid
            span = np.ptp(v)
            q = np.clip(q, v.min()-span, v.max()+span)
        if positive:
            q = np.maximum(0., q)
        if root:
            q = q*q
        q *= scale
        if counts:
            q = np.rint(q)
        if sign < 0:
            q = -q[::-1]
        return np.nan_to_num(q)
