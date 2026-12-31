"""Direct, multi-horizon univariate quantile forecasts."""
import numpy as np

_Q = np.arange(1, 10) / 10


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).strip().upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    periods = [int(m)]
    # Calendar lags in units of the original sampling clock.
    if unit in ('S', 'SEC', 'T', 'MIN', 'H', 'HR'):
        dt = step * (1 if unit.startswith('S') else
                     3600 if unit.startswith('H') else 60)
        periods += [s//dt for s in (86400, 604800, 3600, 60) if s % dt == 0]
    else:
        base = {'D': [7, 365], 'B': [5, 260], 'W': [52],
                'M': [12], 'MS': [12], 'ME': [12], 'Q': [4], 'QS': [4]}
        periods += [round(p/step) for p in base.get(unit, [])]
    periods = list(dict.fromkeys(p for p in periods if 2 <= p <= 2*n//3))
    # Look for one additional clear local autocorrelation peak after detrending.
    if n >= 64 and len(periods) < 3:
        k = min(32, n//4)
        r = x[k:] - (np.cumsum(x[k:] - x[:-k]) + x[:k].sum())/k
        r -= r.mean()
        z = np.fft.rfft(r, 2 << (len(r)-1).bit_length())
        a = np.fft.irfft(z.real**2 + z.imag**2)[:n//4+1]
        peaks = np.flatnonzero((a[2:-1] > a[1:-2]) & (a[2:-1] >= a[3:])
                               & (a[2:-1] > .5*a[0])) + 2
        if peaks.size:
            p = int(peaks[a[peaks].argmax()])
            if all(p % q for q in periods):
                periods.append(p)
    return periods[:3]


def _pairs(valid, limit):
    # A rectangular batch for the direct fits. Zero-weight cells are padding.
    edges = [1, 2]
    while edges[-1] <= limit:
        edges.append(min(3*edges[-1], limit+1))
    lo = np.array(edges[:-1])[:, None]
    span = np.diff(edges)[:, None]
    at = np.flatnonzero(valid)
    size = len(at)*span
    count = np.minimum(size, 384)
    k = np.arange(count.max())
    rng = np.random.default_rng(0)
    i = ((k+rng.random((len(lo), len(k))))*(size/count)).astype(int)
    end = at[np.minimum(i//span, len(at)-1)]
    h = lo+i%span
    t = end-h
    keep = (k < count) & (t >= 1) & valid[t]
    rows = keep.any(axis=1)
    return np.maximum(t[rows], 1), h[rows], keep[rows]


def _features(x, periods, t, h):
    """All features describe changes relative to the current value."""
    n = x.size
    x = x - x[0]  # preserve small changes on top of a large baseline
    cs = np.r_[0., x.cumsum()]
    u = t+1
    y = x[t]
    cols = [y-x[t-1]]
    prior = [0.]
    # Differences between successively smoother levels allow both reversion
    # to a local mean and extrapolation of a persistent direction.
    prev = y
    k = 4
    while True:
        w = np.minimum(u, k)
        avg = (cs[u] - cs[u-w])/w
        cols.append(avg-prev)
        prior.append(.5 if k == 4 else .2 if k == 16 else 0.)
        prev = avg
        if k >= min(n, 1024):
            break
        k *= 4
    w = np.minimum(u//2, np.maximum(4, h))
    trend = (cs[u] - 2*cs[u-w] + cs[u-2*w])/w
    cols.append(trend*np.minimum(h/w, 1.))
    prior.append(.25)

    for p in periods:
        # Sum up complete past cycles by phase. No centered filter crosses t.
        a = np.zeros((1+(n+p-1)//p, p))
        a[1:].ravel()[:n] = x
        np.cumsum(a, axis=0, out=a)
        a = a.ravel()
        count = np.clip(u//p, 1, 8)
        back = (-h) % p
        s = t-back
        length = count*p
        phase = (a[s+p] - a[s+p-length])/count
        now = (a[t+p] - a[t+p-length])/count
        last = (cs[u] - cs[u-p])/p
        level = (cs[u] - cs[u-length])/length
        # With two or more cycles this removes a linear within-cycle slope.
        correction = (last-level)*(2*back/p)/np.maximum(count-1, 1)
        relative = phase-now+correction
        adjusted = phase-level+last-y+correction
        full = u >= p
        cols.extend([relative*full, adjusted*full, (x[s]-y-adjusted)*full,
                     (phase-y-adjusted)*full])
        prior.extend([0.]*4)
        # A local offset from the seasonal profile can persist even when the
        # last observation is noisy. Average it between one step and one cycle.
        w = int(np.sqrt(p))
        if w > 1:
            sums = np.r_[0., a.cumsum()]
            j = u+p
            profile = (sums[j]-sums[j-w]-sums[j-length]
                       + sums[j-length-w])/(count*w)
            offset = (cs[u]-cs[u-w])/w-profile
            cols.append((offset-(y-now))*full)
            prior.append(0.)
    return np.array(cols), np.array(prior)


def _fit(X, delta, prior, weights, nobs, lead, rough):
    # Batched IRLS, with each row of y corresponding to a lead-time band.
    w = weights / weights.sum(axis=1, keepdims=True)
    y = delta - prior @ X
    err = y
    power = ((X*X) @ w[..., None])[..., 0]
    diag = np.arange(len(prior))
    used = np.minimum(nobs, np.count_nonzero(w, axis=1))
    for step in range(3):
        e = np.abs(err)
        cap = 3*(w*e).sum(axis=1, keepdims=True)
        scale = (w*np.minimum(e, cap)).sum(axis=1, keepdims=True)+1e-14
        # Overlapping errors reduce the effective number of observations.
        corr = np.clip((scale[:, 0]/rough)**2, 1., lead)
        effective = np.minimum(used, nobs/corr)
        v = w if step == 0 else w*scale / np.maximum(e, .1*scale)
        A = X*v[:, None, :]
        G = A @ X.swapaxes(1, 2)
        G[:, diag, diag] += (4/effective[:, None])*(scale**2 + .05*power)
        coef = np.linalg.solve(G, A @ y[..., None])
        err = y - (coef.swapaxes(1, 2) @ X)[:, 0]

    # Sort padding last and use the centers of the observed probability masses.
    order = np.where(w > 0, err, np.inf).argsort(axis=1)
    mass = np.take_along_axis(w, order, axis=1)
    pos = mass.cumsum(axis=1)-.5*mass
    values = np.take_along_axis(err, order, axis=1)
    q = np.array([np.interp(_Q, a[:k], b[:k])
                  for a, b, k in zip(pos, values, np.count_nonzero(w, axis=1))])
    med = q[:, 4]
    bias = med*effective/(effective+4)
    inflate = 1+np.minimum(.25, len(prior)/used + 1/effective)
    spread = (q-med[:, None])*inflate[:, None]
    dev = np.abs(err-med[:, None])*(w > 0)
    count = np.count_nonzero(w, axis=1)[:, None]
    dev = np.minimum(dev, 4*dev.sum(axis=1, keepdims=True)/count)
    avg = dev.sum(axis=1, keepdims=True)/count
    return prior+coef[..., 0], bias, spread, (dev-avg)/(avg+1e-14)


def _phase(resid, index, periods, target, shrink):
    """Shrink phase effects and subtract chance fit in choosing a period."""
    var = resid @ resid / len(index)
    best, effect = 0., np.zeros(len(target))
    for p in periods:
        if p*min(4, shrink) > len(index):
            continue
        phase = index % p
        count = np.bincount(phase, minlength=p)
        total = np.bincount(phase, resid, minlength=p)
        score = ((total*total-var*count)/(count+shrink)).sum()
        if score > best:
            best = score
            effect = (total/(count+shrink))[target % p]
    return effect


def _zeros(q, x, valid, periods, future):
    # An atom at zero cannot in general be represented by shifting residuals.
    idx = np.flatnonzero(valid)
    zeros = (x[idx] == 0).astype(float)
    base = zeros.mean()
    if base < .25:
        return q
    target = np.r_[idx, len(x)-1+future]
    seasonal = base + _phase(zeros-base, idx, periods, target, 2)
    observed, prob = np.split(seasonal, [len(idx)])
    r = zeros-observed
    pairs = np.diff(idx) == 1
    past = r[:-1][pairs]
    rho = np.clip((past @ r[1:][pairs])/(past @ past + 1.), 0., 1.)
    # Persist the current inactive/active regime only while it is predictable.
    recent = r[-32:].mean()
    prob += recent + (r[-1]-recent)*rho**future
    # If every estimated quantile is positive, preserve evidence of activity.
    prob[q[0] > 0] = 0.
    q[_Q[:, None] <= prob] = 0.
    return q


def _forecast(x, valid, H, gap, m, freq):
    n = x.size
    future = gap + np.arange(1, H+1)
    limit = min(H+gap, max(1, n//5))
    origins, leads, keep = _pairs(valid, limit)
    if not len(origins):
        return np.quantile(x[valid], _Q)[:, None] + np.zeros(H)
    periods = _periods(x, m, freq)
    t = np.concatenate([origins.ravel(), np.full(H, n-1)])
    h = np.concatenate([leads.ravel(), future])
    X, prior = _features(x, periods, t, h)
    rough = np.abs(np.diff(x)).mean()+1e-14
    nobs = valid.sum()
    anchors = (leads*keep).sum(axis=1)/keep.sum(axis=1)
    end = origins+leads
    weights = np.exp((end-n+1)*4/n)*keep
    train = X[:, :-H].reshape(len(X), *origins.shape).swapaxes(0, 1)
    betas, biases, spreads, deviations = _fit(
        train, x[end]-x[origins], prior, weights, nobs, anchors, rough)

    # Interpolate parameters, never average forecasts of different phases.
    a = np.log(anchors)
    b = np.log(future)
    idx = np.interp(b, a, np.arange(len(a)))
    left = idx.astype(int)
    right = np.minimum(left+1, len(a)-1)
    frac = idx-left

    def interp(values):
        v = np.asarray(values).T
        return v[..., left]*(1-frac) + v[..., right]*frac

    center = x[-1] + (interp(betas)*X[:, -H:]).sum(axis=0) + interp(biases)
    width = interp(spreads)
    # Extrapolate the spread at most diffusively beyond observed lead times.
    power = .25
    if len(a) >= 2:
        d = np.ptp(spreads, axis=1)
        power = np.clip(np.log((d[-1]+1e-14)/(d[-2]+1e-14))/(a[-1]-a[-2]), 0, .5)
    width *= np.maximum(1, future/anchors[-1])**power
    if nobs >= 64:
        # Repeated targets at different leads share one vote for scale.
        end = end[keep]
        count = np.bincount(end, minlength=n)
        idx = np.flatnonzero(count)
        dev = np.bincount(end, deviations[keep])[idx]/count[idx]
        dev -= dev.mean()
        effect = _phase(dev, idx, periods, n-1+future, 12)
        recent = dev[-32:].mean()
        width *= np.clip(1+effect+recent*32/(32+future), .25, 2.)
    q = center+width
    if x.min() == 0:
        q = _zeros(q, x, valid, periods, future)
    return q


def predict(y, H, m, freq):
    """Return deciles 0.1 through 0.9, in rows, for the next H periods."""
    y = np.asarray(y, dtype=float).reshape(-1)[-8192:]
    ok = np.isfinite(y)
    at = np.flatnonzero(ok)
    if not len(at):
        return np.zeros((9, H))
    data = y[at]
    low, high = data.min(), data.max()
    if low == high:
        return np.full((9, H), low)
    # Use an order statistic (no averaging of huge values).
    nz = np.abs(data[data != 0])
    scale = np.partition(nz, len(nz)//2)[len(nz)//2]
    with np.errstate(over='ignore', under='ignore'):
        z = np.arcsinh(np.clip(data/scale, -1e100, 1e100))
        gap = len(y)-1-at[-1]
        valid = ok[at[0]:at[-1]+1]
        x = np.interp(np.arange(at[0], at[-1]+1), at, z)
        if len(data) < 5:
            q = (np.quantile(z, _Q)[:, None]+x[-1])/2 + np.zeros(H)
        else:
            # A gross isolated spike should not determine all following levels.
            k = max(1, len(z)//100)
            core = np.partition(z, [k, len(z)-1-k])
            bottom, top = core[k], core[-1-k]
            pad = max(.7, 2*(top-bottom))
            x = np.clip(x, bottom-pad, top+pad)
            q = _forecast(x, valid, H, gap, m, freq)
        margin = min(.7, .5*np.ptp(x))
        q = np.clip(q, x.min()-margin, x.max()+margin)
        out = np.sinh(q)*scale
        bound = np.finfo(float).max
        out = np.clip(out, 0. if low >= 0 else -bound, 0. if high <= 0 else bound)
        if np.all(data == np.rint(data)):
            out = np.rint(out)
    return np.maximum.accumulate(out, axis=0)
