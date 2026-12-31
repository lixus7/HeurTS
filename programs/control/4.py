import numpy as np

_Q = np.arange(1, 10) / 10
# All numerical floors are in normalized units. Smaller floors protect
# covariance calculations, larger ones protect ratios of empirical widths.


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0].strip()
    u = f.lstrip('0123456789.')
    try:
        step = max(float(f[:len(f)-len(u)] or 1), 1e-8)
    except ValueError:
        step = 1
    # Calendar conversions in sampling units. Yearly lags are rounded,
    # with 365.25 days for hours and 52 working weeks for business days.
    cal = dict(S=(60, 3600, 86400), T=(60, 1440, 10080),
               H=(24, 168, 8766), D=(7, 365), B=(5, 260),
               W=(52,), M=(12,), Q=(4,))
    u = {'MIN':'T', 'MS':'M', 'ME':'M', 'QS':'Q', 'QE':'Q'}.get(u, u)
    hints = {round(p / step) for p in cal.get(u, ())}
    hints.add(m)
    if n < 8:  # Too few pairs to compare a peak with both shoulders.
        return [m] if 2 <= m <= n * .7 else []

    def acf(z):
        size = 1 << (2*n - 1).bit_length()
        v = np.fft.rfft(z, size)
        c = np.fft.irfft(v.real**2 + v.imag**2, size)[:n]
        return c / (c[0] + 1e-18)

    # Remove drift before looking for recurrences. Differences resolve sharp peaks.
    w = max(2, n // 12)
    cap = 3*x.std()
    z = np.clip(x, -cap, cap)
    s = np.r_[0., z.cumsum()]
    t = np.arange(n)
    a, b = np.maximum(t-w, 0), np.minimum(t+w+1, n)
    r = acf(z - (s[b]-s[a])/(b-a))
    d = acf(np.diff(z))
    p = np.arange(2, int(.72*n)+1)
    lag = np.minimum((p+2)//4, w)
    shoulder = .5*(r[p-lag]+r[p+lag])
    peak = r[p] - np.maximum(0, shoulder)
    # Partial overlap correction: fully dividing by 1-p/n favors noisy long lags.
    # A quarter-cycle shoulder separates repetition from slow persistence.
    score = (.6*r[p] + .4*d[p] + .45*peak) / (1-.6*p/n)
    fixed = np.zeros(len(p), bool)
    for k in hints:
        if 2 <= k <= p[-1]:
            fixed[k-2] = True
            score[k-2] += .20 if k == m else .13
    score[~fixed & ((score < .16+2/np.sqrt(n-p)) | (p > n//2) |
                    (r[p] < np.maximum(r[p-1], r[p+1])))] = -1
    out = []
    for _ in range(3):
        j = score.argmax()
        if score[j] <= .18*len(out):
            break
        k = int(p[j])
        out.append(k)
        # Merge peaks within roughly an hour and a half per day. Multiples
        # must regain the basic detection margin to earn a separate slot.
        score[np.abs(p-k) < .06*k] = -1
        score[p % k == 0] -= .16
    return out


def _ar(x, i, h):
    # Ridge AR on increments. Double the block of response vectors each step.
    n = len(x)
    k = min(14, int(np.sqrt(n)))  # Two short weekly cycles at most.
    dx = np.diff(x, prepend=x[0])
    lag = np.arange(k+1)
    c = np.array([dx[j:] @ dx[:n-j] for j in lag])
    a = c[np.abs(lag[:,None]-lag)]
    a.flat[::k+2] += c[0]*(.015+k/n) + 1e-16
    step = np.eye(k, k, -1)
    step[0] = np.linalg.solve(a[1:,1:], a[0,1:])
    rows = step[:1]
    # Eight lag windows allow transient dynamics to die away.
    while len(rows) < min(h.max(), 8*k):
        rows = np.vstack((rows, rows @ step))
        step = step @ step
    impulse = rows.cumsum(axis=0)[np.minimum(h, 8*k)-1]
    past = np.lib.stride_tricks.sliding_window_view(
        np.concatenate((np.zeros(k-1),dx)), k)[i,::-1]
    return x[i] + np.einsum('ij,ij->i', impulse, past)


def _features(x, i, h, periods, zero):
    n = len(x)
    def prefix(y):
        a = np.empty(len(y)+1)
        a[0] = 0
        np.cumsum(y, out=a[1:])
        return a
    s = prefix(x)
    def avg(w, end=i+1, cs=s):
        w = np.minimum(w, end)
        return (cs[end]-cs[end-w])/np.maximum(1,w)
    last = x[i]
    values, prior = [], []
    def add(v, weight=1.):
        values.append(v)
        prior.append(weight)

    # Relative prior precisions are inverted in the penalty: 3 for persistence,
    # 2 for pooled means, 1.5 for local signals, 1 otherwise, <1 for slopes.
    add(last, 3)
    add(avg(4), 1.5)
    add(avg(16))
    add(avg(np.maximum(int(np.sqrt(n)), 4*h)))
    add(avg(n), 2)
    if n >= 16:  # Start with four observations per lag; ramp up to 64 points.
        add(_ar(x, i, h), 1.5*min(1,(n-15)/48))

    for span in (1, 4, np.maximum(8, h*2), n//4):
        w = np.maximum(1, np.minimum(span, (i+1)//2))
        current = avg(w)
        slope = current - avg(w, i+1-w)
        factor = .5*(1-1/w) - 2*np.expm1(-h/(2*w))
        add(current + slope*factor, .7)

    std = x.std()
    for rank, p in enumerate(periods):
        # t is the latest available observation at the target phase.
        t = i - ((-h) % p)
        q = np.maximum(0, t)
        c = np.zeros(((n+p-1)//p, p))
        c.ravel()[:n] = x
        cs = c.cumsum(axis=0).ravel()[:n]
        count = np.arange(n)//p+1
        pooled = cs/count
        a = cs.copy()
        a[4*p:] -= cs[:-4*p]
        recent = a/np.minimum(4,count)
        rp, ap = prefix(recent), prefix(pooled)
        level = avg(p)
        cur = avg(p, cs=rp)
        base = avg(p, cs=ap)
        v = 1/(1+rank)
        def season(y, weight=1.):
            add(np.where(t>=0, y, level), v*weight)
        season(x[q], 1.5)
        season(recent[q])
        season(pooled[q], 2)
        season(recent[q]+level-cur, 1.5)
        w = max(1, int(np.sqrt(p)))  # Fast offset between one step and a cycle.
        season(pooled[q]+avg(w)-avg(w,cs=ap))
        # Transport a change in level to the next cycle.
        old = np.where(i>=p, avg(p, np.maximum(1, i+1-p)), level)
        season(x[q] + (level-old)*np.minimum(2, (i+h-t)/p), .65)
        if zero is not None:
            # A tenth of a standard deviation stabilizes low-volume phases;
            # keep the implied seasonal multiplier in [0,3].
            ratio = (level-base)/(np.maximum(0,base-zero)+.1*std+1e-12)
            season(pooled[q]+(pooled[q]-zero)*np.clip(ratio,-1,2))
        if p >= 24:
            # Average adjacent phases, wrapping inside the available cycle.
            w = max(1, round(p/48))  # About one hour total in a daily profile.
            b = np.minimum(i+1, q+w+1)
            a = np.maximum(0, q-w)
            right = np.maximum(0, q+w-i)
            e = np.maximum(0, i+1-p)
            sm = (ap[b]-ap[a]+ap[e+right]-ap[e]) / (b-a+right)
            season(sm+level-base)
    return np.array(values), np.array(prior)


def _weights(errors, importance, prior, eff):
    # Reweighted least squares with positive weights summing to one.
    w = prior/prior.sum()
    shrink = 1.5/np.sqrt(eff+1)
    for _ in range(2):
        r = np.abs(w @ errors)
        scale = r.mean()*.12 + 1e-12
        g = (errors * (importance / (r+scale))) @ errors.T
        diag = g.diagonal().copy()
        g.flat[::len(w)+1] += shrink*diag/prior + 1e-12
        a = np.linalg.solve(g, np.ones(len(w)))
        for _ in range(2):  # Bound the cost of eliminating negative weights.
            if a.min() >= 0:
                break
            active = np.flatnonzero(a > 0)
            a.fill(0)
            a[active] = np.linalg.solve(g[active[:,None],active], np.ones(len(active)))
        w = np.maximum(a,0)
        w /= w.sum()
    return w


def _pairs(valid, periods, H):
    n = len(valid)
    prev = np.maximum.accumulate(np.where(valid, np.arange(n), 0))
    # Warm up for one full profile and at least a detrending window.
    warm = max(n//6, max(periods, default=2)-1)
    limit = max(1, min(n//4, H))
    steps = int(np.ceil(np.log(limit)/np.log(5)))+1
    anchors = np.unique(np.geomspace(1, limit, steps).round().astype(int))
    edges = np.r_[0, np.sqrt(anchors[1:]*anchors[:-1]).astype(int), limit]
    obs = np.flatnonzero(valid)
    for low, high in zip(edges[:-1]+1, edges[1:]):
        targets = obs[obs >= warm+low]
        width = high-low+1
        size = len(targets)*width
        # Stratify over target times and horizons, avoiding calendar aliasing.
        # Golden-ratio offsets spread samples across phases even on regular grids.
        k = np.arange(min(384,size))
        flat = ((k + (k*.61803398875)%1)*(size/len(k))).astype(int)
        t = targets[flat//width]
        i = prev[np.maximum(0, t-low-flat%width)]
        ok = (i >= warm) | (t == n-1)
        if ok.any():
            yield i[ok], t[ok]-i[ok]


def _calibrate(center, actual, vol, test, test_vol, eff, zero):
    residual = (actual-center)/vol
    def quant(rows):
        z = np.sort(rows)
        pos = np.clip(_Q*z.shape[-1]-.5, 0, z.shape[-1]-1)
        j = pos.astype(int)
        return z[...,j]*(1-(pos-j)) + z[...,np.ceil(pos).astype(int)]*(pos-j)
    q = quant(residual)
    local = q[:,None]
    groups = min(6, int(np.sqrt(len(center)/20)))
    conditional = groups > 1 and np.ptp(center) > 1e-12
    if conditional:
        width = len(center)//groups
        chunks = center.argsort()[:width*groups].reshape(groups,width)
        nodes = center[chunks].mean(axis=1)
        pos = np.interp(test, nodes, np.arange(groups))
        j = pos.astype(int)
        def interpolate(table):
            return table.T[...,j]*(1-(pos-j)) + table.T[...,np.minimum(j+1,groups-1)]*(pos-j)
        mix = .8*eff/(eff+2*groups)  # Keep 20% pooled, two prior cases per bin.
        local = (1-mix)*local + mix*interpolate(quant(residual[chunks]))
    # Shrink uncertain bias corrections. Allow for estimating the combination.
    bias = local[4]
    adj = (local-bias)*(1+min(.18, 2/(eff+4))) + bias*eff/(eff+4)
    pred = test + test_vol*adj
    if zero is not None and (actual == zero).any():
        # Retain a point mass for intermittent demand.
        mass = (actual == zero).mean()
        if conditional:
            rates = (actual[chunks]==zero).mean(axis=1)
            # Eight pooled observations guard against an empty tail in small bins.
            mass = mass + width/(width+8)*(interpolate(rates)-mass)
        at_floor = (_Q[:,None] <= mass) & (pred[4]-zero <= q[-1]-q[0])
        pred = np.where(at_floor, zero, np.maximum(zero,pred))
    return pred, q[-1]-q[0]


def _forecast(x, valid, H, gap, m, freq, zero):
    n = len(x)
    periods = _periods(x, m, freq)
    pairs = list(_pairs(valid, periods, H+gap))
    future = np.arange(gap+1, gap+H+1)
    i = np.concatenate([a for a,b in pairs]+[np.full(H,n-1)])
    h = np.concatenate([b for a,b in pairs]+[future])
    features, prior = _features(x, i, h, periods, zero)
    span = np.ptp(x)
    lo = x.min()-span if zero is None else max(zero, x.min()-span)
    np.clip(features, lo, x.max()+span, out=features)

    dx = np.abs(np.diff(x))
    cs = np.r_[0., dx.cumsum()]
    w = min(n, max(16, int(np.sqrt(n))))
    start = np.maximum(0, i-w)
    local = (cs[i]-cs[start])/np.maximum(1,i-start)
    relative = (local+1e-12)/(dx.mean()+1e-12)
    # Temper local scale changes by a square root. Reserve 25% global scale
    # and bound raw relative roughness to [0.1,7] through quiet spells and jumps.
    vol = np.sqrt(1 + np.clip(relative-1,-.9,6)*(.75*w/(w+h)))

    # Evaluate each fitted combination only where its interpolation weight is positive.
    knots = np.maximum.accumulate([np.log(b).mean() for a,b in pairs])
    u = np.log(future)
    pos = np.interp(u, knots, np.arange(len(knots)))
    r = np.zeros((9,H))
    widths = []
    count = int(valid.sum())
    offset = 0
    for j,(a,b) in enumerate(pairs):
        cut = slice(offset,offset+len(a))
        offset += len(a)
        widths.append(0.)
        left = pos.searchsorted(j-1, side='right')
        right = pos.searchsorted(j+1)
        if left == right and j != 0:
            continue
        out = slice(left,right)
        test = slice(len(i)-H+left,len(i)-H+right)
        y = x[a+b]
        train = features[:,cut]
        age = 1+2*a/n
        eff = min(len(a), count*.75 * np.exp(-.75*knots[j]))
        weights = _weights(train-y, age/vol[cut], prior, eff)
        pred = weights @ features[:,test]
        curve, width = _calibrate(weights@train, y, vol[cut],
                                  pred, vol[test], eff, zero)
        r[:,out] += curve*(1-np.abs(pos[out]-j))
        widths[j] = width
    if count < 24:
        # A handful of rolling errors can give nearly degenerate intervals.
        broad = np.median(np.abs(np.diff(x[valid]))) * 3*(_Q[:,None]-.5)
        r += ((24-count)/24)**2 * (broad - (r-r[4]))
    if len(knots)>1:
        slope = np.log((widths[-1]+1e-10)/(widths[0]+1e-10))
        power = np.clip(slope/max(.1,knots[-1]-knots[0]),0,.5)
        r = r[4]+(r-r[4])*np.exp(power*np.clip(u-knots[-1],0,1.5))
    return np.maximum.accumulate(np.clip(r, lo, x.max()+span), axis=0)


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, float).ravel()
    idx = np.flatnonzero(np.isfinite(y))
    if len(idx) == 0:
        return np.zeros((9,H))
    v = y[idx]
    low, high = v.min(), v.max()
    if high == low or len(v) == 1:
        return np.full((9,H), low)
    gap = len(y)-1-idx[-1]
    idx = idx-idx[0]
    n = idx[-1].item()+1
    # Scale before subtracting to avoid overflow even across opposite extremes.
    def typical(z):
        a = np.abs(z[z!=0])
        k = len(a)-1-max(int(len(a)>=8), len(a)//64)
        return np.partition(a,k)[k] if len(a) else 1.
    unit = typical(v)
    z = np.clip(v/unit, -8, 8)
    base = np.median(z)
    scale = typical(z-base)
    z = np.clip((z-base)/scale, -8, 8)
    x = np.interp(np.arange(n),idx,z)
    valid = np.zeros(n, bool)
    valid[idx] = True
    # Beyond 32 scales the nonnegative boundary is outside the forecast envelope.
    zero = -base/scale if low >= 0 and base/scale < 32 else None
    if len(v) < 4:
        diff = np.abs(np.diff(z))
        r = z[-1]+(_Q[:,None]-.5)*3*diff.mean()
        r = np.repeat(r,H,axis=1)
    else:
        r = _forecast(x, valid, H, gap, max(1,int(m)), freq, zero)
    out = (base + scale*r)*unit
    if low >= 0:
        np.maximum(out, 0, out=out)
    if high <= 0:
        np.minimum(out, 0, out=out)
    if low >= 0 and high <= 1 and (v == np.round(v)).all():
        out = np.minimum(out, 1)
    if (v == np.round(v)).all():
        out = np.rint(out)
    return np.nan_to_num(out, nan=v[-1])
