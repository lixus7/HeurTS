import numpy as np


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).lower().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    calendar = {
        's': (60, 3600, 86400, 604800), 't': (60, 1440, 10080),
        'h': (24, 168, 8766), 'd': (7, 365), 'b': (5, 261),
        'w': (52,), 'm': (12,), 'q': (4,)
    }
    unit = {'min':'t', 'me':'m', 'ms':'m', 'qe':'q', 'qs':'q',
            'sec':'s', 'hour':'h'}.get(unit, unit)
    ps = [int(m)] + [round(p/step) for p in calendar.get(unit, ())]
    ps = list(dict.fromkeys(p for p in ps if 2 <= p <= 2*n//3))[:3]

    # Look for an additional repeat after removing slow level variation.
    if n >= 32 and len(ps) < 3:
        r = n//16
        a = np.arange(n)
        c = np.r_[0., np.cumsum(x)]
        l, u = np.maximum(0, a-r), np.minimum(n, a+r+1)
        z = x - (c[u]-c[l])/(u-l)
        size = 1 << (2*n-1).bit_length()
        spectrum = np.fft.rfft(z, size)
        ac = np.fft.irfft(abs(spectrum)**2, size)[:n//4+2]
        ac /= ac[0]+1.e-16
        peaks = np.flatnonzero((ac[2:-1] > ac[1:-2]) &
                               (ac[2:-1] >= ac[3:]) & (ac[2:-1] > .35))+2
        if peaks.size:
            p = int(peaks[np.argmax(ac[peaks])])
            if p not in ps and ac[p]-ac[p//2] > .15:
                ps.append(p)
    return ps


def _features(x, t, h, H, periods):
    # t is the final visible index, h is positive. Evaluate every origin at once.
    n = len(x)
    c = np.r_[0., np.cumsum(x)]
    end = t+1
    cols, prior = [], []

    def add(v, strength=1.):
        cols.append(v)
        prior.append(strength)

    sums = c[end]
    sizes = end//2

    def avg(w):
        return (sums-c[np.maximum(0, end-w)])/np.minimum(end, w)

    def trend(w):
        # Slope between two adjacent block centroids.
        k = np.minimum(w, sizes)
        mid = c[end-k]
        s = (sums-2*mid+c[end-2*k])/k**2
        return s*(3*k)*(-np.expm1(-h/(3*k))), (sums-mid)/k+s*(k-1)/2

    base = min(periods, default=max(2, round(n**.5)))
    w = max(1, min(n//4, max(H, base)))
    add(x[t])
    add(avg(4))
    add(avg(base))
    add(avg(4*w), 2.)
    add(x[t]+(x[t]-x[t-1])*(-3*np.expm1(-h/3)), .25)
    for k in sorted({w, min(base, w)}):
        d, level = trend(k)
        add(level+d, .6)

    for p in periods:
        # The latest available visit to the target phase.
        j = t - (-h % p)
        a = avg(p)
        r = (n+p-1)//p
        wt = np.exp((np.arange(r)-r)*min(.25, 500/r))[:, None]

        normalizer = wt.cumsum(0)

        def phase(v):
            matrix = np.zeros(r*p)
            matrix[:n] = v
            matrix = matrix.reshape(r, p)
            matrix *= wt
            matrix.cumsum(0, out=matrix)
            matrix /= normalizer
            return matrix.ravel()[:n]

        mean = (c[p:]-c[:-p])/p
        detrended = x.copy()
        detrended[:p-1] -= mean[0]
        detrended[p-1:] -= mean
        sea = phase(detrended)
        ok = j >= 0

        def seasonal(v, strength=.6):
            add(np.where(ok, v, a), strength)

        seasonal(x[j])
        seasonal(phase(x)[j], 1.)
        # Do not use a complete-cycle mean before that cycle ends.
        st = np.where(t >= p-1, sea[j], x[j]-a)
        seasonal(a+st)
        seasonal(x[t]+st-np.where(t >= p-1, sea[t], x[t]-a))
        seasonal(a+st+trend(p)[0], .4)
        # Center a narrow window on the phase. Its right edge must be known.
        radius = (p+32)//64
        if radius:
            end_phase = t - ((-h-radius) % p)
            cs = np.empty(n+1)
            cs[0] = 0.
            sea.cumsum(out=cs[1:])
            smooth = (cs[end_phase+1]-cs[end_phase-2*radius])/(2*radius+1)
            usable = (end_phase >= 2*radius) & (t >= p-1)
            add(a+np.where(usable, smooth, np.where(ok, st, 0.)), .6)
    return np.array(cols), np.array(prior)


def _fit(e, mass, reg, prior):
    # With weights summing to 1 the mixture error is a weighted sum of e.
    # Minimize its reweighted square by normalizing solve(Gram, ones).
    b, d, k = e.shape
    err = e.mean(1)
    eye = np.arange(d)
    penalty = 1+reg[:, None]/prior
    excluded = np.zeros((b, d), bool)
    ones = np.ones((b, d, 1))
    for _ in range(4):
        a = abs(err)
        wt = mass/(a+.05*a.mean(1, keepdims=True)+1e-12)
        g = (e * wt[:, None]) @ e.swapaxes(1, 2)
        # Suppress negative coefficients in the next solve.
        diag = g[:, eye, eye]
        largest = diag.max(1)[:, None]
        g[:, eye, eye] = diag*penalty + 1e-14 + largest*(1e-12+1e6*excluded)
        try:
            v = np.linalg.solve(g, ones)[:, :, 0]
        except np.linalg.LinAlgError:
            v = 1./g[:, eye, eye]
        excluded = v < 0
        v = v.clip(min=0.)
        v /= v.sum(1, keepdims=True)
        err = (v[:, None] @ e)[:, 0]
    return v, -err


def _quantiles(v, weights):
    # All rows in the neighborhood table share the outcome ordering.
    i = v.argsort()
    w = weights[:, i]
    rank = w.cumsum(1)-.5*w
    rank /= w.sum(1)[:, None]
    q = np.arange(1, 10)*.1
    z = v[i]
    return np.array([np.interp(q, r, z) for r in rank])


def _forecast(x, ids, horizon, H, m, freq, sparse):
    n = len(x)
    ps = _periods(x, m, freq)
    start = max(2, min(n//3, max(ps, default=2)), ids[1])
    cap = min(horizon[-1], n//3, n-1-start)
    b = 1+int(np.ceil(np.log(cap)/np.log(3)))
    grid = np.geomspace(1, cap, b)
    # Stratified rolling origins and varied leads avoid sampling a fixed phase.
    k = min(len(ids)-2, 256)
    i = np.arange(k)
    u = (i*((5**.5-1)/2)) % 1
    step = np.minimum(cap, np.rint(grid[:, None]*(.5+u))).astype(int).clip(1)
    count = len(ids)-np.searchsorted(ids, start+step.max(1, keepdims=True))
    target = ids[len(ids)-1-((i+u)*count/k).astype(int)]
    t = target-step
    mass = np.exp(2*(target-n+1)/n)
    if len(ids) < n:
        # An origin within a gap could see its own target through interpolation.
        t = ids[np.searchsorted(ids, t, side='right')-1]
        mass *= step/(target-t)
        step = target-t
    origins = np.r_[t.ravel(), np.full(H, n-1)]
    leads = np.r_[step.ravel(), horizon]
    F, prior = _features(x, origins, leads, H, ps)
    y = x[target]
    e = F[:, :-H].reshape(-1, b, k).transpose(1, 0, 2) - y[:, None]
    coef, errors = _fit(e, mass, .02+.6*np.sqrt(grid/n), prior)
    pred = coef @ F[:, -H:]

    # Pool signed errors within each horizon band, allowing changing volatility.
    if not sparse:
        width = min(n, max(24, 2*min(ps, default=1)))
        c = np.r_[0., 0., abs(np.diff(x)).cumsum()]
        a = np.arange(1, n+1)
        vol = (c[a]-c[np.maximum(0, a-width)])/np.minimum(a, width)
        vol = np.sqrt(vol+.25*vol.mean()+1.e-12)
        scales = (vol[-1]/vol[t]).clip(.5, 2.)
    curves = []
    for j in range(b):
        w = mass[j]
        if sparse:
            # Estimate the distribution including its atom at zero.
            fitted = y[j]-errors[j]
            knots = np.sort(fitted)[np.arange(9)*(k-1)//8]
            dist = abs(fitted-knots[:, None])
            kth = min(k-1, max(4, k//8))
            r = np.partition(dist, kth)[:, kth, None]+1.e-10
            # Keep predictable peaks instead of averaging them into neighbors.
            skill = max(0., 1.-w@abs(errors[j])/(w@y[j]+1.e-12))
            gain = skill**2
            table = _quantiles(y[j]-gain*fitted, w/(1+(dist/r)**2)**2)
            curves.append(gain*pred[j]+np.array([np.interp(pred[j], knots, row)
                                                 for row in table.T]))
        else:
            q = _quantiles(errors[j]*scales[j], w[None])[0]
            curves.append(q - q[4]*(grid[j]/(grid[j]+n/8)))
    if b == 1:
        return curves[0] if sparse else pred[0]+curves[0][:, None]
    pos = np.interp(np.log(horizon), np.log(grid), np.arange(b))
    low = pos.astype(int).clip(max=b-2)
    f = (pos-low)[:, None]
    ix = np.arange(H)
    if sparse:
        v = np.array(curves).transpose(0, 2, 1)
        return ((1-f)*v[low, ix]+f*v[low+1, ix]).T
    v = np.array(curves)
    q = (1-f)*v[low]+f*v[low+1]
    if horizon[-1] > cap:
        # Extrapolate spread no faster than a random walk over one history.
        widths = v[:, -1]-v[:, 0]+1.e-12
        power = np.clip(np.log(widths[-1]/widths[0])/np.log(cap), 0., .5)
        growth = (horizon.clip(cap, n)/cap)**power
        q += (growth-1)[:, None]*(q-q[:, 4:5])
    location = (1-f[:, 0])*pred[low, ix]+f[:, 0]*pred[low+1, ix]
    return location+q.T


def predict(y, H, m, freq):
    """Return the 0.1 through 0.9 marginal quantiles as a (9, H) array."""
    y = np.asarray(y, dtype=float)[-8192:]
    ids = np.flatnonzero(np.isfinite(y))
    if not ids.size:
        return np.zeros((9, H))
    a = y[ids]
    if a.min() == a.max():
        return np.full((9, H), a[0])
    if a.max() <= 0:
        return -predict(-y, H, m, freq)[::-1]
    with np.errstate(all='ignore'):
        nonneg = a.min() >= 0
        sparse = nonneg and np.mean(a == 0) > .15
        counts = nonneg and np.all(a == np.rint(a))
        size = abs(a[a != 0])
        mid = (len(size)-1)//2
        unit = np.partition(size, mid)[mid]
        # Compress extreme amplitudes before fitting.
        z = np.arcsinh(np.clip(a/unit, -1.e6, 1.e6))
        if len(a) >= 5:
            # Bound isolated spikes relative to the central range.
            r = max(1, len(a)//64)
            l, u = np.partition(z, (r, -1-r))[[r, -1-r]]
            if u > l:
                z = z.clip(l-(u-l), u+(u-l))
            elif not sparse and np.count_nonzero(z != l) == 1:
                return np.full((9, H), a[z == l][0])
        offset, span = z.min(), np.ptp(z)
        if not span:
            return np.full((9, H), a[-1])
        n = ids[-1]-ids[0]+1
        horizon = np.arange(H)+len(y)-ids[-1]
        ids = ids-ids[0]
        x = (z-offset)/span
        if len(ids) < 5:
            result = np.percentile(x, np.arange(10, 100, 10))[:, None]+np.zeros(H)
            result += .5*(x[-1]-result[4])
        else:
            if n > len(ids):
                x = np.interp(np.arange(n), ids, x)
            result = _forecast(x, ids, horizon, H, m, freq, sparse)
        margin = min(1., span)
        raw = (offset+span*result).clip(offset-margin, offset+span+margin)
        if nonneg:
            np.maximum(raw, 0., out=raw)
        out = unit*np.sinh(raw)
        if counts:
            out = np.rint(out)
        np.nan_to_num(out, copy=False)
        return np.maximum.accumulate(out, axis=0)
