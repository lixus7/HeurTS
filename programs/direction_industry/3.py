import numpy as np
from numpy.fft import rfft, irfft

def _day(freq):
    s = str(freq).upper().split('-')[0]
    u = s.lstrip('0123456789')
    k = int(s[:-len(u)] or 1) if u else 1
    a = {'S':86400, 'SEC':86400, 'T':1440, 'MIN':1440,
         'H':24, 'D':1}.get(u, 0)
    return a//k if k and a%k == 0 else 0


def _trim(x, w):
    # Integral of the weighted empirical quantile over [.25, .75].
    i = x.argsort(axis=1)
    i += np.arange(0, x.size, x.shape[1])[:, None]
    x = x.ravel()[i]
    w = w.ravel()[i]
    w.cumsum(axis=1, out=w)
    half = w[:, -1:] * .5
    w -= half*.5
    np.clip(w, 0, half, out=w)
    total = np.einsum('ij,ij->i', x[:, 1:], np.diff(w, axis=1))
    return (total+x[:, 0]*w[:, 0])/half[:, 0]


def _days(x, d, origins, r, h, cs):
    n = len(x)
    days = n//d
    z = x[n-days*d:].reshape(days, d)
    b = min(d, 48)
    if d > b:
        edges = (np.arange(b+1)*d+b-1)//b
        z = np.add.reduceat(z, edges[:-1], axis=1)/np.diff(edges)
    z = z.ravel()
    lag = np.r_[1:15, 21, 28]
    week = 7*b
    pad = -days % 7
    # Week boundaries anchored at the final origin. Each snapshot contains
    # only complete weeks before the simulated forecast, even at the edges.
    a = np.zeros((16, (days+pad)*b))
    for row, j in zip(a, lag*b):
        np.subtract(z[j:], z[:-j], out=row[pad*b+j:])
    np.abs(a, out=a)
    a = a.reshape(16, -1, week)
    cut, ix = np.unique((origins-n)//(7*d), return_inverse=True)
    first = a.shape[1]+cut[0]-1
    if first:
        a[:, first] += a[:, :first].sum(1)
    a = a[:, first:]
    a.cumsum(axis=1, out=a)
    totals = a if len(cut)==a.shape[1] else a[:, cut-1, :]
    length = days + cut*7 - lag[:, None]
    count = np.maximum(0, (length[:, :, None]+np.arange(7))//7)
    sums = totals.sum(2)
    pairs = np.maximum(0, length)*b
    pool = sums.sum(0)/(pairs.sum(0)+1e-30)
    avg = (sums + 2*b*pool)/(pairs + 2*b)
    local = totals+.5*avg[..., None]
    local.reshape(16, len(cut), 7, b)[:] *= (1/(count+.5))[..., None]
    if b > 1:
        radius = b//2
        p = np.concatenate([local[..., -radius:], local, local[..., :radius]], 2)
        c = np.empty((*p.shape[:2], p.shape[2]+1))
        c[..., 0] = 0
        p.cumsum(axis=2, out=c[..., 1:])
        def smooth(k):
            j = radius-k
            return (c[..., j+2*k+1:j+2*k+1+week]-c[..., j:j+week])/(2*k+1)
        local = .5*(smooth(round(b/8))+smooth(radius))
    cost = .8*local + .2*avg[..., None]
    wt = (pool[None, :, None]+1e-30)/(cost+.01*pool[None, :, None]+1e-30)
    wt *= wt
    wt *= wt
    wt = wt.transpose(1, 2, 0)

    # Forecast only the first week at each origin.
    back = None
    if h.max() >= 14*d:
        code, back = np.unique(r*(7*d)+h%(7*d), return_inverse=True)
        r, h = divmod(code, 7*d)
    else:
        h = h%(7*d)
    o = origins[r]
    slot = ((o+h-n)%(7*d))*b//d
    w = wt[ix[r], slot]
    j = (o+h)[:, None]-lag*d
    invalid = (j<0) | (j>=o[:, None])
    w[invalid] = 0
    j[invalid] = 0
    v = x[j]
    raw = _trim(v, w)

    end = origins[:, None]-np.arange(28)*d
    means = (cs[end.clip(0)]-cs[(end-d).clip(0)])/end.clip(1, d)
    size = np.minimum(origins//d, 28)
    i = np.arange(len(size))
    order = np.sort(np.where(end<d, np.inf, means), axis=1)
    level = .5*(order[i, (size-1)//2]+order[i, size//2])
    # Align days to the origin, so even the latest daily mean is causal.
    mid = means[r[:, None], np.maximum(lag-1-(h//d)[:, None], 0)]
    shape = _trim(v-mid, w) if d>1 else 0
    ans = [raw, shape+means[r, 0], shape+level[r]]
    return ans if back is None else [v[back] for v in ans]


def _ar(x, origins, r, h):
    # Biased autocovariances give a positive semidefinite Toeplitz system.
    length = min(256, origins[0])
    k = 8 if length>=48 else 4
    z = x[origins[:, None]-1-np.arange(length)]
    center = z.mean(1)
    z -= center[:, None]
    c = np.empty((len(z), k+1))
    for j in range(k+1):
        c[:, j] = np.einsum('ij,ij->i', z[:, :length-j], z[:, j:])
    c[:, 0] = 1.02*c[:, 0]+1e-30
    a = np.arange(k)
    coef = np.linalg.solve(c[:, abs(a[:, None]-a)], c[:, 1:, None])[..., 0]
    # Generate the first k steps, then double blocks with the k-step map.
    block = np.zeros((len(z), k, k))
    block[:, 0] = coef
    block[:, 1:, :-1] = np.eye(k-1)
    power = block
    rows = block[:, :1]
    while rows.shape[1]<k:
        rows = np.concatenate((rows, rows @ power), 1)
        power = power @ power
    seq = (rows @ z[:, :k, None]).transpose(0, 2, 1)
    power = power[:, ::-1, ::-1].copy()
    # Powers apply to every existing block, in chronological order.
    while seq.shape[1]*k <= h.max():
        seq = np.concatenate((seq, seq @ power.swapaxes(1, 2)), 1)
        power = power @ power
    return center[r]+seq[r, h//k, h%k]


def _period(x):
    # Search for an unreported cycle on the initial training prefix.
    z = np.diff(x[-1025:])
    if len(z) < 24:
        return 1
    f = rfft(z-z.mean(), 2*len(z))
    ac = irfft(f.real**2+f.imag**2)
    lag = 2+ac[2:len(z)//3+1].argmax()
    return lag if ac[lag] > .4*ac[0] else 1


def _forecast(x, valid, H, gap, m, d):
    n = x.size
    v = min(H+gap, max(1, n//4))
    daily = d > 0 and n >= 14*d
    m = m if 1 < m <= n else 1
    if m == 7*d and n < 3*m:
        m = d
    start = max(2, n//3, n-max(384, 3*v, 4*m, 14*d if daily else 0))
    if daily and n >= 21*d:
        start = max(start, 14*d)
    origins = np.linspace(start, n-1, min(24, n-start), dtype=int)
    # Dense near the origin, stratified farther out.
    i = np.arange(len(origins))[:, None]
    if v <= 24:
        steps = np.broadcast_to(np.arange(v), (len(i), v))
    else:
        far = 4+((np.arange(19)+(i*7%19)/19)*(v-5)/19).astype(int)
        steps = np.column_stack((np.tile(np.arange(4), (len(i), 1)), far, np.full(len(i), v-1)))
    target = origins[:, None]+steps
    rr, j = np.nonzero((target<n) & valid[target.clip(max=n-1)])
    size = len(rr)
    r = np.r_[rr, np.full(H, len(origins))]
    h = np.r_[steps[rr, j], np.arange(gap, gap+H)]
    origins = np.r_[origins, n]
    o = origins[r]
    t = h+1
    cs = np.r_[0., x.cumsum()]
    def mean(w):
        return (cs[origins]-cs[(origins-w).clip(0)])/np.minimum(w, origins)
    def median(w):
        w = min(w, n, 512)
        z = x[(origins[:, None]-1-np.arange(w)).clip(0)]
        z[origins[:, None]<=np.arange(w)] = np.inf
        z.sort(axis=1)
        k = np.minimum(w, origins)
        i = np.arange(len(k))
        return .5*(z[i, (k-1)//2]+z[i, k//2])

    p = m if m>1 else (d if 1<d<=n else 1)
    l = p if p>1 else max(2, int(np.sqrt(v)))
    last = x[o-1]
    base = mean(l)
    delta = 2*(base-mean(2*l))
    drift = delta[r]*((l-1)*.5+2*l*(-np.expm1(-t/(2*l))))/l
    paths = [last, median(3)[r], median(l)[r], median(max(32, 4*l))[r],
             base[r]+(last-base[r])*np.exp(-t/np.sqrt(l)), base[r]+drift]
    prior = [2, 1, 1, 1, 1, 1]
    # Longer trend: compare two adjacent blocks and project at most
    # one validation horizon past the estimated current level.
    width = np.minimum(origins//2, max(l, v//2))
    recent = mean(width)
    slope = 2*(recent-mean(2*width))/width
    paths.append(recent[r]+slope[r]*(.5*(width[r]-1)+v*(-np.expm1(-t/v))))
    prior.append(1)
    if np.count_nonzero(x[:start]) <= start//2:
        paths.append(np.zeros_like(last))
        prior.append(1)
    if start >= 24:
        paths.append(_ar(x, origins, r, h))
        prior.append(1)

    fallback = [paths[1], last, paths[3]]
    for period in dict.fromkeys([m, d, _period(x[:start])]):
        if not 1 < period <= n:
            continue
        idx = o-period+h%period
        count = np.minimum(5, o//period)
        a = idx[:, None]-np.arange(5)*period
        y = x[np.maximum(a, 0)]
        y[np.arange(5)>=count[:, None]] = 0
        typical = y.sum(1)/np.maximum(1, count)
        naive = np.where(count, y[:, 0], last)
        typical = np.where(count, typical, base[r])
        window = np.maximum(origins//period, 1).clip(max=5)*period
        shifted = typical+(mean(period)-mean(window))[r]
        if period == d:
            fallback = [typical, shifted, shifted]
        paths.extend([naive, typical, shifted])
        support = min(1., (n-period)/period)
        prior.extend([support]*3)
        if period == p:
            paths.append(shifted+delta[r]*(2-np.exp(-(h//p))))
            change = last-x[(o-1-p).clip(0)]
            paths.append(naive+np.where(o>p, change*np.exp(-4*t/p), 0))
            prior.extend([support]*2)

    if daily:
        eligible = o>=14*d
        first = np.searchsorted(origins, 14*d)
        values = _days(x, d, origins[first:], r[eligible]-first, h[eligible], cs)
        # Before two weeks, only ordinary seasonal / level paths are available.
        for val, old in zip(values, fallback):
            path = old.copy()
            path[eligible] = val
            paths.append(path)
        prior.extend([2, 2, 3])

    lo = np.minimum.accumulate(x)[o-1]
    hi = np.maximum.accumulate(x)[o-1]
    lower = 2*lo-hi
    if x.min()>=0:
        lower = lower.clip(0)
    paths = np.array(paths).clip(lower, 2*hi-lo).T
    y = x[o[:size]+h[:size]]
    return _combine(paths, prior, y, o, t, t[:size].max(), d if daily else 0, n)


def _combine(paths, prior, y, o, t, v, d, n):
    s = len(y)
    e = paths[:s]-y[:, None]
    # Overlapping windows in log horizon, with a modest recency preference.
    bins = 1+int(np.ceil(np.log(v)/np.log(4)))
    loc = np.log(t)*(bins-1)/np.log(max(v, 2))
    loc = np.minimum(loc, bins-1)
    j = loc.astype(int)
    k = (j+1).clip(max=bins-1)
    f = loc-j
    dist = np.arange(bins)[:, None]-loc[:s]
    b = np.exp(-1.5*dist**2)
    b *= 1+(o[:s]-o[0])/max(n-o[0], 1)
    b /= b.sum(axis=1, keepdims=True)
    loss = b @ abs(e)
    best = loss.min(axis=1, keepdims=True)
    floor = .05*np.median(loss, axis=1, keepdims=True)+1e-30
    strength = (n-o[0])/(n-o[0]+12)
    w = prior*((best+floor)/(loss+floor))**(2+3*strength)
    w /= w.sum(1, keepdims=True)
    # Multiplicative subgradient steps on absolute loss of the mixture.
    avg = w.copy()
    for step in range(6):
        res = w @ e.T
        grad = (b*np.sign(res)) @ e
        scale = (b*abs(res)).sum(1, keepdims=True)+floor
        w *= np.exp(-strength*(grad/scale).clip(-3, 3)/np.sqrt(step+1))
        w /= w.sum(1, keepdims=True)
        avg += w
    w = avg/7
    fitted = paths @ w.T
    i = np.arange(len(t))
    pred = fitted[i, j]*(1-f)+fitted[i, k]*f
    err = y-pred[:s]
    if d:
        extra = np.maximum(0, t-v)
        pred += (paths[:, -1]-pred)*extra/(extra+v)
    hour = np.ones(len(t))
    if d >= 8:
        band = np.rint(loc[:s]).astype(int)
        mag = abs(err)
        scale = np.bincount(band, mag)/np.bincount(band).clip(min=1)
        slot = ((o+t-1)%d)*24//d
        def nearby(a=None):
            z = np.bincount(slot[:s], a, minlength=24)
            return np.roll(z, 1)+z+np.roll(z, -1)
        hour = ((30+nearby(mag/(scale[band]+1e-30)))/(30+nearby()))[slot]
        err /= hour[:s]

    # Weighted empirical quantiles, interpolated between horizon bands.
    order = err.argsort()
    mass = b[:, order]
    mid = mass.cumsum(1)-.5*mass
    levels = np.arange(1, 10)/10
    q = np.array([np.interp(levels, row, err[order]) for row in mid])
    q -= (1-.75*strength)*q[:, 4:5]
    if bins > 1 and t[-1] > v:
        mae = b[-2:] @ abs(err)
        growth = np.log((mae[1]+1e-30)/(mae[0]+1e-30))*(bins-1)/np.log(v)
        hour[s:] *= np.maximum(1, t[s:]/v)**np.clip(growth, 0, .5)
    offsets = q[j[s:]]+(q[k[s:]]-q[j[s:]])*f[s:, None]
    return pred[s:]+offsets.T*hour[s:]


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(y)
    seen = np.flatnonzero(valid)
    if not seen.size:
        return np.zeros((9, H))
    lo, hi = y[seen].min(), y[seen].max()
    if lo == hi:
        return np.full((9, H), lo)
    gap = len(y)-1-seen[-1]
    sl = slice(seen[0], seen[-1]+1)
    valid = valid[sl]
    scale = max(abs(lo), abs(hi))
    with np.errstate(under='ignore'):
        x = np.where(valid, y[sl], 0)/scale
        if lo >= 0:
            x = np.sqrt(x)
        x = x[np.maximum.accumulate(np.arange(len(x))*valid)]
        if len(x) == 2:
            out = np.quantile(x, np.arange(1, 10)/10)[:, None].repeat(H, 1)
        else:
            out = _forecast(x, valid, H, gap, int(m), _day(freq))
        if lo >= 0:
            out = np.maximum(0, out)**2
        bound = np.finfo(float).max/max(1., scale)
        with np.errstate(over='ignore'):
            return np.nan_to_num(np.sort(out, axis=0).clip(-bound, bound)*scale)
