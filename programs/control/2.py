"""Direct multiscale forecasts with empirical forecast-error distributions."""
import numpy as np

_Q = np.arange(1, 10) / 10


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).strip().upper().split("-")[0]
    unit = f.lstrip("0123456789")
    step = int(f[:len(f)-len(unit)] or 1) or 1
    unit = {"ME":"M", "MS":"M", "QS":"Q", "QE":"Q"}.get(unit, unit)
    day = {"S": 86400, "T": 1440, "MIN": 1440, "H": 24, "D": 1,
           "W": 1/7, "M": 12/365.25, "Q": 4/365.25}.get(unit, 0)/step
    ps = []
    for a in (m, day, 7*day, 365.25*day, day/24):
        p = int(round(a))
        if 2 <= p <= n/2 and p not in ps:
            ps.append(p)
    # Look for a pronounced valley in the mean squared lag difference.
    if n >= 32 and len(ps) < 3:
        size = 1 << (2*n-1).bit_length()
        z = np.fft.rfft(x, size)
        k = np.arange(1, n//4+1)
        sq = np.r_[0., np.cumsum(x*x)]
        d = (sq[n-k]+sq[n]-sq[k]-2*np.fft.irfft(z.real**2+z.imag**2, size)[k])/(n-k)
        avg = np.cumsum(d)/k
        ratio = np.maximum(0., d) / (avg + 1e-18)
        p = int(ratio.argmin())+1
        if p > 1 and ratio[p-1] < 1/3 and not any(p % j == 0 for j in ps):
            ps.append(p)
    return ps[:3]


def _sums(x):
    return np.concatenate(([0.], x.cumsum()))


def _mean(s, t, w):
    u = np.empty(len(t))
    u[:w] = s[1:w+1]/(t[:w]+1)
    u[w:] = (s[w+1:]-s[1:-w])/w
    return u


def _season(x, p, t):
    # Normalized geometric average down each column of a cycle matrix.
    a = x.copy()
    b = len(x)//p
    lag, decay = p, .75
    while lag < len(x) and decay > 1e-7:
        a[lag:] += decay*a[:-lag]
        lag *= 2
        decay *= decay
    factor = .25/(1.-.75**np.arange(1,b+2))
    full = a[:p*b].reshape(b, p)
    full *= factor[:-1, None]
    a[p*b:] *= factor[-1]
    s = _sums(a)
    return p, a, s, _mean(s, t, p)


def _states(x, ps):
    n = len(x)
    t = np.arange(n)
    s = _sums(x)
    scales = set(ps)
    w = 1
    while w < n/3:
        scales.add(w)
        w *= 2
    # Telescoping differences. A coefficient of one keeps that detail,
    # zero smooths it away. Compare Haar energies at adjacent scales.
    means = {}
    avg = last = s[1:]/(t+1)
    states, prior, span = [], [], []
    for w in sorted(scales, reverse=True):
        u = x if w == 1 else _mean(s, t, w)
        if w in ps:
            means[w] = u
        states.append(u-last)
        last = u
        j = min(w, max(1, n//6))
        v = s[2*j:]-2*s[j:-j]+s[:-2*j]
        b = s[4*j:]-2*s[2*j:-2*j]+s[:-4*j]
        r = (b@b) * len(v) / (4*(v@v)*len(b)+1.e-16)
        prior.append(min(1., max(0., r-.5)))
        span.append(w)
    # Short AR contrasts capture momentum and anticorrelation.
    for j in (1, 2, 3):
        states.append(x[np.maximum(0,t-j)]-x)
        prior.append(0.)
        span.append(j)
    seasons = [_season(x, p, t) for p in ps]
    for p, a, sa, level in seasons:
        # Previous cycle's estimate for the present phase, also locally averaged.
        for w in sorted({1, max(1, round(p/12))}):
            recent = a if w == 1 else _mean(sa, t, w)
            col = np.zeros(n)
            col[p:] = recent[:-p]-level[:-p]
            states.append(col)
            prior.append(0.)
            span.append(w)
    for p in ps:
        span.extend((1, 1))
        prior.extend((0., 0.))
        if p >= 24:
            span.append(round(p/12))
            prior.append(0.)
    static = np.stack(states, axis=1)

    def design(i, h):
        cols = [static[i]]
        for p, a, sa, level in seasons:
            j = i-(-h % p)
            ok = j >= 0
            j = np.maximum(0, j)
            fast = (x[j]-means[p][i])*ok
            slow = (a[j]-level[i])*ok
            cols.extend((fast[...,None], slow[...,None]))
            if p < 24:
                continue
            # Wrap the ends of a boxcar within the last complete cycle.
            r = p//24
            lo, hi = j-r, j+r+1
            roll = (lo <= i-p)
            back = (hi > i+1)
            total = sa[hi-p*back]-sa[lo+p*roll]+(back | roll)*(p*level[i])
            smooth = (total/(2*r+1)-level[i])*(i>=p-1)
            cols.append(smooth[...,None])
        return np.concatenate(cols, axis=-1), avg[i]
    return design, np.array(prior), np.array(span)


def _fit(X, y, weights, prior, spans, length, h):
    # Batched normal equations for the whole grid of lead times.
    y = y-X@prior
    weights = weights/weights.sum(axis=1, keepdims=True)
    exposure = (1+np.minimum(spans, h))/length
    XT = X.swapaxes(1, 2)
    gram = XT@(X*weights[...,None])
    power = gram.diagonal(axis1=1, axis2=2).copy()
    floor = 1e-14 + 1e-8*(weights*y*y).sum(axis=1, keepdims=True)
    diag = np.arange(len(prior))
    gram[:,diag,diag] += floor + power*(1/y.shape[1]+exposure/4)
    delta = np.linalg.solve(gram, XT@(weights*y)[...,None])
    e = y-(X@delta)[...,0]
    scale2 = (weights*e*e).sum(axis=1, keepdims=True)+floor
    # One Huber reweighting step, retaining some weight on rare events.
    cap = (weights*abs(e)).sum(axis=1, keepdims=True)+1e-8
    w = weights*(.2+.8*cap/np.maximum(cap,abs(e)))
    gram = XT@(X*w[...,None])
    penalty = (floor + power*(1/y.shape[1]+exposure/2)
               + scale2*(2*exposure+1/y.shape[1]))
    gram[:,diag,diag] += penalty
    # One extra block of right hand sides gives tr(H), the effective
    # parameter count of the weighted ridge fit, without forming H.
    rhs = np.concatenate((XT@(w*y)[...,None], gram), axis=2)
    rhs[:,diag,diag+1] -= penalty
    sol = np.linalg.solve(gram, rhs)
    df = sol[:,diag,diag+1].sum(axis=1, keepdims=True)
    delta = sol[:,:,:1]
    return prior+delta[...,0], y-(X@delta)[...,0], df


def _quant(e, weights):
    order = e.argsort()
    w = weights[order]
    return np.interp(_Q*w.sum(), w.cumsum()-.5*w, e[order])


def _forecast(x, seen, steps, ps, sparse):
    n = len(x)
    design, prior, spans = _states(x, ps)
    # Powers of two give similar relative resolution over the full range.
    grid = 1 << np.arange(int(steps[-1]-1).bit_length()+1)
    lead = np.minimum(grid[:,None], max(1, n//3))
    spread = lead//4
    start = n//8+lead+spread
    length = n-start
    count = min(320, int(length.max()))
    u = np.arange(count)
    # Two irrational rotations avoid aliasing cycles when subsampling.
    target = start+((u+(u*((5**.5-1)/2) % 1))*length/count).astype(int)
    d = lead-spread+((u*2**.5 % 1)*(2*spread+1)).astype(int)
    X, base = design(target-d, d)
    y = x[target]
    reliability = .05+.95*seen[target]
    weight = np.exp(2*(target-n)/n)*reliability
    beta, e, df = _fit(X, y-base, weight, prior, spans, length, lead)
    Xf, level = design(np.full(len(steps), n-1), steps)
    right = grid.searchsorted(steps)
    left = np.maximum(0, right-1)
    f = (steps-grid[left])/grid[left]
    coef = beta[left]*(1-f[:,None])+beta[right]*f[:,None]
    fit = level+(coef*Xf).sum(axis=1)
    neff = np.minimum(count, length/lead)*reliability.mean(axis=1, keepdims=True)
    # Scale the empirical spread for estimated parameters and correlated
    # errors. Limit extrapolation of bias from only a few independent runs.
    strength = 1/(1+neff/6)
    q = np.array([_quant(r, w) for r,w in zip(e, weight)])
    center = q[:,4:5]
    inflate = 1 + strength/4 + df/np.minimum(count, length)
    q = center*(1-strength/2)+(q-center)*inflate
    offsets = q[left]*(1-f[:,None])+q[right]*f[:,None]
    if sparse:
        atom = (y == x.min())
        p0 = (atom*weight).sum(axis=1)/weight.sum(axis=1)
        zero = p0[left]*(1-f)+p0[right]*f
    if count >= 96:
        # Estimate conditional offsets in four fitted-level strata.
        loc = y-e
        ids = loc.argsort(axis=1)[:, :count//4*4]
        def group(v):
            return np.take_along_axis(v, ids, axis=1).reshape(len(grid),4,-1)
        knots = group(loc).mean(axis=-1)
        err = group(e)+sparse*(group(loc)-knots[...,None])
        curves = np.sort(err, axis=-1)[...,np.minimum(err.shape[-1]-1,
                                                      (_Q*err.shape[-1]).astype(int))]
        mass = neff/(neff+12)*(count-96)/(count-96+4*48)
        if sparse:
            conditional = group(atom).mean(axis=-1)
        for row, mix in ((left,1-f), (right,f)):
            k = knots[row]
            j = np.clip((fit[:,None] > k).sum(axis=1)-1, 0, 2)
            a = knots[row,j]
            frac = np.clip((fit-a)/(knots[row,j+1]-a+1e-14),0,1)[:,None]
            local = curves[row,j]*(1-frac)+curves[row,j+1]*frac
            offsets += (mix[:,None]*mass[row])*(local-q[row])
            if sparse:
                local_zero = (conditional[row,j]*(1-frac[:,0])
                              + conditional[row,j+1]*frac[:,0])
                zero += mix*mass[row,0]*(local_zero-p0[row])
    pred = fit[:,None]+offsets
    if sparse:
        # Snap lower quantiles to the atom, but let a high predicted
        # level override the base rate (for instance a peak season).
        low = x.min()
        size = (x[x > low]-low).mean()
        zero = np.minimum(zero, 1-(fit-low)/size)
        pred[_Q <= zero[:,None]] = low
    return pred.T


def predict(y, H, m, freq):
    """Return rows of marginal deciles, starting one step after the input."""
    with np.errstate(all="ignore"):
        return _predict(np.asarray(y, dtype=float), int(H), m, freq)


def _predict(y, H, m, freq):
    valid = np.flatnonzero(np.isfinite(y))
    if not len(valid):
        return np.zeros((9, H))
    obs = y[valid]
    lo, hi = obs.min(), obs.max()
    if lo == hi:
        return np.full((9, H), lo)
    n = valid[-1]-valid[0]+1
    steps = len(y)-valid[-1]+np.arange(H)
    sign = -1. if hi <= 0 else 1.
    peak = max(abs(lo), abs(hi))
    integer = (peak < 2**52 and np.all(obs == np.rint(obs)))
    # Normalize by a high order statistic before subtracting or squaring.
    # 16 leaves room for a median of magnitude 1 plus 6 radii of size 2.
    k = len(obs)-1-(len(obs)+63)//64
    unit = np.partition(abs(obs), k)[k] or peak
    z = np.clip(sign*obs/unit, -16., 16.)
    med = np.median(z)
    ad = abs(z-med)
    radius = np.partition(ad, k)[k]
    if radius == 0 and len(obs) >= 10 and np.count_nonzero(ad) == 1:
        return np.full((9, H), obs[np.argmin(ad)])
    if radius > 0:
        z = np.clip(z, med-6*radius, med+6*radius)
    nonnegative = z.min() >= 0
    sparse = min(1., 2*np.mean(z == 0)) if nonnegative else 0.
    # Shifted root stabilizes level-dependent dispersion, but is almost
    # linear when fluctuations are small compared with the level.
    if nonnegative:
        shift = .1*np.mean(z)
        z = np.sqrt(z+shift)
    location = np.median(z)
    scale = np.max(abs(z-location))
    if scale == 0:
        return np.full((9, H), obs[-1])
    t = np.arange(n)
    x = np.interp(t, valid-valid[0], (z-location)/scale)
    seen = np.isfinite(y[valid[0]:valid[-1]+1])
    if n < 6 or len(valid) < 4:
        out = _quant(x[seen], np.ones(len(valid)))[:, None]+np.zeros((1, H))
    else:
        ps = _periods(x, m, freq)
        out = _forecast(x, seen, steps, ps, sparse)
    # Bound extrapolation relative to the observed range.
    width = x.max()-x.min()
    out = np.clip(out, x.min()-width, x.max()+width)*scale+location
    if nonnegative:
        out = np.maximum(0., np.maximum(out, 0.)**2-shift)
        out[out < shift*1e-14] = 0.
    if sign < 0:
        out = -out[::-1]
    out = np.nan_to_num(out*unit, nan=obs[-1])
    if integer:
        out = np.rint(out)
    return np.maximum.accumulate(out, axis=0)
