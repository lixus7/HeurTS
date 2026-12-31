"""Direct multi-horizon forecasting with rolling-origin calibration."""
import numpy as np


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = max(1, int(f[:len(f)-len(unit)] or 1))
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24}.get(unit)
    if day:
        cal = [day, day*7]
    else:
        cal = {'D': [7, 365], 'B': [5, 260], 'W': [52],
               'M': [12], 'Q': [4]}.get(unit[:1], [])
    ps = []
    for p in [int(m)] + [round(k/step) for k in cal]:
        if 2 <= p <= n//2 and p not in ps:
            ps.append(p)

    # Search for a repeated waveform using the mean squared lag difference
    # relative to the mean for all shorter lags.
    if n >= 32 and len(ps) < 3:
        z = x - x.mean()
        a = np.fft.rfft(z, 1 << (2*n-1).bit_length())
        k = np.arange(1, n//4+1)
        s = np.r_[0., (z*z).cumsum()]
        d = (s[-1]-s[k]+s[n-k]-2*np.fft.irfft(a*a.conj())[k])/(n-k)
        d = np.maximum(0., d)
        score = (k*d + 1e-24)/(d.cumsum() + 1e-24)
        p = 1 + score.argmin()
        if p > 1 and score[p-1] < .5 and p not in ps:
            ps.append(p)
    return ps


def _origins(n, start, length, obs):
    # Log-spaced horizon groups, stratified time origins. Two irrational
    # rotations break ties to calendar phases without global random state.
    grid = np.linspace(0, np.log(length), 1+int(np.ceil(np.log(length)/np.log(3))))
    i = np.arange(160)
    rotation = (5**.5-1)/2
    h = np.exp(grid[:, None] + np.log(3)*((i*rotation)%1-.5))
    h = np.clip(np.rint(h), 1, length).astype(int)
    u = (i + (.5+i*(2**.5-1))%1)/len(i)
    t = start + (u*(n-start+1-h)).astype(int)
    w = (t/n)*(obs[t-1] & obs[t+h-1])
    if not w.all():
        ok = w.any(axis=1)
        return t[ok], h[ok], w[ok]
    return t, h, w


def _forecasts(x, t, h, ps):
    """Candidate predictions. Row i has access to the prefix x[:t[i]]."""
    n = len(x)
    nonnegative = x.min() >= 0

    def sums(v):
        s = np.empty(len(v)+1)
        s[0] = 0
        np.cumsum(v, out=s[1:])
        return s

    def avg(s, t, w):
        j = np.maximum(t-w, 0)
        return (s[t]-s[j]) / np.maximum(1, t-j)

    s = sums(x)
    last = x[t-1]
    cols = [last, avg(s, t, 4), avg(s, t, 16), avg(s, t, 128)]
    prior = [2., 1., 1., 1.]
    if 4*np.count_nonzero(x==0) >= n:
        cols.append(np.zeros_like(last))
        prior.append(1.)
    if n > 256:
        cols.append(s[t]/t)
        prior.append(1.)
    cols.append(last+(last-x[t-2])*3*h/(2+h))
    prior.append(.5)
    for window in (4, np.maximum(max(ps, default=16), 2*h)):
        k = np.minimum(t//2, window)
        a = avg(s, t, k)
        slope = (a-avg(s, t-k, k))/k
        cols.append(a+slope*((k-1)*.5 + h/(1+h/(2*k))))
        prior.append(.5)

    for p in ps:
        # The most recent matching phase, and up to eight previous cycles.
        j = t-p+(h-1)%p
        a = np.zeros(((n+p-1)//p, p))
        a.flat[:n] = x
        a = a.cumsum(axis=0)
        a[8:] -= a[:-8]
        a /= np.minimum(8, np.arange(1, len(a)+1))[:, None]
        phase = a.ravel()[:n]
        base = phase[j]
        bias = sums(x[p:]-phase[:-p])
        level = avg(bias, t-p, p)
        cols.extend([x[j], base, base+level, base+avg(bias, t-p, 3)])
        prior.extend([1., 1., 1., 1.])
        if nonnegative:
            # Preserve the shape when the whole cycle grows or shrinks.
            recent = avg(s, t, p)
            ratio = recent/np.maximum(1e-12, recent-level)
            cols.append(base*np.clip(ratio, .5, 2.))
            prior.append(1.)
        if p < h.max():
            # Mean age of the observations in the seasonal profile. Its
            # level correction also estimates drift per complete cycle.
            age = .5*(1+np.minimum(8, t//p))
            ahead = (h-1)//p
            cols.append(base+level*(1+ahead/(age+.5*ahead)))
            prior.append(.5)
        r = p//40
        if r:
            end = t-p+1+(h-1+r)%p
            cols.append(avg(sums(phase), end, 2*r+1))
            prior.append(1.)
    return np.asarray(cols).T, np.array(prior)


def _fit(errors, w, prior, strength):
    # Scale by validation MAE and regularize toward inverse-error weights.
    # The second right-hand side enforces a unit sum via a Lagrange multiplier.
    mae = np.einsum('ij,ijk->ik', w, np.abs(errors)) + 1e-12
    scale = (mae + mae.min(axis=1, keepdims=True))*.5
    d = scale.min(axis=1, keepdims=True)/scale
    e = errors/scale[:, None, :]
    a = prior*d**6
    a /= a.sum(axis=1, keepdims=True)
    b = a/d
    rhs = np.stack((strength[:, None]*b, d), axis=-1)
    ridge = strength[:, None, None]*np.eye(len(prior))
    for _ in range(3):
        r = np.einsum('ijk,ik->ij', e, b)
        wt = w / np.maximum(.25, np.abs(r))
        gram = e.swapaxes(1, 2) @ (wt[:, :, None]*e)
        sol = np.linalg.solve(gram+ridge, rhs)
        u, v = sol[:, :, 0], sol[:, :, 1]
        b = u + v*((1.-(d*u).sum(1))/(d*v).sum(1))[:, None]
    c = b*d
    # Bound leverage when the experts have been nearly collinear.
    return a + (c-a)/np.maximum(1., -np.minimum(0., c).sum(1)*3)[:, None]


def _bands(f, y, w, strength, intermittent):
    # Smooth empirical conditional residual distributions toward the
    # marginal distribution when few independent errors are available.
    q = np.arange(1, 10)/10
    order = f.argsort(1)
    row = np.arange(len(f))[:, None]
    a = w[row, order]
    ranks = a.cumsum(1)-.5*a
    centers = np.linspace(.05, .95, 5)
    levels = np.array([np.interp(centers, r[m], z[m])
                       for r, z, m in zip(ranks, f[row, order], a>0)])
    rank = np.empty_like(w)
    rank[row, order] = ranks
    e = y-f
    order = e.argsort(1)
    r = rank[row, order]
    cond = 1/(1+(6*(r[:, None, :]-centers[:, None]))**2)**2
    weights = np.concatenate((np.ones_like(cond[:, :1]), cond), axis=1)
    weights *= w[row, order][:, None, :]
    # Invert all weighted empirical CDFs in one search. Integer offsets
    # put the probability ranges of different CDFs next to one another.
    cdf = weights.cumsum(axis=2)
    size = cdf[:, :, -1].copy()
    offset = np.arange(size.size).reshape(size.shape+(1,))
    cdf /= size[:, :, None]
    cdf += offset
    idx = np.searchsorted(cdf.ravel(), offset+q) % e.shape[1]
    err = e[row, order]
    bands = err[row[:, None], idx]
    base = bands[:, :1]
    adj = (bands[:, 1:]-base)/(1+6*strength[:, None, None])
    bands = base+adj
    if not intermittent:
        # A long run of overlapping errors can resemble a persistent
        # offset. Shrink that offset without shrinking the spread.
        bands -= base[:, :, 4:5]*(strength/(1+strength))[:, None, None]
    else:
        # Put the atom at exactly zero instead of smearing it across
        # residuals from forecasts of slightly different sizes.
        zero = (y[row, order]==0)[:, None, :]
        prob = (weights[:, 1:]*zero).sum(axis=2)/size[:, 1:]
        floor = -levels[:, :, None]
        bands = np.where(q<=prob[:, :, None], floor, np.maximum(floor, bands))
    return levels, bands


def _combine(lead, grid, pred, levels, bands):
    # Interpolate in forecast level and log lead time.
    rows = np.arange(len(lead))

    def at(i):
        f = pred[rows, i]
        knots = levels[i]
        j = np.clip((knots<f[:, None]).sum(axis=1), 1, knots.shape[1]-1)
        low = knots[rows, j-1]
        a = np.clip((f-low)/np.maximum(knots[rows, j]-low, 1e-12), 0, 1)
        return f[:, None]+bands[i, j-1]*(1-a[:, None])+bands[i, j]*a[:, None]

    log_lead = np.log(lead)
    j = np.searchsorted(grid, log_lead)
    a, b = np.maximum(0, j-1), np.minimum(j, len(grid)-1)
    u = np.clip((log_lead-grid[a])/np.maximum(1e-12, grid[b]-grid[a]), 0, 1)
    out = at(a)*(1-u[:, None])+at(b)*u[:, None]
    # Beyond observed leads, interpolate between constant and random-walk spread.
    extra = np.minimum(2., np.exp(.25*np.maximum(0, log_lead-grid[-1])))
    return (out+(out-out[:, 4:5])*(extra-1)[:, None]).T


def predict(y, H, m, freq):
    """Return rows for probabilities 0.1, ..., 0.9 and columns for leads 1..H."""
    y = np.asarray(y, dtype=float)
    idx = np.flatnonzero(np.isfinite(y))
    if not len(idx):
        return np.zeros((9, H))
    vals = y[idx]
    if vals.max() == vals.min():
        return np.full((9, H), vals[0])
    gap = len(y)-1-idx[-1]
    idx -= idx[0]
    n = idx[-1].item()+1
    nonzero = np.abs(vals[vals!=0])
    k = (len(nonzero)-1)//2
    mag = np.partition(nonzero, k)[k]
    with np.errstate(over='ignore', under='ignore'):
        raw = np.arcsinh(.5*np.clip(vals/mag, -1e100, 1e100))
    mid = np.median(raw)
    dev = np.abs(raw-mid)
    nz = dev[dev>0]
    if not len(nz):
        return np.full((9, H), vals[-1])
    if len(nz)==1 and len(vals)>10:
        # A single exception on a constant background has mass below .1.
        return np.full((9, H), vals[dev==0][0])

    k = int(.95*(len(nz)-1))
    radius = 4*np.partition(nz, k)[k]
    # Preserve sustained level changes, clip isolated excursions.
    cap = np.full_like(dev, radius)
    np.maximum(cap[1:], dev[:-1], out=cap[1:])
    np.maximum(cap[:-1], dev[1:], out=cap[:-1])
    x = np.clip(raw, mid-cap, mid+cap)
    obs = np.ones(n, bool)
    target = raw
    if len(idx) < n:
        x = np.interp(np.arange(n), idx, x)
        obs.fill(False)
        obs[idx] = True
        target = np.zeros(n)
        target[idx] = raw

    # Reserve a prefix for initialization, and at least half the remaining
    # span for varying the cutoff at the longest calibration horizon.
    ps = _periods(x, m, freq)
    start = max(2, n//4, min(n//2, 2*max(ps, default=1)))
    limit = min(H+gap, (n-start)//2)
    if limit:
        t, h, w = _origins(n, start, limit, obs)
    if not limit or not len(t):
        out = np.sort(vals)[np.arange(1, 10)*len(vals)//10]
        return np.repeat(out[:, None], H, axis=1)

    lead = np.arange(1, H+1)+gap
    origins = np.concatenate((t.ravel(), np.full(H, n)))
    horizons = np.concatenate((h.ravel(), lead))
    design, prior = _forecasts(x, origins, horizons, ps)
    train = design[:-H].reshape(*t.shape, -1)
    w /= w.sum(axis=1, keepdims=True)
    grid = np.sum(np.log(h)*w, axis=1)
    # Overlapping horizons and uneven weights both reduce effective sample size.
    strength = (np.exp(grid)/(n-start)+(w*w).sum(1))**.5
    errors = x[t+h-1, None]-train
    c = _fit(errors, w, prior, strength)
    f = np.einsum('ijk,ik->ij', train, c)
    intermittent = vals.min()==0 and len(nonzero)*4<=len(vals)*3
    levels, bands = _bands(f, target[t+h-1], w, strength, intermittent)
    order = grid.argsort()
    out = _combine(lead, grid[order], design[-H:]@c[order].T, levels[order], bands[order])

    span = min(1., np.ptp(x))
    out = np.clip(out, raw.min()-span, raw.max()+span)
    lim = np.finfo(float).max
    with np.errstate(over='ignore', under='ignore'):
        out = np.clip(2*np.sinh(out)*mag, 0. if vals.min()>=0 else -lim,
                      0. if vals.max()<=0 else lim)
    if np.all(vals==np.rint(vals)):
        out = np.rint(out)
        if vals.min()==0 and vals.max()==1:
            out = np.minimum(1., out)
    return np.sort(out, axis=0)
