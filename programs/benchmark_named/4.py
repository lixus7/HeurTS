import numpy as np


def _periods(x, m, freq):
    n = len(x)
    s = str(freq).split('-')[0].lower()
    unit = s.lstrip('0123456789')
    step = max(1, int(s[:len(s)-len(unit)] or 1))
    scale = dict(s=1, sec=1, t=60, min=60, h=3600, d=86400).get(unit)
    if scale:
        cand = [3600, 86400, 604800, 365*86400]
    else:
        scale = 1
        cand = {'w': [52], 'b': [5, 260], 'm': [12], 'me': [12], 'ms': [12],
                'q': [4], 'qe': [4], 'qs': [4]}.get(unit, [])
    ps = []
    for p in [m] + [round(a/(step*scale)) for a in cand]:
        if 2 <= p <= 2*n//3 and p not in ps:
            ps.append(int(p))

    # Detect an additional repeating waveform after suppressing slow drift.
    if n >= 64:
        x = x[-2048:]
        n = len(x)
        a = x - _mean(_sum(x), np.arange(n), 32)
        a -= a.mean()
        f = np.fft.rfft(a, 1 << (2*n-1).bit_length())
        r = np.fft.irfft(f*f.conj())[:n//2+1]
        r /= max(r[0], 1e-15)
        p = np.arange(2, n//4+1)
        score = (r[p] + r[2*p])/2 - np.maximum(0, r[p//2])
        score[(r[p]<r[p-1]) | (r[p]<r[p+1])] = 0
        for period in ps:
            score[p % period == 0] = 0
        if score.max() > .3:
            ps.append(int(p[score.argmax()]))
    return ps


def _sum(x):
    return np.concatenate(([0.], np.cumsum(x)))


def _mean(c, i, width):
    end = i+1
    start = np.maximum(end-width, 0)
    return (c[end]-c[start])/(end-start)


def _design(x, i, h, ps):
    # Each row uses only data up to and including i. Predict changes from x[i].
    n = len(x)
    c = _sum(x)
    last = x[i]
    cols = [np.ones(len(i)), last-x[np.maximum(i-1, 0)],
            last-x[np.maximum(i-h, 0)]]
    av = {1:last}
    w = 4
    while w <= n:
        av[w] = _mean(c, i, w)
        cols.append(av[w]-av[w//4])
        w *= 4

    for p in ps:
        lag = ((h+p-1)//p)*p
        j = i+h-lag
        valid = i+1 >= p
        level = _mean(c, i, p)
        # Last cycle, seasonal change, and average over recent complete cycles.
        cols.append(np.where(valid, x[j]-level, 0.))
        cols.append(np.where(i>=lag, x[j]-x[np.maximum(i-lag, 0)], 0.))
        if p not in av:
            near = min(av, key=lambda w: max(p/w, w/p))
            cols.append(level-av[near])
        k = np.clip((i+1)//p, 1, 8)
        u = np.zeros(((n+p-1)//p, p))
        u.flat[:n] = x
        u = np.concatenate((np.zeros(p), u.cumsum(axis=0).ravel()))
        profile = (u[j+p]-u[j+p-k*p])/k
        cols.append(np.where(valid, profile-_mean(c, i, k*p), 0.))
        # Average nearby phases, wrapping the window within the past cycle.
        b = p//32
        if b:
            lo, hi = j-b, j+b+1
            left, right = np.maximum(i+1-p, 0), i+1
            total = c[np.minimum(hi, right)]-c[np.maximum(lo, left)]
            total += c[right]-c[np.minimum(right, lo+p)]
            total += c[np.maximum(left, hi-p)]-c[left]
            cols.append(np.where(valid, total/(2*b+1)-level, 0.))
    return np.array(cols)


def _fit(X, d, weight, lead, sparse):
    # Solve all lead bands together. X has axes band, feature, sample.
    w = weight / weight.sum(1, keepdims=True)
    var = (w*d*d).sum(1) + 1e-14
    N = d.shape[1]
    lam = 2/N
    for it in range(2 if sparse else 3):
        A = X * w[:, None]
        G = A @ X.swapaxes(1, 2)
        if it == 0:
            energy = G.diagonal(axis1=1, axis2=2).copy()
            diag = energy + .25*var[:, None]
            diag[:, 0] *= 4
            penalty = lam*diag
        G.reshape(len(lead), -1)[:, ::X.shape[1]+1] += penalty
        coef = np.linalg.solve(G, A @ d[:, :, None])
        e = d-(coef.transpose(0, 2, 1) @ X)[:, 0]
        if it == 0:
            mse = (w*e*e).sum(1) + 1e-14
            rho = (w[:, 1:]*e[:, 1:]*e[:, :-1]).sum(1)/mse
            dep = np.clip((1+rho)/np.maximum(.05, 1-rho), 1., lead)
            # Shrink a weak effect more if its energy is below the noise
            # expected for one coefficient, allowing for dependent errors.
            noise = (mse*dep/N)[:, None]
            signal = coef[:, :, 0]**2 * energy
            penalty = diag*(lam*dep*np.clip(mse/var,.001, 1.))[:, None]
            penalty += energy*noise/(noise+signal)
        if not sparse and it < 2:
            # Smoothed absolute loss, with decreasing smoothing.
            eps = abs(e).mean(1, keepdims=True)/(2*4**it) + 1e-8
            w = weight / np.sqrt(e*e + eps*eps)
            w /= w.sum(1, keepdims=True)
    return coef[:, :, 0], e


def _quantiles(fit, err, weight, pred, band, noise, sparse):
    # Conditional CDF at knots in fitted-level space.
    B, N = fit.shape
    rows = np.arange(B)[:, None]
    order = np.argsort(err)
    v = err[rows, order]
    f = fit[rows, order]
    grid = np.sort(f)[:, np.linspace(0, N-1, 9).round().astype(int)]
    bw = np.diff(grid, axis=1)
    # Use the larger adjacent gap at an interior knot.
    bw = np.column_stack((bw[:, 0], np.maximum(bw[:, 1:], bw[:, :-1]), bw[:, -1]))
    bw = np.maximum(.5*noise+1e-8, np.minimum(bw, .5*fit.std(1, keepdims=True)))
    z = (grid[:, :, None]-f[:, None])/bw[:, :, None]
    kernel = 1/(1+(z*z)**2)
    if not sparse:
        kernel += 4/N  # regularize thin tails with the marginal error law
    cdf = (weight[rows, order][:, None]*kernel).cumsum(axis=2)
    cdf /= cdf[:, :, -1:].copy()
    # Offsets turn the per-row searches into a single binary search.
    offset = np.arange(B*9)[:, None]*2
    ix = np.searchsorted((cdf.reshape(-1, N)+offset).ravel(),
                         offset+np.arange(1, 10)*.1)
    table = v[rows[:, None], ix.reshape(B, 9, 9)%N]
    # Linear interpolation over the two neighboring lead bands and knots.
    b = np.minimum(band.astype(int)[None, :]+np.arange(2)[:, None], B-1)
    p = pred[b, np.arange(len(band))]
    j = (grid[b] < p[:, :, None]).sum(2).clip(1, 8)
    left = grid[b, j-1]
    t = ((p-left)/np.maximum(1e-12, grid[b, j]-left)).clip(0, 1)
    q = (1-t[:, :, None])*table[b, j-1]+t[:, :, None]*table[b, j]
    return q, p


def _predict(x, obs, H, gap, ps, sparse):
    # Forecast past any trailing missing observations.
    n = len(x)
    leads = np.arange(gap+1, gap+H+1)
    limit = min(leads[-1], max(1, n//4), obs[len(obs)//2])
    centers = [1]
    while centers[-1]*3 < limit:
        centers.append(centers[-1]*3)
    if limit > 1:
        if len(centers) > 1 and limit < centers[-1]*1.5:
            centers.pop()
        centers.append(limit)
    B = len(centers)
    a = np.array(centers)[:, None]
    # Stratify by observed target date, jitter the lead within its band.
    rng = np.random.default_rng(0)
    start = np.searchsorted(obs, a)
    N = min(256, len(obs)-start[-1, 0])
    ix = start + ((np.arange(N)+rng.random((B, N)))*((len(obs)-start)/N)).astype(int)
    target = obs[ix]
    step = np.minimum(target, (a*(.5+rng.random((B, N)))+.5).astype(int))
    origin = target-step
    if len(obs) < n:
        origin = obs[np.searchsorted(obs, origin, side='right')-1]
        step = target-origin
    i = np.concatenate((origin.ravel(), np.full(H, n-1)))
    h = np.concatenate((step.ravel(), leads))
    X = _design(x, i, h, ps)
    blocks = X[:, :-H].reshape(len(X), B, N)
    Xtrain = np.ascontiguousarray(blocks.swapaxes(0, 1))
    y = x[target]
    # Halve the weight for every half-history of age.
    weight = np.exp2(2*(target-n)/n)
    coef, e = _fit(Xtrain, y-x[origin], weight, a[:, 0], sparse)
    pred = x[-1]+coef @ X[:, -H:]
    band = np.interp(leads, centers, np.arange(B))
    noise = abs(e).mean(1, keepdims=True)
    if sparse:
        # Estimate the distribution of outcomes directly to preserve atoms.
        q, _ = _quantiles(y-e, y, weight, pred, band, noise, True)
    else:
        # Recent roughness controls how far to transport historical errors.
        rough = _sum(np.abs(np.diff(x, prepend=x[0])))
        amp = np.sqrt(_mean(rough, i, np.maximum(32, 2*h)) + rough[-1]/n/4 + 1e-12)
        amp /= np.sqrt(rough[-1]/n+1e-12)
        amp = amp.clip(.25, 4)
        err = e/amp[:-H].reshape(B, N)
        q, p = _quantiles(y-e, err, weight, pred, band, noise, False)
        spread = 1+len(X)/(N+2*len(X))
        med = q[:, :, 4:5]
        q = p[:, :, None] + amp[None, -H:, None] * (med + spread*(q-med))
    t = band % 1
    return (1-t)*q[0].T+t*q[1].T


def predict(y, H, m, freq):
    """Return nine ordered marginal quantiles, with one column per lead."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs):
        return np.zeros((9, H))
    a = y[obs]
    if a.min() == a.max():
        return np.full((9, H), a[0])
    gap = len(y)-1-obs[-1]
    obs = obs - obs[0]
    n = obs[-1]+1
    # Clip on a scale that survives an isolated floating-point extreme.
    scale = np.max(abs(a))
    runner = np.partition(abs(a), -2)[-2]
    if 0 < runner < scale/8:
        scale = runner*8
    z = a.clip(-scale, scale)/scale
    mid = np.median(z)
    z -= mid
    size = abs(z)
    k = max(2, len(z)//200)
    bound = np.partition(size, -k)[-k]
    if bound == 0:
        bound = size.max()
    unit = min(size.max(), 8*bound)
    z = z.clip(-unit, unit)/unit
    x = z if n==len(obs) else np.interp(np.arange(n), obs, z)
    sparse = np.mean(z == 0) >= .25
    if len(obs) < 6:
        q = np.quantile(z, np.arange(1, 10)*.1)[:, None] + z[-1]/2
        q = np.repeat(q, H, axis=1)
    else:
        ps = _periods(x, m, freq)
        q = _predict(x, obs, H, gap, ps, sparse)
    span = x.max()-x.min()
    q = q.clip(x.min()-.5*span, x.max()+.5*span)*unit+mid
    if a.min() >= 0:
        q = np.maximum(q, 0.)
    if a.max() <= 0:
        q = np.minimum(q, 0.)
    with np.errstate(over='ignore'):
        q = q*scale
    if np.all(a == np.rint(a)):
        q = np.rint(q)
    return np.maximum.accumulate(np.nan_to_num(q, copy=False), axis=0)
