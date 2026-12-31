import numpy as np

_Q = np.arange(1, 10) / 10


def _periods(x, m, freq):
    n = x.size
    s = str(freq).upper().split('-')[0]
    k = s.lstrip('0123456789')
    step = max(1, int(s[:len(s)-len(k)] or 1))
    cycles = ()
    if k in ('S', 'SEC'):
        cycles = (60, 3600, 86400)
    elif k in ('T', 'MIN'):
        cycles = (60, 1440, 10080)
    elif k in ('H', 'HR'):
        cycles = (24, 168, 8760)
    elif k in ('D', 'B'):
        cycles = (5, 260) if k == 'B' else (7, 365)
    elif k == 'W':
        cycles = (52,)
    elif k.startswith('M'):
        cycles = (12,)
    elif k.startswith('Q'):
        cycles = (4,)
    ps = []
    for p in [int(m)] + [c // step for c in cycles if c % step == 0]:
        if 2 <= p <= n // 2 and p not in ps:
            ps.append(p)

    # Search for a prominent extra peak after removing slow level changes.
    if n >= 64 and len(ps) < 3:
        w = min(n // 4, 256)
        z = x[w:] - (np.cumsum(x[w:] - x[:-w]) + x[:w].sum()) / w
        z -= z.mean()
        f = np.fft.rfft(z, 1 << (2*n-1).bit_length())
        r = np.fft.irfft(f.real**2 + f.imag**2)[:n//2+1]
        r /= r[0] + 1e-15
        p = np.arange(2, n // 4 + 1)
        d = np.maximum(p // 4, 1)
        score = np.minimum(r[p], r[p] - (r[p-d]+r[p+d])/2)
        peak = (r[p] >= r[p-1]) & (r[p] > r[p+1])
        score[~peak] = 0
        if score.max() > .3:
            a = int(p[np.argmax(score >= .8*score.max())])
            if a not in ps:
                ps.append(a)
    # Compare energy in the mean profile with that of uncorrelated cycles.
    # With no shared pattern the ratio is near 1 (p-1 phase contrasts).
    keep = []
    for p in ps:
        blocks = x[n % p:].reshape(-1, p)
        z = blocks - blocks.mean(axis=1, keepdims=True)
        total = z.sum(axis=0)
        if total @ total > (1 + np.sqrt(2/(p-1))) * np.sum(z*z):
            keep.append(p)
    return keep[:3]


def _features(x, t, h, ps):
    # t is the exclusive right endpoint of every history.
    n = len(x)
    cs = np.r_[0., np.cumsum(x)]
    last = x[t-1]
    X, memory = [], []

    def add(v, length):
        X.append(v)
        memory.append(length)

    def avg(w):
        w = np.minimum(t, w)
        return (cs[t]-cs[t-w])/w

    add(last-x[np.maximum(t-2, 0)], 1)
    prev = last
    w = 4
    while w <= max(16, n):
        level = avg(w)
        add(level-prev, w)
        prev = level
        w *= 4

    # A damped linear extrapolation from two adjacent blocks.
    w = np.maximum(1, np.minimum(np.minimum(2*h, n//6), t//2))
    trend = (cs[t]-2*cs[t-w]+cs[np.maximum(t-2*w, 0)])/w
    add(np.where(t >= 2, trend*np.minimum(h/w, 1.5), 0.), n)
    trend_id = len(X)-1

    for p in ps:
        # The most recent complete cycle, and up to eight complete repeats.
        j = t-p+(h-1) % p
        ok = t >= p
        j = np.maximum(j, 0)
        add(np.where(ok, x[j]-last, 0.), p)
        b = np.pad(x, (0, -n % p)).reshape(-1, p).cumsum(axis=0).ravel()
        b = np.r_[np.zeros(p), b]
        count = np.maximum(1, np.minimum(t//p, 8))
        width = count*p

        def phase(i):
            return (b[i+p] - b[np.maximum(0, i+p-width)]) / count

        profile = phase(j)
        add(np.where(ok, profile-avg(width), 0.), p)
        add(np.where(ok, profile-phase(t-1), 0.), p)
        # Recent level change relative to the same phases one cycle ago.
        w = max(1, p//8)
        u = np.maximum(w, t-p)
        add(np.where(t >= p+w, avg(w)-(cs[u]-cs[u-w])/w, 0.), p)
        if p >= 24:
            radius = max(1, p//48)
            end = j+radius+1
            end -= p*(end > t)
            size = 2*radius+1
            smooth = (cs[np.maximum(end, 0)]-cs[np.maximum(end-size, 0)])/size
            add(np.where(ok & (end >= size), smooth-avg(p), 0.), p)

    # Partial pooling of recent short-term variability with the whole history.
    dif = np.r_[0., np.cumsum(np.abs(np.diff(x)))]
    w = np.minimum(t-1, np.maximum(32, 2*h))
    vol = (dif[t-1]-dif[t-1-w])/np.maximum(w, 1)
    scale = np.sqrt(.25 + vol/(dif[-1]/(n-1)+1e-12))
    return last, np.array(X), np.array(memory), trend_id, scale


def _fit(X, y, weight, penalty, sparse):
    # Batched reweighted ridge. The prior prediction is subtracted in y.
    w = weight
    dim = X.shape[1]
    s = (w*np.abs(y)).sum(1)
    for step in range(3):
        A = X*w[:, None, :]
        G = A @ X.swapaxes(1, 2)
        diagonal = G.reshape(len(y), -1)[:, ::dim+1]
        var = s[:, None]**2
        diagonal += penalty*(np.minimum(diagonal, 4*var)+var) + 1e-11
        coef = np.linalg.solve(G, A @ y[..., None])[..., 0]
        err = y - (coef[:, None, :] @ X)[:, 0]
        if step < 2:
            s = (weight*np.abs(err)).sum(1)
            cutoff = (1 if sparse else .5**(step+1))*s
            w = weight / np.sqrt(err**2 + (cutoff[:, None]+1e-9)**2)
            w /= w.sum(1, keepdims=True)
    return coef, err


def _quantiles(y, e, vol, w, pred, vf, sparse, a, n, df, k):
    # k gives the two neighboring horizon models for each future point.
    r = e/vol
    z = y-e
    rows = np.arange(len(a))[:, None]
    order = r.argsort(axis=1)
    weights = w[rows, order]
    cdf = weights.cumsum(axis=1) - weights/2
    g = np.array([np.interp(_Q, c, values)
                  for c, values in zip(cdf, r[rows, order])])
    q = g[k]
    size = y.shape[1]
    bins = size//64
    if sparse:
        zero = (w*(y == 0)).sum(1)[k]
    if bins >= 2:
        width = size//bins
        ix = z.argsort(axis=1)[:, :width*bins].reshape(len(a), bins, width)
        centers = z[rows[:, :, None], ix].mean(axis=2)
        local = np.sort(r[rows[:, :, None], ix], axis=2)
        local = local[:, :, np.rint((width-1)*_Q).astype(int)]
        spread = np.std(z, axis=1)
        mix = .8*spread/(spread+.25*np.mean(np.abs(e), axis=1)+1e-10)
        right = np.clip((pred[..., None] > centers[k]).sum(-1), 1, bins-1)
        left = right-1
        f = np.clip((pred-centers[k, left]) /
                    (centers[k, right]-centers[k, left]+1e-12), 0, 1)
        cond = local[k, left]*(1-f[..., None]) + local[k, right]*f[..., None]
        q += mix[k, None]*(cond-q)
        if sparse:
            p = (y[rows[:, :, None], ix] == 0).mean(axis=2)
            zero += mix[k]*(p[k, left]*(1-f)+p[k, right]*f-zero)

    # Shrink the bias correction and allow for estimation uncertainty.
    widen = 1 + np.minimum(.25, df/size + a/n)
    mid = q[..., 4:5]
    q = mid/(1+4*a[k, None]/n) + widen[k, None]*(q-mid)
    out = pred[..., None] + vf[None, :, None]*q
    if sparse:
        out = np.where(_Q <= zero[..., None], 0., np.maximum(out, 0.))
    return out


def _forecast(x, observed, leads, ps, sparse):
    n = len(x)
    top = min(leads[-1], max(1, n//3))
    anchors = [1]
    while anchors[-1] < top:
        a = int(round(2.5*anchors[-1]))
        anchors.append(top if top < 1.25*a else a)
    a = np.asarray(anchors)

    # Stratified target indices, with incommensurate rotations for the
    # within-stratum offset and the lead. Keep real, observed targets only.
    lo = np.maximum(1, np.rint(.6*a).astype(int))
    hi = np.rint(1.4*a).astype(int)
    warm = max(1, min(n//4, max([8]+ps)))
    start = np.searchsorted(observed, warm+hi-1)
    size = min(384, len(observed)-start[0])
    j = np.arange(size)
    u = (j+(j*np.sqrt(2)) % 1)/size
    ix = observed[-1 - ((len(observed)-start[:, None])*u).astype(int)]
    rotation = (j*((np.sqrt(5)-1)/2) + .5) % 1
    h = lo[:, None] + ((hi-lo+1)[:, None]*rotation).astype(int)
    origin = ix+1-h
    if len(observed) < n:
        # Interpolation up to a real observation only uses known endpoints.
        origin = observed[np.searchsorted(observed, origin)-1]+1
        h = ix+1-origin
    t = np.concatenate((origin.ravel(), np.full_like(leads, n)))
    h = np.concatenate((h.ravel(), leads))
    last, X, memory, trend, vol = _features(x, t, h, ps)
    if sparse:
        vol[:] = 1.
    lag = min(4, n-1)
    rough = min(1., (np.mean(np.abs(np.diff(x))) /
                      (np.mean(np.abs(x[lag:]-x[:-lag]))+1e-10))**2)
    base = last + rough*(.85*X[1]+.5*X[2]) + .25*(1-rough)*X[trend]
    weight = (1+(n-1-ix)/np.maximum(256, 4*a[:, None]))**(-1.5)
    weight /= weight.sum(1, keepdims=True)
    penalty = 2*((weight**2).sum(1, keepdims=True) +
                 np.minimum(a[:, None], memory)/n)
    train = X[:, :ix.size].reshape(len(X), len(a), size).swapaxes(0, 1)
    y = x[ix]
    coef, e = _fit(train, y-base[:ix.size].reshape(ix.shape), weight, penalty, sparse)
    pos = np.interp(np.log(leads), np.log(a), np.arange(len(a)))
    left = pos.astype(int)
    k = np.array([left, np.minimum(left+1, len(a)-1)])
    pred = base[ix.size:] + (coef @ X[:, ix.size:])[k, np.arange(len(leads))]
    q = _quantiles(y, e, vol[:ix.size].reshape(ix.shape), weight, pred,
                   vol[ix.size:], sparse, a, n, len(X), k)
    return (q[0]+(pos-left)[:, None]*(q[1]-q[0])).T


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Forecast the nine deciles of a scalar series at leads 1 through H."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs) or H <= 0:
        return np.zeros((9, H))
    v = y[obs]
    low, high = v.min(), v.max()
    if low == high:
        return np.full((9, H), low)

    # Scale before any subtraction, then limit the influence of isolated spikes.
    sparse = low == 0 and np.mean(v == 0) >= .25
    rank = len(v)-1-max(int(len(v) >= 4), len(v)//50)
    unit = np.partition(np.abs(v), rank)[rank]
    if unit == 0:
        unit = np.max(np.abs(v))
    z = np.clip(v/unit, -8., 8.)
    center = 0. if sparse else np.median(z)
    dev = np.abs(z-center)
    radius = np.partition(dev, rank)[rank]
    if radius == 0:
        if dev.max() == 0:
            return np.full((9, H), np.partition(v, len(v)//2)[len(v)//2])
        radius = np.median(dev[dev > 0])
    z = np.clip((z-center)/radius, -4., 4.)
    gap = len(y)-1-obs[-1]
    obs -= obs[0]
    x = np.interp(np.arange(obs[-1]+1), obs, z)
    leads = np.arange(1, H+1)+gap
    out = _forecast(x, obs, leads, _periods(x, m, freq), sparse)
    span = x.max()-x.min()
    out = np.clip(out, x.min()-span, x.max()+span)
    out = (out*radius+center)*unit
    if low >= 0:
        out = np.maximum(out, 0.)
    if high <= 0:
        out = np.minimum(out, 0.)
    if low >= 0 and high <= 100 and np.all(v == np.rint(v)):
        out = np.rint(out)
    return np.sort(np.nan_to_num(out, nan=v[-1]), axis=0)
