"""Mean, periodic motion and relaxing anomalies, blended with replayed candidates."""
import numpy as np


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    periods = []

    def add(p):
        if 2 <= p <= n // 2 and p not in periods:
            periods.append(p)

    add(int(m))
    if unit in ('S', 'T', 'MIN', 'H', 'D', 'B'):
        seconds = dict(S=1, T=60, MIN=60, H=3600, D=86400, B=86400)[unit] * step
        for days in (1, 5 if unit == 'B' else 7):
            if days * 86400 % seconds == 0:
                add(days * 86400 // seconds)
        if seconds >= 86400:
            add(round((260 if unit == 'B' else 365.25) * 86400 / seconds))
    elif unit[:1] in ('W', 'M', 'Q'):
        add(round(dict(W=52, M=12, Q=4)[unit[0]] / step))

    if n >= 64 and len(periods) < 3:
        d = np.diff(x)
        size = 1 << (2*n - 1).bit_length()
        c = np.fft.irfft(abs(np.fft.rfft(d - d.mean(), size))**2, size)[:n//4]
        if c[0] > 0:
            c /= c[0]
            peaks = (c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])
            c[1:-1] *= peaks
            c[:2] = c[-1] = 0
            for p in periods:
                c[p::p] = 0
            j = c.argmax()
            if c[j] > max(.3, 4/np.sqrt(n)) and all(p % j for p in periods):
                add(int(j))
    return periods[:3]


def _paths(x, periods, t, h, sparse):
    n = len(x)
    cs = np.r_[0., x.cumsum()]
    end = cs[t]

    def mean(w):
        k = np.minimum(w, t)
        return (end - cs[t-k]) / k

    paths, prior = [], []
    positive = x.min() >= 0

    def put(a, weight=1.):
        paths.append(a)
        prior.append(weight)

    put(x[t-1], 2.)
    if sparse:
        put(np.zeros_like(end))
    for w in (1, 4, 16, 64, 256):
        if w > n//3:
            break
        a = mean(w) if w > 1 else paths[0]
        if w > 1:
            put(a)
        b = mean(2*w)
        put(a + (a-b)*(1 - 1/w + 2*h/(w+h/3)), .5)
    put(end/t)

    for p in periods:
        r = t-p + (h-1) % p
        put(x[r])
        buf = np.zeros(n + (-n % p))
        buf[:n] = x
        sums = buf.reshape(-1, p).cumsum(axis=0).ravel()

        def phases(i, k):
            j = i-k*p
            return (sums[i] - np.where(j < 0, 0., sums[j])) / k

        level = mean(p)
        k = np.minimum(4, t//p)
        s = phases(r, k)
        put(s)
        base = mean(k*p)
        adjusted = s + (level - base)
        put(adjusted)
        cycles = (h+p-1)//p
        put(adjusted + 2*(level-mean(2*p))*cycles/(1+(cycles-1)/3), .5)
        prev = np.minimum(4, (t-1)//p)
        put(x[t-1] + phases(r, prev) - phases(t-1-p, prev), .5)
        if n > 5*p:
            k = np.minimum(24, t//p)
            s = phases(r, k)
            put(s)
            base = mean(k*p)
            put(s + (level - base))
        if positive:
            put(s * (level/(base+1e-12)).clip(0, 3))
    return np.array(paths).T, np.array(prior)


def _fit(e, prior, recency, strength):
    risk = (recency[:, None, :] @ abs(e))[:, 0]
    b = np.arange(len(e))[:, None]
    keep = (risk / prior**.125).argsort(axis=1)[:, :14]
    et = e.transpose(0, 2, 1)[b, keep]
    e = et.transpose(0, 2, 1)
    risk, prior = risk[b, keep], prior[keep]
    w = prior / (risk + 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    j = np.arange(w.shape[1])
    ones = np.ones((*risk.shape, 1))
    for _ in range(4):
        err = abs((e @ w[:, :, None])[:, :, 0])
        scale = (recency * err).sum(axis=1, keepdims=True) + 1e-12
        v = recency * scale / (err + .08*scale)
        cov = (et * v[:, None]) @ e
        cov[:, j, j] += strength[:, None] * (cov[:, j, j]+risk**2)/(2*prior) + 1e-20
        w = np.linalg.solve(cov, ones)[:, :, 0]
        w /= w.sum(axis=1, keepdims=True)
    return keep, w, -(e @ w[:, :, None])[:, :, 0]


_Q = np.arange(1, 10) / 10

def _fold(x, p, K):
    # Normal state at index i: interquartile mean of the last K values that
    # share its phase, strictly before i. One-off spikes and dips drop out.
    n = len(x)
    a = np.full((K+n//p+1, p), np.inf)
    a[K:].ravel()[:n] = x
    v = np.sort(np.lib.stride_tricks.sliding_window_view(a, K, 0), axis=2)
    k = np.isfinite(v).sum(2)[..., None]
    i = np.arange(K)
    use = (i >= k//4) & (i < k-k//4)
    return (np.where(use, v, 0).sum(2)/use.sum(2).clip(1)).ravel()[:n+p]


def _basis(f, u):
    z = 2*np.pi*np.outer(f, u)
    return np.r_[np.cos(z), np.sin(z)]


def _ls(B, y, ridge):
    G = B @ B.T
    G.flat[::len(G)+1] += ridge*np.diag(G) + 1e-12
    return np.linalg.solve(G, B @ y)


def _smooth(x):
    n = len(x)
    w = max(4, n//12)
    i = np.arange(n)
    a, b = np.maximum(0, i-w), np.minimum(n, i+w+1)
    c = np.r_[0., x.cumsum()]
    return (c[b]-c[a])/(b-a)


def _tones(d, share):
    # A few pure tones with real-valued frequencies (cycles per step).
    n = len(d)
    u = np.arange(n)-n/2
    N = 1 << (4*n-1).bit_length()
    lo = -(-10*N//n)
    win = np.hanning(n)
    f, r, B = np.zeros(0), d, np.zeros((0, n))
    total = old = d @ d
    for _ in range(8):
        a = abs(np.fft.rfft(r*win, N))**2
        a[:lo] = 0
        j = int(a[:-1].argmax())
        if j <= lo:
            break
        l = np.log(a[j-1:j+2]+1e-30)
        s = np.clip(.5*(l[0]-l[2])/(l[0]-2*l[1]+l[2]-1e-12), -.5, .5)
        g = np.r_[f, (j+s)/N]
        B = np.r_[B, _basis(g[-1:], u)]
        q = d - _ls(B, d, .002) @ B
        if old - q @ q < share*total:
            break
        f, r, old = g, q, q @ q
    k = len(f)
    if not k:
        return None
    for _ in range(2):
        B = _basis(f, u)
        c = _ls(B, d, .002)
        slope = 2*np.pi*u*(c[k:, None]*B[:k] - c[:k, None]*B[k:])
        step = _ls(np.r_[B, slope], d - c @ B, .01)[2*k:]
        f = f + step.clip(-.3/n, .3/n)
    c = _ls(_basis(f, u), d, .002)
    return lambda i: c @ _basis(f, i-n/2)


def _periodic(x, P):
    # Accept tones only if a fit on the first two thirds predicts the last
    # third clearly better than folding at whole-number periods.
    n = len(x)
    m = 2*n//3
    if n < 100:
        return None
    d = x - _smooth(x)
    z = _tones(d[:m], .01)
    if z is None:
        return None
    i = np.arange(m, n)

    def miss(g):
        e = d[m:]-g
        return abs(e-e.mean()).mean()

    best = miss(0*i)
    for p in P:
        k = min(m//p, 14)
        if k > 2:
            best = min(best, miss(d[m-k*p:m].reshape(k, p).mean(0)[(i-m) % p]))
    return _tones(d, .01) if miss(z(i)) < .9*best else None


def _clock_noise(x, periods, size):
    # Typical distance from the phase median, smoothed over nearby phases
    # and shrunk towards one when few cycles have been seen.
    n = len(x)
    P = [p for p in periods if 4*p <= n and p < 2000 and p != 7*min(periods)]
    if not P:
        return np.ones(size)
    p, k = P[0], n//P[0]
    b = x[n-k*p:].reshape(k, p)
    r = abs(b-np.median(b, axis=0)).mean(0)
    w = max(1, p//48)
    r = np.convolve(np.r_[r[-w:], r, r[:w]], np.ones(2*w+1)/(2*w+1), 'valid')
    r = (k*r/(r.mean()+1e-12)+4)/(k+4)
    return r[(np.arange(size)-n) % p]


def _structure(x, periods, t, h):
    # Mean + periodic motion + anomaly that relaxes on its own time scales.
    n = len(x)
    P = [p for p in sorted(periods) if n >= 3*p][:2]
    if not P:
        return None, 0
    r = x - x.mean()
    c = np.full(len(t), x.mean())
    s0 = 0
    z = _periodic(x, P)
    if z:
        g = z(np.arange(n+int(h.max())))
        c = c + g[t-1+h]
        r = r - g[:n]
    else:
        for i, p in enumerate(P):
            M = _fold(r, p, 8 if i else 28)
            s0 = min(s0+p, n//2)
            b = 1.
            if i:
                u, v = M[s0+p:n], r[s0+p:]
                b = np.clip((u @ v)/(u @ u+1e-30), 0, 1) if len(u) else 0.
            c = c + b*M[t+(h-1) % p]
            r[p:] -= b*M[p:n]
    r[:s0] = 0
    G = _clock_noise(r, P, n+int(h.max()))
    r = r/G[:n]
    a = r[s0:]
    q = 6*np.median(abs(a-np.median(a)))+1e-9
    r = r.clip(-q, q)
    a = r[s0:]
    N = len(a)
    share = .9 if z else .5
    if N < 24:
        return c, share
    size = 1 << (2*N-1).bit_length()
    k = np.fft.irfft(abs(np.fft.rfft(a, size))**2)[:N]
    k = np.r_[k/(k[0]+1e-30), 0.]
    H = int(h.max())
    lead = np.arange(1, H+1)[:, None]
    q = min(24, N//12)
    j = np.arange(q)
    R = k[abs(j[:, None]-j)]
    R.flat[::q+1] += .003+1/N
    A = np.linalg.solve(R, k[np.minimum(lead+j, N)].T).T
    past = r[np.maximum(t[:, None]-1-j, 0)]
    out = np.einsum('ij,ij->i', A[h-1], past)
    L = 2**np.arange(10)
    L = L[L <= N//4]
    j = np.arange(L[-1])[:, None]
    S = np.r_[0., k.cumsum()]
    R = (j < L[:, None, None])[..., 0]/L[:, None] @ (S[j+1]-S[np.maximum(j+1-L, 0)]+S[np.maximum(L-j, 1)]-S[1])/L
    R.flat[::len(L)+1] += .01*np.diag(R)+1/N
    A = np.linalg.solve(R, ((S[np.minimum(lead+L, N)]-S[np.minimum(lead, N)])/L).T).T
    cs = np.r_[0., r.cumsum()]
    past = (cs[t]-cs[np.maximum(t[:, None]-L, 0).T]).T/L
    out += np.einsum('ij,ij->i', A[h-1], past)
    return c + out/2*G[t-1+h], share


def _quantiles(a, mass):
    order = a.argsort(axis=-1)
    cum = np.take_along_axis(mass, order, axis=-1).cumsum(axis=-1)
    idx = (cum[..., None, :] < cum[..., None, -1:] * _Q[:, None]).sum(axis=-1)
    return np.take_along_axis(np.take_along_axis(a, order, axis=-1), idx, axis=-1)


def _calibrate(x, t, fit, err, mass, future, effective, N0, N1):
    n = len(x)
    cs = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    width = min(48, n//4)

    def rough(i):
        return (cs[i] - cs[i-width])/width

    same_sign = x.min() >= 0 or x.max() <= 0
    a = np.stack((rough(t), abs(fit)*same_sign, N0), axis=2)
    avg = (mass[:, :, None]*a).sum(axis=1, keepdims=True) + 1e-12
    z = (a/avg - 1).clip(-1, 3)
    target = (abs(err)/((mass*abs(err)).sum(axis=1, keepdims=True)+1e-12) - 1).clip(-1, 3)
    mat = (mass[:, :, None]*z).transpose(0, 2, 1)
    ridge = (.04 + 1/effective)[:, None, None] * np.eye(3)
    beta = np.linalg.solve(mat @ z + ridge, mat @ target[:, :, None]).clip(0, 1)
    scale = (1 + (z @ beta)[:, :, 0]).clip(.3, 3)
    q = _quantiles((err/scale)[:, None], mass[:, None])[:, 0]
    small = 1/np.sqrt(effective+1)
    q = q + small[:, None]*(.6*q - 1.6*q[:, 4:5])
    if _CLK[0]:
        _c = q[:, 4:5]
        _d = q-_c
        _z = (60/(60+effective))[:, None]
        q = _c*(1-_z)+(1-_z)*_d+_z*.5*(_d-_d[:, ::-1])
    znew = np.stack((np.full_like(future, rough(n)), abs(future)*same_sign, np.broadcast_to(N1, future.shape)), axis=2)
    s = (1 + (((znew/avg - 1).clip(-1, 3)) @ beta)[:, :, 0]).clip(.3, 3)
    return q, s


def _intermittent(y, fit, mass, f):
    unit = (mass*abs(y-fit)).sum(axis=1, keepdims=True) + 1e-12
    grid = np.array([0., .5, 1., 2., 4., 8.])
    d = (fit[:, None, :]/unit[:, None] - grid[:, None]) / (.5 + grid[:, None]/4)
    kernel = mass[:, None, :] / (1+d*d)**2
    trust = (8*kernel.sum(axis=2)).clip(0, 1)
    trust[:, -1] = 0
    raw = _quantiles(y[:, None, :], kernel)
    u = (f/unit).clip(0, grid[-1])
    j = np.searchsorted(grid, u).clip(1) - 1
    a = (u-grid[j])/(grid[j+1]-grid[j])

    def adjust(k, pred):
        col = np.arange(len(k))
        l = j[k, col]
        r = a[k, col, None]
        w0 = (1-r)*trust[k, l, None]
        w1 = r*trust[k, l+1, None]
        return (1-w0-w1).clip(0)*pred + w0*raw[k, l] + w1*raw[k, l+1]

    return adjust


def _forecast(x, obs, h, periods):
    n = len(x)
    sparse = x.min() >= 0 and np.mean(x[obs] == 0) >= .25
    start = max(2, n//4, max(periods, default=1)+1)
    start = obs[np.searchsorted(obs, start-1)]+1
    if start == n:
        return np.broadcast_to(np.quantile(x[obs], _Q)[:, None], (9, len(h)))
    limit = min(h[-1], n//4, n-start)
    lo = np.r_[1, 2*3**np.arange(7)]
    lo = lo[lo <= limit]
    hi = np.r_[lo[1:]-1, limit]
    count = min(768, 3*len(obs))
    i = np.arange(count)
    u = (i + (i*(np.sqrt(2)-1) + .5) % 1) / count
    v = (i*((np.sqrt(5)-1)/2) + .5) % 1
    lead = lo[:, None] + ((hi-lo+1)[:, None]*v).astype(int)
    first = np.searchsorted(obs, start+hi-1)
    available = len(obs)-first
    target = obs[first[:, None] + (u*available[:, None]).astype(int)]
    origin = target + 1 - lead
    if len(obs) < n:
        origin = obs[np.searchsorted(obs, origin)-1] + 1
        lead = target + 1 - origin
    at, ahead = np.r_[origin.ravel(), np.full(len(h), n)], np.r_[lead.ravel(), h]
    paths, prior = _paths(x, periods, at, ahead, sparse)
    model, share = _structure(x, periods, at, ahead)
    train = paths[:-len(h)].reshape(len(lo), count, -1)
    future = paths[-len(h):]
    center = (lo+hi)*.5
    recency = np.exp(2*(target-n)/(n-start))
    # Learn mostly from past origins that resemble the present.
    cs = np.r_[0., x.cumsum()]
    ds = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    near = np.ones(origin.shape)
    if periods and 4*periods[0] <= n and periods[0] >= 7:
        p = periods[0]
        near *= .05+np.exp(-.5*(((origin-n+p//2) % p-p//2)/(.15*p))**2)
    for c_, k_ in ((cs, 2), (ds, 12)):
        v_ = (c_[origin]-c_[np.maximum(origin-k_, 0)])/np.minimum(origin, k_)
        s_ = np.sort(v_, axis=None)
        now = (c_[n]-c_[n-min(k_, n)])/min(k_, n)
        near *= .05+np.exp(-.5*((s_.searchsorted(v_)-s_.searchsorted(now))/(.3*s_.size))**2)
    recency *= near
    recency /= recency.sum(axis=1, keepdims=True)
    effective = np.minimum(count, available)/(1+lead.mean(axis=1)/4)
    effective = effective*np.clip(1/((recency**2).sum(axis=1)*count), .05, 1)
    y = x[target]
    train -= y[:, :, None]
    keep, w, errors = _fit(train, prior, recency, .03 + 2/np.sqrt(effective))
    full = np.zeros((len(lo), len(prior)))
    full[np.arange(len(lo))[:, None], keep] = w
    f = full @ future.T
    if model is not None:
        # A fixed share for the structural curve unless replay shows it is
        # clearly wrong. Few distant windows cannot rank the candidates.
        miss = y - model[:-len(h)].reshape(y.shape)
        ratio = (recency*abs(miss)).sum(axis=1)/((recency*abs(errors)).sum(axis=1)+1e-12)
        part = share*((1.15+2/np.sqrt(effective)-ratio)/.4).clip(0, 1)[:, None]
        errors = (1-part)*errors + part*miss
        f = (1-part)*f + part*model[-len(h):]
    mass = np.sqrt(recency)
    mass /= mass.sum(axis=1, keepdims=True)
    N = _clock_noise(x, periods, n+int(h[-1]))
    q, scale = _calibrate(x, origin, y-errors, errors, mass, f, effective, N[target], N[n-1+h])
    if sparse:
        adjust = _intermittent(y, y-errors, mass, f)
    right = np.searchsorted(center, h).clip(0, len(center)-1)
    left = np.maximum(right-1, 0)
    mix = ((h-center[left])/np.maximum(1, center[right]-center[left])).clip(0, 1)[:, None]
    tail = (h/center[-1]).clip(1, 4)[:, None]**.25

    def at(k):
        z = np.arange(len(h))
        mid = q[k, 4:5]
        pred = f[k, z, None] + scale[k, z, None]*(mid + tail*(q[k]-mid))
        return adjust(k, pred) if sparse else pred

    return ((1-mix)*at(left) + mix*at(right)).T


def predict(y, H, m, freq):
    """Return the nine marginal deciles for each of the next H observations."""
    y = np.asarray(y, dtype=float)[-8192:]
    indices = np.flatnonzero(np.isfinite(y))
    if not len(indices):
        return np.zeros((9, H))
    values = y[indices]
    low, high = values.min(), values.max()
    if low == high:
        return np.full((9, H), low)
    integer = low >= 0 and np.all(values == np.rint(values))
    gap = len(y)-1-indices[-1]
    indices -= indices[0]
    n = indices[-1]+1
    with np.errstate(under='ignore', over='ignore'):
        bound = 8 * np.quantile(abs(values), .98, method='lower')
        scale = max(-low, high)
        if bound > 0:
            scale = min(scale, bound)
        values = values.clip(-scale, scale)/scale
        if low >= 0:
            values = values**.5
        x = values if len(values) == n else np.interp(np.arange(n), indices, values)
        h = np.arange(1, H+1) + gap
        if n < 8 or len(values) < 4:
            q = np.quantile(values, _Q)
            out = np.broadcast_to(q[:, None], (9, H))
        else:
            out = _forecast(x, indices, h, _periods(x, m, freq))
        out = out.clip(0 if low >= 0 else -4, 0 if high <= 0 else 4)
        out = (out**2 if low >= 0 else out)*scale
    if integer:
        out = np.rint(out)
    return np.maximum.accumulate(np.nan_to_num(out), axis=0)


_CLK = [False]
_inner = predict


def predict(y, H, m, freq):
    f = str(freq).upper().split('-')[0].lstrip('0123456789')
    _CLK[0] = f in ('S', 'SEC', 'T', 'MIN', 'H', 'D')
    return _inner(y, H, m, freq)
