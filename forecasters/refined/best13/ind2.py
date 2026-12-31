import numpy as np

def _clock(freq):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    day = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, D=1).get(unit, 0)
    return (day//k, 7*day//k) if day and day % k == 0 else (0, 0)


def _middle(v, w):
    # Weighted interquartile mean along each row.
    o = v.argsort(1) + np.arange(len(v))[:, None]*v.shape[1]
    c = w.ravel()[o].cumsum(1)
    c = (c/np.maximum(c[:, -1:], 1e-300)).clip(.25, .75)
    c[:, 1:] -= c[:, :-1].copy()
    c[:, 0] -= .25
    return 2*(v.ravel()[o]*c).sum(1)


_LAGS = np.r_[1:15, 21, 28]


class _Days:
    """Which earlier days resemble the target, judged per hour of the week.

    Costs live on a grid of at most 48 slots per day, aligned to the end."""

    def __init__(self, x, D):
        n = len(x)
        self.x, self.D, self.n = x, D, n
        self.g = g = max(1, D//48)
        self.S = S = D//g                       # slots per day
        z = x[n % g:].reshape(-1, g).mean(1)[-4096:] if g > 1 else x[-4096:]
        self.off = n-len(z)*g
        self.N = N = len(z)
        W = 7*S
        self.lags = L = _LAGS[_LAGS*S < N-1]
        e = np.zeros((len(L), N+(-N % W)))
        self.pad = pad = e.shape[1]-N
        for row, k in zip(e, L*S):
            np.abs(z[k:]-z[:-k], out=row[pad+k:])
        # Running sums give the smoothed cost around any single slot.
        self.sums = np.zeros((e.shape[1]+1, len(L)))
        e.T.cumsum(0, out=self.sums[1:])
        self.all = self.sums[-1]/(N-L*S)
        week = np.tile(e.reshape(len(L), -1, W).sum(1).T, (3, 1))
        c = np.r_[np.zeros((1, len(L))), week.cumsum(0)]
        i = np.arange(W, 2*W)
        self.cost = [(c[i+w+1]-c[i-w])/(2*w+1) for w in (S//8, S//2)]
        self.count = e.shape[1]//W - (np.arange(W)[:, None] < (pad+L*S) % W) - (pad+L*S)//W
        c = np.r_[0., x.cumsum()]
        self.day = np.r_[np.full(D, c[D]/D), (c[D:]-c[:-D])/D]   # mean of the day ending here

    def weights(self, j):
        S, end = self.S, self.N+self.pad
        j = j+self.pad
        p = j % (7*S)
        own = (j < end)[:, None] & (j[:, None] >= self.pad+self.lags*S)     # leave the target's own week out
        j = np.minimum(j, end-1)
        c = self.count.take(p, 0)-own
        cost, k = self.all, 1
        for table, w in zip(self.cost, (S//8, S//2)):
            mine = self.sums.take(np.minimum(j+w+1, end), 0)
            mine -= self.sums.take(np.maximum(j-w, 0), 0)
            mine *= own/(2*w+1)
            cost = cost + np.maximum(table.take(p, 0)-mine, 0)/k
            k = np.maximum(c, 1)
        cost /= c + (c > 0) + 1
        cost += .01*self.all.mean() + 1e-12
        cost = cost.min(1, keepdims=True)/cost
        cost *= cost
        return cost*cost

    def __call__(self, t, h):
        # Robust means of same-clock values and of within-day shapes.
        D = self.D
        h = (h-1) % (7*D)
        j = t+h
        lag = self.lags*D
        i = j[:, None]-lag
        w = self.weights((j-self.off)//self.g)*((i >= 0) & (h[:, None] < lag))
        v = self.x[i.clip(0, self.n-1)]
        end = ((t+(h//D+1)*D)[:, None]-lag).clip(0, self.n)
        ok = w.any(1)
        return np.where(ok, _middle(v, w), self.x[t-1]), np.where(ok, _middle(v-self.day[end], w), 0.)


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

    # A strong repeat in increments can reveal a clock absent from the metadata.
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


def _paths(x, periods, t, h, sparse, D=0):
    # t is the first unseen index. Every column uses only x[:t].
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
        # Difference between adjacent block means estimates w times the slope.
        b = mean(2*w)
        put(a + (a-b)*(1 - 1/w + 2*h/(w+h/3)), .5)
    put(end/t)

    for p in periods:
        r = t-p + (h-1) % p
        put(x[r])
        # Prefix sums along each phase of the cycle.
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
        # Carry the latest deviation from the typical cycle into the forecast.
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
    usual = None
    if D and n >= 14*D:
        days = _Days(x, D)
        base, shape = days(t, h)
        put(base, 2.)
        put(shape+days.day[t])
        # The usual level: a median over daily means, so episodes do not count.
        step = max(1, D//4)
        u, ix = np.unique((n-t)//step, return_inverse=True)
        u = n-u*step
        m = days.day[np.maximum(u[:, None]-D*np.arange(max(1, min(28, n//D-1))), D)]
        usual = shape+np.median(m, axis=1)[ix]
        put(usual, 3.)
    return np.array(paths).T, np.array(prior), usual


def _fit(e, prior, recency, strength):
    # Minimize absolute errors of an affine blend. Diagonal shrinkage
    # discourages cancellations between almost identical paths.
    # One independent system per band, with e shaped (band, sample, path).
    risk = (recency[:, None, :] @ abs(e))[:, 0]
    # Spend the solve budget on paths with low absolute error.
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


def _quantiles(a, mass):
    # All conditional distributions within a band share one sorting pass.
    order = a.argsort(axis=-1)
    cum = np.take_along_axis(mass, order, axis=-1).cumsum(axis=-1)
    idx = (cum[..., None, :] < cum[..., None, -1:] * _Q[:, None]).sum(axis=-1)
    return np.take_along_axis(np.take_along_axis(a, order, axis=-1), idx, axis=-1)


def _calibrate(x, t, fit, err, mass, future, effective, clocked):
    # Regress relative absolute error on relative local roughness and
    # (for one-sided series) the predicted level. Limit extrapolation.
    n = len(x)
    cs = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    width = min(48, n//4)

    def rough(i):
        return (cs[i] - cs[i-width])/width

    same_sign = x.min() >= 0 or x.max() <= 0
    a = np.stack((rough(t), abs(fit)*same_sign), axis=2)
    avg = (mass[:, :, None]*a).sum(axis=1, keepdims=True) + 1e-12
    z = (a/avg - 1).clip(-1, 3)
    target = (abs(err)/((mass*abs(err)).sum(axis=1, keepdims=True)+1e-12) - 1).clip(-1, 3)
    mat = (mass[:, :, None]*z).transpose(0, 2, 1)
    ridge = (.04 + 1/effective)[:, None, None] * np.eye(2)
    beta = np.linalg.solve(mat @ z + ridge, mat @ target[:, :, None]).clip(0, 1)
    scale = (1 + (z @ beta)[:, :, 0]).clip(.3, 3)
    q = _quantiles((err/scale)[:, None], mass[:, None])[:, 0]
    # Reduce estimated bias and compensate for in-sample narrowing in small bands.
    small = 1/np.sqrt(effective+1)
    q = q + small[:, None]*(.6*q - 1.6*q[:, 4:5])
    if clocked:
        # Overlapping replays are fewer than they look. Do not chase their mean
        # error, and do not let one accident decide which side is wide.
        trust = (effective/(effective+60))[:, None]
        q = trust*q + (1-trust)*.5*(q-q[:, ::-1])
    znew = np.stack((np.full_like(future, rough(n)), abs(future)*same_sign), axis=2)
    s = (1 + (((znew/avg - 1).clip(-1, 3)) @ beta)[:, :, 0]).clip(.3, 3)
    return q, s


def _intermittent(y, fit, mass, f):
    # Conditional raw-value quantiles preserve the atom at zero. Use a
    # small grid in MAE units, reverting to residuals for rare regimes.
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


def _forecast(x, obs, h, periods, D=0):
    n = len(x)
    sparse = x.min() >= 0 and np.mean(x[obs] == 0) >= .25
    start = max(2, n//4, max(periods, default=1)+1)
    start = obs[np.searchsorted(obs, start-1)]+1
    if start == n:
        return np.broadcast_to(np.quantile(x[obs], _Q)[:, None], (9, len(h)))
    limit = min(h[-1], n//4, n-start)
    # Geometric horizon bands. Stratify the targets across the whole record.
    lo = np.r_[1, 2*3**np.arange(7)]
    lo = lo[lo <= limit]
    hi = np.r_[lo[1:]-1, limit]
    count = min(256, 3*len(obs))
    i = np.arange(count)
    # Two irrational rotations avoid locking samples to a regular season.
    u = (i + (i*(np.sqrt(2)-1) + .5) % 1) / count
    v = (i*((np.sqrt(5)-1)/2) + .5) % 1
    lead = lo[:, None] + ((hi-lo+1)[:, None]*v).astype(int)
    # Sample observed targets. Move each origin back to a known observation
    # so that interpolation never looks across the forecast boundary.
    first = np.searchsorted(obs, start+hi-1)
    available = len(obs)-first
    target = obs[first[:, None] + (u*available[:, None]).astype(int)]
    origin = target + 1 - lead
    if len(obs) < n:
        origin = obs[np.searchsorted(obs, origin)-1] + 1
        lead = target + 1 - origin
    paths, prior, usual = _paths(x, periods, np.r_[origin.ravel(), np.full(len(h), n)],
                          np.r_[lead.ravel(), h], sparse, D)
    train = paths[:-len(h)].reshape(len(lo), count, -1)
    future = paths[-len(h):]
    center = (lo+hi)*.5
    recency = np.exp(2*(target-n)/(n-start))
    recency /= recency.sum(axis=1, keepdims=True)
    effective = np.minimum(count, available)/(1+lead.mean(axis=1)/4)
    y = x[target]
    train -= y[:, :, None]
    keep, w, errors = _fit(train, prior, recency, 2*(.03 + 2/np.sqrt(effective)))
    full = np.zeros((len(lo), len(prior)))
    full[np.arange(len(lo))[:, None], keep] = w
    f = full @ future.T
    if usual is not None:
        f += (usual[-len(h):]-f)*(1-np.minimum(1, limit/h)**.5)
    mass = np.sqrt(recency)
    mass /= mass.sum(axis=1, keepdims=True)
    fitted, clock = y-errors, None
    if D >= 8 and n >= 14*D:
        # Some hours are harder than others.
        a = abs(errors)
        a = (a/((mass*a).sum(1, keepdims=True)+1e-12)).clip(0, 5)
        ph = (target % D)*24//D
        c = np.bincount(ph.ravel(), minlength=24)
        z = np.bincount(ph.ravel(), a.ravel(), minlength=24)
        c, z = (v+np.roll(v, 1)+np.roll(v, -1) for v in (c, z))
        z = (z+30)/(c+30)
        z /= (z*c).sum()/c.sum()
        errors = errors/z[ph]
        clock = z[((n+h-1) % D)*24//D]
    q, scale = _calibrate(x, origin, fitted, errors, mass, f, effective, D > 0)
    if clock is not None:
        scale = scale*clock
    if sparse:
        adjust = _intermittent(y, fitted, mass, f)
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
            values = values**.5     # square roots steady the swings of one-sided data
        x = values if len(values) == n else np.interp(np.arange(n), indices, values)
        h = np.arange(1, H+1) + gap
        if n < 8 or len(values) < 4:
            q = np.quantile(values, _Q)
            out = np.broadcast_to(q[:, None], (9, H))
        else:
            out = _forecast(x, indices, h, _periods(x, m, freq), _clock(freq)[0])
        out = out.clip(0 if low >= 0 else -4, 0 if high <= 0 else 2 if low >= 0 else 4)
        if low >= 0:
            out = out*out
        out = out * scale
    if integer:
        out = np.rint(out)
    return np.maximum.accumulate(np.nan_to_num(out), axis=0)
