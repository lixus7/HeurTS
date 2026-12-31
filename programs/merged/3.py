"""Direct multi-horizon forecasts. Rows of the result are marginal deciles."""
import numpy as np

Q = np.arange(1, 10)/10
EPS = 1e-12


def _cov(x):
    n = len(x)
    t = np.arange(n)-(n-1)/2
    z = x-x.mean()
    z -= t*((t@z)/(t@t))
    size = 1 << (2*n-1).bit_length()
    a = np.fft.rfft(z, size)
    return z, np.fft.irfft(a.real**2+a.imag**2)[:n]


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    step = int(f[:len(f)-len(u)] or 1) or 1
    day = dict(S=86400, T=1440, MIN=1440, H=24).get(u)
    cal = ([day, 7*day, day/24, day/1440] if day else
           dict(D=[7, 365], B=[5, 260], W=[52], M=[12], MS=[12],
                ME=[12], Q=[4], QS=[4], QE=[4]).get(u, []))
    known = {round(p/step) for p in cal} | {m}

    # A trough in the variogram relative to shorter lags. Remove linear
    # drift and correct for the unequal overlap at different lags.
    z, ac = _cov(x)
    k = np.arange(1, 2*n//3+1)
    s = np.r_[0., (z*z).cumsum()]
    d = np.maximum(0, s[n-k]+s[n]-s[k]-2*ac[k])/(n-k)
    ref = d.cumsum()
    gain = (ref-d*k)/(ref+EPS)
    score = gain-.4-k/n
    score[n//4:] = -1
    for p in known:
        if 2 <= p <= len(k):
            score[p-1] = gain[p-1] - p/(2*n) + (.25 if p == m else 0)
            if p == m and p*3 <= n:
                score[p-1] = max(.05, score[p-1])
    score[0] = -1
    periods = []
    for _ in range(2):
        p = int(score.argmax())+1
        if score[p-1] <= 0:
            break
        periods.append(p)
        score[p-1::p] -= max(0., gain[p-1])*.6
        score[max(0,p-1-p//24):p+p//24] = -1
    return periods, ac


def _project(x, t, h, level, ac):
    # Exact-lead linear prediction for oscillations shorter than a lead band.
    # Estimate covariances on the warmup prefix, refit at the final origin.
    n = int(t.min())
    _, past = _cov(x[:n])
    j = np.arange(min(16, n//8))
    lag = abs(j[:, None]-j)

    def apply(c, ix):
        c = c/(c[0]+EPS)
        gram = c[lag]
        gram.flat[::len(j)+1] += .01+len(j)/len(c)
        leads = np.arange(min(h[ix].max(), len(c))+1)[:, None]
        cov = np.r_[c, np.zeros(len(j))][leads+j]
        coef = np.linalg.solve(gram, cov.T).T
        context = x[t[ix, None]-1-j]-level[ix, None]
        return level[ix]+np.einsum('ij,ij->i', context, coef[np.minimum(h[ix], len(c))])

    cut = np.count_nonzero(t < len(x))
    return np.concatenate((apply(past, slice(cut)), apply(ac, slice(cut, None))))


def _paths(x, t, h, ps, H, sparse, ac):
    # t is the length of the observed prefix, h the exact lead.
    n = len(x)
    c = np.r_[0., x.cumsum()]
    end = c[t]

    def avg(w):
        w = np.minimum(t, w)
        return (end-c[t-w])/w

    last = x[t-1]
    paths, prior = [last], [3.]

    def add(a, weight=1.):
        paths.append(a)
        prior.append(weight)

    if sparse:
        add(np.zeros_like(last))
    for w in (4, 16, 64, 256):
        if 3*w < n:
            add(avg(w))
    add(end/t)
    u, v = x[t-2], x[t-3]
    add(np.maximum(np.minimum(last, u), np.minimum(np.maximum(last, u), v)))

    for w in (1, 4, max(16, H)):
        b = np.minimum(w, t//2)
        level = avg(b)
        change = 2*(level-avg(2*b))
        drift = -2*np.expm1(-h/(2*b))*change
        add(level + change*((b-1)/(2*b)) + drift, .5)
    add(last + .5*drift)
    if t.min() >= 32:
        add(_project(x, t, h, avg(max(16, 2*H)), ac))

    for p in ps:
        j = t+(h-1)%p
        add(x[j-p])
        # Prefix sums down each column of equal phase.
        table = np.zeros((1+(n+p-1)//p, p))
        table[1:].ravel()[:n] = x
        np.cumsum(table, axis=0, out=table)
        a = table.ravel()
        k = np.minimum(8, t//p)
        length = k*p
        wave = (a[j]-a[j-length])/k
        add(wave, 1.5)
        if n > 8*p:
            b = np.minimum(32, t//p)
            add((a[j]-a[j-b*p])/b)
        level = avg(p)
        base = avg(length)
        shifted = wave + (level-base)
        add(shifted)
        now = (a[t+p-1]-a[t+p-1-length])/k
        add(wave + (last-now))
        if p >= 8:
            # Estimate the local offset over a partial cycle.
            b = p//8
            s = np.r_[0., a.cumsum()]
            e = t+p
            ref = (s[e]-s[e-b]-s[e-length]+s[e-b-length])/(k*b)
            add(wave + (avg(b)-ref))
            if p >= 24:
                # Integrate the same profile across the circular phase boundary.
                r = p//24
                def edge(i):
                    wrap = (i-t)//p
                    l = i-wrap*p
                    return s[l]-s[l-length]+wrap*length*base
                smooth = (edge(j+r+1)-edge(j-r))/(k*(2*r+1))
                add(smooth+(level-base))
        if x.min() >= 0:
            add(wave*(level/np.maximum(base, EPS)).clip(.25, 4))
        if n >= 2*p:
            b = np.clip(t//(2*p), 1, 3)*p
            slope = 2*(avg(b)-avg(2*b))/b
            distance = p + (h-1)//p*p
            drift = slope*(p-2*b*np.expm1((p-distance)/(2*b)))
            add(shifted+drift*(t >= 2*p), .5)
    return np.array(paths), np.array(prior)


def _pool(a):
    # Local smoothing along lead time, in units of each band's own risk.
    b = a.copy()
    d = np.diff(a, axis=0)/6
    b[:-1] += d
    b[1:] -= d
    return b


def _fit(e, prior, mass, effective):
    # e[band, model, case]. Fit an affine combination in error space.
    risk = (abs(e) @ mass[:, :, None]) + EPS
    # Bound the condition number when one path predicts a whole band exactly.
    scale = np.maximum(risk.min(1, keepdims=True), .001*risk.max(1, keepdims=True))
    e /= scale
    rel = np.minimum(1., scale/risk)
    p = prior[None, :, None]*_pool(rel)**4
    p /= p.sum(axis=1, keepdims=True)
    root = np.sqrt(p)
    k = np.arange(len(prior))
    ridge = .015+1.5/effective**.75
    weight = mass
    for i in range(3):
        gram = _pool((e*weight[:, None]) @ e.swapaxes(1, 2))
        gram *= root*root.swapaxes(1, 2)
        gram[:, k, k] += ridge[:, None]
        w = root*np.linalg.solve(gram, root)
        w = w.swapaxes(1, 2)
        w /= w.sum(axis=2, keepdims=True)
        if i == 0:
            mean = w
        if i < 2:
            err = (w @ e)[:, 0]
            weight = mass/np.maximum(.12, abs(err))
    return w[:, 0], mean[:, 0], p[:, :, 0]


def _deciles(v):
    n = v.shape[-1]
    i = ((n+1/3)*Q-2/3).clip(0, n-1)
    j = i.astype(int)
    a = np.sort(v, axis=-1)
    return a[..., j] + (i-j)*(a[..., np.ceil(i).astype(int)]-a[..., j])


def _calibrate(x, origin, train, future, y, w, prior, mass, eff, center):
    fit = (w[:, None] @ train)[:, 0]
    pred = w @ future
    err = y-fit
    # Learn which proxies for the local error scale actually work here.
    v = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    width = min(48, len(x)//4)
    rough = (v[origin]-v[origin-width])/width
    now = (v[-1]-v[-1-width])/width
    # Use the weighted second moment to avoid a band x path x H array.
    disagreement = np.sqrt(np.maximum(0, prior @ (future*future)-(prior @ future)**2))
    dev = train - (prior[:, None] @ train)
    past_sd = np.sqrt((prior[:, None] @ (dev*dev))[:, 0])
    one = x.min() >= 0
    past = np.stack([rough, past_sd, abs(fit)*one], 2)
    ahead = np.stack([np.full_like(pred, now), disagreement,
                      abs(pred)*one], 2)
    mu = mass[:, None] @ past
    z = ((past-mu)/(mu+EPS)).clip(-1, 3)
    dev = (abs(err)/((mass*abs(err)).sum(1, keepdims=True)+EPS)-1).clip(-1, 3)
    a = (mass[:, :, None]*z).swapaxes(1, 2)
    ridge = (.05+2/eff)[:, None, None]*np.eye(3)
    beta = np.linalg.solve(a @ z + ridge, a @ dev[:, :, None]).clip(0, 1)
    beta = _pool(beta)
    scale = (1 + (z @ beta)[:, :, 0]).clip(.3, 3)
    out = (1 + (((ahead-mu)/(mu+EPS)).clip(-1, 3) @ beta)[:, :, 0]).clip(.3, 3)
    r = err/scale
    q = _deciles(r)
    if r.shape[1] >= 128:
        q += .3*(_deciles(r[:, -r.shape[1]//4:])-q)
    mid = q[:, 4:5]
    spread = q-mid
    root = center[:, None]**.25
    spread = root*_pool(spread/root)
    spread *= 1+np.minimum(.3, 4/len(y[0])+1/eff[:, None])
    return pred, out, mid*eff[:, None]/(eff[:, None]+5), spread


def _intermittent(train, future, y, mean, mass):
    # Use the quadratic fit as an activity score even when the conditional
    # median is identically zero. Estimate CDFs on a grid in MAE units.
    score = (mean[:, None] @ train)[:, 0]
    unit = (mass*abs(y-score)).sum(1, keepdims=True)+EPS
    grid = np.array([0., .25, .5, 1., 2., 4., 8.])
    d = (score[:, None, :]/unit[:, None]-grid[:, None])/(.25+grid[:, None]/3)
    kernel = mass[:, None, :]/(1+d*d)**2
    trust = np.minimum(1., 12*kernel.sum(2))
    trust[:, -1] = 0.
    order = y.argsort()
    s = np.take_along_axis(y, order, 1)
    c = np.take_along_axis(kernel, order[:, None], 2).cumsum(2)
    idx = (c[:, :, None] < c[:, :, None, -1:]*Q[:, None]).sum(3)
    raw = s[np.arange(len(s))[:, None, None], idx]
    value = ((mean @ future)/unit).clip(0, grid[-1])
    j = np.searchsorted(grid, value).clip(1)-1
    frac = (value-grid[j])/(grid[j+1]-grid[j])

    def adjust(b, i, pred):
        l = j[b, i]
        a = frac[b, i, None]
        u = trust[b, l, None]*(1-a)
        v = trust[b, l+1, None]*a
        return (1-u-v)*pred + u*raw[b, l] + v*raw[b, l+1]

    return adjust


def _forecast(x, obs, h, config, sparse):
    n = len(x)
    ps, ac = config
    p = max(ps, default=1)
    start = max(3, n//4, p, n-max(768, 12*h[-1], 6*p))
    start = obs[obs.searchsorted(start-1)]+1
    if start >= n:
        return _deciles(x[obs])[:, None]+np.zeros(len(h))
    limit = min(h[-1], n//4, max(1, (n-start)//2))
    bands = 1+int(np.ceil(np.log(limit)/np.log(3)))
    centers = np.geomspace(1, limit, bands)[:, None]
    lo = np.ceil(centers/2).astype(int)
    hi = np.minimum(n-start, np.floor(1.5*centers).astype(int))
    # Stratify by observed target date; jitter leads independently of phase.
    count = min(256, 2*len(obs))
    r = np.arange(count)
    u = (r+(r*0.41421356237+.5)%1)/count
    v = (r*0.61803398875+.5)%1
    lead = lo+((hi-lo+1)*v).astype(int)
    first = obs.searchsorted(start+hi-1)
    available = len(obs)-first
    target = obs[first+(available*u).astype(int)]
    origin = target+1-lead
    if len(obs) < n:
        origin = obs[obs.searchsorted(origin)-1]+1
        lead = target+1-origin
    t = np.r_[origin.ravel(), np.full(len(h), n)]
    paths, prior = _paths(x, t, np.r_[lead.ravel(), h], ps, h[-1], sparse, ac)
    train = paths[:, :lead.size].reshape(len(paths), bands, count).swapaxes(0, 1)
    future = paths[:, lead.size:]
    y = x[target]
    mass = np.exp(2*(target+1-n)/(n-start))
    mass /= mass.sum(1, keepdims=True)
    center = lead.mean(1)
    e = train-y[:, None]
    risk = abs(e).mean(2).min(1)+EPS
    overlap = np.clip((risk/risk[0])**2, 1, center)
    eff = np.minimum(count, available[:, 0]/np.sqrt(center*overlap)).clip(1)
    w, mean, prob = _fit(e, prior, mass, eff)
    pred, scale, bias, spread = _calibrate(x, origin, train, future, y, w,
                                          prob, mass, eff, center)
    if sparse:
        adjust = _intermittent(train, future, y, mean, mass)

    # Interpolate at the same future phase. Extend the width at most diffusively.
    coord = np.interp(np.sqrt(h), np.sqrt(np.maximum.accumulate(center)), np.arange(bands))
    left = coord.astype(int)
    mix = (coord-left)[:, None]
    width = np.ptp(spread, axis=1)+EPS
    power = np.clip(np.log(width[-1]/width[0])/np.log(max(2, center[-1])), 0, .5)
    growth = np.minimum(2, np.maximum(1, h/center[-1])**power)[:, None]
    i = np.arange(len(h))

    def at(b):
        result = pred[b, i, None]+scale[b, i, None]*(bias[b]+growth*spread[b])
        return adjust(b, i, result) if sparse else result

    return ((1-mix)*at(left)+mix*at(np.minimum(left+1, bands-1))).T


def predict(y, H, m, freq):
    """Return nine ordered decile forecasts with shape (9, H)."""
    y = np.asarray(y, float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs) or not H:
        return np.zeros((9, H))
    h = np.arange(1, H+1)+len(y)-1-obs[-1]
    raw = y[obs]
    sign = -1 if raw.max() <= 0 else 1
    v = sign*raw
    positive = v.min() >= 0
    sparse = positive and np.mean(v == 0) >= .15
    obs -= obs[0]
    n = int(obs[-1])+1
    with np.errstate(all='ignore'):
        if len(v) >= 8:
            # Protect adjacent extremes (a change of level) when clipping.
            k = max(1, len(v)//100)
            lo, hi = np.partition(v, [k, -1-k])[[k, -1-k]]
            if lo == hi and k > 1:
                lo, hi = np.partition(v, [1, -2])[[1, -2]]
            pad = 3*(hi-lo)
            v = v.clip(min(lo-pad, np.maximum(v[1:], v[:-1]).min()),
                       max(hi+pad, np.minimum(v[1:], v[:-1]).max()))
        if v.min() == v.max():
            return np.full((9, H), sign*v[0])
        mag = abs(v[v != 0])
        i = int(.99*(len(mag)-1)) if len(v) >= 8 else len(mag)-1
        unit = np.partition(mag, i)[i]
        z = (v/unit).clip(-8, 8)
        curved = positive and z.max() > 2*z.min()
        if curved:
            pivot = max(np.median(z[z > 0]), z.max()/16)
            z = np.arcsinh(z/pivot)
        shift = 0. if curved else (z.max()+z.min())/2
        span = z.max()-z.min()
        if not span:
            return np.full((9, H), raw[-1])
        z = (z-shift)/span
        if len(v) < 8:
            a = .5/np.sqrt(h)
            q = (1-a)*_deciles(z)[:, None]+a*z[-1]
        else:
            x = z if n == len(v) else np.interp(np.arange(n), obs, z)
            q = _forecast(x, obs, h, _periods(x, int(m), freq), sparse)
        q = q.clip(z.min()-1, z.max()+1)*span+shift
        if curved:
            q = np.sinh(q)*pivot
        out = q.clip(0 if positive else -16, 16)*unit
        np.nan_to_num(out, copy=False, nan=v[-1])
        if positive and np.all(raw == np.rint(raw)):
            np.rint(out, out=out)
            if -1 <= raw.min() and raw.max() <= 1:
                np.minimum(out, 1, out=out)
        if sign < 0:
            out = -out[::-1]
        return np.maximum.accumulate(out, axis=0)
