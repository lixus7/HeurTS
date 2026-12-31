"""Local level and amplitude registration with paired phase contrasts."""
import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.special import ndtri

Q = np.arange(1, 10)/10
E = 1e-10


def periods(n, m, freq):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    step = int(f[:len(f) - len(u)] or 1) or 1
    ps = {int(m)}
    sec = dict(S=1, T=60, MIN=60, H=3600, D=86400, B=86400).get(u)
    if sec:
        ps.update(round(86400*i/(sec*step)) for i in (1, 5 if u == 'B' else 7, 365.25))
    elif u and u[0] in 'WMQ':
        ps.add(round({'W':52, 'M':12, 'Q':4}[u[0]]/step))
    return sorted(p for p in ps if 2 <= p <= n//2)


def profile(x, p):
    n = len(x)
    k = min(100, n//p)
    local = smooth(x, p)
    if p%2 == 0: local = .5*(local + smooth(x, p, origin=-1))
    z = (x - local)[-k*p:].reshape(k, p)
    z = z - z.mean(1, keepdims=True)

    # Estimate how long shape deviations remain reproducible.
    d = z - z.mean(0)
    power = np.mean(d*d) + E**2
    persistence = max(0, 1 - np.mean(np.diff(z, axis=0)**2)/(2*power))
    w = np.exp(np.arange(1 - k, 1)/min(36/(1 + 16*persistence**2), k))
    w /= w.sum()
    b = .5*(w @ z + np.median(z, axis=0))
    scale = abs(z - b).mean(0)
    lim = 1.5*(scale + .4*scale.mean()) + E
    z = b + (z - b).clip(-lim, lim)

    def shrink(a):
        b = w @ a
        noise = (w @ w)*np.mean((a - b)**2)/(1 - w @ w)
        strength = max(0, 1 - 1.6*noise/(np.mean(b*b) + E**2))
        return b*strength
    if p >= 24:
        slow = smooth(z, 1 + 2*(p//24), axis=1, mode='wrap')
        b = shrink(slow) + shrink(z - slow)
    else: b = shrink(z)
    # A curve extracted from a few outlying days should not be repeated.
    energy = np.mean(b*b) + E**2
    projection = z @ b/(p*energy)
    consistent = np.clip(2*np.mean(projection > 0) - 1, 0, 1)
    b *= min(1, (k - 1)/4, 2*consistent)
    scale = ((scale + .4*scale.mean() + E)/(1.4*scale.mean() + E))**(k/(k + 10))
    if not b.any(): scale[:] = 1
    return b, scale


def predict(y, H, m, freq):
    """Forecast nine ordered marginal deciles without modifying history."""
    y = np.asarray(y, float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs): return np.zeros((9, H))
    v = y[obs]
    with np.errstate(all='ignore'):
        if len(v) >= 3:
            top = np.quantile(abs(v), .98, method='lower')
            if top == 0 and np.count_nonzero(v) < .05*len(v):
                return np.zeros((9, H))
            if top > 0:
                mask = abs(v)/100 <= top
                obs, v = obs[mask], v[mask]
        a, b = v.min(), v.max()
        if a == b: return np.full((9, H), a)
        if len(v) > 10 and np.count_nonzero(v != np.median(v)) == 1:
            return np.full((9, H), np.median(v))
        h = np.arange(H) + len(y) - obs[-1]
        obs -= obs[0]
        n = obs[-1] + 1
        scale = max(-a, b)
        x = np.interp(np.arange(n), obs, v/scale)
        if len(v) < 12:
            q = np.repeat(np.quantile(v/scale, Q)[:, None], H, 1)
        else:
            lo, med, hi = np.quantile(x, [.05, .5, .95])
            left = med - lo > 2*(hi - med) + E
            log = lo > 1e-5 and x.min() > 1e-6 and n < 100
            if left and n >= 100:
                unit = max(.08*(hi - lo), 2*np.median(abs(x - med)))
                x = np.arcsinh((x - med)/unit)
            elif log: x = np.log(x)
            elif a >= 0: x = np.sqrt(x)
            ps = periods(n, m, freq)
            if len(v) == n:
                for p in ps:
                    if n >= 3*p and np.array_equal(v[p:], v[:-p]):
                        return np.tile(v[-p:][(h - 1)%p], (9, 1))
            if ps and len(obs) < n:
                k = ps[0]
                # Fill holes relative to the usual phase, then restore phase.
                mu = np.bincount(obs%k, x[obs], minlength=k)
                ct = np.bincount(obs%k, minlength=k)
                mu = (mu + 2*x[obs].mean())/(ct + 2)
                x = np.interp(np.arange(n), obs, x[obs] - mu[obs%k]) + mu[np.arange(n)%k]
            q = core(x, h, ps, obs)
            if left and n >= 100: q = med + unit*np.sinh(q.clip(-8, 8))
            elif log: q = np.exp(q.clip(-60, 1))
            elif a >= 0: q = q.clip(0)**2
        q = np.nan_to_num(q.clip(0 if a >= 0 else -4, 0 if b <= 0 else 4)*scale)
        if np.all(v == np.rint(v)): q = np.rint(q)
        return np.maximum.accumulate(q, axis=0)


def partition(x, p):
    """Average 21 contiguous weekly splits and the no-split model."""
    k = min(52, len(x)//(7*p))
    a = (x - smooth(x, p*7))[-k*p*7:].reshape(k, 7, p)
    a -= a.mean(1, keepdims=True)
    g = np.array([((np.arange(7) - i)%7 < j)*1. for i in range(7) for j in range(1, 4)])
    g -= g.mean(1, keepdims=True)
    g /= np.linalg.norm(g, axis=1)[:, None]
    b = g @ a
    z = b.mean(0)
    err = b - z
    # Reduction in squared error when leaving out each week in turn.
    gain = (z*z - (err**2).mean(0)*(2*k - 1)/(k - 1)**2).mean(1)
    noise = np.mean(a*a) + E**2
    score = k*gain/noise
    w = np.exp((score - max(0, score.max())).clip(-60, 0))
    w /= w.sum() + len(w)*np.exp(-max(0, score.max()))
    return ((g.T*w) @ z).ravel()


def clock(x, h, ps):
    n = len(x)
    full = np.arange(-n, h[-1])
    profile_all = np.zeros(len(full))
    spread = np.ones(len(full))
    p0 = 0
    for p in ps:
        r = x - profile_all[:n]
        b, s = profile(r, p)
        if p%7 == 0 and p//7 in ps:
            group = partition(r, p//7)
            if np.any(group):
                rem, _ = profile(r - group[full[:n]%p], p)
                b = group + rem
        if not np.any(b): continue
        if not p0: p0 = p
        profile_all += b[full%p]
        spread *= s[full%p]
    return profile_all, spread, p0


def drift(x, h):
    # Direction is supported by disjoint subintervals of the recent
    # past. A one-off level change should not imply permanent growth.
    k = min(18, len(x) - 1)
    t = len(x) - 1 - np.arange(k + 1)
    block = max(1, k//6)
    dy = x[t[:k//block*block:block]] - x[t[block::block]]
    amount = abs(dy)
    signed = dy.sum()
    conf = np.clip((abs(signed) - amount.max())/(amount.sum() - amount.max() + E), 0, 1)
    limit = 2*np.median(amount) + E
    speed = dy.clip(-limit, limit)
    w = np.exp(-np.arange(len(dy))/3)
    velocity = (w @ speed)/w.sum()/block
    return velocity*conf*h/(1 + h/len(x))


def paired(x, h, p, s, u, gain, offset, center, spread):
    """At each arrival phase estimate the transport of the initial displacement."""
    n = len(x)
    if p < 2 or n < 6*p: return center, spread
    lim = min(n//4, h[-1])
    k = min(96, (n - lim - n//6)//p)
    if k < 5: return center, spread
    step = max(1, int(np.ceil(lim*k/11000)))
    d = np.unique(np.r_[1:lim + 1:step, lim])
    g = n - 1 - p*(np.arange(k, 0, -1) + (lim - 1)//p)
    i = g[:, None] + d
    A = offset[g]
    # Subtract each origin's fitted level, amplitude and initial deviation.
    # The remaining response measures a change in the deviation.
    Y = x[i] - u[g, None] - gain[g, None]*s[i] - A[:, None]
    decay = np.exp(2*np.arange(1 - k, 1)/k)[:, None]

    def fit(w, t):
        w = w/(w.sum(0) + E)
        a = w.T @ A
        m = (w*Y).sum(0)
        z = A[:, None] - a
        v = (w*z*z).sum(0)
        slope = ((w*Y*z).sum(0)/(v + 4*A.var()/k + E**2)).clip(-1.5, .6)
        return m + (t - a)*slope, Y - m - z*slope
    now = offset[-1]
    _, err = fit(decay, now)
    w = decay/(.45 + abs(err)/(abs(err).mean(0) + E))
    m = k*2//3
    # Exclude targets beyond the first validation origin for each lead.
    ready = i <= g[m]
    _, early = fit(decay*ready, now)
    skill = 1 - abs(early[m:]).mean(0)/(abs(Y[m:]).mean(0) + E)
    skill = np.where(ready.sum(0) >= 3, skill, 0)
    pred, err = fit(w, now)
    qr = np.quantile(err, Q, axis=0)
    pred += qr[4]
    qr -= qr[4].copy()
    if p > 12 and step == 1:
        pred = smooth(pred, 3)
        qr = smooth(qr, 3, axis=1)
        skill = smooth(skill, 5)
    est = np.interp(h, d, pred) + u[-1] + gain[-1]*s[n - 1 + h] + now
    wide = np.array([np.interp(h, d, z) for z in qr])
    trust = np.interp(h, d, (.5 + 2*skill).clip(0, 1))*k/(k + 10)*np.minimum(1, lim/h)
    trust /= 1 + ((now - A.mean())/(A.std() + E)/3)**2
    return center + trust*(est - center), spread + trust*(wide*1.6 - spread)


def core(x, h, ps, obs):
    n = len(x)
    s, sc, p = clock(x, h, ps)
    r = x - s[:n]
    # Learn the local affine coordinate system by projecting onto the calendar.
    # One varying intercept and gain per rolling window.
    span = min(n, max(10, 4*p, round(2*np.sqrt(n))))
    t = np.arange(1, n + 1)

    def avg(v, w=span):
        c = np.r_[0, v.cumsum()]
        return (c[t] - c[(t - w).clip(0)])/np.minimum(w, t)
    b = s[:n]
    mx, mb = avg(x), avg(b)
    vb = (avg(b*b) - mb**2).clip(0)
    reg = .08*vb + .12*avg((r - avg(r))**2) + E**2
    gain = ((avg(x*b) - mx*mb + reg)/(vb + reg)).clip(0, 3)
    u = mx - gain*mb
    e = x - u - gain*b
    dn = np.diff(e)
    noise = abs(dn).mean() + E
    dn = dn.clip(-3*noise, 3*noise)
    ratio = np.clip(-dn[1:] @ dn[:-1]/(dn @ dn + E**2), 0, .49)
    w = min(span//3, 1 + int(1.5*ratio/(.51 - ratio)))
    offset = avg(x, w) - u - gain*avg(b, w)

    # Learn survival of the deviation as a function of prediction horizon.
    lim = min(h[-1], n//4)
    a = np.unique(np.geomspace(1, lim, 15).round().astype(int))
    high = np.r_[a[1:] - 1, lim]
    D = .5*(a + high)
    count = min(400, n - lim - n//5)
    # Stratify the arrival dates, staggering the leads within each bin.
    z = np.arange(count)[:, None]
    lag = a + ((high - a + 1)*((z*.618034 + .5)%1)).astype(int)
    g = n//5 + (((z + .5)/count)*(n - n//5 - high)).astype(int)
    j = g + lag
    if len(obs) < n:
        # Both ends of these regression pairs must be real observations.
        j = obs[np.searchsorted(obs, j)]
        g = obs[(np.searchsorted(obs, j - lag + 1) - 1).clip(0)]
        lag = j - g
    frame = u[g] + gain[g]*s[j]
    delta = x[j] - frame
    A = offset[g]
    short = 1/(1 + (n/80)**2)

    # Separate short-lived excursions in amplitude from level changes.
    size = max(4, min(span//3, p//2)) if p else 4
    xb = avg(x, size)
    tb = avg(b, size)
    power = (avg(b*b, size) - tb**2).clip(0)
    cross = avg(x*b, size) - tb*xb
    penalty = .15*(vb + avg((x - xb)**2)) + E**2
    tilt = ((cross - power*gain)/(power + penalty)).clip(-2, 2)
    # Measure recent roughness relative to typical activity at these phases.
    length = max(6, round(np.sqrt(n)/2))
    dv = abs(np.diff(x, prepend=x[0]))
    typ = np.full(n, dv.mean())
    if p:
        typ = dv[-(n//p)*p:].reshape(-1, p).mean(0)[np.arange(-n, 0)%p]
    rate = np.log((avg(dv, length) + .08*dv.mean() + E)/(avg(typ, length) + .08*dv.mean() + E)).clip(-2, 2)

    def effects(t, d):
        j = t + d
        a = offset[t]
        ds = s[j] - b[t]
        prev = (t - d).clip(0)
        speed = offset[t] - offset[prev]
        X = [a, tilt[t]*ds, a*ds/(np.std(b) + E), gain[t]*ds*rate[t], speed]
        return np.stack(X, axis=-1)
    # Robust replay fit in the local coordinates, separated by lead time.
    X = effects(g, lag).transpose(1, 0, 2)
    sx = np.mean(abs(X), axis=1, keepdims=True) + E
    X = X/sx
    Y = (delta - A).T
    sy = abs(Y).mean(1, keepdims=True) + E
    Y = Y/sy
    wt = np.exp(2*(j.T - n)/n)/sc[j.T].clip(.3, 3)
    wt /= np.maximum(1, (np.max(abs(X), axis=2)/4)**2)
    wt /= wt.mean(1, keepdims=True)
    strength = (.15 + 3*D/n)[:, None, None]*np.diag([.15, 1, 1, 1, .65])

    def solve(w):
        L = X.transpose(0, 2, 1)*w[:, None, :]/count
        return np.linalg.solve(L @ X + strength, L @ Y[:, :, None])
    coef = solve(wt)
    err = Y - (X @ coef)[:, :, 0]
    coef = solve(wt/(.25 + abs(err)))*(1 - short)
    # Forward check of the effects, conditional on the estimated calendar.
    split = g.T + lag.T <= n*2//3
    early = solve(wt*split*1.5)
    hold = g.T >= n*2//3
    valid = Y - (X @ early)[:, :, 0]
    trust = ((abs(Y)*hold).sum(1) - (abs(valid)*hold).sum(1))/((abs(Y)*hold).sum(1) + E)
    trust = np.clip(.75 + trust*2, .1, 1)
    coef[:, 1:] *= trust[:, None, None]
    err = (Y - (X @ coef)[:, :, 0])*sy

    # Volatility response to the local activity and departure from the template.
    magnitude = np.log((abs(offset) + noise)/(abs(offset).mean() + noise))
    Z = np.stack([rate[g], magnitude[g].clip(-2, 2)], -1).transpose(1, 0, 2)
    norm = err/sc[j.T].clip(.3, 3)
    mag = abs(norm)/(abs(norm).mean(1, keepdims=True) + E)
    V = Z.transpose(0, 2, 1)/count
    penalty = (.08 + 2*D/n)[:, None, None]*np.eye(2)
    gamma = np.linalg.solve(V @ Z + penalty, V @ (mag.clip(0, 4) - 1)[:, :, None]).clip(0, 1)
    raw = norm/np.exp((Z @ gamma)[:, :, 0].clip(-1, 1))
    q = np.quantile(raw, Q, axis=1)
    bias = q[4].copy()
    q -= bias
    bias *= 1 - short
    horizon = np.maximum(1, h/lim)
    q = q*(1 - .7*short) + .7*short*ndtri(Q)[:, None]*noise*D**.45
    tail = np.array([rate[-1], magnitude[-1]])
    q *= np.exp((tail @ gamma[:, :, 0].T).clip(-1, 1))*(1.55 + .45*(1 - trust))
    ix = np.searchsorted(D, h).clip(1, len(D) - 1)
    alpha = ((h - D[ix - 1])/(D[ix] - D[ix - 1])).clip(0, 1)

    def at(v):
        return v[..., ix - 1]*(1 - alpha) + v[..., ix]*alpha
    y = u[-1] + gain[-1]*s[n - 1 + h]
    y += offset[-1] + at(bias) + short*drift(r, h)
    new = effects(np.full(len(h), n - 1), h).T

    def correction(k):
        z = new/sx[k, 0].T
        z[1:] = z[1:].clip(-5, 5)
        return np.sum(z*coef[k, :, 0].T, 0)*sy[k, 0]
    y += (1 - alpha)*correction(ix - 1) + alpha*correction(ix)
    y, wide = paired(x, h, p, s, u, gain, offset, y, at(q)*sc[n - 1 + h].clip(.3, 3)*horizon**.4)
    out = y + wide
    if x.min() == 0 and (x == 0).mean() > .05 and np.any(x > 0):
        # Learn the point mass at the lower bound, conditional on
        # predicted activity. Transport positive quantiles separately.
        fit = (x[j] - err.T).ravel()
        act = x[j].ravel()
        unit = abs(fit - act).mean() + E
        grid = np.linspace(0, 3, 7)
        a = (fit[None, :]/unit - grid[:, None])/(.7 + .4*grid[:, None])
        w = 1/(1 + a*a)**2
        prob = (w @ (act == 0))/(w.sum(1) + E)
        p0 = np.interp(y/unit, grid, prob, right=0)
        positive = x[x > 0]
        z = (Q[:, None] - p0)/(1 - p0 + E)
        vals = np.quantile(positive, z.clip(0, 1))
        blend = (p0*2).clip(0, 1)
        out = np.where(z <= 0, 0, (1 - blend)*out + blend*vals)
    return out
