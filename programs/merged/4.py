"""Direct forecasts with time-block calibration of the nine deciles."""
import numpy as np

Q = np.arange(1, 10)/10
EPS = 1e-10


def _cycles(x, m, freq):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = int(f[:len(f)-len(u)] or 1) or 1
    day = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24).get(u)
    cal = ([day, 7*day, day/24] if day else
           dict(D=[7, 365], B=[5, 260], W=[52], MS=[12], ME=[12],
                M=[12], Q=[4], QS=[4], QE=[4]).get(u, []))
    known = {round(p/k) for p in cal} | {m}
    # Extend the search window if needed to check a long calendar lag.
    longest = max((j for j in known if j <= 2*len(x)//3), default=1)
    x = x[-max(2048, 2*longest):]
    n = len(x)

    # Compare the variogram at p with its average over lags 1..p.
    t = np.arange(n)-(n-1)/2
    z = x-x.mean()
    z -= t*((t@z)/(t@t))
    cap = 4*np.sqrt((z@z)/n)
    z = z.clip(-cap, cap)
    a = np.fft.rfft(z, 1 << (2*n-1).bit_length())
    c = np.fft.irfft(a.real**2+a.imag**2)
    p = np.arange(2*n//3+1)
    s = np.r_[0., (z*z).cumsum()]
    v = (s[n-p]+s[n]-s[p]-2*c[:len(p)]).clip(0)/(n-p)
    v[0] = 0
    ref = v.cumsum()/p.clip(1)
    gain = (ref-v)/(ref+EPS)
    score = gain-.5-p/n
    score[n//4+1:] = -1
    for j in known:
        if 2 <= j < len(p):
            score[j] = gain[j] + (.25 if j == m else -1/np.sqrt(n-j))
    score[:2] = -1
    result = []
    for _ in range(2):
        j = int(score.argmax())
        if score[j] <= 0:
            break
        result.append(j)
        score[::j] -= max(0., gain[j])
        score[j] = -1
    return result


def _paths(x, t, h, periods, horizon, floor):
    # t is the number of available samples. No feature reads past t-1.
    n = len(x)
    c = np.r_[0., x.cumsum()]
    end = c[t]

    def avg(w):
        w = np.minimum(w, t)
        return (end-c[t-w])/w

    last = x[t-1]
    a, b = x[t-2], x[t-3]
    paths = [last, np.maximum(np.minimum(a, b), np.minimum(last, np.maximum(a, b)))]
    mass = [4, 1]

    def add(y, prior=1):
        paths.append(y)
        mass.append(prior)

    # Robust local level. The final forecast has only one distinct origin.
    if n >= 16:
        ends = t[:np.argmax(t == n)+1]
        span = np.minimum(ends, max(15, 2*horizon))
        index = ends[:, None]-1-((span-1)[:, None]*np.arange(15)+7)//14
        block = x[index]
        block.partition(7, axis=1)
        local = np.empty_like(last)
        local[:len(ends)] = block[:, 7]
        local[len(ends):] = block[-1, 7]
        add(local)
    for w in (4, 16, 64, 256, 1024):
        add(avg(w))
        if w >= n//2:
            break
    add(end/t)
    add(last+(last-a)*np.minimum(h, 2), .5)
    add(last+(last-b), .5)
    for w in (4, max(16, horizon), t//2):
        w = np.minimum(t//2, w)
        level = avg(w)
        slope = 2*(level-avg(2*w))/w
        d = h/(1+h/(4*w))
        add(level+slope*(d+(w-1)/2), .5)
    add(last+slope*d, .5)

    for p in periods:
        r = t-1-(-h % p)
        add(x[r])
        # Prefix sums along a phase, padded by one empty cycle.
        def phase(y):
            z = np.zeros((1+(n+p-1)//p, p))
            z[1:].ravel()[:n] = y
            z.cumsum(axis=0, out=z)
            return z.ravel()

        s = phase(x)
        cycles = t//p
        short = np.minimum(4, cycles)
        fast = (s[r+p]-s[r+p-short*p])/short
        if n > 2*p:
            add(fast)
        k = np.minimum(32, cycles)
        slow = (s[r+p]-s[r+p-k*p])/k
        if n > 5*p:
            add(slow)
        level = avg(p)
        base = avg(k*p)
        add(slow+level-base)
        if floor is not None:
            ratio = ((level-floor)/np.maximum(base-floor, EPS)).clip(0, 4)
            add(floor+(slow-floor)*ratio)

        # Match historical increments of exactly h steps, even across
        # a cycle boundary. Use level correction for very long leads.
        past = (t-1)//p
        back = np.minimum((h+p-1)//p, past)
        anchor = t-1-(back-1)*p
        count = np.minimum(k, past-back+1)
        def change(buf):
            return (buf[anchor]-buf[anchor-count*p])/count

        add((s[r+p]-s[r+p-count*p])/count + last-change(s), .5)
        w = int(np.sqrt(p))
        if w > 1:
            means = np.zeros(n)
            means[w-1:] = (c[w:]-c[:-w])/w
            q = np.minimum(short, (t-w)//p)
            buf = phase(means)
            effect = (buf[t-1] - buf[t-1-q*p])/q.clip(1)
            add(np.where(q > 0, fast+avg(w)-effect, fast))
        if p >= 24:
            width = p//24
            lo, hi = np.maximum(0, r-width), np.minimum(t, r+width+1)
            add((c[hi]-c[lo])/(hi-lo))

    mat = np.array(paths)
    mat.clip(-1 if floor is None else max(-1, floor), 2, out=mat)
    return mat, np.array(mass)


def _fit(e, prior, mass, effective, steps=3):
    """Affine correction to a convex forecast, separately at each lead."""
    m = mass[:, None]
    risk = (abs(e) @ m.swapaxes(1, 2)) + EPS
    best = risk.min(1, keepdims=True)
    w = prior[None, :, None]*(best/risk)**5
    w /= w.sum(1, keepdims=True)
    base = w.swapaxes(1, 2) @ e
    x = e-base
    # Penalize changes to weights in units of each path's own error.
    ridge = (.04+8/effective[:, None]) * (
        risk[:, :, 0]**2 + ((e*e) @ m.swapaxes(1, 2))[:, :, 0]) / prior
    i = np.arange(len(prior))
    wt = m
    for step in range(steps):
        a = x*wt
        gram = a @ x.swapaxes(1, 2)
        gram[:, i, i] += ridge + 1e-16
        try:
            delta = np.linalg.solve(gram, a @ base.swapaxes(1, 2))
        except np.linalg.LinAlgError:
            return w[:, :, 0], w[:, :, 0]
        coef = (w*(1+delta.sum(1, keepdims=True))-delta)[:, :, 0]
        if step == 0:
            mean = coef
        if step+1 < steps:
            dev = abs(base-delta.swapaxes(1, 2) @ x)
            scale = (dev*m).sum(2, keepdims=True)+EPS
            wt = m*scale/(dev+.125*scale)
    return coef, mean


def _learn(e, prior, mass, eff, future, sparse):
    weight, mean = _fit(e, prior, mass, eff)
    err = (weight[:, None] @ e)[:, 0]
    g, d, k = e.shape
    # Exchange the two time blocks. Blend the errors to account for the
    # difference between half-history and full-history estimation variance.
    halves = e.reshape(g, d, 2, k//2).swapaxes(1, 2)
    m = mass.reshape(2*g, -1)
    other, mu = _fit(halves.reshape(2*g, d, -1), prior,
                     m/m.sum(1, keepdims=True), eff.repeat(2)/2, 2)
    def held(coef):
        return (coef.reshape(g, 2, 1, d)[:, ::-1] @ halves).reshape(g, k)

    err = (err+2*held(other))/3
    if sparse:
        rank = ((mean[:, None] @ e)[:, 0]+2*held(mu))/3
        return err, weight @ future, rank, mean @ future
    return err, weight @ future, err, None


def _forecast(x, obs, h, periods, floor, sparse):
    n = len(x)
    periods = [p for p in periods if p <= obs[-4]]
    start = max(n//8, 3, max(periods, default=1)+1)
    j = min(obs.searchsorted(start-1), len(obs)-4)
    start = obs[j]+1
    if start < 3 or start <= max(periods, default=1):
        return np.quantile(x[obs], Q)[:, None] + np.zeros(len(h))
    span = max(1024, 12*h[-1], 4*start if periods else 0)
    limit = max(1, min(h[-1], n//4, (n-start)//2))
    mid = [1]
    while mid[-1] < limit:
        mid.append(min(3*mid[-1], limit))
    if len(mid) > 2 and mid[-1] < 1.5*mid[-2]:
        mid.pop(-2)
    mid = np.array(mid)[:, None]
    low = (mid+1)//2
    hi = np.minimum(3*mid//2, n-start)
    first = obs.searchsorted(np.maximum(start+hi-1, n-span))
    avail = len(obs)-first
    k = min(192, 2*avail.min())
    i = np.arange(k)
    u = (i+(i*(np.sqrt(2)-1)+.5) % 1)/k
    v = (i*((np.sqrt(5)-1)/2)+.5) % 1
    target = obs[first+(avail*u).astype(int)]
    lead = low+((hi-low+1)*v).astype(int)
    origin = target+1-lead
    if len(obs) < n:
        origin = obs[obs.searchsorted(origin)-1]+1
        lead = target+1-origin
    t = np.concatenate((origin.ravel(), np.full(len(h), n)))
    paths, prior = _paths(x, t, np.concatenate((lead.ravel(), h)),
                          periods, h[-1], floor)
    y = x[target]
    e = paths[:, :target.size].reshape(len(paths), *target.shape).swapaxes(0, 1)
    e -= y[:, None]
    age = (n-1-target)/np.minimum(span, n-start)
    mass = np.exp(-2*age)
    mass /= mass.sum(1, keepdims=True)
    # Infer overlap from the growth of changes, capped at diffusion.
    change = (mass*abs(e[:, 0])).sum(1)+EPS
    center = lead.mean(1)
    overlap = ((change/change[0])**2).clip(1, center)
    eff = np.minimum(k, avail[:, 0]/overlap).clip(1)
    err, pred, rank, key = _learn(e, prior, mass, eff, paths[:, target.size:], sparse)
    phase_scale = 1.
    if periods and n >= 8*periods[0]:
        # Estimate seasonal dispersion, counting a date forecast from
        # multiple origins only once. Pool relative errors across leads.
        p = periods[0]
        dev = abs(err)
        dev = (dev/(dev.mean(1, keepdims=True)+EPS)).clip(0, 4)
        dev -= dev.mean(1, keepdims=True)
        count = np.bincount(target.ravel(), minlength=n)
        dates = np.flatnonzero(count)
        loss = np.bincount(target.ravel(), dev.ravel(), minlength=n)
        phase = dates % p
        effect = np.bincount(phase, loss[dates]/count[dates], minlength=p)
        effect /= 16+np.bincount(phase, minlength=p)
        phase_scale = (1+effect[(n-1+h) % p]).clip(.5, 2)
    return _calibrate(x, origin, h, center, mass, eff, y, -err, pred, y+rank, key, phase_scale)


def _quant(a, mass):
    # Offset each CDF by its row number for a single binary search.
    order = a.argsort(1)
    values = np.take_along_axis(a, order, 1)
    w = np.take_along_axis(mass, order[:, None], 2)
    pos = w.reshape(-1, a.shape[1]).cumsum(1)
    pos /= pos[:, -1:]
    row = np.arange(len(pos))[:, None]
    pos += row
    ix = (pos.ravel().searchsorted(row+Q)-row*a.shape[1]).reshape(*mass.shape[:2], 9)
    return np.take_along_axis(values[:, None], ix, 2)


def _calibrate(x, origin, h, center, mass, eff, y, err, pred, rank, key, phase_scale):
    # Estimate the elasticity of MAE to local roughness.
    g, k = y.shape
    d = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    def rough(t):
        width = np.minimum(t, np.maximum(32, center[:, None].astype(int)))
        return np.log((d[t]-d[t-width])/width + .25*d[-1]/len(x)+EPS)

    z = rough(origin)
    avg = (z*mass).sum(1, keepdims=True)
    z -= avg
    e = abs(err)*mass
    mae = e.sum(1, keepdims=True)+EPS
    beta = ((z*e).sum(1, keepdims=True)/mae / ((z*z*mass).sum(1, keepdims=True)+.125))
    beta = beta.clip(0, 1)*eff[:, None]/(eff[:, None]+8)
    res = err/np.exp(beta*z)
    scale = np.exp(beta*(rough(len(x))-avg)).clip(.5, 2)
    q = _quant(res, mass[:, None])[:, 0]
    bias = q[:, 4:5]*4/(4+eff[:, None])
    # Interpolate only the two adjacent lead models at the requested phase.
    order = center.argsort()
    coord = np.interp(np.sqrt(h), np.sqrt(center[order]), np.arange(g))
    lo = coord.astype(int)
    frac = coord-lo
    band = order[np.stack([lo, np.minimum(g-1, lo+1)])]
    col = np.arange(len(h))
    f = pred[band, col]
    correction = q[band]
    sparse = key is not None
    if k >= 96 or sparse:
        # Conditional residuals or, near a point mass, raw observations.
        b = min(8, max(1, k//24))
        knots = np.sort(rank)[:, :k//b*b].reshape(g, b, -1).mean(2)
        width = .5*mae + np.ptp(knots, axis=1, keepdims=True)/b
        dist = (rank[:, None]-knots[:, :, None])/width[:, :, None]
        kernel = mass[:, None]/(1+dist*dist)**2
        levels = _quant(y if sparse else res, kernel)
        at = key[band, col] if sparse else f
        right = (knots[band] < at[:, :, None]).sum(2).clip(min(1, b-1), b-1)
        left = np.maximum(0, right-1)
        a, c = knots[band, left], knots[band, right]
        interp = ((at-a)/(c-a+EPS)).clip(0, 1)
        def local(v):
            p = v[band, left]
            return p+interp[:, :, None]*(v[band, right]-p)

        adj = local(levels)
        if sparse:
            # Far outside supported levels revert to translated errors.
            dist = abs(at-at.clip(a, c))/width[band, 0]
            trust = 1/(1+dist**2+(f/(4*mae[band, 0]))**2)
            zero = local(((kernel*(y[:, None] == 0)).sum(2)/kernel.sum(2))[:, :, None])
        else:
            signal = np.ptp(knots, axis=1)
            mix = .5*signal/(signal+mae[:, 0])*eff/(eff+16)
            correction += mix[band, None]*(adj-correction)

    spread = np.ptp(q, axis=1)+EPS
    first, last = order[0], order[-1]
    power = np.log(spread[last]/spread[first])/np.log(max(2, center[last]/center[first]))
    stretch = np.minimum(2, np.maximum(1, h/center[last])**np.clip(power, 0, .5))
    correction += ((stretch*phase_scale)[:, None]-1)*(correction-correction[:, :, 4:5])
    out = f[:, :, None] + scale[band]*(correction-bias[band])
    if sparse:
        out += trust[:, :, None]*(adj-out)
        out[zero*trust[:, :, None] >= Q] = 0
    return (out[0]+frac[:, None]*(out[1]-out[0])).T


def predict(y, H, m, freq):
    """Rows are marginal deciles, columns are forecast dates."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs) or not H:
        return np.zeros((9, H))
    raw = y[obs]
    if raw.min() == raw.max():
        return np.full((9, H), raw[-1])
    sign = -1 if raw.max() <= 0 else 1
    raw *= sign
    positive = raw.min() >= 0
    integer = positive and np.all(raw == np.rint(raw))
    h = np.arange(1, H+1)+len(y)-1-obs[-1]
    obs -= obs[0]
    n = obs[-1]+1
    with np.errstate(all='ignore'):
        mag = abs(raw[raw != 0])
        j = int(.99*(len(mag)-1))
        unit = np.partition(mag, j)[j]
        v = (raw/unit).clip(-8, 8)
        if len(v) >= 8:
            k = max(1, len(v)//100)
            a, b = np.partition(v, [k, -k-1])[[k, -k-1]]
            gap = 4*(b-a)
            if gap or (len(v) >= 10 and np.count_nonzero(v != a) == 1):
                low = min(a-gap, np.maximum(v[1:], v[:-1]).min())
                high = max(b+gap, np.minimum(v[1:], v[:-1]).max())
                v = v.clip(low, high)
        if v.min() == v.max():
            return np.full((9, H), np.partition(raw, len(raw)//2)[len(raw)//2]*sign)
        if positive:
            pivot = max(np.median(v), v.max()/16)
            v = np.arcsinh(v/pivot)
        low, high = v.min(), v.max()
        width = high-low
        if not width:
            return np.full((9, H), raw[-1]*sign)
        z = (v-low)/width
        if len(obs) < 8:
            a = .5/np.sqrt(h)
            result = a*z[-1]+(1-a)*np.quantile(z, Q)[:, None]
        else:
            x = z if len(obs) == n else np.interp(np.arange(n), obs, z)
            periods = _cycles(x, int(m), freq)
            sparse = positive and np.mean(raw == 0) >= .1
            floor = -low/width if positive else None
            result = _forecast(x, obs, h, periods, floor, sparse)
        pad = min(.7, width) if positive else width
        result = (low+width*result).clip(low-pad, high+pad)
        if positive:
            result = pivot*np.sinh(result.clip(0))
        out = np.nan_to_num(result*unit, nan=raw[-1])
        if integer:
            np.rint(out, out=out)
        if sign < 0:
            out = -out[::-1]
        return np.maximum.accumulate(out, axis=0)
