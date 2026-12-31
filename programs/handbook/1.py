import numpy as np

_Q = np.arange(1, 10) / 10
_Z = np.array([-1.28155, -.84162, -.52440, -.25335, 0,
               .25335, .52440, .84162, 1.28155])


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = max(1, int(f[:len(f)-len(unit)] or 1))
    cycles = {'S': (86400, 3600, 60), 'T': (1440, 10080, 60),
              'MIN': (1440, 10080, 60), 'H': (24, 168),
              'D': (7, 365), 'B': (5, 260), 'W': (52,),
              'M': (12,), 'Q': (4,)}
    opts = [int(m)] + [p//k for p in cycles.get(unit, ()) if p % k == 0]
    # Compare equal-length stretches at all short lags. Require a peak
    # distinct from the usually high correlations at adjacent times.
    if n >= 32:
        z = x[-1024:]
        t = np.arange(len(z)) - (len(z)-1)/2
        z = z - z.mean() - t*((t @ z)/(t @ t))
        L = len(z)//3
        c = np.correlate(z, z[L:], mode='valid')[::-1]
        s = np.r_[0., np.cumsum(z*z)]
        power = (s[len(z)-L:] - s[:L+1])[::-1]
        r = 2*c / (power + power[0] + 1e-30)
        peaks = np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])) + 1
        if len(peaks):
            p = int(peaks[np.argmax(r[peaks])])
            if p > 1 and r[p] > .5 and r[p] - r[1:p].min() > .3:
                opts.insert(0, p)

    ps = []
    for p in dict.fromkeys(opts):
        if 2 <= p <= n//2:
            c = n//p
            if c >= 4:
                a = x[-c*p:].reshape(c, p)
                a = a-a.mean(1, keepdims=True)
                v = a.sum(0)
                if v @ v <= 1.5*np.sum(a*a):
                    continue
            ps.append(p)
            if len(ps) == 2:
                break
    return ps


def _sparse(y, ix, hs, ps):
    # Arrival and size use separate empirical distributions.
    b = (y > 0).astype(float)
    age = np.arange(len(y))[::-1]
    w = np.exp(-age / min(128, max(16, len(y)/3)))
    w /= w.sum()
    p = w @ b
    future = ix[-1] + hs
    prob = np.full(len(hs), p)
    pos = y[b > 0]
    scale = np.ones(len(hs))
    best = 0
    for a in ps:
        j = ix % a
        count = np.bincount(j, minlength=a)
        hits = np.bincount(j, b, minlength=a)
        # Estimate the fraction of cross-phase variance above sampling noise.
        diff = hits - count*b.mean()
        signal = (diff*diff).sum()
        noise = (len(y)-1)*b.var()
        strength = max(0., 1-noise/(signal+1e-30))
        if strength > best:
            best = strength
            ph = future % a
            raw = (hits + 2*p)/(count+2)
            prob = p + strength*(raw[ph]-p)
            mag = np.bincount(j, y, minlength=a)
            scale = ((mag/pos.mean()+8)/(hits+8))[ph] ** .5
    adj = ix[1:] == ix[:-1]+1
    if adj.sum() >= 8:
        centered = b - b.mean()
        corr = np.mean((centered[1:]*centered[:-1])[adj])/(b.var()+1e-15)
        prob += (b[-1]-p)*np.clip(corr-best, 0, .98)**hs
    u = 1 - (1-_Q[:, None])/np.clip(prob, 1e-12, 1)
    order = np.argsort(pos)
    mass = w[b > 0][order]
    cdf = np.cumsum(mass)/mass.sum()
    size = pos[order[np.searchsorted(cdf, u).clip(0, len(pos)-1)]]
    return np.where(u > 0, size*scale, 0)


def _trend(x):
    n = len(x)
    t = np.arange(n) - (n-1)/2
    b = (t @ x)/(t @ t)
    e = x - x.mean() - t*b
    k = n//2
    u = t[:k]-t[:k].mean()
    left, right = u @ x[:k], u @ x[-k:]
    if left*right <= 0 or b*left <= 0:
        return 0., 0.
    agree = 2*min(abs(left), abs(right))/(abs(left)+abs(right))
    noise = e.std()/(n*abs(b))
    share = agree / (1 + (3*noise)**2)
    return b*share, noise


def _design(x, mask, origins, target, ps, mix):
    # Origins are prefix lengths. All sums end before the forecast origin.
    n = len(x)
    s = np.r_[0., np.cumsum(x)]

    def avg(k):
        a = np.maximum(0, origins-k)
        return (s[origins]-s[a])/(origins-a)

    last = x[origins-1]
    level = mix*last + (1-mix)*avg(16)
    rows = [last-level, x[np.maximum(0, origins-2)]-last]
    rows += [avg(k)-level for k in (4, 16, 64, 256, n)]
    for p in ps:
        # Cumulative sums down each seasonal phase, including incomplete cycles.
        j = target - ((target-origins)//p+1)*p
        end = origins-1

        # Index zero holds the empty prefix.
        def accum(y):
            v = np.zeros((1+(n-1)//p, p))
            v.ravel()[:n] = y
            v.cumsum(axis=0, out=v)
            return np.concatenate(([0.], v.ravel()))

        a = accum(x*mask)
        c = None if mask.all() else accum(mask)

        def phase(i, length):
            now = np.maximum(0, i+1)
            prev = np.maximum(0, now-length*p)
            val = a[now] - a[prev]
            if c is None:
                cnt = np.minimum(length, (i//p)+1)
            else:
                cnt = c[now] - c[prev]
            return np.where(cnt > 0, val / np.maximum(1, cnt), level)

        recent = phase(j, 4)
        rows.extend([np.where((j >= 0) & mask[j], x[j]-level, 0),
                     recent-level, phase(j, 24)-level, avg(4*p)-level,
                     recent-phase(end, 4)])
        # Average a narrow neighborhood in each cycle to denoise broad peaks.
        if p >= 24:
            r = max(1, p//48)
            right = j+r+1
            right -= p*(right > origins)
            # Pool up to four complete neighborhoods before the origin.
            csum = accum(np.concatenate((np.zeros(2*r), s[2*r+1:]-s[:-2*r-1])))
            b = np.maximum(0, right-4*p)
            cnt = np.minimum(4, (right-2*r-1)//p+1)
            val = csum[np.maximum(right, 0)] - csum[b]
            rows.append(np.where(cnt > 0, val/((2*r+1)*np.maximum(1, cnt))-level, 0))
    return level, np.array(rows)


def _fit(X, d, weight, ne, delta, h, span):
    # One ridge solution followed by two smoothed absolute-loss updates.
    _, f, k = X.shape
    eye = np.eye(f)
    w = weight
    var = (weight*d*d).sum(1)
    floor = 1e-10*(var + np.einsum('ijk,ijk->i', X, X)/(f*k)) + 1e-25
    penalty = var/(ne+1) + floor
    for i in range(3):
        A = X*w[:, None, :]
        C = A @ X.transpose(0, 2, 1) + penalty[:, None, None]*eye
        beta = np.linalg.solve(C, A @ d[:, :, None])[:, :, 0]
        e = d - (beta[:, None, :] @ X)[:, 0]
        if i < 2:
            mae = (weight*abs(e)).sum(1)
            sig = mae**2 + floor
            persist = (1 - delta/(2*sig)).clip(0, 1)
            effective = 1/(1/ne + persist*(h - 1)/span)
            penalty = (3*sig + var/ne)/(effective+1) + floor
            w = weight / np.sqrt(e*e + sig[:, None]/(4**(i+1)))
            w /= w.sum(1, keepdims=True)
    return beta, e, effective


def _direct(x, mask, hs, ps):
    n = len(x)
    trend, noise = _trend(x)
    x = x - trend*np.arange(1-n, 1)
    delta = np.mean(np.diff(x)**2)
    mix = np.clip(1-delta/(2*x.var()+1e-25), 0, 1)**2
    # Pair ordered historical targets with a spread of leads in each band.
    limit = min(hs[-1], n//4)
    g = 1 + int(round(np.log(limit)/np.log(3)))
    h = np.rint(np.exp(np.linspace(0, np.log(limit), g)))
    cut = np.r_[1, np.floor(np.sqrt(h[:-1]*h[1:]))+1, limit+1].astype(int)
    valid = np.flatnonzero(mask)
    k = min(256, len(valid)//2)
    # Incommensurate rotations for leads and times avoid sampling a fixed phase.
    order = (np.arange(k)*.61803398875) % 1
    leads = cut[:-1, None] + (np.diff(cut)[:, None]*order).astype(int)
    first = np.searchsorted(valid, np.maximum(cut[1:]+1, n//4+cut[1:]-2))
    first = np.minimum(first, len(valid)-1)
    strata = (np.arange(k) + (np.arange(k)*.41421356237)%1)/k
    t = valid[first[:, None] + ((len(valid)-first[:, None])*strata).astype(int)]
    t[:, -1] = valid[-1]
    o = t+1-leads
    weight = 1+t/n
    if not mask.all():
        # Move the origin back to a real observation before the target.
        prefix = np.maximum.accumulate(np.where(mask, np.arange(1, n+1), 0))
        prev = prefix[o-1]
        weight *= leads/(leads+o-prev)
        o = prev
    origins = np.r_[o.ravel(), np.full(len(hs), n)]
    target = np.r_[t.ravel(), n-1+hs]
    base, features = _design(x, mask, origins, target, ps, mix)
    X = features[:, :g*k].reshape(-1, g, k).transpose(1, 0, 2).copy()
    d = x[t] - base[:g*k].reshape(g, k)
    weight /= weight.sum(1, keepdims=True)
    ne = np.minimum(k, len(valid)-first)
    beta, e, eff = _fit(X, d, weight, ne, delta, h, n-t[:, 0])

    # Blend signed errors with a symmetric small-sample estimate.
    ordered = np.sort(e, axis=1)
    z = (_Q*(k+1)-1).clip(0, k-1)
    i = z.astype(int)
    quant = ordered[:, i] + (z-i)*(ordered[:, np.ceil(z).astype(int)]-ordered[:, i])
    sig = np.mean(abs(e), 1)*np.sqrt(np.pi/2)
    # Compensate modestly for fitting on the same history.
    inflation = np.sqrt(1 + 4/ne)
    sig *= inflation
    confidence = eff/(eff+16)
    offsets = (confidence[:, None]*quant +
               (1-confidence[:, None])*sig[:, None]*_Z)
    # Pool normalized absolute errors by phase, shrinking thin groups to one.
    spread = np.ones(len(hs))
    if ps:
        phase = ps[0]
        j = t.ravel() % phase
        err = abs(e)/(np.mean(abs(e), 1, keepdims=True)+1e-15)
        count = np.bincount(j, minlength=phase)
        mag = np.bincount(j, err.ravel().clip(max=4), minlength=phase)
        spread = ((mag+16)/(count+16))[(n-1+hs) % phase].clip(.3, 2)
    idx = np.interp(np.log(hs), np.log(h), np.arange(g))
    lo = idx.astype(int)
    hi = (lo+1).clip(max=g-1)

    def interp(a):
        return (a[lo] + (a[hi]-a[lo])*(idx-lo)[:, None]).T

    center = base[g*k:] + (features[:, g*k:]*interp(beta)).sum(0)
    center += trend*hs/(1+noise*hs*4/n)
    q = interp(offsets)
    extra = (hs/h[-1]).clip(1, 4)**(.5*mix)
    return center + q[4] + (q-q[4])*spread*extra


def predict(y, H, m, freq):
    """Return the nine marginal deciles for the next H points on the input grid."""
    y = np.asarray(y, float)
    ix = np.flatnonzero(np.isfinite(y))
    if not len(ix):
        return np.zeros((9, H))
    obs = y[ix]
    if obs.min() == obs.max():
        return np.full((9, H), obs[-1])
    hs = np.arange(1, H+1) + (len(y)-1-ix[-1])
    ix = ix-ix[0]
    n = ix[-1]+1
    nonneg = obs.min() >= 0
    count = nonneg and (obs == np.rint(obs)).all()
    with np.errstate(all='ignore'):
        # Normalize before differencing. Cap the influence of extreme spikes.
        rank = max(2, len(obs)//100)
        scale = np.partition(abs(obs), -rank)[-rank] or abs(obs).max()
        v = (obs/scale).clip(-16, 16)
        med = np.median(v)
        rank = max(2, len(v)//40)
        radius = 4*np.partition(abs(v-med), -rank)[-rank]
        extreme = abs(v-med) > radius
        if extreme.any() and (radius > 0 or med != 0):
            isolated = extreme.copy()
            isolated[1:] &= ~extreme[:-1]
            isolated[:-1] &= ~extreme[1:]
            v[isolated] = v[isolated].clip(med-radius, med+radius)
        root = nonneg and v.std() > .4*v.mean()
        x = np.sqrt(v) if root else v
        mask = np.zeros(n, bool)
        mask[ix] = True
        full = x if n == len(x) else np.interp(np.arange(n), ix, x)
        ps = _periods(full, m, freq)
        for p in ps:
            if n == len(obs) and np.array_equal(obs[:-p], obs[p:]):
                return np.tile(obs[-p:][(hs-1) % p], (9, 1))
        sparse = nonneg and np.mean(v == 0) >= .3 and np.any(v > 0)
        if sparse and np.mean(np.diff(x)**2) >= .6*x.var():
            q = _sparse(v, ix, hs, ps)
        elif len(v) < 10:
            q = (.5*x[-1] + .5*np.quantile(x, _Q)[:, None]) + np.zeros(H)
            if root:
                q = q**2
        else:
            q = _direct(full-x[-1], mask, hs, ps) + x[-1]
            if root:
                q = q.clip(0)**2
            # Bound extrapolation when the requested horizon dwarfs the history.
            low, high = v.min(), v.max()
            q = q.clip(low-(high-low), high+(high-low))
        if nonneg:
            q = q.clip(0)
        elif obs.max() <= 0:
            q = q.clip(max=0)
        q = np.nan_to_num(q*scale, nan=obs[-1])
        if count:
            q = np.rint(q)
            if obs.max() == 1:
                q = q.clip(max=1)
        return np.maximum.accumulate(q, axis=0)
