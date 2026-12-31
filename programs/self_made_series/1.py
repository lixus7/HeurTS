import numpy as np

_PROBS = np.arange(1, 10) / 10


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    periods = [m]
    if unit in ('S', 'SEC', 'T', 'MIN', 'H', 'D'):
        day = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, D=1)[unit]
        periods.extend(round(day * d / k) for d in (1, 7, 365))
    elif unit in ('W', 'M', 'ME', 'MS', 'Q', 'QE', 'QS'):
        periods.append(round((52 if unit == 'W' else 12 if unit[0] == 'M' else 4) / k))
    periods = {int(p) for p in periods if 2 <= p <= 3*n//4}

    # Search for one additional sharp peak after removing slow level changes.
    if n >= 48:
        w = n//8
        sums = np.empty(n+2*w+1)
        sums[:w+1] = x[0]
        sums[w+1:n+w+1] = x
        sums[n+w+1:] = x[-1]
        sums.cumsum(out=sums)
        z = x - (sums[2*w+1:]-sums[:-2*w-1])/(2*w+1)
        size = 1 << (2*n-1).bit_length()
        a = np.fft.rfft(z, size)
        ac = np.fft.irfft(a.real**2 + a.imag**2)[:n//2+1]
        peaks = np.flatnonzero((ac[2:-1] > ac[1:-2]) & (ac[2:-1] >= ac[3:])) + 2
        peaks = peaks[peaks <= n//4]
        if len(peaks):
            score = ac[peaks] + ac[peaks*2]*.6
            score -= np.minimum.accumulate(ac)[peaks]*.3
            p = peaks[score.argmax()]
            if ac[p] > max(.22,3/np.sqrt(n))*ac[0] and ac[p]-min(ac[:p])>.2*ac[0]:
                periods.add(p)
    return sorted(periods)


def _cycle(z, p):
    # Align complete cycles at the right edge. Remove level and secular drift.
    c = min(len(z)//p, 32)
    a = z[-c*p:].reshape(c, p)
    level = a.mean(1)
    drift = (level[-1] - level[0]) / (c-1)
    a = a - level[:, None] - drift * ((np.arange(p) - (p-1)/2) / p)

    def shrink(v):
        # Two noise powers protect against chance agreement across phases.
        pattern = v.mean(0)
        power = pattern @ pattern
        noise = ((v - pattern)**2).sum() / (c * (c-1))
        return pattern * max(0., 1 - 2 * noise / (power + 1e-24))

    if p < 24:
        return shrink(a)
    # Separate smooth daily/annual variation from individual phase effects.
    r = p // 24
    u = np.concatenate((a[:, -r-1:], a, a[:, :r]), axis=1).cumsum(1)
    low = (u[:, 2*r+1:] - u[:, :-2*r-1]) / (2*r+1)
    return shrink(low) + shrink(a-low)


def _phase(x, p, both=False):
    # Same-phase trailing expectations, indexed by the latest usable date.
    n = len(x)
    s = np.zeros(n+(-n % p))
    s[:n] = x
    s = s.reshape(-1, p)
    s.cumsum(axis=0, out=s)
    count = np.arange(1, len(s)+1)[:, None]
    slow = (s/count).ravel()[:n]
    if not both:
        return slow
    s[4:] -= s[:-4]
    fast = (s/np.minimum(count, 4)).ravel()[:n]
    return fast, slow


def _combine(X, y, weight, cost, h, delta, span):
    # All bands solve together. Unit-sum coefficients turn the error
    # of the combination into the same combination of individual errors.
    g, n, k = len(h), len(y), len(X)
    e = X[:, :g*n].reshape(k, g, n).transpose(1, 0, 2)
    e -= y
    mae = np.abs(e[:, 0]).mean(axis=1)
    # Random-walk errors overlap for about h dates. Correct for thinning.
    overlap = np.clip((mae / (delta + 1e-14))**2, 1, h)
    dep = np.maximum(1, overlap*n/span)
    penalty = (.02 + 8*dep[:, None]/n) * cost
    d = np.arange(k)
    w = weight
    rhs = np.ones((g, k, 1))
    for step in range(3):
        cov = (e*w) @ e.swapaxes(1, 2)
        cov[:, d, d] += penalty*cov[:, d, d] + 1e-20
        b = np.linalg.solve(cov, rhs).swapaxes(1, 2)
        b /= b.sum(axis=2, keepdims=True)
        err = b @ e
        if step < 2:
            a = abs(err)
            w = weight / np.maximum(a, .25*a.mean(axis=2, keepdims=True)+1e-12)
    b = b.clip(-np.minimum(.3,n/dep[:,None,None]/200),1.5)
    b /= b.sum(axis=2,keepdims=True)
    return b[:, 0], -(b@e)[:, 0], dep, overlap


def _quantiles(a):
    # Linear interpolation of order statistics on the last axis.
    s = np.sort(a)
    i = (s.shape[-1]-1)*_PROBS
    j = i.astype(int)
    return s[..., j] + (i-j)*(s[..., j+1]-s[..., j])


def _distribution(y, err, pred, dep, band, ratio, sparse, overlap):
    g, n = err.shape
    r = _quantiles(err)
    if n >= 128:
        r = .65*r + .35*_quantiles(err[:, -max(64, n//4):])
    r -= r[:, 4:5] * (8*dep / (n+8*dep))[:, None]
    q = r[band]
    bins = min(8, n//(24 if sparse else 64))
    if bins >= 2:
        # Estimate conditional skew and spread at similar fitted levels.
        f = y - err
        row = np.arange(g)[:, None, None]
        ranks = np.arange(bins*(n//bins)).reshape(bins, -1)
        order = np.argsort(f)[:, ranks*(n-1)//(ranks.size-1)]
        centers = f[row, order].mean(axis=2)
        local = _quantiles(err[row, order])
        j = (centers[band] < pred[:, None]).sum(axis=1).clip(1, bins-1)
        left = centers[band, j-1]
        a = ((pred-left)/(centers[band, j]-left+1e-14)).clip(0, 1)

        def interpolate(z):
            return (1-a[:, None])*z[band, j-1] + a[:, None]*z[band, j]

        adj = interpolate(local)
        blend = (.6 / np.sqrt(dep[band]))[:, None]
        q = q + blend*(adj-q)
    expand = 1 + np.minimum(.35, (4+dep)/n)
    width = expand[band] * np.sqrt(1 + (ratio-1)*np.minimum(1, (overlap[band]-1)/4))
    result = pred + q.T*width
    if sparse:
        # Preserve the atom at zero unless there is a strong predictable
        # signal (e.g. repeated on/off cycles).
        weak = abs(err).mean(axis=1) >= .5*abs(y).mean()
        direct = interpolate(_quantiles(y[order])) if bins >= 2 else _quantiles(y)
        result = np.where(weak[band], direct.T.reshape(9, -1), result)
    return result


def _forecast(x, observed, H, gap, periods, sparse):
    n = len(x)
    horizon = np.arange(gap+1, gap+H+1)
    cap = min(n//4, gap+H)
    edges = np.array([1, 4, 12, 36, 108, 324])
    edges = edges[(edges > gap) & (edges < cap)]
    upper = np.append(edges, cap)
    lower = np.append(min(gap+1, cap), edges+1)
    mid = (lower+upper)/2
    band = edges.searchsorted(horizon)
    # Use the same target dates across lead bands. Compress older data
    # more strongly, keeping some consecutive observations at the end.
    start = max([cap+1] + [((cap+p-1)//p)*p for p in periods])
    u = observed[observed.searchsorted(start):]
    limit = 384
    if len(u) > limit:
        i = np.arange(limit)
        u = u[i + ((len(u)-limit)*(1-(1-i/(limit-1))**2)).astype(int)]
    length = len(u)
    if length < 3:
        return _quantiles(x[observed])[:, None].repeat(H, axis=1)
    frac = (np.arange(length)*.61803398875) % 1
    leads = lower[:, None] + ((upper-lower+1)[:, None]*frac).astype(int)
    h = np.concatenate((leads.ravel(), horizon))
    t = np.concatenate(((u-leads).ravel(), np.full(H, n-1)))
    targets = t+h
    last = x[t]
    total = np.empty(n+1)
    total[0] = 0
    x.cumsum(out=total[1:])

    stop = t+1
    prefix = total[stop]

    def avg(w):
        l = np.maximum(0, stop-w)
        return (prefix-total[l]) / (stop-l)

    X = np.empty((8+7*len(periods), len(t)))
    cost = []

    def add(values, penalty=1.):
        X[len(cost)] = values
        cost.append(penalty)

    add(last, .45)
    for w in (4, 16, 64, 256, 1024):
        if w <= n:
            add(avg(w))
    add(x[t-1], 2.)
    # Correct the distance between window centers for short prefixes.
    w = (mid+1).astype(int).clip(2, max(2, n//6))
    w = np.concatenate((w.repeat(length), w[band]))
    a = avg(w)
    short = np.minimum(w, t+1)
    distance = (np.minimum(3*w, t+1)-short)/2
    trend = (a-avg(3*w))/np.maximum(distance, 1)
    add(a + trend*((short-1)/2 + np.minimum(h, distance)), 3.)
    end = np.arange(1, n+1)
    scale_shift = x.mean()/4 if x.min() >= 0 and not sparse else 0
    for p in periods:
        lag = ((h+p-1)//p)*p
        j = targets-lag
        add(x[j])
        if n > 2*p:
            fast, slow = _phase(x, p, True)
            add(fast[j])
            if n > 6*p:
                add(slow[j])
        level = (total[1:]-total[np.maximum(0, end-p)])/np.minimum(p, end)
        level[:p-1] = level[p-1]
        shape = _phase(x-level, p)
        add(np.where(t >= p-1, level[t]+shape[j], x[j]))
        if p >= 4 and scale_shift:
            # Smoothly rescale seasonal amplitude when the level changes.
            relative = _phase(x/(level+scale_shift+1e-12), p)
            scaled = relative[j]*(level[t]+scale_shift)
            add(np.where(t >= p-1, scaled, x[j]))
        old = np.where(t >= lag, t-lag, np.maximum(t-p, 0))
        add(x[j]+last-x[old], 2.)
        if p >= 24:
            radius = p//24
            right = np.minimum(j+radius, t)
            left = np.maximum(j-radius, 0)
            add((total[right+1]-total[left])/(right-left+1))

    X = X[:len(cost)]
    recency = 1/(1+(n-1-u)/max(96, n/4))
    delta = np.abs(np.diff(x)).mean()
    b, err, dep, overlap = _combine(X, x[u], recency, cost, mid, delta, n-start)
    pred = (b[band].T*X[:, -H:]).sum(axis=0)
    ratio = (horizon/mid[band]).clip(.5, 3)
    return _distribution(x[u], err, pred, dep, band, ratio, sparse, overlap)


def _atoms(x, obs, periods, h, q):
    # Compare between-phase variance to the sampling noise of phase means.
    y = x[obs]
    n = len(x)
    score = 0.
    prior = np.quantile(y,_PROBS,method='inverted_cdf')[:,None]
    estimates = prior
    for p in periods:
        if 4*p > len(y):
            continue
        a = obs%p
        count = np.bincount(a,minlength=p)
        means = np.bincount(a,y-y.mean(),minlength=p)/np.maximum(count,1)
        power = (means*means)@count/(y.var()+1e-18)
        gain = (power-p)/(len(y)-p)
        if gain>score and power>p+2*np.sqrt(p):
            score = gain
            size = min(48,max(2,round(1/gain)))
            pseudo = np.quantile(y,(np.arange(size)+.5)/size,method='inverted_cdf')
            data = np.full((p,(n+p-1)//p+size),np.inf)
            data[:,:size] = pseudo
            data[a,size+obs//p] = y
            data.sort(axis=1)
            rank = (_PROBS[:,None]*(count+size)).astype(int)
            estimates = data[np.arange(p),rank][:,(n-1+h)%p]
            if gain>.2:
                mean = x[-(n//p*p):].mean()
                ratio = x[-3*p:].mean()/(mean+1e-14)
                estimates *= np.clip(ratio,.4,2.5)
    return estimates+min(.75,.25+score)*(q-estimates)


def _anchor(x, pred, m):
    # Prefer a recent mean when the level wanders substantially.
    n = len(x)
    lag = min(12,n//8)
    noise = abs(x[lag:]-x[:-lag]).mean()+1e-12
    k = n//4
    move = abs(x[k:]-x[:-k]).mean()
    weight = np.clip(1.3-1.5*noise/(move+1e-12),0,.85)
    change = abs(np.diff(x)).mean()+1e-12
    w = round(min(n, max(1, 3*(change/noise)**2)))
    if noise < 1.25*change:
        w = min(12,n//8)
    if m>1 and m<n//6 and abs(x[m:]-x[:-m]).mean()<.8*noise:
        return 0.
    a = x[-w:].mean()
    return weight*(a-pred)


def predict(y, H, m, freq):
    """Nine marginal deciles, in ascending order, one column per lead."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs) or H == 0:
        return np.zeros((9, H))
    v = y[obs]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    gap = len(y)-1-obs[-1]
    obs = obs-obs[0]
    n = int(obs[-1])+1
    integer = np.all(v == np.rint(v))
    positive = v.min() >= 0
    negative = v.max() <= 0
    sparse = (positive or negative) and np.mean(v == 0) >= .22

    # Scale before differencing to avoid overflow.
    with np.errstate(all='ignore'):
        k = max(1, len(v)//100)
        scale = np.partition(abs(v), len(v)-1-k)[len(v)-1-k]
        if scale == 0:
            scale = abs(v).max()
        z = np.clip(v/scale, -4, 4)
        pivot = 0.
        if not sparse and len(z)>=32:
            # Limit isolated impulses relative to typical increments.
            d = np.diff(z)
            if abs(d[-1])>2*abs(d[:-1]).max():
                z[-1] = z[-2]
                d[-1] = 0.
            cap = 7*np.median(abs(d))
            if cap:
                excess = np.minimum(abs(d[:-1]), abs(d[1:]))-cap
                z[1:-1] -= np.sign(d[:-1])*np.maximum(0, excess)*(d[1:]*d[:-1]<0)
            if positive or negative:
                level = abs(z[1:]+z[:-1])
                diff = abs(np.diff(z))
                cov = (diff-diff.mean())@level
                if cov>.15*len(diff)*diff.std()*level.std():
                    pivot = max(np.median(abs(z))*.35,.02)
                    z = np.arcsinh(z/pivot)
        x = np.interp(np.arange(n), obs, z)
        if len(v) < 6:
            q = np.repeat(np.quantile(z, _PROBS)[:, None], H, axis=1)
        else:
            periods = _periods(x,m,freq)
            fixed = np.zeros(H)
            if not sparse:
                idx = np.arange(n+gap+H)-n
                for p in periods:
                    if n >= 3*p:
                        pattern = _cycle(x,p)[idx%p]
                        x -= pattern[:n]
                        fixed += pattern[-H:]
            time = np.arange(n)-(n-1)/2
            slope = (time @ x)/(time @ time)
            r2 = slope**2 * (time @ time)/(n*x.var()+1e-20)
            if 1 < m <= n//2:
                lag = n//2//m*m
                d = x[lag:]-x[:-lag]
                ss = d.mean()/lag
                evidence = d.mean()**2/(d@d/len(d)+1e-20)
                slope += evidence*(ss-slope)
                r2 = max(evidence,r2)
            slope *= r2
            if n>=48:
                w = n//8
                if 1 < m <= w:
                    w = w//m*m
                blocks = x[-(n//w*w):].reshape(-1,w).mean(1)
                change = np.diff(blocks)
                scatter = abs(change - w*slope).mean()+1e-12
                steady = min(1., abs(slope*w)/scatter)
                slope *= steady
            if sparse:
                slope = 0.
            x -= slope*time
            residual = [p for p in periods if p == m or
                        abs(x[p:]-x[:-p]).mean() < .95*abs(x[p//2:]-x[:-(p//2)]).mean()]
            q = _forecast(x, obs, H, gap, residual[:3], sparse)
            horizon = gap + np.arange(1, H+1)
            if sparse:
                q = _atoms(x, obs, periods, horizon, q)
            future = n*np.log1p(horizon/n)
            if n>=48 and not sparse:
                q += _anchor(x, q[4], m)
                recent = (blocks[-1]-blocks[-3])/(2*w)
                correction = np.clip((recent-slope)*np.sign(slope),-abs(slope),0)
                strength = max(0.,1-scatter/(abs(recent-slope)*2*w+1e-12))
                q += strength*correction*np.sign(slope)*future
                # Only follow a bend if it interrupts a convincing trend.
                turn = np.clip(abs(slope)*w/scatter-1,0,1)*strength*(correction<0)
                local = blocks[-1] + recent*((w-1)/2+future*.75)
                q += turn*(local-slope*(time[-1]+future)-q[4])
            if n>=96 and not sparse:
                d = abs(np.diff(x))
                scale_adj = (d[-max(32,n//24):].mean()+1e-12)/(d.mean()+1e-12)
                q += (q-q[4])*(scale_adj.clip(.25,4)**.55-1)
            q += fixed+slope*(time[-1]+future)
            if pivot:
                q = pivot*np.sinh(q.clip(z.min()-1,z.max()+1))
        q = np.clip(q, 0 if positive else -8, 0 if negative else 8)
        q *= scale
        np.nan_to_num(q, copy=False, nan=v[-1])
        if integer:
            np.rint(q, out=q)
        return np.maximum.accumulate(q, axis=0)
