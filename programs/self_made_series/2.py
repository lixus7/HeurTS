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
    if n >= 96 and len(periods) < 3:
        w = int(np.sqrt(n))
        sums = np.empty(n+2*w+1)
        sums[:w+1] = x[0]
        sums[w+1:n+w+1] = x
        sums[n+w+1:] = x[-1]
        sums.cumsum(out=sums)
        z = x - (sums[2*w+1:]-sums[:-2*w-1])/(2*w+1)
        size = 1 << (2*n-1).bit_length()
        a = np.fft.rfft(z, size)
        ac = np.fft.irfft(a.real**2 + a.imag**2)[:n//3+1]
        peaks = np.flatnonzero((ac[2:-1] > ac[1:-2]) & (ac[2:-1] >= ac[3:])) + 2
        if len(peaks):
            p = int(peaks[ac[peaks].argmax()])
            if (ac[p] > max(.25, 4/np.sqrt(n))*ac[0]
                    and all(p % s and s % p for s in periods)):
                periods.add(p)
    scores = []
    for p in periods:
        err = abs(x[p:]-x[:-p]).mean()
        l = p//2
        ref = abs(x[l:]-x[:-l]).mean()
        score = 1-err/(ref+1e-15)
        if score > (0 if p==m else 1/np.sqrt(n-p)):
            scores.append((score,p))
    return [p for _,p in sorted(scores,reverse=True)[:2]]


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
    # Reuse the training columns. The final H columns remain untouched.
    e = X[:, :g*n].reshape(k, g, n).transpose(1, 0, 2)
    e -= y
    mae = np.abs(e[:, 0]).mean(axis=1)
    # Random-walk errors overlap for about h dates. Correct for thinning.
    overlap = np.clip((mae / (delta + 1e-14))**2, 1, h)
    dep = np.maximum(1, overlap*n/span)
    penalty = (.035 + 12*dep[:, None]/n) * cost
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
    return b[:, 0], -err[:, 0], dep, overlap


def _quantiles(a):
    # Linear interpolation of order statistics on the last axis.
    s = np.sort(a)
    i = np.clip((s.shape[-1]+.3)*_PROBS-.65,0,s.shape[-1]-1.00001)
    j = i.astype(int)
    return s[..., j] + (i-j)*(s[..., j+1]-s[..., j])


def _distribution(y, err, pred, dep, band, ratio, sparse, overlap, vol, seasonal):
    g, n = err.shape
    original = err
    vol_fit, vol_next = vol[:,:-1],vol[:,-1]
    err = err/vol_fit
    r = _quantiles(err)
    if n >= 128:
        r = .65*r + .35*_quantiles(err[:, -max(64, n//4):])
    r -= r[:, 4:5] * (8*dep / (n+8*dep))[:, None]
    q = r[band]
    bins = min(8, n//(24 if sparse else 64))
    if bins >= 2:
        # Estimate conditional skew and spread at similar fitted levels.
        f = y - original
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
    expand = 1 + np.minimum(.28, (3+dep)/n)
    width = expand[band] * np.sqrt(1 + (ratio-1)*np.minimum(1, (overlap[band]-1)/4))
    result = pred + q.T*width*vol_next[band]
    if sparse:
        # Preserve the atom at zero unless there is a strong predictable
        # signal (e.g. repeated on/off cycles).
        weak = abs(original).mean(axis=1) >= .5*abs(y).mean()
        direct = interpolate(_quantiles(y[order])) if bins >= 2 else _quantiles(y)
        result = np.where(weak[band], direct.T.reshape(9, -1), result)
    # When predictability disappears, prefer the empirical distribution.
    if n<32 or seasonal:
        return result
    raw = _quantiles(y)
    baseline = abs(y-raw[4]).mean()
    gain = 1-abs(original).mean(axis=1)/(baseline+1e-12)
    weak = abs(np.diff(y)).mean()/(baseline+1e-12)
    shrink = (.8-6*gain[band]).clip(0,.75)*np.clip((weak-1)*3,0,1)
    return result+shrink*(raw[:,None]-result)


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
    limit = 256 if len(periods)==2 else 320
    if len(u) > limit:
        i = np.arange(limit)
        u = u[i + ((len(u)-limit)*(1-(1-i/(limit-1))**2)).astype(int)]
    length = len(u)
    if length < 3:
        return _quantiles(x[observed])[:, None].repeat(H, axis=1)
    frac = (np.arange(length)*.61803398875) % 1
    leads = lower[:, None] + ((upper-lower+1)[:, None]*frac).astype(int)
    h = np.concatenate((leads.ravel(), horizon))
    origin = u-leads
    if len(observed)<n:
        origin = observed[observed.searchsorted(origin,side='right')-1]
        h[:origin.size] = (u-origin).ravel()
    t = np.concatenate((origin.ravel(), np.full(H, n-1)))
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

    X = np.empty((10+10*len(periods), len(t)))
    cost = []

    def add(values, penalty=1.):
        X[len(cost)] = values
        cost.append(penalty)

    add(last, .25)
    for w in (4, 16, 64, 256, 1024):
        if w <= n:
            add(avg(w))
    add(x[np.maximum(t-1,0)], 4.)
    # Correct the distance between window centers for short prefixes.
    w = (mid+1).astype(int).clip(2, max(2, n//6))
    w = np.concatenate((w.repeat(length), w[band]))
    a = avg(w)
    short = np.minimum(w, t+1)
    distance = (np.minimum(3*w, t+1)-short)/2
    trend = (a-avg(3*w))/np.maximum(distance, 1)
    add(a + trend*((short-1)/2 + np.minimum(h, 2*distance)), 2.)
    # A stable drift is estimated much better over long windows. A faster
    # candidate can stop extrapolating after the latest turning point.
    for width in (max(2,n//8),max(2,int(np.sqrt(n)))):
        r = np.minimum(width, np.maximum(1,stop//2))
        a = avg(r)
        slope = 2*(a-avg(2*r))/r
        add(a + slope*((r-1)/2 + np.minimum(h,4*r)), 1.5)
    end = np.arange(1, n+1)
    scale_shift = x.mean()/4 if x.min() >= 0 and not sparse else 0
    for idx,p in enumerate(periods):
        lag = ((h+p-1)//p)*p
        j = np.maximum(targets-lag,0)
        add(x[j])
        if n > 2*p and not idx:
            fast, slow = _phase(x, p, True)
            add(fast[j])
            if n > 6*p:
                add(slow[j])
        level = (total[1:]-total[np.maximum(0, end-p)])/np.minimum(p, end)
        level[:p-1] = level[p-1]
        ready = t >= p-1
        shape = _phase(x-level, p)
        add(np.where(ready, level[t]+shape[j], x[j]))
        # Align the template to the most recent level, using the same
        # trailing phase estimates that were available at each origin.
        add(np.where(ready,last + shape[j]-shape[t],x[j]))
        w = max(3, p//8)
        cs = np.append(0., (x-shape).cumsum())
        base = (cs[stop]-cs[np.maximum(0,stop-w)])/np.minimum(stop,w)
        add(np.where(ready,base+shape[j],x[j]))
        if p >= 4 and scale_shift and not idx:
            # Smoothly rescale seasonal amplitude when the level changes.
            relative = _phase(x/(level+scale_shift+1e-12), p)
            scaled = relative[j]*(level[t]+scale_shift)
            add(np.where(ready, scaled, x[j]))
        # Seasonal differences can be smoother than either level.
        # Average the last few differences, aligning with the target lag.
        w = max(3,p//6)
        l = np.maximum(0,stop-lag)
        r = np.minimum(l,w)
        shift = (prefix-total[stop-r]-total[l]+total[l-r])/np.maximum(1,r)
        add(x[j]+shift)
        if scale_shift:
            a = (prefix-total[stop-r])/np.maximum(1,r)
            b = (total[l]-total[l-r])/np.maximum(1,r)
            add(x[j]*((a+.2*scale_shift)/(b+.2*scale_shift+1e-12)).clip(.3,3))

        if p >= 24:
            radius = max(1,p//48)
            # Smooth a completed template, never reading beyond the cutoff.
            cs = np.append(0., shape.cumsum())
            r = np.minimum(np.minimum(radius,t-j),j)
            smooth = (cs[j+r+1]-cs[j-r])/(2*r+1)
            add(np.where(ready, base+smooth, x[j]))

    X = X[:len(cost)]
    recency = 1/(1+(n-1-u)/max(96, n/4))
    delta = np.abs(np.diff(x)).mean()
    b, err, dep, overlap = _combine(X, x[u], recency, cost, mid, delta, n-start)
    pred = (b[band].T*X[:, -H:]).sum(axis=0)
    ratio = (horizon/mid[band]).clip(.5, 3)
    # Estimate how strongly local volatility persists to each lead.
    ends = np.column_stack((origin+1,np.full(len(mid),n)))
    size = np.maximum(24,mid.astype(int))[:,None]
    cs = np.append(0.,np.cumsum(abs(np.diff(x,prepend=x[0]))))
    v = (cs[ends]-cs[np.maximum(0,ends-size)])/np.minimum(ends,size)
    logv = np.log((v+.15*delta+1e-12)/(delta*1.15+1e-12))
    lv = logv[:,:-1]-logv[:,:-1].mean(1,keepdims=True)
    e = np.log(abs(err)+.15*abs(err).mean(1,keepdims=True)+1e-12)
    beta = ((lv*e).mean(1)/((lv*lv).mean(1)+.08)).clip(0,1)
    vol = np.exp(logv*beta[:,None]).clip(.3,3)
    return _distribution(x[u], err, pred, dep, band, ratio, sparse, overlap, vol, bool(periods))


def predict(y, H, m, freq):
    """Return ordered deciles, with lead time on the last axis."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs):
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
    sparse = (positive or negative) and np.mean(v == 0) >= .3

    # Winsorize in units of a typical large observation before doing
    # arithmetic, including when a single observation is near float max.
    with np.errstate(all='ignore'):
        k = max(1, min(3, len(v)//100))
        scale = np.partition(abs(v), len(v)-1-k)[len(v)-1-k]
        if scale == 0:
            scale = abs(v).max()
        z = np.clip(v/scale, -4, 4)
        # A sudden spike needs a neighbour to support a new level.
        if len(v)>=8 and not sparse:
            step = np.abs(np.diff(z))
            typical = np.quantile(step,.8)
            cutoff = 5*typical+1e-14
            spike = (step[:-1]>cutoff) & (step[1:]>cutoff)
            center = (z[2:]+z[:-2])/2
            bad = spike & (abs(z[2:]-z[:-2])<cutoff)
            # Repeated spikes on schedule are part of the signal.
            peaks = obs[1:-1][bad]
            if len(peaks)>=3:
                gaps = np.diff(peaks)
                common = np.bincount(gaps).argmax()
                if (gaps==common).mean()>=.4:
                    bad[:] = False
            z[1:-1][bad] = center[bad]
            if abs(z[-1]-z[-2])>2*cutoff and abs(z[-1]-z[-2])>2*np.ptp(z[:-1]):
                z[-1] = z[-2]
        # Compress large deviations on strongly skewed series.
        lo,med,hi = np.quantile(z,[.1,.5,.9])
        a,b = med-lo,hi-med
        skew = max(a,b)>3*min(a,b)>1e-12 and not sparse and len(v)>=32
        if skew:
            base = max(2*min(a,b),.01*max(a,b))
            z = np.arcsinh((z-med)/base)
        x = np.interp(np.arange(n), obs, z)
        if len(v) < 6:
            q = np.repeat(np.quantile(z, _PROBS)[:, None], H, axis=1)
        else:
            # Find a recent change of slope after a pronounced long trend.
            w = n//5
            if w>=8 and abs(x[:w].mean()-x[-w:].mean())>.6*np.ptp(x):
                slope = (x[n//2:3*n//4].mean()-x[:n//4].mean())/(n/2)
                while w>=8:
                    change = x[-w:].mean()-x[-2*w:-w].mean()
                    blocks = x[:n//w*w].reshape(-1,w).mean(1)
                    noise = np.median(abs(np.diff(blocks)-w*slope))
                    if (change*slope < .42*w*slope**2
                            and abs(w*slope-change) > 3*noise):
                        # Stay on the new side of the break even if the
                        # older comparison block straddled the transition.
                        cut = n-w
                        if (obs>=cut).sum()>=8:
                            cut = obs[obs.searchsorted(cut)]
                            obs = obs[obs>=cut]-cut
                            x = x[cut:]
                        break
                    w = w*2//3
            q = _forecast(x, obs, H, gap, _periods(x, m, freq), sparse)
        if skew:
            q = med+base*np.sinh(q.clip(z.min()-.25,z.max()+.25))
        lower = 0 if positive and (integer or v.min() == 0) else -8
        upper = 0 if negative and (integer or v.max() == 0) else 8
        q = np.clip(q, lower, upper)
        q *= scale
        np.nan_to_num(q, copy=False, nan=v[-1])
        if integer:
            np.rint(q, out=q)
        return np.maximum.accumulate(q, axis=0)
