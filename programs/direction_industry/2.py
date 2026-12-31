import numpy as np
from scipy.ndimage import uniform_filter1d

def periods(freq, m, n):
    f = str(freq).strip().upper()
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    tick = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, D=1).get(unit, 0)
    d = tick//k if tick%k == 0 else 0
    year = dict(D=365, W=52, M=12, MS=12, Q=4).get(unit.split('-')[0], 0)
    hour = d//24 if d%24 == 0 and d > n//2 else 0
    return d, list(dict.fromkeys([m, d, 7*d, year//k, hour]))

def trim(v, w):
    order = v.argsort(axis=1)
    order += np.arange(len(v))[:, None]*v.shape[1]
    c = w.ravel()[order].cumsum(1)
    q = .25*c[:, -1:]
    b = c.clip(q,3*q)
    b[:, 1:] -= b[:, :-1]
    b[:, 0] -= q[:, 0]
    return (v.ravel()[order]*b).sum(1)/(.5*c[:, -1])

def median(v, k):
    # Each row begins with k usable values.
    a = np.sort(np.where(np.arange(v.shape[1]) < k[:, None], v, np.inf))
    i = np.arange(len(v))
    return .5*(a[i, (k-1)//2]+a[i, k//2])

def similar(x, d, cuts, row, lead, avg):
    n = len(x)
    days = n//d
    p = min(48, d)
    lags = np.array([*range(1, 15), 21, 28])
    lags = lags[lags <= days]
    a = x[-days*d:]
    if p < d:
        edges = (np.arange(p+1)*d+p-1)//p
        a = (np.add.reduceat(a.reshape(days, d), edges[:-1], axis=1)
             /np.diff(edges)).ravel()
    # Week boundaries aligned to the final origin, prefix tables exclude the test week.
    W = 7*p
    nw = (days+6)//7
    week = 7*d
    # Refresh the lookup table at up to six dates. Round back in time.
    epoch = nw-(n-cuts+week-1)//week
    stride = max(1, (nw-epoch[0]+4)//5)
    index = (nw-epoch+stride-1)//stride
    e = (nw-stride*np.arange(index[0]+1)).clip(1)
    pad = nw*W-len(a)
    delay = pad+lags*p
    diff = np.zeros((len(lags), nw*W))
    for v, k in zip(diff, delay):
        np.subtract(a[k-pad:], a[:nw*W-k], out=v[k:])
    np.abs(diff, out=diff)
    # Sum disjoint ranges before accumulating to avoid storing unused weeks.
    by_week = diff.reshape(len(lags), nw, W)
    cost = np.empty((len(lags), len(e), W))
    lo = 0
    for j in reversed(range(len(e))):
        by_week[:, lo:e[j]].sum(1, out=cost[:, j])
        if lo:
            cost[:, j] += cost[:, j+1]
        lo = e[j]
    start = (delay[:, None]-np.arange(W)+W-1)//W
    count = (e[None, :, None]-start[:, None]).clip(0)
    size = (e*W-delay[:, None]).clip(0)[..., None]
    base = cost.sum(2, keepdims=True)/size.clip(1)
    pool = base.sum(0)/(size > 0).sum(0).clip(1)
    base = np.where(size > 0, base, pool)
    cost /= count.clip(1)
    cost = np.where(count > 0, cost, base)
    def smooth(r):
        return uniform_filter1d(cost, 2*round(p*r)+1, mode='wrap')
    shrink = .12+.6/(1+size/W)
    tab = smooth(.125)+smooth(.5)
    tab *= .5*(1-shrink)
    tab += shrink*base+.03*pool
    # Same phase in subsequent weeks uses the same observations and weights.
    ix = row*week+lead%week
    if lead[-1] >= week:
        ix, rev = np.unique(ix, return_inverse=True)
    else:
        rev = slice(None)
    r, h = divmod(ix, week)
    t = cuts[r]
    slot = ((t+h-n)%week*p)//d
    c = tab[:, index[r], slot].T.clip(0)
    idx = t[:, None]+h[:, None]-lags*d
    valid = (idx >= 0) & (idx < t[:, None])
    c[~valid] = np.inf
    c += 1e-75
    w = np.square(np.square(c.min(1, keepdims=True)/c))
    idx[~valid] = 0
    vals = x[idx]
    raw = trim(vals, w)
    ends = cuts[:, None]-np.arange(28)*d
    levels = avg(ends.clip(1), d)
    if d > 1:
        k = lags-1-(h//d)[:, None]
        shape = trim(vals-levels[r[:, None], k], w)
    else:
        shape = 0*raw
    last = levels[r, 0]
    typical = median(levels, (cuts//d).clip(1,28))
    return raw[rev], (shape+last)[rev], shape[rev]+typical[row]

def predict(y, H, m, freq):
    with np.errstate(all='ignore'):
        return forecast(np.asarray(y, float), int(H), int(m), freq)

def forecast(y, H, m, freq):
    good = np.isfinite(y)
    obs = y[good]
    if not obs.size or obs.min() == obs.max():
        return np.full((9, H), obs[0] if obs.size else 0.)
    y = y[good.argmax():]
    n = len(y)
    good = np.isfinite(y)
    root = obs.min() >= 0
    mag = abs(obs)
    scale = mag.max()
    # Protect prefix sums from a single observation far outside the data range.
    if np.count_nonzero(mag) >= 3:
        scale = min(scale, 100*np.partition(mag, -2)[-2])
    x = (y/scale).clip(-1, 1)
    if root:
        x = np.sqrt(x)
    x = x[np.maximum.accumulate(np.where(good, np.arange(n), 0))]
    d, cycles = periods(freq, m, n)
    cycles = [s for s in cycles if 1 < s <= n//2]
    season = cycles[0] if cycles else 1
    use_days = d and n >= 14*d
    cs = np.empty(n+1)
    cs[0] = 0
    x.cumsum(out=cs[1:])
    def avg(t, k):
        a = np.maximum(t-k, 0)
        return (cs[t]-cs[a])/(t-a)

    # A dense grid at short leads and staggered sub-samples farther out.
    B = min(H, max(1, n//4))
    span = min(2*n//3, max(128, 8*B, 8*season, 28*d if use_days else 0))
    K = min(B, 36)
    R = min(96, 576//K, span)
    cuts = n-np.linspace(span, max(1, B//4), R).round().astype(int)
    cuts = np.append(cuts, n)
    h = np.arange(K)[None, :]
    if B > K:
        f = (h+(np.arange(R)*.618034%1)[:, None])/K
        h = h+((B-K)*f*f).astype(int)
    target = cuts[:-1, None]+h
    r, col = np.nonzero((target<n) & good[target.clip(max=n-1)])
    test = target[r, col]
    N = len(test)
    row = np.concatenate((r, np.full(H, R)))
    t = cuts[row]
    lead = np.concatenate((test-cuts[r], np.arange(H)))
    steps = lead+1
    last = x[t-1]
    paths, priors = [], []
    def add(v, prior=1):
        paths.append(v)
        priors.append(prior)
    add(last, 2)
    for k in ((5,) if use_days and d == 1 else (5, 28)):
        idx = cuts[:, None]-1-np.arange(k)
        add(median(x[idx.clip(0)], cuts.clip(max=k))[row])
    add(avg(t, 28))
    def damp(k):
        return -k*np.expm1(-steps/k)
    add(last+(last-x[(t-3).clip(0)])*.5*damp(4))
    k = (cuts//2).clip(1, max(6, season))
    level = avg(cuts, k)
    slope = (level-avg((cuts-k).clip(1), k))/k
    add(level[row]+slope[row]*((k[row]-1)*.5+damp(2*k[row])))
    k = (cuts//3).clip(1)
    drift = (avg(cuts,k)-avg((cuts-2*k).clip(1), k))/(2*k)
    add(last+drift[row]*damp(3*k[row]))
    # An exponentially smoothed level and a half-strength long drift.
    back = np.arange(28)
    level = x[(cuts[:, None]-1-back).clip(0)] @ (.7**back)
    level *= .3/(1-.7**28)
    add(level[row])
    add(level[row]+.5*drift[row]*(.7/.3+damp(3*k[row])))

    for s in cycles:
        j = t+lead%s-s
        lag = x[j.clip(0)]
        shift = avg(cuts, min(4,s))-avg((cuts-s).clip(1), min(4,s))
        add(np.where(t>=s, lag, last))
        add(np.where(t>=s, lag+shift[row]*np.exp(-steps/s), last))
        if use_days and s in (d, 7*d):
            continue
        v = x[(j[:, None]-s*np.arange(5)).clip(0)]
        a = (cuts//s).clip(1, 5)
        prof = median(v, a[row])
        ends = (cuts[:, None]-s*np.arange(5)).clip(1)
        means = avg(ends, s)
        base = means[:, 0]
        shape = ((v-means[row])*(np.arange(5)<a[row,None])).sum(1)/a[row]
        add(np.where(t>=s, prof, last))
        add(np.where(t>=s, base[row]+shape, last))
        if s == season:
            # The profile starts one full cycle behind the first target.
            span = (a-1).clip(1)
            delta = (base-means[np.arange(len(cuts)), span])/span
            ahead = 1-2*np.expm1(-.5*(lead//s))
            add(np.where(t>=2*s, base[row]+shape+delta[row]*ahead, last))

    if use_days:
        eligible = t >= 14*d
        raw, adjusted, typical = similar(x, d, cuts, row[eligible], lead[eligible], avg)
        # Use the last full day during warm-up, before day matching is available.
        def daily(values, prior):
            v = x[t+lead%d-d]
            v[eligible] = values
            add(v, prior)
        daily(raw, 2)
        if d > 1:  # for d == 1 the centered forecast is persistence
            daily(adjusted, 2)
        daily(typical, 3)
    P = np.array(paths)
    if root:
        np.maximum(P, 0, out=P)
    q = np.arange(1,10)*.1
    if N == 0:
        return np.tile(obs[-1], (9, H))

    # Share information across adjacent lead times, in logarithmic bands.
    band = np.searchsorted([3, 9, 27, 81, 243, 729], steps[:N], side='right')
    G = band.max()+1
    bins = np.arange(G)[:, None] == band
    count = bins.sum(1)
    mass = bins/count.clip(1)[:, None]
    center = mass@np.log(steps[:N])
    err = x[test]-P[:, :N]
    mae = mass@abs(err).T
    floor = 1e-75
    loss = mae/(mae.mean(1, keepdims=True)+floor)
    share = count[:, None]/(count[:, None]+60)
    loss = share*loss+(1-share)*(count@loss/N)
    power = 3+5*n/(n+100)
    weights = np.array(priors)*(loss+.04)**(-power)
    weights /= weights.sum(1, keepdims=True)
    # Exponentiated subgradient steps for the MAE of the combination.
    rate = (count/(count+30))/(mae.mean(1)+floor)
    points = np.arange(N)
    for _ in range(3):
        res = (weights@err)[band, points]
        gradient = (mass*np.sign(res))@err.T
        weights *= np.exp((-gradient*rate[:, None]).clip(-3,3))
        weights /= weights.sum(1, keepdims=True)

    res = (weights@err)[band, points]
    width = mass@abs(res)
    clock = np.ones(N+H)
    if use_days and d >= 8:
        hour = (t+lead)%d*24//d
        def hourly(a):
            v = np.bincount(hour[:N], a, minlength=24)
            return v+np.roll(v,1)+np.roll(v,-1)
        clock = ((30+hourly(abs(res)/(width[band]+floor)))/(30+hourly(None)))[hour]
    z = res/clock[:N]
    def quantile(a):
        v = np.sort(a)
        return np.interp(q*(len(v)-1), np.arange(len(v)), v)
    pooled = quantile(z/(width[band]+floor))
    offsets = np.zeros((G,9))
    for g, mask in enumerate(bins):
        if count[g]:
            a = count[g]/(count[g]+40)
            offsets[g] = a*quantile(z[mask])+(1-a)*pooled*width[g]
    # Symmetric fallback when very few distinct targets inform the tails.
    if len(obs) < 60 or N < 60:
        trust = min(N, len(obs)-1)/(min(N, len(obs)-1)+12)
        u = z/(width[band]+floor)
        sym = quantile(np.r_[u, -u])
        offsets = trust*offsets+(1-trust)*width[:, None]*sym
    logstep = np.log(steps[N:])
    known = count > 0
    knots = center[known]
    # Interpolate the two adjacent forecasts rather than each path's weight.
    loc = np.interp(logstep, knots, np.arange(len(knots)))
    lo = loc.astype(int)
    hi = np.minimum(lo+1, len(knots)-1)
    frac = loc-lo
    group_mid = weights[known]@P[:, N:]
    h = np.arange(H)
    mid = group_mid[lo,h]*(1-frac)+group_mid[hi,h]*frac
    beyond = np.maximum(1, steps[N:]/steps[:N].max())
    if use_days:
        mid += (typical[-H:]-mid)*(1-1/np.sqrt(beyond))
    off = offsets[known]
    spread = (off[lo].T*(1-frac)+off[hi].T*frac)*clock[N:]
    out = mid+spread[4]+(spread-spread[4])*beyond**.25
    if root:
        out = out.clip(0)**2
    out = np.nan_to_num(out*scale, copy=False)
    if root and (obs==np.floor(obs)).all() and np.median(obs) < 20:
        out = np.rint(out)
    return np.maximum.accumulate(out, axis=0, out=out)
