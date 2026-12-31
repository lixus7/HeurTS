import numpy as np


def _calendar(freq):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = max(1, int(f[:-len(u)] or 1)) if u else 1
    d = {'S':86400, 'SEC':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}.get(u, 0)
    a = {'D':365, 'W':52, 'M':12, 'MS':12, 'ME':12, 'Q':4,
         'QS':4, 'QE':4}.get(u, 0)
    return (d // k if d % k == 0 else 0), round(a / k)


def _trim(x, w):
    j = x.argsort(axis=1)
    j += (np.arange(len(w))*w.shape[1])[:, None]
    v = w.take(j)
    s = v.cumsum(1)
    q = s[:, -1:] * .25
    np.clip(s, q, 3*q, out=s)
    v[:, 0] = s[:, 0]-q[:, 0]
    np.subtract(s[:, 1:], s[:, :-1], out=v[:, 1:])
    return np.einsum('ij,ij->i', v, x.take(j))/(2*q[:, 0])


def _median(x, lengths):
    # Valid entries are left aligned.
    j = np.arange(x.shape[1])
    a = np.sort(np.where(j<lengths[:, None], x, np.inf))
    i = np.arange(len(x))
    k = lengths.clip(1, x.shape[1])
    return .5*(a[i, (k-1)//2]+a[i, k//2])


def _days(x, d, origins, row, h):
    # Day means end at the origin. Use only bins closed by each origin.
    n = len(x)
    b = min(48, d)
    week = 7*b
    lags = np.r_[1:15, 21, 28]
    t = np.arange(n)
    y, cut = x, origins
    if d>b:
        bins = t//d*b + (t%d)*b//d
        edges = np.r_[0, np.flatnonzero(np.diff(bins))+1, n]
        y = np.add.reduceat(x, edges[:-1])/np.diff(edges)
        cut = np.searchsorted(edges, origins, 'right')-1
    size = len(y)
    # Twice-integrated lag costs. P[t]-P[t-week] sums all pairs before t.
    v = np.zeros((len(lags), ((size+week-1)//week)*week))
    for i, k in enumerate(b*lags):
        if k<size:
            np.subtract(y[k:], y[:-k], out=v[i, k:size])
    np.abs(v, out=v)
    a = v.reshape(len(lags), -1, week)
    np.cumsum(a, axis=1, out=a)
    p = np.empty((len(lags), size+1))
    p[:, 0] = 0
    np.cumsum(v[:, :size], axis=1, out=p[:, 1:])
    p = p.T
    total = p[cut]-p[(cut-week).clip(0)]
    count = (cut[:, None]-b*lags).clip(0)
    pooled = total.sum(1, keepdims=True)/count.sum(1, keepdims=True).clip(1)
    base = (total+b*pooled)/(count+b)

    # Circular box sums on the last available week of accumulated costs.
    phase = (origins[row]+h)%d*b//d
    off = ((origins[row]+h)//d*b + phase - cut[row])%week
    group = row
    if d>b:
        changed = np.r_[True, (np.diff(off)!=0) | (np.diff(row)!=0)]
        group, off = row[changed], off[changed]
    end = cut[group]-week
    # Identical prefix table for pair counts, shifted by lag.
    r = np.arange(-b*28, size+1).clip(0)
    k = r//week
    pc = (k+1)*(r-k*week/2)
    shift = b*(28-lags)
    ct, tot, avg = count[group], total[group], base[group]

    def local(radius):
        lo, hi = (off-radius)%week, (off+radius+1)%week
        wrap = (hi<=lo)[:, None]
        l, r = end+lo, end+hi
        cost = p[r]-p[l]+tot*wrap
        num = pc[r[:, None]+shift]-pc[l[:, None]+shift]+ct*wrap
        prior = (2*radius+1)*.5
        return (cost.clip(0)+prior*avg)/(num+prior)

    cost = local(b//8)
    cost += local(b//2) if b>1 else cost
    cost += .5*avg
    if d>b:
        cost = cost[changed.cumsum()-1]
    # Each candidate must be a complete historical day.
    back = lags - (h[:, None]//d)%7
    ix = origins[row, None] - back*d
    ok = (back>0) & (ix>=0)
    cost = np.where(ok, cost + 1e-14, np.inf)
    w = cost.min(1, keepdims=True)/cost
    w *= w
    w *= w
    values = x[(ix+h[:, None]%d).clip(0,n-1)]
    raw = _trim(values, w)
    j = origins[:, None]-d*np.arange(29)
    means = -np.diff(np.r_[0., x.cumsum()][j.clip(0)], axis=1)/d
    level = _median(means, origins//d)
    shape = _trim(values - means[row[:, None], (back-1).clip(0)], w) if d>1 else 0
    return raw, shape+means[row, 0], shape+level[row]


def _replay(n, H, gap, valid, start):
    # Staggered strata keep short leads dense and cover long leads at bounded cost.
    origins = np.flatnonzero(valid[:n-1])+1
    pool = origins[origins>=start]
    if not len(pool):
        pool = origins[-1:]
    span = min(H+gap, max(1, (n-pool[0])//2))
    k = min(24, span)
    num = min(len(pool), min(96, 384//k))
    o = pool[np.linspace(0, len(pool)-1, num).round().astype(int)]
    edges = np.arange(k+1) + ((span-k)*np.linspace(0,1,k+1)**2).astype(int)
    phase = (np.arange(num)[:, None]*.618034)%1
    steps = edges[:-1] + (np.diff(edges)*phase).astype(int)
    idx = o[:, None]+steps
    i, j = np.where((idx<n) & valid[idx.clip(max=n-1)])
    if not len(i):
        o = origins[-1:]
        i = np.array([0])
        leads = n-o-1
    else:
        leads = steps[i, j]
    return np.r_[o,n], np.r_[i, np.full(H,len(o))], np.r_[leads,gap:gap+H]


def _models(x, origins, row, h, m, d, year, days):
    n = len(x)
    c = np.r_[0., x.cumsum()]
    preds, prior = [], []
    def add(y, weight=1):
        preds.append(y)
        prior.append(weight)

    def mean(k):
        left = (origins-k).clip(0)
        return (c[origins]-c[left])/(origins-left)

    last = x[origins-1]
    add(last[row], 2)
    add(mean(4)[row])
    slow = mean(32)
    add(slow[row])
    add(slow[row]+(last-slow)[row]*np.exp(-(h+1)/4))
    idx = origins[:, None]-np.arange(1,33)
    med = _median(x[idx.clip(0)], origins)
    add(med[row])

    # Damped local drift, estimated from two adjacent blocks.
    block = d if d>1 else m if m>1 else 4
    block = max(1, min(block, n//4))
    for k in sorted({block, 2}):
        a = mean(k)
        delta = 2*(a-mean(2*k))
        add(a[row]+delta[row]*(.5+3*(1-np.exp(-(h+1)/(3*k)))), .6)

    periods = [m, d, 7*d, year]
    # Discover short cycles only on the prefix shared by all replay origins.
    if not days and (m<2 or m>=n) and origins[0]>=32:
        z = x[:min(n//4, origins[0])]
        z = z-z.mean()
        ac = np.correlate(z, z, 'full')[len(z)-1:]
        # Require a peak with at least three cycles in the prefix.
        peaks = np.flatnonzero((ac[1:-1]>ac[:-2]) & (ac[1:-1]>=ac[2:]))+1
        peaks = peaks[(peaks>=2) & (3*peaks<=len(z))]
        if peaks.size:
            periods.append(peaks[ac[peaks].argmax()])
    for p in dict.fromkeys(periods):
        if p<2 or p>=n or (p!=m and n<2*p):
            continue
        ix = np.where(origins[row]>=p, origins[row]-p+h%p, -1)
        val = x[ix.clip(0)]
        val = np.where(origins[row]>=p, val, last[row])
        add(val, 1.5 if p==m else 1)
        if n>=2*p:
            j = ix[:, None]-p*np.arange(5)
            hist = np.where(j>=0, x[j.clip(0)], val[:, None])
            smooth = np.partition(hist, 2, axis=1)[:, 2]
            add(.5*(hist.mean(1)+smooth))
            shift = (mean(p)-mean(3*p))[row]
            add(.5*(val+smooth)+shift)
            if p==d or (not days and p==m):
                # Persist the latest seasonal innovation for part of a cycle.
                shock = last-x[(origins-1-p).clip(0)]
                add(val+shock[row]*np.exp(-4*(h+1)/p))

    if days:
        # Repeat the first forecast week. Require 14 days at replay time.
        use = origins[row]>=14*d
        start = np.searchsorted(origins, 14*d)
        length = min(7*d, (row==len(origins)-1).sum())
        ix = np.flatnonzero(use)
        size = len(ix)-(row==len(origins)-1).sum()+length
        r = ix[:size]
        raw, recent, normal = _days(x, d, origins[start:], row[r]-start, h[r])
        tail = np.arange(len(ix)-size)%length+size-length
        def extend(y, fallback):
            out = fallback[row]
            out[r] = y
            out[ix[size:]] = y[tail]
            return out
        add(extend(raw, last), 2)
        if d>1:
            add(extend(recent, mean(d)), 2)
        add(extend(normal, med), 3)
    return np.array(preds), np.array(prior)


def _combine(x, pred, prior, target, h, H, d, days):
    # Share information between neighboring lead times on a logarithmic scale.
    t, f = h[:-H], h[-H:]
    reach = t.max()+1
    knots = np.linspace(0, np.log(reach), min(6, int(np.log2(reach))+1))
    delta = np.log1p(t)-knots[:, None]
    sample = np.exp(-.5*delta**2 + 2*(target/len(x)-1))
    sample /= sample.sum(1, keepdims=True).clip(1e-100)
    e = x[target] - pred[:, :-H]
    loss = sample @ abs(e).T
    strength = np.sqrt(min(1., np.count_nonzero(np.bincount(target))/64))
    risk = loss + .1*loss.mean(1, keepdims=True) + 1e-14
    weights = prior*(risk.min(1, keepdims=True)/risk)**(3*strength)
    weights /= weights.sum(1, keepdims=True)
    # Exponentiated subgradient steps on the mixture's absolute error.
    for step in range(8):
        err = weights @ e
        grad = (sample*np.sign(err)) @ e.T
        scale = (sample*abs(err)).sum(1, keepdims=True)
        weights *= np.exp(-2*strength/np.sqrt(step+1)*grad/(risk+scale))
        weights /= weights.sum(1, keepdims=True)

    pos = np.interp(np.log1p(h), knots, np.arange(len(knots)))
    lo = pos.astype(int)
    hi = (lo+1).clip(max=len(knots)-1)
    fits = weights @ pred
    cols = np.arange(len(h))
    point = fits[lo, cols]*(1-(pos-lo)) + fits[hi, cols]*(pos-lo)
    far = np.maximum(0, (f+1-reach)/reach)
    center = point[-H:]
    if days:
        center += .6*far/(1+far)*(pred[-1, -H:]-center)

    # Scale absolute residuals first by horizon, then by time of day.
    err = x[target]-point[:-H]
    group = np.rint(pos[:-H]).astype(int)
    ng = len(knots)
    size = np.bincount(group, minlength=ng)
    total = np.bincount(group, abs(err), minlength=ng)
    scale = (total+4*abs(err).mean())/(size+4)+1e-14
    z = err/scale[group]
    future = np.interp(pos[-H:], np.arange(ng), scale)
    if days and d>=8:
        hour = target%d*24//d
        def smoothed(w):
            v = np.bincount(hour, w, minlength=24)
            return v+np.roll(v, 1)+np.roll(v, -1)
        avg = total/size.clip(1)
        relative = abs(err)/(avg[group]+1e-14)
        factor = (smoothed(relative)+30)/(smoothed(None)+30)
        z /= factor[hour]
        future *= factor[(len(x)+f)%d*24//d]

    q = np.arange(1,10)*.1
    def quantile(v):
        return np.interp(q*(len(v)-1), np.arange(len(v)), np.sort(v))
    common = quantile(z)
    local = np.tile(common, (ng,1))
    for i in range(ng):
        if size[i]:
            qi = quantile(z[group==i])
            local[i] += (qi-common)*size[i]/(size[i]+80)
    # Partial bias correction keeps the center stable with few observations.
    local -= local[:, 4:5]*(1-.75*strength)
    if len(z)<9:
        # With fewer errors than quantiles, pool with reflected errors.
        local += (quantile(np.r_[z,-z])-local)*(1-len(z)/9)
    adj = local[lo[-H:]]+(pos[-H:]-lo[-H:])[:, None]*(local[hi[-H:]]-local[lo[-H:]])
    return np.maximum.accumulate(center + adj.T*future, axis=0)


def predict(y, H, m, freq):
    """Return rows 0.1 through 0.9 for the next H timestamps."""
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return np.zeros((9,H))
    a = y[idx]
    low, high = a.min(), a.max()
    if low==high:
        return np.full((9,H), low)
    gap = len(y)-1-idx[-1]
    valid = ok[idx[0]:idx[-1]+1]
    n = len(valid)
    scale = max(abs(low), abs(high))
    root = low>=0
    # Bound just the largest observation if it dwarfs all the others.
    if len(a)>=14:
        second = np.partition(abs(a), -2)[-2]
        ratio = 256 if root else 16
        if second<scale/ratio:
            if not second:
                return np.zeros((9,H))
            scale = second*ratio
            a = a.clip(-scale, scale)
    x = np.sqrt(a/scale) if root else a/scale
    if len(x)<n:
        x = np.interp(np.arange(n), idx-idx[0], x)
    d, year = _calendar(freq)
    days = d>0 and n>=14*d
    start = max(2, n//4, min(14*d,n//2) if days else 0)
    origins, row, h = _replay(n, H, gap, valid, start)
    pred, prior = _models(x, origins, row, h, int(m), d, year, days)
    if root:
        np.maximum(pred, 0, out=pred)
    target = origins[row[:-H]]+h[:-H]
    result = _combine(x, pred, prior, target, h, H, d, days)
    if root:
        result = result.clip(0)**2
    if scale>1e300:
        with np.errstate(over='ignore'):
            return np.nan_to_num(result*scale)
    return result*scale
