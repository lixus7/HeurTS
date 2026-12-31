import numpy as np

_PROBS = np.arange(1, 10) / 10


def _periods(x, m, freq, calendar=False):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1)
    periods = [m]
    if unit in ('S', 'SEC', 'T', 'MIN', 'H', 'D'):
        day = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, D=1)[unit]
        periods.extend(round(day * d / k) for d in (1, 7, 365))
    elif unit in ('W', 'M', 'ME', 'MS', 'Q', 'QE', 'QS'):
        periods.append(round((52 if unit == 'W' else 12 if unit[0] == 'M' else 4) / k))
    if calendar:
        daily = unit in ('S','SEC','T','MIN','H') and periods[1]>1
        d = periods[1] if daily else m
        P = sorted({int(p) for p in periods if 2<=p<=n//2})
        if d<2 or d>n//2:
            d = P[0] if P else 1
        return P,int(d),daily and d==periods[1]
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
    return sorted(periods)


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
    penalty = (.02 + 5*dep[:, None]/n) * cost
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
    i = (s.shape[-1]-1)*_PROBS
    j = i.astype(int)
    return s[..., j] + (i-j)*(s[..., j+1]-s[..., j])


def _distribution(y, err, pred, dep, band, ratio, sparse, overlap, amp=None):
    g, n = err.shape
    raw = err
    if amp is not None:
        err = err/amp
    r = _quantiles(err)
    if n >= 128:
        r = .65*r + .35*_quantiles(err[:, -max(64, n//4):])
    r -= r[:, 4:5] * (8*dep / (n+8*dep))[:, None]
    q = r[band]
    bins = min(8, n//(24 if sparse else 64))
    if bins >= 2:
        # Estimate conditional skew and spread at similar fitted levels.
        f = y - raw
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
        weak = abs(raw).mean(axis=1) >= .5*abs(y).mean()
        direct = interpolate(_quantiles(y[order])) if bins >= 2 else _quantiles(y)
        result = np.where(weak[band], direct.T.reshape(9, -1), result)
    return result


def _forecast(x, observed, H, gap, periods, sparse, calendar):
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

    add(last, .7)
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
    add(a + trend*((short-1)/2 + np.minimum(h, 2*distance)), 2.)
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
    return _mix(x,observed,*calendar,t,h,u,mid,band,recency,err,pred,
                dep,overlap,ratio,sparse)


def predict(y, H, m, freq):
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
        k = max(1, len(v)//100)
        scale = np.partition(abs(v), len(v)-1-k)[len(v)-1-k]
        if scale == 0:
            scale = abs(v).max()
        z = np.clip(v/scale, -4, 4)
        x = np.zeros(n)
        x[obs] = z
        calendar = _periods(x,m,freq,True)
        d = calendar[1]
        x = _fill(x,obs,d)
        if len(v) < 6:
            q = np.repeat(np.quantile(z, _PROBS)[:, None], H, axis=1)
        else:
            q = _forecast(x, obs, H, gap, _periods(x, m, freq), sparse, (*calendar,v,scale))
            if n<250:
                alt = _holt(x,obs,d,np.arange(gap+1,gap+H+1))
                q += .4*min(1,(250-n)/100)*(alt-q[4])
        q = np.clip(q, 0 if positive else -8, 0 if negative else 8)
        q *= scale
        np.nan_to_num(q, copy=False, nan=v[-1])
        if integer:
            np.rint(q, out=q)
        return np.maximum.accumulate(q, axis=0)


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
    # Screen diffuse spectra before the joint nonlinear refit. Fourfold
    # padding in the full fit refines the location of the surviving peak.
    power = abs(np.fft.rfft(d[:m],2*m)[20:])**2
    if 2*power.max() <= max(.018*m,3*np.log(m))*(d[:m]@d[:m]):
        return None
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


from functools import lru_cache


@lru_cache(8)
def _table(n, T, gap=0):
    s = [1]
    while s[-1]*2 <= n//5: s.append(s[-1]*2)
    if n//3 > 1.4*s[-1]: s.append(n//3)
    W = [1]
    while W[-1]*3 <= max(1, n*2//5): W.append(W[-1]*3)
    s = np.array(s); W = np.array(W+([n] if W[-1] < n else [])); L = np.arange(max(2*n, n+T)+2.)
    tau = [t for t in (2., 8., 32., 128., 512., 2048.) if t <= max(2, n/5)]
    C = np.array([(L == 0)*1.]+[np.exp(-L/t) for t in tau]+[(1+L/t)*np.exp(-L/t) for t in tau]+[-.5*L])
    P = np.c_[np.zeros(len(C)), np.cumsum(C, 1)]; v = np.c_[np.zeros(len(C)), np.cumsum(2*P[:, 1:]-C[:, :1], 1)]
    A = ((4*v[:, s]-v[:, 2*s])/(2*s*s)).T; I, J = W[:, None], W[None]
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(gap+1, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T, gap=0):
    n = len(z); s, W, A, Kd, Xd = _table(n, T, gap); c = np.r_[0., np.cumsum(z)]
    g = np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]); w = 1/(g+.01*g.max()+1e-12)
    D = A*w[:, None]; nr = np.sqrt((D*D).sum(0))+1e-12; D = D/nr; G = D.T@D; b = D.T@(g*w); e = .03*np.eye(len(G))
    on = (np.linalg.solve(G+e, b) > 0)*1.; q = np.maximum(np.linalg.solve(G*on*on[:, None]+e, b*on), 0)/nr
    Kq = np.tensordot(q, Kd, 1); Kq = Kq+(1e-5*Kq[0, 0]+1e-10)*np.eye(len(Kq)); B = np.linalg.solve(Kq, np.tensordot(q, Xd, 1))
    m = (c[-1]-c[n-W])/W
    return m[-1]+(m[:-1]-m[-1])@B


def ridge(r, H):
    T = len(r); sz = [1]
    while sz[-1]*4 <= T/10: sz.append(sz[-1]*4)
    sz = np.array(sz); first = max(sz[-1]+1, int(T*.267)); lim = max(1, int(T*.467)); e = [1]
    while e[-1]*3 <= lim: e.append(e[-1]*3)
    if lim > 1.4*e[-1]: e.append(lim)
    s = np.r_[0., r.cumsum()]; t = np.arange(first, T+1, max(1, T//240)); base = s[t]/t
    P = [(s[t]-s[t-k])/k for k in sz]+[base]; X = np.stack([a-b for a, b in zip(P, P[1:])])
    q = [(s[T]-s[T-k])/k for k in sz]+[s[T]/T]; last = np.array(q[:-1])-np.array(q[1:]); v = r.var()+1e-6; lo = 0; K = []; C = []
    for u in e:
        g = t+u <= T; tt = t[g]
        if len(tt) < 3: break
        y = (s[tt+u]-s[tt+lo])/(u-lo)-base[g]; F = X[:, g]; h = (lo+1+u)/2; pen = (h+1)/T
        c = np.linalg.solve(F@F.T/len(tt)/v+pen*np.eye(len(sz)), F@y/len(tt)/v+pen*sz/(h+sz)).clip(-.15, 1.15)
        K.append(c@last); C.append(h); lo = u
    return s[T]/T+np.interp(np.arange(1, H+1), C+[max(T, C[-1]+1)], K+[K[-1]/2])


def far_level(z, H, gap=0):
    lo, hi = z.min(), z.max()
    return (krig(z, H, gap).clip(lo, hi)+ridge(z, H)[gap:].clip(lo, hi))/2


def _blur(a, r):
    if not r:
        return a
    b = np.concatenate((a[..., -r:], a, a[..., :r]), -1).cumsum(-1)
    b[..., 2*r+1:] -= b[..., :-2*r-1]
    return b[..., 2*r:]/(2*r+1)


def _fill(x, obs, p):
    n = len(x)
    if len(obs) == n:
        return x
    i = np.arange(n)
    j = np.zeros(n,int)
    j[obs] = obs
    np.maximum.accumulate(j,out=j)
    z = x[j]
    if p < 2:
        return z
    l = np.arange(0, n, p)
    ok = np.zeros(n)
    ok[obs] = 1
    count = np.add.reduceat(ok, l)
    level = np.add.reduceat(ok*z, l)/np.maximum(count, 1)
    level = np.where(count, level, z[l])[i//p]
    a = np.full((-(-n//p)*p,), np.inf)
    a[obs] = z[obs]-level[obs]
    a = np.sort(a.reshape(-1, p), axis=0)
    k = np.isfinite(a).sum(0)
    shape = np.where(k, a[(k-1)//2, np.arange(p)], 0)
    fill = level+shape[i%p]
    return np.where(ok,x,fill.clip(x[obs].min(),x[obs].max()))


def _med(a):
    n = a.shape[-1]
    k = n//2
    b = np.partition(a,k)
    if n%2:
        return b[...,k]
    return .5*(b[...,k]+b[...,:k].max(-1))


def _pattern(x, p, clean):
    k = min(len(x)//p, 32)
    a = x[-k*p:].reshape(k, p)
    b = a
    if k >= 4:
        e = a - _med(a)[:,None]
        e -= _med(e.T)
        mad = _med(abs(e.T))
        s = 1.48*(_blur(mad, max(1, p//24)) + .1*mad.mean()) + 1e-12
        bad = abs(e)>4*s
        if bad.mean() <= .1:
            if bad[-1,-1]:
                e.ravel()[np.flatnonzero(~bad.ravel())[-1]+1:] = 0
            b = a-e+e.clip(-3*s,3*s)
            if clean:
                a -= e-e.clip(-4*s, 4*s)
    level = b.mean(1)
    slope = np.empty(k)
    slope[1:-1] = .5*(level[2:]-level[:-2])
    slope[0],slope[-1] = level[1]-level[0],level[-1]-level[-2]
    b = b-level[:, None]
    b -= slope[:,None]*((np.arange(p)+.5)/p-.5)
    w = np.exp(np.arange(1-k, 1)/14)
    w /= w.sum()
    v = w@w/(1-w@w)

    def shrink(d):
        f = w@d
        noise = w@np.einsum('ij,ij->i', d, d)-f@f
        return f*max(0, 1-2*v*noise/(f@f+1e-20))

    if p < 5:
        return shrink(b)
    low = _blur(b, max(1, p//16))
    return shrink(low)+shrink(b-low)


def _analog(x, cut, d, r, t, h, shape, active):
    # Costs use completed days preceding each block of origins.
    n = x.shape[1]
    if n < 14*d or not active.any():
        return
    cost = np.zeros((len(x), 7, d))
    # Align to complete weeks, excluding every replay target's week.
    last = cut-(cut-n)%(7*d)
    active &= last>=14*d
    for i, end in enumerate(last):
        k = min(35, end//d)
        if k < 14 or not active[i]:
            continue
        a = x[i,end-k*d:end].reshape(k, d)
        a = a-a.mean(1, keepdims=True)
        for j in range(1,8):
            cost[i,j-1] = abs(a[j:]-a[:-j]).mean(0)
    cost = _blur(cost, max(1,d//24))
    cost = (cost + .33*cost.mean(1,keepdims=True)+1e-10)**-4
    b = np.flatnonzero(active[r])
    l = np.r_[1:15,21,28]
    u, o = t[b,None]+1, r[b,None]
    start = u-l*d
    j = start+o*n
    # Each lag uses an entire day available at this exact origin.
    s = np.empty((len(x),n+1))
    s[:,0] = 0
    x.cumsum(1,out=s[:,1:])
    mu = np.zeros_like(x)
    mu[:,:n-d+1] = (s[:,d:]-s[:,:-d])/d
    a = x.take(j+(h[b,None]-1)%d)-mu.take(j)
    row = o*7+(l-1+(h[b,None]-1)//d)%7
    w = cost.take(row*d+(u+h[b,None]-1-n)%d)*(start>=0)
    order = a.argsort(1)
    order += np.arange(len(b))[:,None]*len(l)
    a = a.take(order)
    w = w.take(order).cumsum(1)
    w = (w/w[:,-1:]).clip(.25,.75)
    shape[b] = (.5*shape[b]+a[:,0]*(w[:,0]-.25)
                +(a[:,1:]*(w[:,1:]-w[:,:-1])).sum(1))


def _structure(x, obs, P, d, daily, values, unit, t, h, u, mid, band):
    n, g = len(x), len(mid)
    M = g*len(u)
    cut = np.array([0,n//5,n//2,n])
    r = np.searchsorted(cut,t+1,'right')-1
    J = t+h
    T = J.max()+1
    # One prefix fit per block. Only trailing statistics update within it.
    if len(obs)<n:
        a = np.zeros(n,int)
        a[obs] = np.arange(len(obs))
        np.maximum.accumulate(a,out=a)
        values = values[a]
        missing = np.flatnonzero(np.diff(a)==0)+1
        prev = obs[a[missing]]
    Y = np.empty((len(cut),n))
    Y[-1] = x
    units = np.full(len(cut),unit)
    Y[0] = 0
    S = np.zeros((len(cut),T))
    L = np.zeros_like(S)
    scale = np.zeros(len(cut))
    walk = np.ones(len(cut))
    noise = np.zeros(len(cut))
    active = np.zeros(len(cut),bool)
    tone = None
    for i, end in enumerate(cut):
        if not end:
            continue
        y = Y[i]
        v = obs[:obs.searchsorted(end)]
        if end<n:
            # Repeat the numerical normalization locally, so a large
            # late observation cannot change an earlier forecast.
            a = abs(values[v])
            if len(a):
                j = max(0,len(a)-1-max(1,len(a)//100))
                units[i] = np.partition(a,j)[j] or a.max() or 1.
            y[:] = (values/units[i]).clip(-4,4)
        if end >= 64:
            a = y[v]
            if a.min() >= 0:
                k = len(a)//20
                lo, med, hi = np.partition(a,[k,len(a)//2,len(a)-1-k])[[k,len(a)//2,len(a)-1-k]]
                if hi > 1.5*lo:
                    scale[i] = max(med,a.mean()/2,1e-10)
                    y[:] = np.arcsinh(y/scale[i])
        if len(obs)<n and len(v) and (end<n or scale[i]):
            y[:end] = _fill(y[:end], v, d)
        for p in P:
            if end < 2*p:
                break
            a = y[:end]-S[i,:end]
            f = _pattern(a,p,p==d)
            if p==d:
                y[:end] = a+S[i,:end]
            if not f.any():
                continue
            if p in (d,7*d):
                active[i] = True
            s = f[(np.arange(T)-end)%p]
            S[i] += s
            if p>d:
                L[i] += s
        a = y[:end]-S[i,:end]
        if P and min(end,1536)>=3*P[0]:
            z = _periodic(a[-1536:], [p for p in P if 3*p<=min(end,1536)][:2])
            if z is not None:
                active[i] = False
                S[i] += z(np.arange(T)-max(0,end-1536))
                a = y[:end]-S[i,:end]
            tone = z
        if len(obs)<n and end<n:
            j = missing.searchsorted(end)
            y[missing[j:]] = y[prev[j:]]-S[i,prev[j:]]+S[i,missing[j:]]
        if end>=16:
            def diff(k):
                return abs(a[k:]-a[:-k]).mean()
            k = min(T-n,end//4)
            drift = (diff(2*k)/(diff(k)+1e-12)-1)/.414
            walk[i] = 1-min(end/100,1)*(1-np.clip(drift,0,1))
            noise[i] = min(1,(diff(1)/(diff(min(16,end//2))+1e-12))**2)
    R = Y-S[:,:n]
    shape = S[r,J]
    if daily:
        _analog(Y,cut,d,r,t,h,shape,active)
    a = R.copy()
    D = max(2,d) if d>1 else 9
    for i, end in enumerate(cut):
        k = end//D
        if k<3:
            continue
        b = a[i,end-k*D:end+(n-end)//D*D].reshape(-1,D)
        base = _med(b)[:,None]
        center = _med(base[:k,0])
        e = b-base
        f = 1.48*(1+4*walk[i])
        width = 1.5*f*_med(abs(base[:k,0]-center))
        lim = f*_med(abs(e[:k]).ravel())
        b[:] = center+(base-center).clip(-width,width)+e.clip(-lim,lim)

    w = [1]
    while w[-1]*3 < n:
        w.append(3*w[-1])
    W = np.array(w+[n])[:,None]
    c = np.zeros((len(cut),n+1))
    s = np.zeros_like(c)
    R.cumsum(1,out=c[:,1:])
    a.cumsum(1,out=s[:,1:])
    end = t+1
    size = np.minimum(W,end)
    # Use the raw unfinished day. Its full median is still unknown.
    done = end-(end-cut[r])%D
    total = s[r,done]+(c[r,end]-c[r,done])
    m = W[:,0].searchsorted(D)
    l = end-size+r*(n+1)
    A = np.empty_like(size,float)
    A[:m] = c[r,end]-c.take(l[:m])
    A[m:] = total-s.take(l[m:])
    A /= size
    F = A[:-1]-A[1:]
    W = W[:-1]
    stay = walk[r]
    prior = stay+(1-stay)*np.exp(-h/(2.5*W))*end/(end+2*W)
    prior *= 1-noise[r]/W
    fit = A[-1]+np.einsum('ij,ij->j',prior,F)
    extra = []
    for p in (d,7*d) if daily else ([d] if d>1 else []):
        j = end-p+(h-1)%p
        l = j-(h-1)%d
        extra.append(np.where(end>=p,R[r,j.clip(0)]-(c[r,(l+d).clip(0)]-c[r,l.clip(0)])/d,0))
    if extra:
        F = np.vstack((F,*extra))
    # Fit the correction on strictly earlier targets, including past
    # true spikes in the response. Stabilize relative to each block's scale.
    K = len(F)
    feat = F[:,:M].reshape(K,g,-1).transpose(1,0,2)
    z = (R[r[:M],J[:M]]-fit[:M]).reshape(g,-1)
    good = (r[:M]>0).reshape(g,-1)
    for i in range(2,len(cut)):
        k = u.searchsorted(cut[i])
        if k<6:
            continue
        B = feat[:,:,:k]
        e = z[:,:k]
        valid = good[:,:k]
        mae = (abs(e)*valid).sum(1)/np.maximum(1,valid.sum(1))
        wt = mae[:,None]*valid/(abs(e)+.5*mae[:,None]+1e-10)
        G = (B*wt[:,None])@B.swapaxes(1,2)
        j = np.arange(K)
        pen = .03+4*np.maximum(1/k,mid/cut[i])
        G[:,j,j] += pen[:,None]*(G[:,j,j]+k*mae[:,None]**2)+1e-15
        coef = np.linalg.solve(G,B@(e*wt)[:,:,None])[:,:,0].clip(-1,1)
        if i==len(cut)-1:
            fit[M:] += (coef[band].T*F[:,M:]).sum(0)
        else:
            idx = np.flatnonzero(r[:M]==i)
            fit[idx] += (coef[idx//len(u)].T*F[:,idx]).sum(0)

    def inv(y, k):
        return np.where(k,k*np.sinh(y.clip(-30,30)),y)

    units = (units/unit).clip(1e-30,1e30)
    pred = inv(fit+shape,scale[r])*units[r]
    early = r==0
    pred[early] = values[t[early]]/unit
    scale *= units
    return pred.clip(-8,8), R[-1], S[-1,n:], scale[-1], tone is not None, L, scale, units


def _inverse(y, k):
    return k*np.sinh(y.clip(-30,30)) if k else y


def _mix(x,obs,P,d,daily,values,unit,t,h,u,mid,band,recency,err,pred,dep,overlap,ratio,sparse):
    n = len(x)
    H = len(pred)
    horizon = h[-H:]
    a,R,S,k,tone,L,scale,units = _structure(x,obs,P,d,daily,values,unit,t,h,u,mid,band)
    if not scale[2]:
        L[2] *= units[2]
    e = x[u]-a[:-H].reshape(err.shape)
    w = recency/recency.sum()
    rel = (abs(e)@w+1e-12)/(abs(err)@w+1e-12)
    ne = 1/((w@w)*dep)
    share = .5*((1.15+2/np.sqrt(ne)-rel)/.4).clip(0,1)
    share += .3*((.9-rel)/.4).clip(0,1)
    if tone:
        share[:] = .9
    pred += share[band]*(a[-H:]-pred)
    err += share[:,None]*(e-err)
    args = (x[u],err,pred,dep,band,ratio,sparse,overlap)
    q = _distribution(*args)
    if n>200:
        sd = R.std()+1e-10
        level = far_level((R-R.mean())/sd,len(S),len(S)-H)*sd+R.mean()
        delta = _inverse(S[-H:]+level,k).clip(-8,8)-q.mean(0)
        radius = min(d,H)//2
        i = np.arange(H)
        l, j = (i-radius).clip(0),(i+radius+1).clip(max=H)
        c = np.r_[0.,delta.cumsum()]
        q += (c[j]-c[l])/(j-l)*min(1,(n-200)/200)*horizon/(horizon+n/4)

    count = min(28,n//d)
    if d>=2 and count>=4:
        b = x[-count*d:].reshape(count,d)
        dev = abs(b-_med(b.T)).mean(0)
        amp = (count*(_blur(dev,max(1,d//24))+1e-10)/(dev.mean()+1e-10)+4)/(count+4)
        # Recent volatility relative to that represented in the replay.
        diff = abs(np.diff(x))
        vol = np.sqrt((diff[-max(2*d,32):].mean()+diff.mean()+1e-10)/
                      (2*diff.mean()+1e-10)).clip(.7,1.5)
        v = amp[(u-n)%d]
        z = _distribution(*args,v)
        q = q[4]+(z-z[4])*amp[(horizon-1)%d]*vol
    else:
        v = np.ones(len(u))
    if count>=5 and d>=2:
        q = _empirical(q,x,obs,u,err,d,count,band,horizon,L,scale,v)
    return q


def _empirical(q,x,obs,u,err,d,count,band,horizon,L,scale,v):
    n = len(x)
    start = n-count*d
    split = n-(count//2)*d
    j = u.searchsorted(split)
    if j<2 or j==len(u):
        return q
    ok = np.zeros(n,bool)
    ok[obs] = True

    def sample(i, stop, targets):
        k = scale[i] if L[i].any() else 0
        b = x[start:stop]
        z = _inverse((np.arcsinh(b/k) if k else b)-L[i,start:stop],k)
        a = np.where(ok[start:stop],z,np.inf).reshape(-1,d)
        a = np.vstack((np.roll(a,1,1),a,np.roll(a,-1,1)))
        if np.isfinite(a).all():
            dist = _quantiles(a.T)
        else:
            a.sort(0)
            size = np.isfinite(a).sum(0)
            pos = (size[:,None]-1).clip(0)*_PROBS
            l = pos.astype(int)
            s = a[l,np.arange(d)[:,None]]
            dist = s+(pos-l)*(a[np.minimum(l+1,(size-1)[:,None]),np.arange(d)[:,None]]-s)
            if not size.all():
                old = x[obs[:obs.searchsorted(stop)]]
                dist[size==0] = _quantiles(old) if len(old)>1 else old[0]
        z = dist[(targets-n)%d]
        return _inverse((np.arcsinh(z/k) if k else z)+L[i,targets,None],k)

    def loss(e):
        return np.maximum(_PROBS*e,(_PROBS-1)*e).mean((-2,-1))

    direct = sample(2,split,u[j:])
    a = loss(x[u[j:],None]-direct)
    hist = _quantiles(err[:,:j]/v[:j])
    b = loss(err[:,j:,None]-hist[:,None]*v[j:,None])
    share = (.4+2*(b-a)/(b+1e-12)).clip(0,.8)
    return q+share[band]*(sample(-1,n,n+horizon-1).T-q)


def _holt(x,obs,d,horizon):
    n = len(x)
    ratio = x.min()>0
    f = np.ones(d) if ratio else np.zeros(d)
    k = n//d
    if d>1 and k>=2:
        a = x[-k*d:].reshape(k,d)
        level = a.mean(1,keepdims=True)
        a = a/level-1 if ratio else a-level
        b = np.median(a,0)
        if ratio:
            b = (1+b)/(1+b.mean())-1
            b = b.clip(-.99,None)
        else:
            b -= b.mean()
        f += b*max(0,1-2*np.mean((a-b)**2)/((k-1)*(np.mean(b*b)+1e-15)))
    s = f[(np.arange(n)-n)%d]
    z = x/s if ratio else x-s
    alpha,beta,phi = np.indices((5,4,5)).reshape(3,-1)
    alpha = np.array([.1,.25,.45,.7,.95])[alpha]
    beta = np.array([0,.05,.2,.5])[beta]
    phi = np.array([.8,.9,.96,.99,1.])[phi]
    A = np.zeros((n,100))
    B = np.zeros_like(A)
    A[0] = z[0]
    for i in range(1,n):
        trend = phi*B[i-1]
        a = A[i-1]+trend
        change = alpha*(z[i]-a)
        A[i] = a+change
        B[i] = trend+beta*change
    def damp(h):
        return np.where(phi==1,h[:,None],phi*(1-phi**h[:,None])/np.maximum(1-phi,1e-15))
    # Bound temporary arrays while retaining the whole parameter grid.
    j,i = np.tril_indices(n,-1)
    ok = (j-i<=len(horizon)) & np.isin(j,obs)
    j,i = j[ok],i[ok]
    step = (len(j)+1535)//1536
    j,i = j[::step],i[::step]
    D = damp(np.arange(n))
    loss = np.full(100,1e-12)
    for l in range(0,len(j),256):
        t,u = i[l:l+256],j[l:l+256]
        a = B[t]*D[u-t]+A[t]
        a = a*s[u,None] if ratio else a+s[u,None]
        loss += abs(a-x[u,None]).sum(0)
    w = (loss.min()/loss)**8
    z = (A[-1]+B[-1]*damp(horizon))@(w/w.sum())
    s = f[(horizon-1)%d]
    return z*s if ratio else z+s
