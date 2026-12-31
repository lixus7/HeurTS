import numpy as np
from numpy import fft


_GRID = np.arange(768)
# Golden-ratio sequence: spread the leads without locking to a calendar.
_FRAC = (_GRID * ((5**.5-1)/2)) % 1
_TENTHS = np.arange(1, 10)
_EPS = 1e-10


def _average(x, k):
    """Trailing mean with shorter windows at the left edge."""
    s = np.cumsum(x)
    s[k:] -= s[:-k]
    return s / np.minimum(np.arange(1, len(x)+1), k)


def _calendar(m, freq):
    periods = {int(m)}
    day = 0
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    if unit in ('S', 'T', 'MIN', 'H'):
        dt = k * dict(S=1, T=60, MIN=60, H=3600)[unit]
        if 86400 % dt == 0:
            day = 86400//dt
        periods.update(t//dt for t in (60, 3600, 86400, 604800, 31536000)
                       if t % dt == 0)
    else:
        cal = {'D': (7, 365), 'B': (5, 260), 'W': (52,),
               'M': (12,), 'MS': (12,), 'ME': (12,), 'Q': (4,)}
        periods.update(round(t/k) for t in cal.get(unit, ()))
    return periods, day


def _cycles(x, m, freq, spread):
    n = len(x)
    periods, _ = _calendar(m, freq)

    # A non-calendar peak needs both persistence and an intervening valley.
    if n >= 32:
        recent = x[-4096:]
        w = len(recent)//8
        z = recent - _average(recent, w)
        z[:w] *= np.arange(w)/w
        size = 1 << (2*len(z)-1).bit_length()
        spec = fft.rfft(z, size)
        ac = fft.irfft(spec.real**2 + spec.imag**2, size)[:len(z)//3+1]
        peak = np.minimum(ac, ac-np.minimum.accumulate(ac))
        peak[1:-1] *= (ac[1:-1] >= ac[:-2]) & (ac[1:-1] > ac[2:])
        p = 2 + peak[2:].argmax()
        if peak[p] > .2*ac[0]:
            periods.add(p)

    scores = []
    for p in periods:
        if 2 <= p <= 2*n//3:
            err = np.abs(x[p:] - x[:-p]).mean()
            r = max(1, p//2)
            ref = min(spread, np.abs(x[r:] - x[:-r]).mean())
            strength = max(0., 1 - err/max(ref, _EPS))
            if strength > 1/(n-p)**.5 or p == m:
                scores.append((strength, p))
    cycles = []
    for strength, p in sorted(scores, reverse=True)[:2]:
        # Mean of up to eight observations in the same phase, including x[t].
        a = np.zeros(((n+p-1)//p, p))
        a.ravel()[:n] = x
        np.cumsum(a, axis=0, out=a)
        a[8:] -= a[:-8]
        profile = a.ravel()[:n] / np.minimum(8, 1 + np.arange(n)//p)
        cycles.append((p, strength, profile))
    return cycles


def _quant(x):
    n = x.shape[-1]
    i = _TENTHS*n//10
    return np.sort(x, axis=-1)[..., i].T


def _calibrate(y, fitted, pred, vol, future_vol, band, repeated, effective, phase):
    """Row i holds training predictions for the i-th horizon band."""
    rows, n = y.shape
    error = y-fitted
    bins = min(12, n//64)
    if bins >= 2 or repeated:
        noise = np.abs(error).mean(axis=1)
    if bins >= 2:
        signal = np.abs(fitted-fitted.mean(axis=1, keepdims=True)).mean(axis=1)
        local = np.minimum(1., 2*signal/(noise+_EPS))[band]
        width = n//bins
        order = np.argsort(fitted, axis=1)
        if n % bins:
            order = order[:, _GRID[:bins*width]*(n-1)//(bins*width-1)]
        groups = order.reshape(rows, bins, width)
        row = np.arange(rows)[:, None, None]
        knots = fitted[row, groups].mean(axis=2)
        right = (knots[band] < pred[:, None]).sum(axis=1).clip(1, bins-1)
        left = right-1
        low = knots[band, left]
        a = ((pred-low)/np.maximum(knots[band, right]-low, _EPS)).clip(0, 1)

        def interp(values):
            levels = _quant(values[row, groups])
            lower = levels[:, left, band]
            return lower + a*(levels[:, right, band]-lower)

    if repeated:
        # Use observed quantiles to retain atoms (especially zero demand).
        naive = np.abs(y-y.mean(axis=1, keepdims=True)).mean(axis=1)
        mass = min(1., 3*repeated)*np.minimum(1., noise/(.5*naive+_EPS))
        raw = _quant(y)[:, band]
        if bins >= 2:
            raw += local*(interp(y)-raw)
        if mass.min() == 1:
            return raw

    res = error/vol
    if phase:
        old = res
        res = res/phase[0]
    q = _quant(res)
    # Overlapping misses may represent a single long excursion.
    q -= q[4] * (5/(5+effective))
    out = q[:, band]
    if bins >= 2:
        mix = .5 * local * (effective/(effective+12))[band]
        out += mix*(interp(res)-out)
    out *= future_vol
    if phase:
        mid = _quant(old)[4]*(effective/(5+effective))
        center = mid[band]
        if bins>=2:
            center += mix*(interp(old)[4]-center)
        out = center*future_vol+(out-out[4])*phase[1]
    out += pred
    if repeated:
        out += mass[band]*(raw-out)
    return out


def _fit(A, target, recency, effective):
    """Batched ridge fits. Reweight once towards absolute error."""
    penalty = (.004 + .5/effective)[:, None]
    scale = np.abs(target).mean(axis=1) + _EPS
    diag = np.arange(A.shape[1])

    def solve(w):
        aw = A*w[:, None, :]
        gram = aw @ A.swapaxes(1, 2)
        floor = w.sum(axis=1)*scale**2
        gram[:, diag, diag] += penalty*(gram[:, diag, diag]+floor[:, None])
        return np.linalg.solve(gram, aw @ target[:, :, None])

    initial = solve(recency)
    err = np.abs(target-(A.swapaxes(1, 2) @ initial)[:, :, 0])
    w = recency / (1 + err/(err.mean(axis=1, keepdims=True)+_EPS))
    return solve(w)[:, :, 0]


def _mean_at(s, end, k):
    return (s[end]-s[np.maximum(0, end-k)])/np.minimum(end, k)


def _forecast(x, pos, H, gap, m, freq, repeated, raw, factor, encode, decode):
    n = len(x)
    steps = gap + np.arange(1, H+1)
    # Mean pairwise absolute difference, with the ordered-sample identity.
    spread = max(_EPS, np.sort(x) @ (4*np.arange(n)-2*(n-1)) / n**2)
    dx = np.empty(n)
    dx[0] = 0.
    dx[1:] = np.abs(x[1:]-x[:-1])
    avg_change = dx.mean()
    persistence = max(0., 1 - avg_change/spread)
    cycles = _cycles(x, m, freq, spread)
    season = cycles[0][1] if cycles else 0.
    period = cycles[0][0] if season > .25 else 1
    first = max([3]+[p-1 for p, _, _ in cycles])
    if len(pos) < n:
        first = pos[pos.searchsorted(first)]
    limit = min(steps[-1], max(1, min(n//4, (n-first)//2)))
    centers = [1]
    while centers[-1] < limit:
        centers.append(min(4*centers[-1], limit))

    hs = np.array(centers)
    hs = hs[max(0, hs.searchsorted(steps[0])-1):]
    rows = len(hs)
    # Two adjacent models per future date. Their quantiles will be blended.
    ix = hs.searchsorted(steps)
    left = np.maximum(0, ix-1)
    right = np.minimum(rows-1, ix)
    band = np.concatenate((left, right))
    alpha = np.minimum(1., (steps-hs[left])/np.maximum(1, hs[right]-hs[left]))

    # Spread the target dates across the available history in each band.
    start = pos.searchsorted(first+hs)
    count = min(len(_GRID), len(pos)-start[-1])
    if count < 2:
        return np.repeat(_quant(x[pos])[:, None], H, axis=1)
    t = pos[start[:, None] + (len(pos)-1-start[:, None])*_GRID[:count]//(count-1)]
    span = hs[:, None]//2
    lead = hs[:, None]-span + (_FRAC[:count]*(2*span+1)).astype(int)
    origin = np.maximum(first, t-lead)
    if len(pos) < n:
        # Past interpolations must use only observations up to the origin.
        origin = pos[pos.searchsorted(origin, side='right')-1]
    lead = t-origin
    effective = np.minimum(count, (n-first)/np.maximum(hs, lead.mean(axis=1)))
    train = count*rows
    o = np.concatenate((origin.ravel(), np.full(2*H, n-1)))
    d = np.concatenate((lead.ravel(), steps, steps))
    windows = np.minimum(n//4, np.maximum(max(4, period), hs))
    k = np.concatenate((np.repeat(windows, count), windows[band]))
    sx = np.concatenate(([0.], np.cumsum(x)))
    level = _mean_at(sx, o+1, k)
    trend = 2*(level-_mean_at(sx, o+1, 2*k))*np.minimum(d/k, 1.5)

    # Regress differences from the local level. Shrink towards a mixture
    # of persistence, smoothing, damped drift and phase averages.
    cols = [x[o]-level, _mean_at(sx, o+1, 4)-level,
            _mean_at(sx, o+1, n//2)-level, trend, x[o]-x[o-1]]
    keep = persistence*(1-season)
    prior = [keep*persistence, keep*(1-persistence),
             .5*(1-persistence)*(1-season), .35*keep, 0.]
    for j, (p, strength, profile) in enumerate(cycles):
        phase = o - (-d % p)
        cols.extend([profile[phase]-level, x[phase]-profile[phase],
                     profile[o]-level])
        prior.extend([strength if j == 0 else 0., 0., 0.])
    X = np.array(cols)
    base = level + np.asarray(prior) @ X
    A = X[:, :train].reshape(len(cols), rows, count).swapaxes(0, 1)
    baseline = base[:train].reshape(rows, count)
    y = x[t]
    coef = _fit(A, y-baseline, np.exp((t-n)/n), effective)
    fitted = baseline + (coef[:, None, :] @ A)[:, 0, :]
    pred = base[train:] + np.einsum('ij,ji->i', coef[band], X[:, train:])

    # Temper scale changes by using the square root of relative volatility.
    sd = np.concatenate(([0.], np.cumsum(dx)))
    ends = np.concatenate((origin+1, np.full((rows, 1), n)), axis=1)
    v = _mean_at(sd, ends, np.maximum(16, windows[:, None]))
    vol = np.sqrt(((v+_EPS)/(avg_change+_EPS)).clip(.25, 4))
    # Keep the full baseline fit. Match the two routes on recent labels.
    size = min(count,max(250,2*count//5))
    recent = slice(count-size,None)
    t,origin,y = t[:,recent],origin[:,recent],y[:,recent]
    fitted,vol = fitted[:,recent],vol[:,recent]
    ne = (effective*(n-origin.min(1))/(n-first)).clip(1,size)
    fitted,pred,far,ph,emp = _combine(raw,factor,m,freq,t,origin,steps,band,
                                    ne,fitted,pred,encode,decode)
    if ph is not None:
        ph = ph[t%len(ph)],ph[(n-1+d[train:])%len(ph)]
    q = _calibrate(y,fitted,pred,vol[:,:-1],vol[band,-1],band,repeated,ne,ph)
    q = q[:, :H] + alpha*(q[:, H:]-q[:, :H])
    inflation = 1 + min(.3, 5/count)
    inflation *= np.maximum(1, steps/limit)**(.25*persistence*(1-season))
    q = decode(q[4] + inflation*(q-q[4]))
    if far:
        u,p = far
        delta = u-q.mean(0)
        k = min(p,H)
        i = np.arange(H)
        a,b = np.maximum(0,i-k//2),np.minimum(H,i+(k+1)//2)
        c = np.r_[0.,delta.cumsum()]
        q += (c[b]-c[a])/(b-a)*steps/(steps+n/4)*min(1,(n-200)/200)
    if emp:
        v,w = emp
        q += (w[left]+alpha*(w[right]-w[left]))*(v-q)
    return encode(q)


def predict(y, H, m, freq):
    """Return ordered predictive deciles with shape (9, H)."""
    y = np.asarray(y, dtype=float)
    pos = np.flatnonzero(np.isfinite(y))
    if not len(pos):
        return np.zeros((9, H))
    raw = y[pos]
    if raw.min() == raw.max():
        return np.full((9, H), raw[-1])
    gap = len(y)-1-pos[-1]
    pos -= pos[0]
    n = pos[-1]+1
    # Scale before subtracting. A single enormous value must not cause
    # the other observations to underflow when scaled to the unit range.
    mag = np.abs(raw)
    j = int(.98*(len(raw)-1))
    factor = np.partition(mag, j)[j]
    if not factor:
        nonzero = mag[mag > 0]
        i = len(nonzero)//2
        factor = np.partition(nonzero, i)[i]
    with np.errstate(over='ignore', under='ignore'):
        z = (raw/factor).clip(-8, 8)
    mid = len(z)//2
    med = np.partition(z, mid)[mid]
    dev = np.abs(z-med)
    tail = np.partition(dev, j)[j]
    if not tail:
        changes = dev[dev > 0]
        if not len(changes):
            return np.full((9, H), raw[-1])
        i = len(changes)//2
        tail = np.partition(changes, i)[i]
    z = z.clip(med-8*tail, med+8*tail)
    lower, upper = z.min(), z.max()
    pad = upper-lower
    bound = np.finfo(float).max/max(1., factor)
    low = max(0. if lower >= 0 else -bound, lower-pad)
    high = min(0. if upper <= 0 else bound, upper+pad)
    repeated = max(np.mean(z == 0), np.mean(z == med))
    if repeated <= 1/len(z):
        repeated = 0.
    scale = max(abs(med), np.abs(z).max()/16)
    curved = lower >= 0 or upper <= 0
    if curved:
        z = np.arcsinh(z/scale)
        low, high = np.arcsinh([low/scale, high/scale])
    center = np.arcsinh(med/scale) if curved else med
    width = np.max(np.abs(z-center))
    if width == 0:
        return np.full((9, H), raw[-1])
    z = (z-center)/width
    if len(pos) < 10:
        w = .5/np.sqrt(1+gap+np.arange(H))
        q = (1-w)*np.quantile(z, _TENTHS/10)[:, None] + w*z[-1]
    else:
        x = z if len(pos) == n else np.interp(np.arange(n), pos, z)
        def encode(u):
            return ((np.arcsinh(u/scale) if curved else u)-center)/width
        def decode(u):
            v = (center+width*u).clip(low,high)
            return scale*np.sinh(v) if curved else v
        hist = np.full(n,np.nan)
        hist[pos] = raw
        q = _forecast(x,pos,H,gap,m,freq,repeated,hist,factor,encode,decode)
    q = (center + width*q).clip(low, high)
    if curved:
        q = np.sinh(q)*scale
    if 2 <= n < 250:
        q += .4*min(1,(250-n)/100)*(_holt(pos,raw,factor,n,H,gap,m,freq)-q[4])
        q = q.clip(lower-pad,upper+pad)
        if lower>=0: q = q.clip(min=0)
        if upper<=0: q = q.clip(max=0)
    with np.errstate(over='ignore', under='ignore'):
        result = np.nan_to_num(q*factor, nan=raw[-1], copy=False)
    return np.maximum.accumulate(result, axis=0)
def _basis(f, u):
    z = 2*np.pi*np.outer(f, u)
    return np.concatenate((np.cos(z),np.sin(z)))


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
        g = np.append(f,(j+s)/N)
        B = np.concatenate((B,_basis(g[-1:],u)))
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
        step = _ls(np.concatenate((B,slope)), d - c @ B, .01)[2*k:]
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
    # Eight modes should carry appreciable energy even before refinement.
    if m>=256:
        power = abs(fft.rfft(d[:m],1<<(m-1).bit_length()))[10:]**2
        if np.partition(power,-8)[-8:].sum()<.05*(d[:m]@d[:m])*m:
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
def _table(n, T):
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
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(1, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T):
    n = len(z); s, W, A, Kd, Xd = _table(n, T); c = np.r_[0., np.cumsum(z)]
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


def far_level(z, H):
    lo, hi = z.min(), z.max()
    return (krig(z, H).clip(lo, hi)+ridge(z, H).clip(lo, hi))/2


def _med(a,axis=-1):
    if axis==0: a = a.T
    n = a.shape[-1]
    b = np.sort(a) if n<128 else np.partition(a,[(n-1)//2,n//2])
    return (b[...,(n-1)//2]+b[...,n//2])*.5


def _fill(x,p):
    n = len(x)
    if np.isfinite(x).all(): return x
    a = np.full((-(-n//p),p),np.nan)
    a.ravel()[:n] = x
    def med(a):
        ok = np.isfinite(a).any(1)
        u = np.zeros(len(a))
        c = np.isfinite(a).sum(1)[ok]
        i = np.arange(len(c))
        b = np.sort(a[ok])
        u[ok] = (b[i,(c-1)//2]+b[i,c//2])*.5
        j = np.maximum.accumulate(np.where(ok,np.arange(len(a)),0))
        return u[j]
    level = med(a)[:,None]
    phase = med((a-level).T)
    return np.where(np.isfinite(x),x,(level+phase).ravel()[:n])


def _blur(a):
    p = a.shape[-1]
    k = max(1,p//24)
    if k==1:
        b = 2*a
        b[...,1:] += a[...,:-1]
        b[...,:-1] += a[...,1:]
        b[...,0] += a[...,-1]
        b[...,-1] += a[...,0]
        return b*.25
    c = np.concatenate((a[...,-k-1:],a,a[...,:k]),-1).cumsum(-1)
    return (c[...,2*k+1:]-c[...,:-2*k-1])/(2*k+1)


def _template(x,p):
    k = min(40,len(x)//p)
    a = x[-k*p:].reshape(k,p)
    if k>=4:
        r = a-_med(a,1)[:,None]
        r -= _med(r,0)
        s = _blur(_med(abs(r),0))*1.4826
        b = s+.1*s.mean()+_EPS
        bad = abs(r)>4*b
        if bad.mean()<=.1:
            change = r-r.clip(-4*b,4*b)
            if bad[-1,-1]:
                tail = np.argmin(bad.ravel()[::-1])
                change.ravel()[-tail:] = 0
                r.ravel()[-tail:] = 0
            a -= change
            a = a-(r-r.clip(-3*b,3*b)-change)
    level = a.mean(1)
    drift = np.empty(k)
    drift[1:-1] = .5*(level[2:]-level[:-2])
    drift[0],drift[-1] = level[1]-level[0],level[-1]-level[-2]
    a = a-level[:,None]-drift[:,None]*((np.arange(p)+.5)/p-.5)
    w = np.exp(np.arange(-k,0)/14)
    w /= w.sum()
    def shrink(a):
        u = w@a
        e = u@u
        v = (w@np.einsum('ij,ij->i',a,a)-e)/(1/(w@w)-1)
        return u*max(0.,1-2*max(0,v)/(e+1e-20))
    smooth = _blur(a)
    return shrink(smooth)+shrink(a-smooth)


def _similar(x,p,days):
    k = min(56,len(x)//p)
    a = x[-k*p:].reshape(k,p)
    a = a-a.mean(1)[:,None]
    # All pairs precede the first target week.
    b = np.lib.stride_tricks.sliding_window_view(a,8,0)
    cost = _blur(abs(b[:,:,-1:]-b[:,:,6::-1]).mean(0).T)
    cost += .25*cost.mean(0)+_EPS
    lag = np.array([*range(1,15),21,28])
    j = np.arange(days)[:,None]-lag
    val = a[j.clip(-k,-1)]
    w = ((j<0)&(j>=-k))[...,None]*(1/cost[(lag-1)%7])**4
    i = val.argsort(1)
    idx = (i+len(lag)*np.arange(days)[:,None,None])*p+np.arange(p)
    v = val.ravel()[idx]
    w = w.ravel()[idx]
    c = w.cumsum(1)
    c /= c[:,-1:]
    c.clip(.25,.75,out=c)
    c[:,1:] -= c[:,:-1]
    c[:,0] -= .25
    return (2*np.einsum('ijk,ijk->ik',v,c)).ravel()


def _robust(x,p,drift):
    n = len(x)
    k = n//p
    levels = _med(x[-k*p:].reshape(k,p),1)
    a = np.repeat(levels,p)
    if len(a)<n: a = np.r_[np.full(n-len(a),levels[0]),a]
    mid = _med(levels)
    s = 1.4826/ (1-.95*drift)
    l = 1.5*s*_med(abs(levels-mid))
    b = s*_med(abs(x-a))
    return a.clip(mid-l,mid+l)+(x-a).clip(-b,b),mid,l+b


def _periods(n,m,freq):
    periods,day = _calendar(m,freq)
    P = sorted(int(i) for i in periods if 1<i<=n//3)
    if day in P:
        P = [i for i in P if i>=day or i==m]
    p = day if day in P else (m if m in P else P[0] if P else 1)
    return P,int(p),day


def _combine(raw,factor,m,freq,t,origin,steps,band,eff,fitted,pred,enc,dec):
    n,H = len(raw),len(steps)
    rows,count = t.shape
    R = t.size
    end = np.concatenate((origin.ravel()+1,np.full(2*H,n)))
    target = np.concatenate((t.ravel(),n-1+steps,n-1+steps))
    row = np.concatenate((np.repeat(np.arange(rows),count),band))
    widths = 3**np.arange(int(np.log(n)/np.log(3))+1)
    A = np.zeros((len(widths)+2,len(end)))
    err = np.zeros(R)
    model = np.empty(len(end))
    rec = np.exp(2*(t-n)/n)
    far = ph = emp = None
    # Freeze templates at the first origin. Fit corrections only on
    # already realized targets, then refit with all labels for the future.
    base_fit = dec(fitted)
    held = None
    for ix in (slice(0,R),slice(R,None)):
        o,g = end[ix],target[ix]
        cut = o.min()
        final = cut==n
        stop = n if final else g.max()+1
        P,p,day = _periods(cut,m,freq)
        obs = raw[:cut]
        if not np.isfinite(obs).all(): obs = obs[np.isfinite(obs)]
        j = int(.98*(len(obs)-1))
        a = np.partition(abs(obs),j)[j] or max(abs(obs).max(),1e-300)
        with np.errstate(over='ignore',under='ignore'):
            x = (raw[:stop]/a).clip(-8,8)
        curved = len(obs)>=100 and obs.min()>=0
        if curved:
            j,k = len(obs)//10,len(obs)//2
            values = np.partition(obs,[j,k])
            curved = values[j]<a/1.5
        if curved:
            scale = max(values[k]/a,1/16)
            x = np.arcsinh(x/scale)
        def invert(z,a=a,curved=curved,scale=scale if curved else 1.):
            with np.errstate(over='ignore',under='ignore'):
                v = scale*np.sinh(z.clip(-4,4)) if curved else z
                return (v*(a/factor)).clip(-16,16) if a/factor<1e100 else np.nan_to_num(v*a/factor).clip(-16,16)
        clean = _fill(x[:cut],p)
        y = clean.copy()
        i = np.arange(max(stop,g.max()+1))-cut
        s = np.zeros(len(i))
        long = np.zeros(len(i))
        nested = False
        for l in P:
            b = _template(y,l)
            if l in (day,7*day) and b.any(): nested = True
            shape = b[i%l]
            y -= shape[:cut]
            s += shape
            if l>p: long += shape
        z = _periodic(y[-1280:],P[:2]) if P else None
        if z is not None:
            wave = z(i+min(1280,cut))
            s += wave
            y -= wave[:cut]
        h = g-o+1
        def diff(k):
            return abs(y[k:]-y[:-k]).mean()
        k = min(steps[-1],max(1,cut//4))
        drift = np.clip((diff(2*k)/(diff(k)+_EPS)-1)/(.5**-.5-1),0,1)
        noise = min(1,diff(1)/(diff(min(16,cut//2))+_EPS))
        trust = min(1,cut/100)
        drift = 1-trust*(1-drift)
        slow,mid,bound = _robust(y,p if p>1 else min(9,cut),drift)
        if not final:
            tail = x[cut:stop]-s[cut:stop]
            if not np.isfinite(tail).all():
                v = np.r_[y[-1],tail]
                tail = v[np.maximum.accumulate(np.isfinite(v)*np.arange(len(v)))][1:]
            y = np.r_[y,tail]
            slow = np.r_[slow,tail.clip(mid-bound,mid+bound)]
        cs,cr = np.append(0.,y.cumsum()),np.append(0.,slow.cumsum())
        w = widths[:,None]
        d = p if p>1 else 9
        j = widths.searchsorted(d)
        ends = o[:1] if final else o
        levels = np.vstack((_mean_at(cs,ends,w[:j]),_mean_at(cr,ends,w[j:])))
        base = cr[ends]/ends
        delta = -np.diff(np.vstack((levels,base)),axis=0)
        retain = np.exp(-h/(2.5*w))*np.minimum(1,o/(4*w))
        retain = (drift+(1-drift)*retain)*(1-trust*noise**2/w)
        shape = s[g]
        if nested and day==p and p>1 and cut>=14*p:
            alt = _similar(y[:cut]+s[:cut],p,min(7,(g.max()-cut)//p+1))
            shape = .5*(shape+alt[(g-cut)%(7*p)])
        prior = base+shape+(delta*retain).sum(0)
        A[:-2,ix] = delta
        if p>1:
            clock = y+s[:len(y)]
            cc = np.append(0.,clock.cumsum())
            for j,l in enumerate((p,p*7)):
                r = o-1-(-h%l)
                b = o-(o-1-r)//p*p
                A[-2+j,ix] = np.where(r>=0,clock[r.clip(min=0)]-_mean_at(cc,b.clip(min=1),p),0)
        if not final:
            err[ix] = x[g]-prior
            if long.any(): held = cut,p,x,long,invert
        fit_end = n if final else (cut+n)//2
        mask = t<fit_end
        if mask.any():
            known = mask.sum(1)
            X = A[:,:R].reshape(-1,rows,count).swapaxes(0,1)
            labels = err.reshape(t.shape)
            if not final:
                X,labels = X*mask[:,None],labels*mask
            coef = _fit(X,labels,rec*mask+1e-12,np.maximum(1,eff*(known/count)**2/2))
            prior += (o>=fit_end)*np.einsum('ij,ji->i',coef[row[ix]],A[:,ix])
        model[ix] = invert(prior)
    base = base_fit
    actual = invert(x[t])
    test = model[:R].reshape(t.shape)
    ratio = ((abs(actual-test)*rec).sum(1)+_EPS)/((abs(actual-base)*rec).sum(1)+_EPS)
    wt = .5*((1.15+2/np.sqrt(eff)-ratio)/.4).clip(0,1)
    wt += (.9-wt)*((.95-ratio)/.4).clip(0,1)
    if z is not None: wt[:] = .9
    fitted = enc(base+wt[:,None]*(test-base))
    u = dec(pred)
    pred = enc(u+wt[band]*(model[R:]-u))
    if n>200:
        std = y.std()+_EPS
        level = far_level((y-y.mean())/std,steps[-1])*std+y.mean()
        far = invert(level[-H:]+s[n-1+steps]),p
    if p>1 and n>=4*p:
        days = min(28,n//p)
        mat = clean[-days*p:].reshape(days,p)
        v = _blur(abs(mat-_med(mat,0)).mean(0))
        ph = np.roll((days*(v+_EPS)/(v.mean()+_EPS)+4)/(days+4),n%p)
        if days>=5:
            emp = _empirical(x,long,p,t,fitted,actual,steps,dec,invert,held)
    return fitted,pred,far,ph,emp


def _empirical(x,long,p,t,fitted,actual,steps,dec,invert,held):
    n = len(x)
    k = min(28,n//p)
    split = n-(k-k//2)*p
    def dist(a):
        a = a.reshape(-1,p)
        u = np.empty((3,len(a),p))
        u[0] = a
        u[1,:,:-1],u[1,:,-1] = a[:,1:],a[:,0]
        u[2,:,1:],u[2,:,0] = a[:,:-1],a[:,-1]
        u = u.reshape(-1,p)
        if np.isfinite(u).all(): return _quant(u.T)
        c = np.isfinite(u).sum(0)
        if not c.all(): return None
        return np.sort(u,0)[_TENTHS[:,None]*c//10,np.arange(p)]
    if held and held[0]<=split and held[1]==p:
        _,_,past,profile,back = held
    else:
        past,profile,back = x,np.zeros(n),invert
    v = dist((past-profile)[n-k*p:split])
    u = dist((x-long[:n])[-k*p:])
    if v is None or u is None: return
    future = n-1+steps
    q = invert(u[:,(steps-1)%p]+long[future])
    center = dec(fitted)
    valid = t>=np.maximum(split,t[:,t.shape[1]//2,None])
    e = actual-center
    c = (~valid).sum(1)
    b = np.sort(np.where(valid,np.inf,e))
    res = b[np.arange(len(t)),_TENTHS[:,None]*c//10]
    res[:,c==0] = 0
    j = np.where(valid)
    def loss(e):
        l = (e*_TENTHS[:,None]-10*np.minimum(e,0)).sum(0)
        return np.bincount(j[0],l,minlength=len(t))
    main = loss(e[j]-res[:,j[0]])
    other = loss(actual[j]-back(v[:,(t[j]-n)%p]+profile[t[j]]))
    w = .4+2*(main-other)/(main+other+_EPS)
    w[(c==0)|(c==t.shape[1])] = 0
    return q,w.clip(0,.8)


def _holt(pos,raw,factor,n,H,gap,m,freq):
    with np.errstate(over='ignore',under='ignore'):
        z = (raw/factor).clip(-8,8)
    p = _periods(n,m,freq)[1]
    x = np.full(n,np.nan)
    x[pos] = z
    x = _fill(x,p)
    mult = z.min()>0
    k = n//p
    a = x[-k*p:].reshape(k,p)
    level = a.mean(1)[:,None]
    mult = mult and x.min()>0
    r = (a-level)/(level if mult else 1)
    u = _med(r,0)
    u -= u.mean()
    s = u*(1-1.57*np.mean((r-u)**2)/(k*np.mean(u*u)+_EPS)).clip(0,1)
    h = gap+np.arange(1,H+1)
    b = s[(np.arange(n)-n)%p]
    y = x/np.maximum(.25,1+b) if mult else x-b
    damp = np.array([.8,.9,.96,.99,1])
    alpha,beta,phi = np.array(np.meshgrid([.1,.3,.55,.8,1],[0,.03,.12,.35],
                                          damp)).reshape(3,-1)
    lead = np.cumsum(damp**np.arange(1,max(n,h[-1])+1)[:,None],axis=0)
    l = np.empty((n,len(alpha)))
    d = np.zeros_like(l)
    l[0] = y[0]
    for i in range(1,n):
        trend = d[i-1]*phi
        pred = l[i-1]+trend
        l[i] = pred+alpha*(y[i]-pred)
        d[i] = trend+beta*(l[i]-pred)
    # Rotate stratified leads across origins, scoring only real readings.
    i = np.arange(len(pos)-1)
    stop = pos.searchsorted(pos[i]+H,'right')-i-1
    i = i[stop>0]
    j = pos[i]
    frac = (_FRAC[i,None]+np.arange(4))/4
    t = pos[i[:,None]+1+(frac*stop[i,None]).astype(int)]
    err = y[t,None,None]-l[j].reshape(-1,1,20,5)
    err -= d[j].reshape(-1,1,20,5)*lead[t-j[:,None]-1,None,:]
    wt = (1/(abs(err).sum((0,1))+_EPS))**6
    wt /= wt.sum()
    f = l[-1]@wt.ravel()+lead[h-1]@(d[-1].reshape(20,5)*wt).sum(0)
    return f*(1+s[(h-1)%p]) if mult else f+s[(h-1)%p]
