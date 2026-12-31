import numpy as np
from scipy.ndimage import uniform_filter1d as smooth

Q = np.arange(1, 10) / 10
clip = np.clip
eps = 1e-12


def med(x, axis=-1):
    k = x.shape[axis]//2
    y = np.moveaxis(x,axis,-1) if axis==0 else x
    if k < 32:
        a = np.sort(y)
    else:
        a = np.partition(y, (k-1, k))
    return a[...,k] if y.shape[-1]%2 else .5*(a[...,k]+a[...,k-1])


def periods(m, freq):
    f = str(freq).upper().split('-')[0].replace('MIN', 'T')
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    day = {'S':86400, 'T':1440, 'H':24}.get(unit, 0) // k
    ps = [int(m)]
    if day:
        ps += [day, 7*day]
        if day >= 1440:
            ps.append(day//24)
    elif unit == 'D':
        ps += [7//k, round(365.25/k)]
    elif unit == 'W':
        ps.append(round(52/k))
    elif unit.startswith('M'):
        ps.append(12//k)
    elif unit.startswith('Q'):
        ps.append(4//k)
    return sorted(set(p for p in ps if p > 1)), day


def fill(x, p):
    # Right-align cycles, including a possible partial first cycle.
    n = len(x)
    a = np.pad(x, ((-n)%p, 0), constant_values=np.nan).reshape(-1, p)
    def center(a):
        k = np.isfinite(a).sum(1)
        i = np.arange(len(a))
        b = np.sort(a)
        return .5*(b[i,k//2]+b[i,(k-1)//2])
    empty = np.isnan(a).all(1)
    a[empty] = med(x[np.isfinite(x)])
    u = center(a)
    if empty.any():
        u[empty] = u[np.flatnonzero(~empty)[np.maximum(0, (~empty).cumsum()[empty]-1)]]
        a[empty] = np.nan
    a -= u[:, None]
    a[:, np.isnan(a).all(0)] = 0
    z = (u[:, None] + center(a.T)).ravel()[-n:]
    return np.where(np.isnan(x), z, x)


def clean(x, p):
    k = len(x)//p
    a = x[-k*p:].reshape(k, p)
    z = a - med(a, 1)[:, None]
    z -= med(z, 0)
    s = med(abs(z), 0)
    bound = 6*(.5*s + .5*smooth(s, 5, mode='wrap') + .1*med(s) + eps)
    bad = abs(z) > bound
    if bad.mean() <= .1 and bad.any():
        bad.ravel()[np.flatnonzero(~bad)[-1]+1:] = False
        a[bad] -= (z - clip(z, -bound, bound))[bad]


def seasonal(x, p):
    k = min(len(x)//p, 40)
    a = x[-k*p:].reshape(k, p)
    u = a.mean(1)
    slope = np.empty(k)
    slope[0], slope[-1] = u[1]-u[0], u[-1]-u[-2]
    slope[1:-1] = (u[2:]-u[:-2])/2
    z = a - u[:, None] - slope[:,None]*((np.arange(p)+.5)/p-.5)
    if k >= 4:
        mid = med(z, 0)
        s = med(abs(z-mid), 0)
        b = 3*(s + .5*med(s)) + eps
        z = clip(z, mid-b, mid+b)
        z -= z.mean(1)[:, None]
    w = np.exp(np.arange(k)/12)
    w /= w.sum()
    v = w@w

    def shrink(a):
        t = w@a
        noise = (w*w)@((a-t)**2).mean(1)/(1-v)
        r = max(0., 1-2*noise/(t@t/p+eps**2))
        return t*r, r

    if p < 8:
        t, r = shrink(z)
    else:
        size = 2*max(1, p//24)+1
        low = smooth(z, size, axis=1, mode='wrap')
        t, r = shrink(low)
        fine, b = shrink(z-low)
        t += fine
        r = b + (r-b)/size
    return t, r*v


def waves(x, H):
    # Frequencies in radians/sample. Linear fit, then joint Gauss-Newton.
    n = min(1536, len(x))
    k = 2*n//3
    size = k//6 | 1
    a = x[-n:]
    y = a[:k]-smooth(a[:k], size)
    val = a[k:]-smooth(a[k:], size)
    power = y@y
    if power < k*eps**2:
        return
    L = 1 << (4*k-1).bit_length()
    t = np.arange(n+H)-k/2

    def solve(A, y):
        g = A@A.T
        g.flat[::len(g)+1] += 1e-8*(1+g.diagonal())
        return np.linalg.solve(g, A@y)

    def fit(y, f, b, d, steps):
        u = t[:len(y)]
        m = len(f)
        B = np.empty((3*m,len(y)))
        c, s = B[:m], B[m:2*m]
        for j in range(steps+1):
            phase = np.outer(f, u).astype(np.float32)
            np.cos(phase,out=c)
            np.sin(phase,out=s)
            if j == steps:
                coef = solve(B[:2*m],y)
                return f, coef[:m], coef[m:], y-coef@B[:2*m]
            if len(b)<m:
                # Initialize only the new line from the last residual.
                b = np.append(b, (2/k)*(c[-1]@e))
                d = np.append(d, (2/k)*(s[-1]@e))
            B[2*m:] = (d[:,None]*c-b[:,None]*s)*(u/k)
            coef = solve(B,y)
            b, d = coef[:m], coef[m:2*m]
            f = f + clip(coef[2*m:],-2,2)/k

    def synth(u):
        z = np.outer(f, u).astype(np.float32)
        return b.astype(np.float32)@np.cos(z)+d.astype(np.float32)@np.sin(z)

    e = y
    f = b = d = np.empty(0)
    reference = val@val
    best = reference
    chosen = None
    for j in range(8):
        spec = abs(np.fft.rfft(e, L))
        spec[:round(4*L/k)] = 0
        i = spec.argmax()
        if 2*spec[i]**2 < max(.025*k, 2*np.log(k))*(e@e):
            break
        f, b, d, e = fit(y, np.append(f, i*(2*np.pi/L)), b, d, 1)
        v = val-synth(t[k:n])
        if v@v < best:
            best, chosen = v@v, (f,b,d)
        if e@e < .001*power or (j==3 and chosen is None):
            break
    if chosen is not None and best < .85*reference:
        f, b, d, e = fit(a-smooth(a, size), *chosen, 2)
        return synth(np.arange(n-len(x), n+H)-k/2)


def levels(x, p, drift):
    # Clip slow and within-block deviations separately for long windows.
    n = len(x)
    a = np.pad(x, ((-n)%p, 0), mode='edge') if n%p else x
    base = np.repeat(med(a.reshape(-1,p), 1), p)[-n:]
    center = med(base)
    limit = 2.25*med(abs(base-center))
    r = x-base
    b = 1.5*med(abs(r))
    robust = clip(base, center-limit, center+limit)+clip(r, -b, b)
    y = x*drift+robust*(1-drift)
    w = [1]
    while w[-1]*3 < n:
        w.append(3*w[-1])
    w = np.array(w+[n])
    rows = np.empty((len(w),n))
    for z, ix in ((x, np.where(w<p)[0]), (y, np.where(w>=p)[0])):
        a = z.cumsum()
        if len(ix):
            early = a[:w[ix[-1]]]/np.arange(1,w[ix[-1]]+1)
            for j in ix:
                l = w[j]
                rows[j,:l] = early[:l]
                rows[j,l:] = (a[l:]-a[:-l])/l
    for j in range(len(w)-1):
        rows[j] -= rows[j+1]
    return w[:-1], rows[:-1].T, rows[-1]


def dispersion(x, p):
    # Shrink the scale for each clock time toward a common scale.
    k = min(40,len(x)//p-1)
    if k < 4:
        return np.ones(p)
    a = abs(x[-k*p:]-x[-(k+1)*p:-p])
    s = np.minimum(a,4*a.mean()).reshape(k,p).mean(0)
    if p >= 24:
        s = .5*(s+smooth(s,3,mode='wrap'))
    u = s.mean()
    return np.minimum(4, 1+(s-u)/(u+eps)*k/(k+12))


def zeros(out, raw, p):
    # A point mass at zero cannot be represented by shifted errors alone.
    k = min(40,len(raw)//p)
    a = raw[-k*p:].reshape(k,p)
    hit = (a==0)
    obs = np.isfinite(a)
    rate = hit.sum()/max(1,obs.sum())
    count = obs.sum(0)+4
    prob = (hit.sum(0)+4*rate)/count
    prob -= np.sqrt(prob*(1-prob)/count)
    z = (hit-prob).ravel()*obs.ravel()
    rho = clip((z[1:]@z[:-1])/(z[:-1]@z[:-1]+eps),0,1)
    h = np.arange(out.shape[1])
    mass = prob[h%p]
    if obs[-1,-1]:
        mass += (hit[-1,-1]-mass)*rho**(h+1)
    out[Q[:,None]<=mass] = 0


def forecast(x, H, p, ps, df, valid):
    n = len(x)
    def gap(l):
        return abs(x[l:]-x[:-l]).mean()+eps
    lag = min(H, n//5)
    ratio = gap(2*lag)/gap(lag)
    drift = clip((ratio-1)/(np.sqrt(2)-1), 0, 1)
    # Keep systematic forecast bias if changes are directional and
    # grow faster with lag than a random walk would predict.
    delta = x[lag:]-x[:-lag]
    trend = clip((ratio-np.sqrt(2))/(2-np.sqrt(2)),0,1)
    trend *= (delta.mean()/(abs(delta).mean()+eps))**2
    drift += (.75-drift)*max(0, 1-n/100)
    noise = clip((gap(1)/gap(min(n//3,13))-.28)/.72, 0, 1)
    w, X, base = levels(x, p, drift)
    keep = (1-noise**2/np.sqrt(w))*(1-(1-drift)*w/n)
    a = np.empty(n+1)
    a[0] = 0
    x.cumsum(out=a[1:])
    future = np.arange(1,H+1)
    prior = keep*(drift+(1-drift)*np.exp(-future[:,None]/(2.5*w)))

    # Batch all origin/horizon bands in one stack of small systems.
    top = min(H, n//3)
    lo = 3**np.arange(len(w))
    lo = lo[lo<=top,None]
    hi = np.minimum(top, 3*lo-1)
    mid = (hi+lo)/2
    count = min(256, n-top)
    u = np.arange(count)
    h = lo+((u*.618033989 % 1)*(hi-lo+1)).astype(int)
    j = hi+((n-hi)*(u+(u*.41421356 % 1))/count).astype(int)
    ok = valid[j]
    ok[~ok.any(1)] = True
    num = ok.sum(1, keepdims=True)

    o = j-h
    F = X[o]
    pred = base[o]+np.einsum('...i,...i->...',F,prior[h-1])
    # The most recent available observation of the target phase.
    if ps:
        cols = [F]
        i = o+1
        for l in ps:
            z = x[o-((-h)%l)] - (a[i]-a[np.maximum(i-l,0)])/l
            cols.append(np.where(i>=l, z, 0)[...,None])
        F = np.concatenate(cols,axis=-1)
    e = (x[j]-pred)*ok
    r = e
    scale = abs(e).sum(1,keepdims=True)/num+eps
    ne = np.minimum(num, n/(1+mid*drift))
    span = np.concatenate((w,ps))
    energy = np.einsum('bij,bij->bj',F,F)/count
    pen = 12*(scale**2+energy)*(1+num*np.minimum(span,mid)/n)
    d = np.arange(len(span))
    for _ in range(2):
        A = (F*(ok*scale/(abs(r)+.4*scale))[...,None]).swapaxes(1,2)
        g = A@F
        g[:,d,d] += pen
        beta = np.linalg.solve(g,A@e[...,None])
        r = e-(F@beta)[...,0]
    phase = dispersion(x,p) if p in ps else np.ones(p)
    r /= phase[(j-n)%p]
    r[~ok] = np.inf
    r.sort(axis=1)
    rank = (num-1)*Q
    left = rank.astype(int)
    q = np.take_along_axis(r,left,1)
    q += (rank-left)*(np.take_along_axis(r,np.ceil(rank).astype(int),1)-q)
    inflate = np.minimum(1.45, 1+df+2/(ne+5))
    q = (q-q[:,4:5])*inflate+q[:,4:5]*(1-drift*(1-trend)*8/(ne+8))
    # All future horizons share the same vector of level contrasts.
    b = beta[...,0]
    bias = b[:,:len(w)]@X[-1]
    knots = np.column_stack((q, bias, b[:,len(w):]))
    t = np.interp(future,mid[:,0],np.arange(len(mid)))
    i = t.astype(int)
    v = knots[i]
    v += (t-i)[:,None]*(knots[np.ceil(t).astype(int)]-v)
    loc = base[-1]+prior@X[-1]+v[:,9]
    for r,l in enumerate(ps):
        loc += v[:,10+r]*(x[-1-((-future)%l)]-(a[n]-a[n-l])/l)
    q = v[:,:9].T*phase[(future-1)%p]
    factor = (future/clip(future, mid[0,0], mid[-1,0]))**(.45*drift)
    # Discount short-lived volatility as the horizon grows.
    window = max(p,32)
    if n>2*window:
        change = abs(np.diff(x))
        ratio = (change[-window:].mean()+eps)/(change.mean()+eps)
        factor *= 1+(clip(np.sqrt(ratio),.5,2)-1)*np.exp(-future/window)
    return loc+q[4]+(q-q[4])*factor


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, float)
    valid = np.isfinite(y)
    v = y[valid]
    if not len(v) or v.min() == v.max():
        return np.full((9,H), v[0] if len(v) else 0.)
    start = valid.argmax()
    valid = valid[start:]
    n = len(valid)
    positive = v.min() >= 0
    whole = positive and (v == np.rint(v)).all()
    i = (len(v)-1)//20
    a, b = np.partition(abs(v), (i, len(v)-1-i))[[i, -1-i]]
    scale = b or abs(v).max()
    x = clip(np.where(valid, y[start:], np.nan)/scale, -1e6, 1e6)
    trans = positive and len(v)>=64 and b>1.5*a
    if trans:
        s = max(.1, med(x[valid]))
        x = np.arcsinh(x/s)
    lags, day = periods(m, freq)
    lags = [l for l in lags if l < n]
    ps = [l for l in lags if 2*l <= n]
    p = day if 1 < day <= n//2 else (ps[0] if ps else min(7, max(2,n//4)))
    if not valid.all():
        x = fill(x, p)
    if len(v)<8:
        out = np.repeat(np.quantile(x, Q)[:,None], H, 1)
    else:
        cy = max([l for l in ps if l*4<=n] or [p])
        if n >= 4*cy and np.count_nonzero(x) > n//2:
            clean(x, cy)
        extra = np.zeros(H)
        df = 0
        t = np.arange(-n, H)
        for l in ps:
            curve, cost = seasonal(x, l)
            z = curve[t%l]
            x -= z[:n]
            extra += z[n:]
            df += cost
        if n>=192:
            z = waves(x, H)
            if z is not None:
                x -= z[:n]
                extra += z[n:]
        out = extra+forecast(x, H, p, lags, df, valid)
        if positive and np.count_nonzero(v)<=.8*len(v):
            zeros(out, y[start:], p if p in ps else 1)
    if trans:
        out = np.sinh(clip(out, -20, 20))*s
    if positive:
        out = np.maximum(out, 0)
    out = np.maximum.accumulate(np.nan_to_num(out*scale),axis=0)
    return np.rint(out) if whole else out
