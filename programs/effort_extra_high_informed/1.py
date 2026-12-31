import numpy as np

Q = np.arange(1, 10) / 10
eps = 1e-12


def med(x, axis=None):
    if axis is None:
        x = x.ravel()
    elif axis == 0:
        x = x.T
    k = x.shape[-1]//2
    if x.shape[-1]%2:
        return np.partition(x,k)[...,k]
    z = np.partition(x,(k-1,k))
    return .5*(z[...,k-1]+z[...,k])


def quantiles(y):
    z = np.sort(y.T, axis=-1).T
    a = Q*(len(y)-1)
    i = a.astype(int)
    return z[i]+(a-i)[:,None]*(z[np.ceil(a).astype(int)]-z[i])


def unit(x):
    return np.clip(x, 0, 1)


def smooth(x, r, cycle=False):
    if not r:
        return x
    if cycle:
        y = np.concatenate((x[..., -r-1:], x, x[..., :r]), -1)
    else:
        y = np.concatenate((np.full(r+1,x[0]), x, np.full(r,x[-1])))
    c = y.cumsum(-1)
    k = 2*r+1
    return (c[..., k:]-c[..., :-k])/k


def periods(freq, m, n):
    f = str(freq).upper().split('-')[0]
    s = f.lstrip('0123456789')
    k = int(f[:len(f)-len(s)] or 1)
    d = dict(S=86400, T=1440, MIN=1440, H=24).get(s, 0)//k
    a = dict(D=7, W=52, M=12, MS=12, Q=4).get(s, 0)//k
    opts = [int(m), d, 7*d, a]
    if s == 'D':
        opts.append(365//k)
    if d*2 > n:
        opts.append(d//24)
    ps = sorted({j for j in opts if 2 <= j <= n//2})
    p = next((j for j in (d, a, m) if j in ps), ps[0] if ps else 1)
    return ps, int(p), d


def fill(x, p, ok):
    n = len(x)
    t = np.arange(n)
    r = max(p//2, 1)
    lo, hi = np.maximum(0, t-r), np.minimum(n, t+r+1)
    c = np.r_[0, np.where(ok, x, 0).cumsum()]
    f = np.r_[0, ok.cumsum()]
    count = f[hi]-f[lo]
    level = (c[hi]-c[lo])/np.maximum(1, count)
    j = np.flatnonzero(count)
    level = np.interp(t, j, level[j])
    phase = np.pad(x-level, ((-n)%p, 0), constant_values=np.nan).reshape(-1,p)
    use = np.isfinite(phase).any(0)
    b = np.zeros(p)
    b[use] = np.nanmedian(phase[:, use], 0)
    return np.where(ok, x, level+b[(t-n)%p])


def template(x, p):
    """Clip isolated events in x in place and estimate one future cycle."""
    k = min(len(x)//p, 42)
    z = x[-k*p:].reshape(k, p)
    r = p//16
    if k >= 4:
        a = z-med(z, 1)[:, None]
        e = a-med(a, 0)
        v = 1.48*med(abs(e), 0)
        v = np.maximum(v, .5*(smooth(v, r, True)+med(v))) + eps
        bad = abs(e) > 4*v
        if bad.mean() <= .1:
            e.ravel()[np.flatnonzero(~bad)[-1]+1:] = 0
            e3 = np.clip(e, -3*v, 3*v)
            e4 = np.clip(e, -4*v, 4*v)
            z -= e-e4
            z = z-(e4-e3)
    b = z.mean(1)
    a = z-b[:, None]-np.gradient(b)[:, None]*((np.arange(p)+.5)/p-.5)
    w = np.exp(np.arange(1-k, 1)/12)
    w /= w.sum()
    def shrink(y):
        u = w@y
        energy = u@u
        noise = w@((y-u)**2).sum(1)/(1/(w@w)-1)
        return u*max(0, 1-2*noise/(energy+1e-28))
    low = smooth(a, r, True)
    return shrink(low)+shrink(a-low) if r else shrink(a)


def waves(x, u):
    # Fit frequencies in cycles per record, with a centered time axis.
    n = min(len(x), 1536)
    if n < 96:
        return 0
    l = 2*n//3
    y = x[-n:]
    z = y[:l]-smooth(y[:l], n//16)
    test = y[l:]-smooth(y[l:], n//16)
    t = (np.arange(n)-l/2)*(2*np.pi/l)
    def design(f, t):
        z = np.empty((len(f),len(t)), complex)
        z[:,0] = np.exp(1j*t[0]*f)
        z[:,1:] = np.exp((2j*np.pi/l)*f[:,None])
        np.cumprod(z, axis=1, out=z)
        return np.concatenate((z.real,z.imag))
    def fit(a, b):
        return np.linalg.solve(a@a.T+1e-7*np.eye(len(a)), a@b)
    def refine(f, b, t, steps, a=None):
        if a is None:
            a = design(f, t)
        c = fit(a, b)
        for _ in range(steps):
            k = len(f)
            d = (a[:k]*c[k:, None]-a[k:]*c[:k, None])*t
            d /= np.sqrt((c[:k]**2+c[k:]**2)[:,None]+1e-30)
            j = fit(np.vstack((a, d)), b-c@a)[-k:]
            f = f+np.clip(j/(np.hypot(c[:k], c[k:])+1e-15), -.4, .4)
            a = design(f, t)
            c = fit(a, b)
        return f, c, b-c@a, a
    best = .85*(test@test)
    f = chosen = np.empty(0)
    e = z
    basis = np.empty((0,l))
    for _ in range(10):
        a = abs(np.fft.rfft(e, 2*l))
        a[:6] = 0
        j = a.argmax()
        if a[j]**2 <= 2*np.log(l)*(e@e+1e-28):
            break
        peak = design(np.array([j/2]), t[:l])
        basis = np.concatenate((basis[:len(f)], peak[:1], basis[len(f):], peak[1:]))
        f, c, e, basis = refine(np.append(f, j/2), z, t[:l], 1, basis)
        v = test-c@design(f, t[l:])
        if v@v < best:
            chosen, best = f, v@v
    if not len(chosen):
        return 0
    f, c, _, _ = refine(chosen, y-smooth(y, n//16), t, 2)
    t = (u+n-l/2)*(2*np.pi/l)
    return np.concatenate((c@design(f,t[:len(x)]), c@design(f,t[len(x):])))


def dynamics(x, p, H):
    n = len(x)
    def gap(i):
        return abs(x[i:]-x[:-i]).mean()
    l = max(1, min(H, n//5))
    a = max(1, l//3)
    ratio = (gap(2*l)+gap(2*a))/(gap(l)+gap(a)+eps)
    noise = unit(gap(1)/(gap(min(16, n//2))+eps))**2
    drift = unit((ratio-1)/(np.sqrt(2)-1))
    drift += (1-drift)*.65*unit(1-n/120)
    b = max(3, p)
    v = np.concatenate((np.full((-n)%b,x[0]),x)).reshape(-1, b)
    base = np.repeat(med(v, 1), b)[-n:]
    def bound(y, k):
        d = 1.48*k*med(abs(y)) + eps
        return np.clip(y, -d, d)
    c = med(base)
    rob = c+bound(base-c, 1.5)+bound(x-base, 1)
    return drift, noise, rob+drift*(x-rob)


def oracle(x, w, h, tail):
    """Predict from nested tail means under a fitted covariance mixture."""
    # Variance of sums determines both Allan variance and tail covariances.
    n = len(x)
    c = np.r_[0, x.cumsum()]
    b = 2**np.arange(int(np.log2(n/5))+1)
    v = []
    for j in b:
        e = c[2*j:]-2*c[j:-j]+c[:-2*j]
        v.append((e@e)/len(e)/j**2)
    rho = np.r_[0, np.exp(-1./b[::2]), 0]
    def var(j):
        # Last column uses the random walk kernel -|lag|/2 on contrasts.
        j = np.asarray(j, float)[...,None]
        s = j*(1+rho)/(1-rho)-2*rho*(1-rho**j)/(1-rho)**2
        s[..., -1] = ((j-j**3)/6)[..., 0]
        return s
    A = (4*var(b)-var(2*b))/(b**2*(np.array(v)+1e-24))[:, None]
    scale = np.sqrt((A*A).sum(0))
    A /= scale
    use = np.arange(len(rho))
    while True:
        B = A[:, use]
        z = np.linalg.solve(B.T@B+.01*np.eye(len(use)), B.sum(0))
        if z.min() >= 0:
            break
        use = np.delete(use, z.argmin())
    wt = np.zeros(len(rho))
    wt[use] = z/scale[use]
    wt /= wt.sum()
    a = var(w)@wt
    C = (a[:,None]+a-var(abs(w[:,None]-w))@wt)/(2*w[:,None]*w)
    T = (1-rho**w[:,None])/(w[:,None]*(1-rho))
    K = (T*wt)@(rho[:,None]**h)-.5*wt[-1]*(h+(w[:,None]-1)/2)
    D = -np.diff(np.eye(len(w)), axis=0)
    G = D@C@D.T
    coeff = np.linalg.solve(G+eps*np.eye(len(G)), D@(K-C[-1,:,None]))
    return tail[-1]+(D@tail)@coeff


def similar(y, s, p, h, conf):
    k = min(56, len(y)//p)
    a = y[-k*p:].reshape(k, p)
    a = a-a.mean(1, keepdims=True)
    lag = np.r_[1:15, 21, 28]
    lag = lag[lag < k]
    cost = np.array([abs(a[j:]-a[:-j]).mean(0) for j in lag])
    cost = smooth(cost, p//24, True)
    cost += (4/(4+k-lag))[:,None]*(cost.mean(0)-cost)+eps
    day, phase = divmod(h-1, p)
    back = lag[:, None]-day%7
    value = a[-np.maximum(back, 1), phase]
    wt = (back > 0)/cost[:, phase]**4
    order = value.argsort(0)
    wt = np.take_along_axis(wt, order, 0)
    wt /= wt.sum(0)
    mid = np.clip(wt.cumsum(0), .25, .75)
    shape = (np.diff(mid, axis=0, prepend=.25)*np.take_along_axis(value, order, 0)).sum(0)*2
    avg = s[:7*p].reshape(7,p).mean(1)
    return .5*conf*(shape+avg[day%7]-s[(h-1)%(7*p)])


def empirical(y, ok, p, i, h):
    k = min(len(y)//p, 28)
    a = y[-k*p:].reshape(k, p)
    valid = ok[-k*p:].reshape(k,p)
    def quant(rows):
        b, keep = a[:rows], valid[:rows]
        if p >= 24:
            b = np.vstack((b, np.roll(b, 1, 1), np.roll(b, -1, 1)))
            keep = np.vstack((keep, np.roll(keep, 1, 1), np.roll(keep, -1, 1)))
        if keep.all():
            return quantiles(b)
        # Fall back to seasonal imputation only for entirely unobserved phases.
        count = keep.sum(0)
        keep = keep | (count == 0)
        z = np.sort(np.where(keep,b,np.inf),axis=0)
        pos = Q[:,None]*(keep.sum(0)-1)
        lo = pos.astype(int)
        col = np.arange(p)
        return z[lo,col]+(pos-lo)*(z[np.ceil(pos).astype(int),col]-z[lo,col])
    j = (i-len(y))%p
    test = i >= len(y)-(k//2)*p
    return quant(k)[:, (h-1)%p], quant((k+1)//2)[:, j], test


def holt(y, p, h, ok):
    n = len(y)
    mul = y.min() > 0
    z = y
    s = np.zeros(len(h))
    if p > 1:
        v = smooth(y, p//2)
        a = (y-v)/np.maximum(v, eps) if mul else y-v
        b = a[n%p:].reshape(-1, p)
        pat = med(b, 0)
        pat -= pat.mean()
        pat *= unit(1-2*np.mean((b-pat)**2)/(len(b)*np.mean(pat**2)+1e-28))
        s = pat[(h-1)%p]
        a = pat[np.arange(-n, 0)%p]
        z = y/np.maximum(.2, 1+a) if mul else y-a
    alpha, beta, phi = np.indices((5,5,4)).reshape(3,-1)
    alpha = np.array([.1,.25,.5,.8,1])[alpha]
    beta = alpha*np.array([0,.03,.1,.3,.7])[beta]
    phi = np.array([.8,.93,.98,1])[phi]
    L = np.empty((n, len(phi)))
    T = np.zeros_like(L)
    L[0] = z[0]
    for j in range(1,n):
        t = phi*T[j-1]
        f = L[j-1]+t
        L[j] = f+alpha*(z[j]-f)
        T[j] = t+beta*(z[j]-f)
    def gain(horizon):
        j = horizon[:,None]
        return np.where(phi == 1, j, phi*(1-phi**j)/np.maximum(1-phi,eps))
    loss = 0
    end = min(h[-1], n//2)
    leads = np.linspace(1, end, min(16, end)).round().astype(int)
    for j,g in zip(leads,gain(leads)):
        error = abs(z[j:,None]-L[:-j]-g*T[:-j])
        loss += error[ok[j:]].mean(0)
    wt = ((loss.min()+eps)/(loss+eps))**6
    f = (L[-1]+gain(h)*T[-1])@(wt/wt.sum())
    return f*(1+s) if mul else f+s


def forecast(x, raw, ok, h, p, lags, s, large, extra):
    """Fit horizon-specific corrections and calibrate on observed targets."""
    n = len(x)
    drift, noise, robust = dynamics(x, p, h[-1])
    w = np.array([3**j for j in range(10) if 3**j < .8*n]+[n])
    a = w[:-1]
    c = np.stack([np.r_[0, z.cumsum()] for z in (x, robust)])
    slow = (w > max(3,p)).astype(int)

    def means(t):
        left = np.maximum(0, t-w)
        return (c[slow,t]-c[slow,left])/(t-left)

    def prior(d):
        keep = drift+(1-drift)*np.exp(-d/(2.5*a))
        return keep*(1-noise/a)*(1-(1-drift)*a/n)

    def features(t, d, m):
        parts = [m[..., :-1]-m[..., 1:]]
        parts.append((x[t-1]-x[np.maximum(0,t-2)])[...,None])
        for j in lags:
            ix = t-1-(-d)%j
            start = np.maximum(t-j, 0)
            b = (c[0,t]-c[0,start])/(t-start)
            parts.append(np.where(ix >= 0, x[ix], b)[...,None]-b[...,None])
        return np.concatenate(parts, axis=-1)

    end = min(h[-1], max(1, n//3))
    d = np.unique(np.geomspace(1, end, 1+int(np.ceil(np.log2(end)/1.25))).round().astype(int))
    i = np.flatnonzero(ok)
    start = min(i.searchsorted(end+max(4,n//20)), len(i)-250)
    i = i[max(start, i.searchsorted(end)):]
    if len(i) > 384:
        j = np.arange(384)
        i = i[-1-j-((len(i)-384)*(j/383)**2).astype(int)]
    # t is the exclusive end of the history for target index i at lead d.
    t = i+1-d[:,None]
    m = means(t[...,None])
    X = features(t, d[:,None], m)
    base = m[..., -1]+(X[..., :len(a)]*prior(d[:,None])[:,None]).sum(-1)
    e = x[i]-base
    # Two reweighted steps toward absolute loss, penalizing overlapping errors.
    size = np.r_[a, 1, lags]
    pen = 6*(1/len(i)+np.minimum(size,d[:,None])/n)
    diag = np.arange(len(size))
    residual = e
    for cut in (2,.5):
        wt = 1/np.maximum(cut, abs(residual)/(abs(residual).mean(1,keepdims=True)+eps))
        Xt = (X*wt[...,None]).transpose(0,2,1)
        G = Xt@X
        reg = pen*(wt*residual**2).sum(1,keepdims=True)+1e-28
        G[:,diag,diag] += reg+1e-9*G.trace(axis1=1,axis2=2)[:,None]
        delta = np.linalg.solve(G, Xt@e[...,None])[...,0]
        pred = base+(X@delta[...,None])[...,0]
        residual = x[i]-pred
    logd, logh = np.log(d), np.log(h)
    def interp(y):
        return np.array([np.interp(logh, logd, r) for r in y])
    cf = interp(delta.T).T*np.minimum(1,end/h)[:,None]
    tail = means(np.array([n]))
    f = features(np.full(len(h), n), h, np.broadcast_to(tail, (len(h),len(w))))
    level = tail[-1]+(prior(h[:,None])+cf[:,:len(a)])@f[0,:len(a)]
    center = level+(f[:,len(a):]*cf[:,len(a):]).sum(1)
    if n > 200:
        alt = oracle(x, w, h, tail)
        center += unit((n-200)/200)*h/(h+n/4)*smooth(alt-level, p//2)

    # Conditional scale at each historical origin and at the actual origin.
    k = min(n//p, 42)
    phase = np.ones(p)
    if k >= 4 and p > 1:
        z = (x+s[:n]-large[:n])[-k*p:].reshape(k,p)
        v = smooth(abs(z-med(z, 0)).mean(0), p//24, True)
        phase = (4+k*(v+eps)/(v.mean()+eps))/(4+k)
    span = max(16,p)
    v = np.r_[0,0,abs(np.diff(x)).cumsum()]
    j = np.arange(n+1)
    b = np.maximum(1,j-span)
    vol = np.clip(np.sqrt((v-v[b])/np.maximum(j-b,1)/(v[-1]/n+eps)), .5, 2)
    vol = (vol-1)*unit((j-1)/span)
    scale = phase[(i-n)%p]*(1+vol[t]*np.exp(-d[:,None]/span))
    err = raw[i]-s[i]-pred
    bias = med(err, 1)/(1+3*d/n)
    q = quantiles(((err-bias[:,None])/scale).T)
    width = np.sqrt(1+6/len(i)+(1/k if p > 1 else 0)+drift*d/n)
    q = width*(q-q[4])
    sd = phase[(h-1)%p]*(1+vol[-1]*np.exp(-h/span))
    sd *= np.sqrt(1+drift*np.maximum(0, h/end-1))
    out = center+s[-len(h):]+extra+np.interp(logh,logd,bias)+sd*interp(q)

    if p > 1 and k >= 5:
        emp, val, test = empirical(raw-large[:n], ok, p, i, h)
        def loss(e):
            return (abs(e)+(2*Q[:,None,None]-1)*e).mean((0,2))+abs(e[4]).mean(1)
        e = err-bias[:,None]
        L = loss(e[None,:,test]-scale[:,test]*q[:,:,None])
        R = loss((raw[i]-large[i]-val)[:,None,test])
        mix = np.interp(logh, logd, np.clip(.4+2*(L-R)/(L+R+eps), 0, .8))
        out += mix*(emp+large[-len(h):]-out)
    return out


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return deciles 0.1 through 0.9 as rows, future steps as columns."""
    y = np.asarray(y, float)
    ix = np.flatnonzero(np.isfinite(y))
    if not len(ix):
        return np.zeros((9,H))
    lo, hi = y[ix].min(), y[ix].max()
    if hi == lo:
        return np.full((9,H), hi)
    mag = max(abs(lo), abs(hi))
    if len(ix) == 2:
        q = np.quantile(y[ix]/mag, Q)
        return np.repeat(((q+y[ix[-1]]/mag)*.5*mag)[:,None], H, 1)
    # Avoid losing the rest of the record to a single extreme exponent.
    runner = np.partition(abs(y[ix]), -2)[-2]
    if 0 < runner < mag*np.sqrt(eps):
        mag = 4*runner
        y = y.copy()
        y[ix] = np.clip(y[ix],-mag,mag)
        lo, hi = max(-mag,lo), min(mag,hi)
    h = np.arange(1, H+1)+(len(y)-1-ix[-1])
    y = y[ix[0]:ix[-1]+1]/mag
    ok = np.isfinite(y)
    y[~ok] = np.nan
    floor = .5*y[y>0].min() if lo == 0 else 0
    n = len(y)
    ps, p, day = periods(freq, m, n)
    stretch = 0
    if lo >= 0 and len(ix) >= 72:
        l, mid, r = np.quantile(y[ok], [.05,.5,.98])
        if r > 1.5*l:
            stretch = max(mid if mid > 0 else med(y[y>0]), 1e-100)
            y = np.arcsinh(y/stretch)
    raw = y if ok.all() else np.clip(fill(y, p, ok),np.nanmin(y),np.nanmax(y))
    # Phase zero immediately follows the last observation, even with a gap.
    u = np.r_[np.arange(-n,0), h-1]
    s = np.zeros(len(u))
    large = s.copy()
    x = raw.copy()
    for j in ps:
        b = template(x, j)[u%j]
        x -= b[:n]
        s += b
        if j > p:
            large += b
    extra = 0
    if p == day and n >= 14*p and p > 1:
        pat = s[n-7*p:n]
        power = pat.reshape(7,p).var(1).mean()
        if power > eps:
            conf = power/(power+x.var()/min(n//p,28))
            extra = similar(x+s[:n], pat, p, h, conf)
    b = waves(x, u)
    s += b
    if np.ndim(b):
        x -= b[:n]
        large += b
    lags = [j for j in ps if j in (p,7*p,m)]
    out = forecast(x, raw, ok, h, p, lags, s, large, extra)
    if stretch:
        out = stretch*np.sinh(np.clip(out, 0, raw.max()+2))
    if n < 250:
        clean = np.clip(x+s[:n], raw.min(), raw.max())
        if stretch:
            clean = stretch*np.sinh(clean)
        out += .4*unit((250-n)/100)*(holt(clean,p,h,ok)-out[4])
    v = (hi/mag-lo/mag)
    out = np.clip(out, 0 if lo >= 0 else lo/mag-3*v, 0 if hi <= 0 else hi/mag+3*v)
    if floor:
        out[out < floor] = 0
    return np.maximum.accumulate(np.nan_to_num(out*mag), axis=0)
