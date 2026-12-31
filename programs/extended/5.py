"""Direct, multi-horizon univariate quantile forecasts."""
import numpy as np
from functools import lru_cache

_Q = np.arange(1, 10) / 10


def _calendar(m, freq):
    f = str(freq).strip().upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    periods = [int(m)]
    # Calendar lags in units of the original sampling clock.
    if unit in ('S', 'SEC', 'T', 'MIN', 'H', 'HR'):
        dt = step * (1 if unit.startswith('S') else
                     3600 if unit.startswith('H') else 60)
        periods += [s//dt for s in (86400, 604800, 3600, 60) if s % dt == 0]
    else:
        base = {'D': [7, 365], 'B': [5, 260], 'W': [52],
                'M': [12], 'MS': [12], 'ME': [12], 'Q': [4], 'QS': [4]}
        periods += [round(p/step) for p in base.get(unit, [])]
    return periods


def _periods(x, m, freq):
    n = len(x)
    periods = _calendar(m, freq)
    periods = list(dict.fromkeys(p for p in periods if 2 <= p <= 2*n//3))
    # Look for one additional clear local autocorrelation peak after detrending.
    if n >= 64 and len(periods) < 3:
        k = min(32, n//4)
        r = x[k:] - (np.cumsum(x[k:] - x[:-k]) + x[:k].sum())/k
        r -= r.mean()
        z = np.fft.rfft(r, 2 << (len(r)-1).bit_length())
        a = np.fft.irfft(z.real**2 + z.imag**2)[:n//4+1]
        peaks = np.flatnonzero((a[2:-1] > a[1:-2]) & (a[2:-1] >= a[3:])
                               & (a[2:-1] > .5*a[0])) + 2
        if peaks.size:
            p = int(peaks[a[peaks].argmax()])
            if all(p % q for q in periods):
                periods.append(p)
    return periods[:3]


def _pairs(valid, limit):
    # A rectangular batch for the direct fits. Zero-weight cells are padding.
    edges = [1, 2]
    while edges[-1] <= limit:
        edges.append(min(3*edges[-1], limit+1))
    lo = np.array(edges[:-1])[:, None]
    span = np.diff(edges)[:, None]
    at = np.flatnonzero(valid)
    size = len(at)*span
    count = np.minimum(size, 384)
    k = np.arange(count.max())
    rng = np.random.default_rng(0)
    i = ((k+rng.random((len(lo), len(k))))*(size/count)).astype(int)
    end = at[np.minimum(i//span, len(at)-1)]
    h = lo+i%span
    t = end-h
    keep = (k < count) & (t >= 1) & valid[t]
    # Keep every original pair. Use empty cells for extra observed targets
    # when missing origins would leave too few forward evaluations.
    if len(at)>=250:
        first = max(4,len(valid)//10)-1
        good = keep & (t>=first)
        for j in np.flatnonzero(good.sum(1)<250):
            left = np.searchsorted(at,np.maximum(first,at-edges[j+1]+1))
            right = np.searchsorted(at,at-edges[j],side='right')
            ok = right>left
            ok[np.searchsorted(at,end[j,good[j]])] = False
            ids = np.flatnonzero(ok)
            empty = np.flatnonzero(~keep[j])
            take = min(250-good[j].sum(),len(empty),len(ids))
            if take:
                ii = rng.choice(ids,take,replace=False)
                a = empty[:take]
                t[j,a] = at[rng.integers(left[ii],right[ii])]
                h[j,a] = at[ii]-t[j,a]
                keep[j,a] = True
    rows = keep.any(axis=1)
    return np.maximum(t[rows], 1), h[rows], keep[rows]


def _features(x, periods, t, h):
    """All features describe changes relative to the current value."""
    n = x.size
    x = x - x[0]  # preserve small changes on top of a large baseline
    cs = np.concatenate(([0.],x.cumsum()))
    u = t+1
    y = x[t]
    cols = [y-x[t-1]]
    prior = [0.]
    # Differences between successively smoother levels allow both reversion
    # to a local mean and extrapolation of a persistent direction.
    prev = y
    k = 4
    while True:
        w = np.minimum(u, k)
        avg = (cs[u] - cs[u-w])/w
        cols.append(avg-prev)
        prior.append(.5 if k == 4 else .2 if k == 16 else 0.)
        prev = avg
        if k >= min(n, 1024):
            break
        k *= 4
    w = np.minimum(u//2, np.maximum(4, h))
    trend = (cs[u] - 2*cs[u-w] + cs[u-2*w])/w
    cols.append(trend*np.minimum(h/w, 1.))
    prior.append(.25)

    for p in periods:
        # Sum up complete past cycles by phase. No centered filter crosses t.
        a = np.zeros((1+(n+p-1)//p, p))
        a[1:].ravel()[:n] = x
        np.cumsum(a, axis=0, out=a)
        a = a.ravel()
        count = np.clip(u//p, 1, 8)
        back = (-h) % p
        s = t-back
        length = count*p
        phase = (a[s+p] - a[s+p-length])/count
        now = (a[t+p] - a[t+p-length])/count
        last = (cs[u] - cs[u-p])/p
        level = (cs[u] - cs[u-length])/length
        # With two or more cycles this removes a linear within-cycle slope.
        correction = (last-level)*(2*back/p)/np.maximum(count-1, 1)
        relative = phase-now+correction
        adjusted = phase-level+last-y+correction
        full = u >= p
        cols.extend([relative*full, adjusted*full, (x[s]-y-adjusted)*full,
                     (phase-y-adjusted)*full])
        prior.extend([0.]*4)
        # A local offset from the seasonal profile can persist even when the
        # last observation is noisy. Average it between one step and one cycle.
        w = int(np.sqrt(p))
        if w > 1:
            sums = np.concatenate(([0.],a.cumsum()))
            j = u+p
            profile = (sums[j]-sums[j-w]-sums[j-length]
                       + sums[j-length-w])/(count*w)
            offset = (cs[u]-cs[u-w])/w-profile
            cols.append((offset-(y-now))*full)
            prior.append(0.)
    return np.array(cols), np.array(prior)


def _fit(X, delta, prior, weights, nobs, lead, rough):
    # Batched IRLS, with each row of y corresponding to a lead-time band.
    w = weights / weights.sum(axis=1, keepdims=True)
    y = delta - prior @ X
    err = y
    power = ((X*X) @ w[..., None])[..., 0]
    diag = np.arange(len(prior))
    used = np.minimum(nobs, np.count_nonzero(w, axis=1))
    for step in range(3):
        e = np.abs(err)
        cap = 3*(w*e).sum(axis=1, keepdims=True)
        scale = (w*np.minimum(e, cap)).sum(axis=1, keepdims=True)+1e-14
        # Overlapping errors reduce the effective number of observations.
        corr = np.clip((scale[:, 0]/rough)**2, 1., lead)
        effective = np.minimum(used, nobs/corr)
        v = w if step == 0 else w*scale / np.maximum(e, .1*scale)
        A = X*v[:, None, :]
        G = A @ X.swapaxes(1, 2)
        G[:, diag, diag] += (4/effective[:, None])*(scale**2 + .05*power)
        coef = np.linalg.solve(G, A @ y[..., None])
        err = y - (coef.swapaxes(1, 2) @ X)[:, 0]

    return (prior+coef[..., 0], *_bands(err,w,used,effective,len(prior)), used, effective)


def _bands(err,w,used,effective,dim):
    # Sort padding last and use the centers of the observed probability masses.
    order = np.where(w > 0, err, np.inf).argsort(axis=1)
    row = np.arange(len(w))[:,None]
    mass = w[row,order]
    pos = mass.cumsum(axis=1)-.5*mass
    values = err[row,order]
    q = np.array([np.interp(_Q, a[:k], b[:k])
                  for a, b, k in zip(pos, values, np.count_nonzero(w, axis=1))])
    med = q[:, 4]
    bias = med*effective/(effective+4)
    inflate = 1+np.minimum(.25, dim/used + 1/effective)
    spread = (q-med[:, None])*inflate[:, None]
    dev = np.abs(err-med[:, None])*(w > 0)
    count = np.count_nonzero(w, axis=1)[:, None]
    dev = np.minimum(dev, 4*dev.sum(axis=1, keepdims=True)/count)
    avg = dev.sum(axis=1, keepdims=True)/count
    return bias, spread, (dev-avg)/(avg+1e-14)


def _phase(resid, index, periods, target, shrink):
    """Shrink phase effects and subtract chance fit in choosing a period."""
    var = resid @ resid / len(index)
    best, effect = 0., np.zeros(len(target))
    for p in periods:
        if p*min(4, shrink) > len(index):
            continue
        phase = index % p
        count = np.bincount(phase, minlength=p)
        total = np.bincount(phase, resid, minlength=p)
        score = ((total*total-var*count)/(count+shrink)).sum()
        if score > best:
            best = score
            effect = (total/(count+shrink))[target % p]
    return effect


def _zeros(q, x, valid, periods, future):
    # An atom at zero cannot in general be represented by shifting residuals.
    idx = np.flatnonzero(valid)
    zeros = (x[idx] == 0).astype(float)
    base = zeros.mean()
    if base < .25:
        return q
    target = np.r_[idx, len(x)-1+future]
    seasonal = base + _phase(zeros-base, idx, periods, target, 2)
    observed, prob = np.split(seasonal, [len(idx)])
    r = zeros-observed
    pairs = np.diff(idx) == 1
    past = r[:-1][pairs]
    rho = np.clip((past @ r[1:][pairs])/(past @ past + 1.), 0., 1.)
    # Persist the current inactive/active regime only while it is predictable.
    recent = r[-32:].mean()
    prob += recent + (r[-1]-recent)*rho**future
    # If every estimated quantile is positive, preserve evidence of activity.
    prob[q[0] > 0] = 0.
    q[_Q[:, None] <= prob] = 0.
    return q


def _basis(f, u):
    # All calls evaluate consecutive times. Advance the complex phase once per tick.
    a = np.empty((len(f),len(u)),complex)
    a[:] = np.exp(2j*np.pi*f)[:,None]
    a[:,0] = np.exp(2j*np.pi*u[0]*f)
    np.multiply.accumulate(a,axis=1,out=a)
    return np.concatenate((a.real,a.imag))


def _ls(B, y, ridge):
    G = B @ B.T
    G.flat[::len(G)+1] += ridge*np.diag(G) + 1e-12
    return np.linalg.solve(G, B @ y)


def _smooth(x):
    n = len(x)
    w = max(4, n//12)
    i = np.arange(n)
    a, b = np.maximum(0, i-w), np.minimum(n, i+w+1)
    c = np.concatenate(([0.],x.cumsum()))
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
    # Check for concentrated spectral energy on the training prefix only.
    power = abs(np.fft.rfft(d[:m]))**2
    power[:10] = 0.
    # Correct for selecting the largest 8 of about m/2 noise bins.
    floor = .15+(16/m)*np.log(m/16)
    if 2*np.partition(power,-8)[-8:].sum() <= floor*m*(d[:m]@d[:m]):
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


@lru_cache(8)
def _table(n, T, H):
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
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(T-H+1, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T, H):
    n = len(z); s, W, A, Kd, Xd = _table(n, T, H); c = np.r_[0., np.cumsum(z)]
    g = np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]); w = 1/(g+.01*g.max()+1e-12)
    D = A*w[:, None]; nr = np.sqrt((D*D).sum(0))+1e-12; D = D/nr; G = D.T@D; b = D.T@(g*w); e = .03*np.eye(len(G))
    on = (np.linalg.solve(G+e, b) > 0)*1.; q = np.maximum(np.linalg.solve(G*on*on[:, None]+e, b*on), 0)/nr
    Kq = np.einsum('i,ijk->jk',q,Kd)
    Kq += (1e-5*Kq[0,0]+1e-10)*np.eye(len(Kq))
    m = (c[-1]-c[n-W])/W
    B = np.linalg.solve(Kq.T,m[:-1]-m[-1])
    return m[-1]+B@np.einsum('i,ijk->jk',q,Xd)


def ridge(r, H):
    T = len(r); sz = [1]
    while sz[-1]*4 <= T/10: sz.append(sz[-1]*4)
    sz = np.array(sz); first = max(sz[-1]+1, int(T*.267)); lim = max(1, int(T*.467)); e = [1]
    while e[-1]*3 <= lim: e.append(e[-1]*3)
    if lim > 1.4*e[-1]: e.append(lim)
    s = np.concatenate(([0.],r.cumsum())); t = np.arange(first,T+1,max(1,T//240)); base = s[t]/t
    P = np.vstack(((s[t]-s[t-sz[:,None]])/sz[:,None],base))
    X = P[:-1]-P[1:]
    last = -np.diff(np.append((s[T]-s[T-sz])/sz,s[T]/T))
    u = np.array(e)[:,None]
    lo = np.roll(u,1)
    lo[0] = 0
    g = t+u<=T
    y = (s[(t+u).clip(max=T)]-s[(t+lo).clip(max=T)])/(u-lo)-base
    h = (lo+1+u)/2
    pen = (h+1)/T
    F = X*g[:,None]/((r.var()+1e-6)*g.sum(1))[:,None,None]
    M = F@X.T+pen[:,:,None]*np.eye(len(sz))
    rhs = (F@y[...,None])[...,0]+pen*sz/(h+sz)
    c = np.linalg.solve(M,rhs[...,None])[...,0].clip(-.15,1.15)
    K = c@last
    return s[T]/T+np.interp(np.arange(1,H+1),np.append(h,T),np.append(K,K[-1]/2))


def far_level(z, T, H):
    lo, hi = z.min(), z.max()
    return (krig(z,T,H).clip(lo,hi)+ridge(z,T)[-H:].clip(lo,hi))/2


def _med(x,axis=0):
    n = x.shape[axis]
    a,b = (n-1)//2,n//2
    v = x.swapaxes(axis,-1)
    u = np.sort(v) if n<=32 else np.partition(v,(a,b))
    return (u[...,a]+u[...,b])*.5


def _fill(x,p):
    n = len(x)
    if np.isfinite(x).all(): return x
    a = np.full(((n+p-1)//p,p),np.nan)
    a.ravel()[:n] = x
    def med(a):
        x = np.sort(a,1)
        k = np.isfinite(x).sum(1)
        i = np.arange(len(x))
        return np.where(k>0,(x[i,k//2]+x[i,(k-1)//2])/2,0.),k>0
    b,ok = med(a)
    d = med((a-b[:,None]).T)[0]
    b = np.interp(np.arange(len(b)),np.flatnonzero(ok),b[ok])
    return np.where(np.isfinite(a),a,b[:,None]+d).ravel()[:n]


def _box(a,r):
    if not r: return a
    b = np.concatenate((a[...,-r:],a,a[...,:r]),-1).cumsum(-1)
    v = b[...,2*r:].copy()
    v[...,1:] -= b[...,:-2*r-1]
    return v/(2*r+1)


def _clean(x,p):
    k = len(x)//p
    if k < 4: return
    a = x[-k*p:].reshape(k,p)
    d = a-_med(a,1)[:,None]
    d -= _med(d,0)
    s = _med(abs(d),0)*1.483
    b = 4*(_box(s,max(1,p//32))+.1*s.mean())+1e-12
    bad = abs(d)>b
    if bad.mean() > .1: return
    tail = np.flatnonzero(~bad)
    if tail.size: bad.ravel()[tail[-1]+1:] = False
    a -= (d-d.clip(-b,b))*bad


def _template(x,p):
    k = min(len(x)//p,48)
    a = x[-k*p:].reshape(k,p)
    u = a.mean(1)
    a = a-u[:,None]
    slope = np.empty(k)
    slope[1:-1] = (u[2:]-u[:-2])*.5
    slope[0],slope[-1] = u[1]-u[0],u[-1]-u[-2]
    a -= slope[:,None]*((np.arange(p)+.5)/p-.5)
    if k >= 4:
        d = a-_med(a,0)
        s = 3*1.483*_med(abs(d),0)+1e-12
        a -= d-d.clip(-s,s)
    w = np.exp(np.arange(1-k,1)/16)
    w /= w.sum()
    eff = 1/(w@w)
    def shrink(a):
        v = w@a
        e = w@np.einsum('ij,ij->i',a,a)
        f = v@v
        return v*max(0.,1-2*max(0.,e-f)/((eff-1)*f+1e-28))
    b = _box(a,p//12)
    v = shrink(b)+shrink(a-b)
    return v-v.mean()


def _like(x,p,h):
    k = min(len(x)//p,56)
    a = x[-k*p:].reshape(k,p)
    a = a-a.mean(1,keepdims=True)
    l = np.array([*range(1,15),21,28])
    l = l[l<k]
    cost = _box(np.array([abs(a[i:]-a[:-i]).sum(0) for i in l])/(k-l[:,None]),max(1,p//24))
    cost = cost+.25*cost.mean(0)+1e-10
    # Forecast one week of shapes and repeat by day of week.
    i = np.arange(min(h.max(),7*p))
    t = i//p-l[:,None]
    v = a[np.minimum(t,-1),i%p]
    w = cost[:,i%p]**-4*(t<0)
    j = v.argsort(0)
    col = np.arange(len(i))
    w = w[j,col]
    w /= w.sum(0)
    c = w.cumsum(0)
    return (v[j,col]*(c.clip(.25,.75)-(c-w).clip(.25,.75))).sum(0)[(h-1)%(7*p)]*2


def _slow(x,p,drift):
    n = len(x)
    z = np.empty(n+(-n)%p)
    z[:-n] = x[0]
    z[-n:] = x
    b = _med(z.reshape(-1,p),1)
    m = _med(b)
    r = x-b.repeat(p)[-n:]
    s = 1.483*(1+4*drift)
    l = s*1.5*_med(abs(b-m))
    a = s*_med(abs(r))
    return b.clip(m-l,m+l).repeat(p)[-n:]+r.clip(-a,a)


def _state(raw,c,p,periods,h,H,N):
    # Fit at cutoff c. Append new observations only for trailing sums.
    a = raw[:c]
    scale = 1.
    if c<N:
        nz = abs(a[np.isfinite(a)&(a!=0)])
        if nz.size: scale = max(1e-100,_med(nz))
    u = raw/scale
    v = u[:c] if np.isfinite(a).all() else u[:c][np.isfinite(a)]
    k = len(v)//100
    log = len(v)>=100 and v.min()>=0
    if log:
        v = np.partition(v,[k,len(v)-1-k])
        log = v[-1-k]>1.5*v[k]
    z = np.arcsinh(u) if log else u.clip(-1e10,1e10)
    def back(y):
        return np.arcsinh((np.sinh(y.clip(-235,235)) if log else y)*scale)
    x = _fill(z[:c],min(p if p>1 else 9,c)).copy()
    P = [j for j in periods if 3*j<=c]
    if p in P: _clean(x,p)
    r = x.copy()
    idx = np.arange(-c,max(N-c,h.max()))
    s = np.zeros(len(idx))
    long = s.copy()
    for j in P:
        b = _template(r,j)[idx%j]
        r -= b[:c]
        s += b
        if j>p: long += b
    n = min(c,1536)
    tone = _periodic(r[-n:],P[:2]) if P else None
    if tone:
        b = tone(idx+n)
        s += b
        r -= b[:c]
    shape = s[c+h-1]
    if 7*p in P and c>=14*p and p>1:
        shape = (shape+_like(x-b[:c] if tone else x,p,h)+(b[c+h-1] if tone else 0))/2
    l = max(1,min(H,c//5))
    def dist(i):
        return abs(r[i:]-r[:-i]).mean()+1e-12
    drift = np.clip((dist(2*l)/dist(l)-1)/.414,0,1)
    drift = 1-(1-drift)*min(c/100,1)
    noise = min(1.,(dist(1)/dist(min(13,c-1)))**2)
    ext = z[c:]-s[c:len(z)]
    if not np.isfinite(ext).all():
        a = np.r_[r[-1],ext]
        ext = a[np.maximum.accumulate(np.isfinite(a)*np.arange(len(a)))][1:]
    return back,r,ext,shape,long,drift,noise,bool(tone)


def _levels(r,ext,p,drift,noise,t,h,windows,decays):
    c = len(r)
    y = np.concatenate((r,ext))
    a = np.concatenate(([0.],y.cumsum()))
    b = np.concatenate(([0.],np.concatenate((_slow(r,p if p>1 else 9,drift),ext)).cumsum()))
    u = t+1
    # Columns are origin/lead pairs, rows are the nested windows.
    k = windows[windows[:,0]<len(y)]
    w = np.minimum(3*k,u)
    short = (3*k<p).sum()
    avg = np.empty(w.shape)
    for z,i in ((a,slice(0,short)),(b,slice(short,None))):
        if len(w[i]): avg[i] = (z[u]-z[u-w[i]])/w[i]
    X = np.empty((len(k)+2,len(t)))
    X[0] = y[t]-avg[0]
    X[1:-2] = avg[:-1]-avg[1:]
    retain = (drift+(1-drift)*decays[:len(k)]/(1+2*k/c))*(1-noise/k)
    pred = avg[-1]+np.einsum('ij,ij->j',X[:-2],retain[:,h])
    if p==1: return X[:-2],pred
    for col,j in zip(X[-2:],(p,7*p)):
        i = t-(-h)%j
        v = i+1+(-h)%p
        col[:] = np.where(u>=j,y[i.clip(0)]-(a[v.clip(0)]-a[(v-p).clip(0)])/p,0.)
    return X,pred


def _route(raw,p,P,t,h,weights,future):
    n = len(raw)
    end = t+h
    cuts = sorted(set(max(4,int(n*a)) for a in (.1,.55,1)))
    replay = np.zeros(t.shape)
    seen = (t+1>=cuts[0]) & (weights>0)
    hold = n-min(14,n//p//2)*p
    old = np.zeros(n)
    H = len(future)
    windows = 3**np.arange(9)[:,None]
    decays = np.exp(-np.arange(future[-1]+1)/(2.5*windows))
    for c,b in zip(cuts,cuts[1:]+[n+1]):
        j = np.where(seen & (t+1>=c) & (t+1<b))
        if c<n and not len(j[0]): continue
        f = future if c==n else end[j]-c+1
        back,r,ext,shape,long,d,noise,tone = _state(raw[:b-1],c,p,P,f,H,n)
        if c<=hold or c==n:
            extra = long
            if long.any():
                m = r.mean()
                extra = back(m+long)-back(m)
            if c<=hold: old = extra[:n]
        # Estimate a correction to the decay prior using only completed targets.
        # Training is stratified by target time. Skip the unused right padding.
        size = min(t.shape[1],int(t.shape[1]*c/n)+2) if c<n else t.shape[1]
        if (weights[:,size:]*(end[:,size:]<c)).any(): size = t.shape[1]
        u = np.minimum(t[:,:size],c-1)
        T = np.full(H,n-1) if c==n else t[j]
        L = future if c==n else h[j]
        X,pr = _levels(r,ext,p,d,noise,np.concatenate((u.ravel(),T)),np.concatenate((h[:,:size].ravel(),L)),windows,decays)
        A = X[:,:u.size].reshape(len(X),*u.shape).swapaxes(0,1)
        diff = r[end[:,:size].clip(max=c-1)]-pr[:u.size].reshape(u.shape)
        w = weights[:,:size]*(end[:,:size]<c)
        count = (w>0).sum(1,keepdims=True)
        w /= w.sum(1,keepdims=True)+1e-15
        mae = (w*abs(diff)).sum(1,keepdims=True)+1e-12
        lead = (h[:,:size]*w).sum(1,keepdims=True)
        eff = np.minimum(count,c/np.maximum(1,lead))
        G = A*(w/np.maximum(1.,abs(diff)/mae))[:,None]
        M = G@A.swapaxes(1,2)
        i = np.arange(len(X))
        M[:,i,i] += 5*(mae**2+M[:,i,i])/(eff+1)
        coef = np.linalg.solve(M,(G@diff[...,None])).squeeze(-1).clip(-.6,.6)
        if c<n:
            replay[j] = back(pr[u.size:]+shape+(coef[j[0]].T*X[:,u.size:]).sum(0))
    return replay,seen,back,r,shape,pr[t.size:],X[:,t.size:],coef,tone,extra,old


def _vol(x,p):
    k = min(28,len(x)//p)
    if k<4 or p<2: return np.ones(p)
    a = x[-k*p:].reshape(k,p)
    s = _box(abs(a-_med(a,0)).mean(0),max(1,p//32))+1e-12
    return (4+k*s/s.mean())/(4+k)


def _dist(x,p):
    k = min(28,len(x)//p)
    a = x[-k*p:].reshape(k,p)
    i = np.arange(p)
    a = np.concatenate((a[:,i-1],a,a[:,(i+1)%p])).T.copy()
    a.sort()
    a = a.T
    count = np.isfinite(a).sum(0)
    if not count.all(): a[:,count==0] = np.nanmedian(x) if np.isfinite(x).any() else 0.
    t = _Q[:,None]*(count-1).clip(0)
    i = np.arange(p)
    b = t.astype(int)
    return a[b,i]+(t-b)*(a[np.ceil(t).astype(int),i]-a[b,i])


def _empirical(q,x,p,extra,old,end,weights,med,spreads,vol,future,interp):
    n = len(x)
    if p<2 or n<5*p: return q
    cut = n-min(14,n//p//2)*p
    j,k = np.where((weights>0)&(end>=cut))
    t = end[j,k]
    i = max(0,n-28*p)
    test = _dist(x[i:cut]-old[i:cut],p)[:,(t-cut)%p]+old[t]
    def loss(a):
        r = x[t]-a
        v = (_Q@r-np.minimum(r,0).sum(0))*weights[j,k]
        return np.bincount(j,v,minlength=len(end))
    l = loss(med[j,k]+spreads[j].T*vol[j,k])
    v = loss(test)
    share = interp((.4+4*(l-v)/(l+v+1e-12)).clip(0,.8)*np.bincount(j,minlength=len(end)).clip(0,1))
    real = _dist(x-extra[:n],p)[:,(future-1)%p]+extra[n+future-1]
    return q+share*(real-q)


def _holt(x,p,future,valid):
    n = len(x)
    k = n//p
    mul = x.min()>0
    season = np.zeros(p)
    if k>=2 and p>1:
        a = x[-k*p:].reshape(k,p)
        m = a.mean(1,keepdims=True)
        a = a/m-1 if mul else a-m
        v = _med(a,0)
        v -= v.mean()
        season = v*max(0.,1-((a-v)**2).mean()/((k-1)*(v@v/p+1e-28)))
    a = season[np.arange(-n,0)%p]
    y = x/(1+a).clip(.1) if mul else x-a
    alpha,beta,phi = np.indices((5,4,5)).reshape(3,-1)
    alpha = np.array([.08,.2,.4,.7,1.])[alpha]
    beta = np.array([0.,.03,.15,.5])[beta]
    phi = np.array([.8,.92,.97,.99,1.])[phi]
    def damp(h):
        a = phi[:,None]
        return np.where(a==1,h,a*(1-a**h)/np.maximum(1-a,1e-12))
    g = damp(np.arange(1,min(len(future),n)+1))
    level,trend,loss = np.full(100,y[0]),np.zeros(100),0.
    evaluate = np.zeros(n,bool)
    evaluate[np.linspace(1,n-1,min(48,n-1),dtype=int)] = True
    for i in range(1,n):
        if evaluate[i]:
            j = min(len(future),n-i)
            obs = valid[i:i+j]
            err = y[i:i+j]-level[:,None]-trend[:,None]*g[:,:j]
            loss += abs(err)@obs/max(1,obs.sum())
        prev = level
        level = prev+phi*trend
        level += alpha*(y[i]-level)
        trend = beta*(level-prev)+(1-beta)*phi*trend
    w = ((loss.min()+1e-15)/(loss+1e-15))**8
    a = season[(future-1)%p]
    u = (w/w.sum())@(level[:,None]+trend[:,None]*damp(future))
    return u*(1+a) if mul else u+a

def _forecast(x, valid, H, gap, m, freq, raw, p, P):
    n = x.size
    future = gap + np.arange(1, H+1)
    limit = min(H+gap, max(1, n//5))
    origins, leads, keep = _pairs(valid, limit)
    if not len(origins):
        return np.quantile(x[valid], _Q)[:, None] + np.zeros(H)
    periods = _periods(x, m, freq)
    t = np.concatenate([origins.ravel(), np.full(H, n-1)])
    h = np.concatenate([leads.ravel(), future])
    X, prior = _features(x, periods, t, h)
    rough = np.abs(np.diff(x)).mean()+1e-14
    nobs = valid.sum()
    anchors = (leads*keep).sum(axis=1)/keep.sum(axis=1)
    end = origins+leads
    weights = np.exp((end-n+1)*4/n)*keep
    train = X[:, :-H].reshape(len(X), *origins.shape).swapaxes(0, 1)
    betas, biases, spreads, deviations, used, effective = _fit(
        train, x[end]-x[origins], prior, weights, nobs, anchors, rough)

    # Interpolate parameters, never average forecasts of different phases.
    a = np.log(anchors)
    b = np.log(future)
    idx = np.interp(b, a, np.arange(len(a)))
    left = idx.astype(int)
    right = np.minimum(left+1, len(a)-1)
    frac = idx-left

    def interp(values):
        v = np.asarray(values).T
        return v[..., left]*(1-frac) + v[..., right]*frac

    center = x[-1] + (interp(betas)*X[:, -H:]).sum(axis=0) + interp(biases)
    base = x[origins]+(betas[:,:,None]*train).sum(1)+biases[:,None]
    rep,seen,back,r,shape,pr,F,coef,tone,extra,old = _route(
        raw,p,P,origins,leads,weights,future)
    struct = back(pr+shape+(interp(coef)*F).sum(0))
    w = weights*seen
    y = np.where(keep,raw[end],0.)
    v = np.sinh(base.clip(-235,235))
    u = np.sinh(rep.clip(-235,235))
    err = (abs(y-v)*w).sum(1)
    ratio = ((abs(y-u)*w).sum(1)+1e-12)/(err+1e-12)
    eff = np.minimum(w.sum(1)**2/((w*w).sum(1)+1e-15),nobs/anchors).clip(1)
    mix = .5*((1.15+2/np.sqrt(eff)-ratio)/.4).clip(0,1)
    mix += (.8-ratio).clip(0,.3)
    if tone: mix[:] = .9
    center = np.arcsinh((1-interp(mix))*np.sinh(center.clip(-235,235))+
                        interp(mix)*np.sinh(struct.clip(-235,235)))
    med = np.where(seen,np.arcsinh((1-mix[:,None])*v+mix[:,None]*u),base)
    residual = x[end]-med
    vote = np.where(w.any(1,keepdims=True),w,weights)
    keep = vote>0
    used = np.minimum(used,keep.sum(1))
    args = vote/vote.sum(1,keepdims=True),used,np.minimum(effective,used),len(prior)
    initial,dev = _bands(residual,*args)[1:]
    if n>200:
        scale = r.std()+1e-12
        level = far_level((r-r.mean())/scale,int(future[-1]),H)*scale+r.mean()
        move = back(shape+level)-center-interp(initial).mean(0)
        k = min(H,p)
        sm = np.convolve(np.pad(move,(k//2,k-1-k//2),'reflect'),np.ones(k)/k,'valid')
        center += sm*future/(future+n/4)*min(1.,(n-200)/200)
    vol = _vol(x,p)
    hist = vol[(end-n)%p]
    spreads,deviations = initial,dev
    if p>1 and n>=4*p:
        _,spreads,deviations = _bands(residual/hist,*args)
    width = interp(spreads)*vol[(future-1)%p]
    replay_end = end
    # Extrapolate the spread at most diffusively beyond observed lead times.
    power = .25
    if len(a) >= 2:
        d = np.ptp(spreads, axis=1)
        power = np.clip(np.log((d[-1]+1e-14)/(d[-2]+1e-14))/(a[-1]-a[-2]), 0, .5)
    width *= np.maximum(1, future/anchors[-1])**power
    if nobs >= 64:
        # Repeated targets at different leads share one vote for scale.
        end = end[keep]
        count = np.bincount(end, minlength=n)
        idx = np.flatnonzero(count)
        dev = np.bincount(end, deviations[keep])[idx]/count[idx]
        dev -= dev.mean()
        effect = _phase(dev, idx, periods, n-1+future, 12)
        recent = dev[-32:].mean()
        width *= np.clip(1+effect+recent*32/(32+future), .25, 2.)
    q = center+width
    if x.min() == 0:
        q = _zeros(q, x, valid, periods, future)
    q = _empirical(q,np.arcsinh(raw),p,extra,old,replay_end,vote,med,
                   spreads,hist,future,interp)
    if n<250:
        value = np.sinh(x)
        s = max(1.,abs(value).max())
        h = _holt(value/s,p,future,valid)*s
        q += min(.4,(250-n)/250)*(np.arcsinh(h)-q[4])
    return q


def predict(y, H, m, freq):
    """Return deciles 0.1 through 0.9, in rows, for the next H periods."""
    y = np.asarray(y, dtype=float).reshape(-1)[-8192:]
    ok = np.isfinite(y)
    at = np.flatnonzero(ok)
    if not len(at):
        return np.zeros((9, H))
    data = y[at]
    low, high = data.min(), data.max()
    if low == high:
        return np.full((9, H), low)
    # Use an order statistic (no averaging of huge values).
    nz = np.abs(data[data != 0])
    scale = np.partition(nz, len(nz)//2)[len(nz)//2]
    with np.errstate(over='ignore', under='ignore'):
        gap = len(y)-1-at[-1]
        valid = ok[at[0]:at[-1]+1]
        raw = np.full(len(valid),np.nan)
        raw[valid] = np.clip(data/scale,-1e100,1e100)
        z = np.arcsinh(raw[valid])
        P = list(dict.fromkeys(i for i in _calendar(m,freq) if 1<i<=len(valid)))
        p = next((i for i in P if i*7 in P),P[0] if P else 1)
        if len(z)==len(raw):
            x = z
        else:
            x = _fill(np.arcsinh(raw),p if p>1 else min(9,len(raw))).clip(z.min(),z.max())
        if len(data) < 5:
            q = (np.quantile(z, _Q)[:, None]+x[-1])/2 + np.zeros(H)
        else:
            # A gross isolated spike should not determine all following levels.
            k = max(1, len(z)//100)
            core = np.partition(z, [k, len(z)-1-k])
            bottom, top = core[k], core[-1-k]
            pad = max(.7, 2*(top-bottom))
            x = np.clip(x, bottom-pad, top+pad)
            q = _forecast(x, valid, H, gap, m, freq, raw,p,sorted(P[:3]))
        margin = min(.7, .5*np.ptp(x))
        q = np.clip(q, x.min()-margin, x.max()+margin)
        out = np.sinh(q)*scale
        bound = np.finfo(float).max
        out = np.clip(out, 0. if low >= 0 else -bound, 0. if high <= 0 else bound)
        if np.all(data == np.rint(data)):
            out = np.rint(out)
    return np.maximum.accumulate(out, axis=0)
