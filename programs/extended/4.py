import numpy as np
from functools import lru_cache


def _periods(x, m, freq, search=True):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    periods = []

    def add(p):
        if 2 <= p <= n // 2 and p not in periods:
            periods.append(p)

    add(int(m))
    if unit in ('S', 'T', 'MIN', 'H', 'D', 'B'):
        seconds = dict(S=1, T=60, MIN=60, H=3600, D=86400, B=86400)[unit] * step
        for days in (1, 5 if unit == 'B' else 7):
            if days * 86400 % seconds == 0:
                add(days * 86400 // seconds)
        if seconds >= 86400:
            add(round((260 if unit == 'B' else 365.25) * 86400 / seconds))
    elif unit[:1] in ('W', 'M', 'Q'):
        add(round(dict(W=52, M=12, Q=4)[unit[0]] / step))

    # A strong repeat in increments can reveal a clock absent from the metadata.
    if search and n >= 64 and len(periods) < 3:
        d = np.diff(x)
        size = 1 << (2*n - 1).bit_length()
        c = np.fft.irfft(abs(np.fft.rfft(d - d.mean(), size))**2, size)[:n//4]
        if c[0] > 0:
            c /= c[0]
            peaks = (c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])
            c[1:-1] *= peaks
            c[:2] = c[-1] = 0
            for p in periods:
                c[p::p] = 0
            j = c.argmax()
            if c[j] > max(.3, 4/np.sqrt(n)) and all(p % j for p in periods):
                add(int(j))
    return periods[:3]


def _paths(x, periods, t, h, sparse):
    # t is the first unseen index. Every column uses only x[:t].
    n = len(x)
    cs = np.r_[0., x.cumsum()]
    end = cs[t]

    def mean(w):
        k = np.minimum(w, t)
        return (end - cs[t-k]) / k

    paths, prior = [], []
    positive = x.min() >= 0

    def put(a, weight=1.):
        paths.append(a)
        prior.append(weight)

    put(x[t-1], 2.)
    if sparse:
        put(np.zeros_like(end))
    for w in (1, 4, 16, 64, 256):
        if w > n//3:
            break
        a = mean(w) if w > 1 else paths[0]
        if w > 1:
            put(a)
        # Difference between adjacent block means estimates w times the slope.
        b = mean(2*w)
        put(a + (a-b)*(1 - 1/w + 2*h/(w+h/3)), .5)
    put(end/t)

    for p in periods:
        r = t-p + (h-1) % p
        put(x[r])
        # Prefix sums along each phase of the cycle.
        buf = np.zeros(n + (-n % p))
        buf[:n] = x
        sums = buf.reshape(-1, p).cumsum(axis=0).ravel()

        def phases(i, k):
            j = i-k*p
            return (sums[i] - np.where(j < 0, 0., sums[j])) / k

        level = mean(p)
        k = np.minimum(4, t//p)
        s = phases(r, k)
        put(s)
        base = mean(k*p)
        adjusted = s + (level - base)
        put(adjusted)
        cycles = (h+p-1)//p
        put(adjusted + 2*(level-mean(2*p))*cycles/(1+(cycles-1)/3), .5)
        # Carry the latest deviation from the typical cycle into the forecast.
        prev = np.minimum(4, (t-1)//p)
        put(x[t-1] + phases(r, prev) - phases(t-1-p, prev), .5)
        if n > 5*p:
            k = np.minimum(24, t//p)
            s = phases(r, k)
            put(s)
            base = mean(k*p)
            put(s + (level - base))
        if positive:
            put(s * (level/(base+1e-12)).clip(0, 3))
    return np.array(paths).T, np.array(prior)


def _fit(e, prior, recency, strength):
    # Minimize absolute errors of an affine blend. Diagonal shrinkage
    # discourages cancellations between almost identical paths.
    # One independent system per band, with e shaped (band, sample, path).
    risk = (recency[:, None, :] @ abs(e))[:, 0]
    # Spend the solve budget on paths with low absolute error.
    b = np.arange(len(e))[:, None]
    keep = (risk / prior**.125).argsort(axis=1)[:, :14]
    et = e.transpose(0, 2, 1)[b, keep]
    e = et.transpose(0, 2, 1)
    risk, prior = risk[b, keep], prior[keep]
    w = prior / (risk + 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    j = np.arange(w.shape[1])
    ones = np.ones((*risk.shape, 1))
    for _ in range(4):
        err = abs((e @ w[:, :, None])[:, :, 0])
        scale = (recency * err).sum(axis=1, keepdims=True) + 1e-12
        v = recency * scale / (err + .08*scale)
        cov = (et * v[:, None]) @ e
        cov[:, j, j] += strength[:, None] * (cov[:, j, j]+risk**2)/(2*prior) + 1e-20
        w = np.linalg.solve(cov, ones)[:, :, 0]
        w /= w.sum(axis=1, keepdims=True)
    return keep, w, -(e @ w[:, :, None])[:, :, 0]


_Q = np.arange(1, 10) / 10


def _quantiles(a, mass):
    # All conditional distributions within a band share one sorting pass.
    order = a.argsort(axis=-1)
    cum = np.take_along_axis(mass, order, axis=-1).cumsum(axis=-1)
    idx = (cum[..., None, :] < cum[..., None, -1:] * _Q[:, None]).sum(axis=-1)
    return np.take_along_axis(np.take_along_axis(a, order, axis=-1), idx, axis=-1)


def _calibrate(x, t, fit, err, mass, future, effective):
    # Regress relative absolute error on relative local roughness and
    # (for one-sided series) the predicted level. Limit extrapolation.
    n = len(x)
    cs = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    width = min(48, n//4)

    def rough(i):
        return (cs[i] - cs[i-width])/width

    same_sign = x.min() >= 0 or x.max() <= 0
    a = np.stack((rough(t), abs(fit)*same_sign), axis=2)
    avg = (mass[:, :, None]*a).sum(axis=1, keepdims=True) + 1e-12
    z = (a/avg - 1).clip(-1, 3)
    target = (abs(err)/((mass*abs(err)).sum(axis=1, keepdims=True)+1e-12) - 1).clip(-1, 3)
    mat = (mass[:, :, None]*z).transpose(0, 2, 1)
    ridge = (.04 + 1/effective)[:, None, None] * np.eye(2)
    beta = np.linalg.solve(mat @ z + ridge, mat @ target[:, :, None]).clip(0, 1)
    scale = (1 + (z @ beta)[:, :, 0]).clip(.3, 3)
    q = _quantiles((err/scale)[:, None], mass[:, None])[:, 0]
    # Reduce estimated bias and compensate for in-sample narrowing in small bands.
    small = 1/np.sqrt(effective+1)
    q = q + small[:, None]*(.6*q - 1.6*q[:, 4:5])
    znew = np.stack((np.full_like(future, rough(n)), abs(future)*same_sign), axis=2)
    s = (1 + (((znew/avg - 1).clip(-1, 3)) @ beta)[:, :, 0]).clip(.3, 3)
    return q, s, scale


def _intermittent(y, fit, mass, f):
    # Conditional raw-value quantiles preserve the atom at zero. Use a
    # small grid in MAE units, reverting to residuals for rare regimes.
    unit = (mass*abs(y-fit)).sum(axis=1, keepdims=True) + 1e-12
    grid = np.array([0., .5, 1., 2., 4., 8.])
    d = (fit[:, None, :]/unit[:, None] - grid[:, None]) / (.5 + grid[:, None]/4)
    kernel = mass[:, None, :] / (1+d*d)**2
    trust = (8*kernel.sum(axis=2)).clip(0, 1)
    trust[:, -1] = 0
    raw = _quantiles(y[:, None, :], kernel)
    u = (f/unit).clip(0, grid[-1])
    j = np.searchsorted(grid, u).clip(1) - 1
    a = (u-grid[j])/(grid[j+1]-grid[j])

    def adjust(k, pred):
        col = np.arange(len(k))
        l = j[k, col]
        r = a[k, col, None]
        w0 = (1-r)*trust[k, l, None]
        w1 = r*trust[k, l+1, None]
        return (1-w0-w1).clip(0)*pred + w0*raw[k, l] + w1*raw[k, l+1]

    return adjust


# From parts/tones.py. Validate cumulative groups of jointly refined waves.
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


@lru_cache(8)
def _window(n):
    return np.arange(n)-n/2,np.hanning(n)


def _tones(d, share, limit=8):
    # A few pure tones with real-valued frequencies (cycles per step).
    n = len(d)
    u,win = _window(n)
    N = 1 << (4*n-1).bit_length()
    lo = -(-10*N//n)
    f, r, B = np.zeros(0), d, np.zeros((0, n))
    total = old = d @ d
    for _ in range(limit):
        a = abs(np.fft.rfft(r*win, N))**2
        a[:lo] = 0
        j = int(a[:-1].argmax())
        if j <= lo:
            break
        # Even eight peaks of this height would explain little energy.
        if not len(f) and limit==8 and 8*8*a[j]<.15*n*total:
            return None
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
    def waves(i,parts=False):
        b=_basis(f,i-n/2)
        if parts:
            return c[:k,None]*b[:k]+c[k:,None]*b[k:]
        return c@b
    return waves


def _periodic(x, P):
    # Accept tones only if a fit on the first two thirds predicts the last
    # third clearly better than folding at whole-number periods.
    n = len(x)
    m = 2*n//3
    if n < 100:
        return None
    d = x - _smooth(x)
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
    r=d[m:]-z(i,True).cumsum(0)
    r-=r.mean(1)[:,None]
    err=abs(r).mean(1)
    k=err.argmin()
    if err[k]<.9*best and r[k]@r[k]<.85*d[m:].var()*len(i):
        return _tones(d,.01,k+1)


# From parts/far.py. Batch the ridge solves and skip unrequested lags.
@lru_cache(8)
def _table(n, T, first):
    s = [1]
    while s[-1]*2 <= n//5: s.append(s[-1]*2)
    if n//3 > 1.4*s[-1]: s.append(n//3)
    W = [1]
    while W[-1]*3 <= max(1, n*2//5): W.append(W[-1]*3)
    s = np.array(s); W = np.array(W+([n] if W[-1] < n else [])); L = np.arange(n+T+2.)
    tau = [t for t in (2., 8., 32., 128., 512., 2048.) if t <= max(2, n/5)]
    a=L/np.array(tau)[:,None]
    b=np.exp(-a)
    C=np.vstack((L==0,b,(1+a)*b,-.5*L))
    P = np.c_[np.zeros(len(C)), np.cumsum(C, 1)]; v = np.c_[np.zeros(len(C)), np.cumsum(2*P[:, 1:]-C[:, :1], 1)]
    A = ((4*v[:, s]-v[:, 2*s])/(2*s*s)).T; I, J = W[:, None], W[None]
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(first, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T, first):
    n = len(z); s, W, A, Kd, Xd = _table(n, T, first); c = np.r_[0., np.cumsum(z)]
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
    w=np.append(sz,T)
    last=-np.diff((s[T]-s[T-w])/w)
    w=np.minimum(w[:,None],t)
    X=-np.diff((s[t]-s[t-w])/w,axis=0)
    u=np.array(e)[:,None]
    lo=np.roll(u,1,0)
    lo[0]=0
    good=t+u<=T
    y=((s[(t+u).clip(max=T)]-s[(t+lo).clip(max=T)])/(u-lo)-base)*good
    h=(lo+1+u)/2
    pen=(h+1)/T*good.sum(1)[:,None]*(r.var()+1e-6)
    G=(X*good[:,None])@X.T+pen[:,:,None]*np.eye(len(sz))
    b=y@X.T+pen*sz/(h+sz)
    K=np.linalg.solve(G,b[:,:,None])[...,0].clip(-.15,1.15)@last
    return s[T]/T+np.interp(np.arange(1,H+1),np.append(h,T),np.append(K,K[-1]/2))


def far_level(z, H, first=1):
    lo, hi = z.min(), z.max()
    return (krig(z,H,first).clip(lo,hi)+ridge(z,H)[first-1:].clip(lo,hi))/2


def _med(a):
    k=a.shape[-1]//2
    if a.shape[-1]%2:
        return np.partition(a,k)[...,k]
    b=np.partition(a,(k-1,k))
    return (b[...,k-1]+b[...,k])*.5


def _blur(a, w):
    if w==1:
        return (np.roll(a,1,-1)+2*a+np.roll(a,-1,-1))/4
    b=np.concatenate((a[...,-w-1:],a,a[...,:w]),-1).cumsum(-1)
    return (b[...,2*w+1:]-b[...,:-2*w-1])/(2*w+1)


def _template(z,p):
    # The wider cap updates the level history, the tighter one only the shape.
    k=min(48,len(z)//p)
    a=z[-k*p:].reshape(k,p)
    if k>=4:
        b=a-_med(a)[:,None]
        b-=_med(b.T)
        s=_blur(_med(abs(b.T)),max(1,p//24))*1.48+1e-12
        bad=abs(b)>4*s
        if bad.sum()<=.1*bad.size:
            last=bad.size-np.argmax(~bad.ravel()[::-1])
            d=b-b.clip(-4*s,4*s)
            d.ravel()[last:]=0
            a-=d
            e=b-d-(b-d).clip(-3*s,3*s)
            e.ravel()[last:]=0
            a=a-e
    l=a.mean(1)
    # Estimate drift between cycles so a repeatable ramp survives.
    slope=np.empty_like(l)
    slope[1:-1]=(l[2:]-l[:-2])/2
    slope[0],slope[-1]=l[1]-l[0],l[-1]-l[-2]
    b=a-l[:,None]-slope[:,None]*((np.arange(p)+.5)/p-.5)
    v=np.exp(np.arange(-k,0)/12.)
    v/=v.sum()
    e=v@v
    def shrink(c):
        u=v@c
        power=u@u
        noise=e/(1-e)*(v@np.einsum('ij,ij->i',c,c)-power)
        return u*max(0,1-2*noise/(power+1e-24))
    if p<6:
        return shrink(b)
    c=_blur(b,max(1,p//16))
    return shrink(c)+shrink(b-c)


def _like(x,p,t,j,stop):
    # Use only complete days, keeping the evaluation week out of costs.
    n=len(x)
    k=min(56,stop//p)
    a=x[n%p:].reshape(-1,p)
    a=a-a.mean(1)[:,None]
    b=a[(stop-n%p)//p-k:(stop-n%p)//p]
    l=np.array([*range(1,15),21,28])
    l=l[l<k]
    cost=_blur(np.array([abs(b[d:]-b[:-d]).sum(0) for d in l])/(k-l[:,None]),max(1,p//24))
    w=1/(cost+.25*cost.mean(0)+1e-10)**4
    ph=(j-n)%p
    r=j[:,None]-p*l
    w=w.T[ph]*((r>=n%p)&(r-ph[:,None]+p<=t[:,None]))
    v=a.ravel()[(r-n)%a.size]
    o=v.argsort(1)
    c=np.take_along_axis(w,o,1).cumsum(1)
    s=.25*c[:,-1:]
    u=c.clip(s,3*s)
    u[:,1:]-=u[:,:-1]
    u[:,0]-=s[:,0]
    return (u*np.take_along_axis(v,o,1)).sum(1)/(2*s[:,0]+1e-30),s[:,0]>0


def _robust(r,p,c,drift):
    n=len(r)
    a=r[n%p:].reshape(-1,p)
    b=_med(a)[:,None] if p>1 else a
    d=a-b
    k=len(a)-(n-c+p-1)//p
    if not k:
        return r
    def cap(v,f):
        u=v[:k].ravel()
        m=_med(u)
        s=(1+4*drift)*f*1.48*_med(abs(u-m))
        return v.clip(m-s,m+s)
    return np.concatenate((r[:n%p],(cap(b,1.5)+cap(d,1)).ravel()))


def _transform(a):
    if len(a)>=100 and a.min()>=0:
        ix=np.array([len(a)//20,len(a)//2,len(a)-1-len(a)//20])
        l,m,u=np.partition(a,ix)[ix]
        if u>1.5*l:
            return max(m,u/10,1e-10)


def _inv(x,s):
    return np.sinh(x.clip(0,np.arcsinh(4/s)))*s if s else x


def _fill(v,obs,n,p):
    # Estimate phase offsets from complete past cycles only.
    seen=np.zeros(n,bool)
    seen[obs]=True
    last=np.searchsorted(obs,np.arange(n),'right')-1
    x=v[last]
    if p>1 and n>=2*p:
        i=np.flatnonzero(~seen)
        i=i[i>=p]
        r=obs[last[i]]
        days=i[:,None]//p-np.arange(1,1+min(12,n//p))
        a=x[:n//p*p].reshape(-1,p)
        b=(a-_med(a)[:,None]).ravel()
        def offset(phase):
            j=days*p+(phase%p)[:,None]
            good=(j>=0)&seen[j]
            y=np.sort(np.where(good,b[j],np.inf),1)
            k=good.sum(1)
            return np.where(k,y[np.arange(len(i)),k//2],0)
        x[i]=(x[r]+offset(i)-offset(r)).clip(np.minimum.accumulate(v)[last[i]],
                                             np.maximum.accumulate(v)[last[i]])
    return x


def _state(v,obs,c,P,p,t,j,h,W,filled=None):
    # c is the first unseen point for estimating all shared statistics.
    # t and j are the origins and targets, which can vary within a batch.
    n=obs[-1]+1
    s=_transform(v[:np.searchsorted(obs,c)])
    a=np.arcsinh(v/s) if s else v.copy()
    if len(v)<n:
        a=_fill(a,obs,n,p) if s or filled is None else filled.copy()
    val=a[j.clip(max=n-1)]
    i=np.arange(max(n,j.max()+1))
    z=np.zeros(len(i))
    long=z.copy()
    use=[d for d in P if c>=3*d]
    for d in use:
        b=a[:c]-z[:c]
        u=_template(b,d)[(i-c)%d]
        a[:c]=b+z[:c]
        z+=u
        if d>p:
            long+=u
    r=a-z[:n]
    shape=z[j]
    if 7*p in P and c>=14*p and z.any():
        stop=c-(c-n)%(7*p)
        v,ok=_like(a,p,t,j,stop)
        level=z[n-7*p:n].reshape(7,p).mean(1)
        shape+=.5*ok*(v+level[((j-n)//p)%7]-shape)
    start=max(0,c-1536)
    tones=[d for d in use[:2] if 3*d<=c-start]
    g=_periodic(r[start:c],tones) if tones else None
    if g:
        tone=g(i-start)
        z+=tone
        shape+=tone[j]
        r=a-z[:n]

    def delta(l):
        return abs(r[l:c]-r[:c-l]).mean()+1e-12
    l=max(1,min(h[-1],c//5))
    drift=np.clip((delta(2*l)/delta(l)-1)/.414,0,1) if c>=5 else 1
    drift=1-(1-drift)*min(1,c/100)
    noise=min(1,delta(1)/delta(min(14,c//2)))**2
    A=np.concatenate(([0.],r.cumsum()))
    B=np.concatenate(([0.],_robust(r,p,c,drift).cumsum()))
    # Replace the partial last block with raw data at each origin.
    end=t[:1] if c==n else t
    b=(end-(end-n)%p).clip(0)
    w=np.minimum(end[:,None],np.append(W,n))
    u=end[:,None]-w
    M=np.where(w<=p,A[end,None]-A[u],(B[b]+A[end]-A[b])[:,None]-B[u])/w
    X=-np.diff(M,axis=1)
    prior=(drift+(1-drift)*np.exp(-(j-t+1)[:,None]/(2.5*W)))*(1-noise/np.sqrt(W))
    prior*=1-(1-drift)*W/(W+end[:,None]/3)
    Y=M[:,-1]+shape+(prior*X).sum(1)
    C=np.concatenate(([0.],a.cumsum()))
    add=[]
    for d in (p,7*p):
        b=np.minimum(t,d)
        add.append((a[t-b+(j-t)%b]-(C[t]-C[t-b])/b)*(t>=d)*(d in P))
    X=np.column_stack([np.broadcast_to(X,prior.shape),*add])
    unit=max(r[:c].std(),.05*a[:c].std(),1e-10)
    return X/unit,(val-Y)/unit,Y,s,unit,g,r,z,long


def _route(x,P,p,t,j,h,mass,effective,raw,scale,obs):
    n=len(x)
    W=3**np.arange(int(np.ceil(np.log(n)/np.log(3))))
    c=t.min()
    # Use the first training prefix for the replay scale and templates.
    v=abs(raw[:np.searchsorted(obs,c)])
    k=int(.98*(len(v)-1))
    cap=8*np.partition(v,k)[k]
    unit=min(v.max(),cap or np.inf) or 1.
    limit=min(8,cap/unit) if cap else 8
    a=(raw/unit).clip(-limit,limit)
    V,e,y,s0,u,_,_,_,L0=_state(a,obs,c,P,p,t.ravel(),j.ravel(),h,W)
    X=V.clip(-6,6).reshape(*t.shape,-1)
    E=e.clip(-6,6).reshape(*t.shape,1)
    # Fit all bands and chronological training folds together.
    edges=c+(n-c)*np.arange(1,5)//4
    A=X.transpose(0,2,1)*(mass*(j<edges[:,None,None]))[:,:,None]
    G=A@X+.5*np.eye(X.shape[-1])/effective[:,None,None]
    coef=np.linalg.solve(G,A@E)[...,0].clip(-1,1)
    preds=y.reshape(t.shape)
    a=np.searchsorted(edges,t,'right')
    reg=(coef.transpose(1,0,2)@X.transpose(0,2,1)).transpose(0,2,1)
    preds+=u*np.take_along_axis(reg,a[:,:,None]-1,-1)[:,:,0]*(a>0)
    pred=(_inv(preds,s0)*unit/scale).clip(-4,4)
    if s0:
        s0=np.clip(s0*unit/scale,1e-10,4)
    else:
        L0=(L0*unit/scale).clip(-4,4)
    V,e,y,s,u,g,r,z,L=_state(x[obs],obs,n,P,p,np.full_like(h,n),n+h-1,h,W,x)
    future=_inv(y+u*(coef[-1]@V.T),s)
    return pred,future,g,r,z,L,s,L0,s0


def _phase(a,p):
    k=min(28,len(a)//p)
    if k<4:
        return np.ones(p)
    b=a[-k*p:].reshape(k,p)
    s=_blur(abs(b-_med(b.T)).mean(0),max(1,p//24))+1e-10
    return (4+k*s/s.mean())/(4+k)


def _empirical(x,known,p,L,s,L0,s0,j,h,fit,q,width,ph,mass):
    # Fold real observations and their two neighbours, ignoring gaps.
    n=len(x)
    k=min(28,n//p)
    near=(np.arange(p)[:,None]+[-1,0,1])%p
    def table(c,l,L,s):
        a=x[c-l*p:c]
        b=((np.arcsinh(a/s) if s else a)-L[c-l*p:c]).reshape(l,p)
        f=known[c-l*p:c].reshape(l,p)
        b[~f]=np.inf
        a=np.sort(b.T[near].reshape(p,-1))
        counts=f.sum(0)[near].sum(1)
        a[counts==0]=0
        idx=(counts[:,None]*np.arange(1,10)+9)//10-1
        return a[np.arange(p)[:,None],idx],counts>0
    def loss(e):
        return (( _Q-(e<0))*e).mean(-1)
    c=n-k//2*p
    old,ok=table(c,k-k//2,L0,s0)
    b,t=np.where((j>=c)&ok[(j-n)%p])
    i=j[b,t]
    score=loss(x[i,None]-_inv(old[(i-n)%p]+L0[i,None],s0))
    mid=q[b,4:5]
    base=loss(x[i,None]-fit[b,t,None]-width[b,t,None]*(mid+ph[b,t,None]*(q[b]-mid)))
    v=np.bincount(b,mass[b,t]*score,minlength=len(j))
    w=np.bincount(b,mass[b,t]*base,minlength=len(j))
    weight=(.4+2*(w-v)/(w+1e-12)).clip(0,.8)
    weight*=np.bincount(b,minlength=len(j))>0
    now,ok=table(n,k,L,s)
    j=(h-1)%p
    return _inv(now[j]+L[n+h-1,None],s),weight,ok[j,None]


def _holt(x,p,h):
    n=len(x)
    k=n//p
    i=np.arange(n+h[-1])
    ratio=x.min()>0
    a=x
    season=np.zeros(len(i))
    if p>1 and k>=2:
        b=x[-k*p:].reshape(k,p)
        d=b.mean(1)[:,None]
        z=b/d-1 if ratio else b-d
        v=np.median(z,0)
        v-=v.mean()
        season=v[(i-n)%p]*max(0,1-((z-v)**2).mean()/((v*v).mean()+1e-15)/k)
        if ratio:
            season=season.clip(-.9,9)
            a=x/(1+season[:n])
        else:
            a=x-season[:n]
    alpha,beta,phi=np.array(np.meshgrid([.1,.25,.5,.75,1],[0,.04,.15,.4],[.8,.9,.96,.99,1])).reshape(3,-1)
    F=np.empty((n,len(phi)))
    B=F.copy()
    F[0]=a[0]
    B[0]=0
    for t in range(1,n):
        v=B[t-1]*phi
        e=a[t]-F[t-1]-v
        F[t]=F[t-1]+v+alpha*e
        B[t]=v+alpha*beta*e
    damp=np.cumsum(phi**np.arange(1,h[-1]+1)[:,None],0)
    t,j=np.triu_indices(n,1)
    ix=j-t<=h[-1]
    t,j=t[ix],j[ix]
    stride=max(1,len(t)//2048)
    t,j=t[::stride],j[::stride]
    err=abs(F[t]+B[t]*damp[j-t-1]-a[j,None]).mean(0)+1e-12
    w=(err.min()/err)**8
    y=(F[-1]+B[-1]*damp[h-1])@(w/w.sum())
    v=season[n+h-1]
    return y*(1+v) if ratio else y+v


def _forecast(x, obs, h, periods, P, p, raw, norm):
    n = len(x)
    sparse = x.min() >= 0 and np.mean(x[obs] == 0) >= .25
    start = max(2, n//4, max(periods, default=1)+1)
    start = obs[np.searchsorted(obs, start-1)]+1
    if start == n:
        return np.broadcast_to(np.quantile(x[obs], _Q)[:, None], (9, len(h)))
    limit = min(h[-1], n//4, n-start)
    # Geometric horizon bands. Stratify the targets across the whole record.
    lo = np.r_[1, 2*3**np.arange(7)]
    lo = lo[lo <= limit]
    hi = np.r_[lo[1:]-1, limit]
    count = min(256, 3*len(obs))
    i = np.arange(count)
    # Two irrational rotations avoid locking samples to a regular season.
    u = (i + (i*(np.sqrt(2)-1) + .5) % 1) / count
    v = (i*((np.sqrt(5)-1)/2) + .5) % 1
    lead = lo[:, None] + ((hi-lo+1)[:, None]*v).astype(int)
    # Sample observed targets. Move each origin back to a known observation
    # so that interpolation never looks across the forecast boundary.
    first = np.searchsorted(obs, start+hi-1)
    available = len(obs)-first
    target = obs[first[:, None] + (u*available[:, None]).astype(int)]
    origin = target + 1 - lead
    if len(obs) < n:
        origin = obs[np.searchsorted(obs, origin)-1] + 1
        lead = target + 1 - origin
    paths, prior = _paths(x, periods, np.r_[origin.ravel(), np.full(len(h), n)],
                          np.r_[lead.ravel(), h], sparse)
    train = paths[:-len(h)].reshape(len(lo), count, -1)
    future = paths[-len(h):]
    center = (lo+hi)*.5
    recency = np.exp(2*(target-n)/(n-start))
    recency /= recency.sum(axis=1, keepdims=True)
    effective = np.minimum(count, available)/(1+lead.mean(axis=1)/4)
    y = x[target]
    train -= y[:, :, None]
    keep, w, errors = _fit(train, prior, recency, .03 + 2/np.sqrt(effective))
    full = np.zeros((len(lo), len(prior)))
    full[np.arange(len(lo))[:, None], keep] = w
    f = full @ future.T
    mass = np.sqrt(recency)
    mass /= mass.sum(axis=1, keepdims=True)
    known=np.zeros(n,bool)
    known[obs]=True
    back,a,g,r,z,L,s,L0,s0=_route(x,P,p,origin,target,h,recency,effective,raw,norm,obs)
    loss=(abs(errors)*recency).sum(1)
    ratio=((abs(y-back)*recency).sum(1)+1e-12)/(loss+1e-12)
    share=.5*((1.15+2/np.sqrt(effective)-ratio)/.4).clip(0,1)
    share+=.4*((.9-ratio)/.4).clip(0,1)
    if g:
        share[:]=.9
    errors+=share[:,None]*(y-back-errors)
    f+=share[:,None]*(a-f)
    q,scale,width=_calibrate(x,origin,y-errors,errors,mass,f,effective)
    if sparse:
        adjust = _intermittent(y, y-errors, mass, f)
    right = np.searchsorted(center, h).clip(0, len(center)-1)
    left = np.maximum(right-1, 0)
    mix = ((h-center[left])/np.maximum(1, center[right]-center[left])).clip(0, 1)[:, None]
    tail = (h/center[-1]).clip(1, 4)[:, None]**.25

    def at(k,phnew=1):
        z = np.arange(len(h))
        mid = q[k, 4:5]
        pred = f[k, z, None] + scale[k, z, None]*(mid + phnew*tail*(q[k]-mid))
        return adjust(k, pred) if sparse else pred

    by_phase=p>1 and n>=4*p
    if not by_phase or sparse:
        out=(1-mix)*at(left)+mix*at(right)
    shift=0
    if n>200:
        u=r.std()+1e-10
        level=far_level((r-r.mean())/u,h[-1],h[0])*u+r.mean()
        if by_phase and not sparse:
            i=np.arange(len(h))
            delta=q.mean(1)-q[:,4]
            def avg(k):
                return f[k,i]+scale[k,i]*(q[k,4]+tail[:,0]*delta[k])
            point=(1-mix[:,0])*avg(left)+mix[:,0]*avg(right)
        else:
            point=out.mean(1)
        diff=_inv(level+z[n+h-1],s)-point
        C=np.r_[0.,diff.cumsum()]
        i=np.arange(len(h))
        l=(i-p//2).clip(0,max(0,len(h)-p))
        b=min(p,len(h))
        shift=(C[l+b]-C[l])/b
        shift=(shift*h/(h+n/4)*min(1,(n-200)/200))[:,None]
    if by_phase:
        phase=_phase(x,p)
        ph=phase[(target-n)%p]
        phnew=phase[(h-1)%p,None]
        v=_quantiles((errors/width-q[:,4:5])/ph,mass)
        q=q[:,4:5]+(v-v[:,4:5])*(1+.6/np.sqrt(effective[:,None]+1))
        out=(1-mix)*at(left,phnew)+mix*at(right,phnew)
    out+=shift
    if p>1 and n>=5*p and origin.min()<=n-min(14,n//p//2)*p:
        alt,w,valid=_empirical(x,known,p,L,s,L0,s0,target,h,y-errors,q,width,ph,mass)
        out+=valid*((1-mix)*w[left,None]+mix*w[right,None])*(alt-out)
    if n<250:
        out+=.4*min(1,(250-n)/100)*(_holt(x,p,h)-out[:,4])[:,None]
    return out.T


def predict(y, H, m, freq):
    """Return the nine marginal deciles for each of the next H observations."""
    y = np.asarray(y, dtype=float)[-8192:]
    indices = np.flatnonzero(np.isfinite(y))
    if not len(indices):
        return np.zeros((9, H))
    values = y[indices]
    low, high = values.min(), values.max()
    if low == high:
        return np.full((9, H), low)
    integer = low >= 0 and np.all(values == np.rint(values))
    gap = len(y)-1-indices[-1]
    indices -= indices[0]
    n = indices[-1]+1
    with np.errstate(under='ignore', over='ignore'):
        bound = 8 * np.quantile(abs(values), .98, method='lower')
        scale = max(-low, high)
        if bound > 0:
            scale = min(scale, bound)
        raw=values
        values = values.clip(-scale, scale)/scale
        P=sorted(_periods(y[:n],m,freq,False))
        p=next((d for d in P if 7*d in P),min(P,default=1))
        x=values if len(values)==n else _fill(values,indices,n,p)
        h = np.arange(1, H+1) + gap
        if n < 8 or len(values) < 4:
            q = np.quantile(values, _Q)
            out = np.broadcast_to(q[:, None], (9, H))
        else:
            out = _forecast(x, indices, h, _periods(x, m, freq),P,p,raw,scale)
        out = out.clip(0 if low >= 0 else -4, 0 if high <= 0 else 4) * scale
    if integer:
        out = np.rint(out)
    return np.maximum.accumulate(np.nan_to_num(out), axis=0)
