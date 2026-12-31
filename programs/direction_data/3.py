import numpy as np
from scipy.ndimage import uniform_filter1d as smooth

clip = np.clip
eps = 1e-14
levels = np.arange(1,10)/10


def med(a,axis=-1):
    # Only called on finite vectors or matrices.
    b = a.T if axis == 0 else a
    n = b.shape[-1]
    k = n//2
    if n%2:
        return np.partition(b,k)[...,k]
    v = np.partition(b,(k-1,k))
    return (v[...,k-1]+v[...,k])*.5


def periods(freq, m, n):
    f = str(freq).upper()
    u = f.lstrip('0123456789.')
    k = float(f[:len(f)-len(u)] or 1) or 1
    d = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, D=1).get(u, 0)/k
    a = [int(m or 1)]
    if d:
        if d >= 1:
            a += [round(d), round(7*d)]
        if d <= 1:
            a += [round(365.25*d)]
    elif u.startswith('W'):
        a += [round(52/k)]
    elif u == 'B':
        a += [round(5/k), round(261/k)]
    elif u.startswith(('M','Q')):
        a += [round((12 if u.startswith('M') else 4)/k)]
    return sorted({p for p in a if 2 <= p <= n//2})


def intermittent(y, ok, ps, H):
    # If arrivals neither cluster nor repeat, preserve the atom at zero.
    active = (y>0)*1.
    r = active[ok].mean()
    v = active-r
    v[np.isnan(y)] = 0
    for p in [1]+ps:
        if abs(v[p:]@v[:-p]) > 2*r*(1-r)*np.sqrt(len(ok)):
            return None
    order = np.argsort(y[ok])
    t = ok[order]
    cdf = np.exp((t-ok[-1])/max(H,2*np.sqrt(len(ok)))).cumsum()
    q = y[t[cdf.searchsorted(levels*cdf[-1])]]
    return np.repeat(q[:,None],H,axis=1)


def fill(x, p):
    n = x.size
    bad = np.isnan(x)
    if not bad.any():
        return x
    # Estimate local level ignoring gaps. Pool deviations by phase.
    w = min(n, max(3, p))
    level = smooth(np.where(bad, 0., x), w)/np.maximum(smooth((~bad)*1., w), eps)
    i = np.arange(n)
    level[bad] = np.interp(i[bad], i[~bad], level[~bad])
    a = np.pad(x-level, (0, -n % p), constant_values=np.nan).reshape(-1,p)
    a[0, np.isnan(a).all(0)] = 0
    x[bad] = level[bad] + np.nanmedian(a, 0)[i[bad]%p]
    return x


def clean(x, p):
    k = len(x)//p
    if k < 4:
        return
    a = x[-k*p:].reshape(k,p)
    z = a-med(a, 1)[:,None]
    e = z-med(z, 0)
    s = med(abs(e), 0)
    b = 6*np.maximum(s, smooth(s, min(5,p), mode='wrap')) + eps
    out = (abs(e)>b).ravel()
    if out.mean() <= .1:
        out[1+np.flatnonzero(~out)[-1]:] = False
        a.ravel()[out] -= (e-clip(e,-b,b)).ravel()[out]


def seasonal(x,p):
    k = min(40,len(x)//p)
    a = x[-k*p:].reshape(k,p)
    c = a.mean(1)
    # Estimate slope across cycles to avoid fitting away a seasonal ramp.
    z = a-c[:,None]-np.gradient(c)[:,None]*((np.arange(p)+.5)/p-.5)
    if k >= 4:
        center = med(z,0)
        s = med(abs(z-center),0)
        b = 4*np.maximum(s, smooth(s,min(5,p),mode='wrap'))+eps
        z = center+clip(z-center,-b,b)
        z -= z.mean(1)[:,None]
    w = np.exp(np.arange(1-k,1)/12)
    w /= w.sum()
    r = w@w
    def shrink(v):
        t = w@v
        power = t@t
        noise = (w@np.einsum('ij,ij->i',v,v)-power)*r/(1-r)
        g = clip(1-2*max(0,noise)/(power+eps**2),0,1)
        return t*g,g
    if p < 12:
        t,g = shrink(z)
    else:
        low = smooth(z, 5, mode='wrap')
        t,g = shrink(low)
        h,j = shrink(z-low)
        t += h
        g = .2*g+.8*j
    return t, g*r


def waves(x,H):
    n = min(len(x),1536)
    if n < 96:
        return 0,0
    a = 2*n//3
    w = (a//12)*2+1
    y = x[-n:]
    z = y-smooth(y,w)
    train = y[:a]-smooth(y[:a],w)
    test = z[a:]
    power = test@test
    if power < eps**2:
        return 0,0
    size = 1 << (4*a-1).bit_length()
    time = np.arange(n)-a/2

    def basis(t,f):
        # Equally spaced sample times allow a single rotation per tone.
        b = np.empty((len(f),len(t)),complex)
        b[:] = np.exp(1j*f[:,None])
        b[:,0] = np.exp(1j*f*t[0])
        np.cumprod(b,axis=1,out=b)
        return np.concatenate((b.real,b.imag))

    def fit(v,f,iters=1):
        t = time[:len(v)]
        for step in range(iters+1):
            B = basis(t,f)
            coef = np.linalg.solve(B@B.T+1e-7*len(v)*np.eye(len(B)),B@v)
            err = v-coef@B
            if step < iters:
                c,s = coef.reshape(2,-1,1)
                D = (s*B[:len(f)]-c*B[len(f):])*t
                df = (D@err)/(np.einsum('ij,ij->i',D,D)+eps**2)
                f += clip(df,-2/len(v),2/len(v))
        return err,coef

    err = train
    init = train@train
    f = np.array([])
    best = .85*power
    keep = None
    for i in range(10):
        spec = abs(np.fft.rfft(err,size))
        spec[:int(4*size/a)] = 0
        j = spec.argmax()
        if 2*spec[j]**2 < .025*a*init or spec[j] <= eps:
            break
        f = np.append(f, j*(2*np.pi/size))
        err,c = fit(train,f)
        e = test-c@basis(time[a:],f)
        if e@e < best:
            keep = f.copy()
            best = e@e
        elif i >= 2 and keep is None and e@e >= power:
            break
    if keep is None:
        return 0,0
    _,c = fit(z,keep,2)
    v = c@basis(np.arange(n-len(x),n+H)-a/2,keep)
    return v[:-H],v[-H:]


def residual(x, shocks, observed, H, p, leverage):
    n = len(x)
    def gap(l):
        return abs(x[l:]-x[:-l]).mean()
    l = max(1,min(H,n//6))
    drift = clip((gap(2*l)/(gap(l)+eps)-1)/(2**.5-1),0,1)
    near = min(12,n//3)
    noise = clip((gap(1)/(gap(near)+eps)-near**-.5)/(1-near**-.5),0,1)
    trust = min(len(observed)/100,1)
    drift = 1-trust*(1-drift)
    noise *= .5+.5*trust

    # Robust slow levels, with separate clipping within and between blocks.
    a = np.pad(x,(-n%p,0),mode='edge').reshape(-1,p)
    blocks = med(a,1)
    base = np.repeat(blocks,p)[-n:]
    mu = med(blocks)
    b = 2.22*med(abs(blocks-mu))
    s = 1.48*med(abs(x-base))
    slow = mu+clip(base-mu,-b,b)+clip(x-base,-s,s)
    slow += drift*(x-slow)
    windows = []
    w = 1
    while w < n:
        windows.append(w)
        w *= 3
    W = np.array(windows)
    steps = np.unique(np.rint(np.exp(np.linspace(0,np.log(H),min(9,H)))).astype(int))
    # Each row is an origin. Only compute rolling means for sampled origins.
    lag = np.minimum(steps,n//3)
    count = min(n-n//3,224)
    # Dither the systematic sample to avoid locking onto one phase.
    i = np.arange(count)
    u = (i+(.5+.618034*i)%1)/count
    if len(observed) == n and n > count:
        # Share origin features within each half of the log-horizon grid.
        cut = len(lag)//2
        group = (np.arange(len(lag)) >= cut).astype(int)
        ends = n-lag[[cut-1,-1]]
        pool = 1+(ends[:,None]*u).astype(int)
        origins = pool[group]
    else:
        group = slice(None)
        first = observed.searchsorted(lag)
        index = first[:,None]+((len(observed)-first[:,None])*u).astype(int)
        pool = origins = observed[index]-lag[:,None]+1
    I = np.append(pool.ravel(),n)
    k = (W<=p).sum()
    M = np.empty((len(I),len(W)+1))
    for part,y,ws in ((slice(k),x,W[:k]),(slice(k,None),slow,np.append(W[k:],n))):
        c = np.append(0.,y.cumsum())
        span = np.minimum(I[:,None],ws)
        M[:,part] = (c[I,None]-c[I[:,None]-span])/span
    X = M[:,:-1]-M[:,1:]
    target = origins+lag[:,None]-1
    Y = x[target]-M[:-1,-1].reshape(pool.shape)[group]
    prior = (drift+(1-drift)*np.exp(-steps[:,None]/(2.5*W)))
    prior *= 1-noise/np.sqrt(W)
    prior *= 1-(1-drift)*W/(n+W)
    U = X[:-1].reshape(len(pool),count,-1)[group]
    e = Y-(U@prior[:,:,None])[:,:,0]
    scale = abs(e).mean(1,keepdims=True)+eps
    A = (U/(.5+abs(e)/scale)[:,:,None]).transpose(0,2,1)
    G = A@U
    # Correlated origins share innovations over the forecast horizon.
    diag = np.diagonal(G,axis1=1,axis2=2)
    penalty = (diag+count*scale**2)*6*np.maximum(lag[:,None],W)/len(observed)
    j = np.arange(len(W))
    G[:,j,j] += penalty+eps**2
    d = np.linalg.solve(G,A@e[:,:,None])[:,:,0]
    coef = clip(prior+d,-.25,1.25)
    errors = Y+shocks[target]-(U@coef[:,:,None])[:,:,0]
    # Estimate a seasonal spread profile only when phases repeat often.
    profile = 1.
    if n >= 12*p and leverage > 0:
        phase = ((target-n)%p).ravel()
        dev = abs(errors-med(errors,1)[:,None])
        dev = np.minimum(dev/(dev.mean(1)[:,None]+eps),3)
        cnt = np.bincount(phase,minlength=p)
        total = np.bincount(phase,dev.ravel(),minlength=p)
        profile = (total+12*dev.mean())/(cnt+12)
        if p >= 12:
            profile = smooth(profile,5,mode='wrap')
        profile = (profile+eps)/(profile.mean()+eps)
        profile = profile[np.arange(H)%p]
    errors.sort(axis=1)
    pos = levels*(count-1)
    j = pos.astype(int)
    q = errors[:,j].T+(errors[:,j+1]-errors[:,j]).T*(pos-j)[:,None]
    center = M[-1,-1]+coef@X[-1]
    bias = q[4]/(1+3*lag/n)
    width = (1+leverage+2/count)*np.sqrt(1+drift*(steps/lag-1))
    grid = np.arange(1,H+1)
    point = np.interp(grid,steps,center+bias)
    spread = np.array([np.interp(grid,steps,col) for col in (q-q[4])*width])
    return point+spread*profile


@np.errstate(all='ignore')
def predict(y,H,m,freq):
    """Forecast marginal deciles, ordered by probability then lead time."""
    ok = np.flatnonzero(np.isfinite(y))
    if not ok.size:
        return np.zeros((9,H))
    start,end = ok[0],ok[-1]+1
    x = y[start:end].astype(float)
    x[~np.isfinite(x)] = np.nan
    ok = ok-start
    data = x[ok]
    lo,hi = data.min(),data.max()
    if lo == hi:
        return np.full((9,H),lo)
    n = len(x)
    tail = len(y)-end
    h = H+tail
    ps = periods(freq,m,n)
    if lo == 0 and (data==0).sum()*2 >= len(data):
        q = intermittent(x,ok,ps,H)
        if q is not None:
            return q
    # Limit numerical contamination when one spike dwarfs all other data.
    cap = 1e6*med(abs(data[data!=0]))
    scale = min(max(abs(lo),abs(hi)),cap)
    x = clip(x/scale,-1.,1.)
    a,b = max(lo/scale,-1.),min(hi/scale,1.)
    if len(data) < 6:
        q = np.quantile(x[ok],levels)
        q += .5*(x[-1]-q[4])
        return np.repeat((clip(q,a,b)*scale)[:,None],H,axis=1)
    p = ps[0] if ps else min(9,max(2,n//4))
    logged = False
    if lo>=0 and len(data)>=100:
        mid,top = np.quantile(x[ok],[.5,.95])
        if eps < mid < top/3:
            logged = True
            x = np.log1p(x/mid)
    offset = x[0]
    x -= offset
    x = fill(x,p)
    raw = x.copy()
    if ps:
        clean(x,max([j for j in ps if j%p==0 and 4*j<=n] or [p]))
    shocks = raw-x
    season = np.zeros(h)
    leverage = 0.
    for j in ps:
        template,cost = seasonal(x,j)
        leverage += cost
        x -= template[np.arange(-n,0)%j]
        season += template[np.arange(h)%j]
    past,future = waves(x,h)
    q = residual(x-past,shocks,ok,h,p,leverage)
    q = q+season+future+offset
    if logged:
        q = mid*np.expm1(q)
    q = clip(q,0 if a>=0 else a-2*(b-a),0 if b<=0 else b+2*(b-a))
    result = np.nan_to_num(q[:,-H:]*scale)
    return np.maximum.accumulate(result,axis=0)
