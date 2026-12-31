import functools
import numpy as np


def _periods(freq, m):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = int(f[:len(f)-len(u)] or 1)
    units = {'S':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}
    a = units.get(u, 0)
    d = a//k if a and a%k == 0 else 0
    year = {'D':365, 'W':52, 'M':12, 'MS':12, 'ME':12, 'Q':4}.get(u,0)
    return d, dict.fromkeys([int(m), d, 7*d, round(year/k)])


def _median(v, n):
    # Only the first n entries of each row are available.
    a = np.where(np.arange(v.shape[1])<n[:,None],v,np.inf)
    a.sort(1)
    i = np.arange(len(n))
    return (a[i,n//2]+a[i,(n-1)//2])*.5


def _middle(v, w):
    i = v.argsort(axis=1)
    i += (np.arange(len(v))*v.shape[1])[:,None]
    w = np.take(w,i)
    v = np.take(v,i)
    c = w.cumsum(1)
    z = .25*c[:,-1:]
    np.clip(c,z,3*z,out=c)
    c[:,1:] -= c[:,:-1]
    c[:,0] -= z[:,0]
    return np.einsum('ij,ij->i',v,c)/(2*z[:,0])


def _days(x, s, o, r, h, d):
    b = min(48, d)
    W = 7*b
    n = len(x)
    lag = np.array([1,2,3,4,5,6,7,8,9,10,11,12,13,14,21,28])
    a = x[n%d:]
    if b < d:
        edges = (np.arange(b+1)*d+b-1)//b
        a = (np.add.reduceat(a.reshape(-1,d), edges[:-1], axis=1)
             /np.diff(edges)).ravel()
    L = len(a)
    # Align the last week with series end, accumulate along weeks.
    pad = (-L)%W
    diff = np.zeros((16,pad+L))
    for row, k in zip(diff, lag*b):
        if k<L:
            np.subtract(a[k:],a[:-k],out=row[pad+k:])
    np.abs(diff,out=diff)
    weeks = diff.reshape(16,-1,W)
    weeks.cumsum(1,out=weeks)

    # Every replay in a block uses the prefix at the earliest origin.
    first = o.searchsorted(14*d)
    skip = r.searchsorted(first)
    o, r, h = o[first:], r[skip:]-first, h[skip:]
    cuts = np.append(o[:-1:4],n)
    end = L+(cuts-n)*b//d
    idx = end[:,None]+pad-W+np.arange(W)
    total = np.take(diff,idx,axis=1)
    num = (end-lag[:,None]*b).clip(min=0)[:,:,None]
    count = num//W + (np.arange(W)>=W-num%W)
    den = total.sum(2,keepdims=True)
    typical = den.sum(0)/num.sum(0)
    avg = (den+b*typical)/(num+b)
    loss = np.divide(total,count,out=np.broadcast_to(avg,total.shape).copy(),
                     where=count>0)
    if b > 1:
        p = b//2
        c = np.empty((16,len(end),W+2*p+1))
        c[:,:,0] = 0
        c[:,:,1:p+1] = loss[:,:,-p:]
        c[:,:,p+1:W+p+1] = loss
        c[:,:,W+p+1:] = loss[:,:,:p]
        c.cumsum(2,out=c)
        def smooth(t):
            return (c[:,:,p+t+1:W+p+t+1]-c[:,:,p-t:W+p-t])/(2*t+1)
        loss = (smooth(b//8)+smooth(p))*.5
    cost = .8*loss+.2*avg+.04*typical

    # Same-clock samples are always at their original resolution.
    block = (o[:,None]-d*np.arange(29)).clip(min=0)
    level = -np.diff(s[block],axis=1)/np.maximum(1,-np.diff(block,axis=1))
    normal = _median(level,np.minimum(o//d,28))
    # Cache the first forecast week, including repeated leads in replay.
    week = 7*d
    if week*len(o)<len(h):
        ix = r*week+h%week
        row, offset = np.divmod(np.arange(len(o)*week),week)
    else:
        stop = r.searchsorted(len(o)-1)+week
        row, offset = r[:stop], h[:stop]%week
        ix = None
        if stop<len(h):
            ix = np.arange(len(h))
            ix[stop:] = stop-week+h[stop:]%week
    t = o[row]+offset
    key = np.where(row==len(o)-1,len(end)-1,row//4)
    phase = ((t-n)*b//d+L-end[key])%W
    j = t[:,None]-lag*d
    w = 1/cost[:,key,phase].T.clip(min=1e-40)
    w *= w
    w *= w
    w *= (j>=0)&(j<o[row,None])
    v = x[np.minimum(j.clip(min=0),o[row,None]-1)]
    raw = _middle(v,w)
    if d>1:
        day = lag-offset[:,None]//d-1
        shape = _middle(v-level[row[:,None],day],w)
    else:
        shape = np.zeros_like(raw)
    if ix is not None:
        raw, shape = raw[ix], shape[ix]
    paths = np.array([raw,shape+level[r,0],shape+normal[r]])
    if skip:
        paths = np.pad(paths,((0,0),(skip,0)))
    return paths


# Cache indices only. No observations or fitted values cross calls.
@functools.lru_cache(maxsize=8)
def _grid(n,H,start,limit):
    V = min(H,max(1,n//3))
    # Stratify leads inside geometrically widening bands.
    ends = np.array([a for a in (2,8,32,128,512) if a < .75*V]+[V])
    if n-start <= limit:
        o = np.arange(start,n)
    else:
        grid = np.linspace(0,1,limit)
        o = np.unique((start+(n-1-start)*(1-(1-grid)**1.5)).astype(int))
    o = np.append(o,n)
    j = np.arange(len(o)-1)[:,None]
    leads = []
    for l,u in zip(np.r_[0,ends[:-1]],ends):
        q = min(u-l,12)
        z = np.arange(q)
        leads.append(l+((z+(j*.618+z*.414)%1)*(u-l)/q).astype(int))
    a = np.concatenate(leads,1)
    a[0,-1] = V-1
    r,k = np.nonzero(o[:-1,None]+a<n)
    h = np.append(a[r,k],np.arange(H))
    B = len(ends)
    bands = np.searchsorted(ends,h[:len(r)],side='right')
    # Interpolate in log lead, freezing weights at the last band.
    points = np.log((ends+np.r_[0,ends[:-1]]+1)/2)
    step = np.arange(1,H+1)
    lead = np.log(step)
    kernel = np.array([np.interp(lead,points,row) for row in np.eye(B)])
    return o,np.append(r,np.full(H,len(o)-1)),h,bands,points,step,kernel


def predict(y, H, m, freq):
    """Return deciles by lead, using only a univariate history."""
    y = np.asarray(y, dtype=float)
    obs = np.isfinite(y)
    complete = obs.all()
    v = y if complete else y[obs]
    if not v.size or v.min()==v.max():
        return np.full((9,H),v[0] if v.size else 0.)
    scale = np.max(np.abs(v))
    pos = v.min()>=0
    if not complete:
        first = obs.argmax()
        y,obs = y[first:],obs[first:]
    n = len(y)
    x = (y if complete else np.where(obs,y,0.))/scale
    if pos:
        x = np.sqrt(x)
    if not complete:
        x = x[np.maximum.accumulate(np.arange(n)*obs)]
    # Bound a new record relative to earlier observations only. If it
    # persists, the raw record is already in the next step's history.
    record = np.maximum.accumulate(np.abs(x[:-1]))
    cap = np.where(record>0,8*record,1.)
    x[1:] = np.clip(x[1:],-cap,cap)
    s = np.empty(n+1)
    s[0] = 0
    x.cumsum(out=s[1:])
    d, periods = _periods(freq,m)
    days = d and n>=14*d
    start = max(1,n//3)
    if days and n>=21*d:
        start = max(start,14*d)
    o,r,h,bands,points,step,kernel = _grid(n,H,start,12 if days and d>1 else 20)
    origins = o[r]
    t = origins+h
    N = len(h)-H
    B = len(points)
    mat, priors, valid = [], [], []
    def add(a,prior=0.5,need=1):
        mat.append(a)
        priors.append(prior)
        valid.append(need)

    last = x[origins-1]
    add(last,1)
    for k in (4,24,128):
        a = np.minimum(o,k)
        mean = (s[o]-s[o-a])/a
        add(mean[r])
        if k>4:
            z = o[:,None]-np.arange(1,k+1)
            window = x[z.clip(min=0)]
            add(_median(window,a)[r])
    # Estimate persistence from the ratio of consecutive squared
    # changes to local variance, using the longest level window.
    total = ((window-mean[:,None])**2*(z>=0)).sum(1)
    change = (np.diff(window,axis=1)**2).sum(1)
    rho = (1-change/(2*total+1e-40)).clip(0,1)
    add(mean[r]+(last-mean[r])*rho[r]**(h+1))
    # Local linear continuation on two different time scales.
    for k in (2,12):
        a = np.minimum(o//2,k).clip(min=1)
        level = (s[o]-s[o-a])/a
        slope = (level-(s[o-a]-s[(o-2*a).clip(min=0)])/a)/a
        span = 3*a[r]
        add(level[r]+slope[r]*((a[r]-1)/2-span*np.expm1(-(h+1)/span)),.5,2)
    for p in periods:
        if p<=1 or p>n:
            continue
        # Seasonal template, current cycle level, and recent deviation.
        a = o[:,None]-p*np.arange(9)
        ok = a[:,1:]>=0
        lev = -np.diff(s[a.clip(min=0)],axis=1)/p
        cnt = ok.sum(1).clip(min=1)
        lag = origins+h%p-p
        v = x[(lag[:,None]-p*np.arange(8)).clip(min=0)]
        avg = (v*ok[r]).sum(1)/cnt[r]
        profile = avg-((lev*ok).sum(1)/cnt)[r]
        prior = min(1.,n/(4*p))
        add(v[:,0],.5*prior,p)
        add(avg,.5*prior,p)
        base = profile+lev[r,0]
        add(base,.5*prior,p)
        delta = lev[:,0]-lev[:,1]
        add(base+delta[r]*(1-2*np.expm1(-(h//p)/2)),.5*prior,2*p)
        k = min(6,max(1,p//8))
        err = (s[o]-s[(o-k).clip(min=0)]-s[(o-p).clip(min=0)]
               +s[(o-p-k).clip(min=0)])/k
        add(v[:,0]+err[r]*np.exp(-2*h/p),.5*prior,p+k)
        # Smooth profile anchored at the latest observed deviation.
        tail = x[(o[:,None]-1-p*np.arange(8)).clip(min=0)]
        gap = x[o-1]-lev[:,0]-((tail-lev)*ok).sum(1)/cnt
        add(base+gap[r]*np.exp(-4*h/p),.5*prior,2*p)
    if days:
        raw, recent, normal = _days(x,s,o,r,h,d)
        add(raw,1,14*d)
        add(recent,1,14*d)
        add(normal,3,14*d)

    # Score only observable targets and eligible methods. Compare each
    # method with the same reference on exactly its available origins.
    f = np.array(mat)
    use = origins>=np.array(valid)[:,None]
    if pos:
        np.maximum(f,0,out=f)
    target = x[t[:N]]
    E = np.abs(f[:,:N]-target)
    elig = use[:,:N]
    full = use.all()
    ref = E.mean(0) if full else (E*elig).sum(0)/elig.sum(0)
    seen = obs[t[:N]]
    hits = (np.arange(B)[:,None]==bands)&seen
    G = hits*(.5+.5*origins[:N]/n)
    mass = G.sum(1)
    G /= mass.clip(min=1e-40)[:,None]
    # Limit the influence of any one shock on model selection.
    cap = 8*(G@ref)[bands]+1e-40
    mix = .25**np.abs(np.subtract.outer(np.arange(B),np.arange(B)))
    A = mix@G
    np.minimum(E,cap,out=E)
    if full:
        loss = A@E.T
        bench = (A@np.minimum(ref,cap))[:,None]
        cover = 1.
    else:
        loss = A@(E*elig).T
        bench = A@(elig*np.minimum(ref,cap)).T
        cover = (A@elig.T)/(A.sum(1,keepdims=True)+1e-40)
    reg = .08*bench + 1e-40
    skill = np.log((bench+reg)/(loss+reg))
    support = .15+.85*cover
    if days and not full:
        support[:,-3:] = 1
    w = np.array(priors)*support*np.exp((6*cover*skill).clip(-24,24))
    w *= use[:,-1]
    w /= w.sum(1,keepdims=True)
    weights = (kernel.T@w)[h]
    if not full:
        weights *= use.T
        weights /= weights.sum(1,keepdims=True)
    fit = np.einsum('ij,ji->i',weights,f)
    pred = fit[N:]
    reach = h[:N][seen].max(initial=0)+1
    if days:
        pred = pred+(normal[N:]-pred)*np.maximum(0,1-reach/step)

    # Estimate the marginal signed error law after removing lead and
    # clock effects. Borrow shape across horizons for sparse bands.
    e = target-fit[:N]
    ae = np.abs(e)
    ma = (hits@ae)/hits.sum(1).clip(min=1)
    clock = np.ones(24)
    hour = (t%d)*24//d if days and d>=8 else None
    if hour is not None:
        ids = hour[:N][seen]
        rel = ae[seen]/(ma[bands[seen]]+1e-40)
        def pool(a):
            return a+np.roll(a,1)+np.roll(a,-1)
        clock = (30+pool(np.bincount(ids,rel,minlength=24)))/(
                 30+pool(np.bincount(ids,minlength=24)))
        e = e/clock[hour[:N]]
    prob = np.arange(1,10)*.1
    def quant(a):
        a = np.sort(a)
        return np.interp(prob*(len(a)-1),np.arange(len(a)),a)
    ok = seen & (ma[bands]>0)
    if not ok.any():
        err = np.zeros(9) if seen.any() else quant(np.diff(x))
        return _restore(pred+err[:,None],pos,scale)
    z = e[ok]/ma[bands[ok]]
    if len(o)<10:
        z = np.r_[z,-z,0.]
    pooled = quant(z)
    curves = []
    for i in range(B):
        a = e[hits[i]]
        if len(a):
            local = quant(a)
            q = (len(a)*local+64*pooled*ma[i])/(len(a)+64)
        else:
            q = pooled*np.interp(i,np.flatnonzero(mass),ma[mass>0])
        q -= q[4]*16/(len(o)+16)
        curves.append(q)
    width = np.array(curves).T@kernel
    if hour is not None:
        width *= clock[hour[N:]]
    if H>reach and B>1 and ma[-1]>ma[0]>0:
        # Continue observed growth at most diffusively, then saturate.
        power = min(.5,(np.log(ma[-1])-np.log(ma[0]))/(points[-1]-points[0]))
        width *= (step/reach).clip(1,4)**power
    out = pred+width
    v_zero = target[seen]==0
    if pos and v_zero.any():
        # Estimate the atom at zero locally in order of forecast level.
        fitted = fit[:N][seen]
        k = min(64,len(fitted))
        order = fitted.argsort()
        zero = np.append(0,v_zero[order].cumsum())
        i = (np.searchsorted(fitted[order],pred)-k//2).clip(0,len(fitted)-k)
        p0 = (zero[i+k]-zero[i])/(k+2)
        out[prob[:,None]<=p0] = 0
    return _restore(out,pos,scale)


def _restore(a,pos,scale):
    if pos:
        a = a.clip(min=0)**2
    if scale>1:
        lim = np.finfo(float).max/scale
        a = a.clip(-lim,lim)
    with np.errstate(over='ignore'):
        a *= scale
    if not np.isfinite(a).all():
        np.nan_to_num(a,copy=False)
    return np.maximum.accumulate(a,axis=0)
