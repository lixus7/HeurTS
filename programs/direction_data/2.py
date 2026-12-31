import numpy as np

Q = np.arange(1, 10) / 10


def periods(freq, m, n):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = int(f[:len(f)-len(u)] or 1) or 1
    day = {'S':86400, 'SEC':86400, 'T':1440, 'MIN':1440, 'H':24}.get(u, 0)
    if day:
        ps = [round(day/k), round(7*day/k)]
        if day/k >= 48:
            ps.append(round(day/k/24))
    else:
        ps = [round(p/k) for p in {'D':[7,365], 'B':[5,260], 'W':[52],
                                    'M':[12], 'Q':[4]}.get(u[:1], [])]
    base = round(day/k) if day else m
    if not 2 <= base <= n:
        base = m if 2 <= m <= n else 3
    return sorted(p for p in set(ps+[m]) if 2 <= p <= n//3), base


def middle(a):
    b = np.sort(a,axis=0)
    return (b[(len(b)-1)//2]+b[len(b)//2])*.5


def med(a):
    # Column medians with empty columns left missing.
    b = np.sort(a, axis=0)
    n = np.isfinite(a).sum(axis=0)
    j = np.arange(len(n))
    return (b[(n-1)//2,j] + b[n//2,j]) * .5


def clean(y, p):
    n = len(y)
    a = np.full(n+(-n)%p, np.nan)
    a[-n:] = y
    a = a.reshape(-1,p)
    level = med(a.T)
    phase = med(a-level[:,None])
    phase[np.isnan(phase)] = 0
    level = med((a-phase).T)
    ok = np.isfinite(level)
    i = np.arange(len(level))
    level = np.interp(i, i[ok], level[ok])
    fit = (level[:,None]+phase).ravel()[-n:]
    x = np.where(np.isfinite(y), y, fit)
    if n < 4*p:
        return x
    dev = abs(a-level[:,None]-phase)
    mad = med(dev)
    mad[np.isnan(mad)] = 0
    a3 = np.concatenate((mad[-1:],mad,mad[:1]))
    scale = (a3[:-2]+mad+a3[2:])/3
    lim = 4*1.483*np.maximum(scale, .25*middle(mad))
    limit = np.tile(lim,len(a))[-n:]
    bad = abs(x-fit) > limit
    if bad.mean() > .1:
        return x
    if bad.any():
        bad[np.flatnonzero(~bad)[-1]:] = False
        x[bad] = fit[bad]+np.copysign(limit[bad], x[bad]-fit[bad])
    return x


def pattern(x, p, profile):
    r = min(48, len(x)//p)
    a = x[-r*p:].reshape(r,p)
    mu = a.mean(1)
    slope = np.empty_like(mu)
    slope[1:-1] = .5*(mu[2:]-mu[:-2])
    slope[0], slope[-1] = mu[1]-mu[0], mu[-1]-mu[-2]
    # Use adjacent cycle levels so a repeated ramp survives detrending.
    a = a-mu[:,None]-slope[:,None]*((np.arange(p)+.5)/p-.5)
    if r >= 4:
        mid = middle(a)
        mad = middle(abs(a-mid))
        b = 3*1.483*np.maximum(mad, .5*middle(mad))
        a = mid + np.clip(a-mid,-b,b)
        a -= a.mean(1,keepdims=True)
    w = np.exp2(np.arange(1-r,1)/10)
    w /= w.sum()
    inv = w@w
    def shrink(z):
        avg = w@z
        e = avg@avg
        var = (w@np.einsum('ij,ij->i',z,z)-e)*inv/(1-inv)
        c = np.clip(1-2*var/e,0,1) if e else 0.
        return c*avg, c*inv
    d = p//10
    if d == 0:
        pat, fee = shrink(a)
    else:
        s = np.cumsum(np.concatenate((a[:,-d-1:],a,a[:,:d]),axis=1),axis=1)
        lo = (s[:,2*d+1:]-s[:,:-2*d-1])/(2*d+1)
        v,g = shrink(lo)
        u,j = shrink(a-lo)
        pat, fee = v+u, j+(g-j)/(2*d+1)
    width = None
    if profile and r >= 4:
        dev = abs(a-pat)
        row = dev.mean(1)
        scale = w@row
        if scale > 0:
            adj,_ = shrink(dev-row[:,None])
            width = np.sqrt(np.clip(1+adj/scale,.25,4))
    return pat, fee, width


def solve(a, y, penalty):
    b = a@a.T
    b.flat[::len(b)+1] += penalty
    return np.linalg.solve(b,a@y)


def oscillation(x, t):
    n = min(1536,len(x))
    if n < 144:
        return 0., 0.
    k = 2*n//3
    d = k//16
    def detrend(z):
        s = np.cumsum(np.concatenate((z[d+1:0:-1],z,z[-2:-d-2:-1])))
        return z-(s[2*d+1:]-s[:-2*d-1])/(2*d+1)
    train, val = detrend(x[-n:k-n]), detrend(x[k-n:])
    loss = val@val
    if not loss:
        return 0., 0.
    size = 1 << (4*k-1).bit_length()
    taper = np.hanning(k)
    y = train*taper
    spec = abs(np.fft.rfft(y,size))**2
    cut = max(.01*k,6)*(y@y)
    peak = np.flatnonzero((spec[1:-1]>spec[:-2]) & (spec[1:-1]>=spec[2:])
                          & (spec[1:-1]>cut))+1
    peak = peak[peak*k>=5*size]
    if not len(peak):
        return 0., 0.
    j = peak[np.argsort(-spec[peak])[:10]]
    f = (j+.5*(spec[j+1]-spec[j-1])/(2*spec[j]-spec[j-1]-spec[j+1]))*k/size
    time = (np.arange(n)-k/2)*(2*np.pi/k)

    def basis(f,u):
        angle = f[:,None]*u
        a = np.empty((len(f)*2,len(u)))
        np.cos(angle,out=a[::2])
        np.sin(angle,out=a[1::2])
        return a

    def refine(f,y):
        u = time[:len(y)]
        a = basis(f,u)
        c = solve(a,y,1e-6*len(y))
        grad = (c[1::2,None]*a[::2]-c[::2,None]*a[1::2])*u
        power = np.einsum('ij,ij->i',grad,grad)
        delta = solve(grad,y-c@a,1e-4*power+1e-28)
        return f+np.clip(delta,-.25,.25)

    f = refine(f,train)
    a = basis(f,time)
    b = a[:,:k]
    gram = b@b.T
    gram.flat[::len(gram)+1] += 1e-6*k
    # Cholesky preserves prefix order. Each pair of orthogonalized
    # regressors adds the exact ridge prediction for the next prefix.
    L = np.linalg.cholesky(gram)
    parts = np.linalg.solve(L,b@train)[:,None]*np.linalg.solve(L,a[:,k:])
    err = np.cumsum(parts[::2]+parts[1::2],axis=0)-val
    losses = np.einsum('ij,ij->i',err,err)
    j = losses.argmin()
    if losses[j] >= .85*loss:
        return 0., 0.
    z = detrend(x[-n:])
    f = refine(refine(f[:j+1],z),z)
    c = solve(basis(f,time),z,1e-6*n)
    u = (t+n-k/2)*(2*np.pi/k)
    return c@basis(f,u), 3*len(f)/n


def windows(x, day, drift):
    n = len(x)
    left = n%day
    blocks = middle(x[left:].reshape(-1,day).T)
    level = np.empty(n)
    level[left:].reshape(-1,day)[:] = blocks[:,None]
    if left:
        level[:left] = middle(x[:left])
    mid = middle(blocks)
    s = 1.483/(1-.9*drift)
    b = 1.5*s*middle(abs(blocks-mid))
    d = s*middle(abs(x-level))
    slow = mid+np.clip(level-mid,-b,b)+np.clip(x-level,-d,d)
    raw, robust = x.cumsum(), slow.cumsum()
    t = np.arange(1,n+1)
    spans = [1]
    while spans[-1]*4 < n:
        spans.append(spans[-1]*3)
    spans.append(n)
    z = np.empty((len(spans)-1,n))
    prev = x
    for i,w in enumerate(spans[1:]):
        cs = raw if w < day else robust
        avg = np.empty(n)
        avg[:w] = cs[:w]/t[:w]
        avg[w:] = (cs[w:]-cs[:-w])/w
        z[i] = prev-avg
        prev = avg
    return np.array(spans[:-1]), z


def forecast(x, obs, steps, day, cost):
    n = len(x)
    def distance(lag):
        return np.mean(abs(x[lag:]-x[:-lag]))
    lag = min(steps[-1], max(1,n//6))
    a = distance(lag)
    ratio = distance(2*lag)/a if a else 1.
    drift = np.clip((ratio-1)/.414,0,1)
    drift += max(0,1-n/100)*(.85-drift)
    trend = np.clip((ratio-1.414)/.586,0,1)
    k = min(n//3,13)
    b = distance(k)
    noise = np.clip(((distance(1)/b)**2-1/k)/(1-1/k),0,1) if b else 1.
    w, z = windows(x,day,drift)
    j = np.argmin(abs(np.log(w/lag)))

    def prior(h):
        decay = np.exp(-h/(2.5*w))*n/(n+2*w)
        weights = (drift+(1-drift)*decay)*(1-noise/w)
        weights[...,j] += trend*(2*lag/w[j])*(-np.expm1(-h[...,0]/(2*lag)))
        return weights

    base = x[-1]+(prior(steps[:,None])-1)@z[:,-1]
    end = min(steps[-1],n//3)
    grid = [1]
    while grid[-1]*4 < end:
        grid.append(grid[-1]*3)
    if end > 1:
        grid.append(end)
    h = np.array(grid)[:,None]
    valid = np.flatnonzero(np.isfinite(obs))
    count = len(valid)-np.searchsorted(valid,h+np.minimum(n//5,np.maximum(3,h//2)))
    if count[-1,0] < 3:
        valid, obs = np.arange(n), x
        count = n-h
    size = min(512,count[-1,0])
    # Stratified origins. Vary within each stratum to cover all phases.
    ix = np.arange(size)
    frac = (ix+np.mod(ix*.618,1))/size
    target = valid[(frac*count).astype(int)-count]
    origin = target-h
    zt = z[:,origin].transpose(1,0,2)
    error = x[target]-x[origin]-((prior(h)-1)[:,None,:]@zt)[:,0]
    change = 0.
    if size >= 12:
        # Downweight large errors and penalize slow, overlapping features.
        ae = abs(error)
        cap = np.maximum(1e-14,np.maximum(1.5*1.483*middle(ae.T),.25*ae.mean(1)))
        wt = np.sqrt(cap[:,None]/np.maximum(cap[:,None],ae))
        a = zt*wt[:,None,:]
        gram = a@a.transpose(0,2,1)
        reg = 8*cap[:,None]**2*size*np.minimum(w,h)/count
        diag = np.arange(len(w))
        gram[:,diag,diag] += reg+1e-13*gram.trace(axis1=1,axis2=2)[:,None]
        rhs = a@(error*wt)[:,:,None]
        delta = np.clip(np.linalg.solve(gram,rhs)[:,:,0],-.75,.75)
        change = delta@z[:,-1]
        error -= (delta[:,None,:]@zt)[:,0]
    # Restore observed tails only for empirical calibration.
    errors = np.sort(error+(obs[target]-x[target]),axis=1)
    rank = Q*(size-1)
    l = rank.astype(int)
    q = errors[:,l].T+(rank-l)[:,None]*(errors[:,l+1]-errors[:,l]).T
    dof = count[:,0]/(1+drift*(h[:,0]-1))
    bias = q[4]*dof/(dof+5)
    inflate = 1+cost+np.minimum(.2,1/np.sqrt(count[:,0]))
    rows = change+bias+(q-q[4])*inflate
    u,v = np.log(steps),np.log(grid)
    correction = np.array([np.interp(u,v,r) for r in rows])
    tail = np.maximum(steps/end,1)**(.5*drift)
    return base+correction[4]+(correction-correction[4])*tail


def model(raw, steps, m, freq):
    n, H = len(raw), len(steps)
    ps, day = periods(freq,m,n)
    p = day if day <= n//4 or not ps else ps[0]
    x = clean(raw,p)
    t = np.r_[np.arange(-n,0),steps-1]
    season = np.zeros(n+H)
    cost, width = 0., 1.
    for p in ps:
        pat,c,profile = pattern(x,p,p==day)
        if profile is not None:
            width = profile[(steps-1)%p]
        component = pat[t%p]
        x -= component[:n]
        season += component
        cost += c
    waves,c = oscillation(x,t)
    if c:
        x -= waves[:n]
        season += waves
    residual = raw-season[:n]
    out = forecast(x,residual,steps,day,cost+c)
    return season[n:]+out[4]+(out-out[4])*width


def predict(y, H, m, freq):
    with np.errstate(all='ignore'):
        valid = np.flatnonzero(np.isfinite(y))
        if not len(valid):
            return np.zeros((9,H))
        last = valid[-1]+1
        vals = y[valid]
        low, high = vals.min(), vals.max()
        if low == high:
            return np.full((9,H),low)
        mag = abs(vals[vals!=0])
        i = len(mag)-1-len(mag)//10
        unit = np.partition(mag,i)[i]
        v = y[valid[0]:last]
        raw = np.where(np.isfinite(v), np.clip(v/unit,-1e4,1e4), np.nan)
        offset = middle(raw[valid-valid[0]])
        raw -= offset
        steps = np.arange(1,H+1)+len(y)-last
        if len(valid) < 6:
            dx = np.diff(raw[valid-valid[0]])/np.sqrt(np.diff(valid))
            spread = np.quantile(np.r_[dx,-dx],Q)[:,None]*np.sqrt(steps)
            out = raw[-1]+spread
        else:
            out = model(raw,steps,int(m),freq)
        out = (out+offset)*unit
        if low >= 0:
            out = np.maximum(out,0.)
            if np.all(np.floor(vals)==vals):
                out = np.rint(out)
        if high <= 0:
            out = np.minimum(out,0.)
        return np.maximum.accumulate(np.nan_to_num(out,nan=vals[-1]),axis=0)
