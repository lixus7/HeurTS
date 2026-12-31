"""Direct decile forecasts with blocked error calibration."""
import numpy as np

Q = np.arange(1, 10)/10
eps = 1e-10


def _prefix(x):
    s = np.empty(len(x)+1)
    s[0] = 0
    x.cumsum(out=s[1:])
    return s


def _periods(x, m, freq, s):
    n = len(x)
    name = str(freq).upper().split('-')[0]
    u = name.lstrip('0123456789')
    k = int(name[:len(name)-len(u)] or 1) or 1
    sec = dict(S=1, SEC=1, T=60, MIN=60, H=3600).get(u)
    if sec:
        cal = [p//(sec*k) for p in (60,3600,86400,604800) if p%(sec*k)==0]
    else:
        a = dict(D=[7,365], B=[5,260], W=[52], M=[12], Q=[4])
        cal = [round(p/k) for p in a.get(u[:1], [])]

    # Relative reduction of mean square differences against shorter lags.
    w = n//8
    i = np.arange(n)
    l, r = (i-w).clip(0), (i+w+1).clip(max=n)
    z = x - (s[r]-s[l])/(r-l)
    f = np.fft.rfft(z, 1 << (2*n-1).bit_length())
    c = np.fft.irfft(f.real**2+f.imag**2)
    p = i[:2*n//3+1]
    b = _prefix(z*z)
    d = (b[n-p]+b[n]-b[p]-2*c[p]).clip(0)/(n-p)
    d[0] = 0
    gain = 1 - (d+eps)/(d.cumsum()/p.clip(1)+eps)
    score = gain - .45 - p/n
    score[1:-1] *= (gain[1:-1]>=gain[:-2]) & (gain[1:-1]>gain[2:])
    score[n//4+1:] = -1
    for j in cal:
        if 2 <= j <= n//2:
            score[j] = gain[j]-1/(n-j)**.5
    if 2 <= m < len(p):
        score[m] = gain[m]+.12
    score[:2] = -1
    keep = []
    for _ in range(2):
        j = int(score.argmax())
        if score[j] <= 0:
            break
        keep.append(j)
        score[::j] -= .5*max(0, gain[j])
        score[max(2,j-1):j+2] = -1
    return keep


def _sample(obs, start, horizon):
    n = obs[-1]+1
    start = obs[obs.searchsorted(start-1)]+1
    cap = max(1, min(horizon, n//4, (n-start)//2))
    bands = max(1, round(np.log(cap)/np.log(3))) if cap>1 else 0
    a = np.geomspace(1, cap, bands+1)[:, None]
    # Each stratum is a target date range; vary the lead independently.
    size = min(256, 2*len(obs))
    i = np.arange(size)
    u = (i + (.5+i*2**.5)%1)/size
    v = (.5+i*((5**.5-1)/2))%1
    lead = np.rint(a*(.5+v)).astype(int).clip(1)
    first = obs.searchsorted(start+lead.max(1,keepdims=True)-1)
    if first.max() >= len(obs):
        return
    j = obs[first + (u*(len(obs)-first)).astype(int)]
    t = j+1-lead
    if len(obs)<n:
        t = obs[obs.searchsorted(t)-1]+1
    return t, j


def _paths(x, t, h, ps, floor, sparse, cs):
    # Prefix t is exclusive. Every feature is a forecast of x[t+h-1].
    n = len(x)
    end = cs[t]
    def avg(w):
        w = np.minimum(w,t)
        return (end-cs[t-w])/w

    last = x[t-1]
    values, mass = np.empty((17+9*len(ps),len(t))), []
    def add(y, prior=1.):
        values[len(mass)] = y
        mass.append(prior)

    add(last, 2.)
    if sparse:
        add(last*0)
    add(np.partition(x[t-np.arange(1,6)[:,None]], 2, axis=0)[2])
    for k in (1,4,16,64,256,1024):
        if k>n//3:
            break
        if k>1:
            add(avg(k))
        if k<=256:
            w = np.minimum(t//2,k)
            level = avg(w)
            delta = 2*(level-avg(2*w))
            add(level + delta*((w-1)/(2*w)-2*np.expm1(-h/(2*w))), .5)
    # The slowest slope can borrow the whole prefix on short histories.
    w = t//2
    level = avg(w)
    add(level + 2*(level-avg(2*w))*((w-1)/(2*w)+np.log1p(h/w)), .5)
    add(end/t)

    # Short lags also allow oscillatory, signed coefficients.
    if n>=24:
        add(x[t-2], .5)
        add(x[t-3], .5)

    for p in ps:
        r = t-1-(-h % p)
        add(x[r])
        if n<2*p:
            continue
        buf = np.zeros((1+(n+p-1)//p,p))
        buf.ravel()[p:p+n] = x
        buf.cumsum(0,out=buf)
        a = buf.ravel()
        def wave(j, k):
            return (a[j+p]-a[j+p-k*p])/k

        cycles = t//p
        one = avg(p)
        k = np.minimum(4,cycles)
        fast = wave(r,k)
        add(fast)
        add(last + fast-wave(t-1,k))
        # Whole-cycle trend, including the age of the averaged phases.
        b = np.maximum(1,k//2)
        slope = 2*(avg(b*p)-avg(2*b*p))/b
        ahead = (h-1)//p
        age = (k+1)/2 + ahead/(1+ahead/(2*b))
        add(fast + slope*age*(cycles>=2), .5)
        slow = np.minimum(32,cycles)
        pattern = wave(r,slow)
        level = avg(slow*p)
        if n>4*p:
            add(pattern, 1.5)
        add(pattern + one-level)
        if floor is not None:
            shift = (one-level)/(np.maximum(0,level-floor)+eps)
            add(pattern+(pattern-floor)*shift.clip(-.75,3))
        # Shift by the surprise over a short matching arc of the cycle.
        w = max(1,p//8)
        sums = _prefix(a)
        i = t+p
        j = i-k*p
        past = (sums[i]-sums[i-w]-sums[j]+sums[j-w])/(w*k)
        add(fast+avg(w)-past)
        if p>=24:
            w = p//24
            l, u = (r-w).clip(0), np.minimum(t,r+w+1)
            add((cs[u]-cs[l])/(u-l))
    return values[:len(mass)], np.array(mass)


def _fit(e, prior, rec, available, horizon):
    # Scale columns by MAE before solving the sum-to-one ridge problem.
    rec = rec/rec.sum(1,keepdims=True)
    risk = (abs(e) @ rec[:,:,None])[:,:,0]+eps
    row = np.arange(len(e))[:,None]
    keep = (risk/prior**.125).argsort(1)[:,:16]
    risk, prior, e = risk[row,keep], prior[keep], e[row,keep]
    rel = risk.min(1,keepdims=True)/risk
    w = prior*rel**4
    w /= w.sum(1,keepdims=True)
    resid = (w[:,None] @ e)[:,0]
    size = e.shape[-1]
    # Errors at adjacent targets may cover the same unexpected change.
    u = resid-resid.mean(1,keepdims=True)
    rho = (u[:,1:]*u[:,:-1]).sum(1)/((u*u).sum(1)+eps**2)
    eff = np.minimum(available,size*(1-rho)/(1+rho))
    scale = abs(resid).mean(1)+eps
    overlap = np.clip((scale/scale[0])**2, 1, horizon)
    eff = np.minimum(eff, available/overlap).clip(1)
    penalty = (.03+6/eff[:,None])/(prior*np.maximum(rel,.25))
    x = e/risk[:,:,None]
    diag = np.arange(e.shape[1])
    for i in range(3):
        if i==0:
            v = rec
        else:
            a = abs(resid)
            v = rec/(a/((rec*a).sum(1,keepdims=True)+eps)+.12)
        # Reuse the two blocks of the final weighted Gram matrix.
        if i==2:
            a = x.reshape(*x.shape[:2],2,-1).swapaxes(1,2)
            parts = (a*v.reshape(len(e),2,1,-1)) @ a.swapaxes(2,3)
            g = parts.sum(1)
        else:
            g = (x*v[:,None]) @ x.swapaxes(1,2)
        g[:,diag,diag] += penalty*(1+g[:,diag,diag])*.5
        w = np.linalg.solve(g,rel[:,:,None])[:,:,0]*rel
        w /= w.sum(1,keepdims=True)
        resid = (w[:,None] @ e)[:,0]
        if i==0:
            rank = w
    # Approximate delete-half refits share the full robust sample weights.
    parts[:,:,diag,diag] += penalty[:,None]*(.5+parts[:,:,diag,diag])
    b = np.linalg.solve(parts,rel[:,None,:,None])[:,:,:,0]*rel[:,None]
    b /= b.sum(2,keepdims=True)
    blocks = e.reshape(*e.shape[:2],2,-1).swapaxes(1,2)
    held = (b[:,::-1,None]@blocks).reshape(resid.shape)
    return keep, w, resid, eff, rank, held


def _quantile(a, mass):
    order = a.argsort(1)
    v = np.take_along_axis(a, order, 1)
    mass = np.take_along_axis(mass, order, 1)
    pos = mass.cumsum(1)-mass*.5
    return np.array([np.interp(Q,p,y) for p,y in zip(pos,v)])


def _scale(x, t, fit, future, err, eff, floor, disagreement):
    # Fit relative absolute errors to recent roughness and signal level.
    d = np.r_[0., 0., abs(np.diff(x)).cumsum()]
    def rough(i):
        w = np.minimum(48,i-1)
        return (d[i]-d[i-w])/w

    past = [rough(t), disagreement[:t.size].reshape(t.shape)]
    new = [np.full_like(future,rough(len(x))),
           np.broadcast_to(disagreement[t.size:],future.shape)]
    if floor is not None:
        past.append((fit-floor).clip(0))
        new.append((future-floor).clip(0))
    a = np.stack(past,2)
    b = np.stack(new,2)
    avg = a.mean(1,keepdims=True)+eps
    z = (a/avg-1).clip(-1,3)
    dev = (abs(err)/(abs(err).mean(1,keepdims=True)+eps)-1).clip(-1,3)
    mat = z.swapaxes(1,2)/t.shape[1]
    ridge = (.04+2/eff)[:,None,None]*np.eye(len(past))
    beta = np.linalg.solve(mat@z+ridge, mat@dev[:,:,None]).clip(0,1)
    def factor(u):
        return (1+(u@beta)[:,:,0]).clip(1/3,3)
    return factor(z), factor((b/avg-1).clip(-1,3))


def _phase(j, dev, targets, ps):
    # Give each date one vote even when several lead bands predict it.
    x = dev/(dev.mean(1,keepdims=True)+eps)
    hits = np.bincount(j.ravel())
    idx = np.flatnonzero(hits)
    r = np.bincount(j.ravel(),x.clip(max=4).ravel())[idx]/hits[idx]
    r -= r.mean()
    var = r@r/len(idx)
    best, shift = 0, 0
    for p in ps:
        if len(idx)<4*p:
            continue
        k = idx%p
        count = np.bincount(k,minlength=p)
        total = np.bincount(k,r,minlength=p)
        score = ((total**2-2*count*var)/(count+12)).sum()
        if score>best:
            best = score
            shift = (total/(count+12))[targets%p].clip(-.5,1)
    return 1+shift


def _calibrate(err, held, mass, eff, s):
    """Estimate location correction and signed offsets on the local scale."""
    q = _quantile(err/s, mass)
    test = _quantile(held/s, mass)
    # Block transfer can be much harder than a forecast from all the data.
    spread = q-q[:,4:5]
    check = test-test[:,4:5]
    limit = abs(spread)*2
    spread = (spread + check.clip(-limit,limit))*.5
    bias = q[:,4]*eff/(eff+6)
    return bias, spread, abs(err/s-q[:,4:5])


def _atoms(y, fit, future, mass, out, band):
    # Local empirical CDF at a grid of fitted means. Inactive and active
    # cases can have the same conditional median, but different means.
    unit = (mass*abs(y-fit)).sum(1,keepdims=True)+eps
    grid = np.array([0.,.5,1.,2.,4.,8.])
    dist = (fit[:,None,:]/unit[:,None]-grid[:,None])/(.5+grid[:,None]/4)
    a = mass[:,None,:]/(1+dist**2)**2
    support = a.sum(2)
    a /= support[:,:,None]
    order = y.argsort(1)
    cdf = np.take_along_axis(a,order[:,None,:],2).cumsum(2)
    offset = np.arange(support.size).reshape(*support.shape,1)*2
    idx = (cdf+offset).ravel().searchsorted(Q+offset)%y.shape[1]
    row = np.arange(len(y))[:,None]
    raw = np.take_along_axis(y,order,1)[row[:,:,None],idx]
    p0 = (a@(y==0)[:,:,None])[:,:,0]
    trust = np.minimum(1,8*support)
    trust[:,-1] = 0
    u = (future/unit[band,0]).clip(0,grid[-1])
    j = grid.searchsorted(u).clip(1)-1
    b = (u-grid[j])/(grid[j+1]-grid[j])
    l, r = (1-b)*trust[band,j], b*trust[band,j+1]
    out = (1-l-r)[:,None]*out+l[:,None]*raw[band,j]+r[:,None]*raw[band,j+1]
    prob = l*p0[band,j]+r*p0[band,j+1]
    return out, prob[:,None]


def _forecast(x, obs, h, ps, floor, sparse, sample, cs):
    t, j = sample
    n = len(x)
    lead = j+1-t
    mid = lead.mean(1)
    y = x[j]
    ends = np.concatenate((t.ravel(),np.full(len(h),n)))
    steps = np.concatenate((lead.ravel(),h))
    paths, prior = _paths(x,ends,steps,ps,floor,sparse,cs)
    paths.clip(max(-1.,floor) if floor is not None else -1.,2.,out=paths)
    train = paths[:,:t.size].reshape(len(paths),*t.shape).swapaxes(0,1)
    e = y[:,None]-train
    test = paths[:,t.size:]
    rec = np.exp((j+1-n)*3/n)
    available = len(obs)-obs.searchsorted(j[:,0])
    keep,w,err,eff,rank,held = _fit(e,prior,rec,available,mid)
    def full(weight):
        a = np.zeros((len(e),len(prior)))
        a[np.arange(len(e))[:,None],keep] = weight
        return a
    w = full(w)
    mass = np.sqrt(rec)
    mass /= mass.sum(1,keepdims=True)

    # Interpolate between predictions for the same date, preserving phase.
    mid = np.maximum.accumulate(mid)
    pos = np.interp(np.sqrt(h),np.sqrt(mid),np.arange(len(mid)))
    i = pos.astype(int)
    a = (pos-i)[:,None]
    band = np.concatenate((i,np.minimum(i+1,len(mid)-1)))
    k = np.tile(np.arange(len(h)),2)
    future = w@test
    moment = np.einsum('ij,ij->j',paths,paths)/len(paths)
    disagreement = np.sqrt((moment-paths.mean(0)**2).clip(0))
    s,f = _scale(x,t,y-err,future,err,eff,floor,disagreement)
    bias,spread,dev = _calibrate(err,held,mass,eff,s)
    center = future[band,k]+f[band,k]*bias[band]
    if ps:
        f *= _phase(j,dev,n-1+h,ps)
    out = center[:,None]+f[band,k,None]*spread[band]

    def mix(v):
        return v[:len(h)]*(1-a)+v[len(h):]*a
    if sparse:
        rank = full(rank)
        fit = y-(rank[:,None]@e)[:,0]
        out, prob = _atoms(y,fit,(rank@test)[band,k],mass,out,band)
        return np.where(Q<=mix(prob),0,mix(out)).T
    q = mix(out)
    if mid[-1]>mid[0]:
        width = np.ptp(spread,axis=1)
        power = np.log((width[-1]+eps)/(width[0]+eps))/np.log(mid[-1]/mid[0])
        growth = np.minimum(2, np.maximum(1,h/mid[-1])**np.clip(power,0,.5))
        q += (q-q[:,4:5])*(growth[:,None]-1)
    return q.T


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return ordered marginal deciles, shape (9,H)."""
    y = np.asarray(y,dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs) or H==0:
        return np.zeros((9,H))
    raw = y[obs]
    sign = -1 if raw.max()<=0 else 1
    v = sign*raw
    positive = v.min()>=0
    counts = positive and np.all(v==np.rint(v))
    h = np.arange(1,H+1)+len(y)-1-obs[-1]
    obs -= obs[0]
    n = obs[-1]+1
    # Winsorize isolated spikes, but retain steps supported by a neighbour.
    if len(v)>=5:
        k = max(1,len(v)//100)
        lo, hi = np.partition(v,[k,-1-k])[[k,-1-k]]
        if hi==lo and k>1:
            lo, hi = np.partition(v,[1,-2])[[1,-2]]
        margin = 4*(hi-lo)
        low = min(lo-margin,np.maximum(v[1:],v[:-1]).min())
        high = max(hi+margin,np.minimum(v[1:],v[:-1]).max())
        v = v.clip(low,high)
    if v.min()==v.max():
        return np.full((9,H),sign*v[-1])
    unit = max(abs(v.min()),abs(v.max()))
    z = v/unit
    pivot = 0
    if positive and z.min()<.5:
        pivot = max(np.median(z[z>0]),1/16)
        z = np.arcsinh(z/pivot)
    low = z.min()
    span = z.max()-low
    if span==0:
        return np.full((9,H),sign*v[-1])
    z = (z-low)/span
    floor = -low/span if positive else None
    sparse = positive and np.mean(v==0)>=.1
    sample = None
    if len(obs)>=8:
        x = z if n==len(obs) else np.interp(np.arange(n),obs,z)
        cs = _prefix(x)
        ps = _periods(x,int(m),freq,cs)
        sample = _sample(obs,max([5,n//4]+ps),h[-1])
    if sample is None:
        a = .5/np.sqrt(h)
        q = a*z[-1]+(1-a)*np.quantile(z,Q)[:,None]
    else:
        q = _forecast(x,obs,h,ps,floor,sparse,sample,cs)
    q = low + span*q.clip(-1,2)
    if pivot:
        q = np.sinh(q)*pivot
    q = q.clip(0 if positive else -2,2)*unit
    if counts:
        q = np.rint(q)
        if unit==1:
            q = np.minimum(1,q)
    if sign<0:
        q = -q[::-1]
    return np.maximum.accumulate(np.nan_to_num(q,nan=raw[-1]),axis=0)
