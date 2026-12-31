import numpy as np

Q = np.arange(1, 10)/10
EPS = 1e-11


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    step = int(f[:len(f)-len(u)] or 1) or 1
    sec = dict(S=1, SEC=1, T=60, MIN=60, H=3600).get(u)
    if sec:
        dt = step*sec
        cal = [j//dt for j in (86400,604800,3600,60) if j%dt == 0]
    else:
        c = dict(D=[7,365], B=[5,260], W=[52], M=[12], Q=[4])
        cal = [round(j/step) for j in c.get(u[:1], [])]
    known = [p for p in dict.fromkeys([m]+cal) if 2 <= p <= 2*n//3]
    if n < 32:
        return known[:2]

    # Find sharp repetitions above the background of slow variation.
    i = np.arange(n)
    a, b = np.maximum(0,i-n//8), np.minimum(n,i+n//8+1)
    c = np.r_[0., x.cumsum()]
    z = x-(c[b]-c[a])/(b-a)
    size = 1 << (2*n-1).bit_length()
    r = np.fft.irfft(abs(np.fft.rfft(z, size))**2)
    r /= r[0]+EPS
    p = np.arange(2, n//3+1)
    contrast = r[p] - .5*(r[p//2]+r[p+p//2])
    score = np.minimum(r[p], contrast)
    score[(r[p] < r[p-1]) | (r[p] <= r[p+1])] = 0
    for j in known:
        score[(p % j == 0) & (r[p] <= r[j]+1/np.sqrt(n))] = 0
    keep = [j for j in known if j == m or r[j] > 1/np.sqrt(n)]
    if score.max() > max(.25, 4/np.sqrt(n)):
        keep.append(int(p[score.argmax()]))
    return sorted(keep, key=lambda j: r[j]+.25*(j in known), reverse=True)[:2]


def _paths(x, periods, t, h, origin):
    # t is the exclusive endpoint of the prefix available at each origin.
    n = len(x)
    cs = np.r_[0., x.cumsum()]
    top = cs[t]

    def avg(w):
        w = np.minimum(t,w)
        return (top-cs[t-w])/w

    last = x[t-1]
    paths, prior = [], []

    def add(a, weight=1.):
        paths.append(a)
        prior.append(weight)

    add(last, 2)
    prev = x[t-2]
    add(prev, .5)
    add(np.maximum(np.minimum(last,prev),np.minimum(np.maximum(last,prev),x[t-3])))
    for w in (4,16,64,256,1024):
        add(avg(w))
        if w >= n//3:
            break
    # Lines through two block centres, with exponentially damped slopes.
    for w in (1, 4, np.maximum(2,h), np.maximum(8, np.sqrt(t*h).astype(int))):
        w = np.minimum(w,t//2)
        level = avg(w)
        add(level + (level-avg(2*w))*(1-1/w-4*np.expm1(-h/(2*w))), .5)

    for p in periods:
        back = (-h)%p
        j = t-1-back
        s = np.zeros((1+(n+p-1)//p,p))
        s[1:].ravel()[:n] = x
        s.cumsum(0,out=s)
        s = s.ravel()

        def phase(i,k):
            return (s[i+p]-s[i+p-k*p])/k

        k = np.minimum(6,t//p)
        wave = phase(j,k)
        add(x[j])
        if n >= 2*p:
            add(wave)
        if n > 6*p:
            add(phase(j,np.minimum(32,t//p)))
        level = avg(p)
        base = avg(p*k)
        change = 2*(level-base)/np.maximum(1,k-1)
        # Undo the age of the observed phase before projecting any drift.
        shape = wave+change*back/p
        adjusted = shape+level-base
        if n >= 2*p:
            add(adjusted)
            add(last+shape-phase(t-1,k))
            add(adjusted-change*k*np.expm1(-h/(k*p)), .5)
            if origin == 0:
                add(wave*(level/(base+EPS)).clip(0,3))
            if p >= 4:
                # Mean innovation over a fraction of a cycle.
                d = int(np.sqrt(p))
                c = np.r_[0.,s.cumsum()]
                u = t+p
                v = u-k*p
                ref = (c[u]-c[u-d]-c[v]+c[v-d])/(k*d)
                add(shape+avg(d)-ref-change*(d-1)/(2*p))
        if p >= 24:
            d = p//24
            l, r = np.maximum(0,j-d), np.minimum(t,j+d+1)
            add((cs[r]-cs[l])/(r-l))
    return np.array(paths), np.array(prior)


def _fit(e, mass, prior, effective, sparse, y, warp):
    # Fit on all dates and also with each contiguous quarter held out.
    g, k, n = e.shape
    block = np.arange(n)*4//n
    wt = mass[:,None,:]*(np.arange(-1,4)[:,None] != block)
    wt /= wt.sum(2,keepdims=True)
    loss = wt @ abs(e).swapaxes(1,2)+EPS
    best = loss.min(2,keepdims=True)
    ratio = best/loss
    safe = prior*ratio**4
    safe /= safe.sum(2,keepdims=True)
    # Diagonally rescale before solving the unit-sum ridge problem.
    root = np.sqrt(prior*ratio**3)
    diag = np.arange(k)
    penalty = .03+6/effective
    initial = err = safe @ e
    # For intermittent outcomes, use a conditional mean only as a ranking
    # score. The conditional median will come from the raw empirical CDF.
    rank = sparse & (best >= .5*(wt @ y[...,None]))
    for _ in range(2):
        v = wt*best/(abs(err)+.15*best)
        if sparse:
            v = np.where(rank,wt,v)
        cov = (e[:,None]*v[:,:,None]) @ e.swapaxes(1,2)[:,None]
        a = root/best
        cov *= a[:,:,:,None]*a[:,:,None,:]
        cov[:,:,diag,diag] += penalty[:,None,None]
        coef = root*np.linalg.solve(cov,root[...,None])[...,0]
        coef /= coef.sum(2,keepdims=True)
        # Limit cancellation if the next observation changes regime.
        coef = safe+(coef-safe)/np.maximum(1,abs(coef).sum(2,keepdims=True)-1)
        err = coef @ e

    def held(r):
        return r[:,1+block,np.arange(n)]

    stable, flex = held(initial), held(err)
    # Validate on the input scale. Multiplicative units cancel in the ratio.
    def loss_units(r):
        if warp is None:
            return r
        low, span = warp
        actual = low+span*y
        estimate = (actual-span*r).clip(max(0,low-.7),low+span+.7)
        return np.sinh(actual)-np.sinh(estimate)

    s, f = loss_units(stable), loss_units(flex)
    gain = (mass*(abs(s)-abs(f))).sum(1)
    se = np.sqrt((mass*(s-f)**2).sum(1)/effective)
    mix = (.5+.5*gain/(abs(gain)+se+EPS))[:,None]
    mix = np.where(rank[:,0],1.,mix)
    w = safe[:,0]+mix*(coef[:,0]-safe[:,0])
    honest = stable+mix*(flex-stable)
    return w, .75*honest+.25*(w[:,None] @ e)[:,0]


def _scale(x, t, fit, pred, error, mass, effective, origin, band):
    # Learn how much recent roughness and forecast level affect dispersion.
    cs = np.r_[0.,0.,abs(np.diff(x)).cumsum()]

    def rough(i):
        w = np.minimum(32,i-1)
        return (cs[i]-cs[i-w])/w

    def level(a):
        return np.maximum(0,a+origin) if origin is not None else np.zeros_like(a)

    features = np.stack((rough(t),level(fit)),axis=2)
    avg = (mass[:,None] @ features)+EPS
    z = (features/avg-1).clip(-1,3)
    mag = abs(error)
    target = (mag/((mag*mass).sum(1,keepdims=True)+EPS)-1).clip(-1,3)
    a = z.swapaxes(1,2)*mass[:,None]
    ridge = (.05+2/effective)[:,None,None]*np.eye(2)
    beta = np.linalg.solve(a @ z+ridge, a @ target[...,None]).clip(0,1)
    new = np.column_stack((np.full_like(pred,rough(len(x))),level(pred)))
    rel = (new/avg[band,0]-1).clip(-1,3)
    v = (1+(z @ beta)[...,0]).clip(1/3,3)
    return v, (1+(rel*beta[band,:,0]).sum(1)).clip(1/3,3)


def _distribution(y, error, mass, pred, scale, future, eff, sparse, band):
    g,n = y.shape
    fit = y-error
    noise = (abs(error)*mass).sum(1,keepdims=True)+EPS
    raw = sparse & (noise >= .5*(mass*y).sum(1,keepdims=True))
    z = np.where(raw,y,error/scale)
    # Conditional empirical CDF on a grid of forecast levels.
    k = max(2,1+n//32)
    knots = np.sort(fit)[:,np.linspace(0,n-1,k).astype(int)]
    dist = abs(knots[:,:,None]-fit[:,None])
    j = min(n-1,31)
    width = np.partition(dist,j,axis=2)[:,:,j]+noise/2
    local = mass[:,None]/(1+(dist/width[:,:,None])**2)**2
    local /= local.sum(2,keepdims=True)
    shrink = np.where(raw,1.,.5*eff[:,None]/(eff[:,None]+32))
    wt = mass[:,None]+shrink[:,:,None]*(local-mass[:,None])
    idx = z.argsort()
    sorted_z = np.take_along_axis(z,idx,1)
    w = np.take_along_axis(wt,idx[:,None],2)
    offset = 2*np.arange(g*k).reshape(g,k,1)
    cdf = w.cumsum(2)+offset
    rank = np.searchsorted(cdf.ravel(),offset+Q)%n
    table = sorted_z[np.arange(g)[:,None,None], rank]
    # Interpolate the conditional curves at each new forecast.
    i = (pred[:,None] > knots[band]).sum(1).clip(1,k-1)
    l = knots[band,i-1]
    a = ((pred-l)/(knots[band,i]-l+EPS)).clip(0,1)[:,None]
    q = table[band,i-1]*(1-a)+table[band,i]*a
    q -= q[:,4:5]*(4/(4+eff[band,None]))*(~raw[band])
    out = np.where(raw[band],q,pred[:,None]+future[:,None]*q)
    prob = 0.
    if sparse:
        zero = (local @ (y==0)[...,None])[...,0]
        prob = (1-a[:,0])*zero[band,i-1]+a[:,0]*zero[band,i]
        prob *= (raw[band,0] | (pred <= noise[band,0]))
    return out, raw, prob


def _forecast(x, obs, steps, periods, origin, sparse, warp):
    n = len(x)
    start = max([3,n//5]+periods)
    first = obs[obs.searchsorted(start-1)]+1
    cap = min(steps[-1],n//4,(n-first)//2)
    if cap < 1:
        return np.quantile(x[obs],Q)[:,None]+np.zeros(len(steps))
    lo = np.r_[1,2*3**np.arange(8)]
    lo = lo[lo<=cap]
    hi = np.r_[lo[1:]-1,cap]
    left = obs.searchsorted(first+hi-1)
    size = len(obs)-left
    count = min(256,size[-1])
    if count < 6:
        return np.quantile(x[obs],Q)[:,None]+np.zeros(len(steps))
    i = np.arange(count)
    u = (i+(i*np.sqrt(2)+.5)%1)/count
    day = obs[left[:,None]+(size[:,None]*u).astype(int)]
    day[:,-1] = n-1
    h = lo[:,None]+((hi-lo+1)[:,None]*((i*.618033989+.5)%1)).astype(int)
    t = day+1-h
    if n != len(obs):
        t = obs[obs.searchsorted(t)-1]+1
        h = day+1-t
        order = h.mean(1).argsort()
        day, h, t = day[order], h[order], t[order]
    targets = x[day]
    center = h.mean(1)
    X, prior = _paths(x, periods, np.r_[t.ravel(),np.full(len(steps),n)],
                       np.r_[h.ravel(),steps],origin)
    e = np.subtract(targets[:,None],X[:,:t.size].reshape(len(X),*t.shape).swapaxes(0,1),order='C')
    mass = np.exp(2*(day-n)/(n-first))
    mass /= mass.sum(1,keepdims=True)
    rough = abs(np.diff(x)).mean()+EPS
    overlap = ((abs(e[:,0]).mean(1)/rough)**2).clip(1,center)
    eff = np.minimum(count,(n-first)/overlap)
    weights, error = _fit(e,mass,prior,eff,sparse,targets,warp)
    # Interpolate forecasts for the same future phase, on a root-time axis.
    a = np.interp(np.sqrt(steps),np.sqrt(center),np.arange(len(center)))
    i = a.astype(int)
    band = np.concatenate((i,np.minimum(i+1,len(center)-1)))
    H = len(steps)
    pred = (weights @ X[:,t.size:])[band,np.tile(np.arange(H),2)]
    v,f = _scale(x,t,targets-error,pred,error,mass,eff,origin,band)
    out,raw,p0 = _distribution(targets,error,mass,pred,v,f,eff,sparse,band)
    q = out[:H].T*(1-(a-i))+out[H:].T*(a-i)
    if center[-1]>center[0] and not raw[-1,0]:
        widths = abs(error).mean(1)+EPS
        power = np.clip(np.log(widths[-1]/widths[0])/np.log(center[-1]/center[0]),0,.5)
        q += (q-q[4])*((steps/center[-1]).clip(1)**power-1).clip(0,1)
    if sparse:
        q[Q[:,None] <= p0[:H]*(1-(a-i))+p0[H:]*(a-i)] = 0.
    return q


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return ordered marginal deciles, one column per future step."""
    y = np.asarray(y,dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs) or not H:
        return np.zeros((9,H))
    v = y[obs]
    if v.min() == v.max():
        return np.full((9,H),v[0])
    steps = np.arange(1,H+1)+len(y)-1-obs[-1]
    obs -= obs[0]
    n = obs[-1]+1
    sign = -1 if v.max() <= 0 else 1
    v *= sign
    positive = v.min() >= 0
    sparse = positive and np.mean(v==0) >= .2
    integer = positive and np.all(v==np.rint(v))
    mag = abs(v[v!=0])
    j = max(0,len(mag)-1-max(1,len(mag)//100))
    unit = np.partition(mag,j)[j]
    z = (v/unit).clip(-8,8)
    if len(z)>=8:
        k = max(1,len(z)//100)
        l,r = np.partition(z,[k,-k-1])[[k,-k-1]]
        if r == l and k>1:
            l,r = np.partition(z,[1,-2])[[1,-2]]
        pad = 4*(r-l)
        # Preserve level shifts supported by consecutive observations.
        zl = min(l-pad, np.maximum(z[1:],z[:-1]).min())
        zh = max(r+pad, np.minimum(z[1:],z[:-1]).max())
        z = z.clip(zl,zh)
        if z.max()==z.min():
            mid = len(v)//2
            return np.full((9,H),sign*np.partition(v,mid)[mid])
    pivot = 0.
    if positive and z.max()>2*z.min():
        pivot = max(np.median(z[z>0]), z.max()/16)
        z = np.arcsinh(z/pivot)
    low = z.min()
    span = z.max()-low
    if not span:
        return np.full((9,H),sign*v[-1])
    z = (z-low)/span
    x = z if n==len(obs) else np.interp(np.arange(n),obs,z)
    if len(obs)<10:
        w = .5/np.sqrt(steps)
        q = (1-w)*np.quantile(z,Q)[:,None]+w*z[-1]
    else:
        origin = low/span if positive else None
        warp = (low,span) if pivot else None
        q = _forecast(x,obs,steps,_periods(x,int(m),freq),origin,sparse,warp)
    pad = min(span,.7) if pivot else span
    q = (low+span*q).clip(max(0,low-pad) if positive else low-pad,low+span+pad)
    if pivot:
        q = np.sinh(q)*pivot
    out = np.nan_to_num(q*unit,nan=v[-1])
    if integer:
        np.rint(out,out=out)
        if v.max()==1:
            np.minimum(out,1,out=out)
    if sign < 0:
        out = -out[::-1]
    return np.maximum.accumulate(out,axis=0)
