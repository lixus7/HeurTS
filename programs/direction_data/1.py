import numpy as np


def periods(freq, m, n):
    s = str(freq).upper().split('-')[0]
    u = s.lstrip('0123456789')
    k = max(1,int(s[:len(s)-len(u)] or 1))
    sec = {'S':1, 'T':60, 'MIN':60, 'H':3600, 'D':86400}.get(u)
    ps = [m]
    if sec:
        step = sec*k
        day = round(86400/step)
        ps += [a//step for a in (60,3600,86400,604800) if a%step == 0]
        if day == 1:
            ps.append(365)
    else:
        day = 0
        ps.append({'W':52,'M':12,'MS':12,'ME':12,'Q':4,'QS':4}.get(u,1)//k)
    ps = sorted(set(p for p in ps if 1 < p <= n//2))
    main = day if 1 < day <= n//2 else m if m in ps else ps[0] if ps else 1
    return ps, main


def fill(x, ok, p):
    t = np.arange(len(x))
    z = np.interp(t, t[ok], x[ok])
    if p == 1:
        return z
    # Estimate the local level from the phases actually observed in each row.
    pad = -len(x)%p
    a = np.pad(x,(pad,0),constant_values=np.nan).reshape(-1,p)
    mask = np.isfinite(a)
    b = np.pad(z,(pad,0),mode='edge').reshape(a.shape)
    d = a-b.mean(1,keepdims=True)
    # Sort columns once. Missing phases contribute zero seasonal displacement.
    d.sort(axis=0)
    last = mask.sum(0)-1
    c = np.arange(p)
    pat = np.where(last>=0, (d[last//2,c]+d[(last+1)//2,c])/2, 0.)
    level = np.nansum(a-pat,1)/np.maximum(1,mask.sum(1))
    i = np.flatnonzero(mask.any(1))
    b = np.where(mask,a,np.interp(np.arange(len(a)),i,level[i])[:,None]+pat)
    return b.ravel()[pad:]


def clean(x, p):
    n = len(x)
    if p == 1 or n < 4*p:
        return
    a = x[n%p:].reshape(-1,p)
    d = a - np.median(a,1,keepdims=True)
    d -= np.median(d,axis=0)
    s = np.median(abs(d),axis=0)
    s = (s + np.roll(s,1) + np.roll(s,-1))/3
    lim = 6*np.maximum(s, .25*s.mean())
    bad = (abs(d)>lim).ravel()
    if bad.mean() <= .1 and bad.any():
        bad[np.flatnonzero(~bad)[-1]+1:] = False
        a -= (d-d.clip(-lim,lim))*bad.reshape(a.shape)


def season(x,p):
    k = min(40,len(x)//p)
    a = x[-k*p:].reshape(k,p)
    level = a.mean(1)
    slope = np.gradient(level)
    a = a-level[:,None]-slope[:,None]*((np.arange(p)+.5)/p-.5)
    if k >= 4:
        med = np.median(a,0)
        mad = np.median(abs(a-med),0)
        lim = 4*np.maximum(mad,.25*mad.mean())
        a = med+(a-med).clip(-lim,lim)
        a -= a.mean(1,keepdims=True)
    w = np.exp(np.arange(1-k,1)/12)
    w /= w.sum()
    v = w@w
    def shrink(b):
        mu = w@b
        e = mu@mu
        var = w@np.einsum('ij,ij->i',b,b)-e
        r = np.clip(1-2*v*var/((1-v)*e+1e-28),0,1)
        return r*mu,r
    if p < 6:
        pat,r = shrink(a)
    else:
        # Circular moving average, with a window near one eighth of the period.
        j = max(1,p//16)
        b = np.pad(a,((0,0),(j+1,j)),mode='wrap').cumsum(1)
        b = (b[:,2*j+1:]-b[:,:-2*j-1])/(2*j+1)
        lo,r1 = shrink(b)
        hi,r2 = shrink(a-b)
        pat,r = lo+hi,max(r1,r2)
    # Pool noisy phase-specific scales towards the overall residual scale.
    spread = 0
    if r > 0 and k >= 4 and mad.mean() > 0:
        spread = r*k/(k+12)*((mad/mad.mean()).clip(.25,3)-1)
    df = r if p < 6 else r2+(r1-r2)/(2*j+1)
    return pat,v*df,spread


def waves(x,H):
    n = min(len(x),1536)
    if n < 120:
        return 0
    cut = n*2//3
    t = (np.arange(n+H)-cut/2)/cut

    # Filter training and validation separately to avoid leakage at the split.
    def high(z):
        j = n//24
        b = np.pad(z,(j+1,j),mode='reflect').cumsum()
        return z-(b[2*j+1:]-b[:-2*j-1])/(2*j+1)

    def basis(f,u):
        a = f[:,None]*u
        return np.vstack((np.cos(a),np.sin(a)))

    def fit(z,f,steps=1):
        u = t[:len(z)]
        k = len(f)
        for step in range(steps+1):
            a = basis(f,u)
            mat = a@a.T
            mat.flat[::2*k+1] += 1e-6
            coef = np.linalg.solve(mat,a@z)
            err = z-coef@a
            if step < steps:
                # Joint Gauss-Newton step for amplitudes, phases and frequencies.
                jac = (coef[k:,None]*a[:k]-coef[:k,None]*a[k:])*u
                b = np.vstack((a,jac))
                mat = b@b.T
                mat.flat[::3*k+1] += 1e-6*(np.diag(mat)+1e-20)
                f += np.linalg.solve(mat,b@err)[-k:].clip(-1,1)
        return err,coef

    y = x[-n:]
    err = z = high(y[:cut])
    val = high(y[cut:])
    best = .85*(val@val)
    initial = z@z
    keep = f = np.empty(0)
    floor = max(.015*cut,2*np.log(cut))*initial+1e-25
    size = 1 << (4*cut-1).bit_length()
    for _ in range(10):
        spec = abs(np.fft.rfft(err,size))
        i = 4*size//cut
        i += spec[i:].argmax()
        if 2*spec[i]**2 < floor:
            break
        f = np.append(f,2*np.pi*i*cut/size)
        err,coef = fit(z,f)
        diff = val-coef@basis(f,t[cut:n])
        loss = diff@diff
        if loss < best:
            keep,best = f.copy(),loss
    if not len(keep):
        return 0
    signal = high(y)
    _,coef = fit(signal,keep,2)
    bound = 2*abs(signal).max()
    wave = (coef@basis(keep,t)).clip(-bound,bound)
    x[-n:] -= wave[:n]
    return wave[n:]


def clipped(x,p,drift):
    n = len(x)
    p = min(p,n//4)
    a = np.pad(x,(-n%p,0),mode='edge').reshape(-1,p)
    level = np.repeat(np.median(a,1),p)[-n:]
    mid = np.median(level)
    def winsor(d,k):
        s = abs(d)
        limit = k*max(1.48*np.median(s),.2*s.mean())/(1-.95*drift)
        return d.clip(-limit,limit)
    return mid+winsor(level-mid,1.5)+winsor(x-level,1)


def forecast(x,H,p,infl,ok,spread):
    n = len(x)
    def gap(k):
        return abs(x[k:]-x[:-k]).mean()
    lag = max(1,min(n//6,H))
    half = max(1,lag//2)
    growth = (gap(2*lag)+gap(2*half))/(gap(lag)+gap(half)+1e-14)
    short = max(0,1-n/100)
    drift = (1-short)*np.clip((growth-1)/.41,0,1)+short*.75
    noise = min(1,(gap(1)/(gap(min(12,n//2))+1e-14))**2)
    noise *= 1-.5*short
    z = clipped(x,p,drift)
    # Use trailing averages at each origin, switching to robust levels at p.
    raw = np.append(0,x.cumsum())
    slow = np.append(0,z.cumsum())
    time = np.arange(1,n+1)
    windows = [1]
    while windows[-1] < n:
        windows.append(min(n,3*windows[-1]))
    base = slow[1:]/time
    prev = raw[1:]/time
    X = np.empty((len(windows)-1,n))
    last = x
    for row,w in zip(X,windows[1:]):
        cs = raw if w < p else slow
        cur = (prev if w < p else base).copy()
        cur[w:] = (cs[w+1:]-cs[1:-w])/w
        np.subtract(last,cur,out=row)
        last = cur
    W = np.array(windows[:-1])
    retain = (1-noise/W)*(1-(1-drift)*W/(W+n/3))
    # Batch all forecast distances. Sample observed targets, stratified in time.
    knots = np.minimum(H,2**np.arange(int(H-1).bit_length()+1))
    h = knots[:,None]
    lag = np.minimum(h,n//3)
    times = np.arange(n) if ok is None else np.flatnonzero(ok)
    if len(times) < 6:
        times = np.arange(n)
    count = len(times)-times.searchsorted(lag+np.minimum(lag,n//6))
    j = np.arange(min(384,len(times)))
    size = np.minimum(count,len(j))
    pos = np.where(count>len(j), (j+(j*.618034)%1)*count/len(j), j)
    end = times[np.minimum(len(times)-count+pos.astype(int),len(times)-1)]
    idx = end-lag
    a = X.T[idx]
    target = x[end]-base[idx]
    prior = retain*(drift+(1-drift)*np.exp(-h/(2.5*W)))
    err = target-(a@prior[:,:,None])[:,:,0]
    # Huber weighting, ridge prior measured in independent windows.
    valid = j<size
    scale = (abs(err)*valid).sum(1,keepdims=True)/size+1e-14
    weight = valid*np.minimum(1,scale/(abs(err)+1e-14))
    aw = (a*weight[:,:,None]).transpose(0,2,1)
    gram = aw@a
    penalty = 12*np.minimum(W,lag)*size/count
    d = np.arange(len(W))
    gram[:,d,d] += penalty*(scale**2+gram[:,d,d]/size)
    delta = np.linalg.solve(gram,aw@err[:,:,None])[:,:,0]
    coef = (prior+delta).clip(-.5,1.25)
    center = base[-1]+coef@X[:,-1]
    err = target-(a@coef[:,:,None])[:,:,0]
    # Interpolated empirical deciles with a different sample size per lag.
    row = np.arange(len(h))[:,None]
    rank = (size-1)*np.arange(1,10)/10
    r = rank.astype(int)
    ordered = np.sort(np.where(valid,err,np.inf),axis=1)
    quant = ordered[row,r]*(1-rank+r)+ordered[row,np.ceil(rank).astype(int)]*(rank-r)
    med = quant[:,4:5]
    trust = count/(count+6*lag)
    if short:
        trust += short*(1-trust)*((np.sign(err)*valid).sum(1,keepdims=True)/size)**2
    widen = (1+infl+np.minimum(.3,(1+drift*lag)/count))*(h/lag)**(.5*drift)
    t = np.arange(1,H+1)
    middle = np.interp(t,knots,center+(med*trust).ravel())
    dist = np.array([np.interp(t,knots,v) for v in ((quant-med)*widen).T])
    if np.ndim(spread):
        dist *= 1+(1-drift/2)*spread[(t-1)%p]
    return middle+dist


def zero_mass(y,p,H):
    # Empirical probability of a structural zero, conditional on phase and run.
    a = y[-max(120,40*p):]
    hit = a == 0
    rate = hit.sum()/np.isfinite(a).sum()
    t = np.arange(H)
    k = len(a)//p
    phase = rate
    if p > 1 and k >= 4:
        den = np.isfinite(a[-k*p:]).reshape(k,p).sum(0)
        num = hit[-k*p:].reshape(k,p).sum(0)
        phase = ((num+4*rate)/(den+4))[t%p]
    run = (hit[1:] & hit[:-1]).sum()/max(1,hit[:-1].sum())
    rho = np.clip((run-rate)/(1-rate+1e-14),0,1)
    return phase+(float(hit[-1])-phase)*rho**(t+1)


def variable_scale(y):
    # Check whether blocks at a high level also have larger innovations.
    if len(y) < 100 or y.min() < 0:
        return False
    a = y[-(len(y)//10)*10:].reshape(-1,10)
    level = a.mean(1)
    spread = abs(np.diff(a,axis=1)).mean(1)
    i = level.argsort()
    k = len(i)//3
    hi,lo = i[-k:],i[:k]
    return (level[hi].mean() > 2*level[lo].mean() > 0 and
            np.median(spread[hi]) > 1.8*np.median(spread[lo]) > 0)


@np.errstate(all='ignore')
def predict(y,H,m,freq):
    """Return nine ordered marginal deciles at each of the next H steps."""
    y = np.asarray(y,dtype=float)
    ok = np.isfinite(y)
    obs = y[ok]
    if not len(obs):
        return np.zeros((9,H))
    low,high = obs.min(),obs.max()
    if low == high:
        return np.full((9,H),low)
    i,j = np.flatnonzero(ok)[[0,-1]]
    horizon = H+len(y)-1-int(j)
    ok = ok[i:j+1]
    # Scale before centering to avoid overflow even for opposite extremes.
    mag = abs(obs)
    mag = mag[mag>0]
    k = int(.9*(len(mag)-1))
    unit = np.partition(mag,k)[k]
    z = (obs/unit).clip(-32,32)
    log = variable_scale(z)
    if log:
        z = np.log1p(5*z)
    offset = np.median(z)
    z = z-offset
    width = max(abs(z).max(),1e-15)
    z /= width
    p = 1
    if len(obs) < 6:
        t = np.arange(1,horizon+1)
        center = z[-1]*(.5+.5*np.exp(-t/3))
        scale = abs(np.diff(z)).mean()*np.sqrt(np.minimum(t,3))
        pred = center+np.linspace(-1.5,1.5,9)[:,None]*scale
    else:
        n = len(ok)
        ps,p = periods(freq,int(m),n)
        if ok.all():
            x,ok = z,None
        else:
            x = np.full(n,np.nan)
            x[ok] = z
            x = fill(x,ok,p)
        clean(x,p)
        future = np.zeros(horizon)
        infl = spread = 0
        for period in ps:
            pat,var,sd = season(x,period)
            if period == p:
                spread = sd
            if var > 0:
                x -= np.tile(pat,(n+period-1)//period)[-n:]
                future += np.tile(pat,(horizon+period-1)//period)[:horizon]
                infl += var
        wave = waves(x,horizon)
        if np.ndim(wave):
            x = x[-1536:]
            if ok is not None:
                ok = ok[-1536:]
        pred = future+wave+forecast(x,horizon,p,min(.35,infl),ok,spread)
    pred = pred[:,-H:]*width+offset
    if log:
        pred = np.expm1(pred.clip(-10,10))/5
    pred = np.nan_to_num(pred*unit,nan=obs[-1])
    if low >= 0:
        pred = np.maximum(pred,0)
        if low == 0 and (obs == 0).mean() > .1:
            mass = zero_mass(y[i:j+1],p,horizon)[-H:]
            pred[mass >= np.arange(1,10)[:,None]/10] = 0
    if high <= 0:
        pred = np.minimum(pred,0)
    if np.all(np.rint(obs)==obs):
        pred = np.rint(pred)
    return np.maximum.accumulate(pred,axis=0)
