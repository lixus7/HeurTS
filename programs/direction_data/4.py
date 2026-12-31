import numpy as np


def median(a,axis=None):
    if axis is None:
        a = a.ravel()
    elif axis == 0:
        a = a.T
    k = a.shape[-1]//2
    if a.shape[-1]%2:
        return np.partition(a,k)[...,k]
    v = np.partition(a,(k-1,k))
    return .5*(v[...,k-1]+v[...,k])

def calendar(freq, m, n):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    sec = {'S':1, 'SEC':1, 'T':60, 'MIN':60, 'H':3600, 'D':86400}.get(unit)
    if sec:
        dt = sec*step
        day = 86400//dt
        ps = [s//dt for s in (60,3600,86400,604800) if s%dt == 0]
        if dt >= 86400:
            ps.append(round(365.25*86400/dt))
    else:
        day = 1
        ps = [round({'W':52, 'M':12, 'Q':4}.get(unit[:1],1)/step)]
    ps = sorted(p for p in set(ps+[int(m)]) if 1 < p <= n//2)
    p = day if day in ps else int(m) if m in ps else ps[0] if ps else min(n,8)
    return ps,p

def fill(x, ok, p):
    """Use a local level plus the median phase offset, ignoring missing values."""
    n = len(x)
    i = np.arange(n)
    left = np.maximum(i-p//2,0)
    right = np.minimum(i+(p+1)//2,n)
    c = np.zeros(n+1)
    def local(z):
        np.cumsum(z,out=c[1:])
        return c[right]-c[left]
    cnt = local(ok)
    b = local(np.where(ok,x,0))/np.maximum(cnt,1)
    gap = i[cnt==0]
    if gap.size:
        j = i[ok]
        k = np.searchsorted(j,gap)
        a,d = j[np.maximum(k-1,0)], j[np.minimum(k,len(j)-1)]
        b[gap] = x[np.where(gap-a<d-gap,a,d)]
    r = np.full(n+(-n)%p,np.nan)
    r[-n:] = x-b
    r = r.reshape(-1,p)
    count = np.isfinite(r).sum(0)
    r.sort(axis=0)
    j = np.arange(p)
    phase = .5*(r[(count-1)//2,j]+r[count//2,j])
    phase[count==0] = 0.
    return np.where(ok,x,b+phase[(i-n)%p])

def smooth(a, w):
    if not w:
        return a
    z = np.concatenate((a[:,-w-1:],a,a[:,:w]),axis=1).cumsum(1)
    k = 2*w+1
    return (z[:,k:]-z[:,:-k])/k

def season(x,p):
    # Align complete cycles to the forecast origin. Only clean the working copy.
    k = len(x)//p
    z = x[-k*p:].reshape(k,p)
    fit = z
    if k >= 4:
        b = median(z,1)[:,None]
        b = b+median(z-b,axis=0)
        e = z-b
        s = median(abs(e),0)[None,:]
        s = 1.483*(smooth(s,max(1,p//32)) + .1*s.mean())
        flag = abs(e)>4*s
        if flag.mean() <= .1:
            fit = b+np.clip(e,-3*s,3*s)
            if flag[-1,-1]:
                run = np.argmin(flag.ravel()[::-1])
                flag.ravel()[-run:] = False
            np.copyto(z,b+np.clip(e,-4*s,4*s),where=flag)
    a = fit[-48:]
    k = len(a)
    u = a.mean(1)
    slope = np.empty(k)
    slope[1:-1] = .5*(u[2:]-u[:-2])
    slope[0],slope[-1] = u[1]-u[0],u[-1]-u[-2]
    a = a-u[:,None]-slope[:,None]*((np.arange(p)+.5)/p-.5)
    w = 2.**(np.arange(1-k,1)/12)
    w /= w.sum()
    ne = 1/(w@w)
    def shrink(v):
        # Divide the unbiased across-cycle variance by effective sample size.
        t = w@v
        power = t@t
        err = (w@np.sum((v-t)**2,axis=1))/(ne-1)
        g = max(0.,1-2*err/max(power,1e-80))
        return t*g,g
    if p >= 6:
        low = smooth(a,max(1,p//24))
        t,g = shrink(low)
        h,f = shrink(a-low)
        t += h
        g = max(g,f)
    else:
        t,g = shrink(a)
    vol = w@abs(a-w@a)
    vol = smooth(vol[None],p//48)[0]
    vol = 1+.7*g*ne/(ne+8)*(vol/max(vol.mean(),1e-40)-1)
    return t,vol,g/ne

def waves(x,H):
    n = min(1536,len(x))
    if n < 192:
        return None
    a = x[-n:]
    w = min(64,n//16)
    def highpass(z):
        c = np.cumsum(np.concatenate((z[w+1:0:-1],z,z[-2:-w-2:-1])))
        return z-(c[2*w+1:]-c[:-2*w-1])/(2*w+1)
    k = 2*n//3
    t = (np.arange(n)-k/2)/k
    # Filter independently to keep the held-out tail out of frequency fitting.
    train,v = highpass(a[:k]),highpass(a[k:])
    y = np.concatenate((train,v))
    energy = v@v
    if min(energy,train@train) < 1e-30:
        return None
    def basis(t,f):
        z = t[:,None]*f
        return np.concatenate((np.cos(z),np.sin(z)),axis=1)
    def ls(A,b):
        G = A.T@A
        G.flat[::len(G)+1] += 1e-6+1e-14*G.trace()
        return np.linalg.solve(G,A.T@b)
    def tune(f,t,y):
        # The last d columns are derivatives with respect to angular frequency.
        d = len(f)
        A = basis(t,f)
        b = ls(A,y)
        D = t[:,None]*(A[:,:d]*b[d:]-A[:,d:]*b[:d])
        change = ls(np.hstack((A,D)),y-A@b)[-d:]
        f = f+np.clip(change,-1.,1.)
        A = basis(t,f)
        return f,ls(A,y)
    f = np.empty(0)
    best = None
    score = .85*energy
    r = train
    taper = np.hanning(k)
    size = 1 << (4*k-1).bit_length()
    for _ in range(10):
        amp = abs(np.fft.rfft(r*taper,size))
        amp[:max(1,size//(4*w))] = 0
        j = amp.argmax()
        if amp[j]**2*8 < .025*k*(train@train):
            break
        peak = 2*np.pi*j*k/size
        if np.any(abs(f-peak)<4):
            break
        f,b = tune(np.append(f,peak),t[:k],train)
        err = y-basis(t,f)@b
        r = err[:k]
        loss = err[k:]@err[k:]
        if loss < score:
            score,best = loss,f
    if best is None:
        return None
    y = highpass(a)
    f,b = tune(best,t,y)
    f,b = tune(f,t,y)
    tt = (np.arange(n-len(x),n+H)-k/2)/k
    return basis(tt,f)@b

def persistence(x,H):
    """Map lag growth from stationary to random-walk scaling, at two lags."""
    n = len(x)
    def delta(l):
        return np.mean(abs(x[l:]-x[:-l]))
    lag = min(16,max(2,n//4))
    r = delta(1)/max(delta(lag),1e-40)
    noise = np.clip((r-lag**-.5)/(1-lag**-.5),0.,1.)
    l = max(1,min(H,n//5))
    drift = trend = 0.
    for j in (l,max(1,l//3)):
        a = x[j:-j]-x[:-2*j]
        b = x[2*j:]-x[j:-j]
        growth = 2*np.mean(abs(a+b))/max(np.mean(abs(a)+abs(b)),1e-40)
        drift += .5*np.clip((growth-1)/(.4142),0.,1.)
        trend += .5*max(0.,2*(a@b)/max(a@a+b@b,1e-40))
    trust = min(1.,n/100)
    return drift*trust+.85*(1-trust), noise*(.5+.5*trust),trend

def features(x,p,d):
    """Each row of X compares nested trailing means at a possible origin."""
    n = len(x)
    a = np.concatenate((np.full((-n)%p,x[0]),x)).reshape(-1,p)
    b = median(a,axis=1)
    mid = median(b)
    r = a-b[:,None]
    s = 1.483*median(abs(r))
    u = 1.5*1.483*median(abs(b-mid))
    z = (np.clip(b,mid-u,mid+u)[:,None]+np.clip(r,-s,s)).ravel()[-n:]
    raw,rob = np.zeros((2,n+1))
    np.cumsum(x,out=raw[1:])
    np.cumsum(d*x+(1-d)*z,out=rob[1:])
    w = 3**np.arange(int(np.log(n-.5)/np.log(3))+1)  # powers strictly below n
    means = np.empty((len(w)+1,n))
    count = np.arange(1,n+1)
    for width,out in zip(w,means):
        c = raw if width<p else rob
        out[:width] = c[1:width+1]/count[:width]
        out[width:] = (c[width+1:]-c[1:-width])/width
    means[-1] = rob[1:]/count
    return w,(means[:-1]-means[1:]).T,means[-1]

def forecast(x,target,ok,H,p,vol,leak):
    n = len(x)
    d,noise,trend = persistence(x,H)
    w,X,base = features(x,p,d)
    grid = [1]
    while grid[-1] < H:
        grid.append(min(H,3*grid[-1]))
    h = np.array(grid)
    l = np.minimum(h,max(1,n//3))
    # Use one batch of linear systems for all forecast distances.
    obs = np.flatnonzero(ok)
    start = np.searchsorted(obs,l+min(n//6,64))
    if start[-1] == len(obs):
        start = np.searchsorted(obs,l)
    if start[-1] == len(obs):
        obs,start = np.arange(n),l
    count = len(obs)-start
    size = min(320,count[-1])
    u = np.arange(size)
    pos = (u+(u*.618034+.5)%1)/size
    idx = obs[start[:,None]+(count[:,None]*pos).astype(int)]
    t = idx-l[:,None]
    eff = np.clip(count/(1+l*(.25+.75*d)),1,size)
    def prior(a):
        ratio = a[:,None]/w
        b = (d+(1-d)*(1-.8*w/n)*np.exp(-ratio/2.5))
        b /= 1+3*noise/((1.02-noise)*w)
        j = abs(np.log(np.minimum(a,max(1,n/6))[:,None]/w)).argmin(1)
        b[np.arange(len(a)),j] += .8*trend*np.minimum(a/w[j],2)
        return b
    # Fit deviations from the prior by regularized, smoothed absolute loss.
    A = X[t]
    b = prior(l)
    e = x[idx]-base[t]-(A@b[...,None])[...,0]
    scale = np.maximum(abs(e).mean(1),1e-20)
    reg = 9*size/eff*scale**2
    err = e
    for _ in range(2):
        wt = scale[:,None]/np.maximum(abs(err),.35*scale[:,None])
        B = (A*wt[...,None]).transpose(0,2,1)
        G = B@A
        j = np.arange(len(w))
        G[:,j,j] += (reg+1e-10*G.trace(axis1=1,axis2=2))[:,None]
        adj = np.linalg.solve(G,B@e[...,None])
        err = e-(A@adj)[...,0]
    if h[-1]>l[-1]:
        b = prior(h)
    point = base[-1]+(b+adj[...,0])@X[-1]
    # Reinsert isolated events when estimating the error distribution.
    ranked = np.sort((err+(target[idx]-x[idx]))/vol[idx],axis=1)
    at = np.arange(1,10)*((size-1)/10)
    j = at.astype(int)
    q = ranked[:,j]+(ranked[:,np.minimum(j+1,size-1)]-ranked[:,j])*(at-j)
    point += q[:,4]*eff/(eff+4)
    inflate = (1+.6*leak+1/(eff+5))*np.sqrt(1+d*(h/l-1))
    widths = (q-q[:,4:5])*inflate[:,None]
    steps = np.log(np.arange(1,H+1))
    xp = np.log(h)
    return np.interp(steps,xp,point)+vol[n:]*np.array(
        [np.interp(steps,xp,v) for v in widths.T])

def zeros(pred,y,p):
    # Pin lower quantiles to the atom at zero only with support from
    # recent observations and from this phase of the cycle.
    y = y[-max(128,8*p):]
    ok = np.isfinite(y)
    if not ok.any():
        return
    z = y==0
    rate = z.sum()/ok.sum()
    phase = np.arange(-len(y),0)%p
    count = np.bincount(phase[ok],minlength=p)+8
    prob = (np.bincount(phase[z],minlength=p)+8*rate)/count
    lower = prob-np.sqrt(prob*(1-prob)/count)
    h = np.arange(pred.shape[1])
    bound = lower[h%p]
    if y[-1]>0:
        active = (y[:-1]>0)&ok[1:]
        switch = (np.count_nonzero(active&z[1:])+rate)/(active.sum()+1)
        rho = max(0.,1-switch/max(rate,1e-40))
        bound = np.minimum(bound,rate*(1-rho**(h+1)))
    pred[np.arange(1,10)[:,None]<=10*bound] = 0.

def predict(y,H,m,freq):
    """Return rows for quantiles 0.1 through 0.9, columns for leads 1 through H."""
    y = np.asarray(y,dtype=float)[-8192:]
    ok = np.isfinite(y)
    if not ok.any():
        return np.zeros((9,H))
    first = ok.argmax()
    y,ok = y[first:],ok[first:]
    good = y[ok]
    lo,hi = good.min(),good.max()
    if lo == hi or len(y)<3:
        return np.full((9,H),good[-1])
    unit = max(abs(lo),abs(hi))
    x = np.where(ok,y/unit,np.nan)
    n = len(x)
    data = x[ok]
    center = median(data)
    j = int(.9*(len(data)-1))
    log = (lo>=0 and len(data)>=100 and center>1e-100
           and np.count_nonzero(data<=3*center)<=j)
    if log:
        med = center
        x = np.log1p(x/med)
        center = np.log(2.)
    x -= center
    v = abs(x[ok])
    v.partition(j)
    s = v[j] if v[j]>0 else v.max()
    if s==0:
        return np.full((9,H),good[-1])
    # Clip before division so even a subnormal spread is safe.
    x = np.clip(x,-1e4*s,1e4*s)/s
    ps,p = calendar(freq,m,n)
    if not ok.all():
        x = fill(x,ok,p)
    raw = x.copy()
    time = np.arange(-n,H)
    seas = np.zeros(n+H)
    vol = np.ones(n+H)
    leak = 0.
    for period in ps:
        shape,v,cost = season(x,period)
        phase = time%period
        seas += shape[phase]
        vol *= v[phase]
        leak += cost
        x -= shape[phase[:n]]
    wave = waves(x,H)
    if wave is not None:
        seas += wave
        x -= wave[:n]
    vol = np.clip(vol,.4,3.)
    pred = forecast(x,raw-seas[:n],ok,H,p,vol,leak)+seas[n:]
    pred = pred*s+center
    if log:
        pred = np.expm1(np.clip(pred,0,np.log1p(3/med)))*med
    pred = np.clip(pred,0 if lo>=0 else -3,3)
    if lo==0 and np.count_nonzero(good==0)>=.1*len(good):
        zeros(pred,y,p if ps else 1)
    np.maximum.accumulate(pred,axis=0,out=pred)
    with np.errstate(over='ignore'):
        return np.nan_to_num(pred*unit)
