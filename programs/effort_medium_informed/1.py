import numpy as np

Q = np.arange(1, 10)/10
eps = 1e-12


def smooth(x, k):
    # Centered box with constant extension
    k = max(1, int(k))
    a = np.pad(x, (k//2+1, (k-1)//2), mode='edge').cumsum()
    return (a[k:]-a[:-k])/k


def circ(x, k):
    if k <= 1:
        return x
    a = np.concatenate((x[..., -k//2:],x,x[..., :k//2]),axis=-1).cumsum(-1)
    return (a[..., k:]-a[..., :-k])/k


def mad(x):
    return 1.483*np.median(abs(x-np.median(x)))


def clean(x, p, valid):
    n = len(x)
    r = min(n//p, 48)
    if r < 2:
        return
    a = x[-r*p:].reshape(r,p)
    level = np.median(a,1)[:,None]
    d = a-level
    shape = np.median(d,0)
    if not valid.all():
        i = np.flatnonzero(~valid)
        x[i] = smooth(x,p)[i]+shape[(i-n)%p]-shape.mean()
    if r < 4:
        return
    e = a-level-shape
    s = 1.483*np.median(abs(e),0)
    limit = 4*np.maximum(circ(s, 1+2*(p//32)), .5*s.mean()+eps)
    bad = (abs(e)>limit).ravel()
    if bad.mean() < .1 and bad.any() and s.mean()>eps:
        bad[np.flatnonzero(~bad)[-1]+1:] = False
        a.ravel()[bad] -= (e-e.clip(-limit,limit)).ravel()[bad]


def template(x,p):
    r = min(len(x)//p, 48)
    b = x[-r*p:]
    d = (b-smooth(b,p)).reshape(r,p)
    d -= d.mean(1, keepdims=True)
    if r >= 4:
        med = np.median(d,0)
        s = 1.483*np.median(abs(d-med),0)
        bound = 3*(s+.3*s.mean()+eps)
        d = med+(d-med).clip(-bound,bound)
    w = np.exp(np.arange(r)/12)
    w /= w.sum()
    ne = 1/(w@w)
    def shrink(z):
        u = w@z
        noise = w@np.mean((z-u)**2,1)/(ne-1)
        return u*max(0,1-2*noise/(u@u/p+eps**2))
    if p >= 8:
        g = circ(d, 1+2*max(1,p//24))
        u = shrink(g)+shrink(d-g)
    else:
        u = shrink(d)
    return u-u.mean()


def waves(x,H):
    # Matching pursuit, refitting amplitudes and frequencies together
    n = min(1152,len(x))
    k = 2*n//3
    t = np.arange(n+H)-k/2
    z = x[-n:]-smooth(x[-n:], n//10)
    base = z[k:]@z[k:]
    if base < eps**2:
        return 0
    def fit(l,count):
        a = t[:l]
        y = z[:l]
        res = y
        f = np.empty(0)
        best, size = .85*base, 0
        N = 1 << (4*l-1).bit_length()
        for j in range(count):
            power = abs(np.fft.rfft(res,N))
            power[:int(8*N/n)+1] = 0
            idx = power.argmax()
            if power[idx]**2 < max(6,.018*l)*(res@res) or min(abs(f-idx/N),default=1)<.7/l:
                break
            f = np.append(f,idx/N)
            for it in range(2):
                phi = 2*np.pi*f[:,None]*a
                B = np.vstack((np.cos(phi),np.sin(phi)))
                def solve(A,b):
                    G = A@A.T
                    G.flat[::len(G)+1] += 1e-7*l
                    return np.linalg.solve(G,A@b)
                c = solve(B,y)
                res = y-c@B
                if it == 0:
                    v,u = c.reshape(2,-1)
                    D = (u[:,None]*B[:j+1]-v[:,None]*B[j+1:])*(2*np.pi*a/l)
                    f += solve(np.vstack((B,D)),res)[-j-1:].clip(-.35,.35)/l
            phi = 2*np.pi*f[:,None]*t[l:n if l<n else n+H]
            pred = c@np.vstack((np.cos(phi),np.sin(phi)))
            if l == n:
                answer = np.r_[y-res,pred]
            else:
                e = z[k:]-pred[:n-k]
                if e@e < best:
                    best,size = e@e,j+1
                elif j >= size+1:
                    break
        if l<n:
            return size
        return answer if len(f) else 0
    size = fit(k,8)
    if not size:
        return 0
    a = fit(n,size)
    if np.isscalar(a):
        return 0
    return np.pad(a,(len(x)-n,0))


def robust(x,p,drift):
    n = len(x)
    b = np.pad(x,(-n%p,0),mode='edge').reshape(-1,p)
    v = np.median(b,1)
    center = np.median(v)
    s = (1.5+5*drift)*mad(v)
    d = b-v[:,None]
    bound = (1+3*drift)*mad(d)
    return (v.clip(center-s,center+s)[:,None]+d.clip(-bound,bound)).ravel()[-n:]


def theory(x,W,h):
    # Sum of variogram over a square of side d, for each covariance basis
    n = len(x)
    L = 2**np.arange(int(np.log2(n/5))+1)
    tau = 3.**np.arange(-1,np.log(n)/np.log(3)+1)
    q = np.exp(-1/tau)
    def square(d):
        a = np.asarray(d,dtype=float)[...,None]
        u = a*a-a*(1+q)/(1-q)+2*q*(-np.expm1(-a/tau))/(1-q)**2
        return np.concatenate((u,(a**3-a)/6),-1)
    c = np.r_[0,x.cumsum()]
    y = np.array([np.mean(((c[2*l:]-2*c[l:-l]+c[:-2*l])/l)**2) for l in L])
    A = (square(2*L)-4*square(L))/L[:,None]**2
    scale = y+.05*y.mean()+eps**2
    A = A/scale[:,None]
    norm = np.linalg.norm(A,axis=0)
    A /= norm
    G = A.T@A+.01*np.eye(len(norm))
    b = A.T@(y/scale)
    # projected gradient with momentum
    u = v = np.zeros(len(b))
    for _ in range(48):
        w = np.maximum(0,v+(b-G@v)/len(b))
        v,u = w+.75*(w-u),w
    def S(d):
        return square(d)@(u/norm)
    # Covariance of nested means, anchored at longest mean
    a = S(W)
    K = -(a[:,None]+a-S(abs(W[:,None]-W)))/(2*np.outer(W,W))
    K = K[:-1,:-1]-K[-1,:-1]-K[:-1,-1:]+K[-1,-1]
    d = h[:,None]-1
    C = -(S(d+W+1)-S(d+W)-S(d+1)+S(d))/(2*W)
    rhs = C[:,:-1]-C[:,-1:]-(-((a[:-1]+a[-1]-S(W[-1]-W[:-1]))/(2*W[:-1]*W[-1]))+a[-1]/W[-1]**2)
    return np.linalg.solve(K+np.eye(len(K))*(eps**2+.001*K[0,0]),rhs.T).T.cumsum(1)


def holt(x,H,p):
    n = len(x)
    season = 0
    ratio = False
    if p>1 and n>=2*p:
        ratio = x.min()>eps*x.max()
        level = np.maximum(smooth(x,p),x.min())
        r = n//p
        d = (x/level-1 if ratio else x-level)[-r*p:].reshape(r,p)
        s = np.median(d,0)
        s *= max(0,1-np.mean((d-s)**2)/(r*np.mean(s*s)+eps**2))
        a = s[np.arange(-n,H)%p]
        season = a[n:]
        x = x/(1+a[:n]) if ratio else x-a[:n]
    alpha,beta,phi = np.indices((6,4,4)).reshape(3,-1)
    alpha = np.array([.06,.18,.35,.55,.8,1])[alpha]
    beta = np.array([0,.04,.2,.6])[beta]
    phi = np.array([.8,.93,.98,1])[phi]
    step = np.cumsum(phi[:,None]**np.arange(1,max(H,n)+1),1)
    l,b = x[0],0
    loss = np.zeros(len(alpha))
    for i in range(1,n):
        e = x[i]-l-b*phi
        l,b = l+b*phi+alpha*e,b*phi+alpha*beta*e
        if i < n-1 and (n-i-2)%max(1,n//40)==0:
            j = min(H,n-i-1)
            idx = np.arange(0,j,max(1,(j+7)//8))
            loss += abs(x[i+1+idx]-l[:,None]-b[:,None]*step[:,idx]).mean(1)
    w = ((np.min(loss)+eps)/(loss+eps))**6
    y = (w/w.sum())@(l[:,None]+b[:,None]*step[:,:H])
    return y*(1+season) if ratio else y+season


def analog(x,p,H):
    r = min(56,len(x)//p)
    a = x[-r*p:].reshape(r,p)
    d = a-a.mean(1,keepdims=True)
    lag = np.r_[1:15,21,28]
    lag = lag[lag<=r]
    cost = np.array([abs(d[i:]-d[:-i]).mean(0) if i<r else abs(d).mean(0) for i in range(1,8)])
    cost = circ(cost,1+2*(p//24))
    cost += .35*cost.mean(0)+eps
    j = np.arange((H+p-1)//p)
    # For distant targets reuse the pool of historical days
    w = cost[(lag[:,None]+j%7-1)%7]**-4
    v = d[-lag]
    order = v.argsort(0)
    w = np.take_along_axis(w,order[:,None],axis=0)
    c = (w/w.sum(0)).cumsum(0).clip(.25,.75)
    return (2*np.diff(c,axis=0,prepend=.25)*np.sort(v,0)[:,None]).sum(0).ravel()[:H]


def distribution(x,p,H):
    r = min(28,len(x)//p)
    a = x[-r*p:].reshape(r,p)
    mid = np.median(a,0)
    spread = circ(abs(a-mid).mean(0),1+2*(p//32))
    vol = (r*spread/(spread.mean()+eps)+4)/(r+4)
    vol /= vol.mean()
    if p >= 12:
        samples = np.stack((np.roll(a,1,1),a,np.roll(a,-1,1)),1)
    else:
        samples = a[:,None]
    def quant(s):
        a = np.sort(s.reshape(-1,p),axis=0)
        i = Q*(len(a)-1)
        lo = i.astype(int)
        return a[lo]+(i-lo)[:,None]*(a[np.ceil(i).astype(int)]-a[lo])
    return vol,quant(samples)[:,np.arange(H)%p],quant(samples[:r//2]),(r-r//2)*p


def forecast(y,H,m,freq):
    n = len(y)
    valid = np.isfinite(y)
    loc = np.flatnonzero(valid)
    obs = y[loc]
    low,high = obs.min(),obs.max()
    positive = low>=0
    scale = np.quantile(abs(obs[obs!=0]),.75)
    raw = (obs/scale).clip(-1e8,1e8)
    a,b = np.quantile(raw,[.05,.95])
    compress = positive and len(obs)>=80 and b>1.5*a
    if compress:
        raw = np.arcsinh(raw)
    # Nearest observed level before seasonal imputation
    i = np.arange(n)
    j = np.searchsorted(loc,i).clip(1,len(loc)-1)
    x = raw[j-(i-loc[j-1]<loc[j]-i).astype(int)]
    day = {'10S':8352,'5T':288,'15T':96,'H':24,'D':1}.get(freq,0)
    extra = {'D':(7,365),'W':(52,),'M':(12,),'Q':(4,)}.get(freq,(day,day*7))
    if freq == '10S':
        extra = (6,360,day)
    periods = sorted(p for p in set((m,)+extra) if 2<=p<=n//2)
    p = day if day>1 and day in periods else (periods[0] if periods else 1)
    if p>1:
        clean(x,p,valid)
    # Suppress isolated numeric extremes even when no season can be estimated.
    if n>=5:
        lo,hi = np.quantile(x,[.1,.9])
        margin = 20*(hi-lo)
        if margin>eps:
            extreme = (x<lo-margin)|(x>hi+margin)
            isolated = extreme[1:-1]&~extreme[2:]&~extreme[:-2]
            x[1:-1][isolated] = x[1:-1][isolated].clip(lo-margin,hi+margin)
    original = x.copy()
    h = np.arange(1,H+1)
    grid = np.arange(-n,H)
    season = np.zeros(n+H)
    for period in periods:
        u = template(x,period)[grid%period]
        x -= u[:n]
        season += u
        if period == p:
            daily = u
    first = season.copy()
    if n>=180:
        wave = waves(x,H)
        if not np.isscalar(wave):
            x -= wave[:n]
            season += wave
    def gap(l):
        if l>=n: return gap(n-1)
        return np.mean(abs(x[l:]-x[:-l]))+eps
    l = min(max(1,n//5),H)
    ratio = np.mean([gap(2*t)/gap(t) for t in {l,max(1,l//2),max(1,l//4)}])
    drift = np.clip((ratio-1.04)/.36,0,1)
    noise = np.clip((gap(1)/gap(min(13,n-1))-.25)/.75,0,1)
    short = max(0,1-n/120)
    drift += short*(1-drift)*.7
    noise *= 1-short
    block = p if p>1 else 5
    W = np.array([3**k for k in range(10) if 3**k<.8*n]+[n])
    cs = np.r_[0,x.cumsum()]
    cr = np.r_[0,robust(x,block,drift).cumsum()]
    lags = [s for s in periods if s<=n//3][:2]
    # Non-leaking lagged residuals relative to the preceding full cycle
    def features(t,d):
        size = np.minimum(t[:,None],W)
        start = t[:,None]-size
        av = np.where(W<=block,cs[t,None]-cs[start],cr[t,None]-cr[start])/size
        out = [av[:,:-1]-av[:,1:]]
        for s in lags:
            k = t+(d-1)%s-s
            out.append((x[k]-(cs[t]-cs[t-s])/s)[:,None])
        return av[:,-1],np.hstack(out)
    base,F = features(np.full(H,n),h)
    knots = np.unique(np.rint(np.geomspace(1,H, min(7,2+int(np.log2(H))))).astype(int))
    far = np.clip((n-200)/200,0,1)
    if far:
        stat = theory(x,W,knots)
    vol = np.ones(p)
    direct = n>=5*p
    if direct:
        long_shape = season-daily if p>1 else season
        vol,emp,test,span = distribution(original-long_shape[:n],p,H)
        emp += long_shape[n:]
    start = max(1,max(lags,default=1),min(n//5,block))
    targets = loc[loc>=start]
    if len(targets)==0:
        return np.full((9,H),obs[-1])
    # Stratified targets, with higher density near the end
    if len(targets)>352:
        z = (np.arange(352)+.5)/352
        targets = targets[((1.5*z-.5*z*z)*len(targets)).astype(int)]
    w = W[:-1]
    widths = np.concatenate((w,lags))
    k = knots[:,None]
    jitter = .72+.62*((targets*.618034)%1)
    d = np.maximum(1,np.rint(k*jitter).astype(int))
    d = np.minimum(d,targets-start+1)
    t = targets-d+1
    b0,X = features(t.ravel(),d.ravel())
    X = X.reshape(*t.shape,-1)
    Y = x[targets]-b0.reshape(t.shape)
    prior = np.zeros((len(k),len(widths)))
    prior[:,:len(w)] = (drift+(1-drift)*np.exp(-k/(2.5*w))*n/(n+2*w))*(1-noise/np.sqrt(w))
    e = Y-(X@prior[:,:,None])[...,0]
    s = np.mean(abs(e),axis=1,keepdims=True)+eps
    wt = np.minimum(1,2*s/(abs(e)+eps))
    A = X.transpose(0,2,1)*wt[:,None,:]
    G = A@X
    # Ridge increases as overlapping targets become less independent
    r = len(targets)
    diag = np.arange(len(widths))
    penalty = (G[:,diag,diag]+r*s*s*.15)*(8*np.sqrt(np.minimum(widths,k))/n+6/r)
    G[:,diag,diag] += penalty+eps**2
    delta = np.linalg.solve(G,A@e[:,:,None])[...,0]
    coef = prior+delta.clip(-.8,.8)*(1-short)
    if far:
        coef[:,:len(w)] += far*k/(k+n/4)*(stat-coef[:,:len(w)])
    err = Y-(X@coef[:,:,None])[...,0]
    sigma = vol[(targets-n)%p]
    # Forecast local volatility from changes known at the origin.
    width = min(max(block,24),n//4)
    future_scale = 1
    if width>=12:
        changes = abs(np.diff(x))
        typical = changes.mean()+eps
        path = np.concatenate(([0.,0.],changes.clip(max=5*typical).cumsum()))
        avg = path[-1]/(n-1)
        def relative(origin,lead):
            size = np.minimum(width,origin-1)
            local = (path[origin]-path[origin-size])/np.maximum(size,1)
            factor = ((local-avg)/(avg+eps)).clip(-.75,2)
            return 1+.5*factor*np.exp(-lead/(2*width))
        sigma = sigma*relative(t,k)
        future_scale = relative(n,h)
    else:
        sigma = np.broadcast_to(sigma,t.shape)
    norm = np.sort(err/sigma,axis=1)
    idx = Q*(r-1)
    lo = idx.astype(int)
    qt = norm[:,lo]+(idx-lo)*(norm[:,np.ceil(idx).astype(int)]-norm[:,lo])
    center = qt[:,4:5]
    inflation = np.sqrt(1+min(.6,(sum(periods)+len(widths))/n+6/r))
    expand = 1+drift*(np.sqrt(np.clip(3*k/n,1,9))-1)
    errors = (qt-center)*inflation*expand+center*(1-short)
    weights = np.zeros(len(k))
    if direct:
        mask = targets>=n-span
        if mask.any():
            ii = targets[mask]
            diff = original[ii]-long_shape[ii]-test[:,(ii-n)%p]
            alt = np.mean(np.maximum(Q[:,None]*diff,(Q[:,None]-1)*diff))
            diff = err[:,mask,None]-errors[:,None,:]*sigma[:,mask,None]
            main = np.mean(np.maximum(Q*diff,(Q-1)*diff),axis=(1,2))
            weights = np.clip(.4+2*(main-alt)/(main+alt+eps),0,.8)*(1-drift*.75)
    def interp(values):
        return np.array([np.interp(h,knots,row) for row in values.T])
    mu = base+(F*interp(coef).T).sum(1)+season[n:]
    if day>1 and n>=14*day and day*7 in periods:
        shape = analog(original,day,H)
        week = first[n:]-daily[n:]
        avg = np.pad(week,(0,-H%day),mode='edge').reshape(-1,day).mean(1)
        mu += .4*(shape-first[n:]+avg.repeat(day)[:H])
    quantiles = interp(errors)
    pred = mu+quantiles*vol[(h-1)%p]*future_scale
    if len(obs)<10:
        # With very few observations there may be only one backtest error.
        spread = np.median(abs(np.diff(raw)))
        normal = np.array([-1.282,-.842,-.524,-.253,0,.253,.524,.842,1.282])
        fallback = pred[4]+normal[:,None]*spread*np.sqrt(np.minimum(h,4))
        pred += (10-len(obs))/8*(fallback-pred)
    if direct:
        pred += np.interp(h,knots,weights)*(emp-pred)
    if compress:
        pred = np.sinh(pred.clip(0,raw.max()+.7))
    if n<250:
        ref = holt(np.sinh(original) if compress else original,H,p)
        pred += .4*min(1,(250-n)/100)*(ref-pred[4])
    if positive:
        pred = np.maximum(pred,0)
    return pred*scale


def predict(y,H,m,freq):
    y = np.asarray(y,dtype=float)
    loc = np.flatnonzero(np.isfinite(y))
    if not loc.size:
        return np.zeros((9,H))
    obs = y[loc]
    if obs.min()==obs.max():
        return np.full((9,H),obs[0])
    with np.errstate(all='ignore'):
        try:
            gap = len(y)-1-loc[-1]
            v = forecast(y[loc[0]:loc[-1]+1],H+min(gap,900),int(m),freq)[:,-H:]
            return np.maximum.accumulate(np.nan_to_num(v,nan=obs[-1]),axis=0)
        except (np.linalg.LinAlgError,FloatingPointError):
            return np.repeat(np.sort(obs)[np.rint(Q*(len(obs)-1)).astype(int),None],H,axis=1)
