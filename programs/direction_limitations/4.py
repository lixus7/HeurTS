import numpy as np
from functools import lru_cache
from scipy.linalg.lapack import sposv
from scipy.fft import rfft,irfft,next_fast_len
from scipy.ndimage import uniform_filter1d

Q = np.arange(1,10)*.1
eps = 1e-12

def periods(freq,m,n):
    f = freq.upper()
    unit = f.lstrip('0123456789')
    step = max(1,int(f[:len(f)-len(unit)] or 1))
    day = dict(S=86400,T=1440,MIN=1440,H=24,D=1).get(unit)
    if day:
        ps = [day,7*day,365*day]
        if day>1440:
            ps.insert(0,day//24)
    else:
        ps = [dict(W=52,M=12,MS=12,Q=4,A=1).get(unit,1)]
    return sorted({int(m)} | {round(p/step) for p in ps
                               if 1 < round(p/step) <= n//3})

def quant(a):
    s = np.sort(a,axis=-1)
    t = Q*(s.shape[-1]-1)
    i = t.astype(int)
    return s[...,i]+(s[...,np.minimum(i+1,s.shape[-1]-1)]-s[...,i])*(t-i)

def holt(x,H,p):
    n = len(x)
    k = n//p
    mult = x.min()>eps
    if k>=3 and p>1:
        base = uniform_filter1d(x,p,mode='nearest')
        z = (x/base-1 if mult else x-base)[:k*p].reshape(k,p)
        pat = np.median(z,axis=0)
        a = pat@pat
        pat *= a/(a+np.mean((z-pat)**2)*p/k+eps**2)
        s = pat[np.arange(n+H)%p]
        x = x/(1+s[:n]) if mult else x-s[:n]
    else:
        s = np.zeros(n+H)
    a,b,d = np.indices((5,4,5)).reshape(3,-1)
    a = np.array([.1,.3,.55,.8,1])[a]
    b = np.array([0,.03,.15,.5])[b]
    d = np.array([.6,.85,.94,.98,1])[d]
    l = np.empty((n,len(d)))
    v = np.empty_like(l)
    l[0],v[0] = x[0],0
    for i in range(1,n):
        u = v[i-1]*d
        e = x[i]-l[i-1]-u
        l[i] = x[i]+(a-1)*e
        v[i] = u+b*a*e
    g = np.cumprod(np.broadcast_to(d,(H,len(d))),axis=0).cumsum(0)
    j = np.arange(1,513)
    h = (j*.618034%1*min(H,n//2)).astype(int)
    t = ((n-1-h)*(j*.414214%1)**.6).astype(int)
    loss = abs(l[t]+g[h]*v[t]-x[t+h+1,None]).mean(0)
    w = ((loss.min()+eps)/(loss+eps))**8
    y = (l[-1]+g*v[-1])@(w/w.sum())
    return y*(1+s[n:]) if mult else y+s[n:]

# The three copies train on the right half, left half and full history.
def season(z,p,t):
    L,_,n = z.shape
    m = n//2
    k = m//p
    a = np.stack((z[:,0,m:m+k*p],z[:,1,m-k*p:m]),1)
    mat = a.reshape(L,2,k,p)
    if k<=2:
        v = .5*abs(mat[:,:,0]-mat[:,:,-1])
    else:
        s = np.sort(mat,axis=2)
        med = .5*(s[:,:,k//2]+s[:,:,(k-1)//2])
        v = abs(mat-med[:,:,None]).mean(2)
    spread = np.concatenate((v,v.mean(1,keepdims=True)),1)
    a -= uniform_filter1d(a,p,axis=-1,mode='nearest')
    f = rfft(mat,axis=3)
    u = f.mean(2)
    u[...,0] = 0
    power = (abs(f)**2).mean(2)
    u = np.concatenate((u,u.mean(1,keepdims=True)),1)
    power = np.concatenate((power,power.mean(1,keepdims=True)),1)
    # Group Fourier coefficients to estimate reliability by frequency.
    j = [i for i in (0,1,3,9,33) if i<u.shape[-1]]
    r = np.add.reduceat(abs(u)**2,j,axis=2)
    d = np.add.reduceat(power,j,axis=2)-r
    g = (1-d/(r*np.array([k-1,k-1,2*k-1])[:,None]+eps**2)).clip(0,1)
    u *= g[...,np.searchsorted(j,np.arange(u.shape[-1]),'right')-1]
    pat = irfft(u,n=p)
    if k<3:
        pat[:,:2] = 0
        spread[:,:2] = 0
        if k==1:
            pat[:,2] = 0
    curve = pat.take((np.arange(n)-m)%p,axis=2)
    z -= curve
    return pat,join(spread,t,p,m)

def join(a,t,p,m):
    return np.concatenate([a[:,i,(v-m)%p] for i,v in enumerate(t)],1)

@lru_cache(16)
def design(n,H,ps,residual):
    o,h,t,N,bins = grid_for(n,H)
    m = n//2
    if residual:
        lag = np.unique(np.concatenate((np.arange(16),np.geomspace(16,min(m-1,max(64,3*ps[0])),12).astype(int))))
    else:
        lag = np.unique(np.concatenate([np.arange(40)]+[
            (p*np.arange(1,4)[:,None]+np.arange(-2,3)).ravel() for p in ps]))
        lag = lag[(lag>=0)&(lag<m)]
    dist = abs(lag[:,None]-lag)
    u,inv = np.unique(h[:N],return_inverse=True)
    steps = lag+u[:,None]
    ix = (o[:2*N,None]-1-lag).clip(min=0).reshape(2,N,len(lag))
    ix[1] += n
    return lag,dist,steps,inv,ix,h[2*N:,None]+lag

def ar(x,H,ps,residual):
    L,_,n = x.shape
    m = n//2
    lag,dist,steps,inv,ix,steps_full = design(n,H,ps,residual)
    K,N = len(lag),len(inv)
    # Compute linear autocovariances only through the last needed lag.
    def cov(a,last):
        mu = a.mean(-1,keepdims=True)
        size = next_fast_len(a.shape[-1]+last,real=True)
        z = (a-mu).astype('f')
        c = irfft(abs(rfft(z,size))**2,size)[...,:last+1]
        c /= c[...,:1]+eps**2
        c[...,0] += .002
        return c,mu
    c,mu = cov(np.stack((x[:,0,-m:],x[:,1,:m]),1),int(steps[-1,-1]))
    A = c.take(dist,axis=2)
    rhs = np.ones((L,2,len(steps)+1,K),'f')
    rhs[:,:,:-1] = c.take(steps,axis=2)
    for a,b in zip(A.reshape(-1,K,K),rhs.reshape(-1,len(steps)+1,K)):
        b[:] = sposv(a.T,b.T,overwrite_a=1,overwrite_b=1)[1].T
    r = rhs[:,:,-1]
    v = rhs.take(inv,axis=2)
    X = (x.reshape(L,-1).take(ix,axis=1)-mu[...,None]).astype('f')
    y = np.einsum('ijkl,ijkl->ijk',X,v)+mu
    level = np.einsum('ijkl,ijl->ijk',X,r)/r.sum(-1,keepdims=True)
    w = y+(1-v.sum(-1))*level
    # For the future solve against the observed vector instead of H columns.
    c,mu = cov(x[:,2],int(steps_full[-1,-1]))
    A = c.take(dist,axis=1)
    rhs = np.ones((L,2,K),'f')
    rhs[:,0] = x[:,2,n-1-lag]-mu
    for a,b in zip(A,rhs):
        b[:] = sposv(a.T,b.T,overwrite_a=1,overwrite_b=1)[1].T
    C = c.take(steps_full,axis=1)
    f = C@rhs.transpose(0,2,1)
    base = f[:,:,0]+mu
    adj = (1-f[:,:,1])*(rhs[:,0].sum(1)/rhs[:,1].sum(1))[:,None]
    return (np.hstack((y.reshape(L,-1),base)),
            np.hstack((w.reshape(L,-1),base+adj)))

def phase(x,p,t,shift):
    L,n = x.shape
    m = n//2
    forecasts = []
    for i,end in enumerate((m,n)):
        k = min(28,end//p)
        a = np.arange(end-k*p,end)
        z = x[:,a].copy()
        y = np.zeros((L,len(t[i+1])))
        for r,s in shift:
            z -= s[:,i+1,(a-m)%r]
            y += s[:,i+1,(t[i+1]-m)%r]
        mat = z.reshape(L,k,p).transpose(0,2,1)
        if p>2:
            mat = np.concatenate((mat,mat[:,np.arange(-1,p-1)],mat[:,(np.arange(p)+1)%p]),2)
        forecasts.append(quant(mat)[:,(t[i+1]-end)%p]+y[...,None])
    return forecasts

def weights(E,w,n):
    # Entropy-regularized absolute loss on the simplex.
    loss = w[:,None,:]@abs(E)
    rel = loss[:,0]+eps
    rel /= rel.min(1,keepdims=True)
    reg = .16+100/n
    prior = -np.log(rel)*min(4,1/reg)
    score = prior
    for i in range(4):
        a = np.exp(score-score.max(1,keepdims=True))
        r = (E@a[:,:,None])[:,:,0]
        grad = ((w*np.sign(r))[:,None,:]@E)[:,0]/(loss[:,0]+eps)
        score = prior+(score-prior-.8*grad)/(1+.8*reg)
    a = np.exp(score-score.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True)

# Compare phase variation with the sampling noise of the phase mean.
def repeats(x,p):
    k = len(x)//p
    z = x[-k*p:]
    a = (z-uniform_filter1d(z,p,mode='nearest')).reshape(k,p)
    for mat in (a,abs(a)):
        u = mat.mean(0)
        noise = np.square(mat-u).sum()/(k-1)
        u -= u.mean()
        if k*(u@u) > (1+3/np.sqrt(p))*noise:
            return True
    return False

def seasonal_stats(x,o,h,p):
    j = o-1-(-h)%p
    idx = j[:,None]-np.arange(7)*p
    hist = x.take(np.maximum(0,idx),axis=1)
    if idx.min()>=0:
        return hist[:,:,0],np.sort(hist,axis=2)[:,:,3],hist[:,:,:3].mean(2)
    absent = j<0
    hist[:,absent,0] = x[:,o[absent]-1]
    missing = idx<0
    missing[:,0] = False
    count = 7-missing.sum(1)
    hist[:,missing] = 0
    mean = hist[:,:,:3].sum(2)/np.minimum(count,3)
    hist[:,missing] = np.inf
    r = np.arange(len(j))
    s = np.sort(hist,axis=2)
    med = (s[:,r,(count-1)//2]+s[:,r,count//2])*.5
    return hist[:,:,0],med,mean

def route(x,H,periods,good):
    L,n = x.shape
    m = n//2
    o,h,t,N,bins = grid_for(n,H)
    B = N//R
    ps = tuple(p for p in periods if repeats(x[0],p))
    def avg(c,k):
        j = np.maximum(0,o-k)
        return (c.take(o,1)-c.take(j,1))/(o-j)
    c = np.zeros((L,n+1))
    c[:,1:] = abs(np.diff(x,prepend=x[:,:1],axis=1)).cumsum(1)
    var = [avg(c,24)]
    c[:,1:] = x.cumsum(1)
    f,s = avg(c,5),avg(c,24)
    cand = [x[:,o-1],f,s,avg(c,128),f+(f-s)*((h+2)/(h+16)*2)]
    # Local linear projection using the centres of adjacent windows.
    k = max(2,min(n//8,ps[0] if ps else 24))
    level = avg(c,k)
    cand.append(level+(level-avg(c,2*k))*(1+(2*h-1)/k).clip(max=6))
    if np.count_nonzero(x[0]==0)>.1*n:
        cand.append(np.zeros_like(f))
    z = np.broadcast_to(x[:,None],(L,3,n))
    if n>=60:
        cand.extend(ar(z,H,ps,False))
    shift = []
    if ps:
        z = z.copy()
        shape = 0
        for p in ps:
            prev,med,seas = seasonal_stats(x,o,h,p)
            cand.extend((prev,med,seas,seas+avg(c,p)-avg(c,3*p)))
            pat,spread = season(z,p,t)
            var.append(spread)
            shape = shape+join(pat,t,p,m)
            if p!=periods[0]:
                shift.append((p,pat))
        if n>=60:
            cand.extend(v+shape for v in ar(z,H,ps,True))
    def blocks(a):
        return a[...,:2*N].reshape(-1,2,B,R).transpose(0,2,1,3).reshape(-1,2*R)
    Y = blocks(x[:,np.concatenate(t[:2])])
    w = blocks(good[np.concatenate(t[:2])]).astype(float)+.01
    w = np.tile(w/w.sum(1,keepdims=True),(L,1))
    A = np.array(cand)
    E = blocks(A).reshape(len(A),L*B,2*R).transpose(1,2,0)-Y[:,:,None]
    mix = weights(E,w,n)
    err = -(E@mix[:,:,None])[:,:,0]
    def expand(a):
        z = a.reshape(L,B,-1)
        i,j,f = bins
        return z.take(i,1)*(1-f)+z.take(j,1)*f
    pred = np.einsum('klh,lhk->lh',A[:,:,2*N:],expand(mix))
    bias = np.sort(err)[:,R-1:R+1].mean(1,keepdims=True)
    e = err-bias
    V = np.stack([blocks(c) for c in var]+[abs(Y-err)],axis=2)
    scale = V.mean(1,keepdims=True)+eps
    V = (V/scale-1).clip(-1,4)
    u = abs(e)
    u = (u/(u.mean(1,keepdims=True)+eps)-1).clip(-1,4)
    D = V.transpose(0,2,1)
    coef = np.linalg.solve(D@V+.25*R*np.eye(len(var)+1),D@u[:,:,None]).clip(0,1)
    width = (1+(V@coef)[:,:,0]).clip(.2,5)
    vf = np.stack([v[:,2*N:] for v in var]+[abs(pred)],axis=2)/expand(scale)-1
    wf = (1+(vf*expand(coef)).sum(2)).clip(.2,5)
    q = quant(e/width)
    q -= q[:,4:5]
    out = pred[...,None]+expand(bias)+wf[...,None]*expand(q)
    p = (periods or [1])[0]
    if n>=5*p:
        test,future = phase(x,p,t,shift)
        # Calibrate the competing distribution on the early targets.
        ew = w[:,:R]/w[:,:R].sum(1,keepdims=True)
        early = weights(E[:,:R],ew,n)
        residual = -(E@early[:,:,None])[:,:,0]
        main = quant(residual[:,:R]/width[:,:R])[:,None]*width[:,R:,None]
        alt = test.reshape(L*B,R,9)
        def loss(d):
            return (np.maximum(d*Q,d*(Q-1)).mean(2)*w[:,R:]).sum(1)+eps
        ratio = loss(Y[:,R:,None]-alt)/loss(residual[:,R:,None]-main)
        blend = .8/(1+ratio**8)
        out += expand(blend)*(future-out)
    return out.transpose(0,2,1)

def edges_for(H):
    return np.unique(np.geomspace(1,H+1,8).round().astype(int))

R = 30

@lru_cache(16)
def grid_for(n,H):
    edges = edges_for(H)
    B = len(edges)-1
    j = np.arange(2*B*R).reshape(2,B,R)
    h = edges[:-1,None]+((j%6+.5)*np.diff(edges)[:,None]/6).astype(int)
    h = h.clip(max=n//3)
    lower = max(1,n//8)
    o = lower+((j*.618034+.5)%1*(n//2+1-h-lower)).astype(int)
    o[1] += n//2
    o = np.r_[o.ravel(),np.full(H,n)]
    h = np.r_[h.ravel(),np.arange(1,H+1)]
    N = B*R
    t = o+h-1
    centres = (edges[:-1]+edges[1:]-1)*.5
    pos = np.interp(h[2*N:],centres,np.arange(B))
    lo = pos.astype(int)
    bins = lo,np.minimum(lo+1,B-1),(pos-lo)[:,None]
    return o,h,(t[:N],t[N:2*N],t[2*N:]),N,bins

def predict(y,H,m,freq):
    y = np.asarray(y,dtype=float)
    good = np.isfinite(y)
    a = y[good]
    if not len(a):
        return np.zeros((9,H))
    if a.max()==a.min():
        return np.full((9,H),a[0])
    n = len(y)
    mag = abs(a)
    scale = mag.max()
    if len(a)>=12:
        j = len(a)-1-max(1,len(a)//100)
        ref = np.partition(mag,j)[j]
        if 0<ref<scale/10:
            scale = 10*ref
            a = a.clip(-scale,scale)
    x = a/scale if len(a)==n else np.interp(np.arange(n),np.flatnonzero(good),a/scale)
    ps = [p for p in periods(freq,m,n) if p>1 and 3*p<=n]
    if n<8:
        out = (.5*x[-1]+.5*quant(x))[:,None]+np.zeros(H)
    else:
        z = x[None,:]
        if n>=200 and x.min()>=0 and (a==0).mean()<.2:
            c = max(eps,.1*np.median(x))
            z = np.stack((x,np.log1p(x/c)))
        pred = route(z,H,ps,good)
        out = pred[0]
        if len(z)==2:
            out = (out+c*np.expm1(pred[1].clip(max=np.log1p(4/c))))*.5
        if n<250:
            anchor = holt(x,H,(ps or [1])[0])
            out += min(.4,(250-n)*.004)*(anchor-out[4])
    span = x.max()-x.min()
    low = x.min()-2*span if x.min()<0 else 0.
    high = x.max()+2*span if x.max()>0 else 0.
    with np.errstate(over='ignore'):
        out = np.nan_to_num(out.clip(low,high)*scale)
    return np.maximum.accumulate(out,axis=0)

