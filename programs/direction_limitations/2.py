import numpy as np
from scipy import fft
from functools import lru_cache

Q = np.arange(1,10)[:,None]/10
E = 1e-30


def quant(a):
    b = np.sort(a,axis=-1).T
    j = Q*(a.shape[-1]-1)
    i = j[:,0].astype(int)
    return b[i]+(j-i[:,None])*(b[i+1]-b[i])


def periods(n, m, freq):
    f = freq.upper()
    k = int(''.join(filter(str.isdigit, f)) or 1)
    u = f.lstrip('0123456789').split('-')[0]
    day = {'S':86400, 'T':1440, 'MIN':1440, 'H':24}.get(u, 0)
    a = [int(m)]
    if day:
        a += [round(day/k), round(7*day/k)]
        if day/k > n/3:
            a += [round(day/(24*k))]
    elif u == 'D':
        a += [7, 365]
    elif u in ('W','M','MS','ME','Q','QE'):
        a += [52 if u == 'W' else 12 if u[0] == 'M' else 4]
    viable = list(dict.fromkeys(p for p in a if 1 < p <= n//3))
    return sorted(viable[:2])


def center(x,p):
    r = p//2
    s = np.empty((*x.shape[:-1],x.shape[-1]+2*r+1))
    s[...,0] = 0
    s[...,1:r+1] = x[...,:1]
    s[...,r+1:-r] = x
    s[...,-r:] = x[...,-1:]
    s.cumsum(-1,out=s)
    z = s[...,p:]-s[...,:-p]
    if p%2 == 0:
        z = (z[...,1:]+z[...,:-1])*.5
    return z/p


def shape(x,p):
    # Train on left, right, and both, reusing the cycle transforms.
    d,n = x.shape
    m = n//2
    k = m//p
    folds = k>=3
    if folds:
        start = m-k*p
        a = x[:,start:m+k*p].reshape(d,2,k*p)
    else:
        k = n//p
        start = n-k*p
        a = x[:,None,start:]
    z = (a-center(a,p)).reshape(d,-1,k,p)
    f = fft.rfft(z)
    f[...,0] = 0
    g = f.mean(2)
    w = (abs(f)**2).mean(2)
    a = a.reshape(d,-1,k,p)
    b = np.sort(a,axis=2)
    dev = abs(a-.5*(b[:,:,k//2]+b[:,:,(k-1)//2])[:,:,None]).mean(2)
    if folds:
        g = np.concatenate((g,g.mean(1,keepdims=True)),1)
        w = np.concatenate((w,w.mean(1,keepdims=True)),1)
        dev = np.concatenate((dev,dev.mean(1,keepdims=True)),1)
        k = k*np.array([1,1,2])[:,None]
    i = [j for j in (0,2,5,17) if j<g.shape[-1]]
    v = np.add.reduceat(abs(g)**2,i,axis=-1)
    w = np.add.reduceat(w,i,axis=-1)
    gain = np.maximum(0,(k*v-w)/((k-1)*v+E))
    h = np.searchsorted([1,4,16],np.arange(g.shape[-1]))
    s = fft.irfft(g*gain[...,h],n=p)
    if not folds:
        s = np.concatenate((np.zeros((d,2,p)),s),1)
        dev = np.concatenate((np.zeros((d,2,p)),dev),1)
    return s,dev,start


def cov(x,limit):
    n = x.shape[-1]
    mu = x.mean(-1,keepdims=True)
    l = 2*fft.next_fast_len((n+min(n,limit)+1)//2,real=True)
    f = fft.rfft(x-mu,l)
    c = fft.irfft(f.real**2+f.imag**2)
    c[...,0] = c[...,0]*1.003+E
    c[...,n:] = 0
    return c,mu


def ar(x,o,h,design,fid,steps,j,N):
    lag,dist,index = design
    d,_,n = x.shape
    m = n//2
    right = int(x.shape[1]>1)
    halves = np.stack((x[:,0,:m],x[:,right,n-m:]),1)
    c,mu = cov(halves,lag[-1]+steps[-1])
    rhs = np.empty((d,2,lag.size,steps.size+1))
    rhs[...,:-1] = c.take(index,axis=-1)
    rhs[...,-1] = 1
    w = np.linalg.solve(c.take(dist,axis=-1),rhs)
    z = w[...,-1]
    w = w[...,:-1]
    adj = (1-w.sum(2))/z.sum(2,keepdims=True)
    f = fid[:N]
    idx = (o[:N]+(n*f if x.shape[1]>1 else 0))[:,None]-lag
    v = x.reshape(d,-1).take(idx,1)-mu[:,f]
    pred = np.empty((2,d,len(o)))
    weights = w.swapaxes(2,3).reshape(d,-1,len(lag)).take(f*len(steps)+j,1)
    pred[0,:,:N] = mu[:,f,0]+np.einsum('dij,dij->di',v,weights)
    pred[1,:,:N] = pred[0,:,:N]+np.einsum('dij,dij->di',v,z.take(f,1))*adj[:,f,j]

    # Future horizons share the same lag vector. Solve on the left.
    c,mu = cov(x[:,-1],lag[-1]+len(o)-N)
    v = x[:,-1,n-1-lag]-mu
    sol = np.linalg.solve(c.take(dist,axis=-1),np.stack((v,np.ones_like(v)),2))
    H = len(o)-N
    if H+lag[-1]>=c.shape[-1]:
        c = np.pad(c,((0,0),(0,H)))
    rhs = np.lib.stride_tricks.sliding_window_view(c[:,1:],H,axis=1)[:,lag]
    u = sol.transpose(0,2,1)@rhs
    pred[0,:,N:] = mu+u[:,0]
    pred[1,:,N:] = pred[0,:,N:]+(1-u[:,1])*(sol[:,:,0].sum(1)/sol[:,:,1].sum(1))[:,None]
    return pred


def phase(x,p,end,k,t,s):
    d = x.shape[0]
    a = np.arange(end-k*p,end)
    v = (x[:,end-k*p:end]-s.take(a%s.shape[1],axis=1)).reshape(d,k,p)
    if p>1:
        v = v.take((np.arange(p)[:,None]+[-1,0,1])%p,axis=2).transpose(0,2,1,3)
    else:
        v = v[:,None]
    q = quant(v.reshape(d*p,-1)).reshape(9,d,p)
    return q.take((t-end)%p,axis=2)+s[:,t%s.shape[1]]


def grid(n, H, p, k, good):
    edges = np.unique(np.rint((H+1)**(np.arange(7)/6)).astype(int))
    band = np.searchsorted(edges[1:], np.arange(1,H+1), side='right')
    r = 48
    i = np.arange(r)
    step = edges[:-1,None] + (np.diff(edges)[:,None]*(i%8+.5)/8).astype(int)
    end = n-k//2*p if k>=5 else n
    # Keep at least one usable origin before the phase holdout.
    h = np.minimum(step,max(1,min(n//3,end-n//4-1))).ravel()
    first = h+n//4
    u = (np.arange(h.size)*.61803398875+.5)%1
    def sample(lower,mask=None):
        if mask is None:
            return lower+((n-lower)*u).astype(int)
        ids = np.flatnonzero(mask)
        if not ids.size:
            return sample(lower)
        b = ids.searchsorted(lower)
        ix = b+((ids.size-b)*u).astype(int)
        return np.maximum(lower,ids[np.minimum(ix,ids.size-1)])
    if k>=5:
        test = np.tile(i>=32,len(edges)-1)
        valid = sample(np.maximum(first,end),good)[test]
        pool = np.ones(n,bool) if good is None else good.copy()
        pool[valid] = False
        t = sample(first,pool)
        t[test] = valid
    else:
        t = sample(first,good)
    h = np.concatenate((h,np.arange(1,H+1)))
    t = np.concatenate((t,np.arange(n,n+H)))
    return band,r,t,t-h,h


@lru_cache(maxsize=32)
def regular(n,H,ps,k):
    p = ps[0] if ps else 1
    g = grid(n,H,p,k,None)
    if n<60:
        return g,None
    steps,j = np.unique(g[-1][:-H],return_inverse=True)
    lags = set(range(36))
    for a in ps:
        for b in (a,2*a,3*a):
            lags.update(range(b-2,b+3))
    def design(lags):
        lag = np.array(sorted(i for i in lags if 0<=i<=n//4))
        return lag,abs(lag[:,None]-lag),np.minimum(lag[:,None]+steps,n//2)
    sparse = set(range(16))
    sparse.update((16*(n/64)**(np.arange(14)/13)).astype(int))
    return g,(steps,j,design(lags),design(sparse))


def combine(err, prior, n):
    # Entropy regularized absolute loss, averaged mirror descent iterates.
    w = np.broadcast_to(prior, (len(err), len(prior)))
    scale = (abs(err).mean(1)@prior)[:,None]+E
    total = 0
    rate = min(.95, .15 + 18/n)
    z = 0
    inv = 1.8/(scale*err.shape[1])
    for i in range(8):
        g = np.sign(err@w[:,:,None])
        grad = (g.swapaxes(1,2)@err)[:,0]
        z = z*(1-rate) - inv*grad
        w = prior * np.exp(z)
        w /= w.sum(1,keepdims=True)
        total += w
    return total/8


def run(x,H,ps,k,grid,design,zeros):
    d,n = x.shape
    band,r,t,o,h = grid
    N = len(o)-H
    B = N//r
    p = ps[0] if ps else 1
    last = x[:,o]
    cs = np.zeros((d,n+1))
    x.cumsum(1,out=cs[:,1:])
    end_cs = cs.take(o+1,axis=1)
    def avg(w):
        return (end_cs-cs.take(np.maximum(0,o+1-w),axis=1))/np.minimum(w,o+1)
    fast,slow = avg(6),avg(32)
    trend = fast+(fast-slow)*(.23+2*(1-np.exp(-h/26)))
    models = [last,fast,slow,avg(max(96,4*p)),trend]
    prior = [3,2,1,1,1]
    if zeros>=.2:
        models.append(np.zeros_like(last))
        prior.append(3*zeros)
    for a in ps or [1]:
        idx = o-(-h)%a
        past = idx[:,None]-a*np.arange(7)
        if n//4<7*a:
            count = (idx//a+1).clip(1,7)
            past = idx[:,None]-a*(np.arange(7)%count[:,None])
        med = np.sort(x.take(past,axis=1),2)[:,:,3]
        models.extend([np.where(idx<0,last,x[:,idx]),np.where(idx<0,fast,med)])
        prior.extend([2,3])
    vol = np.zeros_like(x)
    abs(np.diff(x)).cumsum(1,out=vol[:,1:])
    features = [(vol.take(o,1)-vol.take(np.maximum(0,o-16),1))/o.clip(1,16)]
    # A replay target in the left half uses estimates from the right.
    fid = (t<n//2).astype(int)
    fid[N:] = 2
    y = x[:,None]
    if n>=60:
        steps,j,lag,sparse = design
        models.extend(ar(y,o,h,lag,fid,steps,j,N))
        prior.extend([2,3])
    long = np.zeros((d,3,1))
    if ps:
        offset = 0
        for a in ps:
            s,v,start = shape(x if a==p else train,a)
            i = (np.arange(n)-start)%a
            it = (t-start)%a
            features.append(v[:,fid,it])
            offset += s[:,fid,it]
            y = y-s.take(i,axis=2)
            if a!=p:
                long = s[:,:,(np.arange(a)-start)%a]
            elif len(ps)>1:
                train = np.concatenate((y[:,0,:n//2],y[:,1,n//2:]),1)
        if n>=60:
            models.extend(ar(y,o,h,sparse,fid,steps,j,N)+offset)
        else:
            models.extend([y[:,fid,o]+offset,slow+offset])
        prior.extend([3,3])
    M = np.stack(models,-1)
    Y = x[:,t[:N]].reshape(d*B,r)
    err = M[:,:N].reshape(d*B,r,-1)-Y[:,:,None]
    fit = 32 if k>=5 else r
    W = combine(err[:,:fit],np.array(prior)/sum(prior),n)
    e = -np.einsum('brc,bc->br',err,W)
    ix = np.arange(d)[:,None]*B+band
    point = np.einsum('dij,dij->di',M[:,N:],W[ix])
    features.append(abs(np.concatenate(((Y-e).reshape(d,N),point),1)))
    F = np.stack(features,-1)
    # Predict relative absolute deviations, keeping the location fixed.
    A = F[:,:N].reshape(d*B,r,-1)
    norm = A[:,:fit].mean(1)+E
    A = np.minimum(A/norm[:,None],5)
    mean = A[:,:fit].mean(1)
    A -= mean[:,None]
    u = abs(e[:,:fit])
    u = u/(u.mean(1,keepdims=True)+E)-1
    mat = A[:,:fit].swapaxes(1,2)
    coef = np.linalg.solve(mat@A[:,:fit]+.15*fit*np.eye(A.shape[2]),mat@u[:,:,None]).clip(0,1)[:,:,0]
    sc = (1+np.einsum('brc,bc->br',A,coef)).clip(.2,5)
    future = np.minimum(F[:,N:]/norm[ix],5)-mean[ix]
    sf = (1+np.einsum('dij,dij->di',future,coef[ix])).clip(.2,5)
    bias = np.sort(e,1)[:,r//2-1:r//2+1].mean(1)
    q = quant((e-bias[:,None])/sc)
    q -= q[4]
    out = point+bias[ix]+q[:,ix]*sf
    if k>=5:
        end = n-k//2*p
        j = t[:N].reshape(B,r)[:,32:].ravel()
        alt = phase(x,p,end,k-k//2,j,long[:,0]).reshape(9,d*B,-1)
        def loss(diff):
            return (abs(diff)*.5+diff*(Q[:,None]-.5)).mean((0,2))
        # Reserve the last 16 cases for comparing the two distributions.
        loc = np.sort(e[:,:fit],1)[:,15:17].mean(1)
        cal = quant((e[:,:fit]-loc[:,None])/sc[:,:fit])
        cal -= cal[4]
        main = e[:,fit:]-loc[:,None]-cal[:,:,None]*sc[:,fit:]
        ratio = (loss(Y[:,fit:]-alt)+E)/(loss(main)+E)
        weight = .8/(1+np.minimum(ratio,100)**8)
        other = phase(x,p,n,k,t[N:],long[:,2])
        out += weight[ix]*(other-out)
    return out


PHI = np.array([.8,.93,.98,1.])
ETS = [u.ravel() for u in np.meshgrid(
    [.08,.25,.5,.8,1.], [0,.03,.12,.4,1.], PHI)]


def damp(x, H, p):
    n = len(x)
    mult = x.min()>0
    season = np.zeros(p)
    if p>1:
        c = center(x,p)
        v = x/np.maximum(c,E)-1 if mult else x-c
        block = v[n%p:].reshape(-1,p)
        s = np.median(block,0)
        s -= s.mean()
        strength = max(0,1-np.mean(abs(block-s))/(np.mean(abs(block))+E))
        season = np.roll(s*strength,n%p)
    a,b,f = ETS
    s = season[np.arange(n+H)%p]
    if mult:
        s = np.maximum(1+s,.05)
        y = x/s[:n]
    else:
        y = x-s[:n]
    L = np.full((n,len(a)),y[0])
    D = np.zeros_like(L)
    ab = a*b
    for i in range(1,n):
        base = f*D[i-1]
        err = y[i]-L[i-1]-base
        L[i] = L[i-1]+base+a*err
        D[i] = base+ab*err
    gain = (PHI**np.arange(1,H+1)[:,None]).cumsum(0)
    j = np.arange(512)
    h = 1+(j*min(H,max(1,n//2))//512)
    o = ((n-h)*((j*.61803398875+.5)%1)).astype(int)
    pred = L[o]+(gain[h-1,None,:]*D[o].reshape(len(j),-1,4)).reshape(len(j),-1)
    err = abs(pred-y[o+h,None])
    wt = np.exp(2*o/n)
    if mult:
        wt *= s[o+h]
    loss = wt@err+E
    w = (loss.min()/loss)**6
    out = (L[-1]@w+gain@(D[-1]*w).reshape(-1,4).sum(0))/w.sum()
    return out*s[n:] if mult else out+s[n:]


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y,dtype=float)
    good = np.isfinite(y)
    if not good.any():
        return np.zeros((9,H))
    start = good.argmax()
    good,y = good[start:],y[start:]
    full = good.all()
    v = y if full else y[good]
    if v.min()==v.max():
        return np.full((9,H),v[0])
    scale = abs(v).max()
    x = y/scale
    n = x.size
    if not full:
        x = np.interp(np.arange(n),np.flatnonzero(good),x[good])
    ps = periods(n, m, freq)
    p = ps[0] if ps else 1
    k = min(28,n//p)
    g,design = regular(n,H,tuple(ps),k)
    if not full:
        g = grid(n,H,p,k,good)
    data = x[None,:]
    zeros = np.count_nonzero(v==0)/len(v) if v.min()>=0 else 0
    if n>=200 and v.min()>=0 and zeros<.2:
        c = .1*np.median(x)
        if c>E:
            data = np.stack((x,np.log1p(x/c)))
    result = run(data,H,ps,k,g,design,zeros)
    out = result[:,0]
    if len(data)>1:
        out = .5*(out+c*np.expm1(result[:,1].clip(0,np.log(10/c))))
    if n<250:
        sm = damp(x,H,p)
        out += (.4*min(1,(250-n)/100))*(sm-out[4])
    if v.min()>=0:
        out = np.maximum(out,0)
    return np.maximum.accumulate(np.nan_to_num(out*scale),axis=0)
