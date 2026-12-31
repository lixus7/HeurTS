import numpy as np
from functools import lru_cache
from scipy.linalg.lapack import sposv
from scipy.fft import rfft,irfft,next_fast_len
from scipy.ndimage import uniform_filter1d

Q = np.arange(1,10)/10
eps = 1e-12

def periods(m,f,n):
    f = f.upper()
    u = f.lstrip('0123456789').split('-')[0]
    k = int(f[:len(f)-len(f.lstrip('0123456789'))] or 1)
    d = {'S':86400,'T':1440,'MIN':1440,'H':24}.get(u)
    a = [d,7*d] if d else {'D':[7,365],'B':[5,260],'W':[52],
         'M':[12],'MS':[12],'ME':[12],'Q':[4],'QE':[4]}.get(u,[])
    if d and d>24 and d/k>n//2: a.append(d//24)
    ps = sorted({int(m)} | {round(i/k) for i in a})
    return [p for p in ps if 1<p<=n//2]

# Rows are independent samples, interpolate order statistics.
@lru_cache(32)
def order(n):
    h = (n-1)*Q
    return h.astype(int),np.ceil(h).astype(int),h%1

def quant(x):
    v = np.sort(x)
    i,j,w = order(x.shape[-1])
    a = v[...,i]
    return a+(v[...,j]-a)*w

def holt(x,p,h):
    n = len(x)
    mult = x.min()>0
    if 1<p<=n//3:
        a = uniform_filter1d(x,p)
        r = x/np.maximum(a,eps)-1 if mult else x-a
        r = r[n%p:].reshape(-1,p)
        s = np.median(r,0)
        s -= s.mean()
        z = s@s
        s *= max(0,1-np.var(r,axis=0).sum()/(len(r)*z+eps))
        t = s[(np.arange(n)-n)%p]
        s = s[(h-1)%p]
        x = x/np.maximum(.1,1+t) if mult else x-t
    else:
        s = 0
    a,b,d = np.indices((5,5,4)).reshape(3,-1)
    a = np.array([.1,.3,.55,.8,1])[a]
    b = a*np.array([0,.03,.1,.3,.7])[b]
    d = np.array([.8,.93,.98,1])[d]
    l = np.empty((n,len(d)))
    v = np.zeros_like(l)
    l[0] = x[0]
    for i in range(1,n):
        g = d*v[i-1]
        f = l[i-1]+g
        e = x[i]-f
        l[i] = f+a*e
        v[i] = g+b*e
    def damp(j):
        return np.where(d==1,j,d*(1-d**j)/np.maximum(1-d,eps))
    end = min(h[-1],n//2)
    j = np.linspace(1,end,min(end,24)).round().astype(int)[:,None]
    i = ((n-j)*np.arange(16)/16).astype(int)
    e = abs(l[i]+v[i]*damp(j)[:,None]-x[i+j,None])
    loss = (e.mean(0).T @ np.linspace(.25,1,16))+eps
    w = (loss.min()/loss)**6
    y = (l[-1]+v[-1]*damp(h[:,None]))@(w/w.sum())
    return y*(1+s) if mult else y+s

def middle(x):
    a = np.sort(x)
    j = a.shape[-1]//2
    return (a[...,j]+a[...,~j])*.5

@lru_cache(32)
def bands(n,p,H,gap):
    b = np.frexp(np.arange(p//2+1))[1]
    start = np.concatenate(([0],1<<np.arange(int(b[-1]))))
    idx = np.arange(n+H)
    idx[n:] += gap
    return b,start,(idx-n//2)%p

# Each path has three fits, on the right half, left half and whole series.
def profile(x,ps,H,gap):
    r,n = x.shape
    half = n//2
    # Use nonoverlapping blocks of complete cycles on either side.
    y = x[:,:2*half].reshape(r,2,half)
    y = (y-y.mean(2,keepdims=True)).astype('f')
    shape = np.zeros((3,r,n+H),dtype='f')
    short = 0
    for p in ps:
        if n<3*p: break
        k = half//p
        z = y-uniform_filter1d(y,p)
        # Both halves start their selected cycles at phase half%p.
        z = np.stack((z[:,1,:k*p],z[:,0,-k*p:]))
        f = rfft(z.reshape(2,r,k,p))
        def pool(a):
            return np.concatenate((a,a.mean(0,keepdims=True)),0)
        mean = pool(f.mean(2))
        mean[:,:,0] = 0
        b,start,index = bands(n,p,H,gap)
        def group(a):
            return np.add.reduceat(a,start,axis=-1)[...,b]
        power = group(abs(mean)**2)
        noise = group(pool((abs(f)**2).mean(2)))
        c = np.array([k,k,2*k],dtype='f')[:,None,None]
        gain = ((c-noise/(power+eps))/np.maximum(c-1,1)).clip(0,1)
        s = irfft(mean*gain*(c>=2),n=p)
        sh = np.take(s,index,axis=2)
        shape += sh
        if p==ps[0]: short = sh
        if p!=ps[-1]:
            y[:,0] -= sh[1,:,:half]
            y[:,1] -= sh[0,:,half:2*half]
    return x-shape[:,:,:n],shape,shape-short

# Pad only as far as the largest covariance lag used in this fit.
def spectra(paths,extra):
    n = paths[0].shape[-1]
    half = n//2
    stats = [[] for _ in paths]
    for full in (0,1):
        if full:
            y = np.concatenate([x[2] for x in paths])
        else:
            y = np.concatenate([u for x in paths for u in (x[0,:,half:2*half],x[1,:,:half])])
        m = y.mean(1)
        size = min(extra[full],y.shape[1])
        N = next_fast_len(y.shape[1]+size,real=True)
        f = rfft((y-m[:,None]).astype('f'),N)
        c = irfft(f.real**2+f.imag**2,N,overwrite_x=True)
        c[:,y.shape[1]:] = 0
        k = len(y)//len(paths)
        for j,b in enumerate(stats):
            i = j*k
            b.append((c[i:i+k],m[i:i+k]))
    return stats

def ar(x,plan,o,stats):
    L,lag,folds = plan
    out = np.empty((2,x.shape[1],len(o)))
    for full,(cov,m) in enumerate(stats):
        for a,g in enumerate(cov):
            k,r = (2,a) if full else divmod(a,x.shape[1])
            I,U,j,ids = folds[k]
            if not len(I): continue
            M = g[lag]
            M.flat[::len(L)+1] += .003*g[0]+eps
            z = (x[k,r,U]-m[a]).astype('f')
            B = np.empty((2 if full else len(j)+1,len(L)),dtype='f')
            B[0] = 1
            B[1:] = z if full else g[j]
            _,b,info = sposv(M,B.T,overwrite_a=1,overwrite_b=1)
            if info:
                out[:,r,I] = x[k,r,o[I]]
                continue
            # Add the minimum-variance correction for weights summing to one.
            u = b[:,0]/b[:,0].sum()
            if full:
                # One future origin: solve against its observations by symmetry.
                w = g[j]
                v = w@b[:,1]
                delta = (1-w@u)*(z@u)
            else:
                w = b[:,1:].T
                v = np.einsum('ij,ij->i',z,w[ids])
                delta = (1-w.sum(1)[ids])*(z@u)
            out[0,r,I] = m[a]+v
            out[1,r,I] = m[a]+v+delta
    return out

# The first four updates leave the phase validation targets out.
def fit(E,prior,n,A):
    w = prior/prior.sum()
    alpha = 7/(1+100/n)
    for i in range(7):
        if i==4: valid = w
        r = (E@w[...,None])[...,0]
        if i<4: r[:,:,A:] = 0
        g = (np.sign(r)[...,None,:]@E)[...,0,:]
        g /= abs(r).sum(-1,keepdims=True)+eps
        b = prior*np.exp((-alpha*g).clip(-30,30))
        w = w+(b/b.sum(-1,keepdims=True)-w)*(2/(i+2))
    return w,valid

# Cache geometry only. No observations or estimates survive a call.
@lru_cache(8)
def design(n,H,gap,ps):
    hf = np.arange(1,H+1)+gap
    p = ps[0] if ps else 1
    cycles = min(28,n//p)
    v = cycles//2*p if cycles>=5 else n//4
    edges = np.unique(np.exp(np.linspace(0,np.log(hf[-1]+1),7)).round().astype(int))
    K = len(edges)-1
    band = np.searchsorted(edges,hf,'right')-1
    A,B = 32,48
    j = np.arange(B)
    # Sample leads and targets independently within each stratum.
    table = edges[:-1,None]+(np.diff(edges)[:,None]*(np.arange(8)+.5)/8).astype(int)
    steps,ii = np.unique(table.clip(1,n//4).ravel(),return_inverse=True)
    ids = ii.reshape(K,8)[:,(j*5)%8]
    h = steps[ids]
    lo = n//5+h-1
    w = j+((j+1)*.618%1)
    t = np.where(j<A,lo+(n-v-lo)*w/A,n-v+v*(w-A)/(B-A)).astype(int)
    S = K*B
    h = np.concatenate((h.ravel(),hf))
    o = np.concatenate((t.ravel()-h[:S],np.full(H,n-1)))
    target = o+h
    sets = (np.flatnonzero(target<n//2),
            np.flatnonzero((target>=n//2)&(target<n)),np.arange(S,S+H))
    def plan(L):
        L = L[(L>=0)&(L<=n//5)]
        folds = []
        for k,I in enumerate(sets):
            u = n-1-L if k==2 else o[I,None]-L
            jt = (hf if k==2 else steps)[:,None]+L
            folds.append((I,u,jt.clip(max=n if k==2 else n//2),
                          None if k==2 else ids.ravel()[I]))
        return L,abs(L[:,None]-L),folds
    L = [np.arange(40)]
    for d in ps:
        L.append((np.arange(1,4)[:,None]*d+np.arange(-2,3)).ravel())
    raw = plan(np.unique(np.concatenate(L)))
    smooth = plan(np.concatenate((np.arange(12),np.arange(12,36,4),np.arange(36,180,24))))
    season = []
    for d in ps:
        end = S+min(d,H)
        i = o[:end]-(-h[:end])%d
        ix = i[:,None]-np.arange(7)*d
        k = (i//d).clip(0,6)
        repeat = np.concatenate((np.arange(S),S+np.arange(H)%d))
        season.append((d,np.where(i>=0,i,o[:end]),ix.clip(0),ix<0,k//2,(k+1)//2,
                       (target-n)%d,repeat))
    extra = max(raw[0][-1],smooth[0][-1])+np.array([steps[-1],hf[-1]])
    return hf,p,cycles,v,band,A,B,t,h,o,target,extra,raw,smooth,sets,season

def run(x,H,gap,ps,m):
    R,n = x.shape
    (hf,p,cycles,v,band,A,B,t,h,o,target,extra,raw,smooth,sets,season) = design(n,H,gap,ps)
    K = len(t)
    S = K*B
    z = x[:,t]
    P,W = [],[]
    def add(a,w=1):
        P.append(a)
        W.append(w)
    def accum(y):
        return np.concatenate((np.zeros((R,1)),y.cumsum(1)),1)
    c = accum(x)
    stop = o+1
    sums = c[:,stop]
    def avg(l):
        i = np.maximum(0,stop-l)
        return (sums-c[:,i])/(stop-i)
    add(x[:,o],2)
    add(avg(8))
    add(avg(max(32,p*2)))
    u = middle(np.take(x,np.maximum(0,o[:S+1,None]-np.arange(11)),axis=1))
    add(np.concatenate((u[:,:S],np.broadcast_to(u[:,-1:],(R,H))),1))
    l = min(n//5,max(4,min(32,p)))
    a = avg(l)
    slope = (a-avg(2*l))*2/l
    add(a+slope*((l-1)/2+16*(1-np.exp(-h/16))),.7)
    movement = accum(abs(np.diff(x,axis=1)))
    i = (o-16).clip(0)
    vol = [(movement[:,o]-movement[:,i])/(o-i).clip(1)]
    for d,i,ix,missing,lo,hi,phase,repeat in season:
        b = x[:,i]
        add(b[:,repeat],1.5 if d==m else 1)
        if n>=3*d:
            a = np.take(x,ix,1)
            a[:,missing] = np.inf
            a.sort()
            rows = np.arange(len(i))
            add(np.where(missing[:,0],b,(a[:,rows,lo]+a[:,rows,hi])*.5)[:,repeat],1.5)
            u = x[:,-min(n//d,32)*d:].reshape(R,-1,d).transpose(0,2,1)
            vol.append(abs(u-middle(u)[...,None]).mean(2)[:,phase])
    long = np.zeros((3,R,n+H))
    if n>=60:
        paths = [np.broadcast_to(x,(3,R,n))]
        if p>1 and n>=3*p:
            y,sh,long = profile(x,ps,H,gap)
            paths.append(y)
        stats = spectra(paths,extra)
        for a in ar(paths[0],raw,o,stats[0]): add(a,2)
        if len(paths)>1:
            pred = ar(y,smooth,o,stats[1])
            for k,I in enumerate(sets):
                pred[:,:,I] += sh[k][:,I-S+n if k==2 else target[I]]
            for a in pred: add(a,2)
    X = np.stack(P,-1)
    E = X[:,:S].reshape(R,K,B,-1)-z[...,None]
    prior = np.array(W)
    w,valid = fit(E,prior,n,A)
    r = -(E@w[...,None])[...,0]
    med = (X[:,S:]*w[:,band]).sum(-1)
    level = np.concatenate(((z-r).reshape(R,S),med),1)
    if R==2: level[1] -= x[1].min()
    vol.append(abs(level))
    # Learn relative error scale; the unscaled median stays fixed.
    F = np.stack(vol,-1)
    U = F[:,:S].reshape(R,K,B,-1)
    s = U.mean(2,keepdims=True)+eps
    U = (U/s-1).clip(-1,4)
    g = (abs(r)/(abs(r).mean(2,keepdims=True)+eps)).clip(0,5)-1
    T = U.reshape(R,S,-1)
    V = T.transpose(0,2,1)
    beta = np.linalg.solve(V@T+.1*S*np.eye(T.shape[-1]),V@g.reshape(R,S,1)).clip(0,1)
    scale = (1+(U@beta[:,None])[...,0]).clip(.2,4)
    future = (1+((F[:,S:]/s[:,band,0]-1).clip(-1,4)@beta)[...,0]).clip(.2,4)
    def dist(e,f):
        b = middle(e)
        q = quant((e-b[...,None])/f)
        return b,q-q[:,:,4,None]
    b,q = dist(r,scale)
    out = (med+b[:,band])[...,None]+q[:,band]*future[...,None]
    # Compare the two distributions on identical recent targets.
    if cycles>=5:
        def direct(end,num,L,i):
            a = (x[:,end-num*p:end]-L[:,end-num*p:end]).reshape(R,num,p)
            if p>1:
                a = np.take(a,(np.arange(p)[:,None]+np.arange(-1,2))%p,2).transpose(0,1,3,2).reshape(R,-1,p)
            return quant(a.transpose(0,2,1))[:,(i-end)%p]
        y = t[:,A:]
        a = direct(n-v,cycles-v//p,long[1],y)+long[1][:,y,None]
        r = -(E@valid[...,None])[...,0]
        b,q = dist(r[:,:,:A],scale[:,:,:A])
        e = (r[:,:,A:]-b[...,None])[...,None]-q[:,:,None]*scale[:,:,A:,None]
        def score(e):
            return (abs(e)+(2*Q-1)*e).mean((2,3))+eps
        ratio = score(z[:,:,A:,None]-a)/score(e)
        mix = .8/(1+ratio.clip(0,10)**8)
        a = direct(n,cycles,long[2],hf-1+n)+long[2,:,n:,None]
        out += mix[:,band,None]*(a-out)
    if n<250:
        for i in range(R):
            a = holt(x[i],m if 1<m<=n//3 else p,hf)
            out[i] += .4*min(1,(250-n)/100)*(a-out[i,:,4])[:,None]
    return out.transpose(0,2,1)

def predict(y,H,m,freq):
    """Return rows of marginal deciles, with H future times per row."""
    with np.errstate(all='ignore'):
        i = np.flatnonzero(np.isfinite(y))
        if not len(i): return np.zeros((9,H))
        a = y[i]
        low,high = a.min(),a.max()
        if low==high: return np.full((9,H),low)
        # A single corrupt extreme should not set the numerical scale.
        if len(a)<6:
            u = abs(a).max()
            return np.repeat(quant(a/u).clip(-1,1)[:,None]*u,H,1)
        k = max(1,len(a)//200)
        b = np.partition(a,(k,len(a)//2,(len(a)-1)//2,-1-k))
        l,r = b[k],b[-1-k]
        if r>l:
            pad = 8*(r-l)
            a = a.clip(l-pad,r+pad)
        elif len(a)>=20 and np.count_nonzero(a!=l)==1:
            return np.full((9,H),l)
        u = abs(a).max()
        a = a/u
        x = np.interp(np.arange(i[0],i[-1]+1),i,a) if len(i)<len(y) else a
        n = len(x)
        gap = len(y)-1-i[-1]
        ps = periods(m,freq,n)
        c = 0
        if len(i)>=200 and low>=0 and (a==0).mean()<.2:
            j = len(a)//2
            c = .05*(b[j]/u+b[~j]/u)
        paths = np.stack((x,np.log(x+c))) if c>0 else x[None]
        q = run(paths,H,gap,tuple(ps),m)
        out = .5*(q[0]+np.exp(q[1].clip(-750,2))-c) if c>0 else q[0]
        l,r = a.min(),a.max()
        width = r-l
        out = out.clip(0 if low>=0 else l-width,0 if high<=0 else r+width)
        return np.maximum.accumulate(np.nan_to_num(out*u,nan=y[i[-1]]),axis=0)

