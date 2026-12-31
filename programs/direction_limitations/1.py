from functools import lru_cache
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.linalg.lapack import dposv
from scipy.ndimage import uniform_filter1d

Q = np.arange(1,10)/10
TINY = 1e-28

def periods(m,f,n):
    f = f.upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = int(f[:len(f)-len(u)] or 1)
    unit = dict(S=1,SEC=1,T=60,MIN=60,H=3600).get(u)
    if unit:
        ds = [86400,604800]
        if n*unit*k < 3*86400:
            ds.insert(0,3600)
        ps = [round(d/(unit*k)) for d in ds]
    else:
        ps = [round(d/k) for d in dict(D=[7,365],B=[5,260],W=[52],
              M=[12],MS=[12],ME=[12],Q=[4],QS=[4],QE=[4]).get(u,[])]
    return sorted(p for p in set(ps+[m]) if 1<p<=n//3)

def smooth(x,p):
    a = uniform_filter1d(x,p)
    if p%2==0:
        a[...,:-1] = (a[...,:-1]+a[...,1:])*.5
    return a

def holt(x,p,H):
    n = len(x)
    base,scale = np.zeros(n+H),np.ones(n+H)
    if p>1:
        c = n//p
        mult = x.min()>0
        avg = smooth(x,p)
        r = x/np.maximum(avg,1e-15)-1 if mult else x-avg
        r = r[-c*p:].reshape(c,p)
        s = np.median(r,0)
        v = (s*s).mean()
        s = s*(v/(v+((r-s)**2).mean()/c+TINY))
        s = s[(np.arange(n+H)-n)%p]
        if mult:
            scale = np.maximum(1+s,.05)
        else:
            base = s
        x = (x-base[:n])/scale[:n]
    a,b,d = np.indices((5,5,4)).reshape(3,-1)
    a = np.array([.08,.25,.5,.8,1])[a]
    b = np.array([0,.03,.12,.4,1])[b]
    d = np.array([.8,.93,.98,1])[d]
    l = np.empty((n,len(a)))
    g = np.zeros_like(l)
    l[0] = x[0]
    for i in range(1,n):
        z = d*g[i-1]
        pred = l[i-1]+z
        e = a*(x[i]-pred)
        l[i] = pred+e
        g[i] = z+b*e
    D = np.cumsum(d**np.arange(1,H+1)[:,None],0)
    i,j = np.triu_indices(n,1)
    h = j-i
    j = np.flatnonzero((h<=min(H,n//2)) & (i>=n//8))
    j = j[np.linspace(0,len(j)-1,min(len(j),1024),dtype=int)]
    h,i = h[j],i[j]
    w = (i+1)*scale[i+h]
    err = w @ abs(l[i]+D[h-1]*g[i]-x[i+h,None])
    w = ((err.min()+TINY)/(err+TINY))**8
    return ((l[-1]+D*g[-1])@(w/w.sum()))*scale[n:]+base[n:]

def shape(x,a,b,ps,time):
    # Estimate cycle-to-cycle disagreement within octave bands.
    z = x.copy()
    total = None
    long = 0.
    spread = []
    for p in ps:
        c = (b-a)//p
        if c<2:
            continue
        y = z[:,a:b]
        r = (y-smooth(y,p))[:,-c*p:].reshape(len(x),c,p)
        if b-a==x.shape[1]:
            dev = abs(r-np.median(r,1,keepdims=True)).mean(1)
            spread.append(dev.take((time-b)%p,axis=1))
        # Screen out shapes with energy consistent with phase noise.
        power = (r.sum(1)**2).sum(1)
        noise = np.einsum('ijk,ijk->i',r,r)
        if not np.any(power > noise*(1+2*np.sqrt(2/p))):
            continue
        F = rfft(r)
        F[...,0] = 0
        mu = F.mean(1)
        band = np.log2(np.arange(mu.shape[1]).clip(1)).astype(int)
        cuts = np.flatnonzero(np.diff(band,prepend=-1))
        power = np.add.reduceat(abs(mu)**2,cuts,axis=1)
        noise = np.add.reduceat((abs(F)**2).mean(1),cuts,axis=1)
        gain = ((c-noise/(power+TINY))/(c-1)).clip(0,1)
        s = irfft(mu*gain[:,band],p).take((time-b)%p,axis=1)
        z -= s[:,:x.shape[1]]
        total = s if total is None else total+s
        if p!=ps[0]:
            long = long+s

    return z,total,long,spread

def autoreg(x,a,b,hist,dist,L,back,nfft,reach):
    # Solve against the final observations instead of H right-hand sides.
    y = x[:,a:b]
    u = y.mean(1)
    f = rfft(y-u[:,None],nfft)
    ac = irfft(f.real**2+f.imag**2,nfft)[:,:b-a]
    ac /= ac[:,:1]+TINY
    ac[:,-1] = 0
    out = []
    # Under white noise both projections have closed forms.
    floor = np.sqrt(2*np.log(reach)/(b-a))
    for row,c,m in zip(x,ac,u):
        if abs(c[1:reach]).max()<floor:
            size = len(L) if back is None else len(back)
            local = row.take(hist).mean(-1)
            out.append((np.full(size,m),np.broadcast_to(local,size)))
            continue
        K = c[dist]
        K.flat[::len(dist)+1] += .004
        C = c.take(L)
        data = row.take(hist)-m
        rhs = np.empty((2 if back is None else len(C)+1,len(dist)))
        rhs[0] = 1
        rhs[1:] = data if back is None else C
        _,w,info = dposv(K.T,rhs.T,overwrite_a=1,overwrite_b=1)
        if info:
            size = len(L) if back is None else len(back)
            out.append((np.full(size,m),np.full(size,m)))
            continue
        v = w[:,0]
        if back is None:
            mass,fit = (C@w).T
            delta = (1-mass)*w[:,1].sum()/v.sum()
        else:
            fit = np.einsum('ij,ij->i',data,w[:,1:].T[back])
            delta = (1-w[:,1:].sum(0)[back])*(data@v)/v.sum()
        out.append((fit+m,fit+m+delta))
    return np.array(out)

def quant(x):
    x = np.sort(x,axis=-1)
    pos = Q*(x.shape[-1]-1)
    j = pos.astype(int)
    return x[...,j]+(x[...,j+1]-x[...,j])*(pos-j)

def weights(E,prior,n):
    # Entropy-regularized absolute loss, conditional gradient on the simplex.
    size = abs(E).mean(1).min(1)[:,None]+TINY
    A = (E/size[:,None]).clip(-30,30)
    solo = abs(A).mean(1)
    w = prior
    for k in range(8):
        sign = np.sign(np.einsum('bij,bj->bi',A,w))
        grad = np.einsum('bi,bij->bj',sign,A)/A.shape[1]
        grad = .8*grad+.2*solo
        v = prior*np.exp((grad.min(1)[:,None]-grad)/(.12+30/n))
        w = w+(v/v.sum(1)[:,None]-w)*(2/(k+2))
    return w

@lru_cache(4)
def design(n,H,ps):
    # Cache only data-independent indices.
    p = ps[0] if ps else 1
    cycles = min(n//p,28) if ps else 0
    test = cycles>=5
    start = n-cycles//2*p
    edges = np.unique(np.geomspace(1,H+1,7).round().astype(int))
    B = len(edges)-1
    group = np.repeat(np.arange(B),np.diff(edges))
    R = 60
    K = R+24*test
    h = edges[:-1,None]+(np.diff(edges)[:,None]*((np.arange(K)%10+.5)/10)).astype(int)
    h = np.minimum(h,n//2)
    rng = np.random.default_rng(42)
    low = h+n//4-1
    def sample(dates,lo):
        j = np.searchsorted(dates,lo)
        return dates[j+(rng.random(lo.shape)*(len(dates)-j)).astype(int)]
    dates = np.arange(n)
    if test:
        # Disjoint targets for fitting and comparing distributions.
        hold = (dates>=start)&(rng.random(n)<.5)
        hold[-2:] = False,True
        t = np.column_stack([sample(dates[~hold],low[:,:R]),
                             sample(dates[hold],low[:,R:])])
    else:
        t = sample(dates,low)
    t = np.r_[t.ravel(),n+np.arange(H)]
    h = np.r_[h.ravel(),1+np.arange(H)]
    i = t-h
    N = B*K
    time = np.arange(n+H)
    folds = []
    if n>=60:
        lags = [np.unique(np.r_[0:48,[p*j+k for p in ps for j in (1,2,3)
                for k in range(-3,4)]])]
        if ps:
            lags.append(np.unique(np.r_[0:24,np.geomspace(24,n//3,24).round()]))
        for a,b,idx in [(n//2,n,np.flatnonzero(t<n//2)),
                        (0,n//2,np.flatnonzero((t>=n//2)&(t<n))),
                        (0,n,np.arange(N,N+H))]:
            if not len(idx):
                continue
            final = b-a==n
            leads,back = (h[idx],None) if final else np.unique(h[idx],return_inverse=True)
            args = []
            for k,L in enumerate(lags):
                lag = L[(L>=0)&(L<(b-a)//2)].astype(int)
                hist = n-1-lag if final else np.maximum(i[idx,None]-lag,0)
                dist = abs(lag[:,None]-lag)
                L = np.minimum(leads[:,None]+lag,b-a-1)
                reach = int(L.max())+1
                nfft = next_fast_len(b-a+reach,real=True)
                args.append((hist,dist,L,back,nfft,reach))
            folds.append((a,b,idx,args))
    windows = [np.maximum(i[:,None]-np.arange(11),0)]
    for s in ps:
        j = t-((h-1)//s+1)*s
        index = j[:,None]-s*np.arange(7)
        rank = np.maximum((index>=0).sum(1)-1,0)//2
        windows.append((j,index,rank))
    return p,cycles,test,start,B,group,R,K,t,h,i,N,time,folds,windows

def predict(y,H,m,freq):
    with np.errstate(all='ignore'):
        y = np.asarray(y,float)
        ok = np.flatnonzero(np.isfinite(y))
        if not len(ok):
            return np.zeros((9,H))
        v = y[ok]
        if v.min()==v.max():
            return np.full((9,H),v[0])
        nonneg = v.min()>=0
        sparse = np.mean(v==0)>=.2
        counts = nonneg and sparse and np.all(v==np.floor(v))
        # A single corrupt reading should not set the scale of the model.
        if len(v)>=8:
            k = max(1,len(v)//200)
            ends = np.partition(v,[k,len(v)-1-k])
            lo,hi = ends[k],ends[-1-k]
            margin = 8*(hi-lo)
            if margin>0:
                v = v.clip(lo-margin,hi+margin)
        scale = abs(v).max()
        x = v/scale
        if len(ok)<len(y):
            x = np.interp(np.arange(ok[0],len(y)),ok,x)
        n = len(x)
        if n<4:
            return np.repeat(np.quantile(x,Q)[:,None]*scale,H,1)
        m = int(m)
        ps = periods(m,freq,n)
        p,cycles,test,start,B,group,R,K,t,h,i,N,time,folds,windows = design(n,H,tuple(ps))
        # The two transformations share the same forecast origins.
        Z = x[None,:]
        if len(ok)>=200 and nonneg and not sparse:
            offset = .1*np.median(x)
            if offset>0:
                Z = np.stack([x,np.log(x+offset)])
        S = len(Z)
        last = Z[:,i]
        def sums(z):
            c = np.empty((S,n+1))
            c[:,0] = 0
            np.cumsum(z,axis=1,out=c[:,1:])
            return c
        def avg(c,w):
            u = np.minimum(i+1,w)
            return (c.take(i+1,axis=1)-c.take(i+1-u,axis=1))/u
        c = sums(Z)
        length = max(16,p)
        level = avg(c,length)
        slow = avg(c,4*length)
        short = min(length,max(2,n//8))
        recent = avg(c,short)
        span = np.maximum(1,np.minimum(4*length,i+1)-short)
        trend = recent+(recent-slow)*np.minimum((2*h+short-1)/span,2)
        def middle(idx):
            m = np.sort(x[idx],axis=1)[:,idx.shape[1]//2]
            return m[None,:] if S==1 else np.stack([m,np.log(m+offset)])
        vals = [last,avg(c,5),level,slow,middle(windows[0]),
                trend]
        prior = [3,2,1,1,2,1]
        for season,(j,index,rank) in zip(ps,windows[1:]):
            pool = x[index.clip(0)]
            pool[index<0] = np.inf
            med = np.sort(pool,1)[np.arange(len(i)),rank]
            if S==2:
                med = np.stack([med,np.log(med+offset)])
            vals.extend((np.where(j>=0,Z[:,j],last),np.where(j>=0,med,last)))
            prior.extend([2,3])
            if season==p:
                vals.append(np.where(j>=0,trend+med-avg(c,7*p),trend))
                prior.append(1)
        if 1<m<=n and m not in ps:
            j = t-((h-1)//m+1)*m
            vals.append(np.where(j>=0,Z[:,j],last))
            prior.append(1)

        spread = []
        long = early = 0.
        if n>=60:
            shaped = False
            ar = np.empty((4,S,len(t)))
            for a,b,idx,args in folds:
                final = b-a==n
                for k,params in enumerate(args):
                    if k:
                        z,s,d,v = shape(Z,a,b,ps,time)
                        if final:
                            long,spread = d,v
                        elif a==0:
                            early = d
                        if s is None:
                            ar[2:,:,idx] = ar[:2,:,idx]
                            continue
                        shaped = True
                    fit = autoreg(z if k else Z,a,b,*params)
                    if k:
                        fit += s[:,None,t[idx]]
                    ar[2*k:2*k+2,:,idx] = fit.transpose(1,0,2)
            vals.extend(ar if shaped else ar[:2])
            prior.extend([2,3]*(1+shaped))
        elif ps:
            _,_,long,spread = shape(Z,0,n,ps,time)
        Y = Z[:,t[:N]].reshape(S*B,K)
        X = np.stack(vals,2)
        M = X[:,:N].reshape(S*B,K,-1)
        prior = np.array(prior,float)[None]
        w = weights(M[:,:R]-Y[:,:R,None],prior/prior.sum(),n)
        fit = np.einsum('bij,bj->bi',M,w)
        g = group+np.arange(S)[:,None]*B
        pred = np.einsum('ijk,ijk->ij',X[:,N:],w[g])
        e = Y[:,:R]-fit[:,:R]
        # Estimate relative error scale separately from location.
        vol = avg(sums(abs(np.diff(Z,prepend=Z[:,:1],axis=1))),length)
        f = np.stack([vol,abs(np.concatenate([fit.reshape(S,N),pred],1))]+
                      [d[:,t] for d in spread],2)
        F = f[:,:N].reshape(S*B,K,-1)
        norm = F[:,:R].mean(1)+TINY
        F = (F/norm[:,None]).clip(0,5)-1
        A = F[:,:R]
        r = abs(e)/(abs(e).mean(1)[:,None]+TINY)-1
        At = A.transpose(0,2,1)
        coef = np.linalg.solve(At@A+R*.15*np.eye(f.shape[2]),At@r[...,None])[...,0].clip(0,1)
        coef /= np.maximum(1,coef.sum(1)[:,None]/.95)
        width = 1+np.einsum('bij,bj->bi',F,coef)
        fw = 1+(((f[:,N:]/norm[g]).clip(0,5)-1)*coef[g]).sum(2)
        bias = np.median(e,1,keepdims=True)
        q = quant((e-bias)/width[:,:R])
        q -= q[:,4:5]
        out = pred[:,:,None]+bias[g]+q[g]*fw[:,:,None]
        if test:
            def direct(end,c,trend,idx):
                z = Z-np.broadcast_to(trend,(S,n+H))[:,:n]
                z = z[:,end-c*p:end].reshape(S,c,p)
                pool = np.concatenate([np.roll(z,1,2),z,np.roll(z,-1,2)],1)
                return quant(pool.transpose(0,2,1))[:,(idx-end)%p]+np.broadcast_to(trend,(S,n+H))[:,idx,None]
            def loss(q):
                d = Y[:,R:,None]-q.reshape(S*B,-1,9)
                return np.maximum(Q*d,(Q-1)*d).mean((1,2))
            alt = direct(start,cycles-cycles//2,early,t[:N].reshape(B,K)[:,R:])
            main = (fit[:,R:]+bias)[:,:,None]+q[:,None]*width[:,R:,None]
            mix = .8/(1+((loss(alt)+TINY)/(loss(main)+TINY))**6)
            out += mix[g,None]*(direct(n,cycles,long,t[N:])-out)
        if S==2:
            out = (out[0]+np.exp(out[1].clip(-745,5))-offset)*.5
        else:
            out = out[0]
        out = out.T
        if n<250:
            out += .4*min(1,(250-n)/100)*(holt(x,p,H)-out[4])
        lo = 0 if nonneg else -4
        out = np.nan_to_num(out,nan=x[-1]).clip(lo,4)
        out = np.maximum.accumulate(np.nan_to_num(out*scale),axis=0)
        return np.rint(out) if counts else out
