import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.optimize import nnls

Q = np.arange(1,10)/10
eps = 1e-12
def med(x,axis=None):
    # Sorting contiguous short rows is cheaper than repeated selection.
    if axis is None:
        x=x.ravel()
    elif axis==0:
        x=x.T
    n=x.shape[-1]
    if n>256: return np.median(x,axis=-1)
    a=np.sort(x,axis=-1)
    return (a[...,n//2]+a[...,(n-1)//2])*.5

clip = np.clip

def mad(x):
    return 1.48*med(abs(x-med(x)))+eps

def periods(m,f):
    f=f.upper()
    a=f.rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    u=f[len(a):]
    d={'S':86400,'T':1440,'MIN':1440,'H':24}.get(u,0)
    d=round(d/int(a or 1))
    return d,sorted({p for p in (m,d,7*d,7 if u=='D' else 0,
                     365 if u=='D' else 52 if u=='W' else 0) if p>1})

def clean(x,p):
    k=min(40,len(x)//p)
    if k<4: return
    a=x[-k*p:].reshape(k,p)
    r=a-med(a,1)[:,None]
    r-=med(r,0)
    s=1.48*med(abs(r),0)
    b=4*(.7*smooth(s,1+2*(p//48),mode='wrap')+.3*med(s)+eps)
    if med(s)<eps: return
    z=(r-clip(r,-b,b)).ravel()
    if np.count_nonzero(z)>.1*z.size: return
    ok=np.flatnonzero(z==0)
    z[ok[-1]+1:]=0
    a-=z.reshape(k,p)

def template(x,p):
    k=min(48,len(x)//p)
    a=x[-k*p:].reshape(k,p)
    l=a.mean(1)
    r=a-l[:,None]
    r-=np.gradient(l)[:,None]*((np.arange(p)+.5)/p-.5)
    if k>=5:
        c=med(r,0)
        b=3*mad(r-c)
        if b>10*eps: r=c+clip(r-c,-b,b)
    w=np.exp(np.arange(1-k,1)/14)
    w/=w.sum()
    v=w@w
    def shrink(y):
        t=w@y
        err=v/(1-v)*(w@((y-t)**2).mean(1))
        return t*max(0,1-2*err/(t@t/p+eps**2))
    if p<12: return shrink(r)
    low=smooth(r,3+2*(p//40),axis=1,mode='wrap')
    return shrink(low)+shrink(r-low)

def waves(x,H):
    n=min(1536,len(x))
    if n<96: return 0.
    def basis(length,f,l,offset=0):
        # Uniform sampling permits a complex recurrence for each sinusoid.
        z=np.empty((len(f),length),complex)
        z[:]=np.exp(1j*f/l)[:,None]
        z[:,0]=np.exp(1j*f*(offset/l-.5))
        np.cumprod(z,axis=1,out=z)
        return np.vstack((z.imag,z.real)).T
    y=x[-n:]-smooth(x[-n:],n//5)
    def fit(l,count):
        t=np.arange(n+H)/l-.5
        train=x[-n:][:l]
        target=train-smooth(train,l//5)
        r=target
        F=None
        f=np.empty(0)
        best=0
        loss=.85*(y[l:]@y[l:])
        for j in range(count):
            power=abs(np.fft.rfft(r,4*l))
            i=20+power[20:].argmax()
            if power[i]**2<(2*np.log(l)+2)*(r@r+eps**2): break
            f=np.append(f,i*np.pi/2)
            for rep in range(2):
                A=basis(l,f,l)
                b=np.linalg.solve(A.T@A+1e-6*np.eye(A.shape[1]),A.T@target)
                r=target-A@b
                if rep==0:
                    s,c=np.split(A,2,axis=1)
                    u,v=np.split(b,2)
                    D=t[:l,None]*(c*u-s*v)
                    f+=clip((D.T@r)/((D*D).sum(0)+eps),-1,1)
            if l<n:
                e=y[l:]-basis(n-l,f,l,l)@b
                if e@e<loss: loss,best=e@e,j+1
            else:
                F=f.copy()
                B=b
        if l<n: return best
        if F is None: return 0.
        return basis(n+H,F,l)@B
    k=fit(2*n//3,7)
    if not k: return 0.
    z=fit(n,k)
    if np.isscalar(z): return z
    x[-n:]-=z[:n]
    return z[n:]

# Generalized covariance of sums for OU components and Brownian motion.
def far(x,W,h,means):
    n=len(x)
    L=2**np.arange(int(np.log2(n/5))+1)
    c=np.r_[0,x.cumsum()]
    obs=[]
    for l in L:
        z=(c[2*l:]-2*c[l:-l]+c[:-2*l])/l
        obs.append(np.mean(abs(z))**2*1.57)
    rho=np.exp(-1/np.r_[.1,L])
    def V(t):
        t=np.asarray(t,dtype=float)[...,None]
        a=t*(1+rho)/(1-rho)-2*rho*(1-rho**t)/(1-rho)**2
        return np.concatenate((a,-t*(t*t-1)/6),axis=-1)
    A=(4*V(L)-V(2*L))/L[:,None]**2
    s=np.array(obs)+max(obs)*.01+eps**2
    a=A/s[:,None]
    norm=np.linalg.norm(a,axis=0)
    b=nnls(a/norm,np.array(obs)/s)[0]/norm
    def cov(t): return V(t)@b
    v=cov(W)
    K=(v[:,None]+v-cov(abs(W[:,None]-W)))/(2*np.outer(W,W))
    g=h[:,None]
    R=(rho**g*b[:-1])@((1-rho**W[:,None])/((1-rho)*W[:,None])).T
    R-=.5*b[-1]*(g+(W-1)/2)
    D=np.diff(np.eye(len(W)),axis=0)
    M=D@K@D.T+np.eye(len(D))*(.003*max(obs)+eps**2)
    return means[-1]+(R-K[-1])@D.T@np.linalg.solve(M,D@means)

def analog(x,d,H):
    k=min(len(x)//d,56)
    a=x[-k*d:].reshape(k,d)
    a=a-a.mean(1,keepdims=True)
    costs=[]
    for i in range(1,8):
        z=abs(a[i:]-a[:-i])
        w=np.arange(-len(z),0)%7
        c=np.eye(7)[w].T@z
        c=(c+2*z.mean(0))/(np.bincount(w,minlength=7)[:,None]+2)
        costs.append(c)
    costs=smooth(np.array(costs),3+2*(d//24),axis=2)
    length=H
    H=min(H,7*d)
    j=np.arange(H)//d%7
    t=np.arange(H)%d
    lag=np.r_[1:15,21,28][:,None]
    idx=j-lag
    idx-=7*np.maximum(0,idx//7+1)
    val=a[np.maximum(idx,-k),t]
    w=(costs[(lag-1)%7,j,t]+.2*costs.mean()+eps)**-4*(idx>=-k)
    order=val.argsort(0)
    w=np.take_along_axis(w,order,0)
    c=clip(w.cumsum(0)/w.sum(0),.25,.75)
    return np.resize((np.take_along_axis(val,order,0)*np.diff(c,axis=0,prepend=.25)).sum(0)*2,length)

def holt(y,p,H):
    n=len(y)
    mul=y.min()>0 and n>=2*p and p>1
    a=np.log(y) if mul else y
    s=np.zeros(n+H)
    if p>1 and n>=2*p:
        k=n//p
        z=a[-k*p:].reshape(k,p)
        z=z-med(z,1)[:,None]
        c=med(z,0)
        c-=c.mean()
        s=c[np.arange(-n,H)%p]*max(0,1-np.mean((z-c)**2)/(k*np.mean(c*c)+eps**2))
    x=y/np.exp(clip(s[:n],-20,20)) if mul else y-s[:n]
    alpha,beta,phi=[v.ravel() for v in np.meshgrid(
        [.08,.25,.5,.8,1],[0,.04,.2,.6],[.65,.85,.95,.985,1])]
    l=np.zeros_like(phi)+x[0]
    b=np.zeros_like(l)
    L=[]; B=[]
    for v in x:
        e=v-l-phi*b
        l=v-(1-alpha)*e
        b=phi*b+alpha*beta*e
        L.append(l); B.append(b)
    F=np.cumsum(phi**np.arange(1,H+1)[:,None],0)
    steps=np.unique(np.linspace(1,min(H,max(1,n//3)),8).astype(int))
    loss=np.zeros_like(l)
    L=np.array(L); B=np.array(B)
    for h in steps:
        loss+=abs(x[h:,None]-L[:-h]-B[:-h]*F[h-1]).mean(0)
    w=(loss.min()+eps)/(loss+eps)
    w=w**6
    pred=(l+b*F)@(w/w.sum())
    return pred*np.exp(clip(s[n:],-20,20)) if mul else pred+s[n:]

def forecast(y,H,m,freq,seen):
    n=len(y)
    d,period=periods(m,freq)
    P=[p for p in period if 2*p<=n]
    p=d if d in P else m if m in P else (P[0] if P else 1)
    pos=y.min()>=0
    lo,typ,hi=np.quantile(y,[.05,.5,.98])
    scale=max(typ,.05*hi,eps)
    log=pos and n>=80 and hi>1.5*lo
    x=np.arcsinh(y/scale) if log else y.copy()
    if p>1: clean(x,p)
    raw=x.copy()
    season=np.zeros(n+H)
    short=np.zeros(H)
    for j in P:
        t=template(x,j)[np.arange(-n,H)%j]
        x-=t[:n]
        season+=t
        if j in (d,7*d): short+=t[n:]
    shape=season[n:]+waves(x,H)
    if d>1 and n>=14*d and short.std()>.08*raw.std()+eps:
        shape+=.4*(analog(raw,d,H)-short)
    def gap(l): return abs(x[l:]-x[:-l]).mean()+eps
    l=min(max(1,H//2),n//5)
    drift=clip((gap(2*l)/gap(l)-1)/.42,0,1)
    drift=1-(1-drift)*min(1,n/100)
    noise=min(1,gap(1)/gap(min(13,n//3)))
    block=p if p>1 else min(12,max(2,n//10))
    pad=(-n)%block
    a=np.pad(x,(pad,0),mode='edge').reshape(-1,block)
    base=med(a,1).repeat(block)[pad:]
    b=med(base)
    wide=1+4*drift
    u=1.5*mad(base)*wide
    v=mad(x-base)*wide
    robust=b+clip(base-b,-u,u)+clip(x-base,-v,v)
    C=np.r_[0,x.cumsum()]
    R=np.r_[0,robust.cumsum()]
    W=np.unique(np.r_[3**np.arange(int(np.log(n)/np.log(3))+1),n])
    lags=[j for j in P if j in (p,7*d,7,m) and j<=n//3][:3]
    def features(o,h):
        t=o[:,None]
        w=np.minimum(t,W)
        j=np.searchsorted(W,block,side='right')
        z=np.empty_like(w,float)
        z[:,:j]=C[t]-C[t-w[:,:j]]
        z[:,j:]=R[t]-R[t-w[:,j:]]
        z/=w
        cols=[-np.diff(z,axis=1)]
        for j in lags:
            k=np.minimum(j,o)
            idx=o-1+h-j*((h+j-1)//j)
            cols.append(np.where(idx>=0,x[idx]-(C[o]-C[o-k])/k,0)[:,None])
        return z[:,-1],np.column_stack(cols),z[-1]
    def prior(h):
        w=W[:-1]
        keep=drift+(1-drift)*np.exp(-h[:,None]/(2.5*w))*n/(n+w)
        keep*=1-noise**2/np.sqrt(w)
        return np.hstack((keep,np.zeros((len(h),len(lags)))))
    h=np.arange(1,H+1)
    base,X,z=features(np.full(H,n),h)
    coeff=prior(h)
    phase=np.ones(n+H)
    k=min(28,n//p)
    if p>1 and k>=4:
        a=x[-k*p:].reshape(k,p)
        r=abs(a-med(a,0)).mean(0)
        r=smooth(r,1+2*(p//36),mode='wrap')
        phase=(4+k*(r+eps)/(r.mean()+eps))/(k+4)
        phase=phase[np.arange(-n,H)%p]
    # Empirical distribution at matching phases
    emp=None
    if k>=5:
        if p==1: k=min(n,128)
        a=(raw-season[:n])[-k*p:].reshape(k,p)
        def dist(a):
            if p>=16:
                a=np.vstack((a,a,np.roll(a,1,1),np.roll(a,-1,1)))
            r=Q*(len(a)-1)
            i=r.astype(int)
            b=np.sort(a,axis=0)
            return b[i]+(r-i)[:,None]*(b[np.minimum(i+1,len(b)-1)]-b[i])
        emp=dist(a)[:,(h-1)%p]+season[n:]
        split=n-(k//2)*p
        test=dist(a[:k-k//2])
    out=np.empty((9,H))
    level=np.empty(H)
    weights=np.zeros(H)
    recent=min(n-1,max(24,2*block))
    vol=clip(np.mean(abs(np.diff(x[-recent-1:])))/gap(1),.4,2)
    observed=np.flatnonzero(seen)
    edges=np.unique(np.r_[1,np.round(np.geomspace(2,H+1,6)).astype(int)])
    for start,end in zip(edges[:-1],edges[1:]):
        sl=slice(start-1,end-1)
        mid=(start+end-1)/2
        lag=min(round(mid),max(1,n//3))
        begin=min(max(3,block),n//3)+lag-1
        begin=min(begin,observed[-1])
        lag=min(lag,begin)
        targets=observed[observed.searchsorted(begin):]
        size=min(320,len(targets))
        ranks=np.arange(size)+(len(targets)-size)*np.linspace(0,1,size)**1.6
        idx=targets[::-1][ranks.astype(int)]
        hh=np.full(size,lag)
        a,A,_=features(idx+1-hh,hh)
        pr=prior(hh[:1])[0]
        e=x[idx]-a-A@pr
        reg=(np.mean(abs(e))+eps)**2*(6*lag+12)*size/len(targets)+1e-8*np.sum(A*A)
        w=np.minimum(1,2.5*(np.mean(abs(e))+eps)/(abs(e)+eps))
        G=A.T*w
        delta=np.linalg.solve(G@A+reg*np.eye(len(pr)),G@e)
        e-=A@delta
        level[sl]=base[sl]+(X[sl]*(coeff[sl]+delta*lag/mid if mid>lag*1.5 else coeff[sl]+delta)).sum(1)
        err=e/phase[idx]
        q=np.interp(Q*(size-1),np.arange(size),np.sort(err))
        widen=(1+min(.35,2/size+.5/k+lag/(2*n)))*max(1,mid/lag)**(.5*drift)
        adj=phase[n:][sl]*widen*vol**(.5*np.exp(-mid/recent))
        bias=q[4]*n/(n+8*mid)
        out[:,sl]=bias+(q[:,None]-q[4])*adj
        if emp is not None:
            mask=idx>=split
            if mask.any():
                i=idx[mask]
                def score(r):
                    return np.maximum(r*Q[:,None],r*(Q[:,None]-1)).mean()
                main=score(e[mask]-q[:,None]*phase[i])
                alt=score(raw[i]-season[i]-test[:,(i-n)%p])
                weights[sl]=clip(.4+2*(main-alt)/(main+alt+eps),0,.8)
    if n>200:
        other=far(x,W,h,z)
        level+=min(1,(n-200)/200)*h/(h+n/4)*smooth(other-level,min(H,block))
    out+=level+shape
    if emp is not None: out+=(emp-out)*weights
    if log: out=scale*np.sinh(clip(out,-30,30))
    if n<250:
        out+=.4*min(1,(250-n)/100)*(holt(y,m,H)-out[4])
    return np.maximum(out,0) if pos else out

def predict(y,H,m,freq):
    y=np.asarray(y,float)
    seen=np.isfinite(y)
    good=y[seen]
    if not good.size: return np.zeros((9,H))
    if good.min()==good.max(): return np.full((9,H),good[0])
    y=y[np.argmax(seen):]
    seen=np.isfinite(y)
    size=np.max(abs(good))
    with np.errstate(all='ignore'):
        y=y/size
        n=len(y)
        if n<6 or len(good)<4:
            return np.repeat(np.quantile(y[seen],Q),H).reshape(9,H)*size
        m=max(1,int(m))
        if not seen.all():
            d,P=periods(m,freq)
            p=next((j for j in [d,m]+P if 1<j<=n//2),1)
            w=min(n,p if p>1 else 9)
            def local(a):
                b=smooth(np.where(seen,a,0),w)
                r=smooth(seen.astype(float),w)
                return np.where(r>eps,b/np.maximum(r,eps),med(a[seen]))
            t=np.arange(n)%p
            a=y-local(y)
            counts=np.bincount(t[seen],minlength=p)
            vals=a[seen][np.lexsort((a[seen],t[seen]))]
            j=counts.cumsum()-1
            c=(vals[j-counts//2]+vals[j-np.maximum(counts-1,0)//2])/2
            c[counts==0]=0
            y=np.where(seen,y,c[t]+local(y-c[t]))
            y=clip(y,np.min(y[seen]),np.max(y[seen]))
        try:
            out=forecast(y,H,m,freq,seen)
        except (np.linalg.LinAlgError,RuntimeError,FloatingPointError):
            out=np.repeat(np.quantile(y[seen],Q),H).reshape(9,H)
        margin=2*np.ptp(y)
        out=clip(np.nan_to_num(out,nan=med(y)),y.min()-margin,y.max()+margin)
        out=np.nan_to_num(np.sort(out,axis=0)*size)
        if good.min()==0 and np.mean(good==0)>.25 and np.all(good==np.rint(good)):
            out[out<.5]=0
        return out
