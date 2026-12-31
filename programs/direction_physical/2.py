import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.ndimage import uniform_filter1d

A=np.arange
eps=1e-100

def periods(m,f,n):
    f=f.upper().split('-')[0]
    unit=f.lstrip('0123456789')
    k=int(f[:len(f)-len(unit)] or 1)
    unit={'MS':'M','ME':'M','QS':'Q','QE':'Q'}.get(unit,unit)
    d={'S':86400,'T':1440,'MIN':1440,'H':24,'D':1}.get(unit,0)/k
    other=[d,7*d,365*d] if d else [{'W':52,'M':12,'Q':4}.get(unit,0)/k]
    if d>n/3: other.append(d/24)
    out=[]
    for p in [m]+other:
        if 2<=p<=n//3 and p==int(p) and p not in out:
            out.append(int(p))
    return sorted(out[:2])

def prefix(x):
    s=np.empty(x.size+1)
    s[0]=0
    x.cumsum(out=s[1:])
    return s

def mean_at(x,t,k):
    s=prefix(x)
    j=np.maximum(0,t-k)
    return (s[t]-s[j])/(t-j)

# Row i contains only observations strictly before i.
def normal(x,p,k):
    n=len(x)
    k=min(k,n//p)
    u=np.empty(n+k*p)
    u[:k*p]=np.inf
    u[k*p:]=x
    v=np.lib.stride_tricks.sliding_window_view(u,(k-1)*p+1)[:,::p]
    b=np.ascontiguousarray(v)
    b.sort()
    z=np.zeros(n+p)
    j=p*k
    cut=k//4
    z[j:]=b[j:,cut:k-cut].mean(1)
    if k>1:
        i=A(p,j)
        c=i//p
        d=c//4
        b[:j].cumsum(1,out=b[:j])
        z[p:j]=(b[i,c-d-1]-np.where(d,b[i,d-1],0))/(c-2*d)
    return z

def phase(x,p,center):
    k=len(x)//p
    u=x[-k*p:].reshape(k,p)
    if center: u=u-np.median(u,axis=0)
    a=abs(u).mean(0)
    i=A(p)-len(x)%p
    b=(2*a[i]+a[i-1]+a[(i+1)%p])*.25
    return (k*b/(b.mean()+eps)+4)/(k+4)

def project(r,p,t,H,leads,replay):
    n=len(r)
    scale=phase(r,p,False)
    z=r/scale[A(n)%p]
    b=6*np.median(abs(z))
    if b==0: return
    z=z.clip(-b,b)
    L=next_fast_len(2*n,real=True)
    c=irfft(abs(rfft(z,L))**2,L)[:n]
    c/=c[0]+eps
    if len(c)<=512+H: c=np.pad(c,(0,513+H-len(c)))
    h=A(1,H+1)
    def solve(C,B,X):
        V=X@np.linalg.inv(C+.04*np.diag(C.diagonal()+eps))
        return V[:-1]@B[:,leads],V[-1]@B
    j=A(24)
    short=z[t[:,None]-1-j]
    w=2**A(min(10,n.bit_length()))
    u=prefix(z)
    slow=u[t,None]-u[np.maximum(t[:,None]-w,0)]
    if replay is not None:
        past=(replay/scale[A(n)%p]).clip(-b,b)
        short[:-1]=past[t[:-1,None]-1-j]
        u=prefix(past)
        slow[:-1]=u[t[:-1],None]-u[np.maximum(t[:-1,None]-w,0)]
    a,b=solve(c[abs(j[:,None]-j)],c[j[:,None]+h],short)
    s=prefix(c)
    # Double sums of the symmetric covariance kernel over nested windows.
    q=prefix(s[1:]*2-c[0])
    C=(q[w[:,None]]+q[w]-q[abs(w[:,None]-w)])/2
    B=s[w[:,None]+h]-s[h]
    d,e=solve(C,B,slow)
    return .5*(a+d)*scale[(t[:-1,None]+leads)%p],.5*(b+e)*scale[(t[-1]+h-1)%p]

def detrend(x):
    return x-uniform_filter1d(x,len(x)//6|1)

def waves(x,total):
    n=len(x)
    L=next_fast_len(2*n,real=True)
    time=(A(n)-(n-1)/2)*(2*np.pi/n)
    # Form the complex exponential by blocks, with double precision phase.
    block=128
    col=A(block)*(2j*np.pi/n)
    row=(A(0,n,block)-(n-1)/2)*(2j*np.pi/n)
    U=np.empty((16,n))
    def pair(i,v):
        z=(np.exp(v*row)[:,None]*np.exp(v*col)).ravel()[:n]
        U[i]=z.real
        U[i+1]=z.imag
    gram=np.empty((16,16))
    rhs=np.empty(16)
    def fit(i,k):
        V=U[i:k]
        gram[i:k,:k]=V@U[:k].T
        gram[:i,i:k]=gram[i:k,:i].T
        rhs[i:k]=V@x
        return np.linalg.solve(gram[:k,:k]+np.eye(k)*n*1e-8,rhs[:k])
    r=x
    f=[]
    energy=old=x@x
    start=int(np.ceil(10*L/n))
    for i in range(0,16,2):
        a=abs(rfft(r,L))
        j=start+a[start:].argmax()
        l,v,u=a[j-1],a[j],a[min(j+1,L//2)]
        shift=.5*(u-l)/(2*v-l-u+eps) if v>max(l,u) else 0
        freq=min(n/2,max(10,(j+shift)*n/L))
        pair(i,freq)
        coef=fit(i,i+2)
        err=x-coef@U[:i+2]
        new=err@err
        if old-new<=.01*energy: break
        f.append(freq)
        r,b,old=err,coef,new
    if not f: return
    f=np.array(f)
    k=2*len(f)
    V=U[:k]
    for _ in range(2):
        # A joint Gauss-Newton update, projecting out the amplitude columns.
        amp=np.hypot(b[::2],b[1::2])+eps
        D=((b[1::2]/amp)[:,None]*V[::2]-(b[::2]/amp)[:,None]*V[1::2])*time
        M=D@V.T
        S=D@D.T-M@np.linalg.solve(gram[:k,:k]+np.eye(k)*n*1e-8,M.T)
        step=np.linalg.solve(S+np.eye(len(f))*n*1e-6,D@r)/amp
        f=(f+step.clip(-.25,.25)).clip(10,n/2)
        for i,v in enumerate(f): pair(i*2,v)
        b=fit(0,k)
        r=x-b@V
    a=f[:,None]*((A(n,total)-(n-1)/2)*(2*np.pi/n))
    pred=np.concatenate((x-r,b[::2]@np.cos(a)+b[1::2]@np.sin(a)))
    return pred,round(n/f[0])

def test_waves(x,P,H):
    n=len(x)
    k=2*n//3
    u=detrend(x[:k])
    pred=waves(u,n)
    if pred is None: return
    pred,cycle=pred
    y=detrend(x)[k:]
    err=abs(y).mean()
    for p in set(P+[cycle]):
        fold=u[k%p:].reshape(-1,p).mean(0)
        err=min(err,abs(y-fold[A(n-k)%p]).mean())
    if abs(y-pred[k:]).mean()<.9*err:
        v=waves(detrend(x),n+H)
        if v is not None: return pred,v[0]

def prior(x,P,wave,T,I,h,H,leads,J):
    n=len(x)
    t=T[I]
    replay=None
    p=P[0] if P else 1
    if wave is None:
        b=normal(x,p,28)
        f=b[t+h%p]
        r=x-b[:n]
        r[:p]=0
        if len(P)>1:
            q=P[1]
            a=normal(r[p:],q,8)
            a=np.concatenate((np.zeros(p),a))
            beta=(prefix(r*a[:n])/(prefix(a[:n]**2)+eps)).clip(0,1)
            f+=beta[t]*a[t+h%q]
            r-=beta[:n]*a[:n]
        start=p
    else:
        # Replay uses only the wave fit frozen at the start of the holdout.
        def residual(u):
            out=u.copy()
            out[0]=0
            out[1:]-=mean_at(u,A(1,n),n//6)
            return out
        old,new=wave
        u=x-old
        f=old[np.minimum(t+h,n-1)]+mean_at(u,T,n//6)[I]
        replay=residual(u)
        u=x-new[:n]
        f[-H:]=new[n:]+u[-(n//6):].mean()
        r=residual(u)
        start=0
    if n-start>=24:
        j=np.searchsorted(T,start+24)
        z=project(r[start:],p,T[j:]-start,H,leads,replay)
        if z:
            ok=I[:-H]>=j
            f[:-H][ok]+=z[0][I[:-H][ok]-j,J[ok]]
            f[-H:]+=z[1]
    return f

def candidates(x,P,T,I,h):
    t=T[I]
    s=prefix(x)
    def avg(k):
        j=np.maximum(0,T-k)
        return (s[T]-s[j])/(T-j)
    last=x[T-1]
    few=avg(4)
    v=avg(32)
    idx=T[:,None]-1-A(min(49,len(x)))
    block=np.where(idx>=0,x[idx],np.inf)
    block.sort()
    mid=np.minimum(T,49)
    rows=A(len(T))
    med=(block[rows,mid//2]+block[rows,(mid-1)//2])*.5
    F=[last[I],few[I],v[I],med[I],avg(256)[I]]
    for k in (4,min(64,max(2,len(x)//6))):
        a=avg(k)
        slope=(a-avg(2*k))*2/k
        F.append(a[I]+slope[I]*(k/2+2*k*(-np.expm1(-(h+1)/(2*k)))))
    for p in P:
        j=t+h%p-p
        F.append(x[j])
        end=(len(x)+p-1)//p*p
        tail=np.zeros(end)
        tail[:len(x)]=x
        U=tail.reshape(-1,p)
        U.cumsum(0,out=U)
        tail[5*p:]-=tail[:-5*p].copy()
        a=tail[j]/np.minimum(5,j//p+1)
        F.append(a)
        F.append(a+(.8*(avg(p)-avg(5*p)))[I])
        # Level adjustment over the most recent part of the cycle.
        k=min(8,p)
        times=T[None,:]-1-A(k)[:,None]
        r=times-p
        gap=np.where(r>=0,x[times]-tail[r]/np.minimum(5,np.maximum(1,r//p+1)),0)
        F.append(a+.8*gap.mean(0)[I])
    return np.array(F)

def quant(x,w,q):
    i=x.argsort()
    w=w[i]
    return np.interp(q*w.sum(),w.cumsum()-.5*w,x[i])

def predict(y,H,m,freq):
    """Forecast deciles, from 0.1 to 0.9, with one column per lead."""
    y=np.asarray(y,float)[-8192:]
    good=np.isfinite(y)
    ix=np.flatnonzero(good)
    if not len(ix): return np.zeros((9,H))
    v=y[ix]
    if v.min()==v.max(): return np.full((9,H),v[0])
    nonneg=v.min()>=0
    scale=abs(v).max()
    v=np.sqrt(v)/np.sqrt(scale) if nonneg else v/scale
    # Missing targets never enter the loss. Carry forward only inside gaps.
    gap=int(len(y)-1-ix[-1])
    H+=gap
    good=good[ix[0]:ix[-1]+1]
    n=len(good)
    x=v if len(v)==n else v[good.cumsum()-1]
    P=periods(m,freq,n)
    wave=test_waves(x,P,H) if n>=100 else None
    S=P.copy()
    if 1<m<=n//2 and m not in S: S.append(int(m))
    lo=max(n//5,1,*S)
    if wave is not None: lo=2*n//3
    # Stratified origins, with denser lead sampling near the forecast origin.
    k=min(n-lo,72)
    i=A(k)
    T=np.append(lo+((i+(i*.618)%1)*(n-lo)/k).astype(int),n)
    edges=[0]
    while edges[-1]<H:
        a=edges[-1]*2+2
        edges.append(H if H-a<a//4 else a)
    leads=np.array([j for a,b in zip(edges,edges[1:]) for j in
                    (range(a,b) if b-a<=4 else (a,(2*a+b)//3,(a+2*b)//3,b-1))])
    j,I=np.where(leads[:,None]+T[:-1]<n)
    h=leads[j]
    keep=good[T[I]+h]
    h=np.concatenate((h[keep],A(H)))
    I=np.concatenate((I[keep],np.full(H,k)))
    t=T[I]
    u=t+h
    y=x[np.minimum(u,n-1)]
    F=candidates(x,S,T,I,h)
    low=0 if nonneg else -2
    F=F.clip(low,2)
    use=bool(P) or wave is not None
    if use:
        base=prior(x,P,wave,T,I,h,H,leads,j[keep]).clip(low,2)
    # Covariates for the conditional absolute error.
    vol=mean_at(np.abs(np.diff(x,prepend=x[0])),T,24)[I]
    features=[vol]
    for p in P:
        if n>=4*p: features.append(phase(x,p,True)[u%p])
    N=len(h)-H
    cut=h[:N].searchsorted(edges)
    weights=np.exp(3*(u[:N]-n)/n)
    center=np.empty(len(h))
    result=np.empty((9,H))
    bands=[]
    ne=0
    for a,b,start,end in zip(edges,edges[1:],cut,cut[1:]):
        r=slice(start,end)
        f=slice(N+a,N+b)
        if end>start:
            w=weights[r]
            w=w/w.sum()
            wt=np.bincount(I[r],w)
            ne=1/(wt@wt)
            errors=y[r]-F[:,r]
            mae=abs(errors)@w
            power=2+8*ne/(ne+16)
            mix=((mae.min()+eps)/(mae+eps))**power
            mix/=mix.sum()
            diff=mix@errors
            bias=quant(diff,w,.5)*ne/(ne+24)
            center[r]=(y[r]-diff+bias).clip(low,2)
            share=0
            if use:
                ref=abs(y[r]-center[r])@w
                ratio=(abs(y[r]-base[r])@w)/(ref+eps)
                share=(.9 if wave is not None else .5)*np.clip((1.15+2/np.sqrt(ne)-ratio)/.4,0,1)
                center[r]+=share*(base[r]-center[r])
        elif not a:
            mix=np.eye(1,len(F))[0]
            bias=0
            share=(.9 if wave is not None else .5) if use else 0
        center[f]=(mix@F[:,f]+bias).clip(low,2)
        if use: center[f]+=share*(base[f]-center[f])
        bands.append((r,f,slice(a,b),ne))
    features.append(abs(center))
    X=np.array(features)
    X=np.log(.25+X/(X.mean(1,keepdims=True)+eps))
    err=y[:N]-center[:N]
    d=len(X)
    gram=np.eye(d)*16
    rhs=np.zeros(d)
    if N:
        # Center within lead bands before fitting log error scale.
        start=np.unique(cut[:-1])
        start=start[start<N]
        g=np.searchsorted(start,A(N),side='right')-1
        def group(v):
            return np.add.reduceat(v*weights,start,axis=-1)
        mass=group(1)
        B=X[:,:N]
        B=B-(group(B)/mass)[:,g]
        a=abs(err)
        z=np.log(.25+a/((group(a)/mass)[g]+eps))
        gram+=(B*weights)@B.T
        rhs+=B@(weights*z)
    coef=np.linalg.solve(gram,rhs).clip(0,1)
    size=np.exp((coef@X).clip(-2,2))
    std=err/size[:N]
    q=A(1,10)/10
    limits=np.zeros(9)
    seen=False
    for r,f,out,ne in bands:
        if r.stop>r.start:
            raw=quant(std[r],weights[r],q)
            w=min(1,ne/16) if seen else 1.
            limits=np.maximum.accumulate(w*raw+(1-w)*limits)
            seen=True
            limits[:5]=np.minimum(limits[:5],0)
            limits[4:]=np.maximum(limits[4:],0)
        result[:,out]=center[f]+limits[:,None]*size[f]
    result=result[:,gap:]
    if nonneg: result=result.clip(min=0)**2
    with np.errstate(over='ignore'):
        return np.nan_to_num(result*scale)
