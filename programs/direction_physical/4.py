import numpy as np
from scipy.fft import rfft, irfft, next_fast_len

R=np.arange
eps=1e-14

def periods(m,f,n):
    f=f.upper().replace('MIN','T')
    u=f.lstrip('0123456789')
    k=int(f[:len(f)-len(u)] or 1)
    d=round({'S':86400,'T':1440,'H':24,'D':1}.get(u,0)/k)
    a=[m,d,7*d,365 if u=='D' else {'W':52,'M':12,'Q':4}.get(u,0)]
    return sorted(list(dict.fromkeys(int(i) for i in a if 1<i<=n))[:2])

def table(x,p,k):
    # Entry i includes x[i]. Read at i-p for the causal estimate.
    n=len(x)
    k=min(k,1+(n-1)//p)
    start=(k-1)*p
    v=np.r_[np.full(start,np.inf),x]
    a=np.lib.stride_tricks.sliding_window_view(v,start+1)[:,::p].copy()
    a.sort(axis=1)
    cut=k//4
    out=a[:,cut:k-cut].mean(1)
    t=R(start)
    count=1+t//p
    c=count//4
    b=a[:start].cumsum(1)
    out[:start]=(b[t,count-c-1]-np.where(c,b[t,c-1],0))/(count-2*c)
    return out

def climate(x,p,l):
    n=len(x)
    a=table(x,p,28)
    r=np.zeros(n)
    r[3*p:]=x[3*p:]-a[2*p:n-p]
    b=np.zeros(n)
    w=np.zeros(n+1)
    if l>p:
        b[3*p:]=table(r[3*p:],l,8)
        v=b[:-l]
        w[l+1:]=((r[l:]*v).cumsum()/(eps+(v*v).cumsum())).clip(0,1)
        w[:3*l]=0
        r[l:]-=w[l:n]*v
    return a,b,w,r

def project(r,p,h,O):
    # Fit once on the prefix at the earliest origin in this block.
    n=int(O[0])
    i=R(len(r))%p
    s=np.bincount(i[:n],abs(r[:n]),minlength=p)
    s=(s+4*s.sum()/n+eps)/(4+np.bincount(i[:n],minlength=p))
    z=r/s[i]
    c=6*np.median(abs(z[:n]))
    if c==0:
        return 0
    z=z.clip(-c,c)
    size=next_fast_len(n+min(n,int(h[-1])+512),real=True)
    ac=irfft(abs(rfft(z[:n],size))**2,size)[:n]
    if ac[0]<=eps:
        return 0
    ac/=ac[0]
    a=np.zeros(int(h[-1])+512)
    a[:min(len(a),n)]=ac[:len(a)]
    j=R(24)
    C=a[abs(j[:,None]-j)]+.04*np.eye(24)
    fast=np.linalg.solve(C,z[O[:,None]-1-j].T).T@a[j[:,None]+h]
    # Covariance of nested sums via the variance of their difference
    k=2**R(min(n,512).bit_length())
    v=np.empty(len(a)+1)
    v[0]=0
    np.cumsum(a,out=v[1:])
    V=(2*v-1).cumsum()+1
    C=(V[k,None]+V[k]-V[abs(k[:,None]-k)])*.5
    S=np.empty(len(z)+1)
    S[0]=0
    np.cumsum(z,out=S[1:])
    T=S[O,None]-S[O[:,None]-k]
    slow=np.linalg.solve(C+.04*np.diag(k),T.T).T@(v[h+k[:,None]]-v[h])
    return .5*(fast+slow)*s[(O[:,None]-1+h)%p]

def detrend(x):
    i=R(len(x))
    d=len(x)//12
    a=(i-d).clip(0)
    b=(i+d+1).clip(max=len(x))
    s=np.r_[0.,x.cumsum()]
    return x-(s[b]-s[a])/(b-a)

def waves(x,end):
    n=len(x)
    t=(R(end)-n/2)/n
    m=next_fast_len(4*n,real=True)
    y=detrend(x)
    E=e=y@y
    if e<eps:
        return
    r=y
    A=np.empty((16,n))
    f=[]
    def pair(i):
        step=2j*np.pi*f[i]/n
        z=np.full(n,np.exp(step))
        z[0]=np.exp(-step*n/2)
        np.cumprod(z,out=z)
        A[2*i]=z.real
        A[2*i+1]=z.imag
    def fit(B):
        try:
            return np.linalg.solve(B@B.T+1e-9*np.eye(len(B)),B@y)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(B.T,y,rcond=1e-9)[0]
    for i in range(8):
        a=abs(rfft(r,m))
        j=int(np.ceil(10*m/n))
        k=j+a[j:].argmax()
        b,c,d=a[k-1],a[k],a[min(k+1,m//2)]
        u=k+.5*(d-b)/max(eps,2*c-b-d)
        f.append(np.clip(u*n/m,10,n/2))
        pair(i)
        B=A[:2*i+2]
        coef=fit(B)
        r=y-coef@B
        g=r@r
        if e-g<.01*E:
            f.pop()
            break
        e=g
    if not f:
        return
    # Joint Gauss-Newton updates include the sine/cosine amplitudes.
    B=A[:2*len(f)]
    for _ in range(2):
        a,b=fit(B).reshape(-1,2).T
        D=(b[:,None]*B[::2]-a[:,None]*B[1::2])*(2*np.pi*t[:n])
        f=np.clip(f+fit(np.vstack((B,D)))[len(B):].clip(-.5,.5),10,n/2)
        for i in range(len(f)):
            pair(i)
    a,b=fit(B).reshape(-1,2).T
    q=2*np.pi*f[:,None]*t[n:]
    future=a@np.cos(q)+b@np.sin(q)
    return np.r_[a@B[::2]+b@B[1::2],future],round(n/f[0])

def spectral(x,P):
    n=len(x)
    if n<100:
        return
    k=n*2//3
    w=waves(x[:k],n)
    if w is None:
        return
    u,p=w
    y=detrend(x)[k:]
    loss=abs(y-u[k:]).mean()
    if loss>=.9*abs(y).mean():
        return
    r=detrend(x[:k])
    for j in set(P+[p]):
        if 3*j<=k:
            count=min(k//j,28)
            cut=count//4
            a=np.sort(r[-count*j:].reshape(count,j),axis=0)
            fold=a[cut:count-cut].mean(0)
            if loss>=.9*abs(y-fold[R(n-k)%j]).mean():
                return
    return u

def spread(x,p):
    k=len(x)//p
    if k<4 or p==1:
        return np.ones(p)
    a=x[-k*p:].reshape(k,p)
    v=abs(a-np.median(a,axis=0)).mean(0)
    v=(2*v+np.roll(v,1)+np.roll(v,-1))/4
    return np.roll((4+k*(v+eps)/(v.mean()+eps))/(4+k),len(x)%p)

def normal(x,O,h,H,P):
    n=len(x)
    p=P[0] if P else 1
    l=P[-1] if P else 1
    end=R(1,H+1)
    u=spectral(x,P)
    full=waves(x,n+H) if u is not None else None
    if full is None and not P:
        return None,0,0
    start=3*p if full is None else n*2//3
    if full is None:
        a,b,w,r=climate(x,p,l)
    def block(I,d,wave):
        if wave is None:
            T=I[:,None]
            y=a[T-p+(d-1)%p]+w[T]*b[T-l+(d-1)%l]
            past=r[start:]
            J=I-start
        else:
            t=x-wave[:n]
            j=R(n+1)
            window=(n if I[-1]==n else start)//6
            i=(j-window).clip(0)
            s=np.r_[0.,t.cumsum()]
            level=(s-s[i])/np.maximum(j-i,1)
            y=wave[(I[:,None]+d-1).clip(max=len(wave)-1)]+level[I,None]
            past=t[1:]-level[1:-1]
            J=I-1
        mask=(J>=24)&(I>=start)
        if mask.any():
            y[mask]+=project(past,p,d,J[mask])
        return y.ravel()
    rows=block(O,h,u if full is not None else None)
    return np.r_[rows,block(np.array([n]),end,full and full[0])],start,.5 if full is None else .9

def candidates(x,o,h,P,O,H):
    s=np.r_[0.,x.cumsum()]
    I=np.r_[O,len(x)]
    idx=np.searchsorted(I,o)
    def avg(k,end=I):
        a=(end-k).clip(0)
        return (s[end]-s[a])/np.maximum(1,end-a)
    last=x[o-1]
    ix=I[:,None]-1-R(min(96,len(x)))
    med=np.median(x[ix.clip(0)],axis=1)
    for i in np.flatnonzero(I<ix.shape[1]):
        med[i]=np.median(x[:I[i]])
    A=[last,avg(4)[idx],avg(24)[idx],avg(96)[idx],med[idx]]
    p=P[0] if P else 1
    k=np.minimum(max(p,4,H//2),I//2)
    u=avg(k)
    d=(u-avg(k,I-k))/k
    level=(u+d*(k-1)*.5)[idx]
    k,d=k[idx],d[idx]
    trend=d*k*(1-np.exp(-h/k))
    A.extend([level+trend,last+.5*trend,level+d*np.minimum(h,2*k)])
    for j in P:
        i=o-j+(h-1)%j
        repeat=np.where(o>=j,x[i],last)
        count=(I//j).clip(1,4)
        # Reuse the index of the last completed cycle for each phase.
        a=repeat.copy()
        for z in range(1,4):
            mask=o>=(z+1)*j
            a[mask]+=x[i[mask]-z*j]
        a/=count[idx]
        shift=(avg(j)-avg(j*count))[idx]
        A.extend([repeat,a,a+shift,a+shift+trend])
    return A

def forecast(x,good,H,P):
    n=len(x)
    # Sample origins and leads more densely close to the forecast boundary.
    reach=min(n-2,max(n//2,min(4*H,2*n//3)))
    O=n-np.unique(np.r_[1,2,4,np.linspace(1,reach,min(20,reach)).astype(int)])[::-1]
    O=O[O>=2]
    leads=np.unique(np.rint(np.geomspace(1,min(H,n-2),80))).astype(int)
    o=np.r_[np.repeat(O,len(leads)),np.full(H,n)]
    h=np.r_[np.tile(leads,len(O)),R(1,H+1)]
    target=o+h-1
    j=target[:-H].clip(max=n-1)
    valid=(target[:-H]<n)*good[j]
    if not valid.any():
        valid=target[:-H]<n
    A=candidates(x,o,h,P,O,H)
    norm,start,cap=normal(x,O,leads,H,[p for p in P if 3*p<=n])
    if cap:
        A.append(np.where(o>=start,norm,A[1]))
    A=np.array(A)
    # Triangular windows in log lead. Move unsupported knots inward.
    g=np.log(h)
    width=max(.01,g[:-H][valid].max())
    grid=np.linspace(0,width,min(7,2+int(width)))
    B=(1-abs(grid[:,None]-g)/(grid[1]-grid[0])).clip(0)
    B[-1,g>=width]=1
    rec=valid*np.exp((o[:-H]-n)*2/reach)
    W=B[:,:-H]*rec
    pool=rec/rec.sum()
    W+=.5*pool
    W/=W.sum(1,keepdims=True)
    E=A[:,:-H]-x[j]
    mae=W@abs(E).T
    temp=(mae.min(1,keepdims=True)+eps)
    weights=(temp/(mae+eps))**6
    weights/=weights.sum(1,keepdims=True)
    # Exponentiated subgradient steps on absolute ensemble error.
    for step in (1.,.7,.5):
        grad=(W*np.sign(weights@E))@E.T
        weights*=np.exp((-step*grad/temp).clip(-6,6))
        weights/=weights.sum(1,keepdims=True)
    pred=np.einsum('ij,ij->j',weights.T@B,A)
    if cap:
        v=B[:,:-H]*(rec*(o[:-H]>=start))
        ratio=(v@abs(norm[:-H]-x[j])+eps)/(v@abs(pred[:-H]-x[j])+eps)
        threshold=1.15+2*np.sqrt((v*v).sum(1)+eps)/(v.sum(1)+eps)
        mix=cap*((threshold-ratio)/.4).clip(0,1)@B
        pred+=np.where(o>=start,mix*(norm-pred),0)
    low,high=x.min(),x.max()
    margin=.5*(high-low)
    pred=pred.clip(low-margin,high+margin)
    if low>=0:
        pred=pred.clip(0)
    # Calibrate on blended errors, fitting scale factors across horizons.
    err=x[j]-pred[:-H]
    size=W@abs(err)
    p=P[0] if P else 1
    phase=spread(x,p)[target%p]
    cs=np.empty(n)
    cs[0]=0
    np.cumsum(abs(np.diff(x)),out=cs[1:])
    k=np.minimum(o-1,max(12,p))
    recent=(cs[o-1]-cs[o-1-k])/k
    F=np.array([phase,recent,abs(pred)])
    w=W.sum(0)
    mu=F[:,:-H]@w/w.sum()
    F=(F/(mu[:,None]+eps)-1).clip(-1,3)
    X=F[:,:-H]
    Y=abs(err)/(size@B[:,:-H]+eps)-1
    coef=np.linalg.solve((X*w)@X.T+.25*np.eye(3),X@(w*Y))
    scale=(1+coef.clip(0,1)@F).clip(.15,4)
    r=err/scale[:-H]
    ix=r.argsort()
    # Borrow more observations for the tails than for the center.
    fraction=np.minimum(.5,6*(W*W).sum(1,keepdims=True))
    cw=(W+fraction*(pool-W))[:,ix].cumsum(1)
    levels=R(1,10)*.1
    q=r[ix[np.array([np.searchsorted(c,levels) for c in cw])]]
    q[:,4]=0
    q[:,:4]=q[:,:4].clip(max=0)
    q[:,5:]=q[:,5:].clip(0)
    return pred[-H:]+(q.T@B[:,-H:])*scale[-H:]

def predict(y,H,m,freq):
    """Return rows for 0.1, ..., 0.9 and columns for leads 1, ..., H."""
    y=np.asarray(y,float)
    ok=np.isfinite(y)
    if not ok.any():
        return np.zeros((9,H))
    y=y[ok.argmax():]
    good=np.isfinite(y)
    v=y[good]
    if v.max()==v.min():
        return np.full((9,H),v[0])
    # Limit an isolated extreme only when the next magnitude is nonzero.
    factor=abs(v).max()
    if len(v)>=4:
        second=np.partition(abs(v),-2)[-2]
        if 0<second<factor/64:
            factor=64*second
            v=v.clip(-factor,factor)
    root=v.min()>=0
    x=v/factor
    if root:
        x=np.sqrt(x)
    n=len(y)
    if len(v)<n:
        x=x[good.cumsum()-1]
    if n<4:
        q=np.tile(np.quantile(x,R(1,10)*.1)[:,None],(1,H))
    else:
        q=forecast(x,good,H,periods(m,freq,n))
    if root:
        q=q.clip(0)**2
    with np.errstate(over='ignore',under='ignore'):
        return np.maximum.accumulate(np.nan_to_num(q*factor),axis=0)
