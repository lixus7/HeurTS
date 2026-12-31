import numpy as np

E=1e-12
Q=np.arange(1,10)/10
med=np.median
clip=np.clip
def avg(x):
    return np.mean(abs(x))

def smooth(x,r):
    if not r: return x
    a=np.concatenate((x[...,-r:],x,x[...,:r]),axis=-1)
    s=np.cumsum(a,axis=-1)
    return (s[...,2*r:]-s[...,:-2*r]+a[...,:-2*r])/(2*r+1)

def calendar(freq,m,n):
    f=str(freq).upper()
    u=f.lstrip('0123456789')
    a=int(f[:len(f)-len(u)] or 1)
    d=round(dict(S=83840,T=1440,MIN=1440,H=24).get(u,0)/a)
    p=[m,d,d*7]
    if u.startswith('D'): p.extend([round(7/a),round(365/a)])
    if u.startswith('W'): p.append(round(52/a))
    if u.startswith('M') and u!='MIN': p.append(round(12/a))
    if u.startswith('Q'): p.append(round(4/a))
    return sorted(set(i for i in p if 2<=i<=n//2)),d

def nanmed(x):
    n=np.isfinite(x).sum(1)
    j=np.arange(len(n))
    a=np.sort(x,axis=1)
    return .5*(a[j,n//2]+a[j,(n-1)//2])

def fill(x,ok,p):
    z=np.arange(len(x))
    if not p: return x[np.maximum.accumulate(np.where(ok,z,0))]
    k=(-len(x))%p
    b=np.pad(x,(k,0),constant_values=np.nan).reshape(-1,p)
    def center(b):
        good=np.isfinite(b).any(1)
        t=np.where(good)[0]
        return np.interp(np.arange(len(b)),t,nanmed(b[good]))
    l=center(b)
    b=b-l[:,None]
    good=np.isfinite(b).any(0)
    v=np.zeros(p)
    v[good]=nanmed(b[:,good].T)
    return np.where(ok,x,(l[:,None]+v).ravel()[k:])

def season(x,p):
    k=min(len(x)//p,40)
    b=x[-k*p:].reshape(k,p)
    r=min(p//3,round(p/24))
    if k>=4:
        y=b-med(b,1)[:,None]
        e=y-med(y,0)
        s=smooth(med(abs(e),0),r)
        s=1.48*(.75*s+.25*med(s))+E
        bad=abs(e)>4*s
        if bad.mean()<.1:
            j=np.flatnonzero(~bad)
            if len(j):
                b.ravel()[:j[-1]+1]-=(e-clip(e,-4*s,4*s)).ravel()[:j[-1]+1]
    l=b.mean(1)
    slope=np.gradient(l)
    y=b-l[:,None]-slope[:,None]*((np.arange(p)+.5)/p-.5)
    if k>=4:
        c=med(y,0)
        y=c+clip(y-c,-3*s,3*s)
    w=np.exp((np.arange(k)-k)/10)
    w/=w.sum()
    def shrink(a):
        t=w@a
        v=w@np.mean(a*a,1)-t@t/p
        return t*max(0,1-2*v/(1/(w@w)-1)/(t@t/p+E*E))
    a=smooth(y,r)
    t=shrink(a)+shrink(y-a)
    return t-t.mean()

# Joint frequency updates, with time measured in records.
def waves(x,H):
    x=x[-1536:]
    n=len(x)
    r=min(64,n//10)
    s=np.cumsum(np.r_[0.,np.pad(x,r,mode='reflect')])
    y=x-(s[2*r+1:]-s[:-2*r-1])/(2*r+1)
    def fit(n,h,count,test):
        t=(np.arange(n)-n/2)*(2*np.pi/n)
        z=y[:n]
        err=z
        f=np.array([])
        best=0
        loss=.85*(y[n:]@y[n:])
        def basis(length):
            step=np.exp((2j*np.pi/n)*f)
            phase=np.empty((len(f),length),complex)
            phase[:]=step[:,None]
            phase[:,0]=np.exp(-1j*np.pi*f)
            np.cumprod(phase,axis=1,out=phase)
            return np.vstack((phase.real,phase.imag))
        for i in range(count):
            spec=abs(np.fft.rfft(err,4*n))
            spec[:4*max(3,n//(3*r))]=0
            j=spec.argmax()
            if spec[j]**2<.018*n*(err@err+E*E): break
            f=np.append(f,j/4)
            for _ in range(2):
                b=basis(n)
                c=np.linalg.solve(b@b.T+E*np.eye(len(b)),b@z)
                v,w=np.split(c,2)
                g=t*(w[:,None]*b[:len(f)]-v[:,None]*b[len(f):])
                f+=clip(np.linalg.solve(g@g.T+(E+1e-8*(z@z))*np.eye(len(f)),g@(z-c@b)),-.25,.25)
            pred=c@basis(n+h)
            err=z-pred[:n]
            if test:
                e=y[n:]-pred[n:]
                if e@e<loss: loss,best=e@e,i+1
            else: best=pred
        return best
    k=2*n//3
    count=fit(k,n-k,10,True)
    if count: return fit(n,H,count,False)
    return 0

def means(x,w):
    n=len(x)
    s=np.r_[0.,x.cumsum()]
    L=np.empty((len(w),n))
    for a,i in zip(L,w):
        a[:i]=s[1:i+1]/np.arange(1,i+1)
        a[i:]=(s[i+1:]-s[1:-i])/i
    return L.T

# Variance of partial sums for exponential kernels and intrinsic random walk.
def distant(x,w,h,L):
    n=len(x)
    u=2**np.arange(int(np.log2(n/5))+1)
    tau=np.r_[.05,u]
    rho=np.exp(-1/tau)
    def V(k):
        a=np.asarray(k,dtype=float)[...,None]
        v=a*(1+rho)/(1-rho)-2*rho*(-np.expm1(-a/tau))/(1-rho)**2
        return np.concatenate((v,-a*(a*a-1)/6),axis=-1)
    s=np.r_[0.,np.cumsum(x)]
    y=np.array([avg(s[2*i:]+s[:-2*i]-2*s[i:-i])**2 for i in u])
    A=(4*V(u)-V(2*u))/np.maximum(y[:,None],E**2)
    norm=np.linalg.norm(A,axis=0)+E
    A/=norm
    # projected gradient on normalized variance components
    G=A.T@A
    b=A.sum(0)
    c=np.zeros_like(b)
    for _ in range(48): c=np.maximum(0,c+(b-G@c)/len(b))
    c/=norm
    def v(k): return V(k)@c
    a=w[:,None]
    C=(v(a)+v(w)-v(abs(a-w)))/(2*a*w)
    # Cross covariance of future point with nested past averages
    # Separable geometric sums avoid constructing a lag-by-kernel table.
    B=(np.exp(-h[:,None]/tau)*c[:-1])@((-np.expm1(-a/tau)/((1-rho)*a)).T)
    B-=c[-1]*(h[:,None]+(w-1)/2)/2
    R=np.diff(np.eye(len(w)),axis=0)
    M=R@C@R.T
    return L[-1]+(B-C[-1])@R.T@np.linalg.solve(M+np.eye(len(R))*(.01*np.trace(M)/len(R)+E**2),R@L)

def similar(x,p,H):
    k=min(35,len(x)//p)
    b=x[-k*p:].reshape(k,p)
    a=b-b.mean(1)[:,None]
    # Pair every weekday with the other weekdays in adjacent weeks.
    weeks=b[-7*(k//7):].reshape(-1,7,p)
    cost=abs(weeks[1:,:,None]-weeks[:-1,None,:]).mean(0)
    cost=(cost+cost.swapaxes(0,1))/2
    cost=smooth(cost,max(1,p//24))
    cost=.7*cost+.3*cost.mean((0,1))+E
    days=np.arange(min(7,(H+p-1)//p))[:,None]
    lag=np.r_[1:15,21,28]
    idx=days-lag
    idx-=7*np.maximum(0,(idx+7)//7)
    wt=(cost[days,idx%7]**-4)*(idx>=-k)[...,None]*np.exp(idx[...,None]/21)
    vals=a[np.maximum(idx,-k)]
    order=vals.argsort(1)
    wt=np.take_along_axis(wt,order,1)
    t=wt.cumsum(1)/wt.sum(1,keepdims=True)
    wt=np.diff(clip(t,.25,.75),axis=1,prepend=.25)*2
    return np.resize((wt*np.take_along_axis(vals,order,1)).sum(1),H)

def holt(x,H,p):
    n=len(x)
    t=np.zeros(n+H)
    pos=x.min()>E
    if p>1 and n>=2*p:
        z=np.log(x) if pos else x
        t=season(z.copy(),p)[(np.arange(n+H)-n)%p]
        x=x/np.exp(t[:n]) if pos else x-t[:n]
    a,b,d=[i.ravel() for i in np.meshgrid([.1,.3,.55,.8,1],[0,.05,.2,.5,1],[.7,.9,.97,1])]
    l=np.empty((n,len(a)))
    g=np.zeros_like(l)
    l[0]=x[0]
    for i in range(1,n):
        f=l[i-1]+d*g[i-1]
        l[i]=f+a*(x[i]-f)
        g[i]=d*g[i-1]+b*(l[i]-f)
    D=np.cumsum(d**np.arange(1,H+1)[:,None],axis=0)
    err=0
    for h in np.unique(np.linspace(1,min(H,n//2),10).astype(int)):
        err+=np.mean(abs(x[h:,None]-l[:-h]-D[h-1]*g[:-h]),0)
    w=((err.min()+E)/(err+E))**6
    v=(l[-1]+D*g[-1])@(w/w.sum())
    return v*np.exp(t[n:]) if pos else v+t[n:]

def phase(x,p):
    k=min(128 if p==1 else 28,len(x)//p)
    b=x[-k*p:].reshape(k,p)
    s=smooth(np.mean(abs(b-med(b,0)),0),round(p/24))
    scale=(4+k*(s+E)/(s.mean()+E))/(4+k)
    def dist(a):
        if p>=12:
            a=np.vstack((a,np.roll(a,1,1),np.roll(a,-1,1)))
        j=Q*(len(a)-1)
        a=np.sort(a,axis=0)
        return a[j.astype(int)]*(1-j%1)[:,None]+a[np.ceil(j).astype(int)]*(j%1)[:,None]
    return scale,dist(b),dist(b[:k//2]),len(x)-(k-k//2)*p

def level(x,H,P,p,ok,scale,emp):
    n=len(x)
    h=np.arange(1,H+1)
    w=np.unique(np.r_[3**np.arange(int(np.log(n)/np.log(3))+1),n])
    if w[-2]>.8*n: w=np.delete(w,-2)
    def diff(i): return avg(x[i:]-x[:-i])
    l=max(1,min(H,n//6))
    drift=clip((diff(2*l)/(diff(l)+E)-1)/.42,0,1)
    noise=clip((diff(1)/(diff(min(n-1,13))+E)-.2)/.8,0,1)
    short=clip(1-n/110,0,1)
    drift+=short*(1-drift)

    block=min(max(3,p),max(3,n//4))
    b=x[-(n//block)*block:].reshape(-1,block)
    base=med(b,1)
    z=np.interp(np.arange(n),n-(np.arange(len(b))[::-1]+.5)*block,base)
    def bound(a,c,r):
        s=(1.48*med(abs(a-c))+.12*avg(a-c)+E)*r
        return c+clip(a-c,-s,s)
    robust=bound(z,med(z),1.5+4*drift)+bound(x-z,0,1+4*drift)
    L=np.hstack((means(x,w[w<block]),means(robust,w[w>=block])))
    F=-np.diff(L,axis=1)
    W=w[:-1]
    prior=np.exp(-h[:,None]/(2.5*W))*np.minimum(1,n/(6*W))
    prior=(prior+(1-prior)*drift)*(1-noise*(1-.65*short)/np.sqrt(W))
    # Recent same-phase departures, centered within the preceding cycle.
    lags=[i for i in P if i<=n//3]
    extra=means(x,np.asarray(lags,dtype=int))
    def features(t,j):
        if not lags: return F[t]
        same=[np.where(t>=i-1,x[t+1+(j-1)%i-i]-extra[t,k],0)
              for k,i in enumerate(lags)]
        return np.column_stack([F[t]]+same)
    ends=np.unique(np.minimum(H,np.ceil(3.**np.arange(0,9)).astype(int)))
    lo=np.r_[1,ends[:-1]+1]
    centers=(lo+ends)/2
    valid=np.flatnonzero(ok)[1:]
    if not len(valid): valid=np.arange(1,n)
    count=min(320,len(valid))
    ix=np.arange(count)
    # Keep at least 250 distinct targets when available.
    first=np.minimum(np.searchsorted(valid,ends*1.5),max(0,len(valid)-250))
    span=len(valid)-first
    rank=ix/count
    rank=rank+(rank**1.4-rank)*clip(span[:,None]/count-1,0,1)
    u=valid[len(valid)-1-(span[:,None]*rank).astype(int)]
    j=lo[:,None]+ix*137%(ends-lo+1)[:,None]
    j=np.minimum(j,np.maximum(1,u*2//3))
    t=u-j
    X=features(t.ravel(),j.ravel()).reshape(*t.shape,-1)
    y=x[u]-L[t,-1]-(X[:,:,:len(W)]*prior[j-1]).sum(2)
    size=X.shape[2]
    lam=(.025+1.5*centers/n+12/n)[:,None]
    pen=lam*((X*X).mean(1)+.08*(y*y).mean(1,keepdims=True)+E**2)
    pen[:,len(W):]*=2
    def solve(A):
        B=A.swapaxes(1,2)/count
        G=B@X
        G.reshape(len(G),-1)[:,::size+1]+=pen
        return np.linalg.solve(G,B@y[:,:,None])
    c=solve(X)
    e=y-(X@c)[:,:,0]
    c=clip(solve(X*np.minimum(1,(abs(e).mean(1,keepdims=True)+E)/(abs(e)+E))[:,:,None]),-.8,.8)
    e=y-(X@c)[:,:,0]
    phase=(u-n)%p
    r=e/scale[phase]
    q=np.sort(r,axis=1)[:,np.rint(Q*(count-1)).astype(int)]
    quant=(q-q[:,4:5])*(1+min(.35,(size+1)/count+.6*p/n))+q[:,4:5]*n/(n+4*centers[:,None]+20)
    mix=np.zeros(len(ends))
    if emp:
        test,start,raw=emp
        keep=u>=start
        def score(err):
            return (np.maximum(err*Q[:,None,None],err*(Q[:,None,None]-1))*keep).sum((0,2))
        main=score(e-quant.T[:,:,None]*scale[phase])
        alt=score(raw[u]-test[:,phase])
        mix=np.where(keep.any(1),clip(.4+2*(main-alt)/(main+alt+E),0,.8),0)
    def interp(a):
        return np.array([np.interp(h,centers,i) for i in a.T])
    pred=L[-1,-1]+prior@F[-1]
    c=interp(c[:,:,0])
    pred+=F[-1]@c[:len(W)]
    if n>200:
        other=distant(x,w,h,L[-1])
        pred+=clip((n-200)/200,0,1)*h/(h+n/4)*(other-pred)
    for l,i,beta in zip(extra[-1],lags,c[len(W):]):
        pred+=(x[-i+(h-1)%i]-l)*beta
    # Local variation estimated from recent innovations
    z=abs(np.diff(x))
    r=min(n-1,max(24,2*p))
    vol=clip((z[-r:].mean()+E)/(z.mean()+E),.5,2)
    width=1+.55*(vol-1)*np.exp(-h/(3*r))
    # Extrapolate unresolved random-walk variance beyond observed leads.
    width*=np.sqrt(1+drift*np.maximum(0,h/max(1,n/3)-1))
    offsets=interp(quant)
    return pred+offsets[4]+(offsets-offsets[4])*np.resize(scale,H)*width,np.interp(h,centers,mix)

@np.errstate(all='ignore')
def predict(y,H,m,freq):
    y=np.asarray(y,float)
    ok=np.isfinite(y)
    if not ok.any(): return np.zeros((9,H))
    y=y[ok.argmax():]
    n=len(y)
    ok=np.isfinite(y)
    a=y[ok]
    if a.min()==a.max(): return np.full((9,H),a[0])
    unit=max(abs(a.min()),abs(a.max()))
    x=np.where(ok,y/unit,np.nan)
    ordered=np.sort(x[ok])
    low,high=ordered[int(.1*(len(a)-1))],ordered[int(.98*(len(a)-1))]
    # Guard against a single extreme observation dominating all arithmetic.
    if len(a)>2:
        size=ordered[-2] if ordered[0]>=0 else np.partition(abs(ordered),-2)[-2]
        if size<.01:
            other=np.partition(abs(a),-2)[-2]
            if other>0:
                unit=other
                x=clip(np.where(ok,y/unit,np.nan),-10,10)
    nonneg=a.min()>=0
    trans=nonneg and len(a)>=80 and high>1.5*low
    if trans:
        sc=max(med(x[ok]),.25*np.mean(x[ok]),E)
        x=np.arcsinh(x/sc)
    P,d=calendar(freq,m,n)
    p=d if d in P else (m if m in P else (P[0] if P else 1))
    if not ok.all(): x=fill(x,ok,p if p>1 else 0)
    raw=x.copy()
    idx=np.arange(-n,H)
    shape=np.zeros(n+H)
    long=np.zeros_like(shape)
    week=np.zeros(7*d if d in P else 1)
    for i in P:
        v=season(x,i)[idx%i]
        if i==7*d:
            week=v[:n][-i:].reshape(7,d)
            week=(week-week.mean(1)[:,None]).ravel()
        x-=v[:n]
        shape+=v
        if i>p: long+=v
    if n>=180:
        v=waves(x,H)
        if np.ndim(v):
            x[-(len(v)-H):]-=v[:-H]
            shape[-len(v):]+=v
            long[-len(v):]+=v
    if d>=2 and n>=14*d:
        alt=similar(raw,d,H)
        # Preserve the weekly level and non-calendar oscillations.
        pattern=np.resize(shape[n:]-long[n:],H)
        weekly=week[np.arange(H)%(7*d)]
        strength=avg(pattern+weekly)
        shape[n:]+=.5*strength/(strength+.25*avg(alt)+E)*(alt-pattern-weekly)
    emp=None
    scale=np.ones(p)
    if n>=4*p:
        scale,dist,test,start=phase(raw-long[:n],p)
        if n>=5*p and n>=20:
            emp=test,start,raw-long[:n]
    if n>=6:
        q,mix=level(x,H,P,p,ok,scale,emp)
        q+=shape[n:]
        if emp:
            q+=mix*(dist[:,np.arange(H)%p]+long[n:]-q)
    else:
        q=np.repeat(np.quantile(raw,Q)[:,None],H,axis=1)
        q+=.5*(raw[-1]-q[4])
    if 6<=n<250:
        classic=holt(raw,H,p)
        q+=.4*min(1,(250-n)/100)*(classic-q[4])
    if trans:
        # Limit exponential extrapolation to one additional scale doubling.
        q=sc*np.sinh(clip(q,0,np.arcsinh(2*raw.max()/sc)))
    if nonneg: q=np.maximum(0,q)
    if nonneg and (a==0).mean()>.5:
        # Shrink the zero mass per phase toward the recent marginal.
        k=min(40,n//p)
        zeros=raw[-k*p:].reshape(k,p)==0
        prob=(zeros.sum(0)+4*zeros.mean())/(k+4)
        mass=np.resize(prob,H)
        q*=clip(1+(Q[:,None]-mass)*5,0,1)
    return np.sort(np.nan_to_num(q*unit,nan=a[-1]),axis=0)
