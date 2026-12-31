import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import nnls

A=np.arange
def M(x,axis=None):
    return x.mean(axis)

def med(x,axis=-1):
    n=x.shape[axis]
    a=np.sort(x,axis=axis)
    if axis==0: return .5*(a[n//2]+a[(n-1)//2])
    return .5*(a[...,n//2]+a[...,(n-1)//2])

def deciles(x):
    a=np.sort(x,axis=-1)
    i=(x.shape[-1]-1)*Q
    j=i.astype(int)
    return a[...,j]+(i-j)*(a[...,np.ceil(i).astype(int)]-a[...,j])

clip=np.clip
Q=A(1,10)/10
eps=1e-14

def smooth(x,k,mode='wrap'):
    return uniform_filter1d(x,k,mode=mode)

def periods(freq,m):
    f=freq.upper().split('-')[0].replace('MIN','T')
    u=f.lstrip('0123456789')
    k=int(f[:len(f)-len(u)] or 1)
    d={'S':86400,'T':1440,'H':24,'D':1}.get(u,0)/k
    L=[m]
    if d>=1:
        L.extend((round(d),round(7*d)))
        if d==1: L.append(365)
    elif u in ('W','M','MS','Q','QS'):
        L.append(round({'W':52,'M':12,'Q':4}[u[0]]/k))
    return sorted({int(p) for p in L if p>1}),round(d)

def season(x,p,t):
    c=min(56,len(x)//p)
    b=x[-c*p:].reshape(c,p)
    z=b-med(b,1)[:,None]
    a=med(z,0)
    r=z-a
    k=1 if p<12 else 2*max(1,p//36)+1
    if c>=4:
        s=med(abs(r),0)
        s=1.48*(.6*s+.4*smooth(s,k)+.15*M(s))+eps
        out=abs(r)>4*s
        if M(out)<.1:
            j=out.size-np.argmin(out.ravel()[::-1]) if out.flat[-1] else out.size
            delta=(r-clip(r,-4*s,4*s)).ravel()
            b.ravel()[:j]-=delta[:j]
            z=a+clip(r,-3*s,3*s)
    z=z-M(z,1)[:,None]
    if p>=6:
        level=M(b,1)
        z-=np.gradient(level)[:,None]*((A(p)+.5)/p-.5)
    w=np.exp((A(c)-c+1)/12)
    w/=w.sum()
    v=w@w
    def shrink(y):
        mu=w@y
        power=M(mu*mu)
        err=v*(w@M(y*y,1)-power)/(1-v)
        return mu*clip(1-2*err/(power+eps**2),0,1)
    g=smooth(z,k)
    a=shrink(g)+shrink(z-g)
    part=a[t%p]
    x-=part
    return part,v*M(a*a)/(M(z*z)+eps**2)

def waves(x,h):
    n=min(1536,len(x))
    k=n//6
    z=x[-n:]-smooth(x[-n:],k,'reflect')
    l=2*n//3
    t=A(n)*2*np.pi/n
    size=1<<int(np.ceil(np.log2(3*n)))
    def fit(y,f,steps=1):
        for i in range(steps+1):
            a=t[:,None]*f
            b=np.column_stack((np.cos(a),np.sin(a)))
            B=b[:len(y)]
            def solve(X,r):
                return np.linalg.solve(X.T@X+1e-7*np.eye(X.shape[1]),X.T@r)
            u=solve(B,y)
            pred=b@u
            if i<steps:
                c,s=np.split(u,2)
                d=(B[:,:len(f)]*s-B[:,len(f):]*c)*t[:len(y),None]
                f+=clip(solve(np.column_stack((B,d)),y-pred[:len(y)])[-len(f):],-.4,.4)
        return pred,u
    y=x[-n:-n+l]-smooth(x[-n:-n+l],k,'reflect')
    r=y
    best=.85*(z[l:]@z[l:])
    f=np.empty(0)
    win=None
    for i in range(8):
        power=abs(np.fft.rfft(r,size))**2
        power[:int(np.ceil(4*size/n))]=0
        j=power.argmax()
        if power[j]<.022*l*(r@r)+eps**2: break
        f=np.append(f,j*n/size)
        pred,u=fit(y,f)
        r=y-pred[:l]
        e=z[l:]-pred[l:]
        if e@e<best:
            best=e@e
            win=f.copy()
        if i >= (2 if win is None else len(win)+1): break
    if win is None: return 0
    pred,u=fit(z,win,2)
    a=(n+h[:,None]-1)*2*np.pi/n*win
    x[-n:]-=pred
    return np.column_stack((np.cos(a),np.sin(a)))@u

def allan(x,w,h,tail):
    n=len(x)
    l=2**A(int(np.log2(n/5))+1)
    a=np.r_[0,x.cumsum()]
    v=np.array([M(((a[2*i:]+a[:-2*i]-2*a[i:-i])/i)**2) for i in l])
    # Variance of sums for exponential covariance and a random walk
    tau=3.**A(-1,np.log(n)/np.log(3))
    r=np.exp(-1/tau)
    def S(i):
        j=i[...,None].astype(float)
        return np.concatenate((j+2*r/(1-r)*(j+(np.expm1(-j/tau))/(1-r)),
                               -j*(j*j-1)/3),axis=-1)
    D=(4*S(l)-S(2*l))/l[:,None]**2
    scale=D.max(0)
    weight=1/(v+.1*M(v)+eps**2)
    try:
        u=nnls(D/scale*weight[:,None],v*weight)[0]/scale
    except (RuntimeError,np.linalg.LinAlgError):
        return None
    b=S(w)@u
    C=(b[:,None]+b-S(abs(w[:,None]-w))@u)/(2*np.outer(w,w))
    # Differences against full-history mean eliminate unknown level
    V=C-C[-1]-(C[:,-1]-C[-1,-1])[:,None]
    beta=np.linalg.solve(V[:-1,:-1]+np.eye(len(w)-1)*(.01*M(v)+eps**2),tail[:-1]-tail[-1])
    F=(np.exp(-h[:,None]/tau)*u[:-1])@((-np.expm1(-w[:,None]/tau)/(1-r)).T/w)
    F-=(h[:,None]+(w-1)/2)*u[-1]+C[-1]
    return tail[-1]+(F[:,:-1]-F[:,[-1]])@beta

def holt(y,h,p):
    n=len(y)
    a,b,d=np.meshgrid([.08,.25,.55,.9,1],[0,.04,.2,.6],[.8,.94,.98,1.])
    a,b,d=a.ravel(),b.ravel(),d.ravel()
    x=y.copy()
    mul=x.min()>0
    s=0
    if p>1 and n>=2*p:
        c=n//p
        z=x[-c*p:].reshape(c,p)
        l=M(z,1)[:,None]
        z=(z-l)/(l if mul else 1)
        g=med(z,0)
        g-=M(g)
        s=g*clip(1-1.5*M((z-g)**2)/(c*M(g*g)+eps**2),0,1)
        if mul: s=np.maximum(-.95,s)
        x=x/(1+s[A(-n,0)%p]) if mul else x-s[A(-n,0)%p]
        s=s[(h-1)%p]
    L=np.empty((n,len(a)))
    B=np.empty_like(L)
    L[0]=x[0]
    B[0]=med(np.diff(x[:5]))
    for i in range(1,n):
        e=x[i]-L[i-1]-d*B[i-1]
        L[i]=x[i]-(1-a)*e
        B[i]=d*B[i-1]+a*b*e
    def gain(j):
        return np.where(d==1,j,d*(1-d**j)/(1-d))
    j=A(min(512,n*8))
    t=1+j%(n-1)
    lag=1+((j*.618034)%1*np.minimum(h[-1],t)).astype(int)
    loss=M(abs(x[t,None]-L[t-lag]-gain(lag[:,None])*B[t-lag]),0)
    wt=((loss.min()+eps)/(loss+eps))**6
    z=(L[-1]+gain(h[:,None])*B[-1])@wt/wt.sum()
    return z*(1+s) if mul else z+s

def analog(y,p,h):
    c=min(len(y)//p,56)
    b=y[-c*p:].reshape(c,p)
    z=b-M(b,1)[:,None]
    lags=[i for i in [*range(1,15),21,28] if i<c]
    cost=np.array([M(abs(z[i:]-z[:-i]),0) for i in lags])
    cost=smooth(cost,2*(p//24)+1)
    cost=.8*cost+.2*M(cost,0)+eps
    day,phase=divmod(h-1,p)
    day=day%7
    rows=day-np.array(lags)[:,None]
    val=z[rows,phase]
    w=np.where(rows<0,cost[:,phase]**-4,0)
    order=val.argsort(0)
    w=np.take_along_axis(w,order,0).cumsum(0)
    w=clip(2*w/w[-1]-.5,0,1)
    return (np.diff(w,axis=0,prepend=0)*np.take_along_axis(val,order,0)).sum(0)

def phaseq(x,p):
    c=min(28,len(x)//p)
    z=x[-c*p:].reshape(c,p)
    def dist(b):
        if p>=12:
            b=np.concatenate((b,b,np.roll(b,1,1),np.roll(b,-1,1)))
        return deciles(b.T).T
    return dist(z),dist(z[:c//2]),(c-c//2)*p

def atom(y,ok,p,h,out):
    # Preserve the point mass at zero after averaging continuous forecasts.
    c=min(56,len(y)//p)
    valid=ok[-c*p:].reshape(c,p)
    z=(y[-c*p:].reshape(c,p)==0)&valid
    prob=(z.sum(0)+4*M(y[ok]==0))/(valid.sum(0)+4)
    u=(z-prob)*valid
    a=u.ravel()
    rho=clip((a[1:]@a[:-1])/(a@a+eps),0,1)
    mass=clip(prob[(h-1)%p]+a[-1]*rho**h,0,1)
    out[Q[:,None]<=mass]=0

def forecast(y,h,m,f,ok):
    n=len(y)
    periods_,day=periods(f,m)
    t=A(-n,0)
    periods_=[i for i in periods_ if 2*i<=n]
    p=next((i for i in periods_ if i==day),periods_[0] if periods_ else 1)
    zeros=y[ok].min()>=0 and M(y[ok]==0)>=.1
    if not ok.all():
        # Local level from observed neighbours, carry it across empty windows.
        k=max(3,p)
        mass=smooth(ok.astype(float),k,'reflect')
        base=smooth(np.where(ok,y,0),k,'reflect')/np.maximum(mass,eps)
        good=mass>.5/k
        base=base[np.maximum.accumulate(np.where(good,A(n),0))]
        y[~ok]=base[~ok]
        if p>1:
            c=n//p
            a=(y-base)[-c*p:].reshape(c,p)
            valid=ok[-c*p:].reshape(c,p)
            v=np.sort(np.where(valid,a,np.inf),0)
            count=valid.sum(0)
            mid=.5*(v[count//2,A(p)]+v[(count-1)//2,A(p)])
            pat=np.where(count,mid*count/(count+2),0)
            y[~ok]=(base+pat[t%p])[~ok]
        y[~ok]=clip(y[~ok],y[ok].min(),y[ok].max())
    x=y.copy()
    shape=np.zeros_like(x)
    long=np.zeros_like(y)
    infl=0
    future=np.zeros(len(h))
    extra=future.copy()
    for i in periods_:
        a,v=season(x,i,t)
        infl+=v
        shape+=a
        future+=a[-i:][(h-1)%i]
        if i>p: extra+=a[-i:][(h-1)%i]
        if i>p: long+=a
    raw=x+shape-long
    ix=h-1
    if day==p and p>1 and n>=14*p and 7*p in periods_:
        alt=analog(x+shape,p,h)
        days=shape[-7*p:].reshape(7,p)
        profile=days-M(days,1)[:,None]
        weight=.5*min(1,np.std(profile)/(np.std(alt)+eps))
        future+=weight*(alt-profile.ravel()[ix%(7*p)])
    if n>=192: future+=waves(x,h)
    def change(l):
        return M(abs(x[l:]-x[:-l]))
    l=max(1,min(n//6,h[-1]))
    r=max(1,l//3)
    drift=clip(((change(2*l)+change(2*r))/(change(l)+change(r)+eps)-1)/.42,0,1)
    noise=clip(change(1)/(change(min(13,n//2))+eps),0,1)**2
    short=90/(90+n)
    drift+=short*(.8-drift)
    block=min(max(p,5),n//3)
    c=n//block
    b=med(x[-block*c:].reshape(c,block),1)
    base=np.repeat(b,block)
    base=np.pad(base,(n-len(base),0),mode='edge')
    def bound(z,k):
        s=1.48*med(abs(z))+.1*M(abs(z))+eps
        return clip(z,-k*s,k*s)
    center=med(b)
    slow=center+bound(b-center,1.5+5*drift)
    slow=slow[np.maximum(0,c-1-(n-1-A(n))//block)]+bound(x-base,1+3*drift)
    slow+=drift**2*(x-slow)
    w=np.append(3**A(int(np.log(n-1)/np.log(3))+1),n)
    w=np.unique(w)
    a=np.r_[0,x.cumsum()]
    b=np.r_[0,slow.cumsum()]
    def tails(end):
        j=end[:,None]
        start=np.maximum(0,j-w)
        k=np.searchsorted(w,block,side='right')
        z=np.empty(start.shape)
        z[:,:k]=a[j]-a[start[:,:k]]
        z[:,k:]=b[j]-b[start[:,k:]]
        return z/(j-start)
    tail=tails(np.array([n]))[0]
    d=w[:-1]
    keep=(1-noise*(1-short)*np.exp(-(d-1)/3))
    def prior(h):
        return keep*(drift+(1-drift)*np.exp(-h[:,None]/(2.5*d))*n/(n+2*d))
    level=tail[-1]+prior(h)@(-np.diff(tail))
    lags=[i for i in periods_ if i<=n//3][:3]
    def features(end,step,z):
        F=[-np.diff(z,axis=1)]
        for i in lags:
            j=np.maximum(0,end-i)
            v=x[np.maximum(0,end-i+(step-1)%i)]-(a[end]-a[j])/(end-j)
            F.append(np.where(end>=i,v,0)[:,None])
        return np.column_stack(F)
    X=features(np.array([n]),h,tail[None,:].repeat(len(h),0))
    # Conditional error scale
    phase=np.ones(p)
    if p>1 and n>=4*p:
        c=min(40,n//p)
        z=x[-c*p:].reshape(c,p)
        z=z-med(z,1)[:,None]
        s=smooth(M(abs(z-med(z,0)),0),2*(p//36)+1)
        phase=(4+c*(s+eps)/(M(s)+eps))/(c+4)
    dx=abs(np.diff(x,prepend=x[0]))
    vol=np.r_[0,dx.cumsum()]
    j=A(n+1)
    q=np.maximum(0,j-max(24,min(168,p)))
    vol=clip(((vol-vol[q])/np.maximum(j-q,1)+eps)/(M(dx)+eps),.25,4)
    use_emp=p>1 and n>=5*p
    if use_emp: emp,test,span=phaseq(raw,p)
    # Rolling-origin regressions at logarithmic lead times
    leads=np.unique(np.minimum(n//4,np.rint(np.geomspace(1,h[-1],
        1+int(np.ceil(np.log(h[-1])/np.log(2.6))))).astype(int)))
    obs=np.flatnonzero(ok)
    count=len(obs)-np.minimum(len(obs)-2,np.searchsorted(obs,leads+1))
    size=min(count.max(),352)
    # Reserve one distinct observation per origin when possible.
    j=A(size)
    start=np.minimum(size,count)[:,None]
    target=obs[-1-(start*j/size+(count[:,None]-start)*(j/size)**1.6).astype(int)]
    step=np.minimum(target,leads[:,None])
    end=target-step+1
    z=tails(end.ravel())
    F=features(end.ravel(),step.ravel(),z).reshape(len(leads),size,-1)
    resid=x[target]-z[:,-1].reshape(target.shape)-(F[:,:,:len(d)]@prior(leads)[:,:,None])[:,:,0]
    independent=count/leads
    pen=4+size*4/independent
    rms=M(resid**2,1)+eps**2
    reg=pen[:,None]*(M(F*F,1)+.12*rms[:,None])+eps**2
    T=(F/(1+abs(resid)/np.sqrt(rms[:,None]))[:,:,None]).transpose(0,2,1)
    G=T@F
    diag=A(G.shape[1])
    G[:,diag,diag]+=reg
    coef=np.linalg.solve(G,T@resid[:,:,None])
    e=resid-(F@coef)[:,:,0]
    alpha=.5/(1+leads/max(24,p))
    scale=vol[end]**alpha[:,None]*phase[(target-n)%p]
    quant=deciles(e/scale)
    bias=quant[:,4:5]
    quant=(quant-bias)*(1+infl+min(.25,3/size))+bias*(1-.65*drift)
    mix=np.zeros(len(leads))
    if use_emp:
        i,j=np.nonzero(target>=n-span)
        idx=target[i,j]
        def loss(u):
            return np.bincount(i,np.maximum(u*Q,u*(Q-1)).sum(1),minlength=len(leads))
        ref=loss(e[i,j,None]-quant[i]*scale[i,j,None])
        alt=loss(raw[idx,None]-test.T[(idx-n)%p])
        mix=clip(.4+2*(ref-alt)/(ref+alt+eps),0,.8)*(1-drift)
    params=np.column_stack((coef[:,:,0],quant*vol[-1]**alpha[:,None],mix))
    lh,ll=np.log(h),np.log(leads)
    par=np.array([np.interp(lh,ll,v) for v in params.T])
    adj=X*par[:-10].T
    level+=adj[:,:len(d)].sum(1)
    if n>200:
        far=allan(x,w,h,tail)
        if far is not None:
            level+=(far-level)*min(1,(n-200)/200)*h/(h+n/4)
    future+=adj[:,len(d):].sum(1)
    quant=par[-10:-1]*phase[ix%p]
    growth=np.sqrt(1+drift*np.maximum(0,h/leads[-1]-1))
    quant=quant[4]+(quant-quant[4])*growth
    result=level+future+quant
    if use_emp:
        result+=par[-1]*(emp[:,ix%p]+extra-result)
    if n<250:
        trend=holt(y,h,p)
        result+=.4*min(1,(250-n)/100)*(trend-result[4])
    if zeros: atom(y,ok,p,h,result)
    return result

@np.errstate(all='ignore')
def predict(y,H,m,freq):
    y=np.asarray(y,dtype=float)
    valid=np.flatnonzero(np.isfinite(y))
    if not len(valid): return np.zeros((9,H))
    v=y[valid]
    lo,hi=v.min(),v.max()
    if lo==hi: return np.full((9,H),lo)
    if len(v)<4:
        return np.repeat(np.sort(v)[np.rint(Q*(len(v)-1)).astype(int),None],H,1)
    scale=max(abs(lo),abs(hi))
    raw=y[valid[0]:valid[-1]+1]
    # Keep isolated floating-point extremes from erasing normal variation.
    second=np.partition(abs(v),-2)[-2]
    if 0<second<scale*1e-6:
        scale=second*4
        raw=clip(raw,-scale,scale)
    x=raw/scale
    ok=np.isfinite(x)
    h=A(H)+len(y)-valid[-1]
    pos=lo>=0
    transform=False
    if pos and len(v)>=96:
        low,mid,high=np.quantile(v/scale,[.05,.5,.95])
        if high>1.5*low:
            unit=max(mid,.2*high,eps)
            x=np.arcsinh(x/unit)
            transform=True
    low,high=x[ok].min(),x[ok].max()
    try:
        out=forecast(x,h,max(1,int(m)),freq,ok)
    except np.linalg.LinAlgError:
        out=np.broadcast_to(deciles(x[ok])[:,None],(9,H))
    width=high-low
    pad=min(width,.7) if transform else width
    out=clip(out,0 if pos else low-pad,high+pad)
    if transform: out=unit*np.sinh(out)
    out=np.nan_to_num(out*scale,nan=v[-1])
    return np.sort(out,axis=0)
