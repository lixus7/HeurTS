import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.optimize import nnls

Q=np.arange(1,10)*.1
eps=1e-12

def med(x,axis=None):
    if axis is None:
        x=x.ravel()
        axis=0
    k=x.shape[axis]
    a,b=(k-1)//2,k//2
    v=np.partition(x,(a,b),axis).swapaxes(0,axis)
    return (v[a]+v[b])*.5

def calendar(freq,m,n):
    f=freq.upper()
    a=int(''.join(c for c in f if c.isdigit()) or 1)
    u=f.lstrip('0123456789')
    day={'S':86400,'SEC':86400,'T':1440,'MIN':1440,'H':24,'D':1}.get(u,0)/a
    periods={int(m)}
    if day:
        periods.update([round(day),round(7*day),round(365.25*day)])
    elif u.startswith('W'):
        periods.add(round(52/a))
    elif u in ('M','MS','ME','Q','QS','QE'):
        periods.add(round((12 if u[0]=='M' else 4)/a))
    periods=sorted(k for k in periods if 1<k<=n//2)
    p=round(day)
    if p not in periods:
        p=periods[0] if periods else 1
    return periods,p

def tile(x,i):
    return x[i%len(x)]

def fill(y,p,ok):
    weight=smooth(ok.astype(float),max(5,p))
    b=smooth(np.where(ok,y,0.),max(5,p))/np.maximum(weight,eps)
    b[weight<eps]=med(y[ok])
    if p==1:
        return np.where(ok,y,b)
    i=np.arange(len(y))
    d=np.full(((len(y)+p-1)//p,p),np.nan)
    d.ravel()[:len(y)]=y-b
    a=np.sort(d,0)
    k=np.isfinite(a).sum(0)
    j=np.arange(p)
    phase=np.where(k,(a[k//2,j]+a[(k-1)//2,j])*.5,0.)
    return np.where(ok,y,b+tile(phase,i))

def clip_season(x,p):
    a=x[-min(len(x)//p,42)*p:].reshape(-1,p)
    d=a-med(a,1)[:,None]
    d-=med(d,0)
    s=1.483*med(abs(d),0)
    s=smooth(s,1+2*(p//32),mode='wrap')
    s=np.maximum(s,.2*s.mean()+eps)
    out=abs(d)>4*s
    if out.mean()>.1:
        return
    out.ravel()[np.flatnonzero(~out)[-1]+1:]=False
    a-=np.where(out,d-np.clip(d,-4*s,4*s),0)

def season(x,p):
    a=x[-min(len(x)//p,42)*p:].reshape(-1,p)
    k=len(a)
    b=a.mean(1)
    z=a-b[:,None]-np.gradient(b)[:,None]*((np.arange(p)+.5)/p-.5)
    if k>=4:
        c=med(z,0)
        s=med(abs(z-c),0)
        r=4*(s+.25*s.mean()+eps)
        z=c+np.clip(z-c,-r,r)
        z-=z.mean(1)[:,None]
    w=np.exp(np.arange(k)/14)
    w/=w.sum()
    v=w@w
    def shrink(d):
        avg=w@d
        noise=(w@(d*d).mean(1)-(avg@avg)/p)*v/(1-v)
        return avg*np.clip(1-2*noise/(avg@avg/p+eps**2),0,1)
    if p<12:
        return shrink(z)
    lo=smooth(z,1+2*(p//12),mode='wrap')
    return shrink(lo)+shrink(z-lo)

def solve(A,b):
    G=A@A.T
    G.flat[::len(G)+1]+=eps+1e-8*G.diagonal().mean()
    return np.linalg.solve(G,A@b)

# Frequencies in cycles per fitting window.
def waves(x,t,limit,check,output=None):
    n=len(x)
    f=np.empty(0)
    def design(time):
        a=f[:,None]*time
        return np.vstack((np.cos(a),np.sin(a)))
    err=x
    best=0
    loss=.85*(check@check)
    power=x@x
    size=2**((4*n-1).bit_length())
    for j in range(limit):
        z=abs(np.fft.rfft(err,size))
        z[:int(5*size/n)]=0
        i=z.argmax()
        if z[i]**2<(.02 if j==0 else .007)*n*power+eps**2:
            break
        f=np.append(f,i*n/size)
        A=design(t[:n])
        a,b=solve(A,x).reshape(2,-1)
        J=(b[:,None]*A[:j+1]-a[:,None]*A[j+1:])*t[:n]
        f+=np.clip(solve(np.vstack((A,J)),x)[-j-1:],-.3,.3)
        A=design(t[:n])
        coef=solve(A,x)
        err=x-coef@A
        if len(check):
            e=check-coef@design(t[n:])
            if e@e<loss:
                loss=e@e
                best=j+1
    if len(check):
        return best
    return coef@design(output) if len(f) else 0.

def harmonics(x,i):
    n=min(len(x),1536)
    if n<96:
        return 0.
    a=x[-n:]
    j=2*n//3
    z=a-smooth(a,n//8)
    train=a[:j]-smooth(a[:j],n//8)
    k=waves(train,(np.arange(n)-j/2)*(2*np.pi/j),10,z[j:])
    if k:
        t=(i+n/2)*(2*np.pi/n)
        return waves(z,t[len(x)-n:len(x)],k,z[:0],t)
    return 0.

# Variance of partial sums for exponential covariances and a random walk
# (drop the common, unknown level). Fit adjacent block differences.
def distant(x,w,mus,h):
    n=len(x)
    u=2**np.arange(int(np.log2(n/5))+1)
    c=np.r_[0.,x.cumsum()]
    var=[]
    for l in u:
        z=(c[2*l:]-2*c[l:-l]+c[:-2*l])/l
        var.append(np.mean(abs(z))**2)
    r=np.exp(-1/np.r_[.01,u])
    def V(d):
        t=np.asarray(d,dtype=float)[...,None]
        return np.concatenate((t*(1+r)/(1-r)-2*r*(1-r**t)/(1-r)**2,
                               (t-t**3)/6),axis=-1)
    B=(4*V(u)-V(2*u))/u[:,None]**2
    y=np.asarray(var)
    if y.max()<eps**2:
        return mus[0]
    y/=y.max()
    s=y+.03
    B/=s[:,None]
    norms=np.linalg.norm(B,axis=0)
    try:
        weights=nnls(B/norms,y/s)[0]/norms
    except RuntimeError:
        return mus[-1]
    w=w.astype(float)
    d=V(w)@weights
    C=(d+d[:,None]-V(abs(w-w[:,None]))@weights)/(2*np.outer(w,w))
    g=(r**h[:,None])@(weights[:-1,None]*(1-r[:,None]**w)/(1-r[:,None]))
    g=g/w-weights[-1]*.5*(h[:,None]+(w-1)*.5)
    D=np.eye(len(w))[:-1]-np.eye(len(w))[-1]
    A=D@C@D.T
    a=np.linalg.solve(A+.002*np.eye(len(A)),D@(mus-mus[-1]))
    return mus[-1]+(g-C[-1])@(D.T@a)

def holt(x,p,h,positive):
    n=len(x)
    i=np.r_[np.arange(-n,0),h-1]
    if p>1:
        b=smooth(x,p)
        mult=positive and b.min()>eps
        d=x/b-1 if mult else x-b
        a=d[n%p:].reshape(-1,p)
        z=med(a,0)
        z-=z.mean()
        z*=max(0,1-1.5*np.mean((a-z)**2)/len(a)/(np.mean(z*z)+eps**2))
        pat=tile(z,i)
        if mult:
            pat=np.clip(pat+1., .2,5)
            x=x/pat[:n]
        else:
            x=x-pat[:n]
    alpha,beta,phi=np.array(np.meshgrid([.08,.25,.5,.8,1.],
        [0,.03,.1,.3,.6],[.8,.93,.98,1.])).reshape(3,-1)
    def horizon(d):
        u=np.minimum(d[:,None],3000)
        return np.where(phi==1,d[:,None],phi*(1-phi**u)/np.maximum(eps,1-phi))
    L=np.empty((n,len(phi)))
    T=L.copy()
    L[0]=x[0]
    T[0]=0
    for j in range(1,n):
        g=phi*T[j-1]
        err=x[j]-L[j-1]-g
        L[j]=x[j]+(alpha-1)*err
        T[j]=g+beta*alpha*err
    end=min(n//2,h[-1])
    lead=np.unique(np.linspace(1,end,min(end,12)).round().astype(int))
    loss=0.
    for l,g in zip(lead,horizon(lead)):
        loss+=abs(x[l:,None]-L[:-l]-T[:-l]*g).mean(0)
    w=((loss.min()+eps)/(loss+eps))**6
    y=(L[-1]+horizon(h)*T[-1])@(w/w.sum())
    if p>1:
        y=y*pat[n:] if mult else y+pat[n:]
    return y

def week(x,p,h):
    # Typical cost by weekday separation and clock time.
    k=min(len(x)//p,42)
    z=x[-k*p:].reshape(k,p)
    z=z-z.mean(1)[:,None]
    cost=np.array([abs(z[j:]-z[:-j]).mean(0) for j in range(1,8)])
    cost=smooth(cost,1+2*(p//24),mode='wrap')
    cost+=.45*cost.mean(0)+eps
    lag=np.r_[1:15,21,28]
    lag=lag[lag<=k]
    day,key=np.unique((h-1)//p%7,return_inverse=True)
    vals=z[-lag]
    order=vals.argsort(0)
    vals=np.take_along_axis(vals,order,0)
    w=cost[(day[:,None]+lag-1)%7]**-4
    w=np.take_along_axis(w,order[None],1)
    c=w.cumsum(1)
    c=np.clip(c/c[:,-1:],.25,.75)
    w=np.diff(c,axis=1,prepend=.25)*2
    return (w*vals).sum(1)[key,(h-1)%p]

def empirical(x,p):
    a=x.reshape(-1,p)
    if p>=16:
        a=np.vstack((a,np.roll(a,1,1),np.roll(a,-1,1)))
    if np.isfinite(a).all():
        return quantiles(a.T).T
    v=np.sort(a,0)
    last=np.maximum(0,np.isfinite(v).sum(0)-1)
    r=Q[:,None]*last
    j=r.astype(int)
    i=np.arange(p)
    return v[j,i]+(r-j)*(v[np.ceil(r).astype(int),i]-v[j,i])

def quantiles(a):
    a=np.sort(a,axis=-1)
    r=Q*(a.shape[-1]-1)
    j=r.astype(int)
    return a[...,j]+(r-j)*(a[...,np.ceil(r).astype(int)]-a[...,j])

def calibrate(obs,n,leads,u,lag,X,baseline,r,spread,k,split,valid,raw,inflation):
    # One matrix per lead band. Stratify real observations toward recent dates.
    start=np.searchsorted(obs,np.maximum(1,(leads*1.4).astype(int)))
    size=min(288,len(obs)-start[0])
    j=np.arange(size)
    count=(len(obs)-start)[:,None]
    a=j/size
    pos=j+np.maximum(count-size,0)*(.4*a+.6*a*a)
    ix=obs[-1-np.where(count<size,a*count,pos).astype(int)]
    d=np.rint(leads[:,None]*(.65+.75*(j*.618034%1))).astype(int)
    d=np.clip(d,1,ix)
    o=ix-d
    F=X(o,d)
    y=r[ix]-baseline(o,d)
    eff=np.maximum(leads[:,None],np.r_[u,[1]*len(lag)])/n
    pen=((F*F).sum(1)+(y*y).sum(1)[:,None]/len(u))*(8*eff+4/count.clip(max=size))+eps**2
    diag=np.arange(F.shape[2])
    def fit(weights):
        A=F.swapaxes(1,2)*weights
        G=A@F
        G[:,diag,diag]+=pen
        return np.linalg.solve(G,A@y[...,None])
    c=fit(1.)
    e=abs(y-(F@c)[...,0])
    c=fit(np.minimum(1.,(med(e,1)[:,None]+eps)/(e+eps))[:,None])
    e=(y-(F@c)[...,0])/spread[ix]
    q=quantiles(e)
    bias=q[:,4]*n/(n+4*leads)
    q=(q-q[:,4:5])*np.sqrt(1+np.minimum(.7,2*inflation+6/count.clip(max=size)))
    mix=np.zeros(len(leads))
    if k>=5:
        rows,cols=np.nonzero(ix>=split)
        t=ix[rows,cols]
        def score(err):
            loss=(abs(err)*.5+err*(Q-.5)).sum(1)
            return np.bincount(rows,loss,minlength=len(leads))
        base=valid.T[(t-n)%valid.shape[1]]
        use=np.isfinite(base[:,4])
        t,rows,cols=t[use],rows[use],cols[use]
        test=score(raw[t,None]-base[use])
        main=score((e[rows,cols,None]-bias[rows,None]-q[rows])*spread[t,None])
        mix=np.where(main>eps,np.clip(.4+2*(main-test)/(main+eps),0,.8),0.)
    return np.column_stack((c[...,0],bias,q,mix)).T

def forecast(x,ok,p,periods,h):
    n,H=len(x),len(h)
    i=np.r_[np.arange(-n,0),h-1]
    shape=np.zeros(n+H)
    base=shape.copy()
    weekly=None
    inflation=0.
    for j in periods:
        pat=season(x-shape[:n],j)
        shape+=tile(pat,i)
        if j<=p:
            base=shape.copy()
        if j==7*p and p>=4 and n>=14*p:
            weekly=pat
        strength=np.std(pat)/(np.std(x-shape[:n])+eps)
        inflation+=min(1,strength)/min(28,n//j)
    shape+=harmonics(x-shape[:n],i)
    r=x-shape[:n]
    extra=shape-base
    k=min(84 if p==1 else 28,n//p)
    split=valid=None
    if k>=5:
        a=np.where(ok,x-extra[:n],np.nan)[-k*p:]
        split=n-k//2*p
        valid=empirical(a[:(k-k//2)*p],p)
        direct=empirical(a,p)[:,(h-1)%p]+extra[n:]
    if weekly is not None:
        intraday=weekly-weekly.reshape(7,p).mean(1).repeat(p)
        daily=base+tile(intraday,i)
        trust=np.std(daily)/(np.std(r)+eps)
        if trust>.08:
            days=week(r+daily[:n],p,h)
            shape[n:]+=min(.45,trust-.08)*(days-daily[n:])

    def delta(l):
        return abs(r[l:]-r[:-l]).mean()+eps
    l=max(1,min(h[-1],n//7))
    drift=np.mean([np.clip((delta(j*2)/delta(j)-1)/.414,0,1)
                   for j in {l,max(1,l//2),max(1,l//4)}])
    noise=min(1,(delta(1)/delta(min(13,n//3)))**2)
    trust=min(1,n/100)
    drift=trust*drift+(1-trust)*.8
    noise*=.5+.5*trust
    w=np.r_[3**np.arange(int(np.log(n/1.5)/np.log(3))+1),n]
    # Robust long-window means, ordinary recent means.
    b=min(n,max(5,p))
    blocks=r[n%b:].reshape(-1,b)
    center=med(blocks,1).repeat(b)
    center=np.r_[np.full(n%b,center[0]),center]
    def trim(z,c):
        return np.clip(z,-c,c)
    z=med(center)
    d=r-center
    slow=z+trim(center-z,2.22*med(abs(center-z)))+trim(d,1.483*med(abs(d)))
    slow+=drift*(r-slow)
    means=np.empty((n,len(w)))
    c1,c2=np.cumsum(r),np.cumsum(slow)
    t=np.arange(1,n+1)
    for j,l in enumerate(w):
        c=c1 if l<b else c2
        means[:l,j]=c[:l]/t[:l]
        means[l:,j]=(c[l:]-c[:-l])/l
    features=-np.diff(means,axis=1)
    lag=[j for j in periods if j in (p,p*7) and n>=3*j]
    cs=np.r_[0,r.cumsum()]
    def X(o,d):
        data=features[o]
        if not lag:
            return data
        a=[]
        for j in lag:
            prev=o+(d-1)%j-j+1
            a.append(np.where(prev>=0,r[prev]-(cs[o+1]-cs[np.maximum(o+1-j,0)])/np.minimum(o+1,j),0))
        return np.concatenate([data,np.stack(a,-1)],-1)
    u=w[:-1]
    def prior(d):
        keep=drift+(1-drift)*np.exp(-d[...,None]/(2.5*u)-2*u/n)
        return keep*(1-noise/np.sqrt(u))
    def baseline(o,d):
        return means[o,-1]+(features[o]*prior(d)).sum(-1)
    o=np.full(H,n-1)
    future=X(o,h)
    point=baseline(o,h)
    spread=np.ones(n+H)
    if k>=4 and p>1:
        a=r[-k*p:].reshape(k,p)
        a=a-med(a,1)[:,None]
        scale=abs(a-med(a,0)).mean(0)
        scale=smooth(scale,1+2*(p//32),mode='wrap')
        scale=(scale+eps)/(scale.mean()+eps)
        spread=np.clip(1+(k/(k+4))*(tile(scale,i)-1),.22,4)
    changes=abs(np.diff(r))
    v=(changes[-max(24,p):].mean()+eps)/(changes.mean()+eps)
    recent=np.clip(v,.45,2.)**.6
    limit=min(h[-1],max(1,n//3))
    leads=np.unique(np.r_[3**np.arange(int(np.log(limit)/np.log(3))+1),limit])
    obs=np.flatnonzero(ok)
    prm=calibrate(obs,n,leads,u,lag,X,baseline,r,spread,k,split,valid,x-extra[:n],inflation)
    lh,ll=np.log(h),np.log(leads)
    coef=np.array([np.interp(lh,ll,a) for a in prm])
    point+=((coef[:-11].T*future).sum(1)+coef[-11])*np.minimum(1,limit/h)
    if n>200:
        alt=distant(r,w,means[-1],h)
        point+=smooth(alt-point,min(H,p))*h/(h+n/4)*min(1,(n-200)/200)
    scale=spread[n:]*recent**np.exp(-h/max(p,24))
    scale*=np.sqrt(1+drift*np.maximum(0,h/limit-1))
    pred=point+shape[n:]+coef[-10:-1]*scale
    if k>=5:
        pred+=coef[-1]*np.nan_to_num(direct-pred)
    return pred

def predict(y,H,m,freq):
    ok=np.isfinite(y)
    good=np.flatnonzero(ok)
    if not len(good):
        return np.zeros((9,H))
    start,last=good[[0,-1]]
    end=last+1
    gap=len(y)-end
    y=y[start:end]
    ok=ok[start:end]
    obs=y[ok]
    low,high=obs.min(),obs.max()
    if low==high:
        return np.full((9,H),low,dtype=float)
    n=len(y)
    h=np.arange(gap+1,gap+H+1)
    units=abs(obs[obs!=0])
    unit=np.partition(units,len(units)//2)[len(units)//2]
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        x=np.clip(y/unit,-1e12,1e12)
        x[~ok]=np.nan
        # Bound isolated numerical extremes before computing moments.
        a=np.sort(x[ok])
        lo,hi=a[len(a)//10],a[-1-len(a)//10]
        bound=64*max(1,abs(lo),abs(hi))
        x=np.clip(x,-bound,bound)
        log=low>=0 and n>=64 and hi>1.5*lo
        if log:
            x=np.arcsinh(x)
        periods,p=calendar(freq,m,n)
        if not ok.all():
            x=fill(x,p,ok)
        if p>1 and n>=4*p:
            clip_season(x,p)
        if n<4:
            out=np.quantile(x[ok],Q)[:,None]*np.ones(H)
        else:
            offset=med(x[ok])
            scale=max(eps,abs(x-offset).max())
            out=offset+scale*forecast((x-offset)/scale,ok,p,periods,h)
        if n<250 and n>=4:
            alt=holt(x,p,h,low>0 and not log)
            out+=.4*min(1,(250-n)/100)*(alt-out[4])
        if log:
            out=np.sinh(np.clip(out,0,x.max()+2))
        out=np.clip(out,0 if low>=0 else -np.inf,0 if high<=0 else np.inf)
        out=np.nan_to_num(out*unit,nan=obs[-1])
    return np.sort(out,axis=0)
