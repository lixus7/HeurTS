import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.optimize import nnls

eps=1e-12
q=np.arange(1,10)/10
avg=np.mean
clip=np.clip

def med(a,axis=None,keepdims=False):
    if axis is None or a.shape[axis]>64:
        return np.median(a,axis,keepdims=keepdims)
    z=np.sort(a if axis==1 else a.T)
    k=z.shape[1]
    v=(z[:,k//2]+z[:,(k-1)//2])*.5
    return np.expand_dims(v,axis) if keepdims else v

def periods(freq,m,n):
    f=freq.upper().split('-')[0]
    u=f.lstrip('0123456789')
    k=max(1,int(f[:len(f)-len(u)] or 1))
    d=round(dict(S=86400,T=1440,MIN=1440,H=24).get(u,0)/k)
    other={'D':[7,365],'B':[5,261],'W':[52],'M':[12],'MS':[12],'Q':[4]}
    ps=[int(m),d,7*d]+[round(x/k) for x in other.get(u,[])]
    return sorted(set(t for t in ps if 1<t<=n//2)),d

def fill(x,p):
    ok=np.isfinite(x)
    if ok.all(): return x
    a=np.flatnonzero(ok)
    v=smooth(ok.astype(float),p)
    b=smooth(np.where(ok,x,0),p)/np.maximum(v,eps)
    b=np.interp(np.arange(x.size),a,b[a])
    t=np.arange(x.size)%p
    z=np.full((1+(x.size-1)//p,p),np.inf)
    z.ravel()[:x.size]=np.where(ok,x-b,np.inf)
    z.sort(0)
    c=np.isfinite(z).sum(0)
    s=np.where(c>0,z[(c-1)//2,np.arange(p)],0)
    return np.where(ok,x,b+s[t])

def blur(x,k):
    return smooth(x,2*k+1,axis=-1,mode='wrap')

def template(x,p,clean):
    r=min(len(x)//p,48)
    a=x[-r*p:].reshape(r,p)
    if clean and r>=4:
        e=a-med(a,1,keepdims=True)
        e-=med(e,0)
        s=med(abs(e),0)
        lim=6*(.7*blur(s,p//24)+.3*avg(s))+eps
        bad=(abs(e)>lim).ravel()
        if avg(bad)<.1:
            bad[np.flatnonzero(~bad)[-1]+1:]=False
            a-=(e-clip(e,-lim,lim))*bad.reshape(a.shape)
    b=avg(a,1)
    z=a-b[:,None]-np.gradient(b)[:,None]*((np.arange(p)+.5)/p-.5)
    if r>=4:
        c=med(z,0)
        s=med(abs(z-c),0)
        lim=3*(s+avg(s)/2)+eps
        z=c+clip(z-c,-lim,lim)
    z-=avg(z,1,keepdims=True)
    w=np.exp(np.arange(1-r,1)/12)
    w/=w.sum()
    def shrink(a):
        h=w@a
        noise=w@avg((a-h)**2,1)/(1/(w@w)-1)
        return h*max(0,1-2*noise/(avg(h*h)+eps**2))
    if p<12: return shrink(z)
    low=blur(z,max(1,p//16))
    return shrink(low)+shrink(z-low)

def waves(x,H):
    n=min(len(x),1536)
    if n<96: return 0
    k=2*n//3
    def hp(a):
        return a-smooth(smooth(a,k//6),k//6)
    y=hp(x[-n:-n+k])
    val=hp(x[-n+k:])
    t=(np.arange(n)-k/2)/k
    def fit(f,y,steps):
        u=t[:len(y)]
        for i in range(steps+1):
            a=f[:,None]*u
            C=np.vstack((np.cos(a),np.sin(a)))
            b=np.linalg.solve(C@C.T+1e-6*np.eye(len(C)),C@y)
            err=y-b@C
            if i<steps:
                j=len(f)
                g=u*(b[j:,None]*C[:j]-b[:j,None]*C[j:])
                f+=clip(np.linalg.solve(g@g.T+eps*(1+(g*g).sum())*np.eye(j),g@err),-1,1)
        return b,err
    def pred(f,b,u):
        a=f[:,None]*u
        return b[:len(f)]@np.cos(a)+b[len(f):]@np.sin(a)
    best=.85*(val@val)
    good=f=np.empty(0)
    err=y
    for i in range(10):
        fft=abs(np.fft.rfft(err,4*k))
        fft[:20]=0
        j=fft.argmax()
        if fft[j]**2<.012*k*(y@y)+eps**2: break
        f=np.append(f,j*np.pi/2)
        b,err=fit(f,y,2)
        e=val-pred(f,b,t[k:])
        if e@e<best:
            best=e@e
            good=f.copy()
    if not len(good): return 0
    b,_=fit(good,hp(x[-n:]),2)
    return pred(good,b,(np.arange(n-len(x),n+H)-k/2)/k)

# Semivariogram inferred from differences of adjacent block averages
def project(x,W,H,tail):
    n=len(x)
    h=np.arange(1,H+1)
    rates=-1/(.15*3.**np.arange(len(W)))
    decay=np.exp(rates)
    def triangle(j):
        z=j[:,None].astype(float)
        f=z*(z+1)/2-z/(1-decay)-decay*np.expm1(z*rates)/(1-decay)**2
        return np.hstack((f,(z**3-z)/(6*n)))
    s=np.r_[0,x.cumsum()]
    L=2**np.arange(int(np.log2(n/5))+1)
    v=np.array([avg(abs(s[2*l:]-2*s[l:-l]+s[:-2*l]))**2 for l in L])/L**2
    A=2*(triangle(2*L)-4*triangle(L))/L[:,None]**2
    weight=np.maximum(v,v.max()*.01+eps**2)
    A/=weight[:,None]
    scale=np.linalg.norm(A,axis=0)
    try:
        c=nnls(A/scale,v/weight)[0]/scale
    except (RuntimeError,ValueError,np.linalg.LinAlgError):
        return tail[-1]
    d=np.arange(n+H+1)
    g=d*(c[-1]/n)
    for coef,rate in zip(c[:-1],rates):
        if coef>0: g+=coef*(1-np.exp(d*rate))
    g[1:]+=eps**2+.001*g[-1]
    s=np.r_[0,g.cumsum()]
    a=s.cumsum()
    i=W[:,None]
    D=(a[i]+a[W]-a[abs(i-W)])/(i*W)
    B=(s[i+h]-s[h])/i
    R=D[:-1]-D[-1]
    try:
        w=np.linalg.solve(R[:,:-1]-R[:,[-1]],B[:-1]-B[-1]-R[:,[-1]])
    except np.linalg.LinAlgError:
        return tail[0]
    return tail[-1]+(tail[:-1]-tail[-1])@w

def analog(x,p,H):
    # Rows end at the forecast origin, so all lags are observable.
    r=min(len(x)//(7*p),8)
    a=x[-7*r*p:].reshape(r,7,p)
    a=a-avg(a,2,keepdims=True)
    c=avg(abs(a[:,:,None]-a[:,None,:]),0)
    days=np.arange(7)
    c[days,days]=avg(abs(np.diff(a,axis=0)),0)
    c=blur(c,p//16)
    c+=2/r*avg(c,1,keepdims=True)+eps
    l=np.r_[1:15,21,28]
    l=l[l<=7*r]
    h=days[:(H+p-1)//p]
    w=c[h,-l[:,None]%7]**-4
    z=a.reshape(-1,p)[-l]
    i=z.argsort(0)
    z=np.take_along_axis(z,i,0)
    w=np.take_along_axis(w,i[:,None,:],0).cumsum(0)
    u=clip(2*w/w[-1]-.5,0,1)
    out=z[-1]-np.einsum('ijk,ik->jk',u[:-1],np.diff(z,axis=0))
    return np.resize(out-avg(out,1,keepdims=True),H)

def holt(x,p,H):
    n=len(x)
    r=n//p
    mult=x.min()>0 and p>1
    s=np.zeros(n+H)
    if r>=2 and p>1:
        a=x[-p*r:].reshape(r,p)
        b=avg(a,1,keepdims=True)
        z=(a-b)/(b if mult else 1)
        c=med(z,0)
        c-=avg(c)
        c*=max(0,1-2*avg((z-c)**2)/((r-1)*avg(c*c)+eps**2))
        s=c[np.arange(-n,H)%p]
    if mult:
        s=np.maximum(.15,1+s)
        x=x/s[:n]
    else:
        x=x-s[:n]
    alpha,beta,phi=[v.ravel() for v in np.meshgrid(
        [.12,.3,.55,.8,1],[0,.04,.15,.45],[.6,.85,.95,.985,1])]
    level=np.full_like(phi,x[0])
    j=min(5,n//3)
    trend=(x[j]-x[0])/j*(beta>0)
    L=np.empty((n,len(phi)))
    B=L.copy()
    for i in range(n):
        b=phi*trend
        e=x[i]-level-b
        level=level+b+alpha*e
        trend=b+alpha*beta*e
        L[i],B[i]=level,trend
    steps=np.cumsum(phi**np.arange(1,H+1)[:,None],0)
    loss=0
    for h in np.unique(np.linspace(1,min(H,n//3),8).astype(int)):
        loss+=avg(abs(x[j+h:,None]-L[j:-h]-steps[h-1]*B[j:-h]),0)
    w=((loss.min()+eps)/(loss+eps))**6
    f=(level+steps*trend)@(w/w.sum())
    return f*s[n:] if mult else f+s[n:]

def quantiles(x):
    z=np.sort(x,axis=-1).T
    pos=q*(len(z)-1)
    i=pos.astype(int)
    return z[i]+(z[np.ceil(pos).astype(int)]-z[i])*(pos-i)[:,None]

def empirical(a,p):
    z=a.reshape(-1,p)
    if p>=16:
        z=np.concatenate((z,np.roll(z,1,1),np.roll(z,-1,1)))
    return quantiles(z.T)

def baseline(x,p,drift):
    j=len(x)%p
    b=np.empty_like(x)
    if j: b[:j]=med(x[:j])
    b[j:].reshape(-1,p)[:]=med(x[j:].reshape(-1,p),1,True)
    def cap(z,k):
        c=med(z)
        s=k*(1+4*drift)*(1.48*med(abs(z-c))+eps)
        return clip(z,c-s,c+s)
    return cap(b,1.5)+cap(x-b,1)

def forecast(x,H,ok,p,lags,raw,shape):
    n=len(x)
    h=np.arange(1,H+1)
    def gap(k):
        return avg(abs(x[k:]-x[:-k]))+eps
    l=max(1,min(H,n//8))
    j=max(1,l//2)
    drift=clip(((gap(2*l)+gap(2*j))/(gap(l)+gap(j))-1)/.414,0,1)
    drift+=.8*(1-drift)*max(0,1-n/120)
    noise=clip((gap(1)/gap(min(13,n//3))-.28)/.72,0,1)
    W=np.array([3**i for i in range(10) if 3**i<n]+[n])
    # Batch origins for all lead times. Include only observed targets.
    obs=np.flatnonzero(ok)
    nodes=np.unique(np.rint(np.geomspace(1,H,1+int(np.ceil(np.log(H)/.85)))).astype(int))
    start=min(max(lags,default=3),max(1,obs[-1]//2))
    steps=np.minimum(nodes,min(n//3,obs[-1]+1-start))
    first=np.searchsorted(obs,steps+start-1)
    avail=len(obs)-first
    samples=min(384,avail.max())
    u=np.linspace(0,1,samples)
    u=u+.4*u*(1-u)*max(0,1-samples/avail.max())
    target=obs[first[:,None]+np.rint((avail-1)[:,None]*u).astype(int)]
    k=steps[:,None]
    o=target-k+1
    t=np.append(o,n)
    s=np.r_[0,x.cumsum()]
    b=np.r_[0,baseline(x,max(3,p),drift).cumsum()]
    def mean(c,w):
        a=np.maximum(0,t-w)
        return (c[t]-c[a])/(t-a)
    M=np.array([mean(s if w<=max(3,p) else b,w) for w in W])
    D=M[:-1]-M[1:]
    features=[]
    future=[]
    for lag in lags:
        center=mean(s,lag)
        i=o-1+(k-1)%lag-lag
        features.append(np.where(i>=0,x[i]-center[:-1].reshape(o.shape),0))
        future.append(x[n-1+(h-1)%lag-lag]-center[-1])
    w=W[:-1,None]
    prior=(drift+(1-drift)*np.exp(-h/(2.5*w))/(1+3*w/n))*(1-noise/np.sqrt(w))
    # Normalize historical errors by phase and local volatility.
    r=min(n//p,48)
    vol=np.ones(p)
    if r>=4 and p>1:
        a=x[-r*p:].reshape(r,p)
        a=a-med(a,1,keepdims=True)
        u=blur(avg(abs(a-med(a,0)),0),p//24)+eps
        vol=(r*u/avg(u)+4)/(r+4)
    dv=np.r_[0,0,abs(np.diff(x)).cumsum()]
    span=max(24,min(p,128))
    recent=clip((mean(dv,span)+eps)/gap(1),.25,4)
    X=D[:,:-1].reshape(len(w),*o.shape)
    if features: X=np.concatenate((X,features))
    X=np.ascontiguousarray(X.transpose(1,0,2))
    y=x[target]-M[-1,:-1].reshape(o.shape)
    size=np.minimum(np.minimum(samples,avail),(o[:,-1]-o[:,0]+1)/steps)
    err=y-np.einsum('bi,bij->bj',prior[:,nodes-1].T,X[:,:len(w)])
    # One reweighting toward absolute error, with the prior as ridge center.
    reg=(X*X).sum(2)+.2*(err*err).sum(1,keepdims=True)+eps**2
    penalty=reg*(4/size[:,None])
    penalty[:,:len(w)]*=1+2*W[:-1]/k
    penalty[:,len(w):]*=1+2*np.minimum(1,lags/k)
    diag=np.arange(X.shape[1])
    A=X
    for iteration in range(2):
        C=A@X.transpose(0,2,1)
        C[:,diag,diag]+=penalty
        delta=np.linalg.solve(C,A@err[:,:,None])
        e=err-(delta.transpose(0,2,1)@X)[:,0]
        if not iteration: A=X/(1+abs(e)/(avg(abs(e),1,keepdims=True)+eps))[:,None,:]
    power=.5*span/(span+k)
    scale=vol[(target-n)%p]*recent[:-1].reshape(o.shape)**power
    z=quantiles(e/scale)
    center=z[4]*size/(size+5)
    inflate=(1+1/(r+1) if p>1 else 1)*(1+.5/np.sqrt(size+1))
    width=(z-z[4])*inflate*np.sqrt(1+drift*(nodes/steps-1))
    mix=np.zeros(len(k))
    cycles=min(28,n//p)
    direct=cycles>=5 and p>1
    if direct:
        count=cycles*p
        hold=n-cycles//2*p
        dist=empirical(raw[-count:],p)
        trial=empirical(raw[-count:hold],p)
        test=target>=hold
        i,j=np.nonzero(test)
        def loss(d):
            return np.bincount(i,weights=avg(abs(d)*.5+(q[:,None]-.5)*d,0),minlength=len(k))+eps
        main=loss(e[i,j]-center[i]-width[:,i]*scale[i,j])
        alt=loss(raw[target[i,j]]-trial[:,(target[i,j]-n)%p])
        mix=clip(.4+2*(main-alt)/(main+alt),0,.8)*np.minimum(1,test.sum(1)/12)
    rows=np.vstack((delta[:,:,0].T,center,width,power.T,mix))
    logs=np.log(nodes)
    times=np.log(h)
    pars=np.array([np.interp(times,logs,v) for v in rows])
    level=M[-1,-1]+D[:,-1]@(prior+pars[:len(w)])
    if n>200:
        model=project(x,W,H,M[:,-1])
        level+=(model-level)*h/(h+n/4)*min(1,(n-200)/200)
    f=level+pars[-12]
    if future: f+=(pars[len(w):-12]*future).sum(0)
    ph=(h-1)%p
    out=f+pars[-11:-2]*vol[ph]*recent[-1]**pars[-2]+shape
    if direct:
        out+=(dist[:,ph]-out)*pars[-1]
    return out

def predict(y,H,m,freq):
    y=np.asarray(y,dtype=float)
    a=np.flatnonzero(np.isfinite(y))
    if not len(a): return np.zeros((9,H))
    v=y[a]
    if v.min()==v.max(): return np.full((9,H),v[0])
    y=y[a[0]:]
    ok=np.isfinite(y)
    n=len(y)
    positive=v.min()>=0
    # Scale before any differences, powers or cumulative sums.
    mag=abs(v[v!=0])
    unit=mag.max()
    j=int(.98*(len(mag)-1))
    typical=np.partition(mag,j)[j]
    if len(mag)>=4 and typical<unit/1e4: unit=typical*1e4
    x=clip(y,-unit,unit)/unit
    v=x[ok]
    if len(a)<4 or n<6:
        return np.repeat(np.quantile(v,q)[:,None],H,1)*unit
    trans=False
    if positive and len(v)>=96:
        i,j=len(v)//10,int(.98*(len(v)-1))
        sample=np.partition(v,[i,j])
        trans=sample[j]>1.5*sample[i]
    if trans:
        scale=max(med(v[v>0]),eps)
        x=np.arcsinh(x/scale)
    ps,day=periods(freq,m,n)
    p=day if day in ps else min(ps,default=1)
    x=fill(x,p if p>1 else min(9,n))
    orig=x.copy()
    t=np.arange(-n,H)
    season=np.zeros(n+H)
    base=np.zeros(p)
    week=0
    strength=0
    for period in ps:
        z=template(x,period,period==p)
        part=z[t%period]
        if period==7*p: week=z
        if period in (p,7*p): strength+=np.std(z)
        if period==p: base=z
        season+=part
        x-=part[:n]
    wave=waves(x,H)
    season+=wave
    if np.ndim(wave): x-=wave[:n]
    lags=[i for i in ps if i in (m,p,7*day)]
    shape=base[t[n:]%p]
    if p==day and n>=14*p and strength>0:
        weight=.5*strength/(strength+.25*np.std(x)+eps)
        daily=base+np.broadcast_to(week,(7*p,)).reshape(7,p)
        ref=daily-avg(daily,1,keepdims=True)
        shape+=weight*(analog(orig-wave[:n] if np.ndim(wave) else orig,p,H)-np.resize(ref,H))
    # The empirical route uses actual values net of longer cycles.
    longer=season-base[t%p]
    f=forecast(x,H,ok,p,lags,orig-longer[:n],shape)+longer[n:]
    if trans:
        f=scale*np.sinh(clip(f,-2,np.arcsinh(4/scale)))
        orig=scale*np.sinh(orig)
    if n<250:
        shift=holt(orig,p,H)-f[4]
        f+=.4*min(1,(250-n)/100)*shift
    if positive:
        f=np.maximum(f,0)
        if avg(v==0)>.5:
            f[f<.5*v[v>0].min()]=0
    limit=min(4,np.nextafter(np.finfo(float).max/unit,0.) if unit>1 else 4)
    return np.maximum.accumulate(clip(f,-limit,limit),axis=0)*unit
