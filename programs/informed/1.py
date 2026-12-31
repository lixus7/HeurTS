"""Single-series quantile forecast. All phases are relative to the first
unobserved step. The caller supplies the sampling interval and period."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import nnls

R=np.arange
A=np.abs
Q=R(1,10)*.1
E=1e-12

def M(x,axis=None):
    b=x.ravel() if axis is None else (x.T if axis==0 else x)
    k=b.shape[-1]//2
    if b.shape[-1]%2: return np.partition(b,k)[...,k]
    a=np.partition(b,(k-1,k))
    return .5*(a[...,k]+a[...,k-1])

def quantiles(x):
    y=np.sort(x)
    j=(x.shape[-1]-1)*Q
    k=j.astype(int)
    return y[...,k]+(j-k)*(y[...,np.ceil(j).astype(int)]-y[...,k])

def periods(freq,m,n):
    f=freq.upper().split('-')[0]
    k=max(1,int(''.join(c for c in f if c.isdigit()) or 1))
    u=f.lstrip('0123456789')
    d={'S':86400,'T':1440,'MIN':1440,'H':24}.get(u,0)//k
    ps={m}
    if d:
        ps.update([d,d*7])
        if d>=1440: ps.add(d//24)
    elif u in ('D','B'):
        ps.update([7 if u=='D' else 5,(365 if u=='D' else 260)//k])
    elif u in ('W','M','MS','ME','Q','QS','QE'):
        ps.add((52 if u=='W' else 12 if u[0]=='M' else 4)//k)
    # One repeat is enough for a lag feature. Shape estimation needs two.
    lags=sorted(j for j in ps if 1<j<n)
    ps=[j for j in lags if 2*j<=n]
    return ps,lags,d if d in ps else (ps[0] if ps else 1)

def smooth(x,w):
    return uniform_filter1d(x,w,axis=-1,mode='wrap')

def seasonal(x,p):
    # Align complete cycles at the forecast origin. Clean only isolated
    # phase outliers in place, with tighter limits for estimating the shape.
    r=min(48,len(x)//p)
    a=x[-r*p:].reshape(r,p)
    b=a-M(a,1)[:,None]
    mid=M(b,0)
    e=b-mid
    if r>=4:
        s=M(A(e),0)
        s=.5*(s+smooth(s,1+2*(p//32)))+.25*M(s)+E
        bad=A(e)>6*s
        if bad.mean()<.1:
            bad.ravel()[np.logical_and.accumulate(bad.ravel()[::-1])[::-1]]=False
            a[bad]-=(e-np.clip(e,-6*s,6*s))[bad]
        b=mid+np.clip(e,-4*s,4*s)
    c=a.mean(1)
    b=b-b.mean(1)[:,None]-np.gradient(c)[:,None]*((R(p)+.5)/p-.5)
    w=np.exp((R(r)-r+1)/12)
    w/=w.sum()
    v=w@w
    def shrink(z):
        t=w@z
        power=t@t
        noise=w@np.einsum('ij,ij->i',z,z)-power
        return t*max(0,1-1.8*v/(1-v)*noise/(power+E*E))
    if p<6: return shrink(b),v
    low=smooth(b,1+2*max(1,p//24))
    return shrink(low)+shrink(b-low),v

def analog(x,p,h):
    r=min(len(x)//p,35)
    b=x[-r*p:].reshape(r,p)
    b=b-b.mean(1)[:,None]
    cost=np.array([A(b[j:]-b[:-j]).mean(0) for j in range(1,8)])
    cost=smooth(cost,1+2*(p//24))
    cost+=.3*cost.mean(0)+E
    days=min(7,(h[-1]-1)//p+1)
    j=R(days)[:,None]
    lag=R(1,min(28,r)+1)
    dist=j+lag
    w=cost[(dist-1)%7]**-4
    w*=((dist<=14)|(dist%7==0))[:,:,None]
    v=b[-lag]
    order=v.argsort(0)
    w=np.take_along_axis(w,order[None],axis=1)
    w=w.cumsum(1)
    w=np.clip(w/w[:, -1:],.25,.75)
    val=np.take_along_axis(v,order,axis=0)
    middle=2*(np.diff(w,axis=1,prepend=.25)*val).sum(1)
    return middle.ravel()[(h-1)%(days*p)]

# Joint least squares for sinusoidal terms and frequency corrections
def waves(x,h):
    n=min(1536,len(x))
    if n<96: return 0,0
    z=x[-n:]-uniform_filter1d(x[-n:],n//6)
    k=n*2//3
    train=x[-n:][:k]
    train=train-uniform_filter1d(train,n//6)
    energy=z[k:]@z[k:]
    if energy<E*E: return 0,0
    t=(R(n)-k/2)*(2*np.pi/k)
    def design(f,t):
        a=f[:,None]*t
        return np.vstack((np.cos(a),np.sin(a)))
    def fit(f,y,steps):
        l=len(y)
        for i in range(steps+1):
            b=design(f,t[:l])
            g=b@b.T
            g.flat[::len(b)+1]+=1e-5*l
            c=np.linalg.solve(g,b@y)
            e=y-c@b
            if i==steps: return c,e
            u,v=np.split(c,2)
            D=(v[:,None]*b[:len(f)]-u[:,None]*b[len(f):])*t[:l]
            G=np.vstack((b,D/(np.hypot(u,v)[:,None]+E)))
            g=G@G.T
            g.flat[::len(g)+1]+=.001*l
            f+=np.clip(np.linalg.solve(g,G@e)[len(c):]/(np.hypot(u,v)+E),-.4,.4)
    f=np.empty(0)
    e=train
    best=.85*energy
    keep=None
    L=1<<(4*k-1).bit_length()
    for i in range(10):
        spec=A(np.fft.rfft(e,L))
        j=spec[4*L//k:].argmax()+4*L//k
        if 2*spec[j]**2<max(12,.035*k)*(e@e)+E*E: break
        f=np.append(f,j*k/L)
        c,e=fit(f,train,1)
        err=z[k:]-c@design(f,t[k:])
        loss=err@err
        if loss<best:
            best=loss
            keep=f.copy()
        if loss>1.5*best: break
    if keep is None: return 0,0
    c,e=fit(keep,z,2)
    a=np.zeros(len(x))
    a[-n:]=z-e
    return a,c@design(keep,t[-1]+h*(2*np.pi/k))

# Fit nonnegative components to adjacent block differences
def distant(x,w,tail,h):
    n=len(x)
    s=np.r_[0.,x.cumsum()]
    l=2**R(int(np.log2(n/5))+1)
    v=[]
    for i in l:
        e=(s[2*i:]-2*s[i:-i]+s[:-2*i])/i
        v.append(e@e/len(e))
    r=np.exp(-1/l)
    def var(i):
        i=i[:,None]
        return ((1+r)-2*r*(1-r**i)/(i*(1-r)))/(i*(1-r))
    B=np.column_stack((2/l,4*(var(l)-var(2*l)),(2*l*l+1)/(3*l)))
    scale=np.array(v)+max(v)*.02+E*E
    try:
        a=nnls(B/scale[:,None],v/scale)[0]
    except RuntimeError:
        return np.full(len(h),tail[-1])
    # Integrated semivariogram between two trailing averages
    i=R(n+h[-1],dtype=float)
    g=a[-1]*i*.5+a[:-1].sum()
    for j in np.flatnonzero(a[1:-1]):
        end=32*l[j]
        g[:end]-=a[j+1]*np.exp(i[:end]*(-1./l[j]))
    g[0]=0
    s=g.cumsum()
    F=np.r_[0.,s.cumsum()]
    G=(F[w,None]+F[w]-F[A(w[:,None]-w)])/(w[:,None]*w)
    T=(s[h[:,None]+w-1]-s[h-1,None])/w
    C=G[:,-1,None]+G[-1]-G-G[-1,-1]
    C.flat[::len(C)+1]+=max(v)*.002+E*E
    return tail[-1]+(T[:, -1,None]-T+G[-1]-G[-1,-1])@np.linalg.solve(C,tail-tail[-1])

def holt(x,p,h):
    n=len(x)
    future=0
    mult=False
    if p>1 and n>=3*p:
        y=uniform_filter1d(x,p)
        mult=x.min()>0
        b=x/np.maximum(y,E) if mult else x-y
        b=b[-(n//p)*p:].reshape(-1,p)
        a=M(b,0)
        a=a-a.mean()
        a*=max(0,1-2*np.mean((b-b.mean(0))**2)/(len(b)*np.mean(a*a)+E))
        t=a[(R(n)-n)%p]
        future=a[(h-1)%p]
        if mult:
            t=np.maximum(.2,1+t)
            future=np.maximum(.2,1+future)
            x=x/t
        else: x=x-t
    alpha,beta,phi=np.array(np.meshgrid([.1,.3,.55,.8,1],[0,.05,.2,.5],[.75,.9,.96,.99,1])).reshape(3,-1)
    l=np.empty((n,len(phi)))
    b=np.zeros_like(l)
    l[0]=x[0]
    for j in range(1,n):
        t=phi*b[j-1]
        e=x[j]-l[j-1]-t
        l[j]=x[j]+(alpha-1)*e
        b[j]=t+alpha*beta*e
    def gain(i):
        return phi*(1-phi**i)/np.where(phi==1,1,1-phi)+(phi==1)*i
    loss=0
    for j in np.unique(np.linspace(1,min(n//3,h[-1]),7).astype(int)):
        loss+=A(x[j:,None]-l[:-j]-gain(j)*b[:-j]).mean(0)
    w=((loss.min()+E)/(loss+E))**6
    # Preserve undamped trends within the observed time span.
    steps=np.minimum(h,n)+n*np.log1p(np.maximum(h-n,0)/n)
    pred=(l[-1]+gain(steps[:,None])*b[-1])@(w/w.sum())
    return pred*future if mult else pred+future

def empirical(x,p,h):
    n=len(x)
    r=min(n//p,28 if p>1 else 96)
    b=x[-p*r:].reshape(r,p)
    def quant(a):
        if p>=12: a=np.vstack([np.roll(a,-1,1),a,np.roll(a,1,1)])
        return quantiles(a.T).T
    center=M(b,0)
    dev=smooth(A(b-center).mean(0),1+2*(p//32))
    scale=(dev/(dev.mean()+E)*r+4)/(r+4) if r>=4 else np.ones(p)
    return quant(b)[:,(h-1)%p],quant(b[:r//2]),scale,n-(r-r//2)*p

def levels(x,p,H):
    n=len(x)
    def delta(i):
        return A(x[i:]-x[:-i]).mean()
    i=max(1,min(H,n//6))
    drift=np.clip((delta(2*i)/(delta(i)+E)-1)/.41,0,1)
    drift+=max(0,1-n/120)*(.85-drift)
    noise=min(1,(delta(1)/(delta(min(13,n//2))+E))**2)
    w=np.r_[3**R(int(np.log(n)/np.log(3))+1),n]
    w=np.unique(w)
    block=min(p if p>1 else 12,max(2,n//4))
    r=n//block
    b=M(x[-block*r:].reshape(r,block),1)
    base=np.interp(R(n),n-r*block+(R(r)+.5)*block,b)
    def clip(a,c,k):
        return np.clip(a,c-k,c+k)
    wide=1+5*drift**2
    y=clip(base,M(b),2.25*M(A(b-M(b)))*wide)+clip(x-base,0,1.5*M(A(x-base))*wide)
    s=np.r_[0.,x.cumsum()]
    u=np.r_[0.,(y+drift**2*(x-y)).cumsum()]
    cut=w.searchsorted(block)
    def means(t):
        j=np.maximum(0,t-w)
        v=np.empty(j.shape)
        v[...,:cut]=s[t]-s[j[...,:cut]]
        v[...,cut:]=u[t]-u[j[...,cut:]]
        return v/(t-j)
    return w,means,drift,noise,s

def forecast(x,ok,p,lags,h,phase,emp,lev):
    n=len(x)
    w,means,drift,noise,s=levels(x,p,h[-1])
    tail=means(n)
    z=w[:-1]
    prior=(1-noise*.88/np.sqrt(z))*(1-(1-drift)*.5*z/n)
    valid=np.flatnonzero(ok)
    _,ref,sc,start=emp
    # Past-only volatility at each origin
    span=max(32,min(128,p*2))
    vol=np.r_[0.,A(np.diff(x)).cumsum()]
    recent=np.clip((vol-vol[np.maximum(0,R(n)-span)]+E)/
                   (np.minimum(R(n),span)*(vol[-1]/n)+E),.25,4)
    grid=np.unique(np.round(np.geomspace(1,h[-1],1+int(np.ceil(np.log(h[-1])/np.log(2.4))))).astype(int))
    a=grid[:,None]
    k=np.minimum(a,n//3)
    count=len(valid)-np.searchsorted(valid,k)
    # A row is one lead, a column one observed target. Use a common
    # rectangular design even when some long leads need repeated origins.
    width=min(288,len(valid)-1)
    rank=np.linspace(0,1,width)
    ids=valid[-1-np.rint((count-1)*rank**np.clip(count/width,1,1.5)).astype(int)]
    t=ids-k+1
    mu=means(t[:,:,None])
    X=mu[:,:,:-1]-mu[:,:,1:]
    b=np.zeros((len(a),len(z)+len(lags)))
    b[:,:len(z)]=prior*(drift+(1-drift)*np.exp(-a/(2.5*z)))
    if lags:
        feat=[]
        for j in lags:
            lo=t-j
            feat.append(np.where(lo>=0,x[lo+(k-1)%j]-(s[t]-s[lo])/j,0))
        X=np.concatenate([X,np.stack(feat,axis=2)],axis=2)
    e=x[ids]-mu[:,:,-1]-(X@b[:,:,None])[:,:,0]
    # One robust reweighting of the ridge fit towards absolute loss.
    j=R(b.shape[1])
    sh=10/np.minimum(count,width)+2*k/count
    def adjust(Xt):
        G=Xt@X
        G[:,j,j]+=(G[:,j,j]+.15*(e*e).sum(1,keepdims=True)+E**2*width)*sh
        return np.linalg.solve(G,Xt@e[:,:,None])[:,:,0]*(k/a)
    db=adjust(X.transpose(0,2,1))
    dist=A(e-(X@db[:,:,None])[:,:,0])
    lim=1.5*M(dist,1)[:,None]+E
    db=adjust((X*(lim/np.maximum(lim,dist))[:,:,None]).transpose(0,2,1))
    b+=db
    err=e-(X@db[:,:,None])[:,:,0]
    exponent=.4/(1+a/32)
    scale=sc[(ids-n)%p]*recent[t-1]**exponent
    bias=M(err,1)[:,None]
    q=quantiles((err-bias)/scale)
    widen=(1+lev*.55+np.minimum(.35,4/count))*(1+drift*(np.sqrt(a/k)-1))
    q*=widen
    use=ids>=start
    row,col=np.nonzero(use)
    def score(d):
        loss=np.mean(A(d)+(2*Q-1)*d,1)+A(d[:,4])
        return np.bincount(row,weights=loss,minlength=len(a))
    main=score((err-bias)[row,col,None]-q[row]*scale[row,col,None])
    actual=ids[row,col]
    alt=score(phase[actual,None]-ref.T[(actual-n)%p])
    weight=np.clip(.4+1.6*(main-alt)/(main+alt+E),0,.8)
    weight[use.sum(1)<5]=0
    # Overlapping long-lead errors contain few independent bias samples.
    spread=q[:,7:8]-q[:,1:2]
    bias/=1+(3*k/count)*spread/(spread+2*A(bias)+E)
    q*=recent[-1]**exponent
    # Interpolate coefficients, quantiles and blend weights, never the phase.
    vals=np.column_stack((b,q,bias,weight))
    fit=np.array([np.interp(h,grid,v) for v in vals.T])
    level=tail[-1]+(tail[:-1]-tail[1:])@fit[:len(z)]
    if n>200:
        a=h/(h+n/4)*min(1,(n-200)/200)
        level+=a*(distant(x,w,tail,h)-level)
    for i,j in enumerate(lags):
        # Repeat the last observed block
        level+=fit[len(z)+i]*(x[n-j+(h-1)%j]-(s[n]-s[n-j])/j)
    return level+fit[-2]+fit[-11:-2]*sc[(h-1)%p],fit[-1]

def fill(x,ok,p):
    if ok.all(): return
    n=len(x)
    i=R(n)
    k=max(3,p)
    s=np.r_[0.,np.where(ok,x,0).cumsum()]
    c=np.r_[0,ok.cumsum()]
    lo=np.maximum(i-k//2,0)
    hi=np.minimum(i+k//2+1,n)
    count=c[hi]-c[lo]
    base=(s[hi]-s[lo])/np.maximum(count,1)
    if (count==0).any():
        t=i[ok]
        j=np.searchsorted(t,i)
        l=t[j-1]
        r=t[j.clip(max=len(t)-1)]
        base[count==0]=base[np.where(i-l<r-i,l,r)][count==0]
    if p>1:
        e=np.full(((n+p-1)//p)*p,np.nan)
        e[i[ok]]=x[ok]-base[ok]
        b=e.reshape(-1,p)
        mask=np.isfinite(b).any(0)
        shape=np.zeros(p)
        shape[mask]=np.nanmedian(b[:,mask],axis=0)
        base+=shape[i%p]
    x[~ok]=base[~ok]

def predict(y,H,m,freq):
    """Return the 0.1 through 0.9 quantiles in a (9,H) array."""
    y=np.asarray(y,dtype=float)
    ids=np.flatnonzero(np.isfinite(y))
    if not len(ids): return np.zeros((9,H))
    a=y[ids]
    low,high=a.min(),a.max()
    if low==high: return np.full((9,H),low)
    h=R(1,H+1)+len(y)-1-ids[-1]
    x=y[ids[0]:ids[-1]+1].copy()
    ok=np.isfinite(x)
    n=len(x)
    ps,lags,p=periods(freq,int(m),n)
    size=A(a)
    scale=np.partition(size,int(.9*len(a)))[int(.9*len(a))] or size.max()
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        x=np.clip(x/scale,-1e6,1e6)
    j=(np.array([.1,.5,.9])*(len(a)-1)).astype(int)
    q1,mid,q9=np.partition(x[ok],j)[j]
    log=low>=0 and len(a)>=96 and q9>1.5*q1
    unit=max(mid,.1*q9,.01)
    if log: x=np.arcsinh(x/unit)
    fill(x,ok,p)
    if n<4:
        pred=np.quantile(x[ok],Q)[:,None]*np.ones(H)
    else:
        past=0
        future=0
        lev=0
        main=np.zeros(n)
        week=0
        for j in ps:
            b,v=seasonal(x,j)
            hist=b[(R(n)-n)%j]
            f=b[(h-1)%j]
            if j==p: main=hist
            if j==7*p: week=hist
            if b@b>0: lev+=v
            x-=hist
            past+=hist
            future+=f
        raw=x+past
        wave,out=waves(x,h)
        x-=wave
        phase=x+main
        emp=empirical(phase,p,h)
        pred,wt=forecast(x,ok,p,lags,h,phase,emp,lev)
        future+=out
        pred+=future
        if p>1 and 7*p in ps and n>=14*p:
            pattern=(main+week)[-7*p:].reshape(7,p)
            pattern-=pattern.mean(1)[:,None]
            if np.any(pattern):
                alt=analog(raw-wave,p,h)
                pred+=.45*(alt-pattern.ravel()[(h-1)%(7*p)])
        if n>=5*p:
            direct=emp[0]+future-main[-p:][(h-1)%p]
            pred+=(direct-pred)*wt
        if n<250:
            pred+=.4*min(1,(250-n)/100)*(holt(raw,p,h)-pred[4])
    if log:
        ceiling=np.arcsinh(3*min(1e6,float(high)/float(scale))/unit)
        pred=unit*np.sinh(np.clip(pred,0,ceiling))
    # A point mass at zero survives quantile averaging for sparse demand.
    if low==0 and np.count_nonzero(a==0)>.1*len(a):
        zero=(y[ids[0]:ids[-1]+1]==0)
        prob=zero.sum()/len(a)
        r=min(n//p,28 if p>1 else 96)
        z=zero[-r*p:].reshape(r,p).sum(0)
        total=ok[-r*p:].reshape(r,p).sum(0)
        mass=((z+4*prob)/(total+4))[(h-1)%p]
        same=ok[1:]&ok[:-1]
        switches=((zero[1:]!=zero[:-1])&same).sum()
        rho=max(0,1-(switches+1)/(2*prob*(1-prob)*same.sum()+1))
        mass+=(zero[-1]-mass)*rho**h
        pred[Q[:,None]+.04<=mass]=0
    if low>=0: pred=np.maximum(pred,0)
    if high<=0: pred=np.minimum(pred,0)
    with np.errstate(over='ignore',under='ignore'):
        return np.maximum.accumulate(np.nan_to_num(pred*scale),axis=0)
