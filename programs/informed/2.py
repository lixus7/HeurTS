import numpy as np
from scipy.ndimage import uniform_filter1d as box
from scipy.optimize import nnls

A=np.arange
def med(x,axis=None):
    if axis is None:
        x=x.ravel()
        axis=0
    a=x.swapaxes(axis,-1)
    b=a.shape[-1]//2
    a=np.partition(a,b)
    if a.shape[-1]%2: return a[...,b]
    return .5*(a[...,b]+a[...,:b].max(-1))

def quantiles(x):
    a=np.sort(x,axis=-1)
    u=Q*(a.shape[-1]-1)
    j=u.astype(int)
    return a[...,j]+(u-j)*(a[...,np.ceil(u).astype(int)]-a[...,j])

clip=np.clip
eps=1e-12
Q=A(1,10)/10

def periods(freq,m,n):
    f=freq.upper()
    k=int(''.join(filter(str.isdigit,f)) or 1) or 1
    u=f.lstrip('0123456789').split('-')[0]
    d=round(dict(S=86400,T=1440,MIN=1440,H=24).get(u,0)/k)
    ps=[m,d,7*d]
    if u in ('W','D','B','M','MS','Q','QS'):
        ps.extend([round(x/k) for x in dict(W=[52],D=[7,365],B=[5,260],
                     M=[12],MS=[12],Q=[4],QS=[4])[u]])
    return sorted(set(int(p) for p in ps if 2<=p<=n//2)),d

def smooth(x,p):
    return box(x,2*(p//24)+1,mode='wrap')

def tile(x,i):
    return x[i%len(x)]

def season(x,p):
    n=len(x)
    b=min(40,n//p)
    y=x[-b*p:].reshape(b,p)
    spread=np.ones(p)
    if b>=4:
        z=y-med(y,1)[:,None]
        e=z-med(z,0)
        s=1.48*smooth(med(abs(e),0),p)
        s=s+.2*med(s)+eps
        bad=abs(e)>4*s
        if bad.mean()<.1:
            bad.ravel()[np.flatnonzero(~bad)[-1]+1:]=False
            y-=np.where(bad,e-clip(e,-4*s,4*s),0)
    l=y.mean(1)
    z=y-l[:,None]-np.gradient(l)[:,None]*((A(p)+.5)/p-.5)
    if b>=4:
        c=med(z,0)
        dev=abs(z-c)
        v=smooth(dev.mean(0),p)
        spread=clip((b*v/(v.mean()+eps)+4)/(b+4),.35,3) if v.mean()>eps else spread
        s=3*(v+eps)
        z=c+clip(z-c,-s,s)
        z-=z.mean(1)[:,None]
    w=np.exp(-A(b)[::-1]/10)
    w/=w.sum()
    a=w@w
    def shrink(r):
        f=w@r
        err=w@np.mean((r-f)**2,1)*a/(1-a)
        return f*max(0,1-2*err/(f@f/p+eps**2))
    g=smooth(z,p)
    return shrink(g)+shrink(z-g),spread

# Fit and refine continuous frequencies on a centered time axis.
def waves(x,h):
    n=len(x)
    if n<120:
        return 0,0
    r=x[-1536:]
    N=len(r)
    t=(A(N)-N/2)/N
    k=2*N//3
    def high(z): return z-box(z,N//6,mode='reflect')
    train=high(r[:k])
    all_y=high(r)
    test=all_y[k:]
    best=.85*(test@test)
    def regress(B,y):
        G=B@B.T
        G.flat[::len(B)+1]+=len(y)*1e-6
        return np.linalg.solve(G,B@y)
    def refine(f,y,steps):
        v=t[:len(y)]
        for it in range(steps+1):
            ang=f[:,None]*v
            C,S=np.cos(ang),np.sin(ang)
            B=np.vstack((C,S))
            b=regress(B,y)
            e=y-b@B
            if it<steps:
                u,w=np.split(b,2)
                D=(w[:,None]*C-u[:,None]*S)*v
                scale=np.hypot(w,u)+eps
                J=np.vstack((B,D/scale[:,None]))
                step=regress(J,e)[-len(f):]/scale
                f+=clip(step,-2,2)
        return b,e
    e=train
    f=np.empty(0)
    keep=None
    for i in range(1,11):
        a=abs(np.fft.rfft(e,4*k))
        a[:16]=0
        u=a.argmax()
        if a[u]**2<6*k*(e@e+eps**2*k) or u>=2*k-1: break
        f=np.append(f,u*np.pi*N/(2*k))
        b,e=refine(f,train,1)
        z=f[:,None]*t[k:]
        err=test-b[:i]@np.cos(z)-b[i:]@np.sin(z)
        if err@err<best:
            best=err@err
            keep=f.copy()
    if keep is None: return 0,0
    f=keep
    b,_=refine(f,all_y,2)
    def pred(v):
        z=f[:,None]*(.5+v/N)
        return b[:len(f)]@np.cos(z)+b[len(f):]@np.sin(z)
    return pred(A(-n,0)),pred(h-1)

# Mix stationary exponentials with a random walk, then krige tail means.
def distant(x,w,h,means):
    n=len(x)
    l=2.**A(int(np.log2(n/5))+1)
    cs=np.r_[0,x.cumsum()]
    diff=[]
    for k in l.astype(int):
        a=(cs[2*k:]-2*cs[k:-k]+cs[:-2*k])/k
        diff.append(a@a/len(a))
    rate=3.**A(1,-np.log(n)/np.log(3),-1)
    def V(k):
        return k+2*(k+np.expm1(-k*rate)/np.expm1(rate))/np.expm1(rate)
    M=(4*V(l[:,None])-V(2*l[:,None]))/l[:,None]**2
    M=np.column_stack((M,(2*l+1/l)/3))
    scale=np.maximum(diff,np.mean(diff)*.02+eps**2)
    R=M/scale[:,None]
    norm=np.linalg.norm(R,axis=0)
    a=nnls(R/norm,diff/scale)[0]/norm
    i=w[:,None].astype(float)
    j=i.T
    s=np.minimum(i,j)
    def var(k): return V(k[...,None])@a[:-1]
    G=(var(i)+var(j)-var(abs(i-j)))/2
    G+=a[-1]*s*(s-1)*(3*np.maximum(i,j)-s-1)/6
    G/=i*j
    G+=np.eye(len(w))*(G.max()*1e-6+eps**2)
    F=(np.expm1(-i*rate)/np.expm1(-rate)/i*a[:-1])@np.exp(-rate[:,None]*h)
    g=np.linalg.solve(G,np.ones(len(w)))
    mu=means@g/g.sum()
    return mu+np.linalg.solve(G,means-mu)@F

def holt(x,h,p,H):
    n=len(x)
    s=np.zeros(p)
    mul=x.min()>0 and p>1
    if p>1:
        z=x[-(n//p)*p:].reshape(-1,p)
        l=z.mean(1)[:,None]
        z=z/l-1 if mul else z-l
        c=med(z,0)
        s=(c-c.mean())*max(0,1-np.mean((z-c)**2)/(len(z)*np.mean(c*c)+eps**2))
        if mul: s/=max(1,-s.min()/.95)
    u=tile(s,A(-n,0))
    y=x/(1+u) if mul else x-u
    a,b,d=[t.ravel() for t in np.meshgrid([.1,.3,.55,.8,1],[0,.03,.12,.3,.6],[.8,.92,.98,1])]
    L=np.empty((n,len(a)))
    B=L.copy()
    L[0]=y[0]
    B[0]=0
    for i in range(1,n):
        t=d*B[i-1]
        e=a*(y[i]-L[i-1]-t)
        L[i]=L[i-1]+t+e
        B[i]=t+b*e
    def drift(k):
        return d*(1-d**k)/np.maximum(1-d,eps)+(d==1)*k
    loss=0
    for k in np.unique(np.linspace(1,min(H,max(1,n//3)),9).astype(int)):
        loss+=abs(y[k:,None]-L[:-k]-B[:-k]*drift(k)).mean(0)
    w=((loss.min()+eps)/(loss+eps))**6
    f=(L[-1]+B[-1]*drift(h[:,None]))@(w/w.sum())
    s=tile(s,h-1)
    return f*(1+s) if mul else f+s

def analog(x,d,h):
    b=min(len(x)//d,56)
    z=x[-b*d:].reshape(b,d)
    z=z-z.mean(1)[:,None]
    cost=np.array([abs(z[k:]-z[:-k]).mean(0) for k in range(1,8)])
    cost=smooth(cost,d)
    cost+=.25*cost.mean(0)+eps
    # Use last available days, charging each its true weekday distance.
    k=np.r_[1:15,21,28]
    k=k[k<=b,None]
    day=(h-1)//d
    lag=k+day
    lag=lag-7*((lag-1)//7)
    t=(h-1)%d
    W=(1/cost[lag-1,t])**4/np.sqrt(k)
    Y=z[-k,t]
    order=Y.argsort(0)
    W=np.take_along_axis(W,order,0)
    Y=np.take_along_axis(Y,order,0)
    W/=W.sum(0)
    a=W.cumsum(0)
    return (Y*(clip(a,.25,.75)-clip(a-W,.25,.75))).sum(0)*2

def empirical(x,p):
    b=min(28,len(x)//p)
    z=x[-b*p:].reshape(b,p)
    def quant(y):
        if p>=24:
            y=np.vstack([np.roll(y,j,1) for j in (-1,0,1)])
        return quantiles(y.T).T
    return quant(z),quant(z[:b//2]),(b-b//2)*p

def robust(x,p,drift):
    w=max(3,p)
    z=x[-(len(x)//w)*w:].reshape(-1,w)
    l=med(z,1)
    c=med(l)
    f=1.48/(1.05-drift)
    a=f*(med(abs(l-c))+eps)*1.5
    b=f*(med(abs(z-l[:,None]))+eps)
    y=clip(l,c-a,c+a)[:,None]+clip(z-l[:,None],-b,b)
    return np.r_[x[:len(x)-z.size],y.ravel()]

def forecast(x,seen,h,H,ps,d):
    n=len(x)
    p=ps[0] if ps else 1
    idx=A(-n,0)
    if not seen.all():
        w=min(n,max(5,p))
        mass=box(seen.astype(float),w)
        level=box(x,w)/np.maximum(mass,eps)
        empty=mass<eps
        level[empty]=x[np.maximum.accumulate(np.where(seen,A(n),0))[empty]]
        x[~seen]=level[~seen]
        for j in ps:
            z=x[-(n//j)*j:]-level[-(n//j)*j:]
            z=z.reshape(-1,j)
            mask=seen[-z.size:].reshape(z.shape)
            b=mask.sum(0)
            a=np.sort(np.where(mask,z,np.inf).T)
            c=.5*(a[A(j),b//2]+a[A(j),(b-1)//2])
            c[b==0]=0
            x[~seen]+=tile(c,idx[~seen])
            level+=tile(c,idx)
    raw=x.copy()
    removed=np.zeros(n)
    pat=np.zeros(len(h))
    base=np.zeros(p)
    spread=np.ones(p)
    for j in ps:
        before=x.copy()
        s,v=season(x,j)
        removed+=before-x
        x-=tile(s,idx)
        pat+=tile(s,h-1)
        if j==p: base,spread=s,v
    old,wave=waves(x,h)
    x-=old
    pat+=wave
    phase=tile(base,idx)
    target=x+removed
    long_shape=pat-tile(base,h-1)
    if p==d and d>1 and n>=14*d:
        week=tile(s,idx) if j==7*d else 0
        shape=tile(base,h-1)+(tile(s,h-1) if j==7*d else 0)
        alt=analog(x+phase+week,d,h)
        power=shape@shape
        blend=.5*power/(power+.12*(alt@alt)+eps**2)
        pat+=blend*(alt-shape)
    direct=n>=5*p and p>1
    if direct:
        full,check,test=empirical(target+phase,p)
    def gap(k):
        return abs(x[k:]-x[:-k]).mean()+eps
    k=max(1,min(H,n//6))
    drift=clip((gap(2*k)/gap(k)-1)/.42,0,1)
    noise=min(1,(gap(1)/gap(min(13,n//3)))**2)
    short=clip((120-n)/100,0,1)
    drift+=short*(.8-drift)
    noise*=1-.65*short
    y=robust(x,p,drift)
    w=np.r_[3**A(int(np.log(n/2)/np.log(3))+1),n]
    slow=w[:-1]
    lag=[j for j in ps if j<=n//3][:2]
    cs=np.r_[0,x.cumsum()]
    cy=np.r_[0,y.cumsum()]
    def means(t):
        l=t[:,None]
        r=np.maximum(0,l-w)
        return np.where(w<=p,cs[l]-cs[r],cy[l]-cy[r])/(l-r)
    def design(t,end):
        u=means(t)
        Z=[u[:,:-1]-u[:,1:]]
        for j in lag:
            a=end-((end-t)//j+1)*j
            Z.append((x[a]-(cs[t]-cs[t-j])/j)[:,None])
        return np.hstack(Z),u[:,-1]
    keep=slow/(slow+noise*3)*(1-noise*np.exp(-slow/6))
    def prior(r):
        decay=np.exp(-r[:,None]/(2.5*slow))
        return keep*(drift+(1-drift)*decay/(1+3*slow/n))
    tail=means(np.array([n]))[0]
    delta=tail[:-1]-tail[1:]
    level=tail[-1]+prior(h)@delta
    # Time-varying innovation scale.
    v=tile(spread,idx)
    vol=np.r_[0,abs(np.diff(x))/v[1:]]
    vc=np.r_[0,vol.cumsum()]
    window=min(n,max(24,p,round(np.sqrt(n))))
    def scale(t,r):
        a=np.maximum(0,t-window)
        local=(vc[t]-vc[a])/(t-a)
        rel=clip(local/(vc[-1]/n+eps),.25,4)
        return 1+.5*(np.sqrt(rel)-1)*np.exp(-r/window)
    sf=tile(spread,h-1)*scale(n,h)
    left=max([1]+lag)
    last=max(1,min(h[-1],n//3))
    grid=np.unique(np.geomspace(1,last,1+int(np.ceil(np.log(last)/1.4))).round().astype(int))
    # Sample observed targets without replacement when there is enough history.
    obs=np.flatnonzero(seen)
    lo=np.maximum(1,np.rint(.6*grid).astype(int))[:,None]
    hi=np.maximum(lo,np.rint(1.55*grid).astype(int)[:,None])
    size=len(obs)-obs.searchsorted(left+lo-1)
    N=min(352,int(size.max()))
    i=A(N)
    u=(i+.5)/N
    end=obs[-1-(u*(np.minimum(size,N)+np.maximum(size-N,0)*u**.5)).astype(int)]
    r=lo+((i*.618034%1)*(hi-lo+1)).astype(int)
    r=np.minimum(r,end-left+1)
    t=end+1-r
    D,m=design(t.ravel(),end.ravel())
    residual=target[end]-(m+(D[:,:len(slow)]*prior(r.ravel())).sum(1)).reshape(r.shape)
    factor=v[end]*scale(t,r)*(r/grid[:,None])**(.5*drift)
    D=D.reshape(len(grid),N,-1)
    lam=np.r_[slow,lag]
    penalty=.025+2.5*(grid[:,None]+lam)/n+6/np.minimum(N,size)
    reg=penalty*((D*D).mean(1)+.04*residual.var(1,keepdims=True)+eps**2)*N
    diag=A(len(lam))
    T=D.transpose(0,2,1)
    for it in range(2):
        G=T@D
        G[:,diag,diag]+=reg
        beta=np.linalg.solve(G,T@residual[...,None])
        err=residual-(D@beta)[...,0]
        if not it:
            wt=np.minimum(1,(1.4*med(abs(err),1)[:,None]+eps)/(abs(err)+eps))
            T=T*wt[:,None,:]
    quant=quantiles(err/factor)
    quant-=quant[:,4:5]*(.2+.65*np.minimum(1,4*grid[:,None]/n))
    quant=quant[:,4:5]+(quant-quant[:,4:5])*np.sqrt(1+min(.8,8/N+1.5*p/n))
    if direct:
        def loss(E):
            return ((E*(Q-(E<0))).mean(2)*(end>=n-test)).sum(1)
        ref=loss(err[...,None]-quant[:,None,:]*factor[...,None])
        val=loss((target[end]+phase[end])[...,None]-check.T[(end-n)%p])
        weights=clip(.4+1.8*(ref-val)/(ref+val+eps),0,.8)
    lg,lh=np.log(grid),np.log(h)
    def interp(values):
        return np.array([np.interp(lh,lg,a) for a in values.T])
    C=interp(beta[...,0])
    level+=delta@C[:len(slow)]
    for j,c in zip(lag,C[len(slow):]):
        level+=c*(x[-j+(h-1)%j]-(cs[n]-cs[n-j])/j)
    if n>200:
        try:
            other=distant(x,w,h,tail)
            z=other-level
            level+=min(1,(n-200)/200)*h/(h+n/4)*box(z,min(p,len(z)))
        except (RuntimeError,np.linalg.LinAlgError):
            pass
    out=pat+level+interp(quant)*sf*(np.maximum(1,h/grid[-1])**(.5*drift))
    if n<250:
        z=holt(raw,h,p,H)
        out+=.4*min(1,(250-n)/100)*(z-out[4])
    if direct:
        u=np.interp(lh,lg,weights)
        out+=u*(full[:,(h-1)%p]+long_shape-out)
    return out

@np.errstate(all="ignore")
def predict(y,H,m,freq):
    valid=np.isfinite(y)
    idx=np.flatnonzero(valid)
    if not len(idx): return np.zeros((9,H))
    start,end=idx[0],idx[-1]+1
    obs=y[valid]
    low,high=obs.min(),obs.max()
    if low==high: return np.full((9,H),low,dtype=float)
    if len(idx)<4:
        return np.repeat(np.quantile(obs/max(abs(low),abs(high)),Q)[:,None],H,1)*max(abs(low),abs(high))
    h=A(1,H+1)+len(y)-end
    scale=max(abs(low),abs(high))
    # Guard against a single value exhausting floating point precision.
    second=np.partition(abs(obs),-2)[-2]
    if 0<second<scale*1e-6: scale=second
    x=clip(y[start:end]/scale,-10,10)
    mask=valid[start:end]
    x[~mask]=0
    ps,d=periods(freq,m,len(x))
    pos=low>=0
    unit=0
    if pos and len(idx)>=60:
        a,b,c=np.quantile(x[mask],[.05,.5,.95])
        if c>1.5*a:
            unit=max(b,c/5,eps)
            x=np.arcsinh(x/unit)
    out=forecast(x,mask,h,H,ps,d)
    if unit: out=unit*np.sinh(clip(out,-40,40))
    a,b=max(-10,low/scale),min(10,high/scale)
    out=clip(out,0 if pos else a-2*(b-a),b+2*(b-a))
    if pos and low==0 and np.count_nonzero(obs)*2<len(obs):
        # Keep the atom at zero where both phase and recent history support it.
        p=ps[0] if ps else 1
        cnt=min(40,len(x)//p)
        z=x[-cnt*p:].reshape(cnt,p)
        ok=mask[-z.size:].reshape(z.shape)
        recent=(obs[-max(p,24):]==0).mean()
        mass=(((z==0)&ok).sum(0)+4*recent)/(ok.sum(0)+4)
        out[Q[:,None]<tile(mass,h-1)*recent**.5]=0
    out=np.nan_to_num(out*scale,nan=med(clip(obs/scale,-1,1))*scale)
    return np.sort(out,axis=0)
