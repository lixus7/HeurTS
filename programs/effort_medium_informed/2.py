import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.optimize import nnls

Q = np.arange(1,10)/10
eps = 1e-14

def periods(m,f,n):
    f=f.upper()
    k=max(1,int(''.join(c for c in f if c.isdigit()) or 1))
    d=next((v//k for u,v in [('S',86400),('T',1440),('MIN',1440),('H',24)]
            if f.endswith(u)),1)
    a={'D':[7,365],'W':[52],'M':[12],'Q':[4],'B':[5]}.get(f,[])
    ps=sorted(p for p in set([m,d,7*d]+a if d>1 else [m]+a) if 1<p<=n//2)
    return ps, d if d in ps else (ps[0] if ps else 1)

def fill(x,ok,p):
    if ok.all(): return x
    # Local level and typical deviation at this phase
    w=min(len(x),max(3,p))
    z=np.where(ok,x,0)
    count=smooth(ok.astype(float),w,mode='nearest')
    level=smooth(z,w,mode='nearest')/np.maximum(count,eps)
    i=np.arange(len(x))
    good=count>eps
    if good.any():
        level[~good]=np.interp(i[~good],i[good],level[good])
    else: level[:]=np.median(x[ok])
    if p>1:
        phase=(i-len(i))%p
        r=x-level
        mat=np.pad(r,((-len(x))%p,0),constant_values=np.nan).reshape(-1,p)
        use=np.isfinite(mat).any(0)
        s=np.zeros(p)
        s[use]=np.nanmedian(mat[:,use],axis=0)
        level+=s[phase]
    return np.where(ok,x,level)

def clean(x,p):
    if p==1 or len(x)<4*p: return
    a=x[-(len(x)//p)*p:].reshape(-1,p)
    r=a-np.median(a,axis=1)[:,None]
    r-=np.median(r,axis=0)
    scale=1.483*np.median(abs(r),axis=0)
    bound=4*(smooth(scale,2*(p//24)+1,mode='wrap')+.15*scale.mean()+eps)
    bad=abs(r)>bound
    if bad.mean()>.1: return
    end=np.flatnonzero(~bad.ravel())
    if end.size: bad.ravel()[end[-1]+1:]=False
    a-=np.where(bad,r-np.clip(r,-bound,bound),0)

def template(x,p):
    k=min(48,len(x)//p)
    a=x[-k*p:].reshape(k,p)
    # Subtract local drift, without fitting a line through the seasonal wave
    r=a-smooth(x,p,mode='reflect')[-k*p:].reshape(k,p)
    r-=r.mean(1,keepdims=True)
    if k>=4:
        med=np.median(r,axis=0)
        dev=abs(r-med)
        b=3*(1.483*np.median(dev,axis=0)+.25*dev.mean()+eps)
        r=med+np.clip(r-med,-b,b)
    w=np.exp(np.arange(1-k,1)/12)
    w/=w.sum()
    v=w@w
    def shrink(z):
        s=w@z
        noise=(w@((z-s)**2).mean(1))*v/(1-v)
        return s*max(0,1-2*noise/(s@s/p+eps**2))
    if p<8: return shrink(r)
    lo=smooth(r,2*(p//16)+3,axis=1,mode='wrap')
    return shrink(lo)+shrink(r-lo)

def waves(x,H):
    n=min(len(x),1536)
    if n<96: return 0.
    y=x[-n:]-smooth(x[-n:],max(9,n//10))
    t=np.arange(n)-(n-1)/2
    def basis(f,start,length):
        a=np.empty((len(f),length),complex)
        a[:]=np.exp(1j*f[:,None])
        a[:,0]=np.exp(1j*f*start)
        a.cumprod(axis=1,out=a)
        return np.vstack((a.real,a.imag))
    def fit(k,limit,check):
        u=t[:k]
        train=x[-n:][:k]
        train=train-smooth(train,max(9,n//10)) if check else y
        r=train.copy()
        base=y[k:]@y[k:]
        best=.85*base
        chosen=0
        size=1<<(4*k-1).bit_length()
        freq=[]
        pred=0.
        for j in range(limit):
            power=abs(np.fft.rfft(r,size))
            power[:int(5*size/k)]=0
            i=power.argmax()
            if power[i]**2 < max(.012,8/k)*k*(r@r+eps**2): break
            freq.append(2*np.pi*i/size)
            f=np.array(freq)
            for step in range(2):
                A=basis(f,u[0],k)
                c,s=A[:j+1],A[j+1:]
                b=np.linalg.solve(A@A.T+np.eye(len(A))*1e-8,A@train)
                r=train-b@A
                if step==0:
                    a,d=np.split(b,2)
                    grad=(d[:,None]*c-a[:,None]*s)*u
                    f+=np.clip((grad@r)/((grad*grad).sum(1)+eps**2),-2/k,2/k)
            freq=list(f)
            if check:
                e=y[k:]-b@basis(f,t[k],n-k)
                if e@e<best: best,chosen=e@e,j+1
            else: pred=(b,f)
        return chosen if check else pred
    count=fit(2*n//3,10,True)
    if not count: return 0.
    result=fit(n,count,False)
    if not result: return 0.
    b,f=result
    wave=b@basis(f,t[0]+n-len(x),len(x)+H)
    return np.clip(wave,-2*abs(y).max(),2*abs(y).max())

def sums(x):
    return np.r_[0.,np.cumsum(x)]

def distant(x,W,M,h):
    # G(j) is the variance of a sum of j observations. A linear
    # variogram also works here since the predictor weights sum to one.
    n=len(x)
    L=2**np.arange(int(np.log2(n/5))+1)
    z=sums(x)
    v=np.array([np.mean(((z[2*l:]+z[:-2*l]-2*z[l:-l])/l)**2) for l in L])
    rho=np.exp(-1/L[1:-1])
    def kernel(t):
        t=t[...,None].astype(float)
        ar=t+2*rho/(1-rho)*(t+np.expm1(-t/L[1:-1])/(1-rho))
        return np.concatenate((t,ar,(t-t**3)/6),axis=-1)
    A=(4*kernel(L)-kernel(2*L))/L[:,None]**2
    scale=1/(v+.05*v.mean()+eps**2)
    A*=scale[:,None]
    norm=np.linalg.norm(A,axis=0)+eps
    try:
        coeff=nnls(A/norm,v*scale)[0]/norm
    except RuntimeError:
        return np.full(len(h),M[0])
    g=kernel(W)@coeff
    C=(g[:,None]+g-kernel(abs(W[:,None]-W))@coeff)/(2*W[:,None]*W)
    def diff(t):
        t=t[...,None]
        return (coeff[0]+(1-2*rho*np.expm1(-t/L[1:-1])/(1-rho))@coeff[1:-1]
                -coeff[-1]*t[...,0]*(t[...,0]+1)/2)
    B=(diff(W[:,None]+h-1)-diff(h-1))/(2*W[:,None])
    D=C[:-1,:-1]-C[-1,:-1]-C[:-1,-1:]+C[-1,-1]
    a=np.linalg.solve(D+np.eye(len(D))*(.01*v.mean()+eps**2),
                      B[:-1]-B[-1]-C[:-1,-1:]+C[-1,-1])
    return M[-1]+(M[:-1]-M[-1])@a

def classic(x,H):
    n=len(x)
    a,b,d=np.indices((5,4,5)).reshape(3,-1)
    a=np.array([.1,.3,.5,.8,1])[a]
    b=np.array([0,.05,.2,.5])[b]
    d=np.array([.75,.9,.96,.99,1])[d]
    l=np.empty((n,len(a)))
    r=np.zeros_like(l)
    l[0]=x[0]
    for i in range(1,n):
        e=x[i]-l[i-1]-d*r[i-1]
        l[i]=x[i]-(1-a)*e
        r[i]=d*r[i-1]+a*b*e
    phi=np.cumsum(d**np.arange(1,H+1)[:,None],axis=0)
    loss=0.
    for h in np.unique(np.linspace(1,min(H,n//2),10).astype(int)):
        loss+=abs(x[h:,None]-l[:-h]-r[:-h]*phi[h-1]).mean(0)
    w=((loss.min()+eps)/(loss+eps))**6
    return (l[-1]+r[-1]*phi)@(w/w.sum())

def short_model(raw,season,p,H):
    n=len(raw)
    if n<4: return np.full(H,raw[-1])
    if p==1 or n<3*p or raw.min()<=0:
        return classic(raw-season[:n],H)+season[n:]
    # Ratio seasonality for short positive series, regularized by
    # agreement across repeats. The origin starts a fresh cycle.
    k=n//p
    a=raw[-k*p:].reshape(k,p)
    ratio=a/a.mean(1,keepdims=True)-1
    pat=np.median(ratio,axis=0)
    pat-=pat.mean()
    noise=((ratio-pat)**2).mean()/(k-1)
    strength=max(0,1-2*noise/((pat*pat).mean()+eps))
    factor=np.maximum(.25,1+strength*pat)[np.arange(-n,H)%p]
    return classic(raw/factor[:n],H)*factor[n:]

def quant(z):
    a=np.sort(z,axis=-1)
    t=Q*(a.shape[-1]-1)
    i=t.astype(int)
    return a[...,i]*(1-t+i)+a[...,np.ceil(t).astype(int)]*(t-i)

def phase_dist(x,p):
    k=min(28,len(x)//p)
    a=x[-k*p:].reshape(k,p)
    def dist(z):
        if p>=12: z=np.vstack((z,np.roll(z,1,1),np.roll(z,-1,1)))
        return quant(z.T).T
    return dist(a),dist(a[:k//2]),(k-k//2)*p

def analog(x,p,H):
    a=x[-(len(x)//p)*p:].reshape(-1,p)[-56:]
    a=a-a.mean(1,keepdims=True)
    taps=np.r_[1:15,21,28]
    taps=taps[taps<len(a)]
    cost=np.array([abs(a[j:]-a[:-j]).mean(0) for j in taps])
    cost=smooth(cost,2*(p//24)+1,axis=1,mode='wrap')
    cost=.7*cost+.3*cost.mean(0)+.05*cost.mean()+eps
    i=np.arange(H)
    # Match weekday across forecast weeks
    lag=1+(taps[:,None]-1+i//p)%7
    z=a[-taps[:,None],i%p]
    w=cost[lag-1,i%p]**-4
    order=z.argsort(0)
    w=np.take_along_axis(w,order,0)
    c=np.clip(w.cumsum(0)/w.sum(0),.25,.75)
    return (np.take_along_axis(z,order,0)*np.diff(c,axis=0,prepend=.25)).sum(0)*2

def forecast(x,ok,H,p,ps,raw,season,long):
    n=len(x)
    h=np.arange(1,H+1)
    def gap(l):
        return abs(x[l:]-x[:-l]).mean()
    l=max(1,min(H,n//6))
    drift=np.clip((gap(min(n-1,2*l))/(gap(l)+eps)-1)/.42,0,1)
    short=100/(100+n)
    drift+=short*(1-drift)
    noise=min(1,gap(1)/(gap(min(13,n-1))+eps))**2
    W=np.unique(np.r_[3**np.arange(1+int(np.log(n)/np.log(3))),n])
    block=max(p,3)
    base=np.repeat(np.median(np.pad(x,((-n)%block,0),mode='edge').reshape(-1,block),
                             axis=1),block)[-n:]
    def bound(z,c):
        med=np.median(z)
        dev=abs(z-med)
        lim=c*(1.483*np.median(dev)+.1*dev.mean()+eps)/(1-.9*drift)
        return np.clip(z,med-lim,med+lim)
    robust=bound(base,1.5)+bound(x-base,1)
    M=np.empty((n+1,len(W)),order='F')
    M[0]=0
    z,r=sums(x),sums(robust)
    for col,j in enumerate(W):
        u=z if j<=block else r
        M[j:,col]=(u[j:]-u[:-j])/j
        M[1:j,col]=u[1:j]/np.arange(1,j)
    D=np.ascontiguousarray(M[:,:-1]-M[:,1:])
    B=M[:,-1]
    scale=np.ones(p)
    k=min(28,n//p)
    if k>=4 and p>1:
        a=x[-k*p:].reshape(k,p)
        s=abs(a-np.median(a,axis=0)).mean(0)
        s=smooth(s,2*(p//32)+1,mode='wrap')
        scale=np.clip(1+k/(k+4)*(s-s.mean())/(s.mean()+eps),.25,4)
    # Causal change scale
    change=abs(np.diff(x,prepend=x[0]))
    z=sums(change)
    t=np.arange(n+1)
    w=max(16,min(2*p,128))
    v=(z-z[np.maximum(t-w,0)])/np.minimum(t,w).clip(1)
    vol=np.clip(((v+eps)/(change.mean()+eps))**.35,.5,2)
    recent=[]
    for j in ps:
        if j<=n//3:
            r=sums(x)
            recent.append((j,x-(r[t[1:]]-r[np.maximum(t[1:]-j,0)])/np.minimum(t[1:],j)))
    def design(o,target):
        parts=[D[o]]
        for j,r in recent:
            idx=target-((target-o)//j+1)*j
            parts.append(np.where(idx>=0,r[idx],0)[...,None])
        return np.concatenate(parts,axis=-1)
    F=design(np.full(H,n),n+h-1)
    anchors=np.unique(np.round(np.geomspace(1,H,1+int(np.log(H)))).astype(int))
    points=np.flatnonzero(ok)
    lag=np.minimum(anchors,max(1,n//3))[:,None]
    first=points.searchsorted(lag)
    size=min(288,len(points))
    u=1-(1-np.arange(size)/size)**1.5
    available=len(points)-first
    indices=np.arange(size)+((available-size)*u).astype(int)
    target=points[first+np.where(available>=size,indices,(available*u).astype(int))]
    o=target-lag+1
    X=design(o,target)
    Y=x[target]-B[o]
    prior=np.exp(-anchors[:,None]/(2.5*W[:-1]))*np.minimum(1,n/(4*W[:-1]))
    prior=(drift+(1-drift)*prior)*(1-noise*np.minimum(1,lag/W[:-1])/np.sqrt(W[:-1]))
    prior=np.pad(prior,((0,0),(0,len(recent))))
    err=Y-(X@prior[...,None])[...,0]
    risk=abs(err).mean(1,keepdims=True)+eps
    penalty=12*lag*size/len(points)
    reg=np.eye(X.shape[2])*(penalty*risk**2+
        np.einsum('ijk,ijk->ik',X,X)*(.025+short*.25))[:,None,:]
    weight=1/np.maximum(1,abs(err)/risk)
    for _ in range(2):
        A=X.transpose(0,2,1)*weight[:,None,:]
        b=np.linalg.solve(A@X+reg,A@err[...,None])
        e=err-(X@b)[...,0]
        weight=1/np.maximum(.4,abs(e)/risk)
    coefs=prior+b[...,0]
    norm=scale[(target-n)%p]*vol[o]
    widths=quant(e/norm)
    center=widths[:,4:5]
    widen=1+.5/max(2,k)+min(.12,4/size)
    widths=(widths-center)*widen+center*n/(n+8*lag)
    def interp(z):
        return np.array([np.interp(h,anchors,row) for row in np.array(z).T])
    level=B[n]+(F*interp(coefs).T).sum(1)
    if n>200:
        far=np.interp(h,anchors,distant(x,W,M[-1],anchors))
        adjust=far-level
        if p>1: adjust=smooth(adjust,min(p,H))
        level+=adjust*h/(h+n/4)*min(1,(n-200)/200)
    pred=level+season[n:]
    if n<250:
        pred+=(short_model(raw,season,p,H)-pred)*.4*min(1,(250-n)/100)
    band=interp(widths)
    out=pred+band[4]+(band-band[4])*scale[(h-1)%p]*(1+(vol[n]-1)*np.exp(-h/w))
    if k>=5:
        emp,early,test=phase_dist(raw-long[:n],p)
        rows,cols=np.nonzero(target>=n-test)
        ii=target[rows,cols]
        alt=early.T[(ii-n)%p]+(long[ii]-raw[ii])[:,None]
        main=widths[rows]*norm[rows,cols,None]-e[rows,cols,None]
        main+=(x[ii]+season[ii]-raw[ii])[:,None]
        def loss(r):
            cost=np.maximum(r,0).sum(1)-r@Q
            return np.bincount(rows,weights=cost,minlength=len(anchors))
        a,c=loss(main),loss(alt)
        mix=np.clip(.4+2*(a-c)/(a+c+eps),0,.8)
        out+=(emp[:,(h-1)%p]+long[n:]-out)*np.interp(h,anchors,mix)
    return out

@np.errstate(all='ignore')
def predict(y,H,m,freq):
    y=np.asarray(y,dtype=float)
    idx=np.flatnonzero(np.isfinite(y))
    if not len(idx): return np.zeros((9,H))
    a=y[idx]
    if a.min()==a.max(): return np.full((9,H),a[0])
    tail=len(y)-1-idx[-1]
    y=y[idx[0]:idx[-1]+1]
    n=len(y)
    ok=np.isfinite(y)
    mag=abs(a).max()
    typical=np.quantile(abs(a),.95)
    if typical>0: mag=min(mag,typical*100)
    x=np.where(ok,np.clip(y/mag,-1,1),np.nan)
    data=x[ok]
    low,mid,high=np.quantile(data,[.05,.5,.95])
    positive=a.min()>=0
    trans=positive and len(a)>=80 and high>1.5*low
    unit=max(mid,.1*high,eps)
    if trans: x=np.arcsinh(x/unit)
    ps,p=periods(int(m),freq,n)
    raw=fill(x,ok,p)
    x=raw.copy()
    clean(x,p)
    steps=H+min(tail,n)
    time=np.arange(-n,steps)
    season=np.zeros(len(time))
    long=season.copy()
    for j in ps:
        shape=template(x,j)[time%j]
        x-=shape[:n]
        season+=shape
        if j>p: long+=shape
    if p>1 and 7*p in ps and n>=14*p:
        z=analog(raw,p,steps)
        strength=season[:n].std()
        weight=.5*strength/(strength+.25*x.std()+eps)
        season[n:]+=weight*(z-season[n:])
    osc=waves(x,steps)
    season+=osc
    long+=osc
    x-=np.broadcast_to(osc,season.shape)[:n]
    out=forecast(x,ok,steps,p,ps,raw,season,long)[:,-H:]
    if trans: out=unit*np.sinh(np.clip(out,-40,40))
    if positive:
        out=np.maximum(0,out)
        # Preserve the point mass at zero for intermittent demand.
        if (a==0).mean()>.1:
            k=min(n//p,28)
            z=raw[-k*p:].reshape(k,p)==0
            rate=(z.sum(0)+4*z.mean())/(k+4)
            tail_rate=(a[-max(3,p):]==0).mean()
            lead=np.arange(steps-H,steps)
            prob=rate[lead%p]
            prob=prob+(tail_rate-prob)*np.exp(-(lead+1)/max(3,p))
            out[Q[:,None]<prob]=0
    if a.max()<=0: out=np.minimum(0,out)
    out=np.nan_to_num(out*mag,nan=a[-1])
    return np.sort(out,axis=0)
