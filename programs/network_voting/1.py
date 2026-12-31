"""Fixed multiscale filter bank with prequential attention."""
import numpy as np
from functools import lru_cache


def _clock(m,f):
    f=f.upper().split('-')[0]
    u=f.lstrip('0123456789')
    s=max(1,int(f[:len(f)-len(u)] or 1))
    day={'S':86400,'T':1440,'MIN':1440,'H':24}.get(u,0)
    cycles={'D':(7,365),'W':(52,), 'B':(5,260),'M':(12,),
            'MS':(12,),'Q':(4,),'QS':(4,),'S':(3600,86400)}
    return list(dict.fromkeys([m]+[round(k/s) for k in cycles.get(u,(day,day*7))]))


@lru_cache(64)
def build(m, freq, H, L):
    """Return tied projections, priors and sparse sampling coordinates."""
    # L is a power-of-two lower bound on length. Shared weights
    # on the time axis, with integer offsets for the dilated filters.
    ps=[k for k in _clock(m,freq) if 2<=k<1.5*L][:3]
    w=np.array([1,4,16,64,256,1024,8192])[:,None]
    # mixing matrix for local level, mean reversion and two damping times
    eye=np.eye(len(w))
    A=np.vstack([eye,.65*eye[:-1]+.35*eye[1:],eye[1:],eye[1:]])
    B=np.vstack([np.zeros((13,7)),eye[1:],eye[1:]])
    prior=np.array([4,2,1,1,1,1,2]+[.5]*6+[.65]*6+[.35]*6)
    # Rows of S mix phase, current level and recent offsets at 3 scales.
    S=np.array([[1,0,0,0],[1,1,0,0],[1,0,1,0],[1,0,0,1],
                [1,.5,0,.5]])
    sp=np.array([1.5,1,1,1.5,1])
    j=np.arange(min(288,2*L))
    grid=np.stack([(j+j*2**.5%1)/len(j),j*((5**.5-1)/2)%1])
    leads=3.**np.arange(1+int(np.ceil(np.log(H)/np.log(3))))
    q=np.arange(1,10)/10
    # The other prior rows are shared over periods and memory depths.
    revert_tau=np.array([[3.],[16.],[96.]])
    extra_prior=np.array([1.,1.,1.,1.,.65,.7])
    bridge_prior=np.full(6,.6)
    drift_prior=np.full(6,.25)
    seasonal_prior=np.array([1.,.6])
    profile_prior=np.array([1.,.5,.7,.5])
    # Channel projections from log level and log volatility.
    envelope=np.array([[1.,0.],[.5,0.],[0.,1.]])
    return (tuple(ps),w,A,B,prior,S,sp,revert_tau,extra_prior,envelope,
            np.linspace(0,1,7),bridge_prior,drift_prior,seasonal_prior,
            profile_prior,grid,leads,q,np.arange(1,H+1))


def _sum(y):
    return np.concatenate(([0.],y.cumsum()))


def _avg(c,o,w):
    d=np.minimum(o,w)
    return (c[o]-c[o-d])/np.maximum(1,d)


def _period(x):
    # Hard attention over autocorrelation of a high-pass channel.
    n=x.size
    i=np.arange(n)
    w=max(4,n//12)
    a,b=np.maximum(i-w,0),np.minimum(i+w+1,n)
    c=_sum(x)
    d=x-(c[b]-c[a])/(b-a)
    ac=np.fft.irfft(abs(np.fft.rfft(d,1<<(2*n-1).bit_length()))**2)
    p=np.arange(2,n//3)
    s=(ac[p]-.5*np.maximum(0,ac[p//2]))/(ac[0]+1e-30)/(1-p/n)
    j=s.argmax()
    return int(p[j]) if s[j]>.38 else 0


def _pool(x,p,k):
    n=len(x)
    a=np.zeros(((n+p-1)//p,p))
    a.ravel()[:n]=x
    a=a.cumsum(axis=0)
    a[k:]-=a[:-k]
    a/=np.minimum(k,np.arange(1,len(a)+1))[:,None]
    return a.ravel()[:n]


def _bank(x,o,h,W):
    """Apply the very same filters to historical and future queries.
    o = prefix length, h = lead. Each row is one expert.
    """
    ps,w,A,B,prior,S,sp,tau,extra=W[:9]
    n=x.size
    c=_sum(x)
    # Prefix differences implement a bank of unit-sum box convolutions.
    level=_avg(c,o,w)
    u=np.minimum(w,o//2).clip(1)
    delta=(_avg(c,o,u)-_avg(c,o-u,u))*(o>=2)
    delay=.5*(np.minimum(w,o)-1)
    d1=(delay-u*np.expm1(-h/u))/u
    d2=(delay+np.minimum(4*u,h))/u
    base=A@level
    base[13:]+=(B[13:]@delta)*np.vstack((d1[1:],d2[1:]))
    # Dynamic skips to the slow level.
    revert=level[-1]+(level[0]-level[-1])*np.exp(-h/tau)
    heads=[base,revert]
    priors=[prior,extra[:3]]
    # Anchor a long-baseline velocity on a faster sensor. The damping
    # factor ranges from one (fresh evidence) down to zero.
    fast=np.minimum(o,np.maximum(1,u//6))
    anchor=_avg(c,o,fast)
    speed=(.5*(fast-1)-u*np.expm1(-h/u))/u
    bridge=anchor+speed*delta
    drift=level[0]-delta*np.expm1(-h/u)
    heads.extend((bridge[1:],drift[1:]))
    priors.extend(W[11:13])
    periods=list(ps)
    if n>=48:
        p=_period(x)
        if p and p not in periods:
            periods.append(p)
    for p in periods:
        if p*1.45>n:
            continue
        ok=o>=p
        lag=-h%p
        t=np.maximum(o-1-lag,0)
        win=np.array([[1],[max(3,p//6)],[p]])
        lev=_avg(c,o,win)
        def add(v,pr):
            heads.append(np.where(ok,v,level[0]))
            priors.append(pr)
        add(x[t][None,:],extra[3:4])
        for k in (4,64):
            if k>4 and n<5*p:
                continue
            z=_pool(x,p,k)
            shift=lev-_avg(_sum(z),o,win)
            pat=z[t]
            add(S@np.vstack((pat,shift)),sp)
            # Whole-cycle finite differences, extrapolated from phase age.
            width=np.maximum(1,np.minimum(o//(2*p),k))*p
            diff=_avg(c,o,width)-_avg(c,np.maximum(o-width,0),width)
            age=.5*np.minimum(k-1,t//p)*p+lag
            trend=pat+diff*(age+np.minimum(h,2*width))/width
            ratio=shift[2]/(abs(lev[2]-shift[2])+.15*abs(level[-1])+1e-15)
            add(np.stack((np.where(o>=2*p,trend,pat),pat*(1+ratio.clip(-1,2)))),
                extra[4:])
            # A local deviation from a clock template may decay, persist,
            # or continue moving. Time constants are proportional to period.
            fading=pat+shift[0]*np.exp(-h/max(2,p/3))
            turn=pat+shift[2]-diff*np.expm1(-h/width)
            add(np.stack((fading,np.where(o>=2*p,turn,pat))),W[13])
            if p>=16:
                r=max(1,p//24)
                # Delayed symmetric convolution, followed by causal phase pooling.
                y=_avg(c,np.arange(1,n+1),2*r+1)
                z=_pool(y,p,k)
                t2=np.maximum(o-1-((-h-r)%p),0)
                a=z[t2]
                b=lev-_avg(_sum(z),o,win)
                add(S@np.vstack((a,b)),sp)
        # Project a high-pass channel onto phase. At clock time t this
        # filter represents phase t - radius; both endpoints are included.
        r=p//2
        b=p-1-r
        y=x[b:n-p+1+b]-_avg(c,np.arange(p,n+1),p)
        if p%2==0:
            y=y-.5*(x[:n-p+1]-x[p-1:])/p
        pattern=_pool(y,p,32)
        a=o-p-((-h-r)%p)
        phi=pattern[a.clip(0)]
        smooth=lev[2]
        # Short and long local velocities, always anchored on one cycle.
        cols=[smooth+phi]
        for cycles in (1,4,16):
            width=np.maximum(1,np.minimum(o//(2*p),cycles))*p
            diff=_avg(c,o,width)-_avg(c,np.maximum(o-width,0),width)
            ext=diff*(.5*(p-1)-2*width*np.expm1(-h/(2*width)))/width
            cols.append(phi+smooth+ext)
        add(np.where(a>=0,np.stack(cols),pat),W[14])
    return np.vstack(heads),np.concatenate(priors)


def _readout(seq,origins,E,valid,target,F,loc,horizon,n,W):
    # E has axes (lead band, head, historical query).
    q=W[-2]
    count=valid.sum(1,keepdims=True).clip(1)
    # Banded attention. Score each head against the same held-out targets.
    eff=np.minimum(count,n/loc[:,None])
    ae=abs(E)
    err=(ae*valid[:,None,:]).sum(2)/count
    best=err.min(1,keepdims=True)
    logit=np.log(F[1])-(3+np.minimum(26,2*np.sqrt(eff)))*np.log(
        (err+1e-14)/(best+1e-14))
    # Likelihood gate from the latest short-range forecasts. Poor prediction
    # of the current level is evidence against extrapolating an old trend.
    age=n-1-target
    recent=valid*np.exp(-age/max(6,min(48,n/48)))
    recent/=recent.sum(1,keepdims=True)+1e-14
    recent_err=np.einsum('bij,bj->bi',ae,recent)
    ref=recent_err.min(1,keepdims=True)
    excess=np.maximum(0,np.log((recent_err+best+1e-14)/(ref+best+1e-14))-.2)
    penalty=np.maximum.accumulate(excess,axis=0)
    logit-=10*penalty
    att=np.exp(logit-logit.max(1,keepdims=True))
    att/=att.sum(1,keepdims=True)
    e=np.einsum('bi,bij->bj',att,E)
    point=att@F[0]
    # Scale attention: each key is a candidate noise envelope.
    # Compare normalized Laplace log scores (common offset cancels).
    v=_sum(np.r_[0.,abs(np.diff(seq))])
    vol=_avg(v,origins,32)
    vf=_avg(v,len(seq),32)
    floor=.12*v[-1]/len(seq)+1e-14
    volratio=(vf+floor)/(vol+floor)
    logvol=np.log(volratio.clip(.2,5))
    # Candidate envelopes vary with phase intensity or recent variability.
    intensity=seq[target]-e
    floor=.15*abs(seq).mean()+1e-14
    lv=np.log(abs(intensity)+floor)
    lf=np.log(abs(point)+floor)
    center=(lv*valid).sum(1,keepdims=True)/count
    lv=(lv-center).clip(-2,2)
    lf=(lf-center).clip(-2,2)
    lv0=(logvol*valid).sum(1,keepdims=True)/count
    sc=W[9]@np.stack((lv,lv0-logvol),axis=1)
    scf=W[9]@np.stack((lf,np.broadcast_to(lv0,lf.shape)),axis=1)
    scale=abs(e)*valid
    logloss=np.log(((scale[:,None,:]*np.exp(-sc)).sum(2)+1e-14)/(scale.sum(1,keepdims=True)+1e-14))
    logloss+=(sc*valid[:,None,:]).sum(2)/count
    evidence=np.minimum(64,count/4)
    weights=np.exp((-evidence*logloss).clip(-20,20))
    weights[:,:2]*=float(seq.min()>=0)
    weights/=4+weights.sum(1,keepdims=True)
    hist_scale=np.einsum('bi,bij->bj',weights,sc)
    fut_scale=np.einsum('bi,bij->bj',weights,scf)
    residual=e*np.exp(-hist_scale)
    # Order-statistic pooling of signed errors and a zero-bias skip.
    z=np.sort(np.where(valid,residual,np.inf),axis=1)
    ix=np.arange(len(z))[:,None]
    pos=(q*count-.5).clip(0,count-1)
    lo=pos.astype(int)
    quant=z[ix,lo]+(z[ix,np.ceil(pos).astype(int)]-z[ix,lo])*(pos-lo)
    mid=quant[:,4:5]
    spread=(quant-mid)*(1+.38/np.sqrt(eff))
    bias=mid*eff/(eff+6)
    # A two-tap output layer interpolates in diffusion time.
    t=np.interp(np.sqrt(horizon),np.sqrt(loc),np.arange(len(loc)))
    i=t.astype(int)
    j=np.minimum(i+1,len(loc)-1)
    def mix(v):
        return v[i]+((t-i)[:,None] if v.ndim==2 else t-i)*(v[j]-v[i])
    width=spread[:,-1]-spread[:,0]
    power=np.log((width[-1]+1e-14)/(width[0]+1e-14))/np.log(max(2,loc[-1]))
    grow=np.minimum(2,np.maximum(1,horizon/loc[-1])**power.clip(0,.5))
    r=np.arange(len(t))
    fs=np.exp((1-(t-i))*fut_scale[i,r]+(t-i)*fut_scale[j,r])
    result=(
        point[i,np.arange(len(t))]*(1-(t-i))+point[j,np.arange(len(t))]*(t-i)
        +fs*(mix(bias.ravel())+mix(spread).T*grow))
    # Discrete mass decoder. Keys are pooled historical forecasts.
    if (seq==0).mean()>.18:
        values=seq[target]
        keys=values-e
        grid=W[10]
        raw=np.zeros((len(loc),9,len(horizon)))
        gate=np.empty(len(loc))
        for l in range(len(loc)):
            keep=valid[l]
            y=values[l,keep]
            x=keys[l,keep]
            ind=np.argsort(x)
            size=min(len(ind),max(48,len(ind)//4))
            nn=(grid[:,None]*(len(x)-size)).astype(int)+np.arange(size)
            knear=x[ind[nn]].mean(1)
            qnear=np.quantile(y[ind[nn]],q,axis=1,method='inverted_cdf')
            flat=np.quantile(y,q,method='inverted_cdf')
            strength=np.clip((np.ptp(knear)/(abs(y).mean()+1e-14)-.1)*2,0,1)
            local=np.array([np.interp(point[l],knear,row) for row in qnear])
            raw[l]=strength*local+(1-strength)*flat[:,None]
            gate[l]=np.clip(2*abs(e[l,keep]).mean()/(abs(y).mean()+1e-14)-.7,0,1)
        rawmix=(raw[i,:,np.arange(len(t))].T*(1-(t-i))
                +raw[j,:,np.arange(len(t))].T*(t-i))
        result+=mix(gate)*(rawmix-result)
    return result


def forward(x,W):
    """x contains scaled observations, validity, missing tail and count step."""
    seq,observed,gap,unit=x
    grid,leads,q,future=W[-4:]
    H=len(future)
    n=len(seq)
    if observed.sum()<5:
        r=np.quantile(seq[observed],q)
        return np.broadcast_to(.5*(r[:,None]+seq[-1]),(9,H)).copy()
    # Denoising gate. A lag agreeing with a spike is evidence of repetition.
    pad=np.pad(seq,1,mode='edge')
    a,b=pad[:-2],pad[2:]
    d=abs(np.diff(seq))
    limit=4*np.quantile(d,.75)+.5*d.mean()
    mid=seq.clip(np.minimum(a,b),np.maximum(a,b))
    mid[-1]=seq[-2]
    u=abs(seq-mid)
    support=np.zeros(len(seq))
    for p in W[0]:
        for k in (p,2*p):
            ok=abs(seq[k:]-seq[:-k])<.35*np.maximum(u[k:],u[:-k])
            support[k:]+=ok
            support[:-k]+=ok
    z=np.where((u>limit)&(support<1),mid,seq)
    if (seq==0).mean()>.18:
        z=seq
    horizon=future+gap
    end=min(horizon[-1],max(1,n//4))
    loc=np.minimum(leads,end)
    loc=np.unique(loc)
    if len(loc)>2 and loc[-1]<1.5*loc[-2]:
        loc=np.delete(loc,-2)
    # Stratified lead and origin channels. One-based origin, zero-based target.
    lh=loc.astype(int)[:,None]
    lo=(lh+1)//2
    h=lo+((np.minimum(end*3//2,lh*3//2)-lo+1)*grid[1]).astype(int)
    start=max(2,n//4,n-max(768,12*H))
    o=n-h-((n-h-start+1)*grid[0]).astype(int)
    target=o+h-1
    valid=observed[target]&observed[o-1]
    idx=np.flatnonzero(observed)
    # Fallback routing when observations are separated by large gaps.
    bad=~valid.any(axis=1)
    if bad.any():
        o[bad]=idx[-2]+1
        target[bad]=idx[-1]
        h[bad]=idx[-1]-idx[-2]
        valid[bad,0]=True
    all_o=np.concatenate((o.ravel(),np.full(H,n)))
    all_h=np.concatenate((h.ravel(),horizon))
    bank,prior=_bank(z,all_o,all_h,W)
    truth=seq[target]
    E=truth[:,None,:]-bank[:,:-H].reshape(-1,*h.shape).transpose(1,0,2)
    result=_readout(seq,o,E,valid,target,(bank[:,-H:],prior),loc,horizon,n,W)
    if seq.min()>=0:
        result=np.maximum(0,result)
        if unit:
            result=np.rint(result/unit)*unit
    if seq.max()<=0:
        result=np.minimum(0,result)
    return result


@np.errstate(all='ignore')
def predict(y,H,m,freq):
    """Forecast deciles from 0.1 through 0.9, shape (9, H)."""
    H=int(H)
    y=np.asarray(y,dtype=float)[-8192:]
    ix=np.flatnonzero(np.isfinite(y))
    if not len(ix):
        return np.zeros((9,H))
    v=y[ix]
    if v.min()==v.max():
        return np.full((9,H),v[-1])
    unit=abs(v).max()
    if len(v)>=5:
        unit=np.partition(abs(v),-2)[-2] or unit
    step=1/unit if (unit>=1 and (v==np.rint(v)).all()) else 0
    a,b=ix[0],ix[-1]+1
    z=np.interp(np.arange(a,b),ix,(v/unit).clip(-8,8))
    W=build(int(m),str(freq),int(H),1<<(len(z).bit_length()-1))
    out=forward((z,np.isfinite(y[a:b]),len(y)-b,step),W)
    return np.sort(np.nan_to_num(out.clip(-10,10)*unit,nan=v[-1]),axis=0)
