"""Univariate direct forecasts. Rows correspond to probabilities 0.1 to 0.9."""
import numpy as np

Q = np.arange(1,10)/10

def quantiles(a,q=Q):
    return np.sort(a)[np.rint((len(a)-1)*q).astype(int)]

def small(x,H,p):
    """Shrink seasonal effects, smooth the level and damp the estimated drift."""
    n=len(x)
    h=np.arange(1,H+1)
    if n<5: return np.repeat(quantiles(x)[:,None],H,axis=1)
    season=np.zeros(p)

    if p>1 and n>=2*p:
        a=x[n%p:].reshape(-1,p)
        # Subtract a centred moving level.
        k=p//2
        b=np.pad(a.ravel(),k,mode='edge')
        b=np.convolve(b,np.ones(p)/p,'valid')
        if p%2==0: b=(b[1:]+b[:-1])/2
        e=a-b.reshape(a.shape)
        w=np.exp(np.arange(1-len(a),1)/6)
        season=w@e/w.sum()
        noise=np.average(np.mean(abs(e-season),axis=1),weights=w)
        strength=np.clip(1.2-1.3*noise/(np.mean(abs(season))*len(a)**.5+1e-12),0,1)
        season*=strength
    z=x-season[np.arange(-n,0)%p]
    d=np.diff(z)
    s=np.mean(abs(d))+1e-12
    r=min(n//2,max(2,min(H,12)))
    v=np.mean(abs(z[r:]-z[:-r]))/s
    smooth=np.clip((v-1)/(r**.5-1),0,1)
    # Infer how quickly to update the level from differences.
    rough=np.mean(abs(np.diff(d)))/s
    alpha=np.clip(2.2-rough,.12,1)*(.5+.5*smooth)
    w=(1-alpha)**np.arange(min(n,32))
    level=z[::-1][:len(w)]@w/w.sum()
    def slope(width):
        u=z[-width:]
        j=max(1,len(u)//3)
        return (u[-j:].mean()-u[:j].mean())/(len(u)-j)
    drift=(z[-1]-z[0])/(n-1)
    tr=(.5*drift+.25*slope(n)+.25*slope(2*r))*smooth
    strong=np.clip(2*abs(drift)/s-1,0,1)
    inc=tr*(h+1/alpha-1)/(1+(.95-.9*strong)*h/min(H,n//2))
    mid=level+inc+season[(h-1)%p]
    q=[]
    vol=(np.mean(abs(d[-r:]))+s)/(2*s)
    for j in range(1,min(H,n//2,24)+1):
        e=z[j:]-z[:-j]-tr*j
        q.append(quantiles(e))
    q=np.array(q).T
    normal=np.array([-1.28,-.84,-.52,-.25,0,.25,.52,.84,1.28])
    spread=np.maximum(np.mean(abs(q),axis=0)*1.7,s*np.arange(1,q.shape[1]+1)**(.5*smooth)*(1-strong))
    width=.6*(q-q[4])+.4*normal[:,None]*spread
    t=np.minimum(h,q.shape[1])
    return mid+width[:,t-1]*(.8+.28*smooth)*np.clip(vol,.75,1.5)*(h/t)**.5

def features(x,H,p,f,t,h):
    n=len(x)
    weekly=p>=24 and f not in ("10S","D","W")
    periods=[p] if p>1 else []
    if weekly: periods.append(p*7)
    if f=='D': periods.append(365)
    if f=='W': periods.append(52)
    periods=[u for u in periods if n>=u*1.6]
    # Skip weekly profiles if the weekly repeats are much less stable.
    if weekly and 7*p in periods:
        day=np.mean(abs(x[p:]-x[:-p]))
        week=np.mean(abs(x[7*p:]-x[:-7*p]))
        if week>1.4*day or day<1e-10:
            periods.remove(7*p)
            weekly=False
    j=t+h
    cs=np.r_[0.,x.cumsum()]
    def avg(i,u):
        a=i+1
        b=np.maximum(0,a-u)
        return (cs[a]-cs[b])/(a-b)
    u=min(max(12,p),n//3)
    last=x[t]
    slow=avg(t,u*4)
    fast=avg(t,4)
    level=avg(t,u)
    F=[last,fast,level,slow,avg(t,u*16)]
    # Slope from adjacent windows of equal length.
    win=min(max(u,H),n//4)
    F.append(last+2*h*(avg(t,win)-avg(t,2*win))/win)

    F.append(last+(last-fast)*h/(h+2))
    local=avg(t,16)
    F.extend([local,last+(fast-local)*h/(h+8)])
    F.append(slow+(last-slow)*u/(u+h))
    # b is the last known observation having the target phase.
    for a in periods:
        b=j-((h+a-1)//a)*a
        ok=b>=0
        b=np.maximum(0,b)
        z=x[b]
        F.append(np.where(ok,z,level))
        c=np.zeros(((n+a-1)//a+1)*a)
        c[a:a+n]=x
        c=c.reshape(-1,a).cumsum(axis=0).ravel()
        def phase(i,w=5):
            return (c[i+a]-c[np.maximum(i+a-w*a,0)])/np.minimum(i//a+1,w)
        short=phase(b)
        long=phase(b,24)
        base=np.maximum(t-a,0)
        past=phase(base)
        F.extend([np.where(ok,v,level) for v in (short,long)])
        # Carry recent deviations from the seasonal profile forward.
        F.append(np.where(ok,short+last-past,last))

        if a==p:
            F.append(np.where(ok,short+level-avg(t,5*a),level))
        if a>=24 and (a==p or not weekly):
            r=max(1,min(6,a//72))

            # Smoothed seasonal profile and current deviation
            wide=avg(np.arange(n),2*r+1)
            c[a:a+n]=wide
            c=c.reshape(-1,a).cumsum(axis=0).ravel()
            profile=phase(np.minimum(t,b+r))
            F.append(np.where(ok,profile,level))
            offset=wide[t]-phase(base)
            F.append(np.where(ok,profile+offset*u/(u+4*h),last))

    if weekly and n>=14*p:
        # Infer the two adjacent days that differ most from the other five.
        # Search all alignments using a rolling contrast of the weekly profile.
        w=7*p
        week=x[n%w:].reshape(-1,w).mean(axis=0)
        diff=(week+np.roll(week,-p)).reshape(7,p)
        diff=(diff-diff.mean(axis=0)).ravel()
        sq=np.r_[0.,np.tile(diff**2,2).cumsum()]
        off=(np.argmax(sq[p:w+p]-sq[:w])+n)%w
        def pool(v):
            a=np.zeros(((n+p-1)//p+1)*p)
            a[p:p+n]=v
            a=a.reshape(-1,p).cumsum(axis=0).ravel()
            return a[b+p]-a[np.maximum(0,b-27*p)]
        b=np.maximum(0,j-((h+p-1)//p)*p)
        week_end=(np.arange(n)-off)%w<2*p
        match=(j-off)%w<2*p
        den=pool(week_end)
        num=pool(week_end*x)
        num=np.where(match,num,pool(x)-num)
        den=np.where(match,den,np.minimum(28,b//p+1)-den)
        F.append(np.where(den>0,num/np.maximum(1,den),level))
    return np.array(F).T


def large(x,H,p,f,valid):
    """Fit robust combinations for near and distant horizons separately."""
    n=len(x)
    # Sample historical origins and leads within each horizon band
    rng=np.random.default_rng(42)
    edges=[0,max(1,H//5),H] if H>1 else [0,H]
    indices=[]
    start=min(n//2,max(min(p*3,200),n//7))
    size=min(448,n*3)
    origins=(np.arange(size)+.5)/size
    for lo,hi in zip(edges,edges[1:]):
        h=rng.integers(lo+1,hi+1,size)
        if H>n//3:
            h=1+(h-1)*(n//3)//H
        j=(start+h+(n-start-h)*origins).astype(int)
        mask=valid[j]&valid[j-h]
        if mask.sum()>32:
            j,h=j[mask],h[mask]
        indices.append((j-h,h))
    h0=np.arange(1,H+1)
    t,h=np.concatenate(indices+[(np.full(H,n-1),h0)],axis=1)
    X=features(x,H,p,f,t,h)
    # Compare recent movement with typical movement at the training origins
    diff=np.r_[0.,np.abs(np.diff(x)).cumsum()]
    win=min(n//4,max(16,H//2))
    vol=(diff[t]-diff[np.maximum(0,t-win)])/win
    out=[]
    start=0
    for (lo,hi),(ti,hh) in zip(zip(edges,edges[1:]),indices):
        l=len(ti)
        a=X[start:start+l]
        b=X[-H:][lo:hi]
        y=x[ti+hh]
        vs=vol[start:start+l]
        start+=l
        w=np.exp((ti+hh-n)*2/n)
        err=np.abs(a-y[:,None])
        loss=w@err/w.sum()+1e-10
        # Shrink regression toward a mixture of low-MAE candidates.
        pm=(loss.min()/loss)**7
        pm/=pm.sum()
        prior=a@pm
        scale=loss.min()
        D=np.column_stack([a-prior[:,None],np.full(l,scale)])
        target=y-prior
        resid=target
        penalty=min(.5,.03+1.5*hi/n)
        reg=penalty*l*(np.mean(D**2,axis=0)+scale**2)
        # Iteratively reweighted ridge fit approximates absolute loss.
        for _ in range(3):
            v=w/(.1+abs(resid)/scale)
            A=D.T*v
            beta=np.linalg.solve(A@D+np.diag(reg),A@target)
            resid=target-D@beta
        pred=b@(beta[:-1]+(1-beta[:-1].sum())*pm)+scale*beta[-1]
        fitted=y-resid
        quant=quantiles(resid)

        # Conditional empirical errors
        order=np.argsort(fitted)
        sorted_fit=fitted[order]
        splits=np.searchsorted(sorted_fit,sorted_fit[[l//5,l//2,4*l//5]],side="right")
        qs=[]
        centers=[]
        left=0
        for right in (*splits,l):
            take=order[left:right]
            left=right
            if len(take)<min(20,l//6): continue
            wt=len(take)/(len(take)+64)
            centers.append(fitted[take].mean())
            qs.append(wt*quantiles(resid[take])+(1-wt)*quant)
        centers=np.array(centers)
        qs=np.array(qs)
        if len(centers)==1:
            q=np.repeat(qs.T,len(pred),axis=1)
        else:
            k=np.searchsorted(centers,pred).clip(1,len(centers)-1)
            mix=np.clip((pred-centers[k-1])/(centers[k]-centers[k-1]+1e-12),0,1)
            q=(qs[k-1]*(1-mix[:,None])+qs[k]*mix[:,None]).T
        rel=(vol[-1]+1e-10)/(vs.mean()+1e-10)
        q*=np.clip(rel**.25,.5,1.5)
        dist=h0[lo:hi]/hh.mean()
        # When errors accumulate with time, interpolate the scales within a band
        early=hh<=hh.mean()
        if not early.all():
            ratio=(np.mean(abs(resid[~early]))+1e-10)/(np.mean(abs(resid[early]))+1e-10)
            q*=np.minimum(dist,4)**np.clip((ratio-1)*.7,0,.5)
        out.append(pred+q)
    return np.hstack(out)

@np.errstate(under="ignore")
def predict(y,H,m,freq):
    """Return a finite (9,H) array in the original units of y."""
    y=np.asarray(y,dtype=float)[-8192:]
    valid=np.isfinite(y)
    obs=y[valid]
    n=len(obs)
    if n==0: return np.zeros((9,H))
    low,high=obs.min(),obs.max()
    if low==high: return np.full((9,H),low)
    p=7 if freq=='D' else min(8192,max(1,int(m)))
    # Consecutive observations at the new level distinguish a step from a spike.
    if n>=4 and np.all(obs[-3:]==obs[-1]) and np.count_nonzero(obs[1:]!=obs[:-1])==1:
        return np.full((9,H),obs[-1])
    # Preserve rare, exactly repeating pulses before trimming outliers.
    if (p>1 and n==len(y) and n>=3*p and np.any(obs[-p:]!=obs[-1])
            and np.array_equal(obs[-2*p:],obs[-3*p:-p])):
        return np.tile(np.resize(obs[-p:],H),(9,1))
    vals=np.sort(obs)
    k=max(int(.02*n),int(n>=3))
    a,b=vals[k],vals[-1-k]
    if a==b and (np.count_nonzero(obs!=a)==1 or np.all(obs[-4:]==a)):
        return np.full((9,H),a)
    # First trim isolated extremes in original units, then scale to [-1,1].
    mag=max(abs(low),abs(high))
    typical=max(abs(a),abs(b))
    if typical>0 and typical<mag/16:
        mag=16*typical
        v=np.clip(obs,-mag,mag)/mag
    else:
        v=obs/mag
    a,b=a/mag,b/mag
    span=b-a
    if span>0:
        extreme=(v<a-8*span)|(v>b+8*span)
        if extreme.any():
            v[extreme]=np.interp(np.flatnonzero(extreme),np.flatnonzero(~extreme),v[~extreme])
        v=np.clip(v,a-3*span,b+3*span)
    lower,upper,last=v.min(),v.max(),v[-1]
    if lower==upper: return np.full((9,H),lower*mag)
    # Log scale for positive series with a long upper tail.
    transform=freq not in ('A','Q') and low>=0 and b>2*(vals[n//2]/mag)
    if transform:
        shift=max(.15*b,np.mean(v))
        v=np.log1p(v/shift)
    origin=(v.min()+v.max())*.5
    scale=(v.max()-v.min())*.5
    if scale==0: return np.full((9,H),vals[n//2])
    x=(v-origin)/scale
    if n!=len(y): x=np.interp(np.arange(len(y)),np.flatnonzero(valid),x)
    if len(x)<80 or freq in ('A','Q','M'):
        q=small(x,H,min(p,len(x)))
    else:
        q=large(x,H,p,freq,valid)
    q=q*scale+origin
    margin=.5*(upper-lower)
    if transform: q=np.expm1(np.clip(q,0,np.log1p((upper+margin)/shift)))*shift
    q=np.clip(q,lower-margin,upper+margin)
    if mag<1e10 and np.all(obs==np.rint(obs)):
        q=.15*q+.85*np.rint(q*mag)/mag
    run=max(16,p,H)
    if n>2*run and np.all(obs[-run:]==obs[-1]) and np.mean(obs==obs[-1])<.25:
        q=.25*q+.75*last
    if low>=0: q=np.maximum(q,0)
    if high<=0: q=np.minimum(q,0)
    if mag>np.finfo(float).max/2:
        limit=np.nextafter(np.finfo(float).max/mag,0.)
        q=np.clip(q,-limit,limit)
    return q*mag
