import numpy as np

MOTION = True
CLOCK = True
BAND = True
WEEK = True
SOLAR = True
SHADE = True
WIND = True
TIDE = True
HOLD = True
CARRY = True


def gate(x):
    return np.clip(x,0.,1.)


def motion(x, q, m, step, day, six):
    n=len(x)
    # Smooth below .15 sigma/step. Require cycle motion comparable to quarter-cycle.
    strength=gate(2-step/.15)*gate(3*day/(six+1e-9)-2.5)
    if not strength:return
    # Span at most 1/8 of the history. Bound cost by 192 leads and 1536 origins.
    L=min(len(q[4]),n//8,2*m,192)
    h=np.arange(1,L+1)
    t=np.arange(64,n-L+1)
    t=np.r_[t[np.linspace(0,len(t)-1,min(len(t),1536),dtype=int)],n]
    c=np.r_[0,x.cumsum()]
    v=x[t-1]
    a=np.r_[0,0,abs(np.diff(x)).cumsum()]
    # 16 steps for local speed, 1/8 global floor to stabilize flat stretches.
    vol=(a[t]-a[t-16])/16+step/8+1e-9
    X=np.array([(c[t]-2*c[t-j]+c[t-2*j])/j for j in (1,2,4,8,16,32)]).T
    u=X/vol[:,None]
    u=np.arcsinh(u/(np.mean(abs(u),0)+1e-8))
    Y=x[t[:-1,None]+h-1]-v[:-1,None]
    ph=(t[:-1]-n+m//2)%m-m//2
    dist=((u[:-1]-u[-1])**2).mean(1)+np.log(vol[:-1]/vol[-1])**2+(v[:-1]-v[-1])**2
    # 2h kernel for a day, .3 background. Squared decay limits remote matches.
    w=(.3+np.exp(-.5*(ph/(m/12))**2))/(1+dist)**2
    # Up to 96 paths (about ten per tail), never more than a third.
    idx=np.argsort(w)[-min(96,len(Y)//3):]
    speed=abs(Y[idx]).mean(0)
    X=np.column_stack((X,v))
    X=X/(X.std(0)+1e-8)
    # Ridge adds 5% noise and one observation. Reweight bad paths once.
    def fit(j):
        A=X[:j]
        B=Y[:j]
        W=w[:j]
        for _ in range(2):
            G=A.T*W
            coef=np.linalg.solve(G@A+np.eye(A.shape[1])*(W.sum()*.05+W.max()),G@B)
            err=abs(B-A@coef)
            W=w[:j]/np.maximum(1,np.mean(err/(np.average(err,0,weights=W)+1e-8),1))
        return coef
    # Last third for scoring. End training targets before validation starts.
    k=len(Y)*2//3
    E=Y[k:]-X[k:-1]@fit(np.searchsorted(t,t[k]-L+1))
    def mae(y):
        return np.average(abs(y),0,weights=w[k:]**.5)+1e-8
    skill=gate(.5+3*(1-mae(E)/mae(Y[k:])))
    pred=X[-1]@fit(len(Y))
    z=np.quantile(Y[idx],np.arange(1,10)*.1,axis=0)
    target=v[-1]+z+skill*(pred-z[4])
    width=q[8,:L]-q[0,:L]
    # Fade as typical moves grow from .4 to .8 sigma or exceed half the band.
    weight=.75*strength*gate(2-speed/.4)*gate(width/(2*speed+1e-9))*gate(2-h/min(m,n/16,96))
    q[:,:L]+=weight*np.clip(target-q[:,:L],-width/2,width/2)


def clock(x, q, m):
    n=len(x)
    if n<12*m: return
    # One week for the median. Predict one cycle, at most two 24-step blocks.
    L=min(m,48,len(q[4]))
    a=np.array([x[(7-j)*m:n-j*m+L] for j in range(1,8)])
    p=np.median(a,0)
    d=x[7*m:]-p[:-L]
    N=len(d)
    h=np.arange(L)
    j=np.arange(m,N-L+1)
    off=(j-N+m//2)%m-m//2
    w=np.exp(-.5*(off/(m/16))**2)
    j,w=j[w>.02],w[w>.02]
    # About two rows per coefficient. Discard weights under 2% at ~3 std.
    if len(j)<48:return
    t=np.r_[j,N]
    A=[np.ones(len(t))]
    for ar in (d, x[7*m:]):
        c=np.r_[0,ar.cumsum()]
        for k in np.unique([1,2,4,8,m//4,m//2,m]):
            A.append((c[t]-c[t-k])/k)
    X=np.stack(A,axis=1)
    Xa=a[:,t-1]
    Y=d[j[:,None]+h]
    # Two robust updates. Exponent 1.5 between L1 weighting and hard trimming.
    def fit(ix, target):
        xx=np.column_stack([X,Xa.T])
        Z=xx.copy()
        Z[:,1:]-=np.average(xx[ix,1:],axis=0,weights=w[ix])
        Z[:,1:]/=np.std(Z[ix,1:],0)+1e-6
        A=Z[ix]
        B=Y[ix]
        W=w[ix]
        for _ in range(3):
            G=A.T*W
            coef=np.linalg.solve(G@A+np.eye(A.shape[1])*(W.sum()*.05+1),G@B)
            err=B-A@coef
            W=w[ix]/np.maximum(1,np.mean(abs(err)/(np.average(abs(err),0,weights=W)+1e-9),1))**1.5
        return Z[target]@coef
    cut=len(j)*2//3
    err=Y[cut:]-fit(slice(0,np.searchsorted(j,j[cut]-L+1)),slice(cut,-1))
    pred=fit(slice(0,len(j)),-1)
    def mae(a):
        return np.average(abs(a),0,weights=w[cut:])+1e-9
    skill=1-mae(err)/np.minimum(mae(Y[cut:]),mae(Y[cut:]-d[j[cut:]-1,None]))
    width=q[8,:L]-q[0,:L]
    # Normal central 80% width / MAE. Require credible width before shifting.
    ratio=width/(3.2*mae(err))
    size=gate((n/m-12)/12)*.5*gate((ratio-.7)*1.5)*gate(.35+skill*3)*gate(2-2*h/m)
    pred+=p[-L:]
    q[:,:L]+=size*np.clip(pred-q[4,:L],-width/2,width/2)
    q[:,:L]+=size*gate(ratio-1)*.5*(q[4,:L]-q[:,:L])


def band(x, q, m):
    n=min(56,len(x)//m)
    if n<10:return
    a=x[-n*m:].reshape(n,m)
    h=np.arange(len(q[4]))
    r=h%m
    # Pool half an hour each way (at least one bin). Check both halves.
    w=max(1,round(m/48))
    def span(a):
        return np.quantile(np.concatenate([np.roll(a,k,axis=1) for k in range(-w,w+1)]),np.arange(1,10)*.1,axis=0)
    early,late=span(a[:n//2]),span(a[n//2:])
    e=np.maximum(early[8],late[8])-np.minimum(early[0],late[0])
    width=q[8]-q[0]
    ratio=e[r]/(width+1e-9)
    w=gate(2-2*ratio)*gate(2-e[r]/.5)*gate((n-8)/16)
    p=late[:,r]
    q+=.75*w*np.clip(p-q,-width/2,width/2)


def weekly(x, q, m):
    n=min(len(x)//m,84)
    if n<21:return
    h=np.arange(len(q[4]))
    size=gate((h/m-.5)/2)
    if size.max()==0:return
    a=x[-n*m:].reshape(n,m)
    v=a.mean(1)
    tt=np.linspace(-.5,.5,n)
    slope=tt@v/(tt@tt)
    fit=slope*tt[-1]+v.mean()
    # Check that drift is a level shift across the day.
    r=slope/(np.sqrt(12)*v.std()+1e-9)
    b=a-v[:,None]
    phase=np.sqrt(max(0,(b[:n//2].mean(0)*b[n//2:].mean(0)).mean()))
    residual=v-tt*slope
    def distance(k):
        return np.mean(abs(residual[k:]-residual[:-k]))
    sta=distance(7)/(distance(3)+1e-8)
    # Large linear component, daily level and reproducible profile, weak weekday.
    strength=gate((abs(r)-.45)/.25)*gate((v.std()-.45)/.3)*gate((phase-.1)/.3)*gate((sta-.7)/.3)
    if strength<=0:return
    # slope validation rolling week
    cut=np.arange(n//2,n-6)
    l=np.cumsum(v)[cut-1]/cut
    slope0=(np.cumsum(v*np.arange(n))[cut-1]-l*cut*(cut-1)/2)*12/(cut*(cut**2-1))
    target=np.convolve(v,np.ones(7)/7,'valid')[cut]
    base=np.convolve(v,np.ones(7)/7,'valid')[cut-7]
    pred=l+slope0*(cut+7)/2
    align=np.mean(np.sign(slope0)==np.sign(slope))
    error=abs(target-(pred+base)/2).mean()
    skill=1-error/(abs(target-l).mean()+1e-8)
    strength*=gate((align-.5)*2)*gate(.5+2*skill)
    # 20-40% CV across phases makes a common daily shift becomes less plausible.
    amp=np.mean(abs(np.diff(a,axis=0)),axis=0)
    strength*=gate(2-amp.std()/(.2*amp.mean()+1e-8))
    u=q.mean(0)
    pred=fit+slope*np.minimum(7,(h//m+1))/n
    d=np.sign(slope)*np.maximum(0,np.sign(slope)*(pred-u.mean()))
    width=q[8]-q[0]
    q+=.75*strength*size*np.clip(d,-width/3,width/3)


def solar(x, q, m):
    lo=x.min()
    r=x.max()-lo
    x=(x-lo)/r
    if np.mean(x==0)<.25:return
    t=np.arange(-len(x),0)/m
    h=np.arange(q.shape[1])/m
    # Ignore .5% noise, trim 2% stray light. Require a compact active arc.
    on=x>.005
    mid=np.angle(np.exp(2j*np.pi*t)@on)/(2*np.pi)
    dist=abs((t-mid+.5)%1-.5)
    dur=2*np.quantile(dist[on],.98)
    if dur<.1:return
    w=gate((.65-dur)*8)*gate((on.mean()-.1)*8)*gate((on.mean()/dur-.45)*4)
    if w<=0:return
    if CARRY:
        n=min(7,len(x)//m)
        level=x[-n*m:].reshape(n,m).mean(1)
        delta=np.clip(level[-1]/(level.mean()+1e-9)-1,-1,1)
        q+=w*gate((dist[-1]/dur-.25)*4)*gate((n-2)/4)*.3*delta*np.exp(-h)*(q-lo)
    if SHADE and len(x)>=21*m:
        shift=int(round(((mid+.5)%1)*m))
        n=(len(x)+shift-m)//m
        if n<21:return
        u=x[-(n+1)*m+shift:len(x)-m+shift].reshape(n,m)
        length=(u>.005).mean(1)
        flux=u.mean(1)
        t=np.linspace(-.5,.5,n)
        change=t@length/(t@t*length.mean()+1e-8)
        loss=t@flux/(t@t*flux.mean()+1e-8)
        d=gate(-change*4)*gate((.5-length[-7:].mean())*8)
        # Allow brighter days in the upper tail even in a dimming season.
        q+=w*gate(h*4)*np.clip(.25*(loss-2*change),-.2,0)*d*(q-lo)*gate(np.arange(8,-1,-1)[:,None]/4)
    if not SOLAR:return
    b=x[dist<dur*.25]
    if len(b)<4:return
    variation=b.std()/(b.mean()+.05)
    size=gate((variation-.2)/.3)*gate(2-len(x)/m/14)
    # Half-transmission near the peak. Scale ramp sum as sqrt(samples) vs 15 min.
    tv=np.mean(abs(np.diff(x)))*np.sqrt(m*96)/2
    delta=np.clip(.4-b.mean()+.2*(1-tv),-.25,.25)
    q+=w*gate(h*4)*size*delta*(q-lo)


def wind(x, q, m):
    n=len(x)
    if n>=14*m:return
    h=np.arange(1,len(q[4])+1)
    day=abs(x[m:]-x[:-m]).mean()
    short=abs(x[m//4:]-x[:-m//4]).mean()
    # Half-percent trims resist glitches. Model a slow bottom eighth.
    low,high=np.quantile(x,[.005,.995])
    if high-low<1:return
    a=(x-low)/(high-low+1e-8)
    dose=(a<.05).mean()
    step=abs(np.diff(x)).mean()
    w=gate((day-.65)/.4)*gate(2-step/.2)*gate(2*day/(short+1e-9)-1.5)*gate(5*dose)
    if w<=0:return
    # Near-floor speed under 1/3 overall supports a cubic response.
    speed=abs(np.diff(a))
    base=(a[1:]+a[:-1])/2<.12
    if not base.any():return
    w*=gate(2-n/m/7)*gate(2-3*np.mean(speed[base])/(speed.mean()+1e-8))
    d=np.clip((.25-a.mean())/(a.mean()+.25),-.5,.5)
    q+=w*gate(h/m)*d*(q-low)


def tide(x, q, m):
    n=len(x)
    if n<21*m:return
    # energy at astronomical frequencies distinct from daily cycle
    t=np.arange(-n,0)*24/m
    a=x[-(n//m)*m:].reshape(-1,m)
    d=a-a.mean(0)
    p=np.mean(np.exp(1j*np.outer([28.9841042,13.9430356],t[-d.size:]*np.pi/180))*d.ravel(),1)
    if np.max(abs(p))<.15:return
    h=np.arange(q.shape[1])
    # Degrees/hour as in m_tide. Relative scales penalize weak constituents.
    freq=np.array([28.9841042,30.,28.4397295,30.0821373,15.0410686,13.9430356,14.9589314,13.3986609,29.5284789,28.5125831,27.9682084,15.5854433,14.4966939,16.1391017,57.9682084,58.9841042,57.4238337,86.9523127,44.0251729])
    strength=np.array([1.,.46,.19,.13,.58,.41,.19,.08,.05,.04,.03,.03,.03,.03,.07,.05,.04,.03,.03])
    ang=np.outer(np.r_[t,h*24/m],np.deg2rad(freq))
    X=np.column_stack((np.ones(n+len(h)),strength*np.cos(ang),strength*np.sin(ang)))
    A=X[:n]
    # Near-difference to attenuate slow drift, light ridge for close frequencies.
    B=A[1:]-.95*A[:-1]
    b=x[1:]-.95*x[:-1]
    co=np.linalg.solve(B.T@B+np.eye(A.shape[1])*n*.00001,B.T@b)
    y=X@co
    resid=x-y[:n]
    if resid.std()>.65:return
    # keep the slow part of q
    offset=q[4]-y[n:]
    k=min(m,len(offset))
    mean=np.convolve(np.pad(offset,(k//2,k-1-k//2),'reflect'),np.ones(k)/k,'valid')
    q+=.8*gate(h/(m/4))*(mean-offset)


def hold(x, q, m):
    n=len(x)
    dx=np.diff(x)
    r=(dx==0).mean()
    repeat=gate((r-.25)*4)
    if repeat<=0:return
    L=min(q.shape[1],m//2,96)
    t=np.arange(n)
    age=t-np.maximum.accumulate(t*(np.r_[1,dx]!=0))
    j=np.arange(n-L)
    # Age ratio 2 gets quarter weight. 32 weighted votes, 1/8 CDF margin.
    dist=abs(np.log((age[j]+1)/(age[-1]+1)))+abs(x[j]-x[-1])
    w=np.exp(-2*dist-6*np.sin(np.pi*(j+1-n)/m)**2)
    y=x[j[:,None]+np.arange(1,L+1)]-x[j,None]
    lo=np.average(y<0,axis=0,weights=w)
    hi=np.average(y<=0,axis=0,weights=w)
    p=np.arange(1,10)[:,None]/10
    conf=gate(np.minimum(p-lo,hi-p)*8)*gate(w.sum()/32)
    q[:,:L]=np.sort(q[:,:L]+repeat*conf*(x[-1]-q[:,:L]),axis=0)


def adjust(y, q, H, m, freq):
    try:
        return _adjust(y,q,H,m,freq)
    except np.linalg.LinAlgError:
        return q


def _adjust(y, q, H, m, freq):
    y=np.asarray(y,float)
    good=np.isfinite(y)
    q=np.asarray(q,float)
    if not np.isfinite(q).all():
        q=np.sort(np.where(np.isfinite(q),q,y[good][-1] if good.any() else 0.),axis=0)
    # Four 64-step feature blocks, two cycles, at most about 1/3 missing.
    if H<1 or m<24 or len(y)<max(256,2*m) or good.mean()<.65 or not good[-1]:
        return q
    spec=str(freq).upper().split('-')[0]
    unit=spec.lstrip('0123456789')
    seconds={'H':3600,'T':60,'MIN':60,'S':1}.get(unit)
    if not seconds:
        return q
    daily=m*seconds*int(spec[:len(spec)-len(unit)] or 1)==86400
    with np.errstate(all='ignore'):
        raw=np.interp(np.arange(len(y)),np.where(good)[0],y[good])
        a=raw.mean()
        s=raw.std()
        if not np.isfinite(s) or s<=0:
            return q
        x=(raw-a)/s
        orig=(q-a)/s
        z=orig.copy()
        day=abs(x[m:]-x[:-m]).mean()
        step=abs(np.diff(x)).mean()
        six=abs(x[m//4:]-x[:-m//4]).mean()
        if step<1e-9:
            return q
        if MOTION and np.mean(x==x.min())<.2:
            motion(x,z,m,step,day,six)
        if CLOCK and day<np.mean(abs(x)) and step>.1 and day>step:
            clock(x,z,m)
        if daily and WEEK: weekly(x,z,m)
        if daily and good.all():
            if SOLAR or SHADE or CARRY: solar(x,z,m)
            if WIND: wind(x,z,m)
        if daily and TIDE: tide(x,z,m)
        if BAND:
            band(x,z,m)
        if HOLD and good.all(): hold(x,z,m)
        i=(z!=orig).any(0)
        if not i.any():
            return q
        p=q.copy()
        p[:,i]=z[:,i]*s+a
        # Ten hits distinguish repeated limits from isolated extremes.
        if np.sum(raw==raw.min())>=10:
            p[:,i]=np.maximum(raw.min(),p[:,i])
        elif raw.min()>=0:
            p[:,i]=np.maximum(0,p[:,i])
        if np.sum(raw==raw.max())>=10:
            p[:,i]=np.minimum(raw.max(),p[:,i])
        p[:,i]=np.sort(p[:,i],axis=0)
        return p if np.all(np.isfinite(p)) else q
