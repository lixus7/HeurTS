"""Single-series decile forecasts with horizon-specific rolling validation."""
import numpy as np
from functools import lru_cache
from scipy.ndimage import uniform_filter1d

A=np.arange
med=np.median
E=1e-30
Q=A(1,10)/10

def waves(x,steps,p):
    n=len(x)
    if n<96:return
    s=abs(np.fft.rfft(x-x.mean()))**2
    if np.partition(s,-20)[-20:].sum()<.8*s.sum():return
    # Regress on cos/sin, then linearize the fit in frequency as well.
    def design(f,l):
        z=np.empty((len(f),l),complex)
        z[:]=np.exp(1j*f[:,None])
        z[:,0]=1
        z.cumprod(1,out=z)
        return np.vstack((np.ones(l),z.real,z.imag))
    def solve(D,y):
        G=D@D.T
        G.flat[::len(G)+1]+=1e-7
        return np.linalg.solve(G,D@y)
    def tune(y,f):
        l=len(y)
        time=A(l)/l-.5
        k=len(f)
        for j in range(3):
            X=design(f,l)
            b=solve(X,y)
            r=y-b@X
            if j<2:
                J=(X[1:k+1]*b[k+1:,None]-X[k+1:]*b[1:k+1,None])*time
                f=f+solve(np.vstack((X,J)),r)[-k:].clip(-2,2)/l
        return f,b,r
    l=int(.7*n)
    y=x[:l]
    r=y-y.mean()
    loss=r@r
    f=np.empty(0)
    taper=np.hanning(l)
    for _ in range(5):
        a=abs(np.fft.rfft(r*taper,4096))
        peaks=np.flatnonzero((a[1:-1]>a[:-2])&(a[1:-1]>=a[2:]))+1
        if not len(peaks):break
        u=peaks[a[peaks].argsort()[-2:]]
        F,b,r=tune(y,np.concatenate((f,u*(2*np.pi/4096))))
        if r@r>=loss*np.exp(-3*len(u)*np.log(l)/l):break
        loss=r@r
        f,best=F,b
    if not len(f):return
    pred=best@design(f,n)
    def err(v):return abs(x[l:]-v).mean()
    base=err(med(x[:l]))
    for k in (1,4):
        if p*k<=l:base=min(base,err(np.resize(x[l-p*k:l].reshape(k,p).mean(0),n-l)))
    e=err(pred[l:n])
    if e<.6*base:
        f,b,r=tune(x,f)
        z=f[:,None]*(steps+n-1)
        w=np.concatenate((x-r,b[0]+b[1:len(f)+1]@np.cos(z)+b[len(f)+1:]@np.sin(z)))
        return w,np.clip(e/(abs(r).mean()+E),1,2.5)

# Forecast each cycle from strictly earlier cycles.
def shapes(x,p,q,o,t):
    n=len(x)
    # Keep exp(-age/3) representable even for very short seasons.
    c=min(2000,n//p)
    d=n-c*p
    a=x[d:].reshape(c,p)
    i=A(c)
    g=i%q
    b=a.mean(1)
    cs=np.r_[0,b.cumsum()]
    lo=(i+1-q).clip(0)
    y=a-((cs[1:]-cs[lo])/(i+1-lo))[:,None]
    S=np.ones((q,q))
    if q>1:
        G=(A(q)[:,None]==g)
        count=G.sum(1)
        U=G@y/count[:,None]
        v=.5*med(((y[q:]-y[:-q])**2).mean(1))+E
        B=((U[:,None]-U)**2).mean(2)/v-1/count-1/count[:,None]
        S=1/(1+16*B.clip(0))
    w=np.exp((i-c)/max(12*q,c/3))[:,None]
    block=(o-d)//p
    day,phase=divmod(t-d,p)
    # Exponential sums, cached for each day type.
    tau=np.array([3.,12.,5.*q])
    P=2*(p//12)+1
    if q>1:
        # Accumulate weeks separately, then pool q days at each origin.
        weeks=(c+q-1)//q
        V=np.exp((A(weeks)-weeks+1)*q/tau[:,None])
        F=np.zeros((3,(weeks+1)*q,p+1))
        F[:,q:q+c,:p]=y
        F[:,q:q+c,p]=1
        Z=F[:,q:].reshape(3,weeks,-1)
        Z*=V[:,:,None]
        Z.cumsum(1,out=Z)
        Z/=V[:,:,None]
        j=A(q)
        W=np.stack((S,S,np.eye(q)))[:,:,(j[:,None]+j)%q]*np.exp(j/tau[:,None])[:,None,None]
        win=np.lib.stride_tricks.sliding_window_view(F,q,axis=1)
        Y=np.einsum('bipk,bik->bip',win[:,:c],W[:,g,g])
        Y=Y[:,:,:p]/Y[:,:,p:].clip(E)
    else:
        W=np.exp((i-c+1)/tau[:,None])
        F=np.zeros((3,c+1,p))
        np.cumsum(W[:,:,None]*y,axis=1,out=F[:,1:])
        F[:,1:]/=W.cumsum(1)[:,:,None].clip(1e-305)
        Y=F[:,:c]
    # Y predicts each completed cycle. Estimate separate gains for
    # its smooth and detail components, then reuse them at all origins.
    if P==1:
        R=(Y*w).reshape(3,-1)
        u=((R@y.ravel())/(np.einsum('ij,ij->i',R,Y.reshape(3,-1))+E)).clip(0,1)
        past=u@Y.reshape(3,-1)/3
    else:
        L=uniform_filter1d(Y,P,axis=2,mode='wrap')
        D=np.stack((L,Y-L),axis=1).reshape(3,2,-1)
        R=D*np.repeat(w,p)
        Z=R@D.transpose(0,2,1)
        u,v=np.linalg.solve(Z+np.eye(2)*(Z[:,0,0]+Z[:,1,1]+E)[:,None,None]*1e-7,
            R@y.reshape(-1,1))[:,:,0].clip(0,1).T
        past=(u@D[:,0]+v@D[:,1])/3
    block=block.clip(0)
    if P>1:
        a=F[:,:,:p]
        a[:]=v[:,None,None]*a+(u-v)[:,None,None]*uniform_filter1d(a,P,axis=2,mode='wrap')
    if q>1:
        flat=F.reshape(3,-1)
        idx=(block[:,None]+j)*(p+1)
        weights=W[:,day%q,block%q]
        def pool(idx):
            return np.einsum('bij,bij->bi',weights,np.take(flat,idx,axis=1))
        out=pool(idx+phase[:,None])/pool(idx+p).clip(E)
    else:out=F[:,block,phase]
    if P==1:out*=u[:,None]
    return x-np.r_[np.zeros(d),past],out

def quant(x,w):
    """Inverse weighted CDF per row, using disjoint CDF ranges."""
    ix=x.argsort(axis=1)
    c=np.take_along_axis(w,ix,axis=1).cumsum(1)
    z=A(len(x))[:,None]*2
    j=np.searchsorted((c/np.maximum(E,c[:,-1:])+z).ravel(),z+Q)
    return x[A(len(x))[:,None],ix.ravel()[j.clip(max=x.size-1)]]

def periods(n,m,f):
    f=f.upper().replace('MIN','T')
    k=max(1,int(f[:-1])) if f[:-1].isdigit() else 1
    day={'S':86400,'T':1440,'H':24,'D':1}.get(f[-1:],0)//k
    r={'W':52,'M':12,'Q':4}.get(f[-1:],1)
    p=day if day>1 else 7 if day else m if m>1 else r
    if p*2>n:p=m if m*2<=n else 1
    q=7 if p==day and p>1 else m//p if m%p==0 else 1
    if not 2<=q<=7 or n<2*q*p:q=1
    return p,q,day

def geometry(n,H,gap=0,valid=None):
    if valid is None:valid=A(n)
    steps=A(1,H+1)+gap
    # One row per horizon band, followed by the actual forecast.
    L=min(H+gap,max(1,n//3))
    starts=3**A(1+int(np.log(L)/np.log(3)+1e-8))
    B=len(starts)
    N=104
    j=A(N)
    h0=starts[:,None]+(np.minimum(starts*3,L+1)-starts)[:,None]*((j*61)%N)//N
    low=valid.searchsorted(np.minimum(n-1,n//4+h0)).clip(1)
    t0=valid[low+(len(valid)-low)*j//N]
    wt=np.exp(3*(t0/n-1))
    wt/=wt.sum(1,keepdims=True)
    if len(valid)<n:
        prev=valid[(valid.searchsorted(t0-h0,side="right")-1).clip(0)]
        h0=t0-prev
    # Each case sees x[:o] and predicts x[t], h = t - o + 1.
    h=np.r_[h0.ravel(),steps]
    t=np.r_[t0.ravel(),n+steps-1]
    o=t-h+1
    anchors=np.sqrt(starts*np.minimum(3*starts-1,L))
    ix=np.interp(np.log(steps),np.log(anchors),A(B))
    r=ix.astype(int)
    right=np.minimum(r+1,B-1)
    frac=(ix-r)[:,None]
    def interp(a):
        left=a[r]
        return left+(a[right]-left)*frac
    # A run of overlapping h-step errors carries much less information
    # than the same number of independent forecast errors.
    ne=np.minimum(N,np.minimum(len(valid)/2,n/(2*h0.mean(1))))
    ks=np.array([1,2,4,8,16,48,144,432,1296,3888])
    ks=ks[ks<=n//2,None]
    decay=ks/(ks+h)
    prior=decay**.6
    slow=decay/prior
    hold=(ks+np.minimum(h,L))/(ks+h)
    def lookup(k):return (o-k).clip(0),1/np.minimum(k,o)
    idx,recip=lookup(ks)
    fixed=lookup(np.array([[4],[16]]))
    return (L,t0,wt,h,t,o,anchors,interp,ne,ks,decay,prior,slow,hold,
            lookup,idx,recip,fixed)

# Cache only geometry shared by series of the same length, never their values.
regular=lru_cache(maxsize=4)(geometry)

@np.errstate(all='ignore')
def predict(y,H,m,freq):
    """Return deciles as rows. The first column follows the supplied history."""
    valid=np.flatnonzero(np.isfinite(y))
    if not len(valid):return np.zeros((9,H))
    val=y if len(valid)==len(y) else y[valid]
    lo,hi=val.min(),val.max()
    if lo==hi:return np.full((9,H),lo)
    gap=len(y)-1-valid[-1]
    valid=valid-valid[0]
    steps=A(1,H+1)+gap
    scale=max(-lo,hi)
    x=val/scale
    if valid[-1]+1!=len(valid):x=np.interp(A(valid[-1]+1),valid,x)
    n=len(x)
    p,q,day=periods(n,max(1,int(m)),freq)
    wave=waves(x[-1500:],steps,p)
    inflate=1
    if wave is not None:
        w,inflate=wave
        x=x[-1500:]-w[:-H]
        valid=valid[valid>=n-len(x)]-(n-len(x))
        if len(valid)<2:return np.full((9,H),val[-1])
        n=len(x)
        p,q,day=periods(n,max(1,int(m)),freq)
    pos=x.min()>=0
    scale2=max(med(x[x>0])/2,E) if pos else 0

    plan=regular(n,H) if len(valid)==n and not gap else geometry(n,H,gap,valid)
    (L,t0,wt,h,t,o,anchors,interp,ne,ks,decay,prior,slow,hold,
     lookup,idx,recip,fixed)=plan
    B,N=t0.shape
    obs=x[t0]
    def sums(x):return np.concatenate(([0.],x.cumsum()))
    def means(cs,table):
        i,v=table
        return (cs[o]-cs[i])*v
    cut=ks[:,0].searchsorted(p if p>1 else 12)
    short=idx[:cut],recip[:cut]
    long=idx[cut:],recip[cut:]
    K=np.array([min(4,max(2,n//4)),max(p,12)])[:,None]
    levels_at=lookup(np.vstack((K,2*K,[[16],[max(32,p*q)],[p*q]])))
    trend=1+2*h/(K+h)
    def models(a):
        if p>1:
            z,F=shapes(a,p,q,o,t)
            s=F.mean(0)
        else:
            z=a
            s=0
        mid=med(z)
        sd=1.48*med(abs(z-mid))
        c=z.clip(mid-sd,mid+sd)
        z,c=sums(z),sums(c)
        mu=np.vstack((means(z,short),means(c,long)))
        base=c[o]/o+s
        # Adjacent differences telescope to the last deseasonalized value.
        D=mu-np.vstack((mu[1:],base-s))
        out=[base,base+(D*decay).sum(0),base+(D*slow).sum(0),
             base+(D*hold).sum(0)]
        # Robust local ridge toward fractional decay
        X=D[:,:-H].T.reshape(B,N,-1)
        ref=base+(D*prior).sum(0)
        err=a[t0]-ref[:-H].reshape(B,N)
        e=err
        for _ in range(2):
            u=wt/(abs(e)+.2*(wt*abs(e)).sum(1,keepdims=True)+E)
            V=X.transpose(0,2,1)*u[:,None]
            G=V@X
            pen=G.diagonal(axis1=1,axis2=2)+((u*err**2).sum(1)+E)[:,None]
            b=np.linalg.solve(G+np.eye(len(ks))*pen[:,None]*(6/ne[:,None,None]),V@err[:,:,None])[:,:,0].clip(-1,1)
            e=err-(X@b[:,:,None])[:,:,0]
        out.append(ref+np.concatenate(((err-e).ravel(),(D[:,-H:].T*interp(b)).sum(1))))
        levels=means(z,levels_at)
        if p>1:
            out.extend(s+levels[[0,4,5]])
            out.extend(F+levels[6])
        if day==1 and n>=728:
            # Compare to a weekday-aligned year with daily noise averaged out.
            end=o-(o-t-4)%364
            out.append(s+np.where(end>=7,(z[end.clip(0)]-z[(end-7).clip(0)])/7,levels[0]))
        out.extend(s+levels[:2]+(levels[:2]-levels[2:4])*trend)
        return np.array(out)

    cs=sums(x)
    cand=[x[o-1],cs[o]/o,*means(cs,fixed)]
    for k in sorted({p,p*q,int(m),364 if day==1 else 7*day}):
        if 1<k<n:
            a=o-1-(o-1-t)%k
            cand.append(x[np.where(a>=0,a,o-1)])
            if k==p:
                prev=a-A(4)[:,None]*p
                cand.append(np.where(prev>=0,x[prev.clip(0)],cand[-1]).mean(0))
    cand.extend(models(x))
    if pos:
        def inv(a):return scale2*np.sinh(a.clip(0,np.arcsinh(2/scale2)))
        cand.extend(inv(models(np.arcsinh(x/scale2))))
    C=np.array(cand)
    C.clip(0 if pos else -2,2,out=C)
    train=C[:,:-H].reshape(-1,B,N)
    errors=abs(train-obs)
    # Remove the error common to all candidates on isolated shocks.
    floor=errors.min(0)
    errors-=(floor-4*med(floor,axis=1)[:,None]).clip(0)
    loss=np.einsum("cbn,bn->bc",errors,wt)
    strength=np.minimum(18,3+2*np.sqrt(ne))
    weights=((loss+E)/(loss.min(1,keepdims=True)+E)+.1)**(-strength[:,None])
    weights/=weights.sum(1,keepdims=True)
    center=np.einsum("bc,cbn->bn",weights,train)
    future=np.einsum("hc,ch->h",interp(weights),C[:,-H:])
    spread=inflate*(1+.4/np.sqrt(ne))[:,None]
    def intervals(a,b,f):
        d=quant(a-b,wt)
        bias=d[:,4:5]
        d=(d-bias)*spread+bias*(ne/(ne+5))[:,None]
        adj=interp(d)
        if B>1 and steps[-1]>L:
            width=d[:,-1]-d[:,0]
            power=np.clip(np.log((width[-1]+E)/(width[0]+E))/np.log(anchors[-1]/anchors[0]),0,.5)
            adj+=(adj-adj[:,4:5])*((steps/L).clip(1,4)**power-1)[:,None]
        return b[:,:,None]+d[:,None],f[:,None]+adj
    test,ans=intervals(obs,center,future)
    if pos:
        u,v=intervals(*[np.arcsinh(a/scale2) for a in (obs,center,future)])
        test=(test.clip(0)+inv(u))/2
        ans=(ans.clip(0)+inv(v))/2
    # A second distribution, from realized levels at the target phase.
    if n>=6*p:
        lag=A(min(28,n//p))
        nf=min(H,p*q)
        a=(o-1-(o-1-t)%p)[:B*N+nf]
        ids=a[:,None]-lag*p
        W=np.exp(-lag/18)*(ids>=0)
        ids.clip(0,out=ids)
        if len(valid)<n:
            ok=np.zeros(n)
            ok[valid]=1
            W*=ok[ids]
        if q>1:
            boost=1+1.5*((A(q)[:,None]+lag)%q==0)
            W*=boost[((t[:len(ids)]-a)//p)%q]
        raw=quant(x[ids],W)
        ok=(W>0).sum(1)>=4
        raw[~ok]=0
        mask=wt*(o[:-H].reshape(B,N)>=4*p)*ok[:B*N].reshape(B,N)
        dif=raw[:B*N].reshape(B,N,9)-test
        grid=A(5)*.2
        err0=obs[:,:,None]-test
        def score(g):
            err=err0-g*dif
            return np.einsum('bn,bnj->b',mask,err*Q-np.minimum(err,0))
        mix=grid[np.argmin([score(g) for g in grid],axis=0)]
        j=B*N+A(H)%nf
        ans+=(raw[j]-ans)*interp(mix[:,None])*ok[j,None]
    if wave is not None:ans+=w[-H:,None]
    # Do not extend a lone extreme observation to an entire horizon.
    bound=2.
    if len(val)>=12:
        other=np.partition(abs(val),-2)[-2]/scale
        if other<1/16:bound=4*other
    ans.clip(0 if lo>=0 else -bound,bound,out=ans)
    return np.maximum.accumulate(np.nan_to_num(ans.T*scale),axis=0)
