import numpy as np

Q=np.arange(1,10)*.1
med=np.median
ar=np.arange
rfft=np.fft.rfft
solve=np.linalg.solve

def cs(x):
    return np.concatenate(([0.],x.cumsum()))

def periods(freq,m,n):
    f=freq.upper().replace('MIN','T').split('-')[0]
    s=f.lstrip('0123456789')
    k=int(f[:len(f)-len(s)] or 1)
    day={'S':86400,'T':1440,'H':24}.get(s,0)//k
    cal={'D':7,'W':52,'M':12,'MS':12,'Q':4,'B':5}.get(s,0)//k
    use=lambda p: 1<p and 2*p<=n
    p=day if use(day) else cal if use(cal) else m if use(m) else 1
    q=7 if p==day else m//p if m%p==0 and 2*p<=m<=7*p and p>1 else 1
    if n<2*p*q: q=1
    options=(p,p*q,m,cal,day,7*day,365 if f=='D' else 1)
    return p,q,{v for v in options if 1<v<n}

def waves(x,H,seed=None):
    n=len(x)
    t=(ar(n+H)-n/2)/n
    z=x-x.mean()
    r=z
    loss=z@z
    w=np.empty(0)
    # Discover peaks in small batches. The full fit starts from
    # exactly the frequencies that survived validation.
    for j in range(3 if seed is None else 1):
        if seed is None:
            a=abs(rfft(r,4*n))
            a[:6]=0
            v=ar(len(a))
            for u in w:
                a[abs(v-u*2/np.pi)<3]=0
            peaks=[]
            for _ in range(3):
                k=a.argmax()
                if a[k]==0: break
                peaks.append(k*np.pi/2)
                a[k-3:k+4]=0
            if not peaks: break
            trial=np.concatenate((w,peaks))
        else:
            trial=seed*n
        for i in range(3):
            M=trial[:,None]*t[:n]
            C,S=np.cos(M),np.sin(M)
            A=np.vstack((C,S))
            b=solve(A@A.T+np.eye(len(A))*1e-8,A@z)
            e=z-b@A
            if i<2:
                D=(b[len(trial):,None]*C-b[:len(trial),None]*S)*t[:n]
                J=np.vstack((A,D))
                dw=solve(J@J.T+np.eye(len(J))*1e-10,J@e)
                trial+=dw[-len(trial):].clip(-np.pi,np.pi)
        new=e@e
        if seed is None and new>=loss*np.exp(-3*len(peaks)*np.log(n)/n): break
        r,loss,w,coef=e,new,trial,b
        if loss<1e-20: break
    if not len(w): return np.zeros(n+H),w
    M=w[:,None]*t[n:]
    f=coef@np.vstack((np.cos(M),np.sin(M)))
    return np.concatenate((z-r,f)),w/n

def harmonic(x,H,lags,observed):
    n=len(x)
    if n<96: return
    a=abs(rfft(x-x.mean()))**2
    if np.partition(a,-22)[-22:].sum()<.8*a.sum(): return
    k=int(n*.7)
    f,w=waves(x[:k],n-k)
    if not len(w): return
    err=lambda u: abs(x[k:]-u)[observed[k:]].mean()
    b=err(med(x[:k]))
    for p in lags:
        if p<=k:
            i=k-p+ar(n-k)%p
            b=min(b,err(x[i]),err(x[i[None,:]-ar(min(4,k//p))[:,None]*p].mean(0)))
    e=err(f[k:]+x[:k].mean())
    if e<.6*b:
        full=waves(x,H,w)[0]
        if abs(full[n:]).max()>2*np.ptp(x): return
        return full,np.clip(e/(abs(x[:k]-x[:k].mean()-f[:k]).mean()+1e-14),1,2.5)

def templates(x,p,q,a,t):
    n=len(x)
    if p==1:
        return x,np.zeros((1,len(a)))
    d=min(n//p,1200)
    start=n-d*p
    Z=x[start:].reshape(d,p)
    i=ar(d)
    u=i%q
    L=cs(Z.mean(1))
    Z=Z-((L[1:]-L[(i+1-q).clip(0)])/np.minimum(i+1,q))[:,None]
    sim=np.ones((q,q))
    if q>1:
        N=np.bincount(u)
        F=(ar(q)[:,None]==u)@Z/N[:,None]
        noise=med(((Z-F[u])**2).mean(1))+1e-25
        B=((F[:,None]-F)**2).mean(2)/noise-1/N[:,None]-1/N
        sim=1/(1+16*B.clip(0))
    # Accumulate q-day blocks. Within each block only the lower
    # triangle is available for a one-cycle-ahead backtest.
    tau=np.array([12,3,5*q])[:,None,None]
    if q==1:
        W=np.exp(i[:,None]/tau)
        A=np.zeros((3,d+1,p))
        np.cumsum(Z*W,1,out=A[:,1:])
        A[:,1:]/=W.cumsum(1)
    else:
        pad=(-d)%q
        B=np.array([sim,sim,np.eye(q)])*np.exp(ar(q)/tau)
        Z1=np.zeros((d+pad,p+1))
        Z1[:d,:p]=Z
        Z1[:d,p]=1
        blocks=Z1.reshape(-1,q,p+1)
        e=np.exp(ar(len(blocks))*q/tau).reshape(3,-1,1,1)
        U=(B[:,None]@blocks)*e
        U=U.cumsum(1)
        T=(np.tril(B,-1)[:,None]@blocks)*e
        T[:,1:]+=U[:,:-1]
        T=np.concatenate((T.reshape(3,-1,p+1)[:,:d],U[:,-1]),axis=1)
        A=T[:,:,:p]/(T[:,:,p:]+1e-30)
    weight=np.exp((i-d)/24)[None,:,None]
    r=p//12
    if r:
        C=np.concatenate((A[:,:,-r-1:],A,A[:,:,:r]),axis=2).cumsum(2)
        S=(C[:,:,2*r+1:]-C[:,:,:-2*r-1])/(2*r+1)
        V=A-S
        M=np.stack((S[:,:d],V[:,:d]),axis=1).reshape(3,2,-1)
        J=M*weight.repeat(p,2).reshape(1,-1)
        C=J@M.transpose(0,2,1)
        C+=np.eye(2)*(1e-24+1e-10*C.max((1,2),keepdims=True))
        b,h=solve(C,J@Z.reshape(-1,1))[:,:,0].clip(0,1).T
        A=h[:,None,None]*V+b[:,None,None]*S
    else:
        M=A[:,:d]*weight
        b=np.clip((M*Z).sum((1,2))/((M*A[:,:d]).sum((1,2))+1e-25),0,1)
        A*=b[:,None,None]
    ix=(a+1-start)//p
    g=((t-start)//p)%q
    # Last cached profile for this day type, then refresh all at n.
    row=np.where(ix==d,d+g,ix-(ix-g)%q)
    Y=A[:,row.clip(0),(t-start)%p]
    z=x.copy()
    z[start:]-=A[0,:d].ravel()
    return z,Y

def phase(x,obs,a,h,p,q,base):
    n=len(x)
    # Last available observation at the target phase
    j=ar(min(28,n//p))
    lag=(-h)%p
    i=a-lag
    X=x.take(i[:,None]-j*p,mode='clip')
    J=X.argsort(1)
    W=np.exp(-j*np.log(3)/20)
    if q>1:
        W=W*(1+1.5*((ar(q)[:,None]+j)%q==0))
        C=W.take(J+((h+lag)//p%q*len(j))[:,None])
    else:
        C=W[J]
    index=i[:,None]-J*p
    C*=index>=0
    if not obs.all(): C*=obs[index.clip(0)]
    enough=(C>0).sum(1)>=4
    C=C.cumsum(1)
    # Histogram of cumulative mass: prefix counts invert all nine CDF cuts.
    mass=C[:,-1:]
    bucket=(C*(10/(mass+1e-30))).astype(int)
    u=ar(len(a))[:,None]
    bins=np.bincount((bucket+11*u).ravel(),minlength=11*len(a))
    k=bins.reshape(-1,11)[:,:9].cumsum(1)
    I=index.take(u*len(j)+k,mode='clip')
    return np.where(mass>0,x.take(I,mode='clip'),base),enough

def predict(y,H,m,freq):
    m=max(1,int(m))
    obs=np.isfinite(y)
    I=np.flatnonzero(obs)
    if not len(I): return np.zeros((9,H))
    y=y[I[0]:I[-1]+1]
    pos=I-I[0]
    val=y[pos]
    if val.min()==val.max(): return np.full((9,H),val[0])
    gap=len(obs)-1-I[-1]
    n=len(y)
    obs=obs[I[0]:I[-1]+1]
    nonneg=val.min()>=0
    scale=abs(val).max()
    # Keep a single extreme point from destroying all the other
    # significant digits. Its true value is retained for scoring.
    spike=False
    if len(pos)>=12:
        second=np.partition(abs(val),-2)[-2]
        spike=0<second<scale*1e-6
        if spike: scale=max(second,scale*1e-100)
    raw=y/scale
    x=raw if len(pos)==n else np.interp(ar(n),pos,raw[pos])
    if spike:
        cap=2*(second/scale)
        x=x.clip(-cap,cap)
    if len(pos)<4:
        # With fewer than three increments use the empirical range.
        c=np.sort(val/scale)
        f=np.interp(Q,([0,1] if len(c)==2 else [0,.5,1]),c)
        return np.repeat(((f+x[-1])*.5*scale)[:,None],H,axis=1)
    p,q,lags=periods(freq,m,n)
    wave=None
    if not spike and obs[-1500:].mean()>.8:
        wave=harmonic(x[-1500:],H+gap,lags,obs[-1500:])
    inflation=1
    if wave:
        f,inflation=wave
        n=min(n,1500)
        raw=raw[-n:]
        x=x[-n:]-f[:n]
        obs=obs[-n:]
        pos=np.flatnonzero(obs)
        p,q,lags=periods(freq,m,n)
    span=np.ptp(x)
    lo=max(x.min()-span,0) if x.min()>=0 else x.min()-span
    hi=x.max()+span
    s=max(med(raw[raw>0])*.5,1e-20) if nonneg and np.any(raw>0) else 0
    # Horizon-stratified rolling origins
    L=min(H+gap,max(n//3,1))
    cut=np.minimum(L+1,[1,2,5,16,47,141,421,1263,3789])
    cut=np.unique(cut)
    if len(cut)>3 and L<1.5*cut[-2]:
        cut=np.delete(cut,-2)
    G=len(cut)-1
    R=min(104,2*len(pos))
    u=(ar(R)+.5)/R
    h=(cut[:-1,None]+np.diff(cut)[:,None]*((ar(R)*.618034)%1)).astype(int).ravel()
    top=np.searchsorted(pos,n-h)
    a=pos[(top*np.tile(1-(1-u)**1.6,G)).astype(int).clip(max=len(pos)-1)]
    t=pos[np.searchsorted(pos,a+h)]
    N=len(a)
    a=np.concatenate((a,np.full(H,n-1)))
    t=np.concatenate((t,n+gap+ar(H)))
    h=t-a
    lead=h[:N].reshape(G,R).mean(1)
    Y=raw[t[:N]] if spike else x[t[:N]]
    bins=np.searchsorted(cut[1:-1],h[N:],side='right')
    P=[x[a]]
    for l in sorted(lags):
        j=a-(-h)%l
        P.append(np.where(j>=0,x[j],x[a]))
        V=j-ar(4)[:,None]*l
        P.append(np.where(j>=0,(x[V.clip(0)]*(V>=0)).sum(0)/np.maximum(1,(V>=0).sum(0)),x[a]))
    K=np.array([1,2,4,8,16,48,144,432,1296,3888])
    K=K[K<=n//2,None]
    ratio=K/(K+h)
    fade=np.minimum(1,(K+L)/(K+h))
    length=np.minimum(np.vstack((K,[[n]])),a[:N+1]+1)
    end=a+1
    # The final H columns have the same information set.
    begin=end[:N+1]-length
    def levels(z,limit):
        c=cs(z)
        last=c[end[:N+1]]
        M=(last-c[begin])/length
        if limit:
            b=med(z)
            r=1.48*med(abs(z-b))
            c=cs(z.clip(b-r,b+r))
            M[limit:]=(c[end[:N+1]]-c[begin[limit:]])/length[limit:]
        return np.concatenate((M,np.broadcast_to(M[:,-1:],(len(M),H-1))),1)
    A=levels(x,0)
    P.extend(A[2:-1:2])
    P.append(A[-1])
    c=cs(x)
    for k in {min(8,n//2),min(max(p,16),n//2)}:
        z=(c[end]-2*c[(end-k).clip(0)]+c[(end-2*k).clip(0)])/k
        P.append(np.where(end>=2*k,x[a]+z*2*h/(2*k+h),x[a]))
    for b in [0,s] if s else [0]:
        X=np.arcsinh(x/b) if b else x
        F=[]
        z,y0=templates(X,p,q,a,t)
        M=levels(z,np.searchsorted(K[:,0],p if p>1 else 12))
        D=M[:-1]-M[1:]
        base=M[-1]+y0[0]
        fast=(D*ratio).sum(0)
        slow=(D*ratio**.4).sum(0)
        F.extend((base,base+(D*fade).sum(0),base+fast,base+slow))
        for alt in y0[1:]:
            F.append(M[-1]+alt+fast)
            F.append(M[-1]+alt+slow)
        # Jointly solve all horizon bands in two robust ridge passes.
        Z=D[:,:N].reshape(len(K),G,R).transpose(1,0,2)
        y1=(X[t[:N]]-base[:N]).reshape(G,R,1)
        prior=(K.T/(K.T+lead[:,None]))[:,:,None]**.6
        beta=prior
        pen=np.eye(len(K))*((Z**2).sum(2)*(.05+np.minimum(1,5*lead[:,None]/n))+1e-22)[:,:,None]
        for _ in range(2):
            err=abs(y1-Z.transpose(0,2,1)@beta).transpose(0,2,1)
            V=Z/(1+err/(med(err,axis=2,keepdims=True)+1e-12))
            beta=solve(V@Z.transpose(0,2,1)+pen,V@y1+pen@prior).clip(-.4,1.25)
        reg=base.copy()
        reg[:N]+=(Z.transpose(0,2,1)@beta).ravel()
        reg[N:]+=(beta[bins,:,0].T*D[:,N:]*fade[:,N:]).sum(0)
        F.append(reg)
        F=np.array(F)
        P.extend(b*np.sinh(F.clip(np.arcsinh(lo/b),np.arcsinh(hi/b))) if b else F)
    P=np.array(P).clip(lo,hi)
    # Fit a convex combination on absolute errors in observation units.
    E=(P[:,:N]-Y).reshape(len(P),G,R).transpose(1,0,2)
    count=np.minimum(R,np.minimum(len(pos),n/lead))
    loss=abs(E).mean(2)+1e-16
    best=loss.min(1,keepdims=True)
    W=(best/loss)**(3+np.minimum(7,np.sqrt(count[:,None])))
    W/=W.sum(1,keepdims=True)
    for step in (2,1,.5):
        e=(W[:,None]@E).transpose(0,2,1)
        grad=(E@np.sign(e))[:,:,0]/(R*best)
        W*=np.exp(-step*grad.clip(-3,3))
        W/=W.sum(1,keepdims=True)
    pred=(W[:,None]@P[:,:N].reshape(len(P),G,R).transpose(1,0,2)).ravel()
    # Interpolate weights and calibration in log lead time.
    centers=np.maximum.accumulate(np.log(lead))
    u=np.interp(np.log(h[N:]),centers,ar(G))
    left=u.astype(int)
    right=np.minimum(G-1,left+1)
    v=(u-left)[:,None]
    interp=lambda M: M[left]*(1-v)+M[right]*v
    pred=np.concatenate((pred,(P[:,N:].T*interp(W)).sum(1)))
    width=inflation*(1+.5/np.sqrt(count))
    # A short record may end before even the first full forecast.
    # Extend only observed interval growth, up to a diffusion rate.
    far=G>1 and h[-1]>L and lead[-1]>lead[-2]
    def dist(point,truth):
        e=np.sort((truth-point[:N]).reshape(G,R),axis=1)
        z=Q*(R-1)
        j=z.astype(int)
        d=e[:,j]+(e[:,j+1]-e[:,j])*(z-j)
        mid=d[:,4:5]
        d=(d-mid)*width[:,None]+mid*(count/(count+3))[:,None]
        future=interp(d)
        if far:
            spread=d[:,-1]-d[:,0]+1e-16
            rate=np.clip(np.log(spread[-1]/spread[-2])/np.log(lead[-1]/lead[-2]),0,.5)
            more=np.minimum(2,np.maximum(1,h[N:]/L)**rate)
            future+=(future-future[:,4:5])*(more[:,None]-1)
        return point[:,None]+np.vstack((d.repeat(R,0),future))
    D=dist(pred,Y)
    if s:
        A=dist(np.arcsinh(pred/s),np.arcsinh(Y/s))
        D=(D+s*np.sinh(A.clip(np.arcsinh(lo/s),np.arcsinh(hi/s))))*.5
    D=D.clip(lo,hi)
    if wave:
        D[:N]+=f[t[:N],None]
        D[N:]+=f[-H:,None]
        Y=raw[t[:N]]
    if n>=6*p and p>1:
        stop=N+min(p*q,H)
        F,enough=phase(raw,obs,a[:stop],h[:stop],p,q,D[:stop])
        valid=enough[:N]&(a[:N]>=4*p-1)
        err=Y[:,None]-D[:N]
        delta=F[:N]-D[:N]
        score=[]
        for w in ar(5)*.2:
            e=err-w*delta
            pin=np.maximum(e*Q,e*(Q-1)).sum(1)
            score.append((valid*pin).reshape(G,R).sum(1))
        w=.2*np.argmin(score,axis=0)[bins,None]
        D[N:]+=w*(F[N+ar(H)%(p*q)]-D[N:])
    ans=D[N:].T
    if spike: ans=ans.clip(lo,hi)
    if nonneg: ans=ans.clip(0)
    bound=np.nextafter(np.finfo(float).max/max(scale,1.),0.)
    return np.maximum.accumulate(np.nan_to_num(ans.clip(-bound,bound)*scale),axis=0)
