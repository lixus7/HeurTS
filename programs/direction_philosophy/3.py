import numpy as np
from scipy.ndimage import uniform_filter1d as smooth

R=np.arange
med=np.median
eps=1e-30
Q=R(1,10)*.1

def periods(m,f,n):
    f=f.upper().replace('MIN','T')
    a=int(''.join(c for c in f if c.isdigit()) or 1)
    d=dict(S=86400,T=1440,H=24,D=7,W=52,M=12,Q=4).get(f[-1:],1)
    d=max(1,round(d/a))
    p=d if 1<d<=n//2 else m
    if p<=1 and f.endswith(('S','T')) and 24<=d<=12*n:
        p=d//24
    q=7 if f.endswith(('S','T','H')) and p==d else 1
    if p>1 and m%p==0 and 2<=m//p<=7:
        q=m//p
    if n<2*p*q: q=1
    return max(1,p),q,365 if f=='D' else d

def waves(y,h,p):
    x=y[-1500:]
    n=len(x)
    if n<120: return
    z=abs(np.fft.rfft(x-x.mean()))**2
    total=z.sum()
    if not total or np.partition(z,-22)[-22:].sum()<.8*total: return
    l=int(.7*n)
    # Each row is a complex oscillator. Advancing by multiplication avoids
    # evaluating trig functions at every time point during refinement.
    def design(f,n):
        k=len(f)
        w=2j*np.pi*f[:,None]/l
        z=np.empty((k,n),complex)
        z[:,0]=np.exp(-w[:,0]*l/2)
        z[:,1:]=np.exp(w)
        np.cumprod(z,axis=1,out=z)
        X=np.empty((1+3*k,n))
        X[0]=1
        X[1:k+1]=z.real
        X[k+1:2*k+1]=z.imag
        return X
    def solve(A,b):
        G=A@A.T
        G.flat[::len(G)+1]+=1e-9+1e-12*G.diagonal()
        return np.linalg.solve(G,A@b)
    def fit(v,f):
        t=(R(len(v))-l/2)*(2*np.pi/l)
        k=len(f)
        for j in range(3):
            X=design(f,len(v))
            D=X[:2*k+1]
            c=solve(D,v)
            r=v-c@D
            if j<2:
                X[-k:]=(D[1:k+1]*c[k+1:,None]-D[k+1:]*c[1:k+1,None])*t
                f=f+solve(X,r)[-k:].clip(-.4,.4)
        return f,c,r
    v=x[:l]
    r=v-v.mean()
    f=np.empty(0)
    rate=l**(3/l)
    while len(f)<10:
        s=abs(np.fft.rfft(r,4*l))
        idx=np.flatnonzero((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))+1
        rss=r@r
        idx=idx[(idx>=6)&(2*s[idx]**2>l*rss*(1-1/rate))]
        peaks=idx[np.argsort(s[idx])[-4:][::-1]]/4
        trial=list(f)
        for a in peaks:
            if all(abs(a-b)>.7 for b in trial): trial.append(a)
            if len(trial)>=min(len(f)+3,10): break
        count=len(trial)-len(f)
        if not count: break
        b,c,u=fit(v,np.array(trial))
        if (u@u+eps)*rate**count>=rss: break
        f,r,coef=b,u,c
    if not len(f): return
    def loss(u): return abs(x[l:]-u).mean()
    err=loss(coef@design(f,n)[:len(coef),l:])
    base=loss(med(v))
    for k in (1,4):
        if k*p<=l:
            base=min(base,loss(v[-k*p:].reshape(k,p).mean(0)[R(n-l)%p]))
    if err>=.6*base: return
    f,c,u=fit(x,f)
    a=(h+n-1-l/2)*(2*np.pi/l)*f[:,None]
    future=c[1:]@np.vstack((np.cos(a),np.sin(a)))
    return np.concatenate((x-u-c[0],future)),np.clip(err/(abs(u).mean()+eps),1,2.5)

# Update all classes together at long-period boundaries, newest block ends at n.
def templates(x,p,q,C):
    F=len(x)
    P=p*q
    a=x[:,-C*P:].reshape(F,C,q,p)
    y=a-a.mean((2,3),keepdims=True)
    tau=np.array([3,12,5*q] if q>1 else [3,12])
    J=len(tau)
    if q>1:
        avg=y.mean(1)
        var=med(((y[:,1:]-y[:,:-1])**2).mean(3),axis=(1,2))/2
        dist=((avg[:,:,None]-avg[:,None])**2).mean(3)
        sim=1/(1+16*(dist/(var[:,None,None]+eps)-2/C).clip(0))
        kernel=np.array([sim,sim,np.broadcast_to(np.eye(q),sim.shape)])
        kernel*=np.exp(R(q)/tau[:,None,None,None])
        T=(kernel/kernel.sum(3,keepdims=True))[:,:,None]@a
        T=T.reshape(J,F,C,P)
    else:
        T=a.reshape(1,F,C,p)
    alpha=np.exp(R(1-C,1)*q/tau[:,None])[:,None,:,None]
    T=T*alpha
    T.cumsum(2,out=T)
    T/=alpha.cumsum(2)
    T-=T.mean(3,keepdims=True)
    width=2*(p//12)+1
    w=np.repeat(np.exp(R(1-C,0)/max(12/q,5)),P)
    y=y[:,1:].reshape(F,-1)
    if width>1:
        U=smooth(T.reshape(-1,p),width,axis=1,mode='wrap').reshape(T.shape)
        T-=U
        low=U[:,:,:-1].reshape(J,F,-1)
        high=T[:,:,:-1].reshape(J,F,-1)
        def dot(a,b): return np.einsum('ijk,ijk->ij',a,b)
        wl=low*w
        wh=high*w
        aa,bb,ab=dot(wl,low),dot(wh,high),dot(wl,high)
        ay,by=dot(wl,y[None]),dot(wh,y[None])
        reg=1e-7*(aa+bb)+eps
        aa+=reg
        bb+=reg
        det=aa*bb-ab*ab
        U*=((bb*ay-ab*by)/det).clip(0,1)[:,:,None,None]
        T*=((aa*by-ab*ay)/det).clip(0,1)[:,:,None,None]
        T+=U
    else:
        z=T[:,:,:-1].reshape(J,F,-1)
        zw=z*w
        c=np.einsum('jfi,fi->jf',zw,y)/(np.einsum('jfi,jfi->jf',zw,z)+eps)
        T*=c.clip(0,1)[:,:,None,None]
    return np.concatenate((np.zeros((J,F,1,P)),T),axis=2)

def quant(x,w):
    i=x.argsort(1)
    j=R(len(x))[:,None]
    i+=j*x.shape[1]
    c=w.ravel()[i].cumsum(1)
    c/=np.maximum(c[:,-1:],eps)
    c+=j*2
    k=np.searchsorted(c.ravel(),(j*2+Q).ravel())
    return x.ravel()[i.ravel()[k]].reshape(-1,9)

def predict(y,H,m,freq):
    """Nine marginal quantiles, one column per future observation."""
    with np.errstate(all='ignore'):
        ix=np.flatnonzero(np.isfinite(y))
        if not len(ix): return np.zeros((9,H))
        v=y[ix]
        if v.min()==v.max(): return np.full((9,H),float(v[0]))
        scale=abs(v).max()
        h=R(1,H+1)+len(y)-1-ix[-1]
        ix=ix-ix[0]
        x=v/scale
        if len(ix)!=ix[-1]+1: x=np.interp(R(ix[-1]+1),ix,x)
        nonneg=v.min()>=0
        if len(v)<4:
            out=np.quantile(v/scale,Q)[:,None]+np.zeros(H)
        else:
            out=forecast(x,h,max(1,int(m)),freq,ix,nonneg)
        # A single isolated record should not set the extrapolation scale.
        bound=1.
        if len(v)>=20:
            a=np.partition(abs(v),-2)[-2]/scale
            if 4*a<1: bound=a
        limit=min(4*bound,np.finfo(float).max/scale)
        out=np.clip(out,0 if nonneg else -limit,limit)
        return np.maximum.accumulate(np.nan_to_num(out*scale,nan=v[-1]),axis=0)

def forecast(x,h,m,freq,ix,pos):
    p,q,d=periods(m,freq,len(x))
    wave=waves(x,h,p)
    wide=1
    if wave is not None:
        s,wide=wave
        ix=ix-max(0,len(x)-1500)
        ix=ix[ix>=0]
        x=x[-1500:]
        if 2*p*q>len(x): q=1
    n=len(x)
    L=min(h[-1],n//3)
    lags=np.array([i for i in (1,3,9,27,81,243,729,2187) if i*1.5<L]+[L])
    B=len(lags)
    start=max(1,n-1500*p if p>1 else 0,min(n//4,ix[len(ix)//4]))
    S=min(108,(ix>=start+L-1).sum())
    if S<2: return np.repeat(np.quantile(x[ix],Q)[:,None],len(h),1)
    # Shared targets let short horizons reuse exactly the same phase samples.
    first=ix.searchsorted(start+L-1)
    frac=(R(S)+(.618*R(S))%1)/S
    sample=ix[first+((len(ix)-first)*frac).astype(int)]
    sample[-1]=ix[-1]
    t=np.broadcast_to(sample,(B,S))
    w=np.exp(2*(sample/n-1))
    w=np.broadcast_to(w/w.sum(),(B,S))
    eff=np.minimum(S,(n-start)/lags)
    nh=len(h)
    M=B*S
    # First M columns replay known targets. e is exclusive, g is the target.
    e=np.concatenate(((t+1-lags[:,None]).ravel(),np.full(nh,n)))
    g=np.concatenate((t.ravel(),n+h-1))
    D=g-e+1
    u=np.interp(np.log(h),np.log(lags),R(B))
    i=u.astype(int)
    right=np.minimum(i+1,B-1)
    frac=(u-i)[:,None]
    def blend(a):
        left=a.take(i,0)
        return left+(a.take(right,0)-left)*frac
    orig=x
    if wave is not None:
        x=x-s[:n]
    preds=[x[e-1]]
    last=lambda k:e-1-(e-1-g)%k
    periods_to_try={p,q*p,d,m}
    if p==d and freq.upper().endswith(('S','T','H')): periods_to_try.add(7*p)
    for k in sorted(periods_to_try):
        if 1<k<n:
            j=last(k)
            preds.append(np.where(j>=0,x[j],x[e-1]))
            if k==p and 4*p<=n:
                idx=j[:,None]-p*R(4)
                preds.append(np.where(j>=3*p,x[idx.clip(0)].mean(1),preds[-1]))
    K=np.array([k for k in (1,2,4,8,16,48,144,432,1296,3888) if 2*k<=n])
    if pos:
        nz=orig[orig>0]
        if 2*len(nz)<n: preds.append(np.zeros_like(g,dtype=float))
        unit=max(med(nz)*.5,1e-100)
        def tr(y): return np.arcsinh(y/unit)
        def inv(y): return unit*np.sinh(y.clip(-240,240))
        v=np.stack((x,tr(x)))
    else:
        v=x[None]
    F=len(v)
    E=e[:M+1]
    endK=(E[:,None]-K).clip(0)
    count=E[:,None]-endK
    seasonal=1<p<=n//2
    P=p*q
    pool=[]
    def cs(a):
        return np.column_stack([np.zeros(F),a.cumsum(1)])
    def full(a):
        return np.concatenate((a[:,:M],a[:,M:].repeat(nh,1)),axis=1)
    c=cs(v)
    raw=(c[:,E,None]-c.take(endK,axis=1))/count
    raw[:,:,0]=v[:,E-1]
    pool.extend([full(raw[:,:,min(2,len(K)-1)]),full(raw[:,:,-1]),c[:,e]/e])
    if seasonal:
        C=min(n//P,1500//q)
        off=n-C*P
        row=((e-off)//P).clip(0)
        ph=(g-off)%P
        end=(E-off)%P
        b=K.searchsorted(p)
        idx=(end[:,None]-K[:b])%P
        A=templates(v,p,q,C)
        T=A.mean(0)
        z=v.copy()
        z[:,off:]-=T[:,:-1].reshape(F,-1)
        a=(T.cumsum(2)-T).reshape(F,-1)
        offset=row*P
        raw[:,:,:b]-=(a[:,offset[:M+1]+end,None]-a.take(offset[:M+1,None]+idx,axis=1))/K[:b]
        level=(c[:,e]-c[:,(e-P).clip(0)])/np.minimum(e,P)
        A=A.reshape(len(A),F,-1)
        future=A.take(offset+ph,axis=2)
        shape=future.mean(0)
        pool.extend(future+level)
        pool.extend(future+v[:,e-1]-A.take(offset+(e-off-1)%P,axis=2))
    else:
        shape=0
        z=v
    center=med(z,axis=1,keepdims=True)
    sd=1.48*med(abs(z-center),axis=1,keepdims=True)
    cz=cs(z.clip(center-sd,center+sd))
    b=K.searchsorted(p if seasonal else 12)
    raw[:,:,b:]=(cz[:,E,None]-cz.take(endK[:,b:],axis=1))/count[:,b:]
    level=cz[:,E]/E
    base=full(level)+shape
    pool.extend([base,shape+full(raw[:,:,len(K)//2]),shape+full(raw[:,:,-1])])
    delta=np.empty_like(raw)
    delta[:,:,:-1]=raw[:,:,:-1]-raw[:,:,1:]
    delta[:,:,-1]=raw[:,:,-1]-level
    A=delta[:,:M].reshape(F,B,S,-1)
    ratio=K/(K+lags[:,None])
    r=K/(K+h[:,None])
    keep=np.minimum(1,(K+L)/(K+h[:,None]))
    def add(b,d):
        back=(A@b[...,None]).reshape(F,M)
        pool.append(base+np.concatenate((back,(d@delta[:,-1].T).T),axis=1))
    add(np.ones_like(ratio),keep)
    add(ratio,r)
    add(ratio**.4,r**.4)
    # Robust ridge fit, with strength measured in independent origins.
    y=v[:,t]-base[:,:M].reshape(F,B,S)
    prior=ratio**.6
    coef=prior
    for _ in range(2):
        err=abs(y-(A@coef[...,None])[...,0])
        cut=med(err,axis=2,keepdims=True)+eps
        W=w*np.minimum(1,cut/np.maximum(err,eps))
        G=A.swapaxes(2,3)*W[:,:,None]
        mat=G@A
        pen=(np.diagonal(mat,axis1=2,axis2=3)+cut**2+eps)*(4/eff[:,None])
        mat+=np.eye(len(K))*pen[...,None,:]
        coef=np.linalg.solve(mat,G@y[...,None]+(pen*prior)[...,None])[...,0].clip(-.5,1.5)
    extrap=coef[:,i]+(coef[:,right]-coef[:,i])*frac
    pool.append(base+np.concatenate(((A@coef[...,None]).reshape(F,M),
                ((extrap*keep)@delta[:,-1,:,None])[...,0]),axis=1))
    # Align trend windows to the cycle, with a longer baseline for slow data.
    block=p if seasonal else 1
    target=n//(4 if freq.upper()[-1:] in ('A','Y','Q','M') else 16)
    k=max(1,min(n//4,block*max(1,round(target/block))))
    a=(c[:,e]-c[:,(e-k).clip(0)])/np.minimum(e,k)
    b=(c[:,(e-k).clip(0)]-c[:,(e-2*k).clip(0)])/k
    pool.append(a+(a-b)*np.minimum(2,.5+D/k)*(e>=2*k)+shape)
    raw=np.array(preds+[a[0] for a in pool])
    if pos:
        transformed=inv(np.array([a[1] for a in pool])).clip(-4,4)
        raw=np.concatenate((raw,transformed))
    X=raw.T
    if wave is not None:
        X[:M]+=s[g[:M],None]
        X[M:]+=s[n:,None]
    if pos: np.maximum(X,0,out=X)
    truth=np.broadcast_to(orig[sample],(B,S))
    valid=X[:M].T.reshape(-1,B,S)
    loss=np.einsum('cbs,bs->bc',abs(valid-truth),w)+eps
    eta=np.minimum(12,2+np.sqrt(eff))
    weights=(loss.min(1,keepdims=True)/loss)**eta[:,None]
    weights/=weights.sum(1,keepdims=True)
    pred=np.concatenate((np.einsum('cbs,bc->bs',valid,weights).ravel(),
                         np.einsum('hc,hc->h',X[M:],blend(weights))))
    def intervals(y,c):
        a=quant(y-c[:M].reshape(B,S),w)
        b=a[:,4:5]
        a=(a-b)*wide*(1+.6/np.sqrt(eff[:,None]))+b*eff[:,None]/(eff[:,None]+4)
        f=blend(a)
        if h[-1]>L and B>1:
            spread=a[:,-1]-a[:,0]
            beta=np.clip(np.log((spread[-1]+eps)/(spread[-2]+eps))/np.log(L/lags[-2]),0,.5)
            f+=(f-f[:,4:5])*(np.minimum(2,np.maximum(1,h/L)**beta)-1)[:,None]
        return c[:,None]+np.vstack([a.repeat(S,0),f])
    out=intervals(truth,pred)
    if pos:
        out=.5*(out+inv(intervals(tr(truth),tr(pred))))
        out=out.clip(0)
    if p>1 and n>=6*p:
        shift=(lags+p-1)//p
        change=np.concatenate(([True],shift[1:]!=shift[:-1]))
        groups,idx=shift[change],change.cumsum()-1
        prev=(sample-groups[:,None]*p).ravel()
        nhist=min(nh,P)
        stop=h[:nhist]+n-1
        start=n-1-(n-1-stop)%p
        first=np.concatenate((prev,start))
        cycles=R(min(n//p,28))
        j=first[:,None]-p*cycles
        valid=j>=0
        j=j.clip(0)
        if len(ix)<n:
            seen=np.zeros(n,bool)
            seen[ix]=True
            valid&=seen[j]
        prior=np.exp(-cycles/18)
        if q>1:
            lag=np.concatenate((groups.repeat(S),(h[:nhist]+p-1)//p))
            factors=prior*(1+1.5*((R(q)[:,None]+cycles)%q==0))
            prior=factors.take(lag%q,axis=0)
        a=prior*valid
        bad=valid.sum(1)<4
        a[bad,0]=1
        hist=quant(orig[j],a)
        diff=hist[:-nhist].reshape(-1,S,9)[idx].reshape(M,9)-out[:M]
        fails=bad[:-nhist].reshape(-1,S)[idx]
        grid=R(5)*.2
        err=out[:M]-truth.ravel()[:,None]
        W=w*(e[:M].reshape(B,S)>=4*p)*~fails
        # The linear part of pinball loss needs only one matrix product.
        slope=(W*(diff@Q).reshape(B,S)).sum(1)
        def score(a):
            v=np.maximum(err+diff*a,0).reshape(B,S,9)
            return np.einsum('bsq,bs->b',v,W)-a*slope
        loss=np.array([score(a) for a in grid]).T
        phase=R(nh)%P-nhist
        out=out[M:]+blend(grid[loss.argmin(1),None])*(hist[phase]-out[M:])*(~bad[phase,None])
    else: out=out[M:]
    return out.T
