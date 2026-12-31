import numpy as np
from functools import lru_cache

rfft=np.fft.rfft

Q=np.arange(1,10)/10
eps=1e-12

def middle(x):
    i=len(x)//2
    x=np.partition(x,i)
    return x[i] if len(x)%2 else (x[i]+x[:i].max())*.5

def periods(freq,m,n):
    f=freq.upper()
    a=''.join(c for c in f if c.isdigit())
    u=f[len(a):].split("-")[0]
    d={'S':86400,'T':1440,'MIN':1440,'H':24,'D':7,'B':5,'W':52,
       'M':12,'MS':12,'ME':12,'Q':4}.get(u,1)//max(int(a or 1),1)
    p=next((i for i in (d,m) if 1<i<=n//2),1)
    q=1
    if p>1:
        r=m//p if m%p==0 and 2<=m//p<=7 else (7 if d==p and u in ('S','T','MIN','H') else 1)
        if n>=2*r*p:
            q=r
    extra=365 if u=='D' else (d//24 if u in ('S','T','MIN') else 1)
    return p,q,{m,p,p*q,extra}

def solve(A,b):
    return np.linalg.solve(A+eps*np.eye(A.shape[-1]),b[...,None])[...,0]

def waves(x,H,periods,valid):
    x=x[-1500:]
    n=len(x)
    valid=valid[-n:]
    if n<96 or valid.sum()*2<n: return
    power=abs(rfft(x-x.mean()))**2
    if np.partition(power,-20)[-20:].sum()<.8*power.sum(): return
    k=int(.7*n)
    y=x[:k]
    if not valid[k-1]:
        # Interpolation at the boundary must not expose a holdout value.
        end=np.flatnonzero(valid[:k])[-1]+1
        y=y.copy()
        y[end:]=y[end-1]
    z=x[k:]
    ok=valid[k:]
    if ok.sum()*2<len(ok): return
    def error(f):
        return abs(z[ok]-np.broadcast_to(f,z.shape)[ok]).mean()
    ref=error(middle(y[valid[:k]]))
    for p in periods:
        if 1<p<=k:
            i=k-p+np.arange(n-k)%p
            for r in (1,4):
                if k>=r*p:
                    ref=min(ref,error(y[i[:,None]-p*np.arange(r)].mean(1)))
    if ref<eps: return

    def fit(y,w):
        l=len(y)
        t=np.arange(l)/l-.5
        for j in range(3):
            a=np.empty((len(w),l),complex)
            a[:,0]=np.exp(-.5j*w)
            a[:,1:]=np.exp(1j*w[:,None]/l)
            np.cumprod(a,axis=1,out=a)
            A=np.vstack((np.ones(l),a.imag,a.real))
            s,c=A[1:].reshape(2,-1,l)
            b=solve(A@A.T,A@y)
            v,u=b[1:].reshape(2,-1,1)
            e=y-b@A
            if j<2:
                D=np.vstack((A,(v*c-u*s)*t[:l]))
                w=w+solve(D@D.T,D@e)[-len(w):].clip(-2,2)
        return w,e,b
    def future(w,b,l,h):
        a=w[:,None]*(.5+np.arange(h)/l)
        v,u=b[1:].reshape(2,-1,1)
        return b[0]+(v*np.sin(a)+u*np.cos(a)).sum(0)

    w=np.empty(0)
    e=y-y.mean()
    size=1<<(4*k-1).bit_length()
    while len(w)<10 and e@e>eps:
        a=abs(rfft(e,size))
        a[:int(1.5*size/k)]=0
        i=a.argmax()
        peak=a[i]
        width=int(np.ceil(size/k))
        a[max(0,i-width):i+width+1]=0
        peaks=[i]
        if len(w)<9 and a.max()>.5*peak:
            peaks.append(a.argmax())
        v,r,b=fit(y,np.append(w,(2*np.pi*k/size)*np.array(peaks)))
        if r@r>=e@e*np.exp(-3*len(peaks)*np.log(k)/k): break
        w,e,coeff=v,r,b
    if len(w):
        mae=error(future(w,coeff,k,n-k))
        if mae>=.6*ref: return
        w,e,b=fit(x,w*n/k)
        f=future(w,b,n,H)
        if abs(f-x.mean()).max()<=2*np.ptp(x):
            return e,f,np.clip(mae/(abs(e[valid]).mean()+eps),1,2.5)

def templates(x,p,q,t,j,valid):
    # Rows end on the same phase as the forecast origin.
    P=p*q
    N=len(x)//P
    Y=x[-N*P:].reshape(N,q,p)
    Y=Y-Y.mean((1,2),keepdims=True)
    if q>1:
        M=Y.mean(0)
        V=middle(((Y-M)**2).mean(2).ravel())*N/(N-1)
        B=((M[:,None]-M)**2).mean(2)/(V+eps)-2/N
        S=1/(1+16*B.clip(0))
    else:
        S=np.ones((1,1))
    # Causal exponentially weighted means. Keep exponents bounded.
    age=np.arange(N-1,-1,-1)
    T=np.empty((3,N,q,p))
    for i,tau in enumerate((3,12,5*q)):
        w=np.exp(-np.minimum(age*q/tau,600))
        Z=T[i]
        np.multiply(Y,w[:,None,None],out=Z)
        np.cumsum(Z,axis=0,out=Z)
        Z*=np.reciprocal(w.cumsum())[:,None,None]
        if q>1 and tau!=5*q:
            a=S*np.exp(np.arange(q)/tau)
            Z[:]=(a/a.sum(1,keepdims=True))@Z
    A=T.reshape(3,N,P)
    r=p//12
    weight=np.repeat(np.exp(-age[1:]/24),P)
    weight*=valid[-len(weight):]
    if r:
        C=np.empty((3,N,P+2*r+1))
        C[:,:,0]=0
        C[:,:,1:r+1]=A[:,:,-r:]
        C[:,:,r+1:-r]=A
        C[:,:,-r:]=A[:,:,:r]
        np.cumsum(C,axis=2,out=C)
        U=(C[:,:,2*r+1:]-C[:,:,:-2*r-1])/(2*r+1)
        A-=U
        F=np.array([U[:,:-1],A[:,:-1]]).transpose(1,0,2,3).reshape(3,2,-1)
        R=F*weight
        b=solve(R@F.transpose(0,2,1),R@Y[1:].ravel()).clip(0,1)
        A*=b[:,1,None,None]
        A+=b[:,0,None,None]*U
    else:
        F=A[:,:-1].reshape(3,-1)
        R=F*weight
        b=(R@Y[1:].ravel())/(np.einsum('ij,ij->i',R,F)+eps)
        A*=b.clip(0,1)[:,None,None]
    A-=A.mean(2,keepdims=True)
    T=np.empty((3,N+1,P))
    T[:,0]=0
    T[:,1:]=A
    offset=len(x)-N*P
    future=T[:,((t-offset)//P).clip(0),(j-offset)%P]
    past=np.zeros_like(x)
    past[offset:]=T.mean(0)[:-1].ravel()
    return past,future

def lookup(n,t,j,p,q,valid=None):
    l=np.arange(min(28,n//p))
    gap=(j-t)//p+1
    i=(j-gap*p)[:,None]-l*p
    ok=i>=0
    if valid is not None: ok&=valid[i]
    row=np.arange(len(j))[:,None]
    wt=np.exp(-l/18)*(1+1.5*((np.arange(q)[:,None]+l)%q==0))
    return i,ok.sum(1)>=4,row,(wt[gap%q]*ok).ravel()

@lru_cache(4)
def regular(n,H,tail,p,q):
    M,t,j=cached(n,H,tail)[4:7]
    end=M+p*q
    return lookup(n,t[:end],j[:end],p,q)

def phase(x,table):
    i,ok,row,wt=table
    v=x[i]
    order=v.argsort(1)
    order+=row*i.shape[1]
    c=wt[order]
    c.cumsum(1,out=c)
    # Count cumulative masses below each decile in one pass.
    bins=(c*(10/np.maximum(eps,c[:,-1:]))).astype(int)
    counts=np.bincount((bins+row*11).ravel(),
                       minlength=11*len(i)).reshape(-1,11)
    idx=counts[:,:9].cumsum(1).clip(max=i.shape[1]-1)
    return v.ravel()[order[row,idx]],ok

def design(n,H,tail,good=None):
    L=min(H+tail,max(n//3,1))
    g=3**np.arange(1+int(np.log(L)/np.log(3)+.5))
    g[-1]=min(g[-1],L)
    B=len(g)
    # Sample real targets and vary lead within each distance band.
    if good is None: good=np.arange(n)
    start=max(2,n//5)
    R=min(108,max(1,(good>=start+L-1).sum()))
    u=np.arange(R)
    low=np.r_[1,(np.sqrt(g[:-1]*g[1:])).astype(int)+1]
    high=np.r_[low[1:]-1,L]
    a=low[:,None]+((high-low+1)[:,None]*(u*.618034%1)).astype(int)
    first=np.searchsorted(good,np.minimum(n-1,a+start-1))
    j=good[first+((len(good)-first)*(u+.5)/R).astype(int)]
    t=good[np.maximum(0,np.searchsorted(good,j-a,side='right')-1)]+1
    W=np.exp(2*(t-n)/n)
    W/=W.sum(1,keepdims=True)
    ne=np.minimum(R,n/(2*g))
    M=B*R
    t=np.r_[t.ravel(),np.full(H,n)]
    j=np.r_[j.ravel(),n+tail+np.arange(H)]
    h=j-t+1
    grid=np.log(g)
    fh=np.log(h[M:])
    weights=np.zeros((B,H))
    z=np.interp(fh,grid,np.arange(B))
    ix=z.astype(int)
    weights[ix,np.arange(H)]=1-(z-ix)
    weights[(ix+1)%B,np.arange(H)]+=z-ix
    k=np.array([1,2,4,8,16,48,144,432,1296,3888])
    k=k[k<=n//2]
    left=(t[:,None]-k).clip(0)
    A=t[:,None]-left
    D=k/(h[:,None]+k)
    slow=D**.4
    prior=D/slow
    keep=np.minimum(1,(k+L)/(k+h[:,None]))
    return B,R,W,ne,M,t,j,h,weights,k,left,A,D,slow,prior,keep

# Cache only data-independent geometry for fully observed histories.
cached=lru_cache(8)(design)

def forecast(x,valid,H,m,freq,tail):
    raw=x
    positive=x.min()>=0
    scale=max(eps,middle(x[(x>0)&valid])*.5) if positive else 0
    p,q,cycles=periods(freq,m,len(x))
    try:
        wave=waves(x,H+tail,cycles,valid)
    except np.linalg.LinAlgError:
        wave=None
    add,inflate=0,1
    if wave is not None:
        x,add,inflate=wave
        valid=valid[-len(x):]
        add=add[tail:,None]
        first=valid.argmax()
        x,valid=x[first:],valid[first:]
        p,q,cycles=periods(freq,m,len(x))
    n=len(x)
    nonnegative=positive and wave is None
    def inv(v):
        a=np.exp(v.clip(-limit,limit))
        return (.5*scale)*(a-1/a)
    if positive:
        limit=np.arcsinh(3/scale)

    complete=valid.all()
    geometry=cached(n,H,tail) if complete else design(n,H,tail,np.flatnonzero(valid))
    B,R,W,ne,M,t,j,h,weights,k,left,A,D,slow,prior,keep=geometry
    def blend(mat):
        return weights.T@mat
    y=x[j[:M]].reshape(B,R)
    def dot(a,b):
        return np.einsum('ij,ij->i',a,b)
    last=x[t-1]
    cols=[last]
    if np.any(x==0):
        cols.insert(0,np.zeros_like(last))
    if p>1:
        c=np.r_[0,x.cumsum()]
        for r in (4,p):
            b=np.minimum(t,r)
            cols.append((c[t]-c[t-b])/b)
    for r in sorted(cycles):
        if 1<r<=n:
            i=j-((h-1)//r+1)*r
            cols.append(np.where(i>=0,x[i.clip(0)],last))

    # The same window indices serve both measurement scales.
    trends=[]
    for l in sorted({min(4,n//2),min(n//2,max(12,p))}):
        b=np.maximum(1,np.minimum(l,t//2))
        gain=np.where(t>=2,(b-1)/(2*b)+h/(b+h),0)
        trends.append((b,t-b,(t-2*b).clip(0),gain))

    def candidates(z,truth):
        if p>1:
            past,F=templates(z,p,q,t,j,valid)
            s=F.mean(0)
            r=z-past
        else:
            s=np.zeros(len(t))
            r=z
        med=middle(r)
        mad=1.48*middle(abs(r-med))
        c=np.r_[0,r.cumsum()]
        d=np.r_[0,r.clip(med-mad,med+mad).cumsum()]
        levels=np.empty((len(t),len(k)+1))
        short=np.searchsorted(k,p if p>1 else 12)
        levels[:,:short]=c[t,None]-c[left[:,:short]]
        levels[:,short:-1]=d[t,None]-d[left[:,short:]]
        V=levels[:,:-1]
        V/=A
        levels[:,-1]=d[t]/t
        X=V-levels[:,1:]
        base=levels[:,-1]+s
        # Regression estimates a deviation from the decay prior.
        mat=X[:M].reshape(B,R,-1)
        err=truth-(base[:M]+dot(X[:M],prior[:M])).reshape(B,R)
        # One Huber reweighting step, starting at the shrinkage target.
        a=abs(err)
        cutoff=.5*np.partition(a,R//2,axis=1)[:,R//2]+eps
        w=W/np.maximum(a,cutoff[:,None])
        w/=w.sum(1,keepdims=True)
        U=mat.transpose(0,2,1)*w[:,None]
        G=U@mat
        diag=np.arange(len(k))
        pen=G[:,diag,diag]+dot(w,err*err)[:,None]/len(k)
        G[:,diag,diag]+=pen*(6/ne[:,None])
        b=solve(G,(U@err[...,None])[...,0])
        adj=prior.copy()
        adj[:M].reshape(B,R,-1)[:]+=b[:,None]
        adj[M:]+=blend(b)
        adj.clip(-.5,1.5,out=adj)
        out=[base+dot(X,f) for f in (keep,D,slow,adj)]
        out.extend((base,V[:,min(2,len(k)-1)]+s,V[:,-1]+s))
        # Short and sustained slopes, each bounded by its observation span.
        for b,i,u,gain in trends:
            v=(c[t]-c[i])/b
            out.append(s+v+(v-(c[i]-c[u])/b)*gain)
        if p>1:
            l=np.minimum(t,p)
            level=(c[t]-c[t-l])/l
            out.extend(F+level)
        return np.array(out)
    cols.extend(candidates(x,y))
    if positive:
        z=np.arcsinh(x/scale)
        ty=z[j[:M]].reshape(B,R)
        cols.extend(inv(candidates(z,ty)))
    P=np.array(cols).T.clip(0 if nonnegative else -3,3)
    errors=P[:M].reshape(B,R,-1)-y[:,:,None]
    loss=(W[:,None,:]@abs(errors))[:,0]
    temp=2+np.sqrt(ne)
    w=((loss.min(1,keepdims=True)+eps)/(loss+eps))**temp[:,None]
    w/=w.sum(1,keepdims=True)
    # Greedy convex combinations under absolute loss.
    for step in (.5,1/3,.25):
        err=errors@w[...,None]
        trial=abs(step*errors+(1-step)*err)
        v=(W[:,None,:]@trial)[:,0]
        better=v.min(1)<dot(W,abs(err[...,0]))
        w[better]*=1-step
        w[better,v.argmin(1)[better]]+=step
    fit=y+(errors@w[...,None])[...,0]
    pts=dot(P[M:],blend(w))
    wide=1+.45/np.sqrt(ne)
    def intervals(e,f,pt):
        i=e.argsort(1)
        rows=np.arange(B)[:,None]
        w=W[rows,i]
        idx=np.searchsorted((2*rows+w.cumsum(1)).ravel(),2*rows+Q)
        a=e[rows,i].ravel()[idx]
        a=(a-a[:,4:5])*wide[:,None]+a[:,4:5]*ne[:,None]/(ne[:,None]+5)
        return np.vstack(((f[:,:,None]+a[:,None]).reshape(M,9),pt[:,None]+blend(a)))
    Z=intervals(y-fit,fit,pts)
    if positive:
        f=np.arcsinh(fit/scale)
        Z=(Z+inv(intervals(ty-f,f,np.arcsinh(pts/scale))))/2
        if nonnegative: Z=Z.clip(0)
    if wave is not None:
        raw=raw[-n:]
        y=raw[j[:M]].reshape(B,R)
        Z=Z[:,4:5]+(Z-Z[:,4:5])*inflate
        Z[:M]+=(raw-x)[j[:M],None]
        Z[M:]+=add
        if positive: Z=Z.clip(0)
    if n>=6*p:
        end=M+p*q
        table=regular(n,H,tail,p,q) if complete else lookup(n,t[:end],j[:end],p,q,valid)
        F,ok=phase(raw,table)
        w=W*ok[:M].reshape(B,R)
        e=y.ravel()[:,None]-Z[:M]
        d=F[:M]-Z[:M]
        # Twice the pinball loss, dropping terms constant across mixtures.
        linear=(d@(1-2*Q)).reshape(B,R)
        scores=[dot(w,abs(e-a*d).sum(1).reshape(B,R)+a*linear) for a in (0,.2,.4,.6,.8)]
        a=np.argmin(scores,axis=0)*.2
        u=M+np.arange(H)%(p*q)
        Z=Z[M:]+(F[u]-Z[M:])*(blend(a)*ok[u])[:,None]
    else:
        Z=Z[M:]
    return Z

def predict(y,H,m,freq):
    """Marginal deciles, ordered from 0.1 through 0.9, by forecast step."""
    y=np.asarray(y,dtype=float)[-8192:]
    i=np.flatnonzero(np.isfinite(y))
    if not len(i): return np.zeros((9,H))
    v=y[i]
    if v.min()==v.max(): return np.full((9,H),v[0])
    factor=max(abs(v.min()),abs(v.max()))
    valid=np.isfinite(y[i[0]:i[-1]+1])
    x=v/factor
    if len(i)!=len(valid):
        x=np.interp(np.arange(i[0],i[-1]+1),i,x)
    out=forecast(x,valid,H,int(m),freq,len(y)-1-i[-1])
    if len(i)<6:
        # Too few one-step errors to resolve the distribution tails.
        out+=(1-len(i)/6)*(np.quantile(x[valid],Q)-out)
    # One exceptional observation cannot establish a decile by itself.
    bound=3*(np.partition(abs(v),-2)[-2]/factor) if len(i)>10 else 3.
    with np.errstate(over='ignore'):
        z=out.T.clip(0 if v.min()>=0 else -bound,bound)*factor
    return np.maximum.accumulate(np.nan_to_num(z,copy=False),axis=0)
