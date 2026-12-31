"""Univariate quantiles. Indices T count observations, h starts at one."""
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len

A = np.arange
E = 1e-14

def prefix(x):
    return np.concatenate(([0.], x.cumsum()))

def table(x,p,k):
    # Entry t sees x[t-p], x[t-2p], ... only.
    n = len(x)
    k = min(k,(n+p-1)//p)
    v = np.concatenate((np.full((k-1)*p,np.inf),x))
    a = np.lib.stride_tricks.sliding_window_view(v,(k-1)*p+1)[:,::p].copy()
    a.sort()
    cut = (k-1)*p
    out = np.zeros(n+p)
    j = k//4
    out[p+cut:] = a[cut:,j:k-j]@np.full(k-2*j,1/(k-2*j))
    a = a[:cut].cumsum(1)
    i = A(cut)
    b = np.minimum(i//p+1,k)
    j = b//4
    out[p:p+cut] = (a[i,b-j-1]-np.where(j,a[i,j-1],0))/(b-2*j)
    return out

def scale(x,p):
    # Phase of x[0] is zero.
    n = len(x)//p
    v = x[:n*p].reshape(n,p)
    u = np.sort(v.T)
    a = abs(v-(u[:,n//2]+u[:,(n-1)//2])*.5).mean(0)
    b = 2*a
    b[1:] += a[:-1]
    b[:-1] += a[1:]
    b[0] += a[-1]
    b[-1] += a[0]
    a = b*.25
    return (n*(a+E)/(a.mean()+E)+4)/(n+4)

def project(d,p,h,T):
    n = int(T[0])
    if n<24:
        return 0
    # Mean size around the normal curve, pooled with four ordinary cycles.
    a = abs(d[:n])
    phase = A(len(d))%p
    i = phase[:n]
    s = (np.bincount(i,a)/(a.mean()+E)+4)/(np.bincount(i)+4)
    z = d/s[phase]
    a = abs(z[:n])
    a.partition(((n-1)//2,n//2))
    b = 6*(a[(n-1)//2]+a[n//2])/2
    if not b:
        return 0
    z = z.clip(-b,b)
    w = 2**A(min(10,n.bit_length()))
    L = next_fast_len(n+h[-1]+w[-1],real=True)
    f = rfft(z[:n],L)
    c = irfft(f.real**2+f.imag**2,L)
    c /= c[0]+E**2
    # Project the observed state once, then correlate with all leads.
    i = A(24)
    u = np.linalg.solve(c[abs(i[:,None]-i)]+.03*np.eye(24),z[T-1-i[:,None]])
    if len(T)==1 and len(h)==h[-1]:
        fast = np.correlate(c[1:h[-1]+24],u[:,0])
    else:
        fast = u.T@c[h+i[:,None]]
    # Sums give the same projection as means after variance scaling.
    C = prefix(c)
    V = prefix(2*C[1:w[-1]+1]-c[0])
    M = (V[w,None]+V[w]-V[abs(w[:,None]-w)])/2
    S = prefix(z)
    u = np.linalg.solve(M+np.diag(.03*V[w]+E),S[T]-S[T-w[:,None]])
    slow = u.T@(C[w[:,None]+h]-C[h])
    return (fast+slow)*.5*s[(T[:,None]+h-1)%p]

def highpass(x):
    r = len(x)//12
    c = prefix(x)
    k = 2*r+1
    a = np.empty_like(x)
    a[r:-r] = (c[k:]-c[:-k])/k
    a[:r] = c[r+1:k]/A(r+1,k)
    a[-r:] = (c[-1]-c[-k:-r-1])/A(2*r,r,-1)
    return x-a

def basis(f,n,out):
    # Separate block and in-block phase to avoid n trigonometric calls.
    k = int(np.ceil(np.sqrt(n)))
    t = (2j*np.pi*f[:,None])*A(k)
    z = (np.exp(k*t)[:,:,None]*np.exp(t)[:,None,:]).reshape(len(f),-1)
    out[::2],out[1::2] = z.real[:,:n],z.imag[:,:n]

def waves(x,end):
    n = len(x)
    y = highpass(x)
    power = y@y
    if power<E*E:
        return
    r = y
    L = next_fast_len(2*n,real=True)
    j = int(np.ceil(10*L/n))
    F = []
    a = np.empty((24,n))
    G = np.zeros((16,16))
    v = np.empty(16)
    for i in range(0,16,2):
        # The FFT only locates a peak. All fits use double precision.
        s = abs(rfft(r.astype('f'),L))
        k = j+s[j:].argmax()
        b = float(s[k+1] if k+1<len(s) else s[k-1])
        l = float(s[k-1])
        shift = .5*(b-l)/max(2*float(s[k])-b-l,E)
        f = min(.5,max(10/n,(k+max(-.5,min(.5,shift)))/L))
        B = a[:i+2]
        D = a[i:i+2]
        basis(np.array([f]),n,D)
        G[i:i+2,:i+2] = D@B.T
        G[:i,i:i+2] = G[i:i+2,:i].T
        v[i:i+2] = D@y
        u = np.linalg.solve(G[:i+2,:i+2]+E*n*np.eye(i+2),v[:i+2])
        e = y-u@B
        if r@r-e@e <= .01*power:
            break
        F.append(f)
        r,coef = e,u
    if not F:
        return
    F = np.array(F)
    t = A(n)*(2*np.pi/n)
    m = 2*len(F)
    B = a[:m]
    J = a[:m+len(F)]
    D = J[m:]
    # Joint Gauss-Newton updates, allowing the amplitudes to move too.
    for i in range(2):
        np.multiply(coef[1::2,None],B[::2],out=D)
        D -= coef[::2,None]*B[1::2]
        D *= t
        M = J@J.T
        step = np.linalg.solve(M+E*max(n,M.max())*np.eye(len(J)),J@r)
        F = (F+step[m:].clip(-.5,.5)/n).clip(10/n,.5)
        if i:
            whole = np.empty((m,end))
            basis(F,end,whole)
            B = whole[:,:n]
        else:
            basis(F,n,B)
        coef = np.linalg.solve(B@B.T+E*n*np.eye(m),B@y)
        if not i:
            r = y-coef@B
    return coef@whole,round(1/F[0])

def spectral(x,P,H):
    n = len(x)
    if n<100:
        return
    t = 2*n//3
    fit = waves(x[:t],n)
    if fit is None:
        return
    a,k = fit
    z = highpass(x)
    y = z[t:]
    loss = abs(y-a[t:]).mean()
    if loss>=.9*abs(y).mean():
        return
    train = highpass(x[:t])
    for p in set(P+[k]):
        if 3*p<=t:
            w = min(t//p,28)
            r = w//4
            v = np.sort(train[-w*p:].reshape(w,p),axis=0)[r:w-r].mean(0)
            if loss>=.9*abs(y-v[A(n-t)%p]).mean():
                return
    full = waves(x,n+H)
    if full:
        return a,full[0]

def periods(freq,m,n):
    f = freq.upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = int(f[:len(f)-len(u)] or 1)
    day = {'S':86400,'T':1440,'MIN':1440,'H':24,'D':1}.get(u)
    if day:
        a = [day,day*7] if day>1 else [7,365]
        if day/k>n/3:
            a.append(day//24)
    else:
        a = [{'W':52,'M':12,'MS':12,'ME':12,'Q':4,'QS':4}.get(u,1)]
    P = []
    for p in [int(m)]+[round(i/k) for i in a]:
        if 1<p<=n and p not in P:
            P.append(p)
    return P

def normal(x,P,T,h,spec,grid):
    n = len(x)
    R = np.zeros((len(T),len(h)))
    ok = T>n
    usable = sorted([p for p in P if 3*p<=n][:2])
    # For the spectral branch, score only beyond the discovery window.
    if spec:
        cut = 2*n//3
        ok = T>=cut
        for B,a in ((ok&(T<n),spec[0]),(T==n,spec[1])):
            t = T[B]
            if len(t):
                d = x-a[:n]
                w = t//6
                S = prefix(d)
                level = (S[t]-S[t-w])/w
                idx = t[:,None]+h-1
                R[B] = a[idx.clip(max=len(a)-1)]+level[:,None]
                j = A(n)
                left = (j-max(1,t[0]//6)).clip(0)
                dev = d-(S[j]-S[left])/(j-left).clip(1)
                p = usable[0] if usable and t[0]>=3*usable[0] else 1
                R[B] += project(dev[1:],p,h,t-1)
        return R,ok,.9
    if usable:
        p = usable[0]
        ok = T>=3*p
        t = T[ok]
        a = table(x,p,28)
        d = x[p:]-a[p:n]
        r = a[t[:,None]+(h-1)%p]
        if len(usable)==2:
            q = usable[1]
            b = table(d,q,8)
            y = b[:n-p]
            g = (prefix(y*d)/(prefix(y*y)+E**2)).clip(0,1)
            g[:3*q-p] = 0
            r += b[t[:,None]-p+(h-1)%q]*g[t-p,None]
            d -= g[:-1]*y
        # Freeze covariance at the first eligible replay, refit at n.
        v = t[:-1]-p
        v = v[v>=24]
        if len(v):
            r[-1-len(v):-1,grid-1] += project(d,p,grid,v)
        r[-1:] += project(d,p,h,t[-1:]-p)
        R[ok] = r
    return R,ok,.5

def candidates(x,T,I,h,P):
    S = prefix(x)
    def mean(k):
        w = np.minimum(k,T)
        return ((S[T]-S[T-w])/w)[I]
    t = T[I]
    z = x[t-1]
    p = P[0] if P else 1
    avg = mean(max(48,2*p))
    v = T[:,None]-1-A(min(32,len(x)))
    a = np.sort(np.where(v>=0,x[v],np.inf))
    j = np.minimum(T,32)
    i = A(len(T))
    med = .5*(a[i,j//2]+a[i,(j-1)//2])[I]
    C = [z,mean(4),mean(24),avg,med]
    k = np.maximum(1,np.minimum(T//2,max(4,min(64,p))))
    y = mean(k)
    slope = 2*(y-mean(2*k))/k[I]
    w = k[I]
    trend = w*(1-np.exp(-h/(2*w)))
    C.extend([y+slope*(2*trend+(w-1)/2), z+trend*slope])
    # A longer trend candidate for series that drift over many cycles.
    k = np.maximum(1,np.minimum(T//2,max(8,2*p,h[-1])))
    y = mean(k)
    slope = 2*(y-mean(2*k))/k[I]
    C.append(y+slope*((k[I]-1)/2+np.minimum(h,k[I])))
    for p in P:
        j = t-p+(h-1)%p
        last = np.where(t>=p,x[j],avg)
        a = x.copy()
        for i in range(1,4):
            a[i*p:] += x[:-i*p]
        b = np.where(t>=p,a[j]/(1+j//p).clip(1,4),avg)
        adj = mean(p)-mean(p*(T//p).clip(1,4))
        C.extend([last,b,b+adj])
    return np.array(C)

def combine(X,R,ok,share,I,H,W,Y,g):
    # W has one row per lead band, one column per replay error
    e = X[:,:-H]-Y
    loss = abs(e)
    err = loss@W.T
    best = err.min(0)
    gap = best-W@loss.min(0)
    temp = .08*err.mean(0)+.25*gap+E
    u = np.exp((best-err)/temp)
    u /= u.sum(0)
    def blend():
        return np.einsum('ij,ji->j',X,u.T[g])
    for _ in range(2):
        grad = e@(W*np.sign(blend()[:-H]-Y)).T
        u *= np.exp(((grad.min(0)-grad)/temp*.5).clip(-30,0))
        u /= u.sum(0)
    f = blend()
    if ok[-1]:
        v = W*ok[I[:-H]]
        b = v@abs(f[:-H]-Y)
        c = v@abs(R[:-H]-Y)
        wt = np.array([np.bincount(I[:-H],a,minlength=len(ok)) for a in v])
        ne = wt.sum(1)**2/((wt*wt).sum(1)+E)
        veto = 1.15+2/np.sqrt(ne.clip(1))
        alpha = share*((veto-(c+E)/(b+E))/.4).clip(0,1)
        f += alpha[g]*ok[I]*(R-f)
    return f

def intervals(x,P,T,I,h,F,W,Y,g,H):
    n = len(x)
    d = prefix(abs(np.diff(x)))
    w = np.minimum(32,T-1)
    vol = (d[T-1]-d[T-1-w]+4*d[-1]/n)/(w+4)
    Z = [np.log(vol+E)[I],np.log(abs(F)+.1*abs(x).mean()+E)]
    for p in P:
        if n>=4*p:
            Z.append(np.log(scale(x,p))[(T[I]+h-1)%p])
    Z = np.array(Z)
    Z -= Z.mean(1,keepdims=True)
    Z = Z.clip(-3,3)
    e = Y-F[:-H]
    target = abs(e)/((W@abs(e))[g[:-H]]+E)
    a = Z[:,:-H]
    b = a*W.mean(0)
    beta = np.linalg.solve(b@a.T+.12*np.eye(len(Z)),b@(target.clip(max=4)-1))
    s = np.exp((beta.clip(0,1)@Z).clip(-2,2))
    e /= s[:-H]
    q = A(1,10)/10
    def quantile(y,v):
        j = np.flatnonzero(v)
        i = j[y[j].argsort()]
        a = v[i]
        return np.interp(q,a.cumsum()-.5*a,y[i])
    # Pool standardized shapes while retaining each band's error scale.
    width = W@abs(e)
    pool = quantile(e/(width[g[:-H]]+E),W.mean(0))
    vals = []
    for v,a in zip(W,width):
        strength = 8*(v@v)
        vals.append((quantile(e,v)+strength*a*pool)/(1+strength))
    centers = W@h[:-H]
    offset = np.array([np.interp(h[-H:],centers,y) for y in np.array(vals).T])
    offset[:4] = np.minimum(offset[:4],0)
    offset[4] = 0
    offset[5:] = np.maximum(offset[5:],0)
    return F[-H:]+offset*s[-H:]

def predict(y,H,m,freq):
    """Return rows for probabilities 0.1 through 0.9."""
    valid = np.isfinite(y)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return np.zeros((9,H))
    y = y[ids[0]:]
    valid = valid[ids[0]:]
    if not valid.all():
        y = y[np.maximum.accumulate(np.where(valid,A(len(y)),0))]
    n = len(y)
    lo,hi = y.min(),y.max()
    if lo==hi:
        return np.full((9,H),lo,dtype=float)
    unit = max(abs(lo),hi)
    # Guard against a single reading dwarfing even the runner-up.
    second = float(np.partition(abs(y),-2)[-2])
    if second and unit>64*second:
        unit = 64*second
        y = y.clip(-unit,unit)
    x = y/unit
    if lo>=0:
        x = np.sqrt(x)
    P = periods(freq,m,n)
    span = min(2*n//3,max(64,4*H))
    T = n-np.unique(np.r_[0,1,np.linspace(0,1,17)**1.4*span].round().astype(int))[::-1]
    h = A(1,H+1)
    spec = spectral(x,P,H)
    cuts = [i for i in (0,2,8,32,128,512) if i<H]+[H]
    grid = np.concatenate([np.linspace(l+1,r,min(20,r-l)).round().astype(int)
                           for l,r in zip(cuts,cuts[1:])])
    R,ok,share = normal(x,P,T,h,spec,grid)
    j = T[:-1,None]+grid-1
    mask = j<n
    mask &= valid[j.clip(max=n-1)]
    if not mask.any():
        mask = j<n
    Y = x[j[mask]]
    i,k = np.nonzero(mask)
    # Pack scored (origin, lead) pairs first, all future leads last.
    I = np.concatenate((i,np.full(H,len(T)-1)))
    h = np.concatenate((grid[k],h))
    R = R[I,h-1]
    g = np.searchsorted(cuts[1:],h)
    groups = np.unique(g[:-H])
    W = (groups[:,None]==g[:-H])*np.exp(2*(T[i]-n)/span)
    W /= W.sum(1,keepdims=True)
    g = np.maximum(0,groups.searchsorted(g,side='right')-1)
    X = candidates(x,T,I,h,P)
    F = combine(X,R,ok,share,I,H,W,Y,g)
    # Bound extrapolation by one historical range on either side.
    a,b = x.min(),x.max()
    lower = max(0,2*a-b) if lo>=0 else 2*a-b
    F = F.clip(lower,2*b-a)
    out = intervals(x,P,T,I,h,F,W,Y,g,H).clip(lower,2*b-a)
    if lo>=0:
        out = out**2
    with np.errstate(over='ignore'):
        return np.nan_to_num(out*unit)
