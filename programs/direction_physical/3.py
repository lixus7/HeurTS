import numpy as np
from scipy.fft import rfft, irfft, next_fast_len

eps = 1e-14
ar = np.arange
clip = np.clip
cat = np.concatenate
cs = lambda x: cat(([0.], np.cumsum(x)))
win = np.lib.stride_tricks.sliding_window_view


def periods(freq, m, n):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    step = int(f[:len(f)-len(u)] or 1) or 1
    day = dict(S=86400, T=1440, MIN=1440, H=24, D=1).get(u,0)/step
    if day:
        a = [round(day), round(day*7)]
        if day <= 1:
            a.append(round(365*day))
    else:
        a = [round(dict(W=52,M=12,MS=12,ME=12,Q=4,QS=4,QE=4).get(u,0)/step)]
    return sorted({int(k) for k in [m]+a if 1 < k <= n//3})


def table(x,p,k):
    # Entry t uses t-p, t-2p, ... only.
    n = len(x)
    k = min(k,(n+p-1)//p)
    z = cat((np.full((k-1)*p,np.finfo(float).max),x))
    a = np.ascontiguousarray(win(z,(k-1)*p+1)[:,::p])
    a.sort()
    # For partial histories the same trimming mask serves a whole cycle.
    r = (k-1)*p
    j = ar(1,k)[:,None]
    d = j//4
    i = ar(k)
    mask = ((i>=d) & (i<j-d))/(j-2*d)
    v = np.empty(n+p)
    v[:p] = 0
    v[p:p+r] = np.einsum('ijk,ik->ij',a[:r].reshape(k-1,p,k),mask).ravel()
    v[p+r:] = a[r:,k//4:k-k//4].mean(1)
    return v


def project(d,p,o,h,tail=0):
    n = len(d)
    h = np.minimum(h,n)
    i = ar(n)%p
    s = (np.bincount(i,abs(d))+4*abs(d).mean())/(np.bincount(i)+4)+eps
    z = d/s[i]
    b = 6*np.median(abs(z))
    if b==0:
        return np.zeros(len(o))
    z = clip(z,-b,b)
    L = next_fast_len(2*n,real=True)
    end = h.max()+512
    a = irfft(abs(rfft(z,L))**2,L)[:min(n,end)]
    a = cat((a/(a[0]+eps),np.zeros(end-len(a))))
    # Covariances of nested sums from Var(S_i - S_j).
    V = cs(2*np.cumsum(a[:512])-a[0])
    S = cs(a)
    Z = cs(z)
    # All future leads use one feature vector at the final origin.
    stop = len(o)-tail
    origins = o
    o = o[:stop+1]
    ans = np.zeros(len(h))
    for slow in (False,True):
        if slow:
            k = 2**ar(min(10,n.bit_length()))
            C = (V[k,None]+V[k]-V[abs(k[:,None]-k)])/(2*k[:,None]*k)
            B = (S[ar(1,h.max()+1)[:,None]+k]-S[1:h.max()+1,None])/k
            F = (Z[o,None]-Z[np.maximum(o[:,None]-k,0)])/k
        else:
            k = ar(24)
            C = a[abs(k[:,None]-k)]
            B = win(a[1:h.max()+24],24)
            F = win(z,24)[np.maximum(o-24,0),::-1]
        C.flat[::len(k)+1] += .025*C.diagonal()+eps
        W = np.ascontiguousarray(B)@np.linalg.inv(C)
        if stop:
            ans[:stop] += np.einsum('ij,ij->i',F[:stop],W[h[:stop]-1])
        if tail:
            ans[stop:] += (W@F[-1])[h[stop:]-1]
    return ans*.5*s[(origins+h-1)%p]


def waves(f,n):
    # Unit complex rotation, one pair of rows per frequency.
    z = np.full(n,np.exp(2j*np.pi*f))
    z[0] = 1
    z.cumprod(out=z)
    return z.real,z.imag


def detrend(x,r):
    t = ar(len(x))
    l,u = np.maximum(t-r,0), np.minimum(t+r+1,len(x))
    s = cs(x)
    return x-(s[u]-s[l])/(u-l)


def spectrum(x,H):
    n = len(x)
    y = detrend(x,n//12)
    E = y@y
    e,R = E,y
    L = next_fast_len(3*n,real=True)
    A = np.empty((16,n))
    G = np.empty((16,16))
    rhs = np.empty(16)
    f = []
    def fit(k,start=0):
        # Only the last cosine/sine pair changes during forward selection.
        m = 2*k
        M = A[:m]
        G[start:m,:m] = M[start:]@M.T
        G[:start,start:m] = G[start:m,:start].T
        G[start:m,start:m].flat[::m-start+1] += 1e-9*n
        rhs[start:m] = M[start:]@y
        c = np.linalg.solve(G[:m,:m],rhs[:m])
        return c,y-c@M
    for j in range(8):
        P = abs(rfft(R,L))
        i = int(np.ceil(10*L/n))
        i += P[i:].argmax()
        d = 0
        if i+1 < len(P):
            a,b,g = P[i-1:i+2]
            d = clip((g-a)/(2*max(eps,2*b-g-a)),-.5,.5)
        w = max(10/n,(i+d)/L)
        A[2*j:2*j+2] = waves(w,n)
        c,z = fit(j+1,2*j)
        v = z@z
        if e-v < .01*E or E == 0:
            break
        f.append(w)
        beta,e,R = c,v,z
    if not f:
        return None
    k = len(f)
    t = (ar(n)-(n-1)/2)*(2*np.pi/n)
    for _ in range(2):
        for j in range(k):
            a,b = A[2*j:2*j+2]
            D = (beta[2*j+1]*a-beta[2*j]*b)*t
            f[j] = clip(f[j]+clip((D@R)/(D@D+eps),-.25,.25)/n,10/n,.5)
            A[2*j:2*j+2] = waves(f[j],n)
        beta,R = fit(k)
    curve = beta@A[:2*k]
    ext = np.zeros(H)
    for j,w in enumerate(f):
        a,b = waves(w,H)
        c = (beta[2*j]-1j*beta[2*j+1])*np.exp(2j*np.pi*n*w)
        ext += c.real*a-c.imag*b
    return cat((curve,ext)),round(1/f[0])


def harmonic(x,H,ps):
    n = len(x)
    if n < 100:
        return
    k = 2*n//3
    train = spectrum(x[:k],n-k)
    if train is None:
        return
    y,p = train
    test = detrend(x,k//12)[k:]
    ref = abs(test).mean()
    z = detrend(x[:k],k//12)
    for q in set(ps+[p]):
        if 3*q<=k:
            fold = z[-(k//q)*q:].reshape(-1,q).mean(0)
            ref = min(ref,abs(test-np.resize(fold,n-k)).mean())
    if abs(test-y[k:]).mean() < .9*ref:
        full = spectrum(x,H)
        if full is not None:
            return y,full[0],k


def normal(x,ps,spec,o,h,H):
    n = len(x)
    p = ps[0] if ps else 1
    if spec is not None:
        y,f,k = spec
        # Restore a trailing local intercept after removing the waves.
        def level(a):
            j = ar(len(a)+1)
            i = np.maximum(j-len(a)//6,0)
            s = cs(a)
            return (s[j]-s[i])/np.maximum(j-i,1)
        d = x-y
        l = level(d)
        v = y[o[:-H]+h[:-H]-1]+l[o[:-H]]
        v += project(d-l[:-1],p,o[:-H],h[:-H])
        d = x-f[:n]
        l = level(d)
        z = f[-H:]+l[-1]+project(d-l[:-1],p,o[-H:],h[-H:],H)
        return cat((v,z))
    # At a replay origin o only the first unseen cycle has a known table.
    a = table(x,p,28)
    d = x-a[:n]
    d[:p] = 0
    v = a[o+(h-1)%p]
    if len(ps)>1:
        q = ps[1]
        b = cat((np.zeros(p),table(d[p:],q,8)))
        z = b[:n]
        c = clip(cs(d*z)/(cs(z*z)+eps),0,1)
        c[:3*q] = 0
        v += c[o]*b[o+(h-1)%q]
        d -= c[:n]*z
    if n-p>=24:
        v += project(d[p:],p,o-p,h,H)*(o>=p+24)
    return v


def candidates(x,o,h,ps):
    s = cs(x)
    def avg(t,k):
        return (s[t]-s[t-k])/k
    last = x[o-1]
    k = np.minimum(o,32)
    slow = avg(o,k)
    fast = avg(o,np.minimum(o,4))
    A = [last,fast,slow]
    if len(x)>=9:
        med = np.sort(win(x,9)[np.maximum(o-9,0)])[:,4]
        A.append(np.where(o>=9,med,slow))
    for width in (32,np.maximum(4,h)):
        w = np.maximum(1,np.minimum(width,o//2))
        level = avg(o,w)
        slope = level-avg(np.maximum(o-w,w),w)
        A.append(level+slope*((w-1)/(2*w)-2*np.expm1(-h/(2*w))))
    for p in ps:
        j = o+(h-1)%p-p
        prev = x[j]
        c = np.minimum(o//p,4)
        typ = prev.copy()
        for i in range(1,4):
            typ += x[np.maximum(j-i*p,0)]*(c>i)
        typ /= c
        now = avg(o,p)
        base = avg(o,c*p)
        shift = now-base
        drift = now-avg(np.maximum(o-p,p),p)
        A.extend([prev,typ,typ+shift,typ+shift-drift*np.expm1(-h/p)])
        r = min(24,max(1,p//4))
        gap = avg(o,r)-avg(np.maximum(o-p,r),r)
        A.append(typ+shift+(gap-drift)*np.exp(-h/p))
    return np.array(A)


def volatility(x,o,t,mu,p):
    n = len(x)
    s = cs(abs(np.diff(x)))
    r = np.minimum(24,o-1)
    vol = (s[o-1]-s[o-1-r]+4*s[-1]/n)/(r+4)
    phase = np.ones(p)
    if p>1 and n>=4*p:
        k = n//p
        z = x[-k*p:].reshape(k,p)
        a = abs(z-np.median(z,axis=0)).mean(0)
        a = (np.roll(a,1)+2*a+np.roll(a,-1))/4
        phase = (k*np.roll(a,n%p)/(a.mean()+eps)+4)/(k+4)
    level = abs(mu)
    return np.log(np.array([vol+.25*vol.mean()+eps,level+.25*level.mean()+eps,phase[t%p]]))


def quantiles(err,w,F,mix):
    # Pool within-band contrasts to estimate relative dispersion.
    B,K = err.shape
    X = F[:,:B*K].reshape(3,B,K)
    X = X-(X*w).sum(2,keepdims=True)
    a = abs(err)
    Y = np.minimum(a/((a*w).sum(1,keepdims=True)+eps),4)-1
    Z = (X*w).reshape(3,-1)
    G = Z@X.reshape(3,-1).T
    beta = clip(np.linalg.solve(G+.05*B*np.eye(3),Z@Y.ravel()),0,1)
    scale = np.exp(beta@F)
    z = err/scale[:B*K].reshape(B,K)
    q = []
    for row,v in zip(z,w):
        i = row.argsort()
        u = v[i]
        q.append(np.interp(ar(1,10)/10,np.cumsum(u)-u/2,row[i]))
    q = np.array(q).T
    q[:4] = np.minimum(q[:4],0)
    q[4] = 0
    q[5:] = np.maximum(q[5:],0)
    return (q@mix)*scale[B*K:]


def forecast(x,H,m,freq,valid,positive,gap):
    n = len(x)
    ps = periods(freq,m,n)
    p = ps[0] if ps else 1
    spec = harmonic(x,H+gap,ps)
    start = max(n//4,min(n//2,3*p),max(ps,default=1))
    if spec is not None:
        start = spec[2]
    # Stratify by lead time and spread targets over the available history.
    limit = min(H+gap,max(1,2*(n-start)//3))
    lo = cat(([1],2*3**ar(1+int(np.log(limit)/np.log(3)))))
    lo = lo[lo<=limit]
    hi = cat((lo[1:]-1,[limit]))
    B = len(lo)
    K = min(160,4*n)
    # Golden-ratio offsets separate lead sampling from the target grid.
    j = ar(K)+.5
    lag = lo[:,None]+((j*((5**.5-1)/2)%1)*(hi-lo+1)[:,None]).astype(int)
    orig = start+((n-start+1-lag)*(j/K)).astype(int)
    if not valid.all():
        # Stratify over observed targets, even across long gaps.
        obs = np.flatnonzero(valid)
        first = np.searchsorted(obs,start+lag-1)
        orig = obs[first+((len(obs)-first)*(j/K)).astype(int)]-lag+1
    future = ar(1,H+1)+gap
    o = cat((orig.ravel(),np.full(H,n)))
    h = cat((lag.ravel(),future))
    t = o+h-1
    idx = t[:-H].reshape(B,K)
    target = x[idx]
    steps = (lo+hi)/2
    w = np.exp(2*(idx-n+1)/(n-start))
    w /= w.sum(1,keepdims=True)
    size = np.minimum(1/(w*w).sum(1),valid[start:].sum()/steps)

    A = candidates(x,o,h,ps)
    if positive:
        np.maximum(A,0,out=A)
    # The same candidate matrix covers both replay and future origins.
    D = A[:,:-H].reshape(-1,B,K)
    loss = (abs(D-target)*w).sum(2)
    score = (loss.min(0)+eps)/(loss+eps)
    weights = score**(2+6*size/(size+16))
    weights /= weights.sum(0)
    mid = (D*weights[:,:,None]).sum(0)
    u,b = np.log(future),np.log(steps)
    mix = np.array([np.interp(u,b,r) for r in np.eye(B)])
    pred = np.einsum('ij,ij->j',A[:,-H:],weights@mix)
    # Weighted residual median is the MAE-optimal intercept.
    bias = np.empty(B)
    for i,(e,v) in enumerate(zip(target-mid,w)):
        j = e.argsort()
        bias[i] = e[j[np.searchsorted(v[j].cumsum(),.5)]]
    bias *= size/(size+16)
    mid += bias[:,None]
    pred += bias@mix
    if positive:
        np.maximum(mid,0,out=mid)
        np.maximum(pred,0,out=pred)
    if ps or spec is not None:
        curve = normal(x,ps,spec,o,h,H)
        if positive:
            np.maximum(curve,0,out=curve)
        z = curve[:-H].reshape(B,K)
        r = w*(orig>=3*p) if spec is None else w
        mass = r.sum(1)
        ratio = (r*abs(z-target)).sum(1)/((r*abs(mid-target)).sum(1)+eps)
        share = (.5 if spec is None else .9)*clip((1.15+2/np.sqrt(size*mass+eps)-ratio)/.4,0,1)
        mid += share[:,None]*(z-mid)
        pred += share[np.searchsorted(lo,future,'right')-1]*(curve[-H:]-pred)
    F = volatility(x,o,t,cat((mid.ravel(),pred)),p)
    return pred+quantiles(target-mid,w,F,mix)


def predict(y,H,m,freq):
    """Return deciles in ascending order, with forecast lead on axis 1."""
    x = np.asarray(y,dtype=float)
    good = np.isfinite(x)
    obs = np.flatnonzero(good)
    if not obs.size:
        return np.zeros((9,H))
    gap = len(x)-1-obs[-1]
    bounds = slice(obs[0],obs[-1]+1)
    x,good = x[bounds],good[bounds]
    raw = x if good.all() else x[good]
    low,high = raw.min(),raw.max()
    if high == low:
        return np.full((9,H),low)
    positive = low>=0
    with np.errstate(all='ignore'):
        # Normalize before any sums. Keep a lone extreme out of the scale.
        scale = max(abs(low),abs(high))
        if positive:
            x = np.sqrt(x/scale)
        else:
            x = x/scale
        if obs.size>=9:
            a,b = np.partition(x if good.all() else x[good],[1,-2])[[1,-2]]
            if b>a:
                x = clip(x,a-6*(b-a),b+6*(b-a))
        if not good.all():
            x = x[np.maximum.accumulate(ar(len(x))*good)]
        unit = np.max(abs(x))
        x /= unit
        q = forecast(x,H,m,freq,good,positive,gap)
        span = x.max()-x.min()
        q = clip(q,x.min()-span,x.max()+span)*unit
        if positive:
            q = np.maximum(q,0)**2
        return np.maximum.accumulate(np.nan_to_num(q*scale),axis=0)
