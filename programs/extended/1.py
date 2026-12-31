"""Nine marginal deciles from a forecast panel and a structural model."""
from functools import lru_cache
import numpy as np


def _acf(x):
    z = x-x.mean()
    a = np.fft.rfft(z,1 << (2*len(z)-1).bit_length())
    r = np.fft.irfft(a.real**2 + a.imag**2)[:len(z)]
    r /= r[0] + 1e-15
    return r


def _cycles(x, m, freq, structure=False):
    n = x.size
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    day = {'S':86400, 'SEC':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}.get(unit)
    if day:
        cal = [day, 7*day, 365*day]
    else:
        cal = [{'B':5, 'W':52, 'M':12, 'MS':12, 'ME':12, 'Q':4, 'QE':4}.get(unit, 1)]
    cal = [round(p/step) for p in cal]
    if structure:
        return sorted({p for p in cal+[m] if 1<p<=n//2})[:2]
    periods = [m] if 1 < m and 4*m <= 3*n else []
    candidates = [p for p in cal if 1 < p <= n//2 and p != m]
    r = None
    if n >= 24:
        r = _acf(x)
        candidates = [p for p in candidates if r[p] > max(.08,1.5/np.sqrt(n))]
        j = np.arange(2, n//3+1)
        contrast = r[j] - (r[j//2] + r[j+j//2])*.5
        score = r[j] + .5*contrast
        score[(r[j] < r[j-1]) | (r[j] <= r[j+1]) | (j == m)] = -1
        i = score.argmax()
        if score[i] > max(.28, 3/np.sqrt(n)) and contrast[i] > .12:
            candidates.append(int(j[i]))
        candidates.sort(key=lambda p: r[p] + .5*(r[p]-r[p//2]) + .18*(p in cal),
                        reverse=True)
    for p in candidates:
        if p not in periods and len(periods) < 2:
            periods.append(p)
    return periods, r


def _ar(x, periods, origins, leads, i, j, future, acf):
    def project(t, h, c):
        n = len(c)
        lags = list(range(min(12,n//6)))
        for p in periods:
            lags.extend([p-1,p,p+1,2*p,3*p,7*p])
        lags = np.array(sorted({p for p in lags if p < n*.8}))
        gram = c[np.abs(lags[:,None]-lags)]
        gram.flat[::lags.size+1] += .005 + .5*lags.size/n
        mu = x[:n].mean()
        B = c[np.minimum(h[:,None]+lags,n-1)]
        Z = x[t-1-lags[:,None]]-mu
        if len(h)<len(t):
            return mu + np.linalg.solve(gram,B.T).T @ Z
        coef = np.linalg.solve(gram,Z)
        return mu + B @ coef

    back = project(origins[:-1],leads,_acf(x[:origins[0]]))
    fwd = project(origins[-1:],future,acf)
    return np.concatenate((back[i,j],fwd[:,0]))


def _models(x, t, h, periods, H):
    n = len(x)
    cs = np.concatenate(([0.], x.cumsum()))

    def avg(w):
        return (cs[t]-cs[t-w])/w

    base = max(8, H, periods[0] if periods else 1)
    slow = avg(np.minimum(t, 4*base))
    last = x[t-1]
    models = [last, avg(np.minimum(t,5)), avg(np.minimum(t,base)), slow]
    for span in (max(2,round(np.sqrt(H))), base):
        w = np.minimum(span, t//2)
        end = avg(w)
        slope = 2*(end-avg(2*w))
        models.append(end + slope*((w-1)/(2*w) - 2*np.expm1(-h/(2*w))))

    models.append(last - slope*np.expm1(-h/(2*w)))

    for p in periods:
        pad = np.zeros((2+n//p,p))
        pad[1:].ravel()[:n] = x
        np.cumsum(pad, axis=0, out=pad)
        ps = pad.ravel()
        enough = t >= p
        cycles = np.maximum(1,t//p)
        ahead, phase = np.divmod(h-1,p)
        end = t + phase
        level = avg(np.minimum(p,t))
        for k in (1,4,24):
            count = np.minimum(k,cycles)
            wave = (ps[end]-ps[end-count*p])/count
            models.append(np.where(enough,wave,slow))
            if k == 4:
                profile = wave - avg(np.minimum(t,count*p))
                prev = np.minimum(k,np.maximum(1,(t-1)//p))
                prior = (ps[t-1]-ps[np.maximum(0,t-1-prev*p)])/prev
                shifted = wave + last - prior
        adj = level + profile
        models.append(np.where(t > p,shifted,last))
        models.append(np.where(enough,adj,slow))
        u = min(4,max(1,base//p))
        k = np.minimum(u,cycles//2).clip(1)
        w = np.minimum(k*p,t//2)
        delta = 2*(avg(w)-avg(2*w))/k
        trend = -2*k*np.expm1(-(1+ahead)/(2*k))*delta
        models.append(np.where(t >= 2*p,adj+trend,models[-1]))
    return models


def _weights(errors, bins, centres, n):
    trust = np.sqrt(np.minimum(1., n/(12*centres)))
    d = len(errors)
    gram = np.empty((len(bins), d, d))
    root = np.empty((len(bins), d))
    loss = np.abs(errors)
    scales = loss.mean(axis=0)
    for i, section in enumerate(bins):
        scale = scales[section]
        obs = 1/np.maximum(scale, 4*scale.mean()+1e-12)
        obs /= obs.sum()
        mae = loss[:,section] @ obs + 1e-10
        best = mae.min()
        prior = (best/mae)**(2+5*trust[i])
        prior /= prior.sum()
        e = errors[:,section]/best
        r = obs/np.maximum(.15, np.abs(prior @ e))
        root[i] = np.sqrt(prior)
        e *= root[i,:,None]
        gram[i] = (e*r) @ e.T
        gram[i].flat[::d+1] += .035+.22*(1-trust[i])
    v = root*np.linalg.solve(gram, root[:,:,None])[:,:,0].clip(0)
    return v/v.sum(axis=1,keepdims=True)


_Q = np.arange(1,10)/10


def _intervals(pred, target, future, lead, n, atom, width, fw):
    # Carry the original interval alongside its phase-adjusted version.
    # The centre and the distant level must be independent of width.
    error = target-pred
    raw = error
    ix = np.rint(_Q*(len(raw)-1)).astype(int)
    ref = np.sort(raw)[ix]
    mid = ref[4]
    before = future+(ref-mid*(lead/(lead+.18*n)))[:,None]
    error = mid+(error-mid)/width
    q = np.sort(error)[ix]
    q -= q[4]*(lead/(lead+.18*n))
    out = future + q[:,None]
    if atom:
        mass = np.mean(target == 0)
    if len(error) >= 96:
        order = np.argsort(pred)
        parts = order[:len(order)//4*4].reshape(4,-1)
        centres = pred[parts].mean(axis=1)
        span = centres[-1]-centres[0]
        if span > 1e-9:
            at = np.rint(_Q*(parts.shape[1]-1)).astype(int)
            local = np.sort(error[parts],axis=1)[:,at].T
            loc = np.sort(raw[parts],axis=1)[:,at].T
            mix = .8*span/(span + ref[-1]-ref[0]+1e-10)*min(1., n/(16*lead))
            # Interpolate all nine local error curves together.
            x = np.interp(future,centres,np.arange(4))
            j = np.minimum(2,x.astype(int))
            before += mix*(future+loc[:,j]+(x-j)*(loc[:,j+1]-loc[:,j])-before)
            out += mix*(local[:,j]+(x-j)*(local[:,j+1]-local[:,j])-q[:,None])
            if atom:
                rates = np.mean(target[parts] == 0, axis=1)
                mass = np.interp(future,centres,rates)
    out = before[4]+(out-out[4])*fw
    if atom:
        zeros = np.sort(pred[target == 0])
        if zeros.size:
            limit = zeros[int(.9*(zeros.size-1))]
            out[(_Q[:,None] <= mass) & (future <= limit+1e-10)] = 0.
    return before,out


def _basis(f, u):
    z = 2*np.pi*np.outer(f, u)
    return np.concatenate((np.cos(z),np.sin(z)))


def _ls(B, y, ridge):
    G = B @ B.T
    G.flat[::len(G)+1] += ridge*np.diag(G) + 1e-12
    return np.linalg.solve(G, B @ y)


def _smooth(x):
    n = len(x)
    w = max(4, n//12)
    i = np.arange(n)
    a, b = np.maximum(0, i-w), np.minimum(n, i+w+1)
    c = _sum(x)
    return (c[b]-c[a])/(b-a)


def _tones(d, share):
    n = len(d)
    u = np.arange(n)-n/2
    N = 1 << (4*n-1).bit_length()
    lo = -(-10*N//n)
    win = np.hanning(n)
    f, r, B = np.zeros(0), d, np.zeros((0, n))
    total = old = d @ d
    for _ in range(8):
        a = abs(np.fft.rfft(r*win, N))**2
        a[:lo] = 0
        j = int(a[:-1].argmax())
        if j <= lo:
            break
        l = np.log(a[j-1:j+2]+1e-30)
        s = np.clip(.5*(l[0]-l[2])/(l[0]-2*l[1]+l[2]-1e-12), -.5, .5)
        g = np.append(f,(j+s)/N)
        B = np.concatenate((B,_basis(g[-1:],u)))
        if not len(f):
            proj = B@d
            if 2*(proj@proj) < share*total*(n-1/np.sin(2*np.pi*g[0])):
                break
        q = d - _ls(B, d, .002) @ B
        if old - q @ q < share*total:
            break
        f, r, old = g, q, q @ q
    k = len(f)
    if not k:
        return None
    for _ in range(2):
        B = _basis(f, u)
        c = _ls(B, d, .002)
        slope = 2*np.pi*u*(c[k:, None]*B[:k] - c[:k, None]*B[k:])
        step = _ls(np.concatenate((B,slope)), d - c @ B, .01)[2*k:]
        f = f + step.clip(-.3/n, .3/n)
    c = _ls(_basis(f, u), d, .002)
    return lambda i: c @ _basis(f, i-n/2)


def _periodic(x, P):
    n = len(x)
    m = 2*n//3
    if n < 100:
        return None
    d = x - _smooth(x)
    z = _tones(d[:m], .01)
    if z is None:
        return None
    i = np.arange(m, n)

    def miss(g):
        e = d[m:]-g
        return abs(e-e.mean()).mean()

    best = miss(0*i)
    for p in P:
        k = min(m//p, 14)
        if k > 2:
            best = min(best, miss(d[m-k*p:m].reshape(k, p).mean(0)[(i-m) % p]))
    return _tones(d, .01) if miss(z(i)) < .9*best else None


@lru_cache(8)
def _table(n, T, skip):
    s = [1]
    while s[-1]*2 <= n//5: s.append(s[-1]*2)
    if n//3 > 1.4*s[-1]: s.append(n//3)
    W = [1]
    while W[-1]*3 <= max(1, n*2//5): W.append(W[-1]*3)
    s = np.array(s); W = np.array(W+([n] if W[-1] < n else [])); L = np.arange(n+T+2.)
    tau = [t for t in (2., 8., 32., 128., 512., 2048.) if t <= max(2, n/5)]
    h = L/np.array(tau)[:,None]
    exp = np.exp(-h)
    C = np.vstack((L==0,exp,(1+h)*exp,-.5*L))
    P = np.zeros((len(C),len(L)+1))
    P[:,1:] = C.cumsum(1)
    v = np.zeros((len(C),n+1))
    v[:,1:] = (2*P[:,1:n+1]-C[:,:1]).cumsum(1)
    A = ((4*v[:, s]-v[:, 2*s])/(2*s*s)).T; I, J = W[:, None], W[None]
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(skip+1, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T, skip):
    n = len(z); s, W, A, Kd, Xd = _table(n, T, skip); c = _sum(z)
    g = np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]); w = 1/(g+.01*g.max()+1e-12)
    D = A*w[:, None]; nr = np.sqrt((D*D).sum(0))+1e-12; D = D/nr; G = D.T@D; b = D.T@(g*w); e = .03*np.eye(len(G))
    on = (np.linalg.solve(G+e, b) > 0)*1.; q = np.maximum(np.linalg.solve(G*on*on[:, None]+e, b*on), 0)/nr
    Kq = (q@Kd.reshape(len(q),-1)).reshape(Kd.shape[1:])
    Kq.flat[::len(Kq)+1] += 1e-5*Kq[0,0]+1e-10
    m = (c[-1]-c[n-W])/W
    B = np.linalg.solve(Kq.T,m[:-1]-m[-1])
    return m[-1]+B@(q@Xd.reshape(len(q),-1)).reshape(len(B),T-skip)


def ridge(r, H):
    T = len(r); sz = [1]
    while sz[-1]*4 <= T/10: sz.append(sz[-1]*4)
    sz = np.array(sz); first = max(sz[-1]+1, int(T*.267)); lim = max(1, int(T*.467)); e = [1]
    while e[-1]*3 <= lim: e.append(e[-1]*3)
    if lim > 1.4*e[-1]: e.append(lim)
    s = _sum(r)
    t = np.arange(first,T+1,max(1,T//240))
    base = s[t]/t
    X = -np.diff(np.vstack(((s[t]-s[t-sz[:,None]])/sz[:,None],base)),axis=0)
    last = -np.diff(np.append((s[T]-s[T-sz])/sz,s[T]/T))
    u = np.array(e)[:,None]
    lo = np.roll(u,1,0)
    lo[0] = 0
    g = t+u<=T
    y = (s[np.minimum(t+u,T)]-s[np.minimum(t+lo,T)])/(u-lo)-base
    h = (lo+1+u)*.5
    pen = (h+1)/T*g.sum(1,keepdims=True)*(r.var()+1e-6)
    G = (X*g[:,None,:])@X.T
    G[:,np.arange(len(sz)),np.arange(len(sz))] += pen
    rhs = (y*g)@X.T+pen*sz/(h+sz)
    K = np.linalg.solve(G,rhs[:,:,None])[:,:,0].clip(-.15,1.15)@last
    return s[T]/T+np.interp(np.arange(1,H+1),np.append(h,T),np.append(K,K[-1]/2))


def far_level(z, H, skip=0):
    lo, hi = z.min(), z.max()
    return (krig(z, H, skip).clip(lo, hi)+ridge(z, H)[skip:].clip(lo, hi))/2


def _roll(x,r):
    if not r: return x
    c = np.concatenate((x[...,-r-1:],x,x[...,:r]),axis=-1).cumsum(-1)
    k = 2*r+1
    return (c[...,k:]-c[...,:-k])/k

def _sum(x):
    return np.concatenate(([0.],x.cumsum()))

def _median(x,axis=-1):
    a = (x.shape[axis]-1)//2
    b = x.shape[axis]//2
    v = np.sort(x,axis) if b<48 else np.partition(x,[a,b],axis=axis)
    if axis==0: return .5*(v[a]+v[b])
    return .5*(v[...,a]+v[...,b])

def _rows(x,p,k=36):
    return x[-min(k,len(x)//p)*p:].reshape(-1,p)

def _fill(x,p):
    if np.isfinite(x).all(): return x
    i = np.arange(len(x))
    l,r = (i-p//2).clip(0), (i+(p+1)//2).clip(max=len(x))
    a = np.isfinite(x)
    c,d = _sum(np.where(a,x,0)),_sum(a)
    b = (c[r]-c[l])/np.maximum(1,d[r]-d[l])
    b[d[r]==d[l]] = np.median(x[a])
    v = np.full((-(-len(x)//p),p),np.nan)
    v.ravel()[:len(x)] = x-b
    k = np.isfinite(v).sum(0)
    v = np.sort(v,0)
    j = np.arange(p)
    f = (v[k//2,j]+v[(k-1)//2,j])*.5
    return np.where(a,x,b+np.where(k,f,0)[i%p])

def _fold(x,p):
    # Winsorize the history in place, but apply the tighter cap only to the fit.
    A = _rows(x,p)
    k = len(A)
    med = _median(A)[:,None]
    e = A-med
    e -= _median(e,0)
    s = _roll(_median(abs(e),0),max(int(p>=5),p//16))
    s = 1.48*(.8*s+.2*s.mean())+1e-12
    bad = abs(e)>4*s
    if k>=4 and bad.mean()<=.1:
        if bad[-1,-1]:
            bad.ravel()[np.flatnonzero(~bad.ravel())[-1]+1:] = False
        fitted = A-e+e.clip(-3*s,3*s)
        A -= np.where(bad,e-e.clip(-4*s,4*s),0)
        A = fitted
    u = A.mean(1)
    trend = np.empty_like(u)
    trend[1:-1] = (u[2:]-u[:-2])*.5
    trend[0],trend[-1] = u[1]-u[0],u[-1]-u[-2]
    B = A-u[:,None]-trend[:,None]*((np.arange(p)+.5)/p-.5)
    w = np.exp(np.arange(1-k,1)/12)
    w /= w.sum()
    a = w@w
    # w@w is the inverse effective cycle count.
    def shrink(B):
        b = w@B
        v = a/(1-a)*(w@((B-b)**2).mean(1))
        return b*max(0,1-2*v/(b@b/p+1e-20))
    low = _roll(B,max(int(p>=4),p//12))
    return shrink(low)+shrink(B-low) if p>=4 else shrink(B)

def _similar(x,n,p,t,j):
    A = _rows(x[:n],p,35)
    l = np.r_[1:15,21,28]
    l = l[l<len(A)]
    c = _roll(np.array([abs(A[d:]-A[:-d]).mean(0) for d in l]),p//16)
    c = .75*c+.25*c.mean(0)+1e-12
    a = (j-n)%p
    b = j-7*p*((j-t)//(7*p))
    i = b-l[:,None]*p
    w = (c.min(0)[a]/c[:,a])**4*((i>=0)&(i<t))
    i = np.minimum(i.clip(0),t-1)
    end = np.minimum(t,i-a+p).clip(p)
    s = _sum(x)
    v = x[i]-(s[end]-s[end-p])/p
    o = v.argsort(0)
    v,w = [np.take_along_axis(z,o,0) for z in (v,w)]
    h = w.sum(0)*.25
    u = w.cumsum(0)
    return (v*(u.clip(h,3*h)-(u-w).clip(h,3*h))).sum(0)/(2*h+1e-30)



def _coefficients(X,e,train):
    rows,weights,pen = train
    V = X[rows]
    y = e[rows]
    r = weights/np.maximum(.5,abs(y))
    R = V.swapaxes(1,2)*r[:,:,None,:]
    G = R@V
    k = np.arange(X.shape[1])
    G[:,:,k,k] += (r.sum(-1)*pen)[:,:,None]+1e-12
    rhs = R@y[:,:,None]
    return np.linalg.solve(G,rhs)[...,0].clip(-.6,.6)


def _structure(history,scale,t,h,geom,H,m,freq,bins):
    N = len(history)
    end = t+h-1
    # Every historical origin precedes its target. The first fit is frozen
    # for replay, while the tail means continue to update at every origin.
    W,windows,decay,train = geom
    pred = np.empty(len(t))
    for n,idx in ((t.min(),slice(None,-H)),(N,slice(-H,None))):
        u,j,b = t[idx],end[idx],h[idx]
        # Freeze shape and scale before the first validation origin.
        sc = scale if n==N else (np.nanmax(abs(history[:n])) or scale)
        raw = (history/sc).clip(-1 if n==N else -1e4,1 if n==N else 1e4)
        y = raw[:n]
        a = y[np.isfinite(y)]
        log = False
        if len(a)>=100 and a.min()>=0:
            k = len(a)//20
            i = [k,len(a)//2,len(a)-1-k]
            l,c,r = np.partition(a,i)[i]
            log = r>1.5*l
            unit = max(c,r*.1,1e-12)
        z = np.arcsinh(raw/unit) if log else raw.copy()
        def inv(x):
            return unit*np.sinh(x.clip(-30,30)) if log else x
        P = _cycles(z[:n],m,freq,True)
        p = P[0] if P else min(n, max(3,min(m,24) if m>1 else 12))
        if n==N: observed = z.copy()
        z[:n] = _fill(z[:n],p)
        grid = np.arange(max(N,j.max()+1))
        wave = np.zeros(len(grid))
        short = wave.copy()
        for d in P:
            f = _fold(z[:n],d)[(grid-n)%d]
            z[:n] -= f[:n]
            wave += f
            if d==p: short = f
        long = wave-short
        start = max(0,n-1536)
        ref = [d for d in P if 3*d<=n-start]
        tone = _periodic(z[start:n],ref) if ref else None
        if tone:
            f = tone(grid-start)
            wave += f
            z[:n] -= f[:n]
        z[n:] -= wave[n:N]
        if not np.isfinite(z).all():
            z = z[np.maximum.accumulate(np.where(np.isfinite(z),grid[:N],0))]
        hist = z[:n]
        sd = hist.std()+1e-10
        def diff(d):
            return abs(hist[d:]-hist[:-d]).mean()
        L = min(H,max(1,n//4))
        drift = np.clip((diff(2*L)/(diff(L)+1e-12)-1)/.414,0,1) if n>2 else 1.
        noise = min(1,diff(1)/(diff(min(n-1,16))+1e-12))**2
        if n<100:
            drift = max(drift,1-n/120)
            noise *= n/100

        A = _rows(hist,p,n)
        med = _median(A)
        c = _median(med)
        relax = 1/(1.01-drift)
        R = 2.22*_median(abs(med-c))*relax
        S = 1.48*_median(abs(A-med[:,None]).ravel())*relax
        a = med[((grid[:N]-n)//p).clip(-len(med),-1)]
        if N-n>p:
            # During replay use the last completed day, never the current day's end.
            r = n+(N-n)//p*p
            v = _median(z[n:r].reshape(-1,p))
            a[n+p:] = v[np.arange(N-n-p)//p]
        slow = a.clip(c-R,c+R)+(z-a).clip(-S,S)
        slow += drift*(z-slow)
        cs,cl = _sum(z),_sum(slow)
        w = windows[:,idx]
        k = W.searchsorted(p)
        # Short deviations see the actual level, slow ones use robust blocks.
        M = np.empty(w.shape)
        M[:k] = cs[u]-cs[u-w[:k]]
        M[k:] = cl[u]-cl[u-w[k:]]
        M /= w
        base = cl[u]/u
        F = np.zeros((len(u),len(W)+2))
        F[:,:len(W)-1] = (M[:-1]-M[1:]).T
        F[:,len(W)-1] = M[-1]-base
        prior = drift+(1-drift)*decay[:,idx]
        prior *= 1-noise/np.sqrt(W[:,None])
        shape = wave[j]
        if P:
            for i,d in enumerate(P[:2]):
                v = u-1-(u-1-j)%d
                a = np.minimum(u,v+p-(v-n)%p)
                F[:,len(W)+i] = z[v]-(cs[a]-cs[a-p])/p
            if 7*p in P and n>=14*p and short.any() and long.any():
                shape = shape+.5*(_similar(z+short[:N]+long[:N],n,p,u,j)-short[j]-long[j])
        level = base+shape+np.einsum('ij,ji->i',F[:,:len(W)],prior)
        q = bins[idx]
        i = q.astype(int)
        if n<N:
            e = (z[j]+wave[j]-level)/sd
            C,final = _coefficients((F/sd).clip(-10,10),e,train)
            active = u>=(n+N)//2
            level += active*np.einsum('ij,ij->i',F,C[i])
            pred[idx] = inv(level)*sc/scale
        else:
            C = final
            coef = C[i]+(q-i)[:,None]*(C[np.minimum(i+1,len(C)-1)]-C[i])
            pred[idx] = inv(level+np.einsum('ij,ij->i',F,coef))
    far = None
    if N>200:
        far = inv(wave[j]+sd*far_level(z/sd,b[-1],b[0]-1))
    return pred,far,p if P else 0,inv,long,tone is not None,observed,raw


def _holt(x,p,h):
    n = len(x)
    wave = np.zeros(n+h[-1])
    ratio = p and x.min()>0
    if p:
        A = _rows(x,p,n)
        b = A.mean(1)[:,None]
        D = A/b-1 if ratio else A-b
        f = np.median(D,0)
        f *= max(0,1-abs(D-f).mean()/(np.sqrt(len(A))*abs(f).mean()+1e-12))
        wave = f[(np.arange(len(wave))-n)%p]
        x = x/(1+wave[:n]).clip(.1) if ratio else x-wave[:n]
    alpha,beta,phi = np.indices((5,5,4)).reshape(3,-1)
    a = np.array([.1,.25,.5,.8,1])[alpha]
    b = np.array([0,.03,.1,.3,.6])[beta]
    d = np.array([.8,.94,.98,1])[phi]
    L = np.empty((n,100))
    B = np.zeros_like(L)
    L[0] = x[0]
    for i in range(1,n):
        s = d*B[i-1]
        u = L[i-1]+s
        L[i] = u+a*(x[i]-u)
        B[i] = s+b*(L[i]-u)
    lag = np.arange(1,min(n,len(h)+1))
    count = np.minimum(n-lag,12)
    t = np.arange(count.max())[:,None]
    use = t<count
    t = ((t+.5)*(n-lag)/count).astype(int)
    k = (t+lag)[use]
    t = t[use]
    M = np.cumsum(d**np.arange(1,h[-1]+1)[:,None],0)
    e = (L[t]+M[k-t-1]*B[t]-x[k,None])
    if ratio: e *= 1+wave[k,None]
    loss = abs(e).mean(0)+1e-12
    w = (loss.min()/loss)**6
    v = (L[-1]+M[h-1]*B[-1])@(w/w.sum())
    f = wave[n+h-1]
    return v*(1+f) if ratio else v+f


@lru_cache(8)
def _regular(n,H,gap,first):
    # Only calendar-independent indices and priors. No series data are cached.
    return _panel(n,H,gap,first,np.ones(n,bool))

def _panel(n,H,gap,first,valid):
    possible = np.flatnonzero(valid[first-1:-1])+first
    count = min(48,len(possible))
    if count < 2:
        return None
    a = np.arange(count)
    stride = len(possible)/count
    idx = (a*stride + (a*.618034%1)*(stride-1)).astype(int)
    origins = np.concatenate((possible[idx],[n]))
    limit = min(H+gap, n//2)
    leads = np.unique(np.rint(np.linspace(1,np.sqrt(limit),36)**2).astype(int))
    index = leads[:,None]+origins[None,:-1]-1
    i,j = np.nonzero((index<n) & valid[np.minimum(index,n-1)])
    if len(i) < 2:
        return None
    # Keep the original panel for model selection, extend it for calibration.
    h = leads[i]
    cuts = np.searchsorted(h, [2,6,16,47,141,422])
    edges = [0]
    for cut in cuts:
        if cut-edges[-1] >= 9 and len(i)-cut >= 9:
            edges.append(cut)
    edges.append(len(i))
    bins = [slice(a,b) for a,b in zip(edges,edges[1:])]
    centres = np.array([h[section].mean() for section in bins])

    N = len(i)
    groups = []
    keep = np.ones(len(possible),bool)
    keep[idx] = False
    extra = possible[keep]
    J = [j]
    I = [i]
    a = N
    for g in bins:
        k = max(0,256-(g.stop-g.start))
        if k and extra.size:
            u = np.arange(len(extra))
            v = i[g.start]+u%(i[g.stop-1]-i[g.start]+1)
            end = extra+leads[v]-1
            u = u[(end<n)&valid[end.clip(max=n-1)]]
            if len(u)<k and i[g.stop-1]>i[g.start]:
                L = np.arange(i[g.start],i[g.stop-1]+1)
                end = extra[:,None]+leads[L]-1
                u,v = np.nonzero((end<n)&valid[end.clip(max=n-1)])
                v = L[v]
            else:
                v = v[u]
            if len(u)>k:
                slots = (np.arange(k)*(len(u)/k)).astype(int)
                u,v = u[slots],v[slots]
            I.append(v)
            J.append(u+count)
            k = len(u)
        else:
            k = 0
        groups.append(np.concatenate((np.arange(g.start,g.stop),np.arange(a,a+k))))
        a += k
    i,j = np.concatenate(I),np.concatenate(J)
    if a>N:
        uniq,r = np.unique(j[N:],return_inverse=True)
        j[N:] = count+r
        origins = np.concatenate((origins[:-1],extra[uniq-count],[n]))
        count = len(origins)-1
    oi = np.concatenate((j,np.full(H,count)))
    h = np.concatenate((leads[i], gap+np.arange(1,H+1)))
    b = np.interp(np.log(h[-H:]),np.log(centres),np.arange(len(bins)))
    bounds = np.searchsorted(b,np.arange(-1,len(bins)+1))


    t = origins[oi]
    end = t+h-1
    code = np.empty(len(h))
    code[-H:] = b
    for k,g in enumerate(groups):
        code[g] = k
    W = 3**np.arange(int(np.ceil(np.log(n)/np.log(3))))[:,None]
    windows = np.minimum(t,W)
    decay = np.exp(-h/(2.5*W))*np.minimum(1,t/(4*W))
    # Padded tables for the two sets of regression fits.
    rows = np.full((len(groups),max(map(len,groups))),-1)
    for k,g in enumerate(groups):
        rows[k,:len(g)] = g
    cut = np.array([(t.min()+n)//2,n])[:,None,None]
    mask = (rows>=0)&(end[rows]<cut)
    count = mask.sum(-1,keepdims=True)
    pen = .015+4*(h[rows]*mask).sum(-1,keepdims=True)/np.maximum(1,count)/cut
    weights = np.exp(2*(end[rows]/cut-1))*mask*(count>=12)
    geom = W[:,0],windows,decay,(rows,weights,pen[...,0])
    return origins,leads,i,j,oi,h,bins,groups,centres,b,bounds,t,end,code,geom

def _forecast(x, valid, H, gap, config, floor, history, scale, sign, offset, size, m, freq):
    periods, acf = config
    n = x.size
    first = max(2,n//3,n-max(12*H,512,4*max(periods,default=1)))
    panel = _regular(n,H,gap,first) if valid.all() else _panel(n,H,gap,first,valid)
    if panel is None:
        return np.broadcast_to(np.quantile(x[valid],_Q)[:,None],(9,H))
    origins,leads,i,j,oi,h,bins,groups,centres,b,bounds,t,end,code,geom = panel
    target = x[end[:-H]]
    models = _models(x,origins[oi],h,periods,H)
    if first >= 5:
        w = min(31,first)
        block = x[origins[:,None]-np.arange(1,w+1)]
        models.append(np.partition(block,w//2)[:,w//2][oi])
    if n >= 48:
        models.append(_ar(x,periods,origins,leads,i,j,h[-H:],acf))
    mat = np.array(models).clip(-1,2)
    atom = floor == 0 and np.mean(x == 0) >= .1
    if floor is not None and floor < .5:
        np.maximum(mat, -floor/(1-floor), out=mat)
    past = mat[:,:len(i)]
    errors = past-target
    if floor is not None:
        errors *= (1-floor)*(past+target)+2*floor
    # Original weights see only the original panel. groups includes extra origins.
    weights = _weights(errors,bins,centres,n)
    predictions = weights @ mat
    out = np.zeros((9,H))
    before = np.zeros_like(out)
    def decode(v):
        v = offset+size*v
        return sign*np.maximum(0,v)**2 if floor is not None else v
    def encode(v):
        if floor is not None:
            v = np.sqrt(np.maximum(0,sign*v))
        return (v-offset)/size

    # Compare and blend in observation units, not in square roots or logs.
    pred,far,p,inv,long,tone,z,raw = _structure(history,scale,t,h,geom,H,m,freq,code)
    y = decode(target)
    Y = decode(predictions)
    recency = np.exp(2*(end-n)/(n-first))
    pred = pred.clip(-2,2)
    if floor is not None:
        pred = sign*np.maximum(0,sign*pred)
    phase = np.ones(len(h))
    if p and n>=4*p:
        A = _rows(x,p,28)
        v = _roll(abs(A-_median(A,0)).mean(0),max(int(p>=5),p//16))
        phase += len(A)/(len(A)+4)*((v[(end-n)%p]-v.mean())/(v.mean()+1e-10))
    d = _sum(abs(np.diff(x)))
    w = np.minimum(t-1,max(16,p))
    vol = (d[t-1]-d[t-1-w])/(w*(d[-1]/n+1e-10))
    width = phase*(1+(.5*(vol-1)).clip(-.4,.6)/(1+h/w))
    empirical = p and n>=5*p
    if empirical:
        # Score raw, held-out observations. Only the final refit may use
        # the long template estimated from the second half of the history.
        A = _rows(z-long[:n],p,28)
        a = len(A)//2
        split = n-(len(A)-a)*p
        def dist(A):
            B = np.vstack((A,np.roll(A,1,1),np.roll(A,-1,1)))
            if np.isfinite(B).all():
                return np.sort(B,0)[np.rint(_Q*(len(B)-1)).astype(int)]
            k = np.isfinite(B).sum(0)
            B[0,k==0] = np.nanmedian(B) if k.any() else 0
            ix = np.rint(_Q[:,None]*np.maximum(0,k-1)).astype(int)
            return np.sort(B,0)[ix,np.arange(p)]
        test = dist(_rows(raw,p,28)[:a])
        emp = inv(dist(A)[:,(end[-H:]-n)%p]+long[end[-H:]])
    shares = []
    for k,g in enumerate(groups):
        base = Y[k]
        rec = recency[g]
        rec /= rec.sum()
        # Cap Kish's effective size at the number of non-overlapping spans.
        eff = min(1/(rec@rec),(n-first)/centres[k])
        ratio = (rec@abs(pred[g]-y[g])+1e-12)/(rec@abs(base[g]-y[g])+1e-12)
        share = .9 if tone else min(.5,max(0,1.25*(1.15+2/np.sqrt(eff)-ratio)))+min(.4,max(0,.9-ratio))
        blend = base+share*(pred-base)
        if empirical:
            r = g[end[g]>=split]
            a = g[end[g]<split]
            frac = 0
            if len(r)>=5:
                e = y-blend[:-H]
                ea = e[a if len(a)>12 else g]
                q = np.sort(ea)[np.rint(_Q*(len(ea)-1)).astype(int)]
                def score(Q):
                    d = y[r]-Q
                    return (d*(_Q[:,None]-(d<0))).mean()
                s = score(q[:,None]+blend[r])
                l = score(test[:,(end[r]-n)%p])
                frac = max(0,min(.8,.4+2*(s-l)/(s+1e-10)))
            shares.append(frac)
        lo,hi = bounds[k],bounds[k+2]
        if hi > lo:
            ix = slice(len(i)+lo,len(i)+hi)
            inflate = 1+.5*share*p/n
            ref,band = _intervals(encode(blend[g]),target[g],encode(blend[ix]),
                         centres[k],n,atom,width[g],width[ix]*inflate)
            w = 1-np.abs(b[lo:hi]-k)
            before[:,lo:hi] += ref*w
            out[:,lo:hi] += band*w
    out = decode(out)[::sign]
    if far is not None:
        delta = far.clip(-2,2)-decode(before).mean(0)
        w = min(H,p or 1)
        low = np.convolve(np.pad(delta,(w//2,(w-1)//2),mode='edge'),np.ones(w)/w,'valid')
        out += low*min(1,(n-200)/200)*h[-H:]/(h[-H:]+n/4)
    if empirical:
        out += (emp.clip(-2,2)-out)*np.interp(b,np.arange(len(shares)),shares)
    if n<250:
        out += .4*min(1,(250-n)/100)*(_holt(_fill(raw,p or min(n,12)),p,h[-H:])-out[4])
    return encode(out[::sign])



def predict(y, H, m, freq):
    """Return the nine deciles of the next H observations, in rows."""
    y = np.asarray(y,dtype=float)
    real = np.flatnonzero(np.isfinite(y))

    def flat(value):
        return np.full((9,H),value,dtype=float)

    if real.size == 0:
        return flat(0.)
    v = y[real]
    low, high = v.min(),v.max()
    if low == high or H == 0:
        return flat(low)
    gap = len(y)-1-real[-1]
    real -= real[0]
    k = len(v)//20
    if k:
        l,r = np.partition(v,[k,len(v)-1-k])[[k,len(v)-1-k]]
        if r > l:
            with np.errstate(over='ignore'):
                margin = 3*(r-l)
                v = np.clip(v,l-margin,r+margin)
    scale = np.max(np.abs(v))
    sign = -1 if high <= 0 else 1
    positive = low >= 0 or high <= 0
    v = sign*(v/scale)
    if positive:
        v = np.sqrt(v)
    offset = v.min()
    size = v.max()-offset
    if size == 0:
        return flat(y[-1-gap])
    v = (v-offset)/size
    n = real[-1]+1
    valid = np.zeros(n,bool)
    valid[real] = True
    x = v
    if real.size<n:
        x = np.full(n,np.nan)
        x[real] = v
        P = _cycles(x,int(m),freq,True)
        x = _fill(x,P[0] if P else min(n,12)).clip(0,1)
    if n < 5:
        out = .5*flat(x[-1])+.5*np.quantile(v,_Q)[:,None]
    else:
        floor = offset if positive else None
        with np.errstate(all='ignore'):
            raw = np.where(valid,y[len(y)-gap-n:len(y)-gap],np.nan)
            out = _forecast(x,valid,H,gap,_cycles(x,int(m),freq),floor,
                            raw,scale,sign,offset,size,int(m),freq)
    out = offset + size*out
    if positive:
        out = np.maximum(0,out)**2
    if sign < 0:
        out = -out[::-1]
    with np.errstate(over='ignore'):
        out *= scale
    if not np.isfinite(out).all():
        np.nan_to_num(out,copy=False)
    return np.maximum.accumulate(out,axis=0)

