"""Direct multi-horizon regression with a structural median and empirical deciles."""
import numpy as np
from functools import lru_cache


_Q = np.arange(1, 10) / 10


def _periods(m, freq, n):
    s = str(freq).upper().split('-')[0]
    unit = s.lstrip("0123456789")
    step = int(s[:len(s)-len(unit)] or 1) or 1
    sec = {"S": 1, "T": 60, "MIN": 60, "H": 3600}.get(unit)
    if sec:
        day = 86400 / (step * sec)
        lags = [day, day * 7, day / 24]
    else:
        lags = {"D": [7, 365], "B": [5, 260], "W": [52],
                "M": [12], "MS": [12], "ME": [12], "Q": [4],
                "QS": [4], "QE": [4]}.get(unit, [])
        lags = [p / step for p in lags]
    return sorted({int(p) for p in [m] + lags if 2 <= p <= n//2 and p == int(p)})


def _cycle(z, p):
    c = min(len(z)//p, 32)
    a = z[-c*p:].reshape(c, p)
    level = a.mean(1)
    drift = (level[-1] - level[0]) / (c-1)
    a = a - level[:, None] - drift * ((np.arange(p) - (p-1)/2) / p)

    def shrink(v):
        pattern = v.mean(0)
        power = pattern @ pattern
        noise = ((v - pattern)**2).sum() / (c * (c-1))
        return pattern * max(0., 1 - 2 * noise / (power + 1e-24))

    if p < 24:
        return shrink(a)
    r = p // 24
    u = np.concatenate((a[:, -r-1:], a, a[:, :r]), axis=1).cumsum(1)
    low = (u[:, 2*r+1:] - u[:, :-2*r-1]) / (2*r+1)
    return shrink(low) + shrink(a-low)


def _extra_period(z):
    n = len(z)
    if n < 32:
        return 0
    d = np.diff(z)
    fft = np.fft.rfft(d - d.mean(), 1 << (2*n-1).bit_length())
    ac = np.fft.irfft(abs(fft)**2)[:n//5+1]
    p = 2 + ac[2:].argmax()
    return int(p) if ac[p] > max(0.5*ac[0], ac[p//2]) else 0


def _features(z, periods):
    n = len(z)
    pre = np.empty(n+1)
    pre[0] = 0
    np.cumsum(z, out=pre[1:])
    end = np.arange(1, n+1)
    sizes = 2**np.arange(max(2, (n//3).bit_length()))
    means = np.empty((len(sizes), n))
    for i, w in enumerate(sizes):
        means[i, :w] = pre[1:w+1]/end[:w]
        means[i, w:] = (pre[w+1:]-pre[1:-w])/w
    x = means[:-1] - means[1:]
    lag = min(16, n//4)
    ratio = np.abs(z[lag:] - z[:-lag]).mean() / (np.abs(np.diff(z)).mean()+1e-12)
    f = np.clip((ratio**2-1)/(lag-1), 0., 1.)
    w = sizes[:-1]
    prior = w*w*f / (1-f+w*w*f)
    def design(t, j):
        rows = [x.T[t].T]
        end = t+1
        total = pre[end]
        for p in periods:
            last = t - (t-j) % p
            rows.append((z[last]-(total-pre[end-p])/p)*(end >= p))
            if 4*p <= n:
                count = np.minimum(end//p, 8)
                span = p*count
                sums = np.zeros(n+p+(-n)%p)
                sums[p:p+n] = z
                blocks = sums.reshape(-1, p)
                np.cumsum(blocks, axis=0, out=blocks)
                phase = sums[p+last] - sums[p+last-span]
                block_mean = (total-pre[end-span])/p
                rows.append((phase-block_mean)/np.maximum(1, count))
        return np.vstack(rows)

    cycles = [p for p in periods for _ in range(1 + int(4*p <= n))]
    prior = np.concatenate((prior, np.zeros(len(cycles))))
    scales = np.concatenate((w, cycles))
    return design, means[-1], prior, scales, f


def _regress(x, y, prior, penalty, sparse):
    err = y - prior @ x
    a = np.abs(err).mean(1, keepdims=True) + 1e-10
    ridge = penalty * a*a + 1e-10
    weights = np.ones_like(err)
    d = np.arange(len(prior))
    steps = 1 if sparse else 3
    for step in range(steps):
        wx = x * weights[:, None, :]
        mat = wx @ x.swapaxes(1, 2)
        mat[:, d, d] += ridge
        beta = np.linalg.solve(mat, wx @ err[:, :, None])
        resid = err - (beta.swapaxes(1, 2) @ x)[:, 0]
        if step+1 < steps:
            weights = a / (np.abs(resid) + 0.2*a)
    return prior + beta[:, :, 0], resid


def _deciles(y):
    n = y.shape[-1]
    pos = np.clip((n + 1/3)*_Q - 2/3, 0, n-1)
    v = np.sort(y, axis=-1)
    i = pos.astype(int)
    return v[..., i] + (pos-i)*(v[..., np.minimum(i+1, n-1)] - v[..., i])


def _quantiles(y, resid, loc, sparse, stretch, phase=None, amp=1):
    # First pass also records the original median fit for the veto.
    # Second pass standardizes errors only, keeping location bins intact.
    k = y.shape[1]
    e = resid - resid.mean(1, keepdims=True)
    rho = (e[:, 1:]*e[:, :-1]).sum(1) / ((e*e).sum(1) + 1e-24)
    rho = np.maximum(0., rho)
    eff = np.maximum(1., k*(1-rho)/(1+rho))
    fitted = y-resid
    if phase is not None: resid = resid/phase
    q = _deciles(resid)
    if k >= 64:
        recent = _deciles(resid[:, -max(32, k//4):])
        q += np.minimum(0.5, eff[:, None]/128)*(recent-q)
    center = loc + (q[:, 4]*eff/(eff+4))[:, None]
    if phase is None: fit = fitted + (q[:, 4]*eff/(eff+4))[:, None]
    scale = np.sqrt(1 + 1/eff[:, None])*stretch*amp
    if k >= 128 or sparse:
        groups = max(1, k//64)
        ids = fitted.argsort()[:, :k//groups*groups]
        shape = (len(y), groups, -1)
        knots = np.take_along_axis(fitted, ids, 1).reshape(shape).mean(2)
        dev = np.abs(resid - q[:, 4:5])
        bins = np.take_along_axis(dev, ids, 1).reshape(shape)
        levels = bins.mean(2)
        overall = levels.mean(1, keepdims=True)
        noise = bins.var(2).mean(1) * groups / eff
        gain = np.maximum(0., 1 - 2*noise/(levels.var(1)+1e-24))
        factor = 1 + gain[:, None]*(levels-overall)/(overall+1e-12)
        for i in range(len(y)):
            scale[i] *= np.interp(loc[i], knots[i], factor[i])
    pred = center[:, None] + (q-q[:, 4:5])[:, :, None]*scale[:, None]
    if sparse:
        vals = _deciles(np.take_along_axis(y, ids, 1).reshape(shape))
        for i in range(len(y)):
            if 2*np.abs(resid[i]).mean() >= np.abs(y[i]-y[i].mean()).mean():
                if phase is None: fit[i] = np.interp(fitted[i], knots[i], vals[i, :, 4])
                for j in range(9):
                    pred[i, j] = np.interp(loc[i], knots[i], vals[i, :, j])
    return (pred, y-fit) if phase is None else pred


def _forecast(z, good, h, periods, sparse, ctx):
    n = len(z)
    idx = np.arange(n+h[-1])
    fixed = np.zeros(len(idx))
    for p in periods:
        pattern = _cycle(z, p)[(idx-n) % p]
        fixed += pattern
        z -= pattern[:n]
    p = _extra_period(z)
    if p and p not in periods:
        periods.append(p)
        pattern = _cycle(z, p)[(idx-n) % p]
        fixed += pattern
        z -= pattern[:n]

    time = idx - (n-1)/2
    past = time[:n]
    slope = (past @ z) / (past @ past)
    strength = min(1., slope*slope * (past @ past) / (n*z.var()+1e-24))
    slope *= strength
    time[n:] = past[-1] + n * np.log1p((time[n:]-past[-1])/n)
    fixed += slope*time
    z -= slope*past
    design, base, prior, scales, persistence = _features(z, periods)
    future = n-1+h
    offset = base[-1] + fixed[future]
    cap = min(n//4, h[-1])
    anchors = [1]
    while anchors[-1] < cap:
        anchors.append(min(cap, 3*anchors[-1]))
    a = np.asarray(anchors)[:, None]
    targets = np.flatnonzero(good)
    start = np.minimum(np.searchsorted(targets, a + n//16), len(targets)-4)
    count = len(targets)-start
    k = min(count.min(), 512)
    r = np.arange(k)
    j = targets[(start + (r + (r*0.618033989+a*0.414213562) % 1)*count/k).astype(int)]
    lead = np.maximum(1, np.rint(a*(0.5 + r*0.414213562 % 1)).astype(int))
    t = np.maximum(0, j-lead)
    all_x = design(np.concatenate((t.ravel(), np.full_like(h, n-1))),
                   np.concatenate((j.ravel(), future)))
    x = all_x[:, :t.size].reshape(-1, len(a), k).swapaxes(0, 1).copy()
    test = all_x[:, t.size:]
    penalty = 4 + 2*np.minimum(scales, a)*k/count
    beta, resid = _regress(x, z[j]-base[t], prior, penalty, sparse)
    loc = offset + beta @ test
    stretch = np.sqrt(1+len(prior)/k) * np.maximum(1., h/cap)**(0.5*persistence)
    pred, resid = _quantiles(z[j]+fixed[j], resid, loc, sparse, stretch)
    coord = np.interp(np.log(h), np.log(anchors), np.arange(len(a)))
    weights = np.maximum(0., 1 - np.abs(coord - np.arange(len(a))[:, None]))
    return _join(ctx, h, a, t+1, j, z[j]+fixed[j], resid, pred, sparse, stretch, weights)


def predict(y, H, m, freq):
    """Return nine increasing marginal deciles, one column per future step."""
    y = np.asarray(y, dtype=float)[-8192:]
    H = int(H)
    valid = np.flatnonzero(np.isfinite(y))
    if not len(valid) or H == 0:
        return np.zeros((9, H))
    v = y[valid]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    h = np.arange(1, H+1) + len(y)-1-valid[-1]
    valid = valid-valid[0]
    n = valid[-1].item()+1
    good = np.zeros(n, bool)
    good[valid] = True
    with np.errstate(all='ignore'):
        sign = -1 if v.max() <= 0 else 1
        v = v * sign
        positive = v.min() >= 0
        unit = np.abs(v)
        rank = max(1, len(v)//200)
        scale = np.partition(unit, -rank-1)[-rank-1] or unit.max()
        u = np.clip(v/scale, -8., 8.)
        center = np.median(u)
        dev = np.abs(u-center)
        radius = np.partition(dev, -rank-1)[-rank-1] or dev.max()
        if not radius:
            return np.full((9, H), v[-1]*sign)
        u = np.clip(u, center-8*radius, center+8*radius)
        sparse = positive and np.mean(v == 0) >= 0.1
        raw = np.full(n,np.nan)
        raw[valid] = v*sign  # Structural fits see original observations.
        pivot = 0.
        if positive and u.max() > 2*u.min():
            pivot = max(np.median(u[u>0]), 1e-6)
            u = np.arcsinh(u/pivot)
        low, high = u.min(), u.max()
        if low == high:
            return np.full((9, H), v[-1]*sign)
        z = (u-low)/(high-low)
        if len(v) < n:
            z = np.interp(np.arange(n), valid, z)
        if len(v) < 8:
            pred = _deciles(z[good])[:, None] * np.ones(H)
        else:
            P = _periods(m, freq, n)
            d = next((p for p in P if 7*p in P), int(m))
            if d not in P:
                d = P[0] if P else 1
            ctx = raw,scale,sign,pivot,low,high-low,P[:],d
            pred = _forecast(z, good, h, P, sparse, ctx)
        pred = np.clip(pred, -1., 2.)*(high-low) + low
        if pivot:
            pred = pivot*np.sinh(pred)
        if positive:
            pred = np.maximum(0., pred)
        pred = np.clip(pred, -16., 16.) * scale
        if positive and np.all(v == np.rint(v)):
            pred = np.rint(pred)
        if sign < 0:
            pred = -pred[::-1]
        return np.maximum.accumulate(np.nan_to_num(pred, copy=False), axis=0)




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
    c = np.r_[0., x.cumsum()]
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
def _table(n, T):
    s = [1]
    while s[-1]*2 <= n//5: s.append(s[-1]*2)
    if n//3 > 1.4*s[-1]: s.append(n//3)
    W = [1]
    while W[-1]*3 <= max(1, n*2//5): W.append(W[-1]*3)
    s = np.array(s); W = np.array(W+([n] if W[-1] < n else [])); L = np.arange(max(2*n, n+T)+2.)
    tau = [t for t in (2., 8., 32., 128., 512., 2048.) if t <= max(2, n/5)]
    C = np.array([(L == 0)*1.]+[np.exp(-L/t) for t in tau]+[(1+L/t)*np.exp(-L/t) for t in tau]+[-.5*L])
    P = np.c_[np.zeros(len(C)), np.cumsum(C, 1)]; v = np.c_[np.zeros(len(C)), np.cumsum(2*P[:, 1:]-C[:, :1], 1)]
    A = ((4*v[:, s]-v[:, 2*s])/(2*s*s)).T; I, J = W[:, None], W[None]
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(1, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T):
    n = len(z); s, W, A, Kd, Xd = _table(n, T); c = np.r_[0., np.cumsum(z)]
    g = np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]); w = 1/(g+.01*g.max()+1e-12)
    D = A*w[:, None]; nr = np.sqrt((D*D).sum(0))+1e-12; D = D/nr; G = D.T@D; b = D.T@(g*w); e = .03*np.eye(len(G))
    on = (np.linalg.solve(G+e, b) > 0)*1.; q = np.maximum(np.linalg.solve(G*on*on[:, None]+e, b*on), 0)/nr
    Kq = np.tensordot(q, Kd, 1); Kq = Kq+(1e-5*Kq[0, 0]+1e-10)*np.eye(len(Kq)); B = np.linalg.solve(Kq, np.tensordot(q, Xd, 1))
    m = (c[-1]-c[n-W])/W
    return m[-1]+(m[:-1]-m[-1])@B


def ridge(r, H):
    T = len(r); sz = [1]
    while sz[-1]*4 <= T/10: sz.append(sz[-1]*4)
    sz = np.array(sz); first = max(sz[-1]+1, int(T*.267)); lim = max(1, int(T*.467)); e = [1]
    while e[-1]*3 <= lim: e.append(e[-1]*3)
    if lim > 1.4*e[-1]: e.append(lim)
    s = np.r_[0., r.cumsum()]; t = np.arange(first, T+1, max(1, T//240)); base = s[t]/t
    P = [(s[t]-s[t-k])/k for k in sz]+[base]; X = np.stack([a-b for a, b in zip(P, P[1:])])
    q = [(s[T]-s[T-k])/k for k in sz]+[s[T]/T]; last = np.array(q[:-1])-np.array(q[1:]); v = r.var()+1e-6; lo = 0; K = []; C = []
    for u in e:
        g = t+u <= T; tt = t[g]
        if len(tt) < 3: break
        y = (s[tt+u]-s[tt+lo])/(u-lo)-base[g]; F = X[:, g]; h = (lo+1+u)/2; pen = (h+1)/T
        c = np.linalg.solve(F@F.T/len(tt)/v+pen*np.eye(len(sz)), F@y/len(tt)/v+pen*sz/(h+sz)).clip(-.15, 1.15)
        K.append(c@last); C.append(h); lo = u
    return s[T]/T+np.interp(np.arange(1, H+1), C+[max(T, C[-1]+1)], K+[K[-1]/2])


def far_level(z, H):
    lo, hi = z.min(), z.max()
    return (krig(z, H).clip(lo, hi)+ridge(z, H).clip(lo, hi))/2

def _med(x,axis=-1):
    a=x.T if axis==0 else x
    k=a.shape[-1]//2
    if a.shape[-1]%2: return np.partition(a,k)[...,k]
    v=np.partition(a,(k-1,k))
    return (v[...,k-1]+v[...,k])*.5

def _blur(x,r):
    if not r: return x
    a=np.concatenate((x[...,-r-1:],x,x[...,:r]),-1).cumsum(-1)
    return (a[...,2*r+1:]-a[...,:-2*r-1])/(2*r+1)

def _fold(x,p):
    k=min(32,len(x)//p)
    A=x[-k*p:].reshape(k,p)
    if k>=4:
        e=A-_med(A,1)[:,None]
        e-=_med(e,0)
        mad=_med(abs(e),0)
        sd=1.4826*(_blur(mad,max(1,p//24))+.1*mad.mean())+1e-12
        bad=abs(e)>4*sd
        if bad.mean()<=.1:
            end=np.logical_and.accumulate(bad.ravel()[::-1])[::-1].reshape(e.shape) if bad[-1,-1] else False
            part=e.clip(-4*sd,4*sd)
            A-=np.where(end,0,e-part)
            A=A-np.where(end,0,part-e.clip(-3*sd,3*sd))
    u=A.mean(1)
    # Local slopes from adjacent cycle levels.
    b=u.copy()
    b[1:-1]=(u[2:]-u[:-2])*.5
    b[0],b[-1]=u[1]-u[0],u[-1]-u[-2]
    A=A-u[:,None]-b[:,None]*((np.arange(p)-(p-1)/2)/p)
    w=np.exp(np.arange(k)/12)
    w/=w.sum()
    v=w@w
    def keep(a):
        f=w@a
        noise=w@((a-f)**2).sum(1)*v/(1-v)
        return f*max(0,1-2*noise/(f@f+1e-24))
    if p<4: return keep(A)
    low=_blur(A,max(1,p//24))
    return keep(low)+keep(A-low)

def _near(x,d,c,t,j):
    k=min(35,c//d)
    A=x[c-k*d:c+(len(x)-c)//d*d].reshape(-1,d)
    A=A-A.mean(1)[:,None]
    # Last complete weeks before the cut, by target weekday and lag.
    u=np.arange(k-7*((k-7)//7),k)
    B=abs(A[u]-A[u-np.arange(1,8)[:,None]])
    B=_blur(B.reshape(7,-1,7,d).mean(1),max(1,d//24))
    B=B+.25*B.mean((0,1))+1e-10
    l=np.array([*range(1,15),21,28])
    a,b=divmod(j[:,None]-c,d)
    i=a+k-l
    ok=(i>=0)&(i<k+(t[:,None]-c)//d)
    val=A.ravel()[i.clip(0,len(A)-1)*d+b]
    w=(B**-4).reshape(7,-1)[(l-1)%7,(j[:,None]-c)%(7*d)]
    w*=ok
    order=val.argsort(1)
    rows=np.arange(len(t))[:,None]
    s=w[rows,order]
    s.cumsum(1,out=s)
    ok=s[:,-1]>0
    s/=s[:, -1:]+1e-80
    s-=.25
    s.clip(0,.5,out=s)
    s[:,1:]-=s[:,:-1]
    return 2*np.einsum("ij,ij->i",s,val[rows,order]),ok

def _fill(x,d):
    good=np.isfinite(x)
    if good.all(): return
    i=np.arange(len(x))
    b=i//d
    a=np.bincount(b[good],x[good],minlength=b[-1]+1)
    k=np.bincount(b[good],minlength=len(a))
    # Carry the last known block level across completely missing blocks.
    last=np.maximum.accumulate(np.where(k,np.arange(len(k)),0))
    base=(a[last]/k[last])[b]
    r=np.resize(x-base,((len(x)+d-1)//d,d))
    r.ravel()[len(x):]=np.nan
    r[0,~np.isfinite(r).any(0)]=0
    r.sort(axis=0)
    m=np.isfinite(r).sum(0)
    p=np.arange(d)
    phase=.5*(r[(m-1)//2,p]+r[m//2,p])
    x[~good]=(base+phase[i%d])[~good]

def _state(raw,unit,c,P,d,H,t,j):
    end=len(raw)
    N=max(end,j.max()+1)
    good=np.isfinite(raw)
    u=raw[:c] if good.all() else raw[:c][good[:c]]
    pivot=0.
    k=len(u)//100
    positive=u.min()>=0
    order=np.partition(u if positive else abs(u),(k,~k))
    scale=order[~k] or order.max() or 1.
    if positive and len(u)>=100 and order[~k]/1.5>order[k]:
        pivot=min(1.,max(_med(u[u>0])/scale,1e-6))
    x=(raw[:end]/scale).clip(-16,16)
    if pivot: x=np.arcsinh(x/pivot)
    z=x[:c].copy()
    if not good[:c].all(): _fill(z,d)
    pat=np.zeros(N)
    long=np.zeros(N)
    idx=np.arange(N)-c
    use=[p for p in P if 2*p<=c]
    weekly=7*d in use and c>=14*d
    if weekly: week=np.zeros(7*d)
    for p in use:
        f=_fold(z,p)[idx%p]
        if weekly and p in (d,7*d): week+=f[c-7*d:c]
        if p>d: long+=f
        pat+=f
        z-=f[:c]
    U=[p for p in use if 3*p<=min(c,1536)][:2]
    tone=_periodic(z[-1536:],U) if U else None
    if tone:
        f=tone(idx+min(c,1536))
        pat+=f
        z-=f[:c]
    shape=pat[j]
    # Append only causal observations to the frozen fit.
    r=x-pat[:end]
    r[:c]=z
    if not good.all():
        r=r[np.maximum.accumulate(np.where(good|(np.arange(end)<c),np.arange(end),0))]
    if weekly and week.any():
        # Compare daily shapes without counting other periods twice.
        other=week[idx[:end]%(7*d)]
        v,ok=_near(r+other,d,c,t,j)
        day=(j-c)%(7*d)
        shape=shape+.5*ok*(v+week.reshape(7,d).mean(1)[day//d]-week[day])
    drift=1.
    noise=0.
    slow=r
    if c>=8:
        def gap(l): return abs(z[l:]-z[:-l]).mean()+1e-12
        l=min(H,c//4)
        drift=1-min(1,c/100)*(1-np.clip((gap(2*l)/gap(l)-1)/.4142,0,1))
        noise=min(1,c/100)*min(1,(gap(1)/gap(min(16,c//2)))**2)
        k=c//d
        if k and drift<1:
            a=_med(z[c-k*d:].reshape(k,d),1)
            center=_med(a)
            width=1.4826/(1.01-drift)
            s=1.5*width*_med(abs(a-center))
            line=np.interp(np.arange(end),np.arange(k)*d+c-k*d+(d-1)/2,a)
            b=width*_med(abs(z-line[:c]))
            slow=r.clip(center-s-b,center+s+b)
            slow[:c]=line[:c].clip(center-s,center+s)+(z-line[:c]).clip(-b,b)
    ratio=min(1e12,scale/unit)
    def inv(v):
        return ratio*(pivot*np.sinh(v.clip(-20,20)) if pivot else v)
    def fwd(v):
        u=(v/scale).clip(-16,16)
        return np.arcsinh(u/pivot) if pivot else u
    return r,slow,shape,drift,noise,inv,fwd,long,bool(tone)

def _route(raw,unit,P,d,h,a,T,J):
    n=len(raw)
    W=3**np.arange(int(np.log(n)/np.log(3))+1)
    cycles=[p for p in (d,7*d) if p in P]
    S=np.concatenate((W,cycles))
    # Freeze the seasonal fit before the earliest paired replay.
    c=n//3
    t,j=T.ravel(),J.ravel()

    def design(t,j,s):
        u=np.concatenate(([0.],r.cumsum()))
        v=np.concatenate(([0.],slow.cumsum()))
        base=np.where(t>d,v[t],u[t])/t
        w=W[:,None]
        left=np.maximum(0,t-w)
        means=np.where(w<=d,u[t]-u[left],v[t]-v[left])/(t-left)
        if t.min()<=d:
            mask=t<=d
            means[w[:,0]>d]=np.where(mask,base,means[w[:,0]>d])
        X=np.empty((len(S),len(t)))
        X[:len(W)-1]=means[:-1]-means[1:]
        X[len(W)-1]=means[-1]-base
        for i,p in enumerate(cycles,len(W)):
            last=t-1-(t-1-j)%p
            X[i]=(r[last.clip(0)]-(u[t]-u[(t-p).clip(0)])/p)*(t>=p)
        decay=np.exp((t-1-j)/(2.5*w))*t/(t+2*w)
        prior=(drift+(1-drift)*decay)*(1-noise/w)
        return base+s+(prior*X[:len(W)]).sum(0),X

    # Some early origins of short records need their own, earlier fit.
    early=t<c
    if early.any():
        r,slow,s,drift,noise,inv,fwd,long,tone=_state(raw,unit,t.min(),P,d,h[-1],t[early],j[early])
        warm=inv(design(t[early],j[early],s)[0])
    r,slow,s,drift,noise,inv,fwd,long,tone=_state(raw,unit,c,P,d,h[-1],t,j)
    past=long,fwd,inv
    guess,X=design(t,j,s)
    E=fwd(raw[J])-guess.reshape(J.shape)
    U=X.reshape(len(S),len(a),-1).swapaxes(0,1).copy()
    def fit(ok):
        ok=ok & (T>=c)
        K=ok.sum(1,keepdims=True)
        A=(abs(E)*ok).sum(1,keepdims=True)/(K+1)+1e-9
        B=U*(ok*A/(abs(E)+.5*A))[:,None]
        G=B@U.swapaxes(1,2)
        z=np.arange(len(S))
        G[:,z,z]+=(6+2*np.minimum(a,S)*J.shape[1]/(n-c))*A*A+1e-12*(1+G[:,z,z])
        return np.linalg.solve(G,B@E[:,:,None])[:,:,0].clip(-1,1)
    # First replay block uses the prior. Update only after labels arrive.
    mid=(n+c)//2
    correction=(fit(J<mid)[:,None]@U)[:,0]
    replay=inv(guess.reshape(J.shape)+(T>=mid)*correction)
    if early.any(): replay.ravel()[early]=warm
    beta=fit(J<n)
    j=n-1+h
    t=np.full_like(h,n)
    r,slow,s,drift,noise,inv,fwd,long,tone=_state(raw,unit,n,P,d,h[-1],t,j)
    guess,X=design(t,j,s)
    return replay,inv(guess+beta@X),r,inv,fwd,s,long,past,tone

def _classic(x,d,h):
    n=len(x)
    p=d
    k=n//p
    mult=x.min()>0
    phase=np.zeros(p)
    if p>1 and k>=2:
        A=x[-k*p:].reshape(k,p)
        u=A.mean(1)[:,None]
        A=A/u-1 if mult else A-u
        phase=_med(A,0)
        phase-=phase.mean()
        power=phase@phase
        phase*=max(0,1-((A-phase)**2).sum()/(k*(k-1)*power+1e-20))
        if mult: phase=phase.clip(-.9,9)
    b=phase[(np.arange(n)-n)%p]
    z=x/(1+b) if mult else x-b
    alpha,beta,phi=np.indices((5,4,5)).reshape(3,-1)
    alpha=(alpha+.5)/5
    beta=np.array([0,.03,.15,.5])[beta]
    phi=np.array([.7,.85,.94,.98,1])[phi]
    L=np.full_like(alpha,z[0])
    B=0
    levels=np.empty((n,len(L)))
    slopes=np.empty_like(levels)
    for i,y in enumerate(z):
        e=y-L-phi*B
        L=L+phi*B+alpha*e
        B=phi*B+beta*alpha*e
        levels[i],slopes[i]=L,B
    D=np.cumsum(phi**np.arange(1,h[-1]+1)[:,None],0)
    loss=0
    for lag in range(1,min(h[-1],n-1)+1):
        loss=loss+abs(levels[:-lag]+slopes[:-lag]*D[lag-1]-z[lag:,None]).mean(0)
    w=(loss.min()+1e-12)/(loss+1e-12)
    w=w**6
    y=(L+D[h-1]*B)@w/w.sum()
    b=phase[(h-1)%p]
    return y*(1+b) if mult else y+b

def _emp(x,d):
    a=x.reshape(-1,d)
    if d>1:
        a=np.concatenate((np.roll(a,1,1),a,np.roll(a,-1,1)))
    if np.isfinite(a).all(): return _deciles(a.T).T
    a=np.sort(a,axis=0)
    count=np.isfinite(a).sum(0)
    pos=np.clip(_Q[:,None]*(count+1/3)-2/3,0,(count-1).clip(0))
    i=pos.astype(int)
    j=np.arange(d)
    return (1-pos+i)*a[i,j]+(pos-i)*a[np.ceil(pos).astype(int),j]

def _loss(y,q):
    e=y-q
    return ((_Q[:,None]-(e<0))*e).mean(0)

def _join(ctx,h,a,T,J,Y,resid,pred,sparse,stretch,weights):
    raw,unit,sign,pivot,low,span,P,d=ctx
    n=len(raw)
    j=n-1+h
    def norm(x):
        x=x*sign
        return ((np.arcsinh(x/pivot) if pivot else x)-low)/span
    def orig(x):
        x=x.clip(-1,2)*span+low
        return sign*(pivot*np.sinh(x) if pivot else x)
    T,J,Y,resid=(x[:,-256:] for x in (T,J,Y,resid))
    back,live,r,inv,fwd,s,long,past,tone=_route(raw,unit,P,d,h,a,T,J)
    age=np.exp(3*(J-n)/n)
    truth=(raw[J]/unit).clip(-16,16)
    bench=orig(Y-resid)
    e=truth-bench
    err=truth-back
    # Effective sample size: Kish count discounted by error correlation.
    u=e-e.mean(1,keepdims=True)
    rho=((u[:,1:]*u[:,:-1]).sum(1)/((u*u).sum(1)+1e-24)).clip(0,1)
    eff=age.sum(1)**2/(age**2).sum(1)*(1-rho)/(1+rho)
    ratio=((age*abs(err)).sum(1)+1e-12)/((age*abs(e)).sum(1)+1e-12)
    veto=1.15+2/np.sqrt(eff.clip(1))
    w=.5*((veto-ratio)/.4).clip(0,1)
    w+=.4*((.75-ratio)/.5).clip(0,1)
    if tone: w[:]=.9
    w=w[:,None]
    center=norm((1-w)*orig(pred[:,4])+w*live)
    errors=Y-norm((1-w)*bench+w*back)
    shift=0.
    if n>200:
        std=r.std()+1e-12
        far=far_level((r-r.mean())/std,h[-1])[h-1]*std+r.mean()
        delta=inv(s+far)-orig(np.einsum("ah,ah->h",weights,center))
        i=np.arange(len(h))
        l=(i-d//2).clip(0)
        b=(l+d).clip(max=len(h))
        z=np.r_[0.,delta.cumsum()]
        shift=(z[b]-z[l])/(b-l)*h/(h+n/4)*min(1,(n-200)/200)
    # Width at each phase, on the same scale as forecast errors.
    k=min(28,n//d)
    amp=np.ones(d)
    if k>=4 and d>1:
        b=norm((raw[-k*d:]/unit).clip(-16,16)).reshape(k,d)
        if not np.isfinite(b).all():
            b=np.where(np.isfinite(b),b,norm(inv(r[-k*d:])).reshape(k,d))
        g=_blur(abs(b-_med(b,0)).mean(0),max(1,d//24))
        amp=(4+k*(g+1e-12)/(g.mean()+1e-12))/(k+4)
    ph=amp[(J-n)%d]
    q=_quantiles(Y,errors,center,sparse,stretch,ph,amp[(h-1)%d])
    q+=(center-q[:,4])[:,None]
    out=orig(np.einsum("ah,aqh->qh",weights,q))+shift
    if k>=5:
        start=n-k*d
        cut=n-k//2*d
        ft=fwd(raw)
        # Fit the validation distribution on earlier cycles only.
        past,pf,pi=past
        val=_emp((pf(raw)-past[:n])[start:cut],d)
        real=_emp((ft-long[:n])[start:],d)
        alt=inv(real[:,(h-1)%d]+long[j])
        ok=J>=cut
        rows,cols=np.nonzero(ok)
        ix=J[ok]
        ref=_deciles(errors/ph)
        base=orig(Y[ok]-errors[ok]+(ref[rows]-ref[rows,4:5]).T*ph[ok])
        old=pi(val[:,(ix-n)%d]+past[ix])
        if sign<0: base=base[::-1]
        def score(fc):
            return np.bincount(rows,np.nan_to_num(_loss(truth[ok],fc))*np.isfinite(old[4]),minlength=len(a))
        cost=score(base)
        g=(.4+2*(cost-score(old))/(cost+1e-12)).clip(0,.8)
        g[np.bincount(rows,np.isfinite(old[4]),minlength=len(a))==0]=0
        alpha=(g@weights)*np.isfinite(alt[4])
        if sign<0: alt=alt[::-1]
        out+=alpha*np.nan_to_num(alt-out)
    if n<250:
        x=(raw/unit).clip(-16,16)
        _fill(x,d)
        out+=.4*min(1,(250-n)/100)*(_classic(x,d,h)-out[4])
    return norm(out)
