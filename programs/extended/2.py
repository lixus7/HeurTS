"""Direct multi-horizon combinations with empirical forecast errors."""
from functools import lru_cache
import numpy as np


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
    n = len(z); s, W, A, Kd, Xd = _table(n, T); c = _sum(z)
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
    s = _sum(r); t = np.arange(first, T+1, max(1, T//240)); base = s[t]/t
    P = [(s[t]-s[t-k])/k for k in sz]+[base]; X = np.stack([a-b for a, b in zip(P, P[1:])])
    q = [(s[T]-s[T-k])/k for k in sz]+[s[T]/T]; last = np.array(q[:-1])-np.array(q[1:]); v = r.var()+1e-6
    # Batch the penalized horizon solves, masking incomplete targets.
    hi = np.array(e)[:,None]
    lo = np.roll(hi,1,0)
    lo[0] = 0
    mask = t+hi<=T
    C = (lo+1+hi)*.5
    Y = (s[np.minimum(t+hi,T)]-s[np.minimum(t+lo,T)])/(hi-lo)-base
    F = X*mask[:,None,:]
    pen = (C+1)/T
    reg = pen*v*mask.sum(1,keepdims=True)
    G = F@F.transpose(0,2,1)
    G.reshape(len(e),-1)[:,::len(sz)+1] += reg
    rhs = (F@Y[:,:,None])[:,:,0]+reg*sz/(C+sz)
    K = (np.linalg.solve(G,rhs[:,:,None])[:,:,0].clip(-.15,1.15)@last).tolist()
    C = C.ravel().tolist()
    return s[T]/T+np.interp(np.arange(1, H+1), C+[max(T, C[-1]+1)], K+[K[-1]/2])


def far_level(z, H):
    lo, hi = z.min(), z.max()
    return (krig(z, H).clip(lo, hi)+ridge(z, H).clip(lo, hi))/2


def _basis(f, u):
    z = 2*np.pi*np.outer(f, u)
    return np.concatenate((np.cos(z), np.sin(z)))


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
    # A few pure tones with real-valued frequencies (cycles per step).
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
        B = np.concatenate((B, _basis(g[-1:], u)))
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
    # Accept tones only if a fit on the first two thirds predicts the last
    # third clearly better than folding at whole-number periods.
    n = len(x)
    m = 2*n//3
    if n < 100:
        return None
    d = x - _smooth(x)
    # Require a resolvable peak before nonlinear refinement.
    length = 1 << (2*int(m)-1).bit_length()
    power = abs(np.fft.rfft(d[:m],length))[10*length//m:]
    if power.max()**2 <= (d[:m]@d[:m])*max(.15*m/16,np.log(20*m)):
        return None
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


_Q = np.arange(1, 10) / 10
_BUDGET = 384
_I = np.arange(_BUDGET)
# Two irrational rotations avoid locking onto a fixed calendar phase.
_DATE = _I + (_I*((np.sqrt(5)-1)/2) % 1)
_LEAD = _I*(np.sqrt(2)-1) % 1
_WINDOWS = np.arange(7)[:, None]*(_BUDGET//8) + np.arange(_BUDGET//4)


def _empirical(a):
    return np.interp(_Q*len(a)-.5, np.arange(len(a)), np.sort(a))


def _periods(x, m, freq):
    n = x.size
    if n < 6:
        return []
    known, _ = _calendar(m, freq)
    return _rank(x, known, m)


def _calendar(m, freq):
    unit = str(freq).upper().split('-')[0]
    k = unit.lstrip('0123456789')
    step = max(1, int(unit[:len(unit)-len(k)] or 1))
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24, 'D': 1}.get(k)
    calendar = ([day, 7*day, 365*day] if day else
                {'B': [5, 260], 'W': [52], 'M': [12], 'MS': [12],
                 'ME': [12], 'Q': [4]}.get(k, []))
    known = {round(i/step) for i in calendar} | {m}

    return known, round(day/step) if day else 0


def _rank(x, known, m):
    n = x.size
    # Squared differences at all lags, after removing a linear drift.
    t = np.arange(n) - (n-1)*.5
    z = x - x.mean()
    z -= t * ((t @ z) / (t @ t))
    limit = 4 * np.sqrt((z @ z) / n)
    if limit <= 1e-12:
        return []
    z = z.clip(-limit, limit)
    length = 1 << (2*n-1).bit_length()
    f = np.fft.rfft(z, length)
    ac = np.fft.irfft(f.real**2 + f.imag**2, length)
    p = np.arange(n//2 + 1)
    s = np.empty(n+1)
    s[0] = 0
    (z*z).cumsum(out=s[1:])
    half = len(p)
    v = (s[::-1][:half] + s[n] - s[:half] - 2*ac[:half]).clip(0) / (n-p)
    v[0] = 0
    ref = v.cumsum() / p.clip(1)
    gain = (ref - v) / np.maximum(ref, 1e-24)
    rank = gain - .5 - p/n
    rank[n//4+1:] = -1
    for j in known:
        if 2 <= j <= n//2:
            rank[j] = gain[j] + (.15 if j == m else -1/np.sqrt(n-j)) - .25*j/n
    rank[:2] = -1
    out = []
    for _ in range(2):
        j = int(rank.argmax())
        if rank[j] <= 0:
            break
        out.append(j)
        # A multiple should explain something beyond the shorter cycle.
        rank[::j] -= max(0., gain[j]) + .05
        rank[j] = -1
    return out


def _samples(n, start, span, lead):
    # Stratify by target date, vary the horizon within each band.
    lo = max(1, round(.5*lead))
    hi = 1 if lead == 1 else min(n-start, round(1.5*lead))
    first = max(start+lo-1, n-span)
    size = n-first
    count = min(size, _BUDGET)
    t = first + (_DATE[:count] * (size/count)).astype(int)
    if hi == lo:
        return t, np.full(count, lo)
    width = np.minimum(hi-lo+1, t-start-lo+2)
    if count*(hi-lo+1) <= _BUDGET:
        row, j = np.nonzero(np.arange(hi-lo+1) < width[:, None])
        return t[row], lo+j
    return t, lo + (_LEAD[:count]*width).astype(int)


def _forecasts(x, periods, o, h, H):
    # o = exclusive end of available history, h = one-based lead
    c = np.empty(len(x)+1)
    c[0] = 0
    x.cumsum(out=c[1:])

    ends = c[o]
    def avg(length):
        return (ends - c[o-length]) / length

    nonnegative = x.min() >= 0
    values = [x[o-1]]
    mass = [2.]

    def add(a, w=1.):
        values.append(a)
        mass.append(w)

    if nonnegative and np.count_nonzero(x) <= .75 * len(x):
        add(np.zeros_like(values[0]))
    # A short rolling median resists isolated shocks without a long lag.
    u, v, z = values[0], x[o-2], x[np.maximum(0, o-3)]
    add(np.maximum(np.minimum(u, v), np.minimum(np.maximum(u, v), z)))
    for b in (4, 16, max(64, 2*H)):
        add(avg(np.minimum(o, b)))
    add(ends / o)
    half = o//2
    for b in (1, 4, max(16, H)):
        w = np.minimum(half, b)
        prev = c[o-w]
        level = (ends-prev)/w
        delta = level - (prev-c[o-2*w])/w
        add(level + delta * ((w-1)*.5 + h/(1+h/(2*w))) / w, .5)

    for p in periods:
        # Prefix sums down each seasonal phase.
        def phases(a):
            tab = np.zeros(((len(x)+p-1)//p + 1, p))
            tab.ravel()[p:p+len(x)] = a
            tab.cumsum(0, out=tab)
            return tab.ravel()

        table = phases(x)
        phase = (h-1) % p
        pos = o + phase
        cycles = o//p
        r = np.minimum(cycles, 4)
        s = np.minimum(cycles, 32)
        top = table[pos]
        fast = (top - table[pos-p*r]) / r
        slow = (top - table[pos-p*s]) / s
        add(x[pos-p])
        add(slow)
        level = avg(p)
        shifted = fast + level - avg(r*p)
        add(shifted)
        # Recent level surprise relative to the same portion of each cycle.
        d = max(1, p//8)
        smooth = table
        if d > 1:
            means = np.zeros_like(x)
            means[d-1:] = (c[d:]-c[:-d])/d
            smooth = phases(means)
        ref = (smooth[o+p-1] - smooth[o+p-1-r*p]) / r
        add(fast + avg(d) - ref)
        if nonnegative:
            add(slow * (level / np.maximum(avg(s*p), 1e-12)).clip(.25, 4))

        b = np.maximum(1, r//2)*p
        prev = np.maximum(o-b, p)
        delta = level - (c[prev]-c[prev-p])/p
        extra = h-1-phase
        add(shifted + (delta/b)*(p + extra/(1+extra/(2*b))), .5)
    return np.asarray(values), np.array(mass)


def _weights(errors, mass, blocks):
    # Exponentiated subgradient steps keep weights on the simplex.
    mae = np.abs(errors).mean(1)
    scale = max(mae.min(), 1e-12)
    w = mass * (scale / np.maximum(mae, scale))**4
    w /= w.sum()
    rate = min(1., np.sqrt(blocks)/4) / (scale*errors.shape[1])
    total = w.copy()
    for _ in range(4):
        grad = errors @ np.sign(w @ errors)
        w *= np.exp(((w @ grad - grad)*rate).clip(-1, 1))
        w /= w.sum()
        total += w
    return total / 5


def _errors(fit, y, pred, blocks, std):
    # Empirical quantiles, partially pooled across predicted levels.
    raw = y-fit
    e = raw/std
    err = _empirical(e)
    corr = err[:, None]
    bias = _median(raw)
    shift = bias
    pzero = None
    if len(e) >= 128:
        order = fit.argsort()
        k = len(e)//8
        windows = _WINDOWS if len(e) == _BUDGET else np.arange(7)[:, None]*k + np.arange(2*k)
        ix = order[windows]
        centers = fit[ix].mean(1)
        local = np.sort(e[ix], axis=1)[:, (_Q*2*k).astype(int)]
        spread = centers[-1]-centers[0]
        noise = np.abs(raw).mean()
        weight = len(e)/(len(e)+256) * spread/(spread + noise + 1e-12)
        if weight > 0:
            hi = centers.searchsorted(pred).clip(1, 6)
            lo = hi-1
            f = ((pred-centers[lo])/np.maximum(centers[hi]-centers[lo], 1e-12)).clip(0,1)
            adj = (local[lo]*(1-f[:, None]) + local[hi]*f[:, None]).T
            corr = corr*(1-weight) + weight*adj
            center = np.partition(raw[ix],k,axis=1)[:,k]
            shift = bias*(1-weight)+weight*(center[lo]*(1-f)+center[hi]*f)
            if y.min() == 0 and np.count_nonzero(y) <= .75*len(y):
                # A point mass cannot be reconstructed by shifting errors.
                pzero = np.interp(pred, centers, (y[ix] == 0).mean(1))
    # Allow for uncertainty in the fitted location with few independent blocks.
    center = pred + shift - bias*4/(blocks+4)
    out = center + (corr-corr[4]) * np.sqrt(1+1/blocks)
    if pzero is not None:
        out[_Q[:, None] <= pzero] = 0
    return out


def _sum(x):
    c = np.empty(len(x)+1)
    c[0] = 0
    x.cumsum(out=c[1:])
    return c


def _cycles(n,m,freq):
    known, day = _calendar(m,freq)
    P = sorted(k for k in known if 2 <= k <= n//3)
    return (P[0] if P else 1), P, day


def _fill(x,v,b,p):
    # Estimate phase offsets in the prefix, carry only level across a gap.
    k = b//p
    z = x[:k*p].reshape(k,p)
    ok = v[:k*p].reshape(k,p)
    mu = (z*ok).sum(1)/ok.sum(1).clip(1)
    a = np.sort(np.where(ok,z-mu[:,None],np.inf),0)
    count = ok.sum(0)
    phase = np.where(count,a[count//2,np.arange(p)],0)
    j = np.flatnonzero(~v)
    i = np.maximum.accumulate(np.arange(len(x))*v)[j]
    level = x[i]-phase[i%p]
    filled = level+phase[j%p]
    if x[:b].min()>=0:
        filled = filled.clip(0)
    x[j] = filled
    return x


def _box(x,w):
    if not w:
        return x
    c = np.concatenate((x[...,-w:],x,x[...,:w],x[...,:1]),axis=-1)
    c[...,-1] = 0
    c = c[...,::-1].cumsum(-1)[...,::-1]
    k = 2*w+1
    return (c[...,:-k]-c[...,k:])/k


def _median(x,axis=None):
    if axis is None:
        x = x.ravel()
        axis = 0
    n = x.shape[axis]
    k = n//2
    if n<=64:
        y = np.sort(x,axis)
        return .5*(y[k]+y[(n-1)//2] if axis==0 else y[:,k]+y[:,(n-1)//2])
    y = np.partition(x,k,axis)
    a = y[k] if axis==0 else y[:,k]
    if n%2:
        return a
    return .5*(a+(y[:k].max(0) if axis==0 else y[:,:k].max(1)))


def _fold(x,p):
    k = min(40,len(x)//p)
    a = x[-k*p:].reshape(k,p)
    w = p//16
    y = a
    if k >= 4:
        base = _median(a,1)[:,None]
        d = a-base
        d -= _median(d,0)
        s = _box(_median(abs(d),0),w)*1.48
        s += .1*s.mean()+1e-12
        hit = abs(d)>4*s
        if hit.mean() <= .1:
            if hit[-1,-1]:
                last = k*p-1-hit.ravel()[::-1].argmin()
                d.ravel()[last+1:] = 0
            clipped = d.clip(-4*s,4*s)
            a -= d-clipped
            y = a-(clipped-d.clip(-3*s,3*s))
    mid = y.mean(1)
    slope = np.empty_like(mid)
    slope[1:-1] = (mid[2:]-mid[:-2])*.5
    slope[0],slope[-1] = mid[1]-mid[0],mid[-1]-mid[-2]
    y = y-mid[:,None]-slope[:,None]*((np.arange(p)-(p-1)/2)/p)
    weight = np.exp(np.arange(k)/12.)
    weight /= weight.sum()
    def shrink(z):
        m = weight@z
        noise = (weight@weight)*(weight@((z-m)**2).mean(1))/(1-weight@weight)
        return m*max(0,1-2*noise/((m@m)/p+1e-24))
    if not w:
        return shrink(y)
    low = _box(y,w)
    return shrink(low)+shrink(y-low)


def _similar(x,p,b,o,t):
    # Costs use whole weeks finished before the earliest origin.
    k = min(56,b//(7*p)*7)
    z = x[:b//(7*p)*7*p].reshape(-1,p)[-k:]
    lag = np.array([*range(1,15),21,28])
    cost = abs(z[7:]-np.lib.stride_tricks.sliding_window_view(z,8,axis=0).transpose(2,0,1)[-2::-1]).mean(1)
    cost = _box(cost,p//12)
    cost += .25*cost.mean(0)+1e-12
    # Roll leads beyond the window back by complete weeks.
    end = o//p
    days = t//p-end
    shift = days//7*7
    j = t//p-shift-lag[:,None]
    v = (j<end)&(j>=0)
    j = np.minimum(j.clip(0),end-1)
    a = x[j*p+t%p]-x[:len(x)//p*p].reshape(-1,p).mean(1)[j]
    w = (1/cost**4)[(lag[:,None]-1)%7,t%p]*v
    r = a.argsort(0)
    c = np.arange(len(t))
    a,w = a[r,c],w[r,c]
    u = w.cumsum(0)/w.sum(0).clip(1e-90)
    u = ((u-.25)*2).clip(0,1)
    return a[-1]-((a[1:]-a[:-1])*u[:-1]).sum(0)


def _dist(x,ok,p):
    k = len(x)//p
    y = np.where(ok,x,np.inf).reshape(k,p)
    if p > 2:
        y = np.vstack((np.roll(y,1,1),y,np.roll(y,-1,1)))
    a = np.sort(y,0)
    count = np.isfinite(a).sum(0)
    j = (_Q[:,None]*count).astype(int)
    out = a[j,np.arange(p)]
    if not count.all():
        out[:,count==0] = _median(x[ok]) if ok.any() else 0
    return out


def _holt(x,v,h,p):
    n = len(x)
    pos = x.min()>0
    z = x.copy()
    if p>1:
        y = z[-(n//p)*p:].reshape(-1,p)
        scale = y.mean(1,keepdims=True)
        a = y/scale-1 if pos else y-scale
        phase = _median(a,0)
        phase *= max(0,1-((a-phase)**2).mean()/len(a)/(phase@phase/p+1e-15))
        seasonal = phase[(np.arange(n)-n)%p]
        z = z/(1+seasonal).clip(.1) if pos else z-seasonal
    alpha,beta,phi = np.meshgrid([.1,.3,.55,.8,1],[0,.04,.16,.5],[.8,.9,.96,.99,1])
    alpha,beta,phi = alpha.ravel(),beta.ravel(),phi.ravel()
    level,trend = z[0],0
    gain = (phi**np.arange(1,h[-1]+1)[:,None]).cumsum(0)
    err = 0
    residual = np.empty((min(n,len(h)),len(phi)))
    for i in range(1,n):
        j = min(n,i+len(h))
        r = residual[:j-i]
        np.multiply(trend,gain[:j-i],out=r)
        r += level
        r -= z[i:j,None]
        np.abs(r,out=r)
        err += v[i:j]@r
        diff = z[i]-level-phi*trend
        level = level+phi*trend+alpha*diff
        trend = phi*trend+beta*alpha*diff
    w = ((err.min()+1e-12)/(err+1e-12))**8
    pred = level+gain[h-1]*trend
    if p>1:
        seasonal = phase[(h-1)%p,None]
        pred = pred*(1+seasonal) if pos else pred+seasonal
    return pred@(w/w.sum())


def _levels(x,b,p,o,h,H,W):
    # Only complete blocks contribute clipped block means. The uncompleted
    # block at each origin uses its own observed prefix.
    def diff(l):
        return abs(x[l:b]-x[:b-l]).mean()+1e-12
    l = min(H,max(1,b//4))
    drift = np.clip((diff(2*l)/diff(l)-1)/.414,0,1) if b>=4 else 1.
    drift += (1-drift)*max(0,1-b/120)
    noise = max(0,(16*min(1,diff(1)/diff(min(16,b-1)))**2-1)/15)
    future = b==len(x)
    g = p if p>1 else min(8,b)
    z = x[:len(x)//g*g].reshape(-1,g)
    med = _median(z,1)
    k = b//g
    def bound(a,f):
        m = _median(a[:k])
        s = (1.48*_median(abs(a[:k]-m))+1e-12)*f/(1.01-drift)
        return a.clip(m-s,m+s)
    y = bound(med,1.5)[:,None]+bound(z-med[:,None],1.)
    c,r = _sum(x),_sum(y.ravel())
    end = o[:1] if future else o
    e = end//g*g
    w = np.minimum(W[:,None],end)
    j = end-w
    a = (c[end]-c[j])/w
    use = W>=g
    a[use] = (r[e]+(c[end]-c[e])-r[j[use]])/w[use]
    D = a[:-1]-a[1:]
    u = W[:-1,None]
    keep = drift+(1-drift)*np.exp(-h/(2.5*u))*o/(o+2*u)
    keep *= 1-noise*min(1,b/120)/u
    level = a[-1]+(keep*D).sum(0)
    # Two recent shape residuals have zero coefficient in the prior.
    extra = []
    for lag in (p,7*p):
        if p>1 and b>=lag:
            i = o-lag+(h-1)%lag
            end = np.minimum(o,np.maximum(p,(i//p+1)*p))
            extra.append(x[i]-(c[end]-c[end-p])/p)
        else:
            extra.append(np.zeros(len(o)))
    return level,np.vstack((np.broadcast_to(D,(len(D),len(o))),*extra))


def _structure(raw,norm,valid,origin,lead,target,bands,centers,m,freq,h):
    n,T = len(raw),len(target)
    p = _cycles(n,m,freq)[0]
    grid = np.arange(n+h[-1])
    W = np.array([3**j for j in range(10) if 3**j<n]+[n])
    X = np.zeros((len(W)+1,len(origin)))
    err = np.zeros(T)
    route = np.empty(len(origin))
    history = np.zeros((9,T))
    test = np.zeros(T,bool)
    emp = far = None
    std = np.ones(p)
    groups = np.repeat(np.arange(len(bands)),list(map(len,bands)))
    lengths = list(map(len,bands))
    uniform = min(lengths)==max(lengths)
    anchors = np.array(centers)**2
    if uniform:
        dates = target.reshape(len(bands),-1)
        pen = 4*np.maximum(1,dates.shape[1]*anchors/(np.ptp(dates,axis=1)+1))
    start = origin.min()
    # Freeze nuisance estimates at the beginning of each replay batch.
    # Leave about two thirds for replay after the initial fit.
    split = min(2*n//3,max(n//3,3*p))
    cuts = sorted({start,max(start,split),n})
    for b,right in zip(cuts,[*cuts[1:],n+1]):
        ix = np.flatnonzero((origin>=b)&(origin<right))
        if not len(ix):
            continue
        o,d = origin[ix],lead[ix]
        t = o+d-1
        q,P,day = _cycles(b,m,freq)
        observed = raw[:b][valid[:b]]
        mag = abs(observed)
        nonzero = mag[mag>0]
        k = int(.9*(len(nonzero)-1))
        a = np.partition(nonzero,k)[k] if len(nonzero) else 1.
        if len(mag)>=80 and observed.min()>=0:
            idx = [len(mag)//10,len(mag)//2,-len(mag)//20]
            lo,mid,hi = np.partition(mag,idx)[idx]
            log = hi>1.5*lo
            if log:
                a = max(mid,.1*hi,.01*a) or a
        else:
            log = False
        def inverse(z):
            factor = min(a/norm,1e100)
            return ((np.sinh(z.clip(-10,10)) if log else z)*factor).clip(-64,64)
        size = max(b,int(o.max()))
        y = (raw[:size]/a).clip(-64,64)
        if log:
            y = np.arcsinh(y)
        if not valid[:size].all():
            y = _fill(np.where(valid[:size],y,0),valid[:size],b,q)
        x = y.copy()
        s = np.zeros(max(t.max()+1,size))
        short = 0
        active = False
        for j in P:
            shape = _fold(x[:b],j)
            active |= shape.any()
            wave = shape[(grid[:len(s)]-b)%j]
            s += wave
            x -= wave[:size]
            if j==q:
                short = wave
        long = s-short
        off = max(0,b-1536)
        tone = _periodic(x[off:b],P[:2]) if P and b>=100 else None
        if tone is not None:
            wave = tone(grid[:len(s)]-off)
            x -= wave[:size]
            s += wave
        # During warm-up, update a pooled template one complete cycle
        # at a time. Row k can only use rows 0,...,k-1.
        warm = 0
        if not P and p>1 and size>=3*p:
            rows = x[:size//p*p].reshape(-1,p)
            r = rows-rows.mean(1,keepdims=True)
            k = np.arange(1,len(r)+1)
            mu = r.cumsum(0)/k[:,None]
            energy = (mu*mu).mean(1)
            var = (r*r).mean(1).cumsum()/k-energy
            keep = (1-2*var/((energy+1e-24)*np.maximum(1,k-1))).clip(0,1)
            keep[:2] = 0
            bank = np.vstack((np.zeros(p),mu*keep[:,None]))
            x -= bank.ravel()[:size]
            warm = bank[o//p,t%p]
        lv,F = _levels(x,b,q,o,d,len(h),W)
        z = lv+s[t]+warm
        if active and q==day and q>1 and b>=14*q:
            z += .5*(_similar(x+short[:size],q,b,o,t)-short[t])
        # Regress residual corrections on prior forecast errors already seen.
        scale = max(x[:b].std(),1e-9)
        X[:,ix] = (F/scale).clip(-8,8)
        coef = np.zeros((len(bands),len(X)))
        i = 0
        if uniform and b>start:
            U = X[:,:T].reshape(len(X),len(bands),-1).transpose(1,0,2)
            U = U*(dates[:,None,:]<b)
            G = U@U.transpose(0,2,1)
            G.reshape(len(bands),-1)[:,::len(X)+1] += pen[:,None]
            rhs = U@err.reshape(len(bands),-1,1)
            coef = np.linalg.solve(G,rhs)[:,:,0].clip(-.6,.6)
        for g,band in enumerate(bands if b>start and not uniform else ()):
            j = i+len(band)
            ok = target[i:j]<b
            if ok.sum()>=8:
                U = X[:,i:j][:,ok]
                e = err[i:j][ok]
                G = U@U.T
                pen = 4*max(1,len(e)*centers[g]**2/(np.ptp(target[i:j][ok])+1))
                G.flat[::len(U)+1] += pen
                coef[g] = np.linalg.solve(G,U@e).clip(-.6,.6)
            i = j
        if b<n:
            response = (raw[t]/a).clip(-64,64)
            err[ix] = (((np.arcsinh(response) if log else response)-z)/scale).clip(-6,6)
            delta = coef[groups[ix]].T
        else:
            delta = np.array([np.interp(np.sqrt(h),centers,c) for c in coef.T])
        route[ix] = inverse(z+scale*(delta*X[:,ix]).sum(0))
        if b==n:
            if n>200:
                mean = x.mean()
                u = far_level((x-mean)/scale,int(h[-1]))[h-1]
                far = inverse(s[t]+mean+u*scale)
            if q>1 and b>=4*q:
                k = min(b//q,28)
                mat = inverse(y[-k*q:]).reshape(k,q)
                dev = _box(abs(mat-_median(mat,0)).mean(0),max(1,q//24))
                std = (k*(dev+1e-12)/(dev.mean()+1e-12)+4)/(k+4)
        if q==p and p>1 and n>=5*p:
            k = min(28,n//p)
            split = b
            if b<n:
                k = min(k//2,b//p)
                split = max(b,size-k*p-d.max()+1)
                test[ix] = (o>=split)&(o<split+k*p)
            sl = slice(split-k*p,split)
            dist = _dist(y[sl]-long[sl],valid[sl],p)
            quant = inverse(dist[:,(t-split)%p]+long[t])
            if b<n:
                history[:,ix] = quant
            else:
                emp = quant
    return route,tone is not None,far,std,emp,history,test,p


def _predict(x, valid, h, m, freq, raw, norm):
    n = x.size
    periods = _periods(x, m, freq)
    start = max([2, min(n//4, 16)] + periods)
    span = max(512, 8*int(h.size), 8*start)
    end = min(h[-1], max(1, (n-start)//2))
    bands = max(1, round(np.log(end)/np.log(4))) if end > 1 else 0
    anchors = np.geomspace(1, end, 1+bands)
    dates, leads, centers = [], [], []
    for a in anchors:
        t, d = _samples(n, start, span, a)
        ok = valid[t] & valid[t-d]
        if not ok.all():
            t, d = t[ok], d[ok]
            if len(t)<250:
                # Top up sparse bands without evaluating imputed targets.
                lo = max(1,round(.5*a))
                hi = 1 if a==1 else round(1.5*a)
                keep = valid.copy()
                keep[t] = False
                j = np.flatnonzero(keep)
                j = j[j>=start+lo-1]
                width = np.minimum(hi-lo+1,j-start-lo+2)
                lag = lo+(_LEAD[np.arange(len(j))%_BUDGET]*width).astype(int)
                good = np.flatnonzero(valid[j-lag])[-(_BUDGET-len(t)):]
                t = np.concatenate((t,j[good]))
                d = np.concatenate((d,lag[good]))
        if len(t):
            center = np.sqrt(d).mean()
            if not centers or center > centers[-1]:
                dates.append(t)
                leads.append(d)
                centers.append(center)
    if not dates:
        return np.repeat(_empirical(x[valid])[:, None], h.size, axis=1)
    t = np.concatenate(dates)
    d = np.concatenate(leads)
    o = np.concatenate((t-d+1, np.full(h.size, n)))
    features, mass = _forecasts(x, periods, o, np.concatenate((d, h)), h.size)
    future = features[:, len(t):]
    route, tone, far, std, emp, history, test, p = _structure(
        raw, norm, valid, o, np.concatenate((d,h)), t, leads, centers, m, freq, h)
    spread = std[(t-n)%p]
    blend = np.empty(h.size)
    horizon = np.sqrt(h)
    result = np.empty((9, h.size))
    cuts = horizon.searchsorted(centers, side='right')
    i = 0
    for g, center in enumerate(centers):
        size = len(leads[g])
        j = i + size
        target = x[t[i:j]]
        past = features[:, i:j]
        blocks = max(1., min(size, (np.ptp(t[i:j])+1)/center**2))
        i = j
        # Each horizon needs only the two neighboring fits.
        left = cuts[g-1] if g else 0
        right = cuts[g+1] if g+1 < len(cuts) else h.size
        if left >= right:
            continue
        w = _weights(past - target, mass, blocks)
        a = slice(j-size,j)
        f = slice(left,right)
        old, new = w @ past, w @ future[:,f]
        u = np.exp(2*(t[a]-n)/min(span,n))
        ne = min(blocks,u.sum()**2/(u@u))
        r = (u@abs(target-route[a])+1e-12)/(u@abs(target-old)+1e-12)
        share = .5*np.clip((1.15+2/np.sqrt(ne)-r)/.4,0,1)
        share += min(.4,max(0,.9-r))
        if tone:
            share = .9
        fit = old+share*(route[a]-old)
        pred = new+share*(route[len(t)+left:len(t)+right]-new)
        est = _errors(fit,target,pred,blocks,spread[a])
        b = 0.
        if emp is not None:
            ok = test[a]
            if ok.any():
                e = (target-fit)/spread[a]
                train = e[~ok]
                ref = fit+_empirical(train if len(train)>=32 else e)[:,None]*spread[a]
                def loss(q):
                    z = (target-q)[:,ok]
                    return (np.maximum(z,0)-z*(1-_Q[:,None])).mean()+1e-12
                b = np.clip(.4+2*(1-loss(history[:,a])/loss(ref)),0,.8)
        mid = cuts[g] if g else 0
        if left < mid:
            mix = (horizon[left:mid]-centers[g-1])/(center-centers[g-1])
            result[:, left:mid] += (est[:, :mid-left]-result[:, left:mid])*mix
            blend[left:mid] += (b-blend[left:mid])*mix
        blend[mid:right] = b
        result[:, mid:right] = est[:, mid-left:]
    if far is not None:
        diff = far-result.mean(0)
        c = _sum(diff)
        length = min(p,len(h))
        l = (np.arange(len(h))-length//2).clip(0,len(h)-length)
        result += (c[l+length]-c[l])/length*h/(h+n/4)*min(1,(n-200)/200)
    # Phase scaling leaves the blended, bias-adjusted median fixed.
    result = result[4]+(result-result[4])*std[(h-1)%p]
    if emp is not None:
        result += blend*(emp-result)
    if n < 250:
        result += .4*min(1,(250-n)/100)*(_holt(x,valid,h,p)-result[4])
    return result


def predict(y, H, m, freq):
    """Return nine nondecreasing decile forecasts, one column per step."""
    y = np.asarray(y, dtype=float)[-8192:]
    valid = np.isfinite(y)
    h = np.arange(1, H+1)
    if len(y) and valid.all():
        a = y
    else:
        idx = np.flatnonzero(valid)
        if not idx.size:
            return np.zeros((9, H))
        a = y[idx]
        h += len(y)-1-idx[-1]
        y = y[idx[0]:idx[-1]+1]
        valid = valid[idx[0]:idx[-1]+1]
        idx -= idx[0]
    n = len(valid)
    low, high = a.min(), a.max()
    if low == high:
        return np.full((9, H), low)
    with np.errstate(all='ignore'):
        mag = np.abs(a[a != 0])
        k = int(.9*(len(mag)-1))
        scale = np.partition(mag, k)[k]
        z = (a / scale).clip(-64, 64)
        if len(z) >= 10:
            # Limit a single spike, retaining repeated jumps and seasonal peaks.
            bounds = np.partition(z, (1, len(z)-2))
            lo, hi = bounds[1], bounds[-2]
            pad = 4*(hi-lo)
            z = z.clip(lo-pad, hi+pad)
        x = z
        if len(z) != n:
            x = np.zeros(n)
            x[valid] = z
            x = _fill(x, valid, n, _cycles(n,int(m),freq)[0])
        if n < 4 or len(a) < 3:
            out = np.repeat(_empirical(z)[:, None], H, axis=1)
        else:
            out = _predict(x, valid, h, int(m), freq, y, scale)
        if low >= 0:
            np.maximum(out, 0, out=out)
        if high <= 0:
            np.minimum(out, 0, out=out)
        out *= scale
        if not np.isfinite(out).all():
            np.nan_to_num(out, copy=False, nan=a[-1])
        if np.all(a == np.rint(a)):
            np.rint(out, out=out)
            if low == 0 and high == 1:
                np.minimum(out, 1, out=out)
        return np.maximum.accumulate(out, axis=0, out=out)
