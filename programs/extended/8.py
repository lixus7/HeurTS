import numpy as np
from functools import lru_cache

_Q = np.arange(1, 10) / 10


def _periods(x, m, freq, H, auto=True):
    n = len(x)
    f = str(freq).upper()
    digits = f[:len(f) - len(f.lstrip("0123456789"))]
    unit = f[len(digits):].split('-')[0]
    step = int(digits or 1) or 1
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24}.get(unit, 0)
    cal = {'D': (7, 365), 'B': (5, 260), 'W': (52,), 'M': (12,),
           'MS': (12,), 'Q': (4,)}.get(unit, (day, 7*day))
    ps = []
    for p in [int(m)] + [round(c/step) for c in cal]:
        if 2 <= p <= 2*n//3 and p not in ps:
            ps.append(p)
    # Look for a repeated pattern after removing a slow moving baseline.
    if auto and n >= 32 and len(ps) < 3:
        k = min(n//4, max(8, H))
        i = np.arange(n)
        a, b = np.maximum(0, i-k), np.minimum(n, i+k+1)
        cs = np.cumsum(np.r_[0., x])
        d = x - (cs[b]-cs[a])/(b-a)
        size = 1 << (2*n-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(d, size))**2)
        p = np.arange(2, n//3)
        p = p[(ac[p] > ac[p-1]) & (ac[p] >= ac[p+1])]
        if p.size:
            score = ac[p] / (1-p/n)
            score -= .5*np.maximum(0, ac[p//2])
            j = score.argmax()
            if score[j] > .4*ac[0] and p[j] not in ps:
                ps.append(int(p[j]))
    return ps


def _design(n, H, observed):
    # Log-spaced leads, with the same stratified origins for all bands.
    end = min(H, max(1, n//3))
    bands = [1]
    while bands[-1] < end:
        bands.append(min(end, 3*bands[-1]))
    if len(bands) > 2 and bands[-1] < 1.5*bands[-2]:
        bands.pop(-2)
    start = max(n//3, n-max(384, 8*H))
    missing = not observed.all()
    if missing:
        pairs = np.flatnonzero(observed[:-1]&observed[1:])+1
        start = max(n//3,min(start,pairs[-250] if len(pairs)>=250 else n//3))
    ends = np.flatnonzero(observed[start-1:-1])+start
    density = len(ends)/(n-start)
    limit = 255/max(.5,min(density,1-end/(n-start)))
    i = np.arange(min(len(ends), int(np.ceil(limit))))
    # Two irrational rotations avoid synchronizing the grid with a season.
    index = ((i+(.41421356237*i % 1))*len(ends)/max(1, len(i))).astype(int)
    base = np.r_[ends[index], n]
    if missing:
        need = 250-observed[base[:-1]].sum()
        if need>0:
            extra = np.setdiff1d(pairs[pairs>=start],base,assume_unique=True)
            pick = np.linspace(0,len(extra)-1,min(need,len(extra)),dtype=int)
            base = np.sort(np.concatenate((base,extra[pick])))
            i = np.arange(len(base)-1)
    c = np.array(bands)[:, None]
    lo, hi = (c+1)//2, np.minimum((3*c)//2, min(H, n//2))
    h = lo+((i*.61803398875 % 1)*(hi-lo+1)).astype(int)
    t = base[:-1]+h-1
    valid = (t < n) & observed[np.minimum(n-1, t)]
    if missing:
        obs = np.flatnonzero(observed)
        j = np.searchsorted(obs,t)
        l,r = obs[j-1],obs[j.clip(max=len(obs)-1)]
        a,b = l-base[:-1]+1,r-base[:-1]+1
        h = np.where((a>=lo)&((b>hi)|(t-l<=r-t)),a,b)
        valid = (h>=lo)&(h<=hi)
        h = np.clip(h,lo,hi)
    use = valid.any(axis=1)
    return base, h[use], valid[use], c[use]


def _models(x, o, ix, h, ps, H, positive):
    n = len(x)
    cs = np.cumsum(np.r_[0., x])

    def avg(t, w):
        w = np.minimum(t, w)
        return (cs[t]-cs[t-w])/np.maximum(1, w)

    last = x[o-1]
    origin = o[ix]
    carry = last[ix]
    L = 2*H
    level = avg(o, L)
    fast = avg(o, 4)
    # Sample a local median without constructing long sliding windows.
    def median(w):
        r = np.minimum(o, w)
        half = min(15, w//2)
        idx = ((r-1)[:, None]*np.arange(2*half+1)+half)//max(1, 2*half)
        vals = x[o[:, None]-1-idx]
        vals.partition(half, axis=1)
        return vals[:, half]

    med = median(L)
    near = median(min(15, H))
    cols = [last, fast, near, med, level]
    prior = [2, 1, 1, 2, 1]
    b = np.maximum(1, np.minimum(o//2, H))
    recent = avg(o, b)
    slope = np.where(o >= 2, (recent-avg(o-b, b))/b, 0.)
    cols = [col[ix] for col in cols]
    B = b[ix]
    # Carry recent momentum only until the lag of the fast mean wears off.
    cols += [carry - (last-fast)[ix]*np.expm1(-h/1.5),
             carry - slope[ix]*B*np.expm1(-h/B),
             recent[ix] + slope[ix]*((B-1)/2+np.minimum(h, 2*B))]
    prior += [.7, 1, .7]

    # Direct linear prediction via regularized autocovariances of the prefix.
    k = min(24, n//12)
    if k >= 2:
        z = x[:n//3]
        size = 1 << (2*len(z)-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(z-z.mean(), size))**2)
        j = np.arange(k)
        R = ac[abs(j[:, None]-j)]
        R.flat[::k+1] += .003*ac[0]+1e-30
        # One solve for all horizons. Covariances vanish beyond the prefix.
        steps = np.arange(min(h.max(), len(z))+1)
        cov = ac[np.minimum(steps+j[:, None], len(z))]
        A = (np.linalg.solve(R, np.eye(k)) @ cov).T
        past = x[np.maximum(0, o[:, None]-1-j)] - level[:, None]
        cols.append(level[ix] + np.einsum('ij,ij->i', past[ix], A[np.minimum(h, len(z))]))
        prior.append(1.5)

    for p in ps:
        cycles = np.minimum(o//p, 8)
        reps = cycles[ix]
        offset = -h % p
        pos = origin-1-offset
        j = np.arange(8)[:, None]
        vals = x[np.maximum(0, pos-p*j)]
        ok = origin >= p
        cols.append(np.where(ok, vals[0], carry))
        prior.append(1)
        if n < 2*p:
            continue
        mask = j < reps
        pattern = np.sum(vals*mask, axis=0)/np.maximum(1, reps)
        one = avg(o, p)
        shift = one-avg(o, p*cycles)
        adjusted = pattern + shift[ix]
        # Extrapolate the change between blocks of complete cycles.
        w = np.maximum(1, np.minimum(o//(2*p), 3))*p
        trend = (avg(o, w)-avg(np.maximum(o-w, 0), w))/w
        trend = np.where(o >= 2*p, trend, slope)
        drift = trend[ix]*((reps-1)*p/2 + np.minimum(h+offset, 2*w[ix]))
        prev = x[np.maximum(0, o-1-p*j)]
        anchor = np.sum(prev*(j < cycles), axis=0)/np.maximum(1, cycles)
        correction = (last-anchor-shift)[ix]*np.exp(-h/min(24, max(2, p/6)))
        for col in (pattern, adjusted+correction, pattern+drift):
            cols.append(np.where(ok, col, carry))
        prior += [1.5, 1, .7]
        if positive:
            # Keep phases near zero during a proportional change of level.
            ratio = shift / (np.maximum(one-shift, 0)+.25*level+1e-30)
            scaled = pattern * (1+np.clip(ratio, -1, 1)[ix])
            cols.append(np.where(ok, scaled, carry))
            prior.append(1)
        if n >= 3*p:
            # Lower median is a conservative candidate for intermittent demand.
            ordered = np.where(mask.T, vals.T, 2.)
            ordered.sort(axis=1)
            mid = ordered[np.arange(len(h)), (reps-1)//2]
            cols.append(np.where(ok, mid, carry))
            prior.append(1)
    return np.array(cols), np.array(prior)


def _fit(e, prior, effective):
    # Soft model selection followed by mirror descent on absolute loss.
    loss = abs(e).sum(axis=2)
    best = loss.min(axis=1, keepdims=True) + 1e-30
    strength = np.minimum(12, 3+np.sqrt(effective))
    w = prior*(best/(loss+1e-30))**strength
    w /= w.sum(axis=1, keepdims=True)
    for _ in range(5):
        signs = np.sign(np.einsum('bm,bmi->bi', w, e))
        g = np.einsum('bmi,bi->bm', e, signs)/best
        w *= np.exp(np.clip(-.6*g, -5, 5))
        w /= w.sum(axis=1, keepdims=True)
    return w


def _forecast(x, observed, H, gap, m, freq, positive, raw, calendar, unit):
    n = len(x)
    ps = _periods(x, m, freq, H)
    base, hs, valid, c = _design(n, H, observed)
    if not len(c):
        return np.full((9, H), x[-1])
    future = np.arange(1, H+1)+gap
    ix = np.r_[np.tile(np.arange(len(base)-1), len(c)), np.full(H, len(base)-1)]
    F, prior = _models(x, base, ix, np.r_[hs.ravel(), future], ps, H, positive)
    truth = x[np.minimum(n-1, base[:-1]+hs-1)]
    E = truth[:, None, :]-F[:, :-H].reshape(len(F), *hs.shape).transpose(1, 0, 2)
    E *= valid[:, None, :]
    count = valid.sum(axis=1, keepdims=True)
    effective = np.minimum(count, n/c)
    w = _fit(E, prior, effective)
    resid = np.einsum('bm,bmi->bi', w, E)
    point = w @ F[:, -H:]

    o = base[:-1]
    targets = o+hs-1
    P = [q for q in calendar if 3*q<=n]
    week = next((v for v in P if 7*v in calendar and n>=14*v),0)
    if not P:
        z = raw[:o[0]]
        P = [q for q in _periods(z/(abs(z).max() or 1.),m,freq,H) if 3*q<=len(z)]
    hist, pred, meta = _structure(raw,observed,P,o,targets,c,valid,future,H,unit,week)
    p = min(P,default=1)
    err = (truth-hist)*valid
    importance = np.exp(2*(targets-n)/(n-o[0]))
    ratio = ((importance*abs(err)).sum(1,keepdims=True)+1e-15)/(
        (importance*abs(resid)).sum(1,keepdims=True)+1e-15)
    share = .5*np.clip((1.15+2/np.sqrt(effective)-ratio)/.4,0,1)
    share += np.clip(.8-ratio,0,.4)
    if meta[-1] is not None:
        share[:] = .9
    resid += share*(err-resid)
    point += share*(pred-point)
    _far(point,meta,p,future)

    # Learn how absolute errors vary with local volatility and level.
    d = np.cumsum(np.r_[0., abs(np.diff(x))])
    start = np.maximum(0, base-1-max(24, H))
    vol = (d[base-1]-d[start])/np.maximum(1, base-1-start)
    vol += .25*d[-1]/n + 1e-30
    proxies = [(vol[:-1], vol[-1])]
    if positive:
        floor = .05*x.mean()+1e-30
        proxies.append((np.maximum(0, truth-resid)+floor, np.maximum(0, point)+floor))
    scale = 1.
    fs = 1.
    for a, b in proxies:
        r = abs(resid)/scale
        v = np.log(a)
        mean = (v*valid).sum(1, keepdims=True)/count
        v = (v-mean)*valid
        var = (v*v).sum(1, keepdims=True)/count
        coef = (v*r).sum(1, keepdims=True)/(r.sum(1, keepdims=True)*(var+.1)+1e-30)
        coef = np.clip(coef*effective/(effective+8), 0, 1)
        scale = scale*np.exp(coef*v)
        fs = fs*np.exp(coef*(np.log(b)-mean))

    phi = _phase(x,p)
    phase = phi[(targets-n)%p]
    future_scale = phi[(future-1)%p]
    center0 = np.sort(np.where(valid,resid/scale,np.inf),1)
    errors = np.sort(np.where(valid, resid/scale/phase, np.inf), axis=1)
    pos = np.clip(_Q*count-.5, 0, count-1)
    low = pos.astype(int)
    row = np.arange(len(c))[:, None]
    q = errors[row, low] + (errors[row, np.ceil(pos).astype(int)]-errors[row, low])*(pos-low)
    center = q[:, 4:5]
    # Pool thin bands between constant and random-walk scale (h**.25).
    spread = q-center
    root = c**.25
    pooled = (spread/root*count).sum(0)/count.sum()
    spread = (count*spread+8*root*pooled)/(count+8)
    spread *= 1+.35/np.sqrt(effective)
    spread *= 1+.25*share/np.sqrt(np.maximum(1,n/p))
    center = (center0[row,(count-1)//2]+center0[row,count//2])/2
    bias = center*effective/(effective+6)
    out = point[:, None, :] + (spread[:,:,None]*future_scale+bias[:,:,None])*fs[:, None, :]

    t = np.interp(np.sqrt(future), np.sqrt(c[:, 0]), np.arange(len(c)))
    i = t.astype(int)
    j = np.minimum(i+1, len(c)-1)
    a = np.arange(H)
    result = out[i, :, a].T*(1-(t-i)) + out[j, :, a].T*(t-i)
    if future[-1] > c[-1, 0] and len(c) >= 2:
        widths = spread[:, -1]-spread[:, 0]
        power = np.log((widths[-1]+1e-30)/(widths[0]+1e-30))/np.log(c[-1, 0]/c[0, 0])
        growth = np.minimum(2, np.maximum(1, future/c[-1, 0])**np.clip(power, 0, .5))
        result += (result-result[4])*(growth-1)
    _empirical(result,(raw/unit).clip(-1e10,1e10),observed,p,meta,valid,o,targets,c,future,resid,
               spread,bias,scale,phase,t)
    if n<250:
        per = min(calendar,default=p)
        result += .4*min(1,(250-n)/100)*(_holt(x,per,future)-result[4])
    return result


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return nine ordered quantiles, one column per future observation."""
    finite = np.flatnonzero(np.isfinite(y))
    if not finite.size:
        return np.zeros((9, H))
    a, b = finite[0], finite[-1]+1
    raw = y[finite]
    if len(raw) < 3 or raw.min() == raw.max():
        return np.full((9, H), raw[-1])
    positive = raw.min() >= 0
    counts = positive and np.all(raw == np.rint(raw))
    # Bound isolated extremes but keep steps supported by adjacent values.
    if len(raw) >= 4:
        k = max(1, len(raw)//100)
        lo, hi = np.partition(raw, [k, -k-1])[[k, -k-1]]
        if hi == lo and k > 1:
            lo, hi = np.partition(raw, [1, -2])[[1, -2]]
        margin = 3*(hi-lo)
        lo = min(lo-margin, np.maximum(raw[:-1], raw[1:]).min())
        hi = max(hi+margin, np.minimum(raw[:-1], raw[1:]).max())
        raw = np.clip(raw, lo, hi)
        if lo == hi:
            return np.full((9, H), lo)
    unit = np.max(abs(raw))
    ok = np.isfinite(y[a:b])
    x = np.zeros(b-a)
    x[ok] = raw/unit
    calendar = sorted(_periods(x,m,freq,H,False))
    x = _fill(x,ok,min(calendar,default=1),len(x))
    original = np.where(ok,y[a:b],0)
    out = _forecast(x,ok,H,len(y)-b,m,freq,positive,original,calendar,unit)
    out = np.clip(out, 0 if positive else -3, 3)*unit
    if counts:
        out = np.rint(out)
    return np.maximum.accumulate(np.nan_to_num(out, nan=raw[-1]), axis=0)


def _basis(f, u):
    z = (2*np.pi*f[:,None])*u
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
    c = np.r_[0., x.cumsum()]
    return (c[b]-c[a])/(b-a)


@lru_cache(16)
def _grid(n):
    u = np.arange(n)-n/2
    N = 1 << (4*n-1).bit_length()
    return u,N,-(-10*N//n),np.hanning(n)


def _tones(d, share):
    n = len(d)
    u,N,lo,win = _grid(n)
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
        g = np.append(f, (j+s)/N)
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
        step = _ls(np.concatenate((B, slope)), d - c @ B, .01)[2*k:]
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
    s = np.array(s); W = np.array(W+([n] if W[-1] < n else [])); L = np.arange(n+T+2.)
    tau = [t for t in (2., 8., 32., 128., 512., 2048.) if t <= max(2, n/5)]
    C = np.array([(L == 0)*1.]+[np.exp(-L/t) for t in tau]+[(1+L/t)*np.exp(-L/t) for t in tau]+[-.5*L])
    P = np.c_[np.zeros(len(C)), np.cumsum(C, 1)]; v = np.c_[np.zeros(len(C)), np.cumsum(2*P[:, 1:]-C[:, :1], 1)]
    A = ((4*v[:, s]-v[:, 2*s])/(2*s*s)).T; I, J = W[:, None], W[None]
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J)
    h = np.unique(np.geomspace(1,T,80).round().astype(int))
    X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, h, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T):
    n = len(z); s, W, A, Kd, h, Xd = _table(n, T); c = np.r_[0., np.cumsum(z)]
    g = np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]); w = 1/(g+.01*g.max()+1e-12)
    D = A*w[:, None]; nr = np.sqrt((D*D).sum(0))+1e-12; D = D/nr; G = D.T@D; b = D.T@(g*w); e = .03*np.eye(len(G))
    on = (np.linalg.solve(G+e, b) > 0)*1.; q = np.maximum(np.linalg.solve(G*on*on[:, None]+e, b*on), 0)/nr
    Kq = np.einsum('i,ijk->jk',q,Kd); Kq += (1e-5*Kq[0, 0]+1e-10)*np.eye(len(Kq))
    m = (c[-1]-c[n-W])/W
    B = np.linalg.solve(Kq.T,m[:-1]-m[-1])
    return m[-1]+np.interp(np.arange(1,T+1),h,np.einsum('ij,ijk->k',q[:,None]*B,Xd))


def ridge(r, H):
    T = len(r); sz = [1]
    while sz[-1]*4 <= T/10: sz.append(sz[-1]*4)
    sz = np.array(sz); first = max(sz[-1]+1, int(T*.267)); lim = max(1, int(T*.467)); e = [1]
    while e[-1]*3 <= lim: e.append(e[-1]*3)
    if lim > 1.4*e[-1]: e.append(lim)
    s = np.r_[0., r.cumsum()]; t = np.arange(first, T+1, max(1, T//240)); base = s[t]/t
    X = -np.diff(np.vstack(((s[t]-s[t-sz[:,None]])/sz[:,None],base)),axis=0)
    last = -np.diff(np.append((s[T]-s[T-sz])/sz,s[T]/T))
    u = np.array(e)[:,None]
    lo = np.roll(u,1); lo[0] = 0
    h = (lo+1+u)/2
    mask = t+u <= T
    y = (s[np.minimum(T,t+u)]-s[np.minimum(T,t+lo)])/(u-lo)-base
    F = X*mask[:,None]
    pen = (h+1)/T*mask.sum(1,keepdims=True)*(r.var()+1e-6)
    A = F@X.T+pen[:,:,None]*np.eye(len(sz))
    b = np.einsum('ijk,ik->ij',F,y)+pen*sz/(h+sz)
    K = np.linalg.solve(A,b[:,:,None])[:,:,0].clip(-.15,1.15)@last
    return s[T]/T+np.interp(np.arange(1,H+1),np.append(h,T),np.append(K,K[-1]/2))


def far_level(z, H):
    lo, hi = z.min(), z.max()
    return (krig(z, H).clip(lo, hi)+ridge(z, H).clip(lo, hi))/2


def _fill(x, ok, p, k):
    if ok.all():
        return x
    i = np.arange(len(x))
    a = i[:k][ok[:k]]
    g = a//p
    l = np.bincount(g, x[a])/np.maximum(1, np.bincount(g))
    u = np.full(((k+p-1)//p*p,), np.inf)
    u[a] = x[a]-l[g]
    u = u.reshape(-1, p)
    j = np.maximum(0, np.isfinite(u).sum(0)-1)
    u.sort(0)
    v = np.arange(p)
    b = (u[j//2,v]+u[(j+1)//2,v])/2
    b[~np.isfinite(b)] = 0
    level = np.maximum.accumulate(i*ok)
    return np.where(ok, x, b[i%p]+x[level]-b[level%p])


def _blur(a, r):
    if not r:
        return a
    b = np.concatenate((a[..., -r-1:], a, a[..., :r]), -1).cumsum(-1)
    w = 2*r+1
    return (b[..., w:]-b[..., :-w])/w


def _med(a,axis=-1):
    b = np.sort(a.T if axis==0 else a)
    n = b.shape[-1]
    return (b[...,n//2]+b[...,(n-1)//2])*.5


@lru_cache(32)
def _cycles(n):
    i = np.arange(n+1)
    j = np.maximum(0,i-32)
    w = np.maximum(1,i-j)
    den = w*(3*w+1)/2
    eff = den**2/(w*(2*w*w+w+(w+1)*(2*w+1)/6))
    return i,j,w,den,eff


def _pattern(x, p, k, o, t):
    n = len(x)
    b = n%p
    a = x[b:].reshape(-1,p)
    m = max(0, (k-b)//p)
    u = a.copy()
    if m >= 4:
        d = a-_med(a)[:,None]
        e = d-_med(d[:m],0)
        scale = 1.48*_blur(_med(abs(e[:m]),0), max(1,p//24))
        bad = abs(e[:m]) > 4*scale
        if bad.mean() <= .1:
            end = np.flatnonzero(~bad.ravel())[-1]+1
            v = e[:m]-np.clip(e[:m],-4*scale,4*scale)
            a.ravel()[:end] -= v.ravel()[:end]
            u -= e-np.clip(e,-3*scale,3*scale)
            u.ravel()[end:m*p] = a.ravel()[end:m*p]
    l = u.mean(1)
    u -= l[:,None]+np.diff(l,prepend=l[0])[:,None]*((np.arange(p)+.5)/p-.5)

    # Linear recency weights on at most 32 completed cycles.
    if k == n:
        u = u[-32:]
        w = np.arange(len(u)+1,2*len(u)+1,dtype=float)
        w /= w.sum()
        eff = 1/(w@w)
        def final(v):
            q = w@v
            en = q@q
            var = w@np.einsum('ij,ij->i',v,v)-en
            return q*max(0,1-2*var/((eff-1)*(en+1e-30)))
        smooth = _blur(u,max(1,p//16))
        pat = final(smooth)+final(u-smooth)
        hist = pat[(np.arange(n)-b)%p]
        x -= hist
        return pat[(t-b)%p],hist
    i,j,w,den,eff = _cycles(len(a))
    def avg(v):
        s = np.empty((len(i),v.shape[1]))
        s[0] = 0
        np.cumsum(v,0,out=s[1:])
        c = np.empty_like(s)
        c[0] = 0
        np.cumsum(v*i[1:,None],0,out=c[1:])
        return (c-c[j]+(w-j)[:,None]*(s-s[j]))/den[:,None]
    smooth = _blur(u,max(1,p//16))
    v = np.stack((smooth,u-smooth),1)
    q = avg(np.concatenate((v.reshape(len(a),-1),np.einsum('ijk,ijk->ij',v,v)),1))
    shape = q[:,:-2].reshape(-1,2,p)
    en = np.einsum('ijk,ijk->ij',shape,shape)
    f = np.clip(1-2*(q[:,-2:]-en)/((eff[:,None]-1)*(en+1e-30)+1e-30),0,1)
    f[:3] = 0
    pat = np.einsum('ij,ijk->ik',f,shape)
    s = pat[np.maximum(0,(o-b)//p),(t-b)%p]
    ix = np.arange(n)-b
    x -= pat[np.maximum(m,ix//p),ix%p]
    return s,0


def _similar(x, p, o, t, shape):
    n = len(x)
    days = n//p
    b = n%p
    a = x[b:].reshape(days,p)
    # Cost by weekday distance, stop before the target week.
    lag = np.arange(1,8)
    j = np.arange(days)[:,None]-lag
    d = abs(a[:,None,:]-a[j])*(j>=0)[:,:,None]
    a = a-a.mean(1,keepdims=True)
    if o[0]==n:
        cost = _blur(d.sum(0,keepdims=True),max(1,p//24))/(days-lag)[:,None]
    else:
        cost = _blur(d.cumsum(0)[6::7],max(1,p//24))/np.maximum(1,j[6::7]+1)[:,:,None]
    cost += .25*cost.mean(1,keepdims=True)+1e-15
    active = (shape!=0)&(t<o+28*p)&(o>=b+14*p)
    r = (t[active]-b)//p
    c = (t[active]-b)%p
    last = np.broadcast_to((o-b)//p,t.shape)[active]
    stop = np.minimum(len(cost),last//7)-1
    L = np.array([*range(1,15),21,28])[:,None]
    idx = r-L
    v = a[np.clip(idx,0,days-1),c]
    wt = cost[stop,(L-1)%7,c]**-4
    wt *= (idx>=0)&(idx<last)
    order = v.argsort(0)
    v = np.take_along_axis(v,order,0)
    w = np.take_along_axis(wt,order,0).cumsum(0)
    w = np.clip(w/(w[-1]+1e-90)-.25,0,.5)
    shape[active] += v[-1]*w[-1]+((v[:-1]-v[1:])*w[:-1]).sum(0)-w[-1]*shape[active]


def _path(raw, ok, k, P, p, week, o, t, H):
    n = len(raw)
    x = raw.copy()
    a = x[:k][ok[:k]]
    unit = 0
    if len(a)>=96 and a.min()>=0:
        j = len(a)//20
        lo, med, hi = np.partition(a,[j,len(a)//2,-j-1])[[j,len(a)//2,-j-1]]
        if hi>1.5*lo:
            unit = max(med,hi*.1,1e-15)
            x = np.arcsinh(x/unit)
    x = _fill(x,ok,p,k)
    y = x.copy()
    s = np.zeros_like(t,float)
    long = [np.zeros(t.shape[1]),np.zeros(n)]
    for q in P:
        h,history = _pattern(x,q,k,o,t)
        s += h
        if q>p and k==n:
            long[0] += h[0]
            long[1] += history
    b = max(0,k-1536)
    z = _periodic(x[b:k], [q for q in P if 3*q<=k-b][:2]) if P and 3*p<=k-b else None
    if z is not None:
        tone = z(np.arange(max(n,t.max()+1))-b)
        x -= tone[:n]
    if week and np.any(s):
        _similar(y-tone[:n] if z is not None else y,week,o,t,s)
    if z is not None:
        s += tone[t]

    def diff(l):
        return abs(x[l:k]-x[:k-l]).mean()
    walk = 1.
    noise = 0.
    if k>=4:
        l = min(H,max(1,k//4))
        walk = np.clip((diff(2*l)/(diff(l)+1e-15)-1)/.414,0,1)
        noise = min(1.,diff(1)/(diff(min(15,k-1))+1e-15))**2
        walk = max(walk,1-k/100)
    # Long means use robust block levels only for finished blocks.
    size = p if p>1 else min(9,k)
    b = n%size
    d = x[b:].reshape(-1,size)
    l = _med(d)
    m = (k-b)//size
    r = d-l[:,None]
    m = max(0,m)
    center = _med(l[:m]) if m else 0
    limit = 1.48*(1+3*walk)
    band = limit*_med(abs(r[:m]).ravel()) if m else np.inf
    width = 1.5*limit*_med(abs(l[:m]-center)) if m else np.inf
    clean = x.copy()
    clean[b:] = (np.clip(l,center-width,center+width)[:,None]+r.clip(-band,band)).ravel()
    cs = np.r_[0.,x.cumsum()]
    delta = np.r_[0.,(clean-x).cumsum()]
    W = 3**np.arange(int(np.ceil(np.log(n)/np.log(3))))
    windows = np.minimum(o,np.append(W,n)[:,None])
    left = o-windows
    right = np.maximum(0,o-(o-b)%size)
    adj = delta[right]-delta[np.minimum(left,right)]
    means = (cs[o]-cs[left]+adj*(windows>=size))/windows
    base = means[-1]
    X = np.empty((len(t),len(W)+2*(p>1),t.shape[1]))
    X[:,:len(W),:] = means[:-1]-means[1:]
    if p>1:
        day = week or p
        for col,lag in enumerate((day,7*day),len(W)):
            j = t-lag
            start = np.maximum(0,j-(j-n)%day)
            end = np.minimum(o,start+day)
            X[:,col] = np.where((j>=0)&(j<o),x[j.clip(0,n-1)]-
                (cs[end]-cs[start.clip(max=n)])/np.maximum(1,end-start),0)
    return X, base+s, y[np.minimum(t,n-1)], (walk,noise,W), (unit,s,long,x,z)


def _inv(x,u):
    return u*np.sinh(x.clip(-40,40)) if u else x


def _structure(raw, ok, P, o, t, c, valid, future, H, unit, week):
    n = len(raw)
    p = min(P,default=1)
    k = o[0]
    norm = abs(raw[:k]).max() or 1.
    replay = (raw/norm).clip(-1e10,1e10)
    X, a, y, prm, old = _path(replay,ok,k,P,p,week,o,t,H)
    y -= a
    x = (raw/unit).clip(-3,3)
    F, b, _, full, meta = _path(x,ok,n,P,p,week,np.array([n]),(n-1+future)[None],H)

    def prior(par, length):
        d,e,W = par
        coef = d+(1-d)*np.exp(-c/(2.5*W))/(1+2*W/length)
        coef *= 1-e/np.sqrt(W)
        return np.pad(coef,((0,0),(0,X.shape[1]-len(W))))

    def fit(limit, par):
        coef = prior(par,limit)
        # Train only on responses known by the start of each fold.
        g = valid*(t<limit)
        if not g.any():
            return coef
        w = g*np.exp((t-limit)/(n-k))
        V = X*w[:,None]
        G = V@X.transpose(0,2,1)
        r = y-np.einsum('bi,bij->bj',coef,X)
        penalty = (np.sum(w*r*r,1)+G.trace(axis1=1,axis2=2)*.1)*(
            4/np.maximum(1,np.minimum(g.sum(1),(limit-k)/c[:,0])))+1e-20
        sol = np.linalg.solve(G+penalty[:,None,None]*np.eye(X.shape[1]),
                              V@r[:,:,None])
        return (coef+sol[:,:,0]).clip(-.25,1.25)

    mid = (n+k)//2
    j = np.searchsorted(o,mid)
    a[:,:j] += np.einsum('bi,bij->bj',prior(prm,k),X[:,:,:j])
    a[:,j:] += np.einsum('bi,bij->bj',fit(mid,prm),X[:,:,j:])
    pred = b+fit(n,full)@F[0]
    history = (_inv(a,old[0])*(norm/unit)).clip(-1e10,1e10)
    return np.nan_to_num(history), _inv(pred,meta[0]), meta


def _phase(x,p):
    k = min(32,len(x)//p)
    if k<4 or p==1:
        return np.ones(p)
    a = x[-k*p:].reshape(k,p)
    d = _blur(abs(a-_med(a,0)).mean(0), max(1,p//24))
    return (4+k*(d+1e-15)/(d.mean()+1e-15))/(4+k)


def _far(point, meta, p, future):
    u,s,_,z,_ = meta
    n = len(z)
    if n<=200:
        return
    std = z.std()+1e-15
    v = far_level((z-z.mean())/std,int(future[-1]))[future-1]*std+z.mean()
    d = _inv(s+v,u)-point
    w = min(p,len(future))
    i = np.clip(np.arange(len(future))-w//2,0,len(future)-w)
    a = np.pad(d.cumsum(1),((0,0),(1,0)))
    point += (a[:,i+w]-a[:,i])/w*future/(future+n/4)*min(1,(n-200)/200)


def _empirical(out,x,ok,p,meta,valid,o,t,c,future,resid,spread,bias,scale,phase,band):
    n = len(x)
    k = min(28,n//p)
    if p==1 or k<5:
        return
    unit,_,long,_,_ = meta
    def dist(z,seen):
        a = np.where(seen,z,np.inf).reshape(-1,p)
        a = np.concatenate((np.roll(a,1,1),a,np.roll(a,-1,1)))
        a.sort(0)
        count = np.isfinite(a).sum(0)
        pos = np.maximum(0,_Q[:,None]*(count-1))
        i = pos.astype(int)
        j = np.arange(p)
        l = a[i,j]
        return l+(a[np.ceil(pos).astype(int),j]-l)*(pos-i)

    # Use an earlier split for bands longer than half the sample.
    mid = n-(k-k//2)*p
    train = k//2*p
    shifts = np.minimum(np.maximum(0,(c[:,0]-n+mid+p-1)//p)*p,
                        (mid-train)//p*p)
    sample = np.empty((len(c),9,p))
    for d in np.unique(shifts):
        cut = mid-d
        sample[shifts==d] = dist(x[cut-train:cut],ok[cut-train:cut])
    i,j = np.nonzero(valid&(o>=mid-shifts[:,None])&(t>=mid))
    time = t[i,j]
    e = x[time,None]-sample[i,:,(time-n)%p]
    use = np.isfinite(e[:,0])
    r = resid[i,j,None]-(spread[i]*phase[i,j,None]+bias[i])*scale[i,j,None]
    def loss(z):
        v = (z[use]*_Q-np.minimum(z[use],0)).sum(1)
        return np.bincount(i[use],v,minlength=len(c))
    a,b = loss(e),loss(r)
    wt = np.clip(.4+2*(b-a)/(b+1e-15),0,.8)*(np.bincount(i[use],minlength=len(c))>0)
    z = x[-k*p:]
    add = long[0]
    if np.any(add):
        z = (np.arcsinh(z/unit) if unit else z)-long[1][-k*p:]
    emp = dist(z,ok[-k*p:])[:,(future-1)%p]
    if np.any(add):
        emp = _inv(emp+add,unit)
    out += np.interp(band,np.arange(len(c)),wt)*np.where(np.isfinite(emp),emp-out,0)


def _holt(x,p,future):
    n = len(x)
    i = np.arange(n)
    y = x
    mul = x.min()>0
    season = 1. if mul else 0.
    if p>1 and n>=2*p:
        a = x[n%p:].reshape(-1,p)
        b = a.mean(1,keepdims=True)
        d = a/b-1 if mul else a-b
        pattern = np.median(d,0)
        strength = np.clip(1-abs(d-pattern).mean()/(abs(d).mean()+1e-15),0,1)
        pattern = (pattern-pattern.mean())*strength
        if mul:
            pattern = np.maximum(.05,1+pattern)
            y = x/pattern[(i-n)%p]
        else:
            y = x-pattern[(i-n)%p]
        season = pattern[(future-1)%p]
    alpha,beta,phi = np.indices((5,5,4)).reshape(3,-1)
    alpha = np.array([.05,.2,.45,.75,1])[alpha]
    beta = np.array([0,.03,.1,.3,.7])[beta]
    phi = np.array([.8,.93,.98,1.])[phi]
    level = np.empty((n,len(phi)))
    slope = np.zeros_like(level)
    level[0] = y[0]
    for j in range(1,n):
        v = phi*slope[j-1]
        err = alpha*(y[j]-level[j-1]-v)
        level[j] = level[j-1]+v+err
        slope[j] = v+beta*err
    steps = np.arange(1,max(n,future[-1])+1)[:,None]
    mult = np.where(phi==1,steps,phi*(1-phi**steps)/(1-phi))
    h = np.arange(1,min(n,future[-1]+1))
    loss = np.zeros(len(phi))
    for r in np.array_split(h,1+len(h)//24):
        j = np.minimum(16,n-r)
        g = np.arange(j.max())[:,None]
        a = (g*(n-r)/j).astype(int).clip(max=n-r-1)
        e = abs(level[a]+slope[a]*mult[r-1]-y[a+r,None])
        loss += (e*((g<j)/j)[:,:,None]).sum((0,1))
    w = ((loss.min()+1e-12)/(loss+1e-12))**6
    point = (level[-1]+slope[-1]*mult[future-1])@(w/w.sum())
    return point*season if mul else point+season
