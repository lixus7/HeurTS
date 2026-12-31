import numpy as np


_Q = np.arange(1, 10) / 10.


def _mean(prefix, running, w):
    if w >= len(prefix):
        return running
    s = np.empty_like(prefix)
    s[:w] = running[:w]
    s[w:] = (prefix[w:] - prefix[:-w]) / w
    return s


def _cycles(x, m, freq):
    n = len(x)
    # Variance of increments, removing drift and correcting endpoints by lag.
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, size)
    ac = np.fft.irfft(f.real**2 + f.imag**2, size)
    s = np.r_[0., np.cumsum(x*x)]
    c = np.r_[0., np.cumsum(x)]
    l = np.arange(3*n//4 + 1)
    drift = (c[n] - c[l] - c[n-l]) / (n-l)
    d = np.maximum((s[n-l] + s[n] - s[l] - 2*ac[l]) / (n-l) - drift**2, 0.)
    p = np.arange(2, n//2 + 1)
    w = p//2
    a = np.r_[0., np.cumsum(d)]
    ref = np.minimum(a[p]-a[p-w], a[p+w+1]-a[p+1]) / w
    gain = 1 - (d[p]+1e-12) / (ref+1e-12)
    score = gain - 3/np.sqrt(n-p) - p/n

    name = str(freq).strip().lower().split('-')[0]
    suffix = name.lstrip('0123456789')
    num, unit = name[:len(name)-len(suffix)], suffix.strip()
    k = max(1, int(num or 1))
    day = dict(h=24, min=1440, t=1440, s=86400).get(unit)
    hint = [int(m)]
    if day:
        hint += [day//k, 7*day//k]
    else:
        hint += [v//k for v in dict(d=(7,365), b=(5,), w=(52,), m=(12,),
                                   ms=(12,), me=(12,), q=(4,)).get(unit, ())]
    for v in set(hint):
        if 2 <= v <= p[-1]:
            score[v-2] = gain[v-2] - 1/np.sqrt(n-v) - .5*v/n + .08
    score[(d[p] > d[p-1]) | (d[p] > d[p+1])] -= .25
    out = []
    for _ in range(2):
        j = score.argmax()
        if score[j] < .08:
            break
        v = int(p[j])
        out.append(v)
        # A multiple should improve over repeating the shorter pattern.
        alias = (p > v) & (p % v == 0)
        score[alias] -= .85 * max(0., gain[j])
        score[np.abs(p-v) < .15*v] = -np.inf
    return out


def _phase(x, p):
    # Each column contains one phase. Only past cycles enter its average.
    a = np.zeros(((len(x)+p-1)//p, p))
    a.ravel()[:len(x)] = x
    u = a.cumsum(axis=0)
    u[12:] -= u[:-12]
    u /= np.minimum(np.arange(1, len(a)+1), 12)[:, None]
    return u.ravel()[:len(x)]


def _fit(X, y, w, t, k):
    # One regularized regression per lead group, solved in a batch.
    d = X.shape[1]
    ii = np.arange(d)
    Xt = X.swapaxes(1, 2)
    def solve(weights, penalty, extra=0.):
        Z = X * weights[:, None, :]
        A = Z @ Xt
        A[:, 6:9, 6:9] += np.eye(3) * extra * A[:, 6:9, 6:9]
        A[:, ii, ii] += penalty
        return np.linalg.solve(A, Z @ y[..., None]).swapaxes(1, 2)

    var = (w*y*y).sum(1, keepdims=True)
    total = w.sum(1, keepdims=True)
    pilot = solve(w, var/total + 1e-10)
    e = y - (pilot @ X)[:, 0]
    # Sum errors in nonoverlapping blocks to estimate loss of independence.
    ew = e*w
    blocks = t // k
    offsets = (blocks[:, -1]+1).cumsum()
    blocks[1:] += offsets[:-1,None]
    sums = np.bincount(blocks.ravel(), weights=ew.ravel())
    block_power = np.add.reduceat(sums*sums, np.r_[0, offsets[:-1]])
    overlap = np.maximum(1., block_power[:,None]/((ew*ew).sum(1,keepdims=True)+1e-12))
    power = (ew*e).sum(1, keepdims=True)/total
    robust = w / np.sqrt(1 + e*e/(9*power+1e-12))
    pen = (3*power + var/(total*total))*overlap + 1e-10
    coef = solve(robust, pen, (6*overlap/total)[:, :, None])
    return coef[:, 0], overlap


def _errors(z, y, w, vol, overlap):
    n = y.shape[1]
    e = y - z
    w = w/w.sum(1, keepdims=True)
    # Shrunk log-log slope for conditional volatility at each lead.
    center = (w*vol).sum(1,keepdims=True)
    lv = vol - center
    r = np.abs(e)
    cov = (w*lv*np.log(r + .1*(w*r).sum(1,keepdims=True) + 1e-10)).sum(1)
    beta = np.clip(cov / ((w*lv*lv).sum(1) + .04), 0., 1.)
    e /= np.clip(np.exp(beta[:,None]*lv), 1/3, 3)
    grid = np.arange(len(z))[:,None]
    order = e.argsort(axis=1)
    e, z, w = e[grid, order], z[grid, order], w[grid, order]
    # Estimate conditional error quantiles at five fitted levels.
    sd = np.sqrt((w*(z - (w*z).sum(1,keepdims=True))**2).sum(1))
    width = .35*sd + .5*np.sqrt((w*e*e).sum(1)) + 1e-9
    centers = np.sort(z)[:, (_LEVELS*(n-1)).astype(int)]
    u = (centers[:,:,None]-z[:,None,:])/width[:,None,None]
    local = 1 + u*u
    weights = (1/(local*local) + .05 + 15*overlap[:,:,None]/n)*w[:,None,:]
    cdf = weights.cumsum(axis=2) - .5*weights
    cdf /= weights.sum(axis=2, keepdims=True)
    # Offset each CDF into a disjoint interval to do all interpolations at once.
    offset = 2*np.arange(centers.size).reshape(centers.shape + (1,))
    cdf += offset
    query = np.clip(offset + _Q, cdf[:,:,:1], cdf[:,:,-1:])
    q = np.interp(query, cdf.ravel(), np.broadcast_to(e[:,None,:], cdf.shape).ravel())
    q += (q-q[:,:,4:5])*np.minimum(.3, 6*overlap/n)[:,:,None]
    return centers, q, beta, center[:,0]


_LEVELS = np.linspace(.05, .95, 5)
_J = np.arange(448)
_POS = _J + (_J * (2**.5-1) % 1)
_LEAD = .5 + (_J * ((5**.5-1)/2) % 1)


def _forecast(x, mask, h, m, freq):
    n = len(x)
    periods = _cycles(x, m, freq)
    obs = np.flatnonzero(mask)
    warm = int(obs[obs.searchsorted(max([min(8,n//8)] + periods))])
    # Use dyadic leads, stopping while enough history is left to fit.
    cap = min(int(h[-1]), max(1, (n-warm)//6))
    k = (1 << np.arange((cap-1).bit_length()+1))[:, None]
    begin = obs.searchsorted(warm + np.where(k<4, k, 3*k//2))
    if len(obs)-begin[-1,0] < 3:
        return np.repeat(np.quantile(x[mask], _Q)[:,None], len(h), 1)
    count = min(len(_J), len(obs)-begin[0,0])
    t = obs[begin + (_POS[:count]*((len(obs)-begin)/count)).astype(int)]
    step = np.where(k<4, k, np.rint(k*_LEAD[:count]).astype(int))
    i = t-step
    if len(obs) < n:
        # Align the origin to the last observation before the cut. This
        # avoids using an interpolated version of the target as an input.
        prev = np.maximum.accumulate(np.where(mask, np.arange(n), 0))
        i = prev[i]
        step = t-i
    w = np.exp(2*(t-n)/n)
    w /= w.mean(1, keepdims=True)

    # Each lead has two neighboring models. Evaluate its predictors only once.
    high = np.minimum(k[:,0].searchsorted(h), len(k)-1)
    low = np.maximum(high-1, 0)
    mix = np.minimum(1., h/k[low,0]-1.)
    prefix = x.cumsum()
    mu = prefix/np.arange(1,n+1)
    m2,m4,base,m16,m64,m256 = [_mean(prefix,mu,a) for a in (2,4,8,16,64,256)]
    dx = np.diff(x, prepend=x[0])**2
    s = dx.cumsum()
    vol = .5*np.log(_mean(s,s/np.arange(1,n+1),32) + .05*dx.mean() + 1e-12)
    b = base[i]
    u = np.minimum(step/k, 1.5)
    rows = [x[i]-b, m2[i]-b, m4[i]-b, m16[i]-b, m64[i]-b, m256[i]-b,
            mu[i]-b, u, u*(m16[i]-m64[i])]
    end = [v[-1]-base[-1] for v in (x,m2,m4,m16,m64,m256)]
    end += [mu[-1]-base[-1], 1., m16[-1]-m64[-1]]
    for p in periods:
        level = _mean(prefix,mu,p)
        phase = _phase(x,p)
        adj = _phase(x-level,p)
        a = i - ((-step) % p)
        rows.extend((x[a]-b, phase[a]-b, adj[a]+level[i]-b,
                     level[i]-b, x[i]-x[i-p], b-base[i-p]))
        j = n-1 - ((-h) % p)
        end.extend((x[j]-base[-1], phase[j]-base[-1], adj[j]+level[-1]-base[-1],
                    level[-1]-base[-1], x[-1]-x[-1-p], base[-1]-base[-1-p]))
    F = np.stack(rows, axis=1)
    coef, overlap = _fit(F, x[t]-b, w, t, k)
    z = (coef[:,None,:] @ F)[:,0] + b
    centers, q, beta, avg = _errors(z, x[t], w, vol[i], overlap)
    future = np.empty((len(end), len(h)))
    for row, value in zip(future, end):
        row[:] = value
    scale = np.clip(np.exp(beta*(vol[-1]-avg)), 1/3, 3)

    def evaluate(g):
        r = coef[g]
        r[:,7:9] *= np.minimum(h/k[g,0], 1.5)[:,None]
        pred = base[-1] + np.einsum('ij,ji->i', r, future)
        j = np.clip((pred[:,None] > centers[g]).sum(1), 1, centers.shape[1]-1)
        delta = centers[g,j] - centers[g,j-1]
        frac = np.clip((pred - centers[g,j-1])/(delta+1e-12), 0., 1.)
        err = q[g,j-1] + frac[:,None]*(q[g,j]-q[g,j-1])
        return pred + err.T*scale[g]
    if len(k) == 1:
        return evaluate(low)
    return (1-mix)*evaluate(low) + mix*evaluate(high)


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    ids = np.flatnonzero(ok)
    if H == 0 or not len(ids):
        return np.zeros((9,H))
    vals = np.sort(y[ok])
    if vals[-1] == vals[0]:
        return np.full((9,H), vals[0])
    if len(ids) < 8:
        return np.repeat(vals[np.rint(_Q*(len(ids)-1)).astype(int),None], H, 1)
    # Two-stage scaling also handles a large common offset or one huge spike.
    j = max(1, len(vals)//100)
    if vals[j] == vals[-1-j]:
        j = 1
    unit = max(abs(vals[j]), abs(vals[-1-j]))
    if unit == 0:
        return np.zeros((9,H))
    v = np.clip(vals/unit, -8., 8.)
    loc = v[len(v)//2]
    spread = max(v[-1-j]-loc, loc-v[j])
    if spread == 0:
        return np.full((9,H), vals[len(v)//2])
    lo, hi = ids[0], ids[-1]+1
    mask = ok[lo:hi]
    a = np.clip(y[ok]/unit, -8., 8.)
    a = np.clip((a-loc)/spread, -5., 5.)
    lower = -loc/spread if vals[0] >= 0 else -np.inf
    upper = -loc/spread if vals[-1] <= 0 else np.inf
    # Compress a long positive tail on a soft log scale.
    log = vals[0] >= 0 and v[-1-j]-loc > 3*(loc-v[j]) and 0 < loc <= spread
    if log:
        soft = max(loc/spread, .05)
        a = np.log1p((a-lower)/soft)
    x = np.interp(np.arange(lo,hi), ids, a)
    h = np.arange(1, H+1) + len(y)-hi
    try:
        q = _forecast(x, mask, h, m, freq)
    except np.linalg.LinAlgError:
        q = np.repeat(np.quantile(a, _Q)[:,None], H, 1)
    q = np.clip(q, x.min()-.5*np.ptp(x), x.max()+.5*np.ptp(x))
    if log:
        q = soft*np.expm1(q)+lower
    q = np.clip(q, lower, upper)
    result = (q*spread + loc)*unit
    if vals[0] == 0 and vals[len(vals)//10] == 0:
        # Preserve an atom at zero when separated from the positive support.
        result[result < .5*vals[vals.searchsorted(0., side='right')]] = 0.
    return np.maximum.accumulate(np.nan_to_num(result, nan=vals[len(v)//2]), axis=0)
