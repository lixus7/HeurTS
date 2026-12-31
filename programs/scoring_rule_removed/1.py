import numpy as np

sliding_window_view = np.lib.stride_tricks.sliding_window_view

Q = np.arange(1, 10) / 10


def _periods(x, m, freq, ac):
    """Return up to two (period, reliability) pairs, shortest first."""
    n = x.size
    f = str(freq).split('-')[0].lower()
    u = f.lstrip('0123456789')
    step = int(f[:len(f)-len(u)] or 1)
    day = dict(s=86400, t=1440, min=1440, h=24, d=1).get(u, 0)
    year = dict(w=52, b=260, m=12, me=12, ms=12, q=4, qe=4, qs=4)
    prior = [m]
    for p in (day, 7*day, year.get(u, 365*day)):
        if step and p % step == 0:
            prior.append(p//step)

    # Lag variances exclude the average drift at each lag.
    c = np.r_[0., x.cumsum()]
    s = np.r_[0., (x*x).cumsum()]
    lag = np.arange(1, 3*n//4+1)
    count = n-lag
    change = (c[n]-c[lag]-c[count])/count
    ms = (s[count]+s[n]-s[lag]-2*ac[lag])/count
    d = np.r_[0., np.maximum(0, ms-change**2)]
    p = np.arange(2, n//2+1)
    lo, hi = p-p//2, p+p//2
    a = d.cumsum()
    ref = (a[hi]-a[lo-1])/(hi-lo+1)
    power = 1 - d[p]/(ref + 1e-24)
    known = np.zeros(len(p),bool)
    for v in prior:
        if 2 <= v <= n//2:
            known[int(v)-2] = True
    valley = (d[p] <= d[p-1]) & (d[p] <= d[p+1])
    score = power * np.sqrt(1-p/n) + .18*known - .22*np.sqrt(p/n)
    score[~(known | valley) | (ref < 1e-20)] = 0
    j = score.argmax()
    if score[j] < .24:
        return []
    b = p[j]
    # Do not use a harmonic unless it explains additional variation.
    equiv = np.maximum(p,b) % np.minimum(p,b) == 0
    score[equiv & (p >= b) & (d[p] >= .85*d[b]-1e-20)] = 0
    score[abs(p-b) <= b//8] = 0
    k = score.argmax()
    selected = sorted([j,k]) if score[k] > .34 else [j]
    # Shrink a phase mean according to the noise left after n/p repeats.
    return [(p[i], power[i]/(power[i] + (1-power[i])*p[i]/n))
            for i in selected]


def _mean(x, w):
    c = x.cumsum()
    c[w:] -= c[:-w]
    c[w:] /= w
    c[:w] /= np.arange(1,w+1)
    return c


def _fold(x, p, decay):
    # Exponentially weighted averages of each phase, at every cutoff.
    n = len(x)
    if decay == 1:
        sums = np.pad(x, (0, -n % p)).reshape(-1, p).cumsum(0)
        return (sums/np.arange(1, len(sums)+1)[:, None]).ravel()[:n]
    # Finite geometric filter via doubling.
    q = x.copy()
    w = np.ones(n)
    while p < n and decay > 1e-7:
        q[p:] += decay*q[:-p]
        w[p:] += decay*w[:-p]
        p *= 2
        decay *= decay
    return q/w


def _ar(z, c, t, h):
    # Stationary linear projection. Toeplitz covariances give stable
    # multi-step forecasts without recursively feeding back fitted values.
    n = len(z)
    k = min(12, n//8)
    c[0] = c[0]*1.001 + 1e-20
    a = np.arange(k)
    last = min(n-1, h.max())
    B = np.linalg.solve(c[abs(a[:,None]-a)], sliding_window_view(c,k)[:last+1].T).T
    past = sliding_window_view(z,k)[:,::-1]
    return np.einsum('ij,ij->i', B[np.minimum(h,n-1)],past[t-k+1])


def _samples(n, H, gap, start):
    # Stratify by lead time. Spread origins uniformly, varying the
    # lead within a band by a low-discrepancy sequence.
    limit = min(H+gap, n//3)
    ends = np.minimum((3**np.arange(limit.bit_length()+1)-1)//2, limit)
    ends = np.unique(ends)
    size = min(512, 2*n)
    i = np.arange(size)
    h = ends[:-1,None] + 1 + (np.diff(ends)[:,None]*(i*.61803398875 % 1)).astype(int)
    t = start + ((i + (i*np.sqrt(2) % 1))*(n-start-h)/size).astype(int)
    return (np.r_[t.ravel(),np.full(H,n-1)],
            np.r_[h.ravel(),np.arange(gap+1,gap+H+1)], size)


def _quant(x):
    s = np.sort(x)
    v = Q*(s.shape[-1]-1)
    i = v.astype(int)
    return s[...,i] + (s[...,i+1]-s[...,i])*(v-i)


def _fit(X, y, seen, scale, h, size, prior, history, phase):
    # One robust ridge fit per lead band, with a common prior.
    k = X.shape[1]
    A = X.reshape(-1,size,k)
    at = A.swapaxes(1,2)
    target = y.reshape(-1,size)
    lead = h.reshape(-1,size).mean(1)
    S = scale.reshape(-1,size)
    wt = (.1+.9*seen.reshape(-1,size))/S**2
    delta = target - A @ prior
    err = delta
    eff = np.minimum(size, history/np.sqrt(lead))
    for it in range(2):
        gram = (at*wt[:,None,:]) @ A
        diag = np.arange(k)
        d = gram[:,diag,diag]
        cost = 4*(wt*err**2).sum(1) + d.sum(1)*1e-8 + 1e-18
        gram[:,diag,diag] += (cost[:,None]+.5*d)/eff[:,None]
        rhs = at @ (wt*delta)[...,None]
        beta = prior + np.linalg.solve(gram,rhs)[...,0]
        err = target - (A @ beta[...,None])[...,0]
        if it == 0:
            wt *= np.minimum(1, (2.5*abs(err).mean(1,keepdims=True)+1e-12)/(abs(err)+1e-12))
            # Overlapping forecasts share shocks. Shrink more when
            # adjacent forecast origins make errors in the same direction.
            rho = (err[:,1:]*err[:,:-1]).sum(1) / ((err**2).sum(1)+1e-18)
            eff = np.maximum(4,np.minimum(eff,history/(1+lead*rho**2)))
    e = err/S
    adj = 1.
    if phase is not None:
        p, pos, last = phase
        ratio = abs(e)/(abs(e).mean(1,keepdims=True)+1e-12)
        strength = 8*max(1, e.size/history)
        amp = (np.bincount(pos,ratio.ravel(),p)+strength)/(np.bincount(pos,minlength=p)+strength)
        e /= amp[pos].reshape(e.shape)
        adj = amp[last]
    if seen.all():
        offset = _quant(e)
    else:
        offset = np.array([_quant(v[mask]) if mask.sum() >= 2 else _quant(v)
                           for v,mask in zip(e,seen.reshape(e.shape))])
    offset += (offset-offset[:,4:5])*np.minimum(.2,k/(2*eff[:,None]))
    return np.log(lead), beta, offset, adj


def _forecast(x, H, m, freq, valid, gap):
    """Pool historical origin/lead pairs and append the requested leads."""
    n = len(x)
    avg = x.mean()
    centered = x-avg
    r = np.fft.rfft(centered, 1 << (2*n-1).bit_length())
    ac = np.fft.irfft(r.real**2 + r.imag**2)
    periods = _periods(centered,m,freq,ac)
    longest = periods[-1][0] if periods else 1
    t,h,size = _samples(n,H,gap,max(3,n//8,longest-1))
    windows = [1,4,16,64,256]
    windows = [w for w in windows if w < n] + [n]
    end = t+1
    counts = [w if w <= end[0] else np.minimum(end,w) for w in windows]
    prefix = np.r_[0.,x.cumsum()]
    levels = [x[t]]
    total = prefix[end]
    for count in counts[1:]:
        levels.append((total-prefix[end-count])/count)
    seas = []
    z = x
    for p,reliability in periods:
        j = t - (-h % p)
        local = _mean(z,p)
        local[:p] = local[p-1]
        cycle = z-local
        q = reliability*_fold(cycle,p,1)
        mu = _mean(q,p)
        season = q[j]-mu[t]
        fast = _fold(cycle,p,.5)
        seas.extend([season, fast[j]-_mean(fast,p)[t]-season])
        # Remove the current seasonal template from each level estimate.
        c = np.r_[0.,q.cumsum()]
        total = c[end]
        avg_phase = mu[t]
        for w,L in zip(counts,levels):
            r = w % p
            L -= (total-c[end-r]-r*avg_phase)/w
        mu[:p] = mu[p-1]
        z = z - (q-mu)
    # Fit contrasts so a translation of the input shifts every forecast
    # by the same amount. The reference is the 16-step (or full) mean.
    base = levels[2]
    features = [L-base for L in levels if L is not base]
    slow = max(4,n//8)
    drift = (_mean(z,slow)-_mean(z,2*slow))*2/slow
    features.append(drift[t]*np.minimum(h,n//3))
    features.extend(seas)
    features.append(_ar(centered,ac,t,h)+avg-base-sum(seas[::2]))
    X = np.stack(features,axis=1)
    vol = _mean(abs(np.diff(x,prepend=x[0])),min(64,n//4))
    scale = np.sqrt((vol[t]+vol.mean()+1e-12)/(2*vol.mean()+1e-12))
    check = len(t)-H
    idx = t[:check]+h[:check]
    prior = np.zeros(X.shape[1])
    prior[:2] = [.45,.3]
    if seas:
        prior[-len(seas)-1:-1:2] = 1
    phase = None
    if periods:
        p = periods[0][0]
        phase = p, idx%p, (n-1+h[check:])%p
    leads, weights, offsets, adj = _fit(
        X[:check], x[idx]-base[:check], valid[idx], scale[:check],
        h[:check], size, prior, n-t[0], phase)
    l = np.log(h[check:])
    def blend(rows):
        return np.array([np.interp(l, leads, v) for v in rows.T])
    center = base[check:] + np.einsum('ij,ji->i',X[check:],blend(weights))
    errors = blend(offsets)
    if len(leads) > 1:
        # Extrapolate only dispersion, no faster than a random walk.
        width = offsets[-2:,-1]-offsets[-2:,0]+1e-12
        rate = np.log(width[1]/width[0])/(leads[-1]-leads[-2])
        growth = np.clip(rate,0,.5)*np.clip(l-leads[-1],0,np.log(4))
        errors += (errors-errors[4])*np.expm1(growth)
    return center + adj*scale[check:]*errors


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return deciles 0.1 through 0.9 in rows for the next H steps."""
    H = int(H)
    out = np.zeros((9,H))
    good = np.flatnonzero(np.isfinite(y))
    if not good.size or not H:
        return out
    data = y[good]
    # Scale by interior order statistics before centering, so a lone
    # extreme reading cannot underflow the rest of the observations.
    sorted_y = np.sort(data)
    if sorted_y[0] == sorted_y[-1]:
        return out + data[0]
    k = (len(data)+99)//100 if len(data) >= 8 else 0
    lo, hi = sorted_y[k], sorted_y[-1-k]
    if lo == hi:
        return out + lo
    size = max(abs(lo),abs(hi))
    mid = sorted_y[len(data)//2]/size
    width = 5*max(mid-lo/size,hi/size-mid)
    a = np.clip(data/size-mid,-width,width)
    width = abs(a).max()
    if not width:
        return out + mid*size
    x = a/width
    valid = np.isfinite(y[good[0]:good[-1]+1])
    if len(x) < 8:
        ans = .5*(x[-1]+_quant(x)[:,None]) + out
    else:
        if not valid.all():
            x = np.interp(np.arange(len(valid)),good-good[0],x)
        gap = int(len(y)-good[-1]-1)
        ans = _forecast(x,H,m,freq,valid,gap)
    span = np.ptp(x)
    ans = np.clip(ans,x.min()-span,x.max()+span)
    ans = ans*width+mid
    if sorted_y[0] >= 0:
        ans = np.maximum(ans,0)
    if sorted_y[-1] <= 0:
        ans = np.minimum(ans,0)
    limit = np.finfo(float).max/size
    return np.sort(np.nan_to_num(np.clip(ans,-limit,limit)*size,nan=data[-1]),axis=0)
