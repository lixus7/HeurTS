import numpy as np
from scipy.special import ndtri

_Q = np.arange(1, 10) / 10
_Z = ndtri(_Q)


def _unit(x):
    return np.clip(x, 0., 1.)


def _center(x, p):
    # Interpolate between complete box averages, including half-step centres.
    s = np.cumsum(np.r_[0., x])
    a = (s[p:] - s[:-p]) / p
    t = np.arange(len(x)) - (p - 1) / 2
    b = np.interp(t, np.arange(len(a)), a)
    k = min(p, len(a) - 1)
    if k:
        b += np.minimum(t, 0) * ((a[k] - a[0]) / k)
        b += np.maximum(t - len(a) + 1, 0) * ((a[-1] - a[-1-k]) / k)
    return b


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = max(1, int(f[:len(f)-len(unit)] or 1))
    day = {'S':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}.get(unit)
    periods = {int(m or 1)}
    if day:
        periods.update(round(day * d / step) for d in (1, 7, 365.25))
    else:
        for u, p in [('W',52), ('M',12), ('Q',4)]:
            if unit.startswith(u):
                periods.add(round(p / step))
    # One non-calendar candidate. Compare a peak to its shoulders to
    # distinguish periodic returns from a broad persistence plateau.
    if n >= 24:
        z = x - _center(x, n // 4)
        size = 1 << (2*n-1).bit_length()
        a = np.fft.irfft(abs(np.fft.rfft(z, size))**2)
        a /= max(a[0], 1e-30)
        j = np.arange(2, n//3)
        k = np.maximum(1, j//4)
        score = a[j] - .5 * np.maximum(0, a[j-k] + a[j+k])
        score[(a[j] < a[j-1]) | (a[j] < a[j+1])] = 0
        i = score.argmax()
        p = int(j[i])
        if score[i] > .18 and a[p] > max(.24, 2/np.sqrt(n)) and all(
                abs(p - q) > .03*p for q in periods):
            periods.add(p)
    return sorted(p for p in periods if 2 <= p <= n//2)


def _season(x, valid, p):
    n = len(x)
    k = n // p
    d = (x - _center(x, p))[-k*p:].reshape(k, p)
    w = valid[-k*p:].reshape(k, p) * np.exp(np.arange(1-k, 1)[:, None]/12)
    mass = w.sum(axis=0)
    support = np.minimum(1., mass - w.max(axis=0))
    w /= np.maximum(mass, 1e-12)
    # Split into smooth and detailed components. Estimate the fraction
    # of each phase mean explained by sampling noise across cycles.
    def shrink(v):
        avg = (w * v).sum(axis=0)
        power = avg @ avg
        noise = ((w * (v - avg)**2).sum(axis=0) * (w*w).sum(axis=0))
        noise /= np.maximum(1 - (w*w).sum(axis=0), 1e-8)
        gain = max(0., 1 - 2 * noise.sum() / max(power, 1e-30))
        return gain * avg * support

    if p >= 16:
        r = max(1, p//32)
        a = np.cumsum(np.pad(d, ((0,0), (r+1,r)), 'wrap'), axis=1)
        smooth = (a[:, 2*r+1:] - a[:, :-2*r-1]) / (2*r+1)
        pattern = shrink(smooth) + shrink(d - smooth)
    else:
        pattern = shrink(d)
    pattern -= pattern.mean()
    energy = (pattern @ pattern) / p
    strength = min(1., energy / max(np.mean(d*d), 1e-30))
    # Differences at the same phase suppress persistent level changes.
    delta = np.abs(np.diff(d, axis=0))
    pairs = np.minimum(w[1:], w[:-1])
    mean = (pairs * delta).sum() / max(pairs.sum(), 1e-12)
    dev = (pairs * (delta - mean)).sum(axis=0) / max(mean, 1e-15)
    scale = 1 + np.sqrt(strength) * dev * mass/(mass+6)
    return pattern, np.clip(scale, .25, 3), strength, energy


def _season_memory(x, valid, H, p, strength):
    # After subtracting all stable patterns, do recent deviations in
    # shape tend to recur from one cycle to the next?
    n = len(x)
    k = n//p
    d = (x - _center(x, p))[-k*p:].reshape(k, p)
    mask = valid[-k*p:].reshape(k, p)
    d *= mask
    d -= mask * (d.sum(axis=1) / np.maximum(1, mask.sum(axis=1)))[:, None]
    a, b = d[:-1], d[1:]
    rho = 2*(a*b).sum() / max((a*a).sum() + (b*b).sum(), 1e-30)
    rho = _unit(rho)*np.sqrt(strength)
    adj = np.zeros(n+H)
    adj[n-(k-1)*p:n] = rho * a.ravel()
    h = np.arange(H)
    adj[n:] = d[-1, h % p] * rho**(1 + h//p)
    return adj


def _drift(x):
    # Persistent signed changes of block means support extrapolation.
    n = len(x)
    b = min(9, n)
    cut = np.linspace(0, n, b+1).astype(int)
    y = np.add.reduceat(x, cut[:-1]) / np.diff(cut)
    t = (cut[:-1]+cut[1:]-n)/2
    t -= t.mean()
    y -= y.mean()
    slope = (t @ y)/(t @ t)
    r2 = (t @ y)*slope / max(y @ y, 1e-30)
    consistency = abs(y[-1]-y[0]) / max(abs(np.diff(y)).sum(), 1e-15)
    return slope * _unit((r2-.45)/.5) * (.3+.7*consistency)


def _direct(x, valid, H):
    n = len(x)
    t = np.arange(n)
    slope = _drift(x)
    x = x - (t - n + 1)*slope
    # Adjacent differences of causal moving averages form regressors.
    # Coefficients of zero give persistence, -1 gives the slowest mean.
    spans = [1, 2]
    while spans[-1] < n//4:
        spans.append(min(n//4, round(2.5*spans[-1])))
    spans = np.array(spans)
    s = np.cumsum(np.r_[0., x])
    end = (t+1)[:, None]
    start = np.maximum(end - spans, 0)
    avg = (s[end] - s[start]) / (end-start)
    avg[:, 0] = x
    bands = np.ascontiguousarray(avg[:, :-1] - avg[:, 1:])
    lag = max(1, n//6)
    fast = np.mean(abs(np.diff(x)))
    slow = np.mean(abs(x[lag:] - x[:-lag]))
    revert = _unit(1.4 * fast / max(slow, 1e-15) - .35)
    steady = _unit(1-4*np.var(avg[spans[-1]-1:, -1])/max(np.var(x), 1e-30))
    # Oversample recent origins. Keep endpoints of missing stretches
    # in time, but do not score an interpolated target.
    limit = max(1, n//4)
    hs = np.minimum(limit, 2**np.arange(1+int(np.ceil(np.log2(min(H, limit))))))
    count = n - hs[:, None]
    size = min(n-1, 512)
    u = (np.arange(size)+.5)/size
    tilt = .5 * np.maximum(0., 1-size/count)
    back = np.where(count <= size, np.arange(size), (count*u*(1-tilt+tilt*u)).astype(int))
    ix = np.maximum(count-1-back, 0)
    target = ix + hs[:, None]
    ok = valid[target] & valid[ix] & (back < count)
    few = ok.sum(axis=1) < 4
    ok[few] = (back < count)[few]
    obs = ok.sum(axis=1)
    X = bands[ix]
    X[~ok] = 0
    delta = (x[target] - x[ix])*ok
    # Allow a smooth but stationary process to revert at long horizons.
    distance = abs(delta).sum(axis=1)/obs
    base = -np.maximum(revert, steady*_unit(distance/max(slow, 1e-15))**2)
    y = delta - base[:,None]*X.sum(axis=2)
    # Overlapping h-step changes have fewer independent observations.
    # Penalize slow bands more, in units of the response variance.
    overlap = np.minimum(hs[:,None], spans[1:])
    xt = X.swapaxes(1,2)
    gram = xt @ X
    penalty = ((y*y).sum(axis=1,keepdims=True) * (1+overlap)
               + np.diagonal(gram, axis1=1, axis2=2)*overlap)
    penalty = penalty * (2/count + 1/obs[:,None]) + 1e-24
    ridge = np.eye(len(spans)-1) * penalty[:,None,:]
    coef = np.linalg.solve(gram+ridge, xt @ y[:,:,None])
    err = y - (X @ coef)[:,:,0]
    # A robust refit gives more weight to small absolute errors.
    cutoff = .65*abs(err).sum(axis=1)/obs + 1e-14
    w = 1 / np.maximum(1., abs(err) / cutoff[:,None])
    xt = xt * w[:,None,:]
    coef = np.linalg.solve(xt @ X + ridge, xt @ y[:,:,None])
    err = y - (X @ coef)[:,:,0]
    pred = x[-1] + (coef[:,:,0] + base[:,None]) @ bands[-1]
    err[~ok] = np.inf
    err.sort(axis=1)
    row = np.arange(len(hs))
    rank = _Q[:,None] * (obs-1)
    left = rank.astype(int)
    low = err[row, left]
    q = low + (rank-left)*(err[row, np.ceil(rank).astype(int)] - low)
    med = q[4]
    dev = abs(err - med[:,None])
    dev[~np.isfinite(dev)] = 0
    spread = dev.sum(axis=1)/obs
    # Stabilize the distribution for small or strongly overlapping samples.
    eff = obs/(1 + (1-revert)*(hs-1)*obs/(n-hs))
    mix = 5/(5+eff)
    sigma = np.maximum(spread, spread[0] * .8) * 1.25
    widths = ((1-mix)*(q-med) + mix*_Z[:,None]*sigma) * (1+1/(eff+2))
    preds = pred + med * (1-mix)
    steps = np.arange(1, H+1)
    middle = np.interp(steps, hs, preds)
    tau = max(1, n/3)
    middle -= slope * tau * np.expm1(-steps/tau)
    width = np.array([np.interp(steps, hs, q) for q in widths])
    width *= 1 + (1+base[-1])*(np.sqrt(np.clip(steps/limit, 1, 4))-1)
    return middle, width


def _marginal(x, valid, p, strength, H):
    n = len(x)
    w = np.exp(np.arange(1-n, 1)/max(128, 12*p)) * valid
    order = x.argsort()
    cdf = np.cumsum(w[order])
    marginal = x[order[np.searchsorted(cdf, _Q*cdf[-1])]]
    if p == 1:
        return marginal[:, None]
    # Pool probability mass, not quantile values, to preserve atoms at zero.
    k = n//p
    a = np.vstack((x[-k*p:].reshape(k, p), np.broadcast_to(marginal[:,None], (9,p))))
    prior = (1-strength)*3 + 1e-12
    mass = np.vstack((strength*w[-k*p:].reshape(k,p), np.full((9,p), prior/9)))
    order = np.argsort(a, axis=0)
    cdf = np.cumsum(np.take_along_axis(mass, order, axis=0), axis=0)
    j = (cdf[None,:,:] < _Q[:, None, None]*cdf[-1]).sum(axis=1)
    idx = np.arange(p)
    seasonal = a[order[j, idx], idx]
    return seasonal[:, np.arange(H)%p]


def _forecast(x, valid, H, m, freq, positive):
    n = len(x)
    zeros = np.mean(x[valid] == 0) if positive else 0.
    # Compress a level-dependent spread without taking log(0).
    mid = np.median(x)
    shift = 0.
    if positive and mid > 1e-12:
        diff = abs(np.diff(x))
        high = (x[:-1]+x[1:]) > 2*mid
        hi = diff[high].sum()/max(1, high.sum())
        lo = diff[~high].sum()/max(1, (~high).sum())
        if lo > 0 and hi > 1.5*lo:
            shift = mid / min(4, hi/lo - 1.5)
            x = np.log1p(x/shift)
    t = np.arange(-n, H)
    season = np.zeros(n+H)
    scale = np.ones(n+H)
    best, period, strength = 0., 1, 0.
    for p in _periods(x, m, freq):
        pattern, vol, rel, power = _season(x - season[:n], valid, p)
        if power > 0:
            idx = t % p
            season += pattern[idx]
            scale *= vol[idx]
            if power > best:
                best, period, strength = power, p, rel
    if period > 1:
        season += _season_memory(x - season[:n], valid, H, period, strength)
    z = x - season[:n]
    level, width = _direct(z, valid, H)
    # Adapt to a recent change in volatility using short differences.
    d = abs(np.diff(z))
    k = min(n-1, max(16, int(np.sqrt(n)*2)))
    ratio = d[-k:].mean() / max(d.mean(), 1e-15)
    vol = np.sqrt(np.clip(ratio, .25, 4)) ** (1/(1+np.arange(H)/(2*k)))
    out = level + season[n:] + width * vol * np.clip(scale[n:], .2, 3.)
    if zeros > .1:
        marginal = _marginal(x, valid, period, strength, H)
        # Keep the short-term model during persistent runs.
        runs = np.mean(np.diff(x == 0))
        horizon = np.arange(1, H+1)
        weight = _unit((zeros-.1)/.4) * _unit(horizon*runs/(2*zeros*(1-zeros)))
        out += weight * (marginal - out)
    if shift:
        out = shift * np.expm1(np.minimum(out, np.log1p(4/shift)))
    return out


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)
    ok = np.flatnonzero(np.isfinite(y))
    if len(ok) == 0:
        return np.zeros((9, H))
    obs = y[ok]
    if obs.min() == obs.max():
        return np.full((9, H), obs[0])
    gap = len(y)-1-ok[-1]
    ok = ok - ok[0]
    n = int(ok[-1]+1)
    positive = obs.min() >= 0.
    scale = abs(obs).max()
    obs = obs / scale
    center = np.median(obs)
    radius = np.quantile(abs(obs-center), .98, method='lower')
    if radius > 0:
        obs = np.clip(obs, center-6*radius, center+6*radius)
    size = abs(obs).max()
    if size == 0:
        return np.zeros((9, H))
    obs /= size
    # Very short histories have too few distinct forecast origins.
    if len(obs) < 4:
        out = np.quantile(obs, _Q)[:, None] * np.ones(H)
    else:
        x = np.interp(np.arange(n), ok, obs)
        valid = np.zeros(n, dtype=bool)
        valid[ok] = True
        out = _forecast(x, valid, H+gap, m, freq, positive)[:, gap:]
    if positive:
        out = np.maximum(out, 0.)
    out = np.nan_to_num(out, nan=obs[-1])
    out = np.clip(out, obs.min()-2*np.ptp(obs), obs.max()+2*np.ptp(obs))
    out = out * size * scale
    return np.maximum.accumulate(np.nan_to_num(out), axis=0)
