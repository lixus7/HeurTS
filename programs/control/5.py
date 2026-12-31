"""Direct, multiscale probabilistic forecasts for a single series."""
import numpy as np

_Q = np.arange(1, 10) / 10.
_Z = np.array([-1.282, -.842, -.524, -.253, 0, .253, .524, .842, 1.282])
_TINY = 1.e-24


def _energy(x):
    return x @ x / max(1, x.size)


def _variogram(x):
    """Average squared differences at all lags, without circular wrap."""
    n = len(x)
    x = x - x.mean()
    size = 1 << (2*n-1).bit_length()
    f = np.fft.rfft(x, size)
    cross = np.fft.irfft(f.real**2 + f.imag**2, size)[:n]
    ss = np.r_[0., np.cumsum(x*x)]
    return np.maximum((ss[n] - ss[:n] + ss[n:0:-1] - 2*cross)
                      / np.arange(n, 0, -1), 0.)


def _calendar(freq):
    s = str(freq).upper().split('-')[0]
    unit = s.lstrip('0123456789')
    step = int(s[:len(s)-len(unit)] or 1) or 1
    day = {'S':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}.get(unit)
    if day:
        return [round(day*k/step) for k in (1, 7, 365.25)]
    year = {'B':260, 'W':52, 'M':12, 'MS':12, 'ME':12, 'Q':4, 'QS':4}
    return [round(year.get(unit, 1)/step)] + ([5] if unit == 'B' else [])


def _periods(x, m, freq, v):
    """Look for valleys in both level and increment variograms."""
    n = len(x)
    lag = np.arange(2, 2*n//3+1)
    def contrast(u):
        b = np.minimum((lag+1)//2, len(u)-1-lag)
        cs = np.r_[0., u.cumsum()]
        left = (cs[lag]-cs[lag-b])/b
        right = (cs[lag+b+1]-cs[lag+1])/b
        return 1-u[lag]/(np.sqrt(np.maximum(0., left*right))+_TINY)

    score = np.maximum(contrast(v), .85*contrast(_variogram(np.diff(x))))
    known = np.isin(lag, [m]+_calendar(freq))
    # Penalize searching many lags and coincidences with few overlapping pairs.
    penalty = 1/np.sqrt(n-lag)
    merit = score - np.where(known, .6*penalty+.025, 4*penalty+.20)
    merit -= .15 * lag/n
    found = []
    for _ in range(3):
        j = merit.argmax()
        if merit[j] <= 0:
            break
        p = int(lag[j])
        strength = max(0., score[j] - penalty[j])
        strength /= 1 + (1-strength)*2*p/n
        found.append((p, strength))
        # Suppress the shoulders and uninformative multiples of this peak.
        nearby = np.abs(lag-p) <= .08*p
        multiple = lag % p == 0
        merit[nearby | (multiple & (v[lag] >= .85*v[p]))] = -1.
    return found


def _season(x, p, strength):
    # Each phase has its own causal moving average, using up to six cycles.
    n = len(x)
    profile = x.copy()
    for i in range(p, min(n, 6*p), p):
        profile[i:] += x[:-i]
    profile /= np.minimum(6, np.arange(n)//p+1)
    delta = x[p:] - x[:-p]
    r = max(0., 1 - .5*_energy(np.diff(delta))/(_energy(delta)+_TINY))
    shift = np.zeros(n)
    shift[p:] = delta
    width = max(2, p//3)
    sm = shift.cumsum()
    sm[width:] -= sm[:-width].copy()
    sm /= np.clip(np.arange(n)-p+1, 1, width)
    return p, strength, profile, shift, sm, r


def _predictors(x, cs, seasons, v, o, h, w):
    """All features are observable by time o. Columns represent corrections."""
    n = len(x)
    end = o+1
    def mean(k):
        a = np.minimum(end, k)
        return (cs[end]-cs[end-a])/a

    last = x[o]
    short = mean(4)
    k = np.maximum(1, np.minimum(end//2, w))
    level = mean(k)
    diff = level - (cs[end-k]-cs[np.maximum(end-2*k, 0)])/k
    diff = np.where(o > 0, diff, 0.)
    # Blend persistence and smoothing. Extrapolate sustained changes of level.
    persistence = np.maximum(0., 1-v[1]/(v[w]+_TINY))
    trend = np.clip(.5*v[2*w]/(v[w]+_TINY)-1, 0., 1.)
    a = persistence**2
    b = (1-a)*persistence
    advance = h/(1 + h/(2*w))
    drift = (.15+.85*trend)*advance/k + .5*(1-a-b)*trend
    prior = level + a*(last-level) + b*(short-level) + drift*diff
    cols = [last-level, last-x[np.maximum(0, o-1)], last-x[np.maximum(0, o-2)],
            short-level, mean(np.maximum(2, np.sqrt(w).astype(int)))-level, diff,
            mean(4*w)-level, mean(np.maximum(16*w, n//3))-level]

    for i, (p, strength, profile, shift, sm, r) in enumerate(seasons):
        # Most recent observation of the target phase.
        z = o - (-h % p)
        raw = np.where(z >= 0, x[z], level)
        pool = np.where(z >= 0, profile[z], level)
        change, smooth = shift[o], sm[o]
        cols.extend([raw-level, pool-level, change, smooth])
        if i == 0:
            seasonal = pool + r*(raw-pool) + r*(smooth+r**np.minimum(h,p)*(change-smooth))
            seasonal += trend*diff*(advance/k)*((h-1)//p*p/h)
            prior += (z >= 0)*strength*(seasonal-prior)
    return prior, np.stack(cols)


def _fit(X, y, wt, eff, size):
    """Solve all horizon groups together. X is group x feature x sample."""
    n = y.shape[1]
    sq = (wt*y*y).sum(axis=1)
    penalty = (5/size + 2/eff)[:, None] * (
        sq[:, None] + .12*np.einsum('ijk,ik,ijk->ij', X, wt, X)) + _TINY
    def solve(weights):
        xt = X * weights[:, None, :]
        gram = xt @ X.transpose(0, 2, 1)
        gram.reshape(len(y), -1)[:, ::X.shape[1]+1] += penalty
        return np.linalg.solve(gram, xt @ y[:, :, None])[:, :, 0]
    coef = solve(wt)
    res = y-np.einsum('ij,ijk->ik', coef, X)
    scale = np.median(np.abs(res), axis=1) + .08*np.sqrt(sq/n) + _TINY
    rw = wt / np.sqrt(1 + (res/scale[:, None])**2)
    return solve(rw*n/(rw.sum(axis=1, keepdims=True)+_TINY))


def _quantiles(res, fitted, test, g, eff, size, nonneg, wt, growth):
    n = res.shape[1]
    # Interpolate order statistics at midpoints of the empirical CDF.
    ranks = np.clip(_Q*n-.5, 0, n-1)
    lo = ranks.astype(int)
    values = np.sort(res, axis=1)
    q = values[:, lo]*(1-(ranks-lo)) + values[:, np.minimum(n-1, lo+1)]*(ranks-lo)
    med = q[:, 4:5].copy()
    spread = .5*(q[:, 7]-q[:, 1])/.842
    rms = np.sqrt((res*res).mean(axis=1))
    ref = _Z * (.7*spread + .3*rms)[:, None]
    q = (size[:, None]*q + 10*ref)/(size+10)[:, None]
    q -= med * (size/(size+10)*5/(eff+5))[:, None]
    out = q[g]
    if n >= 40:
        # Pool similar fitted levels to distinguish e.g. day and night.
        bins = min(6, n//20)
        k = n//bins
        rows = np.arange(len(res))[:, None, None]
        idx = np.argsort(fitted, axis=1)[:, :k*bins].reshape(len(res), bins, k)
        centers = fitted[rows, idx].mean(axis=2)
        values = np.sort(res[rows, idx], axis=2)
        j = (centers[g] < test[:, None]).sum(axis=1).clip(1, bins-1)
        left = centers[g, j-1]
        t = np.clip((test-left)/(centers[g, j]-left+1.e-12), 0, 1)[:, None]
        local = values[:, :, (_Q*k).astype(int)]
        cond = local[g, j-1]*(1-t) + local[g, j]*t
        weight = eff/(eff+60) * (1. if nonneg else .65)
        out += weight[g, None]*(cond-out)
    # Estimate a recent volatility ratio with capped influence. Keep the
    # median unchanged and discount this adjustment for dependent errors.
    power = np.minimum(res*res, (2*rms[:, None])**2)
    recent = np.average(power, weights=wt*wt, axis=1)
    ratio = np.sqrt((recent+_TINY)/(power.mean(axis=1)+_TINY))
    vol = 1 + (ratio-1)*eff/(eff+40)
    vol *= np.sqrt(1 + 6/(size+6))
    out = out[:, 4:5] + (out-out[:, 4:5])*(vol[g]*growth)[:, None]
    return test[:, None] + out


def _forecast(x, seen, leads, m, freq, nonneg):
    n = len(x)
    v = _variogram(x)
    seasons = [_season(x, p, s) for p, s in _periods(x, m, freq, v)]
    p = seasons[0][0] if seasons else 1
    cs = np.r_[0., x.cumsum()]
    logh = np.log2(leads)
    anchors = np.arange(int(logh[0]), int(np.ceil(logh[-1]))+1)
    mix = 1 - np.abs(logh[None, :]-anchors[:, None])
    g, col = np.nonzero(mix > 0)
    d = np.minimum(2**anchors, n//4)
    w = np.clip(np.rint(4*np.sqrt(d)).astype(int), 3, n//4)
    w = np.where(p <= np.minimum(n//3, 4*w), np.maximum(1, np.rint(w/p).astype(int))*p, w)
    # Stratify the observed targets in time. Vary the lead within each octave.
    start = np.minimum(n//3, np.maximum(p, 2*w)) + (1.42*d).astype(int)-1
    valid = np.flatnonzero(seen)
    first = np.searchsorted(valid, start)
    first = np.where(len(valid)-first < 3, 1, first)
    count = len(valid)-first
    batch = min(384, count.max())
    size = np.minimum(count, batch)
    u = np.arange(batch)
    ix = first[:, None] + ((u+(u*.618034 % 1))*count[:, None]/batch).astype(int)
    target = valid[ix]
    ahead = np.rint(d[:, None]*np.exp2((u*.414214 % 1)-.5)).astype(int)
    ahead = np.minimum(target, np.maximum(1, ahead))
    origins = target-ahead
    if not seen.all():
        previous = np.maximum.accumulate(np.where(seen, np.arange(n), 0))
        origins = previous[origins]
        ahead = target-origins
    o = np.r_[origins.ravel(), np.full(len(g), n-1)]
    h = np.r_[ahead.ravel(), leads[col]]
    windows = np.r_[np.repeat(w, batch), w[g]]
    base, features = _predictors(x, cs, seasons, v, o, h, windows)
    cut = target.size
    y = x[target]-base[:cut].reshape(target.shape)
    X = features[:, :cut].reshape(len(features), len(d), batch).transpose(1, 0, 2)
    wt = np.exp(2*(target/n-1))
    wt /= wt.mean(axis=1, keepdims=True)
    dependence = np.minimum(d, 1+(y*y).mean(axis=1)/(v[1]+_TINY))
    eff = np.minimum(size, count/dependence)
    coef = _fit(X, y, wt, eff, size)
    res = y-np.einsum('ij,ijk->ik', coef, X)
    fitted = x[target]-res
    test = base[cut:] + np.einsum('ij,ji->i', coef[g], features[:, cut:])
    # Beyond the last trainable lead, allow diffusion only if lag variance
    # is still growing. Cap extrapolation when even the history is short.
    diffusion = np.clip(v[2*w]/(v[w]+_TINY)-1, 0., 1.)
    growth = np.sqrt(1+diffusion[g]*np.clip(leads[col]/(n//4)-1, 0, 3))
    estimates = _quantiles(res, fitted, test, g, eff, size, nonneg, wt, growth)
    # A lead receives weight from at most two consecutive anchors.
    result = np.zeros((2, len(leads), 9))
    result[g % 2, col] = mix[g, col, None]*estimates
    return (result[0]+result[1]).T


def predict(y, H, m, freq):
    with np.errstate(all='ignore'):
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(y)
        obs = y[ok]
        if not len(obs):
            return np.zeros((9, H))
        if obs.min() == obs.max() or H == 0:
            return np.full((9, H), obs[0])
        idx = np.flatnonzero(ok)
        gap = len(y)-1-idx[-1]
        seen = ok[idx[0]:idx[-1]+1]
        n = len(seen)
        negative = obs.max() <= 0
        if negative:
            obs = -obs
        nonneg = obs.min() >= 0
        ordered = np.sort(obs)
        mid = ordered[len(obs)//2]
        radius = np.sort(np.abs(obs-mid))
        cap = 16*radius[int(.98*(len(obs)-1))]
        if cap == 0:
            cap = 16*np.median(radius[radius > 0])
        if 0 < cap < radius[-1]:
            obs = np.clip(obs, mid-cap, mid+cap)
        scale = np.abs(obs).max()
        obs = obs/scale
        ceiling = obs.max()+2*obs.std()
        floor = 0.
        soft = 0.
        if nonneg:
            pos = obs[obs>0]
            if len(pos) and len(pos) < len(obs):
                floor = .5*pos.min()
            if len(pos) and ordered[int(.9*len(obs))] > 2*mid:
                soft = max(1.e-12, np.median(pos))
                obs = np.arcsinh(obs/soft)
        x = np.interp(np.arange(n), idx-idx[0], obs)
        center = x.mean()
        width = max(x.std(), 1.e-100)
        x = (x-center)/width
        leads = gap+np.arange(1, H+1)
        if len(obs) < 5 or n < 9:
            q = np.quantile(x[seen], _Q)
            weight = 1/(1+np.sqrt(leads/len(obs)))
            ans = q[:, None]*(1-weight) + weight*x[-1]
        else:
            ans = _forecast(x, seen, leads, int(m), freq, nonneg)
        ans = np.nan_to_num(ans, nan=x[-1])
        ans = np.clip(ans, x.min()-2., x.max()+2.)*width+center
        if soft:
            ans = soft*np.sinh(ans)
        if nonneg:
            ans = np.where(ans < floor, 0., np.minimum(ceiling, ans))
        if negative:
            ans = -ans[::-1]
        return np.sort(np.nan_to_num(ans*scale), axis=0)
