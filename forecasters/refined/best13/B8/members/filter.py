"""Seasonal state filter with a small per-series nonlinear innovation model."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter
from scipy.special import ndtri

Q = np.arange(1, 10) / 10


def _periods(n, m, freq):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    periods = {int(m)}
    seconds = dict(S=1, T=60, MIN=60, H=3600, D=86400, B=86400).get(unit)
    if seconds:
        for days in (1, 5 if unit == 'B' else 7, 365.25):
            periods.add(round(days * 86400 / (seconds * step)))
    elif unit[:1] in ('W', 'M', 'Q'):
        periods.add(round(dict(W=52, M=12, Q=4)[unit[0]] / step))
    return sorted(p for p in periods if 2 <= p <= n//2)


def _ema(x, rate):
    return lfilter([rate], [1, rate-1], x, axis=0, zi=x[:1]*(1-rate))[0]


def _seasonal(x, periods, h):
    """Estimate a slowly changing profile and noise scale for each phase."""
    n = len(x)
    r, future = x.copy(), np.zeros(len(h))
    scale, future_scale = np.ones(n), np.ones(len(h))
    for p in periods:
        k = min(160, n//p)
        start = n - k*p
        rows = r[start:].reshape(k, p)
        level = rows.mean(1)
        slope = (np.r_[level[1:], level[-1]] - np.r_[level[0], level[:-1]])*.5
        X = rows - level[:, None] - slope[:, None]*((np.arange(p)+.5)/p - .5)

        # Limit the influence of isolated excursions before estimating energy.
        center = X.mean(0)
        error = X - center
        size = np.mean(abs(error), 0) + 1e-12
        bound = size + .35*size.mean()
        X = center + (error/bound).clip(-2.5, 2.5)*bound
        center = X.mean(0)
        d = X - center
        noise = (d*d).mean() / (k-1)
        strength = np.clip(1 - 1.7*noise/((center*center).mean()+1e-15), 0, 1)
        strength *= min(1, (k-1)/3 + strength**6)
        if strength == 0:
            continue

        # Similar consecutive cycles indicate drift in the profile.
        drift = 1 - (np.diff(X, axis=0)**2).mean()/(2*d.var()+1e-14)
        rate = min(.35, .55*max(0., drift-1/k)) + .025
        w = (1-rate)**np.arange(k-1, -1, -1)
        phase = (w @ X) / w.sum()
        future += strength*phase[(h-1) % p]
        shape = _ema(X, rate) + (center-X[0])*(1-rate)**np.arange(k)[:, None]
        r[start:] -= strength*shape.ravel()
        r[:start] -= strength*center[np.arange(-start, 0) % p]

        # rows is a view of the residual after removing this season.
        spread = np.mean(abs(rows-rows.mean(0)), axis=0)
        if p >= 48:
            spread = uniform_filter1d(spread, 1 + 2*(p//80), mode='wrap')
        rel = (spread + spread.mean()*.25 + 1e-10)/(spread.mean()*1.25 + 1e-10)
        rel **= strength*k/(k+4)
        scale *= rel[np.arange(-n, 0) % p]
        future_scale *= rel[(h-1) % p]
    return r, future, scale, future_scale


def _sample(obs, limit, rng):
    """Stratify by lead time. Training endpoints must be observed."""
    start = max((obs[-1]+1)//8, 2)
    cuts = np.array([1, 3, 9, 28, 90, 280])
    cuts = cuts[cuts <= limit]
    end = np.r_[cuts[1:]-1, limit]
    count = min(480, max(20, 2*len(obs)))
    u = rng.random((len(cuts), count))
    dt = cuts[:, None] + ((end-cuts+1)[:, None]*u).astype(int)
    first = np.searchsorted(obs, start+end-1)[:, None]
    idx = first + ((len(obs)-first)*(np.arange(count)+.5)/count).astype(int)
    target = obs[idx]
    origin = obs[(np.searchsorted(obs, target+1-dt)-1).clip(0)]
    return start, np.sqrt(cuts*end), origin, target


def _features(x, r, levels, periods, origin, target, h, scale, future_scale):
    n = len(x)
    t = np.r_[origin.ravel(), np.full(len(h), n-1)]
    i = np.r_[target.ravel(), n-1+h]
    features, prior = [], []

    def add(z, weight=1.):
        features.append(z)
        prior.append(weight)

    # Differences between adjacent filter bandwidths, not forecast levels.
    for d in np.diff(levels, axis=0):
        add(d[t])
    add(r[t]-r[(t-1).clip(0)], .45)
    add(r.mean()-levels[0, t], .3)
    add(np.log(i-t), .1)
    for p in periods:
        j = t - (t-i) % p
        prev = r[(t-p).clip(0)]
        add(np.where(t >= p, r[j.clip(0)]-prev, 0), .6)
        add(np.where(t >= p, r[t]-prev, 0), .5)
        buf = np.zeros(n + (-n % p))
        buf[:n] = r
        sums = buf.reshape(-1, p).cumsum(0).ravel()
        k = (j//p+1).clip(1, 8)
        left = j-k*p
        avg = (sums[j.clip(0)]-np.where(left < 0, 0, sums[left.clip(0)]))/k
        add(np.where(j >= 0, avg-r[t], 0), .65)
    add(x[t]-r[t], .2)
    add(np.r_[scale[target].ravel(), future_scale]-scale[t], .25)
    return np.array(features).T, np.array(prior)


def _network(A, prior, y, weight, ne, short, rng):
    """Random tanh hidden layer with linear skip connections and a robust readout."""
    groups, count = y.shape
    X = A[:y.size].reshape(groups, count, len(prior))
    sy = np.sqrt((y*y).mean(1, keepdims=True)) + 1e-10
    sx = np.sqrt((X*X).mean(1, keepdims=True)) + 1e-10
    W = rng.normal(size=(len(prior), 12)) / len(prior)**.5

    def phi(z, sx, sy):
        hidden = np.tanh((z/sx).clip(-5, 5) @ W + .5)
        linear = z*prior/(sy[..., None] + .5*sx)
        return np.concatenate([linear, hidden*.18, np.ones_like(z[..., :1])*.3], -1)

    X = phi(X, sx, sy)
    penalty = np.eye(X.shape[-1])*(.005 + 1.1/(ne+3))[:, None, None]

    def fit(F, y, w):
        R = F.transpose(0, 2, 1)*w[:, None, :]
        return np.linalg.solve(R @ F + penalty, R @ y[..., None])

    # Chronological holdout for the readout, conditional on the fitted filter.
    b = count*2//3
    early = fit(X[:, :b], y[:, :b], weight[:, :b]*2)
    v = y[:, b:]
    valid = v - (X[:, b:] @ early)[:, :, 0]
    ratio = abs(valid).mean(1)/(abs(v).mean(1)+1e-10)
    trust = (.78+2*(1-ratio)).clip(.05, 1)*ne/(ne+8)*(1-short*.7)
    coef = fit(X, y, weight)
    e = y - (X @ coef)[:, :, 0]
    w = weight/(1 + abs(e)/(abs(e).mean(1, keepdims=True)+1e-12))
    coef = fit(X, y, w*1.8)*trust[:, None, None]

    def forecast(j):
        U = phi(A[y.size:], sx[j, 0], sy[j, 0])
        return (U*coef[j, :, 0]).sum(1)

    return forecast, y - (X @ coef)[:, :, 0], trust


def _intervals(e, weight, ne, short, noise, mid, trust, x, origin):
    order = e.argsort(1)
    mass = np.take_along_axis(weight**.65, order, 1).cumsum(1)
    idx = (mass[:, None] < Q[:, None]*mass[:, None, -1:]).sum(2)
    q = np.take_along_axis(np.take_along_axis(e, order, 1), idx, 1)
    bias = q[:, 4]*ne/(ne+16)*(1-short*.85)
    q -= q[:, 4:5].copy()

    # Very short records provide little information about tail asymmetry.
    q = (1-.65*short)*q + .65*short*ndtri(Q)*noise*mid[:, None]**.45
    q *= (1.65 + .5/np.sqrt(1+ne) + .2*(1-trust))[:, None]

    # Estimate how much recent volatility affects errors at each lead.
    dv = _ema(abs(np.diff(x, prepend=x[0])), .055)
    rough = (dv[origin]/(dv.mean()+1e-12) - 1).clip(-1, 4)
    mag = abs(e)/(abs(e).mean(1, keepdims=True)+1e-10)
    beta = (rough*(mag.clip(0, 5)-1)).mean(1)/((rough**2).mean(1)+.2+3/ne)
    factor = 1 + beta.clip(0, .9)*np.clip(dv[-1]/(dv.mean()+1e-12)-1, -1, 2)
    return bias[:, None] + q*factor[:, None]


def _model(x, obs, h, periods):
    n = len(x)
    r, season, scale, future_scale = _seasonal(x, periods, h)
    levels = np.array([_ema(r, a) for a in [.03, .12, .35, .68, 1.]])
    loss = abs(levels[:, obs[1:]-1] - r[obs[1:]]).mean(1)
    level = levels[loss.argmin()]
    t = np.arange(n) - (n-1)/2
    slope = t @ r / (t @ t)
    centered = r - r.mean()
    corr = slope*slope*(t @ t)/(centered @ centered + 1e-15)
    short = 1/(1+(n/80)**2)
    span = max(2, n//4)
    local = (r[-1] - r[-1-span])/span
    drift = (.65*slope + .32*short*local)*np.sqrt(corr)

    def trend(u):
        return drift*u/(1 + u/(n*.65))

    rng = np.random.default_rng(42)
    start, mid, origin, target = _sample(obs, min(h[-1], n//4), rng)
    # A variogram of the filtered level estimates loss of persistence.
    state = level - (r.mean() + slope*corr*t)
    change = np.mean((state[target]-state[origin])**2, axis=1)
    ratio = (change/(2*state.var()+1e-14)).clip(0, 1)
    revert = ratio**2/(1+16*mid/n)*(1-short)
    y = r[target]-level[origin]-trend(target-origin)+state[origin]*revert[:, None]
    A, prior = _features(x, r, levels, periods, origin, target, h, scale, future_scale)
    ne = np.minimum(y.shape[1], (n-start)/(1+mid*.6))
    weight = np.exp(2*(target-n)/(n-start))/scale[target]**1.5
    weight /= weight.sum(1, keepdims=True)
    forecast, e, trust = _network(A, prior, y, weight, ne, short, rng)
    noise = np.mean(abs(np.diff(r)-drift))*1.25
    q = _intervals(e/scale[target], weight*scale[target]**1.5, ne, short,
                   noise, mid, trust, x, origin)

    right = np.searchsorted(mid, h).clip(0, len(mid)-1)
    left = (right-1).clip(0)
    a = ((h-mid[left])/np.maximum(1, mid[right]-mid[left])).clip(0, 1)

    def at(j):
        return forecast(j) - state[-1]*revert[j] + future_scale*q[j].T

    return level[-1] + trend(h) + season + (1-a)*at(left) + a*at(right)


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs):
        return np.zeros((9, H))
    v = y[obs]
    # Treat isolated values orders of magnitude beyond the history as gaps.
    if len(v) >= 4:
        with np.errstate(all='ignore'):
            typical = np.quantile(abs(v), .98, method='lower')
            if typical > 0:
                keep = abs(v)/100 <= typical
                obs, v = obs[keep], v[keep]
            elif np.count_nonzero(v) == 1 and len(v) > 10:
                return np.zeros((9, H))
    low, high = v.min(), v.max()
    if low == high:
        return np.full((9, H), low)
    with np.errstate(all='ignore'):
        # Normalize before interpolation to avoid overflow on opposite signs.
        size = max(-low, high)
        h = np.arange(1, H+1) + len(y)-1-obs[-1]
        obs = obs-obs[0]
        n = obs[-1]+1
        x = np.interp(np.arange(n), obs, v.clip(-size, size)/size)
        lo, md, hi = np.quantile(x, [.05, .5, .95])
        compress = md-lo > 2*(hi-md)+1e-12 and hi-lo > 1e-9
        if compress:
            unit = max(np.median(abs(x-md))*2, .05*(hi-lo))
            x = np.arcsinh((x-md)/unit)
        elif low >= 0:
            x = np.sqrt(x.clip(0))

        if len(v) < 10:
            out = np.repeat(np.quantile(x[obs], Q)[:, None], H, 1)
        else:
            out = _model(x, obs, h, _periods(n, m, freq))
        if compress:
            out = md + unit*np.sinh(out.clip(-8, 8))
        elif low >= 0:
            out = out.clip(0)**2
        out = out.clip(0 if low >= 0 else -4, 0 if high <= 0 else 4)
        out = np.nan_to_num(out*size)
        if low >= 0 and np.all(v == np.rint(v)):
            out = np.rint(out)
        return np.maximum.accumulate(out, axis=0)
