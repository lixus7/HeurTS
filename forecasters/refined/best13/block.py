"""Direct, clock-conditioned regression from a past block to a future block."""
import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.special import ndtri

Q = np.arange(1, 10) / 10
EPS = 1e-10


def _periods(n, m, freq):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    periods = {int(m)}
    secs = dict(S=1, T=60, MIN=60, H=3600, D=86400, B=86400).get(unit)
    if secs:
        days = (1, 5 if unit == 'B' else 7, 365.25)
        periods.update(round(d * 86400 / secs / step) for d in days)
    elif unit[:1] in ('W', 'M', 'Q'):
        periods.add(round(dict(W=52, M=12, Q=4)[unit[0]] / step))
    return sorted(p for p in periods if 2 <= p <= n//2)


def _calendar(x, periods, h):
    """Static phase effects from contrasts with a centered full-cycle mean."""
    n = len(x)
    ix = np.arange(-n, 0)
    r, future = x.copy(), np.zeros(len(h))
    scale, spread = np.ones(n), np.ones(len(h))
    for p in periods:
        k = min(200, n//p)
        z = (r-smooth(r, p))[-k*p:].reshape(k, p)
        if p % 2 == 0:
            z = .5*(z + (r-smooth(r, p, origin=-1))[-k*p:].reshape(k, p))
        z -= z.mean(1, keepdims=True)
        center = z.mean(0)
        err = abs(z-center)
        limit = err.mean(0) + .5*err.mean() + EPS
        z = center + limit*((z-center)/limit).clip(-2, 2)
        w = np.exp(np.arange(-k, 0)/min(40, k*.7))
        w /= w.sum()

        def shrink(rows):
            phase = w @ rows
            variance = w @ np.mean((rows-phase)**2, 1)
            noise = variance*(w @ w)/(1-w @ w)
            return phase * max(0., 1-1.5*noise/(np.mean(phase**2)+1e-18))

        if p >= 24:
            low = smooth(z, 1+2*max(1, p//40), axis=1, mode='wrap')
            b = shrink(low) + shrink(z-low)
        else:
            b = shrink(z)
        if not np.any(b):
            continue

        # Cap the old profile by the energy and alignment of recent cycles.
        recent = z[-max(2, min(8, k//8)):]
        power = b @ b / p + EPS**2
        agreement = np.mean(recent.mean(0)*b)/power
        amplitude = np.sqrt(np.mean(recent**2)/power)
        b *= min(1., amplitude, max(.05, 1.3*agreement)) * min(1., (k-1)/3)
        future += b[(h-1) % p]
        r -= b[ix % p]
        err = abs(z-b).mean(0)
        sc = (err + .4*err.mean() + EPS)/(1.4*err.mean() + EPS)
        sc **= .8*k/(k+5)
        scale *= sc[ix % p]
        spread *= sc[(h-1) % p]
    return r, future, scale, spread


def _blocks(r, t, d, periods, short):
    """Return the past shape matrix, anchor, and targets. t counts known samples."""
    n = len(r)
    u = np.arange(n) - (n-1)/2
    diff = np.diff(r)
    motion = abs(diff).sum() + EPS
    steady = np.clip(2.5*(abs(diff.sum())-abs(diff).max())/motion, 0, 1)
    cap = 3*(abs(diff).mean()+EPS)
    diff = diff.clip(-cap, cap)
    noise = abs(diff).mean() + EPS
    slope = (r @ u)/(u @ u)
    power = slope*slope*(u @ u)/(n*r.var()+EPS)
    drift = slope*power*(1-.5*short*(1-steady))
    trend = drift*u + r.mean()
    z = r-trend

    # Negative correlation between consecutive steps indicates measurement noise.
    a, b = diff[:-1], diff[1:]
    ratio = np.clip(-(a @ b)/(a @ a + EPS), 0, .49)
    width = min(t[0], 1+round(1.5*ratio/(.52-ratio)))
    sums = np.r_[0, z.cumsum()]

    def avg(w):
        return (sums[t]-sums[t-w])/w

    level = avg(width)
    target = t[:-1, None]+d-1
    change = np.mean((z[target]-level[:-1, None])**2, 0)
    rho = change/(np.mean(z*z) + EPS + np.mean(level**2))
    decay = rho.clip(0, 1)**1.6/(1+10*d/n)*(1-.95*short*(1-steady))
    anchor = trend[t-1, None] + (1-decay)*level[:, None] + drift*d/(1+2*d/n)
    if short > .01:
        # A tangent estimated after subtracting the largest step from
        # directional evidence. A single jump is insufficient for a trend.
        k = min(t[0]-1, 12)
        speed = -np.diff(r[t[:, None]-1-np.arange(k+1)], axis=1)
        jump = abs(speed).max(1)
        direction = (abs(speed.sum(1))-jump)/(abs(speed).sum(1)+EPS)
        velocity = speed.mean(1)*np.clip(1.6*direction, 0, 1)
        bias = (.75*velocity+.25*drift)*np.clip(4/(jump/(noise+EPS)+EPS), .1, 1)
        prior = (level+trend[t-1])[:, None] + bias[:, None]*d/(1+1.5*d/n)
        anchor += short*(prior-anchor)

    # Encode the past by contrasts at increasing lags. Each column of
    # the response matrix has its own coefficients on all these contrasts.
    features = [level]
    prev = avg(1)
    for w in (2, 3, 4, 6, 9, 13, 20, 30, 45, 68, 102, 153, 230, 345):
        if w > t[0]:
            break
        v = avg(w)
        features.append(prev-v)
        prev = v
    for p in periods:
        if p < t[0]:
            j = t-p
            features.extend([z[j]-avg(1), z[j-1]-avg(1)])
    X = np.array(features).T
    X = (X/(X.std(0)+EPS)).clip(-4, 4)
    if periods:
        phase = 2*np.pi*t[:, None]/periods[0]
        X = np.c_[X, np.sin(phase)*X*.55, np.cos(phase)*X*.55]
    return X, anchor, target, noise


def _transfer(X, Y, t, span, short):
    """Shared robust block weights and a direct multi-output ridge fit."""
    count = len(Y)
    w = np.exp(2*(t[:-1]-t[-1])/t[-1])

    def solve(j):
        A = X[:j].T*w[:j]
        penalty = w[:j].sum()*.08 + 2
        return np.linalg.solve(A @ X[:j] + penalty*np.eye(len(A)), A @ Y[:j])

    # Conditional on the historical decomposition, check the transfer on
    # later rows. No training response extends into the validation targets.
    b = max(1, count//2)
    test = np.searchsorted(t, t[b-1]+span)
    v = Y[test:]
    if len(v):
        err = v - X[test:-1] @ solve(b)
        loss = abs(err).mean()/(abs(v).mean()+EPS)
    else:
        loss = 1.
    trust = np.clip(1+3*(1-loss), .1, 1)*(1-.95*short)
    err = abs(Y - X[:-1] @ solve(count))
    size = np.mean(err/(err.mean(0)+EPS), 1)
    w /= np.maximum(.5, size)**(1-short)
    return (X @ solve(count))*trust, trust


def _distribution(X, e, d, short, trust, noise):
    # Tilt the empirical residual CDF by the leverage of past blocks
    # at the current input. Center the tilt and keep every mass positive.
    A = X[:-1]
    count = len(A)
    a = X[-1] @ np.linalg.solve(A.T @ A + .18*count*np.eye(A.shape[1]), A.T)
    w = (1+(a-a.mean())*count).clip(.05, 6)
    w = 1+(w-1)*trust*(1-short)
    order = e.argsort(axis=0)
    c = w[order].cumsum(0)
    j = (c[None] < c[-1]*Q[:, None, None]).sum(1)
    q = np.take_along_axis(np.take_along_axis(e, order, 0), j, 0)
    bias = q[4].copy()
    q -= bias
    q = (1-short*.7)*q + short*.7*ndtri(Q[:, None])*noise*d**.45
    q *= 1.25 + .2*(1-trust)
    return bias*(1-short), q


def _forecast(x, h, periods):
    n = len(x)
    r, season, scale, spread = _calendar(x, periods, h)
    offset, factor = 0., 1.
    # Change coordinates when level AND amplitude move in a seasonal series.
    if periods and n > 160 and n >= 8*periods[0] and np.any(season):
        span = max(periods[0]*2, min(periods[0]*6, n//7))
        mu = smooth(x, span)
        sd = smooth(abs(x-mu), span) + EPS
        a = abs(mu[-1]-mu.mean())/sd.mean()
        b = abs(np.log(sd.mean()/sd[-1]))
        signal = np.std(x-r)/(sd.mean()+EPS)
        weight = min(1., a*b*3)*(1-160/n)*min(1., signal*2)
        loc = mu.mean()+weight*(mu-mu.mean())
        gain = (sd/sd.mean()).clip(.2, 3)**weight
        r, season, scale, spread = _calendar((x-loc)/gain, periods, h)
        factor, offset = gain[-1], loc[-1]

    limit = min(n//4, h[-1])
    d = np.unique(np.round(np.linspace(1, limit**.5, 70)**2).astype(int))
    start = n//4
    t = np.r_[np.linspace(start, n-limit, min(n-limit-start+1, 600)).astype(int), n]
    short = 1/(1+(n/95)**2)
    X, base, target, noise = _blocks(r, t, d, periods, short)
    Y = r[target]-base[:-1]
    move, trust = _transfer(X, Y, t, d[-1], short)
    fit = base + move
    bias, q = _distribution(X, (r[target]-fit[:-1])/scale[target], d, short, trust, noise)

    j = np.searchsorted(d, h).clip(1, len(d)-1)
    u = ((h-d[j-1])/(d[j]-d[j-1])).clip(0, 1)

    def interp(v):
        return v[..., j-1]*(1-u)+v[..., j]*u

    width = spread*np.maximum(1, h/d[-1])**.22
    return offset + factor*(season + interp(fit[-1]+bias) + width*interp(q))


def predict(y, H, m, freq):
    """Return noncrossing deciles, shape (9, H), without modifying y."""
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs):
        return np.zeros((9, H))
    v = y[obs]
    with np.errstate(all='ignore'):
        if len(v) >= 4:
            typical = np.quantile(abs(v), .98, method='lower')
            if typical > 0:
                keep = abs(v)/100 <= typical
                obs, v = obs[keep], v[keep]
            elif np.count_nonzero(v) <= max(1, len(v)//100):
                return np.zeros((9, H))
        low, high = v.min(), v.max()
        if low == high:
            return np.full((9, H), low)
        h = np.arange(H) + len(y)-obs[-1]
        obs -= obs[0]
        n = obs[-1]+1
        size = max(-low, high)
        # Normalize before interpolation, including histories of opposite signs.
        x = np.interp(np.arange(n), obs, v/size)
        if len(v) < 12:
            q = np.repeat(np.quantile(x[obs], Q)[:, None], H, 1)
        else:
            lo, md, hi = np.quantile(x, [.05, .5, .95])
            left = n > 64 and md-lo > 2*(hi-md)+EPS
            log = low/size > 1e-6 and n < 96
            if left:
                unit = max((hi-lo)*.06, np.median(abs(x-md))*2, EPS)
                x = np.arcsinh((x-md)/unit)
            elif log:
                x = np.log(x)
            elif low >= 0:
                x = np.sqrt(x)
            q = _forecast(x, h, _periods(n, m, freq))
            if left:
                q = md + unit*np.sinh(q.clip(-8, 8))
            elif log:
                q = np.exp(q.clip(-100, 1))
            elif low >= 0:
                q = q.clip(0)**2
        q = np.nan_to_num(q.clip(0 if low >= 0 else -4, 0 if high <= 0 else 4)*size)
        if np.all(v == np.rint(v)):
            q = np.rint(q)
        return np.maximum.accumulate(q, axis=0)
