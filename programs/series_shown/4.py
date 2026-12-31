import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.fft import dct, irfft, next_fast_len
from scipy.special import ndtri

PROB = np.arange(1, 10) / 10
NORMAL = ndtri(PROB)[:, None]


def deciles(x):
    # Midpoint plotting positions. Columns are independent phases.
    n = len(x)
    j = (n*PROB-.5).clip(0, n-1)
    i = j.astype(int)
    f = (j-i).reshape((-1,) + (1,)*(x.ndim-1))
    a = np.sort(x.T).T
    return a[i] + f*(a[np.minimum(i+1, n-1)]-a[i])


def smooth(x, k, wrap=False):
    # A centred boxcar, averaging the two alignments for even k.
    if k <= 1:
        return x
    mode = 'wrap' if wrap else 'nearest'
    a = uniform_filter1d(x, k, mode=mode)
    if k % 2 == 0:
        if wrap:
            a = (a + np.roll(a, -1, axis=-1))/2
        else:
            a[:-1] = (a[:-1]+a[1:])/2
    if not wrap:
        i = k // 2
        a[:i] = a[i]
        a[-i:] = a[-1-i]
    return a


def fold(x, valid, p, sub):
    # Estimate the repeatable part separately at each resolution.
    k = min(32, len(x) // p)
    a = x[-k*p:]
    b = smooth(a, p)
    # Continue the local slope across the incomplete end windows.
    i = p//2
    j = min(p, len(a)-1-2*i)
    ramp = np.arange(i, 0, -1)/j
    b[:i] -= (b[i+j]-b[i])*ramp
    b[-i:] += (b[-1-i]-b[-1-i-j])*ramp[::-1]
    d = (a-b).reshape(k, p)
    if valid is not None:
        ok = valid[-k*p:].reshape(k, p)
        cnt = ok.sum(0)
        d = np.where(ok, d, 0.)
        avg = d.sum(0) / np.maximum(cnt, 1)
        d = np.where(ok, d, avg)
        k = cnt.mean()
        if k <= 1:
            return np.zeros(p), 0.
    out = np.zeros(p)
    leverage = 0.
    for w in sorted({max(1, sub//12), sub if sub < p else 1, 1}, reverse=True):
        part = smooth(d, w, True)
        mu = part.mean(0)
        signal = mu @ mu
        noise = np.sum((part-mu)**2) / (k-1) / k
        if signal > noise:
            gain = 1-noise/signal
            out += mu * gain
            leverage = max(leverage, gain/(w*max(k,2)))
        d = d-part
    if valid is not None:
        out *= np.minimum(cnt/2, 1.)
    return out - out.mean(), leverage


def periods(freq, m):
    f = str(freq).upper()
    pp = [(m, m)] if m > 1 else []
    if f in ('D','1D'):
        return [(p,p) for p in dict.fromkeys([7, m, 365]) if p>1]
    if f.startswith(('W','1W')):
        return pp if m == 52 else pp+[(52, 52)]
    unit = f.lstrip('0123456789')
    if unit in ('S','T','MIN','H'):
        step = int(f[:-len(unit)] or 1)
        day = dict(S=86400,T=1440,MIN=1440,H=24)[unit] // max(1,step)
        if day > 1:
            if day != m:
                pp.append((day, day))
            if 7*day != m:
                pp.append((7*day, day))
    return pp


def dynamics(x, h):
    # Ordinary kriging from disjoint dyadic blocks of past values.
    n = len(x)
    u = x-x.mean()
    size = next_fast_len(n)
    a = np.pad(u, (0, size-n), mode='edge') if size > n else u
    # DCT magnitudes equal those of a reflection-padded Fourier transform.
    c = irfft(dct(a)**2, n=2*size)[:n+1]
    if c[0] < np.finfo(float).tiny:
        return np.full(h.size, x[-1]), np.zeros(h.size)
    scale = np.sqrt(c[0]/(2*size))
    c /= c[0]

    # Integrate twice so any pair of block means costs four lookups.
    v = np.cumsum(c)-.5
    P = np.r_[0., np.cumsum(v)]
    ends = 2**np.arange(int(np.log2(n//2))+1)
    starts = np.r_[0, ends[:-1]]
    w = ends-starts
    def cov(i):
        return P[abs(i-ends[:,None])] - P[abs(i-starts[:,None])]
    K = (cov(starts)-cov(ends)) / w / w[:, None]

    # Stabilize long extrapolations with a random walk component.
    L = max(2, n//8)
    j = max(1, L//4)
    walk = max(0., (v[j]-.5)/j - (v[L]-.5)/L) / L
    age = (starts+ends-1)/2
    R = np.minimum.outer(age, age)
    R.flat[::len(R)+1] -= (w-1/w)/6

    # Average target covariances over a band proportional to lead.
    stop = min(h[-1], 2*L)
    grid = [1]
    while grid[-1] < stop:
        grid.append(min(stop, grid[-1]+1+grid[-1]//8))
    t = np.array(grid)
    radius = t//4
    def rect(j):
        return P[t+radius+j[:,None]] - P[t-radius+j[:,None]-1]
    C = (rect(ends)-rect(starts)) / w[:,None] / (2*radius+1)
    A = K + walk*R
    A.flat[::len(A)+1] += max(1e-10, 1-c[1])/np.sqrt(n)
    rhs = np.column_stack((np.ones(len(A)), C))
    try:
        b = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        b = np.linalg.lstsq(A, rhs, rcond=None)[0]
    mass = b[:, :1]
    B = b[:, 1:]
    B += mass*((1-B.sum(0))/mass.sum())
    means = np.diff(np.r_[0., np.cumsum(u[::-1])[ends]]) / w
    center = x.mean() + means @ B
    var = 1 + (B*(K@B-2*C)).sum(0)
    var = np.interp(h, t, var) + walk*np.maximum(h-stop, 0)
    return np.interp(h, t, center), scale*np.sqrt(np.maximum(var, 0.))


def zero_mass(x, valid, phase, h):
    # Pool sparse phase counts, then condition on the current run.
    a = (x == 0).astype(float)
    k = len(x)//phase
    ok = np.ones(len(x), bool) if valid is None else valid
    base = a[ok].mean()
    counts = ok[-k*phase:].reshape(k,phase).sum(0)
    hits = (a*ok)[-k*phase:].reshape(k,phase).sum(0)
    rate = (hits+4*base)/(counts+4)
    both = ok[:-1] & ok[1:]
    z = a - rate[np.arange(-len(x), 0) % phase]
    lag = z[:-1][both]
    rho = np.clip((lag @ z[1:][both])/(1+lag @ lag), 0, 1)
    return rate[(h-1)%phase] + z[-1]*rho**h


def adjust_step(r):
    # A single jump between two distinct, sustained levels.
    delta = np.diff(r)
    i = abs(delta).argmax()+1
    w = min(i, len(r)-i, 32)
    if w < 4 or abs(delta[i-1]) < 8*abs(delta).mean():
        return
    left, right = r[i-w:i], r[i:i+w]
    shift = right.mean()-left.mean()
    settled = abs(r[-w:].mean()-right.mean()) < abs(shift)/2
    if settled and shift*delta[i-1] > 0 and shift**2 > 9*(left.var()+right.var()):
        r[:i] += shift


def forecast(x, valid, h, m, freq, sparse):
    n = x.size
    s = np.zeros(h.size)
    r = x.copy()
    phase = 1
    inflation = 1.
    for p, sub in periods(freq, m):
        if p*2 > n:
            continue
        a, leverage = fold(r, valid, p, sub)
        # Undo part of the variance loss from fitting a short profile.
        inflation *= np.sqrt((1+leverage)/(1-leverage))
        if phase == 1:
            phase = p
        s += a[(h-1) % p]
        r -= a[np.arange(-n,0) % p]
        if valid is not None:
            idx = np.flatnonzero(valid)
            r[~valid] = np.interp(np.flatnonzero(~valid), idx, r[idx])

    # After estimating long seasons, localize the stochastic component.
    n = min(n, max(256, 8*phase, 8*len(h)))
    r = r[-n:]
    if valid is not None:
        valid = valid[-n:]
    adjust_step(r)
    # Retain a drift only when it dominates the historical variance.
    time = np.arange(n)-(n-1)/2
    slope = (time @ r)/(time @ time)
    strength = slope**2*(time @ time)
    if strength > 0:
        slope *= max(0, 2 - np.sum((r-r.mean())**2)/strength)
    r -= slope*(time-time[-1])
    drift = -slope*(n/3)*np.expm1(-3*h/n)
    pred, sd = dynamics(r, h)
    pred += s + drift

    # Estimate the marginal shape without imposing symmetry on counts.
    width = min(n, max(32, 4*len(h), 4*phase))
    z = r-smooth(r, width) if width < n else r-r.mean()
    obs = z if valid is None else z[valid]
    scale = obs.std()
    sd *= inflation
    if scale <= np.finfo(float).eps:
        return pred + NORMAL*sd
    recent = obs[-max(32, phase*2, len(h)):]
    sd *= np.sqrt((1+recent.var()/scale**2)/2)
    shape = (deciles(obs)-obs.mean())[:,None]/scale
    shape += (NORMAL-shape)*(8/(8+obs.size))
    k = min(32, n//phase)
    if phase > 1 and k >= 4:
        a = z[-k*phase:].reshape(k, phase)
        q = deciles(a) - a.mean(0)
        weight = k/(k+16)
        if valid is not None:
            weight *= valid[-k*phase:].reshape(k,phase).mean(0)
        shape = (shape + (q/scale-shape)*weight)[:, (h-1)%phase]
    # At very short leads the marginal shape is less informative.
    shape = NORMAL + (shape-NORMAL)*np.minimum(1, sd/scale)
    result = pred + sd*shape
    if sparse:
        mass = zero_mass(x[-n:], valid, phase, h)
        result[PROB[:,None] <= mass] = 0.
    return result


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, float)[-8192:]
    idx = np.flatnonzero(np.isfinite(y))
    if not idx.size:
        return np.zeros((9,H))
    v = y[idx]
    lower, upper = v.min(), v.max()
    if lower == upper:
        return np.full((9,H), v[0])
    last = float(v[-1])
    h = np.arange(1,H+1) + y.size-1-idx[-1]
    idx -= idx[0]
    n = idx[-1]+1
    valid = None
    if n != v.size:
        valid = np.zeros(n, bool)
        valid[idx] = True

    ranks = np.rint((len(v)-1)*PROB[::4]).astype(int)
    lo, mid, hi = np.partition(v, ranks)[ranks]
    unit = max(abs(lo), abs(hi))
    if lo == hi and np.count_nonzero(v != mid) == 1:
        return np.full((9,H), mid)
    if unit == 0:
        a = abs(v[v != 0])
        unit = np.partition(a, (len(a)-1)//2)[(len(a)-1)//2]
    positive, negative = lower >= 0, upper <= 0
    counts = positive and np.all(v == np.rint(v))
    sparse = positive and np.count_nonzero(v) <= .9*len(v)
    v = v/unit
    lo, mid, hi = lo/unit, mid/unit, hi/unit
    span = hi-lo or 1.
    v = v.clip(lo-4*span, hi+4*span)
    root = positive and hi-mid > 1.5*(mid-lo)
    if root:
        v = np.sqrt(v)
    x = v if valid is None else np.interp(np.arange(n), idx, v)
    if v.size < 6:
        q = deciles(v)[:,None] + np.zeros(H)
    else:
        q = forecast(x, valid, h, m, freq, sparse)
    span = v.max()-v.min()
    q = q.clip(v.min()-span, v.max()+span)
    if positive:
        q = np.maximum(q, 0.)
    if negative:
        q = np.minimum(q, 0.)
    if root:
        q = q*q
    q = np.nan_to_num(q*unit, nan=last)
    if counts:
        q = np.rint(q)
    return np.maximum.accumulate(q, axis=0)
