"""Attenuate unsupported day/week patterns in sub-daily forecasts."""
import numpy as np
from scipy.ndimage import uniform_filter1d

WEEK = True
PATH = True
LEVEL = True
RECESSION = True


def _unit(z):
    return np.clip(z, 0., 1.)


def _smooth(x, m):
    a = uniform_filter1d(x, m)
    if m % 2 == 0:
        a = (a + uniform_filter1d(x, m, origin=-1)) / 2
    return a


def _repeat(x, m):
    """Agreement with all OTHER cycles, and with just the previous one."""
    n = len(x) // m
    v = (x - _smooth(x, m))[-n*m:].reshape(n, m)
    size = np.sqrt(np.mean(v*v, axis=1))
    v = v / (size[:, None] + np.median(size) + 1e-12)
    power = np.mean(v*v) + 1e-16
    adjacent = np.mean(v[1:] * v[:-1]) / power
    # Remove self-products from the power of the average template.
    cross = (n * np.mean(v.mean(0)**2) / power - 1) / (n - 1)
    return cross, adjacent


def _weights(x, m):
    n = len(x) // m
    change = np.mean(abs(x[m:] - x[:-m]))
    k = m // 4
    ratio = change / (np.mean(abs(x[k:] - x[:-k])) + 1e-12)
    # If a whole day is about as good a match as 6 hours, don't interfere.
    # Increase smoothly to full eligibility at a 4:3 difference ratio.
    active = _unit(3 * (ratio - 1))
    if not active:
        return 0., 0., 0.
    c, r = _repeat(x, m)
    # Protect persistent shape, accumulated weak signal, or a strong
    # one-cycle match (e.g. a slowly shifting peak).
    day = _unit(1 - max(5*c, c*n/4, 2*r))
    weak = _unit(2 - 3*max(c, r))
    week = 0.
    if weak and n >= 14:
        residual = x[-n*m:].reshape(n, m)
        template = (x - _smooth(x, m))[-n*m:].reshape(n, m).mean(0)
        b, v = _repeat((residual - template).ravel(), 7*m)
        week = weak * _unit(1 - max(6*b, b*(n//7)/3, 3*v))
        # Protect weekday/weekend level differences, even for flat days.
        guard = _unit(2 - 4*max(b, v))
        day *= guard
        weak *= guard
    level = weak * _unit(2*change - .5)
    return active*day, active*week, active*level


def _pool(q, t, m):
    # Average the same phase over a centred week. Downweight pairs
    # straddling the transition from nowcasting to longer horizons.
    p = q.copy()
    total = np.ones(len(t))
    for d in range(m, min(len(t), 4*m), m):
        w = _unit(t[:-d]/d)**2
        p[:, d:] += w*q[:, :-d]
        p[:, :-d] += w*q[:, d:]
        total[d:] += w
        total[:-d] += w
    return p/total


def _validation(x, t, m):
    """Rolling comparison of the recent level with the expanding mean."""
    n = len(x)
    end = min(len(t), n//4)
    h = np.unique(np.rint(np.geomspace(m//4, end, 12)).astype(int))
    i = np.linspace(n//2, n-end, 32, dtype=int)
    truth = x[i[:, None] + h - 1]
    cum = np.r_[0., x.cumsum()]
    past = cum[i]/i
    local = (x[i-1] + (cum[i]-cum[i-m])/m)/2
    near = np.mean(abs(truth - local[:, None]), axis=0)
    far = np.mean(abs(truth - past[:, None]), axis=0)
    # Full confidence at parity, none if the past mean errs 3x as much.
    conf = _unit((3*near - far)/(near + far + 1e-12))
    return np.interp(t, h, conf)


def _paths(x, t, m):
    """Quantiles following similar levels and changes, ignoring clock time."""
    n = len(x)
    lags = np.unique(np.maximum(1, np.rint(m*np.array([1/32, 1/8, 1/2, 2])).astype(int)))
    lags = lags[lags <= n//5]
    i = np.arange(n-1, lags[-1]-1, -max(1, n//1024))[::-1]
    d = x[i, None] - x[i[:, None] - lags]
    features = np.arcsinh(d/(np.mean(abs(d), axis=0) + 1e-9))
    dist = np.mean((features - features[-1])**2, axis=1) + .5*(x[i] - x[-1])**2
    hs = np.unique(np.rint(np.geomspace(1, min(len(t), n//4), 32)).astype(int))
    result = []
    for h in hs:
        k = np.searchsorted(i, n-h)
        z = i[:k]
        r = dist[:k]
        w = np.exp(-r/(np.partition(r, k//10)[k//10] + .01))
        # Keep the initial offset for slowly varying paths, let it decay
        # as typical movement approaches the scale of the history.
        movement = np.mean(abs(x[z+h] - x[z]))
        keep = 1/(1 + 2*movement**2)
        future = x[z+h] + keep*(x[-1] - x[z])
        j = np.argsort(future)
        mid = w[j].cumsum() - .5*w[j]
        result.append(np.interp(np.arange(1, 10)*.1*w.sum(), mid, future[j]))
    return np.array([np.interp(t, hs, row) for row in np.array(result).T])


def _recession(x, t, m, p):
    """Damp the last slope when frequent small moves oppose rare shocks."""
    k = m//4
    d = x[k:] - x[:-k]
    count = np.mean(np.sign(d))
    energy = np.mean(d*abs(d))/(np.mean(d*d)+1e-12)
    # e.g. more drops than rises but most movement on the way up
    strength = _unit(-10*count*energy)
    if strength == 0:
        return p
    i = np.arange(1, m+1)
    slope = np.median((x[-1]-x[-1-i])/i)*m
    typical = np.median(x[m:]-x[:-m])
    path = x[-1] + (.75*slope + .25*typical)*t/(m + t/3)
    span = p[8] - p[0]
    shift = np.clip(path - p[4], -span/2, span/2)
    return p + .75*strength*shift


def _adjust(y, q, H, m, freq):
    if m < 4 or freq.upper().split('-')[0] in ('M', 'Q', 'A', 'W', 'D'):
        return q
    good = np.isfinite(y)
    if good.sum() < 2*m or H <= m/4 or not good[-1]:
        return q
    x = np.interp(np.arange(len(y)), np.flatnonzero(good), y[good])
    u, s = x.mean(), x.std()
    if s == 0 or not np.isfinite(s):
        return q
    x = (x - u)/s
    a, b, c = _weights(x, m)
    if not (a or b or c):
        return q
    t = np.arange(1, H+1)
    p = q
    ramp = _unit(2*(t/m - .25))
    if WEEK and b and H > m:
        p = q + b*(_pool(q, t, m) - q)
    if a or c:
        conf = _validation(x, t, m)
        if PATH and a:
            w = .75*a*ramp*(.5 + .5*conf)*_unit(7*m/t)
            p = p + w*(u + s*_paths(x, t, m) - p)
        if LEVEL and c:
            uncertain = _unit(np.mean(q[8]-q[0])/s - .5)
            w = c*ramp*conf*uncertain*t/(t + len(x)/8)
            target = u + .5*s*np.median(x)
            p = p + w*(target - _smooth(p.mean(0), min(m, H)))
    if RECESSION and a:
        damped = _recession(x, t, m, (p-u)/s)
        p = p + a*ramp*(u + s*damped - p)
    # Very little to correct when the input quantiles are already smooth.
    delta = p - q
    shape = q - _smooth(q, min(7*m, H))
    evidence = np.sqrt(np.mean(shape**2)) / (np.mean(q[8]-q[0]) + 1e-12*s)
    delta *= _unit(evidence*20)
    # One step size for all quantiles keeps zero-width bands locked.
    size = np.max(abs(delta), axis=0)
    step = np.minimum(1., (q[8]-q[0])/np.maximum(size, 1e-300))
    p = q + step*delta
    return np.maximum(p, 0.) if y[good].min() >= 0 else p


def adjust(y, q, H, m, freq):
    """Return adjusted ordered deciles without changing either input."""
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.isfinite(q).all():
        g = np.isfinite(y)
        q = np.sort(np.where(np.isfinite(q), q, y[g][-1] if g.any() else 0.), axis=0)
    with np.errstate(all='ignore'):
        p = _adjust(y, q, H, m, freq)
    return np.sort(p, axis=0) if p is not q and np.isfinite(p).all() else q
