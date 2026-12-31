import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import nnls
from scipy.special import ndtri

_Q = np.arange(1, 10) / 10
_NORMAL = ndtri(_Q)[:, None]
_EDGES = np.r_[0, np.repeat(2**np.arange(12), 4).cumsum()]
_STEPS = np.unique(np.geomspace(1, 900, 64).round().astype(int))


def _cycle(x, ok, p, memory, smooth):
    """Estimate a phase effect, with separate shrinkage for fine detail."""
    n = x.size
    k = min(n // p, 3 * memory)
    if k < 2:
        return np.zeros(p), 0.
    # Subtract centred full-cycle averages. End-align rows to preserve phase.
    a = x[-k*p:]
    level = uniform_filter1d(a, p)
    # Continue the local slope at both edges using complete cycles.
    means = a.reshape(k, p).mean(1)
    d = np.arange(p//2) - (p-1)/2
    level[:p//2] = means[0] + d * (means[1]-means[0])/p
    level[-(p//2):] = means[-1] + d[::-1] * (means[-2]-means[-1])/p
    z = (a - level).reshape(k, p)
    mask = ok[-k*p:].reshape(k, p)
    z -= (z * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True).clip(1)
    w = mask * np.exp(np.arange(1-k, 1)[:, None] / memory)
    w[:, mask.sum(0) < 2] = 0.
    w /= w.sum(0).clip(1.e-12)
    inv = (w*w).sum(0)

    def pool(band):
        mean = (w * band).sum(0)
        noise = (w * (band - mean)**2).sum(0)
        noise = (noise * inv).sum() / max((1-inv)[inv > 0].mean(), .1)
        power = mean @ mean
        gain = max(0., 1 - 1.4 * noise / (power + 1.e-24))
        return gain * mean, gain

    if not w.any():
        return np.zeros(p), 0.
    if smooth > 1:
        coarse = uniform_filter1d(z, smooth, axis=1, mode='wrap')
        template, gain = pool(coarse)
        detail, _ = pool(z - coarse)
        template += detail
    else:
        template, gain = pool(z)
    return template - template.mean(), gain


def _drift(x, slow):
    # Two time scales reduce the leverage of either endpoint.
    def fit(a):
        t = np.arange(a.size) - (a.size - 1) / 2
        b = a - a.mean()
        slope = (b @ t) / (t @ t)
        r2 = slope**2 * (t @ t) / (b @ b + 1.e-24)
        return slope * min(1., r2 * (1.5 if slow else 1.))**(1 if slow else 4)
    if x.size < 6:
        return 0.
    slope = (2*fit(x) + fit(x[x.size//2:])) / 3
    return slope if abs(slope)*x.size > .1*x.std() else 0.


def _variogram(x, ok, size, window):
    # Fit a non-negative mixture of white noise, Matern 3/2 and diffusion.
    n = len(x)
    lags = np.unique(np.geomspace(1, max(2, n//3), 24).round().astype(int))
    v = []
    for lag in lags:
        d = x[lag:] - x[:-lag]
        if ok is not None:
            both = ok[lag:] & ok[:-lag]
            if both.any():
                d = d[both]
        moment = (d @ d) / (2 * len(d))
        if len(d) >= 2*window:
            # Let recent volatility and the longer record contribute equally.
            recent = d[-window:]
            moment = (moment + (recent @ recent)/(2*window)) / 2
        v.append(moment)
    v = np.array(v)
    scales = 2.**np.arange(0, np.log2(lags[-1]))

    r = lags[:, None] / scales
    design = np.column_stack((np.ones(len(v)), 1 - (1+r)*np.exp(-r), lags))
    norm = v + v.max() * 1.e-5 + 1.e-24
    scaled = design / norm[:, None]
    col = np.linalg.norm(scaled, axis=0)
    try:
        coef = nnls(scaled / col, v / norm)[0] / col
    except (RuntimeError, np.linalg.LinAlgError):
        return np.r_[0., np.full(size, np.median(v))]
    t = np.arange(size+1)
    g = coef[0] + coef[-1]*t
    for s, weight in zip(scales, coef[1:-1]):
        if weight > 0:
            g += weight
            r = t[:int(40*s)] / s
            g[:len(r)] -= weight * (1+r) * np.exp(-r)
    g[0] = 0.
    return g


def _krige(x, ok, h, window):
    """Ordinary kriging. Aggregate older observations in doubling blocks."""
    w = min(len(x), window)
    g = _variogram(x, None if ok.all() else ok, w + h[-1], w)
    # First and second sums give exact point-block and block-block moments.
    G = np.r_[0., g.cumsum()]
    F = G.cumsum()
    edge = np.minimum(w, _EDGES)
    i, j = edge[:-1], edge[1:]
    keep = j > i
    if not ok.all():
        count = np.r_[0, ok[::-1].cumsum()]
        keep &= count[j] > count[i]
    i, j = i[keep], j[keep]
    width = j-i
    values = np.r_[0., x[-w:][::-1].cumsum()]
    obs = (values[j] - values[i]) / width
    mat = F[abs(j[:, None]-i)] + F[abs(i[:, None]-j)]
    mat -= F[abs(i[:, None]-i)] + F[abs(j[:, None]-j)]
    mat /= width[:, None] * width
    d = (G[j[:, None]+h] - G[i[:, None]+h]) / width[:, None]
    scale = max(g[1], 1.e-24)
    A = np.ones((len(i)+1,)*2)
    A[:-1, :-1] = mat / scale - .04 * np.eye(len(i))
    A[-1,-1] = 0
    rhs = np.vstack((d / scale, np.ones(len(h))))
    weights = np.linalg.solve(A, rhs)
    mu = obs @ weights[:-1]
    var = (weights * rhs).sum(0) * scale
    return mu, np.sqrt(var.clip(0))


def _zero_mass(zero, ok, h, p, gain):
    """Shrink phase frequencies and let persistence of the last state decay."""
    state = zero.astype(float)
    base = state[ok].mean()
    if base == 0 or base == 1:
        return base
    phase = np.arange(-len(ok), 0) % p
    if p == 1 or len(ok) < 2*p:
        phase[:] = 0
        p = 1
    total = np.bincount(phase, weights=ok, minlength=p)
    hits = np.bincount(phase, weights=zero & ok, minlength=p)
    prior = 2 + 16*(1-gain)
    prob = (hits + prior*base) / (total + prior)
    z = (state - prob[phase])*ok
    rho = (z[1:] @ z[:-1]) / (z @ z + 1.e-12)
    return prob[(h-1) % p] + max(0., rho)**h * z[-1]


def _forecast(x, ok, h, p, freq, zero):
    n = len(x)
    slow = freq in ('A', 'Y', 'Q', 'M')
    daily = freq == 'D'
    weekly = freq == 'W'
    if daily:
        p = 7
    if weekly:
        p = 52
    subday = p >= 24 and not (daily or weekly or slow or freq.endswith('S'))
    window = (max(16, 6*p) if slow else 52 if weekly else
              84 if daily else max(96, 21*p))
    w = min(n, window)
    local = x[-w:][ok[-w:]]
    if len(local) >= 6 and local.min() == local.max():
        return np.full((9, len(h)), local[0])
    x = x.copy()
    season = np.zeros(len(h))
    gain = 0.
    periods = [(p, 6 if slow or weekly else 16,
                5 if weekly else 2*(p//48)+1)]
    if subday:
        periods.append((7*p, 8, 2*(p//24)+1))
    if daily:
        periods.append((365, 6, 31))
    for period, memory, smooth in periods:
        if period <= 1 or 2*period > n:
            continue
        profile, strength = _cycle(x, ok, period, memory, smooth)
        x -= profile[np.arange(-n, 0) % period]
        season += profile[(h-1) % period]
        if period == p:
            gain = strength

    slope = _drift(x[-w:], slow)
    # Estimate lag dispersion over more history than the local level.
    x, ok = x[-4*window:], ok[-4*window:]
    if slope:
        x = x[-w:] - slope * np.arange(1-w, 1)
        ok = ok[-w:]
    # Only interpolate the smooth component. Calendar effects stay exact.
    steps = np.append(_STEPS[_STEPS < len(h)], len(h)) + h[0]-1
    mu, sd = _krige(x, ok, steps, w)
    mu, sd = np.interp(h, steps, mu), np.interp(h, steps, sd)
    damp = -w * np.expm1(-h / w)
    mu += slope * damp
    sd = np.hypot(sd, .3 * slope * damp)

    # Shape on the local scale, including atoms and within-day heterogeneity.
    z = x[-w:][ok[-w:]]
    s = z.std()
    if s < 1.e-12:
        return mu + season + sd * _NORMAL
    z = (x[-w:] - z.mean()) / s
    shape = np.quantile(z[ok[-w:]], _Q)[:, None]
    if gain and p > 1 and w >= 4*p:
        b = z[-(w//p)*p:].reshape(-1, p)
        valid = ok[-b.size:].reshape(b.shape)
        b = np.where(valid, b, b.max())
        b.sort(axis=0)
        count = valid.sum(0)
        pos = np.clip(_Q[:,None]*count-.5, 0, (count-1).clip(0))
        lo = pos.astype(int)
        idx = np.arange(p)
        part = b[lo,idx] + (pos-lo)*(b[np.ceil(pos).astype(int),idx]-b[lo,idx])
        part[:,count == 0] = 0.
        mix = gain * count / (count+6)
        shape = (shape + mix * (part-shape))[:,(h-1)%p]
    blend = min(1., ok[-w:].sum()/48) * np.minimum(1., sd/s)
    ans = mu + season + sd * (_NORMAL + blend * (shape - _NORMAL))
    if zero is not None:
        mass = _zero_mass(zero[-w:], ok[-w:], h, p, gain)
        ans = np.where(_Q[:,None] <= mass, -np.inf, ans)
    return ans


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float).ravel()[-8192:]
    ok = np.isfinite(y)
    ids = np.flatnonzero(ok)
    if not ids.size:
        return np.zeros((9, H))
    a = y[ok]
    if a.min() == a.max():
        return np.full((9, H), a[0])
    gap = len(y)-1-ids[-1]
    ok = ok[ids[0]:ids[-1]+1]
    h = np.arange(1, H+1) + gap
    nonneg = a.min() >= 0
    integral = nonneg and (a == np.rint(a)).all()
    with np.errstate(all='ignore'):
        # Pick the unit before dividing, so one spike cannot erase small data.
        k = max(1, len(a)//100) if len(a) >= 6 else 0
        ordered = np.partition(a, (k, len(a)//2, len(a)-1-k))
        lo, med, hi = ordered[k], ordered[len(a)//2], ordered[-1-k]
        if lo == hi:
            if a[-1] == med or a[-2] == med:
                return np.full((9,H), med)
            lo, hi = a.min(), a.max()
        scale = max(abs(lo), abs(hi))
        lo, med, hi = lo/scale, med/scale, hi/scale
        margin = 2*(hi-lo)
        v = (a / scale).clip(lo-margin, hi+margin)
        soft = max(med, hi/4, 1.e-12)
        if nonneg:
            v = np.arcsinh(v / soft)
        center = np.median(v)
        unit = np.max(abs(v-center))
        if not unit:
            return np.full((9,H), ordered[len(a)//2])
        v = (v-center)/unit
        x = np.interp(np.arange(len(ok)), ids-ids[0], v)
        if len(a) < 6:
            ans = np.repeat(np.quantile(v, _Q)[:, None], H, axis=1)
        else:
            try:
                zero = y[ids[0]:ids[-1]+1] == 0 if nonneg and a.min() == 0 else None
                ans = _forecast(x, ok, h, max(1, int(m)), str(freq).upper(), zero)
            except np.linalg.LinAlgError:
                ans = np.repeat(np.quantile(v, _Q)[:, None], H, axis=1)
        ans = np.nan_to_num(ans).clip(v.min()-1, v.max()+1)*unit + center
        if nonneg:
            ans = np.sinh(ans.clip(0)) * soft
        out = np.nan_to_num(ans * scale)
    if integral:
        out = np.rint(out)
    return np.maximum.accumulate(out, axis=0)
