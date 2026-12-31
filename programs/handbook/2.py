import numpy as np
from scipy.signal import lfilter
from scipy.ndimage import uniform_filter1d
from scipy.special import ndtri

U = np.arange(1, 10) / 10
Z = ndtri(U)


def periods(m, freq, x):
    n = len(x)
    f = str(freq).upper()
    k = int(''.join(c for c in f if c.isdigit()) or 1)
    unit = f.lstrip('0123456789')
    sec = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600, 'D': 86400}
    cand = [int(m)]
    if unit in sec:
        dt = k * sec[unit]
        cand += [d // dt for d in (86400, 604800, 3600, 365*86400)
                 if dt and d % dt == 0]
    elif unit:
        p = {'W': 52, 'M': 12, 'Q': 4, 'B': 5}.get(unit[0], 1)
        cand.append(p // max(1, k))
    # Search for one additional, sharply repeating shape.
    if n >= 64:
        a = np.diff(x)
        a -= a.mean()
        ft = np.fft.rfft(a, 1 << (2*n-1).bit_length())
        r = np.fft.irfft(ft.real**2 + ft.imag**2)[:n//4+1]
        p = 2 + np.argmax(r[2:-1] - np.maximum(r[1:-2], r[3:]))
        if r[p] > max(.12, 4/np.sqrt(n))*r[0]:
            cand.append(int(p))
    # Compare a calendar lag with two nearby, off-phase controls.
    result = []
    for p in dict.fromkeys(cand):
        if not 2 <= p <= n//2:
            continue
        d = max(1, p//4)
        z = x[p+d:]
        dist = abs(z-x[d:n-p]).sum()
        ref = (abs(z-x[:n-p-d]).sum() + abs(z-x[2*d:n-p+d]).sum())/2
        if n < 64 or dist <= .98*ref or (p == m and dist < ref):
            result.append((dist/(ref+1e-12), p))
    return [p for _, p in sorted(result)[:2]]


def smooth(x, d):
    a = 1 - 1/d
    y = lfilter([1/d], [1., -a], x)
    j = min(int(36*d), len(y))
    y[:j] /= 1 - a**np.arange(1, j+1)
    return y


def phase(x, ok, p, d):
    # Same-phase filter, normalized over observed cycles only.
    n = len(x)
    c = (n+p-1)//p
    def filt(z):
        a = np.empty(c*p)
        a[:n] = z
        a[n:] = 0.
        a = a.reshape(c, p)
        if p < 32:
            return lfilter([1.], [1., -d], a, axis=0).ravel()[:n]
        a *= (d**np.arange(c))[:, None][::-1]
        return a.cumsum(axis=0).ravel()[:n]
    den = filt(ok.astype(float))
    return np.divide(filt(x*ok), den, out=x.copy(), where=den > 0)


def features(x, ok, ps):
    n = len(x)
    t = np.arange(n)
    w = np.minimum(t+1, 256)

    def total(a):
        c = np.r_[0., np.cumsum(a)]
        return c[1:] - c[t+1-w]
    avg = total(x) / w
    b = 12*(total(x*t)/w - avg*(t-(w-1)/2)) / np.maximum(w*w-1, 1)
    levels = [x, smooth(x, 4)]
    for d in (16, 64, 256):
        if n >= d:
            levels.append(smooth(x, d))
    seasons = []
    for p in ps:
        s = phase(x, ok, p, .875)
        # For a long cycle, pool across adjacent phases as well.
        radius = p//96
        blur = uniform_filter1d(s, 2*radius+1, mode='nearest') if radius else None
        seasons.append((p, s, phase(x, ok, p, .5), smooth(x-s, 4),
                        smooth(x-s, max(8, p/2)), radius, blur))

    def make(i, h):
        # i is the last visible index. No statistic needs a future cycle.
        step = h / np.sqrt(1 + (h/w[i])**2)
        v = [z[i] for z in levels]
        v += [levels[1][i] + .5*b[i]*(step + np.minimum(3, (w[i]-1)/2)),
              avg[i] + b[i]*((w[i]-1)/2 + step),
              x[i] + (x[i]-x[i-1])*np.minimum(h, 2)]
        for p, s, fast, a, c, radius, blur in seasons:
            j = i - (-h) % p
            y = s[j]
            v.extend([x[j], fast[j], y, y + x[i]-s[i], y+a[i], y+c[i],
                      y+c[i]+.5*b[i]*step])
            if radius:
                v.append(np.where(j+radius <= i, blur[j], y))
        return np.stack(v, axis=-2)
    return make


def stack(e, penalty, sparse):
    # Regularize the error covariance in each horizon band.
    def weights(g):
        j = np.arange(g.shape[1])
        g[:, j, j] += penalty[:, None]*g[:, j, j] + 1e-18
        rhs = np.ones((*g.shape[:2], 1))
        w = np.linalg.solve(g, rhs)[..., 0]
        if w.min() < 0:
            g[:, j, j] *= np.where(w < 0, 100., 1.)
            w = np.maximum(np.linalg.solve(g, rhs)[..., 0], 0)
        return w / w.sum(axis=1, keepdims=True)
    et = e.swapaxes(1, 2)
    w = weights(e @ et)
    if not sparse:
        r = np.abs(np.einsum('ij,ijk->ik', w, e))
        wt = 1 / (r + .25*r.mean(axis=1, keepdims=True) + 1e-12)
        wt /= wt.mean(axis=1, keepdims=True)
        w = weights((e*wt[:, None]) @ et)
    return w


def deciles(x):
    z = np.sort(x, axis=-1)
    return z[..., np.ceil(U*z.shape[-1]).astype(int)-1]


def hurdle(y, fit, f, rows):
    # Estimate the probability before looking up positive magnitudes.
    # Interpolating the quantiles themselves would smear the atom at zero.
    bands, n = y.shape
    groups = max(1, min(8, n//32))
    size = n//groups
    idx = fit.argsort(axis=1)[:, :size*groups]
    def group(x):
        return np.take_along_axis(x, idx, axis=1).reshape(bands, groups, size)
    centers = group(fit).mean(axis=2)
    data = np.sort(group(y), axis=2)
    count = (data > 0).sum(axis=2)
    all_data = np.sort(y)
    total = (y > 0).sum(axis=1)
    rate = total / n
    # Shrink rates toward a common positive-size model.
    mean = y.sum(axis=1) / np.maximum(total, 1)
    prior = (f / np.maximum(mean[rows], 1e-12)).clip(0,1)
    j = (centers[rows] < f[...,None]).sum(axis=-1)
    l = np.maximum(0, j-1)
    u = np.minimum(j, groups-1)
    a = centers[rows, l]
    b = centers[rows, u]
    t = ((f-a)/np.maximum(b-a, 1e-12)).clip(0,1)
    observed = (1-t)*count[rows, l] + t*count[rows, u]
    mass = 8 if groups > 1 else size
    p = (observed + mass*prior + 2*rate[rows]) / (size+mass+2)
    tail = (1-U) / np.maximum(p[...,None], 1e-12)
    rank = np.minimum(tail, 1-1e-12)
    band = rows[...,None]
    pooled = all_data[band, n-1-(rank*total[band]).astype(int)]

    def positive(j):
        z = count[rows, j][...,None]
        value = data[band, j[...,None], size-1-(rank*z).astype(int)]
        return np.where(z >= 4, value, pooled)

    low = positive(l)
    amount = low + t[...,None]*(positive(u)-low)
    extra = (f - a - t*(b-a))*p
    ans = np.where(tail < 1, np.maximum(amount + extra[...,None], 0), 0)
    # Preserve sharp predictable pulses even if rarer than a group.
    err = abs(y-fit).sum(axis=1)
    reliable = (err < .25*y.sum(axis=1))[rows]
    direct = f[...,None] + deciles(y-fit)[rows]
    return np.where(reliable[...,None], np.maximum(direct, 0), ans)


def distribution(y, fit, f, rows, eff, sparse):
    if sparse:
        return hurdle(y, fit, f, rows)
    # Marginal signed errors and local corrections for unequal spread.
    r = y - fit
    # Short-memory residuals give more information than fully overlapping
    # random-walk increments. Use their roughness to temper the discount.
    mae = np.mean(abs(r), axis=1)
    rough = np.mean(abs(np.diff(r, axis=1)), axis=1)/(mae+1e-12)
    eff = np.maximum(eff, len(y[0])*np.minimum(1, .5*rough**2))
    q = deciles(r)
    bias = q[:, 4:5] * (eff/(eff+6))[:, None]
    q = q - q[:, 4:5]
    mix = (12 / (eff+12))[:, None]
    q = (1-mix)*q + mix*Z*(np.sqrt(np.pi/2)*mae[:,None])
    adj = (q+bias)[rows]
    groups = min(5, y.shape[1]//48)
    if groups < 2:
        return f[..., None] + adj
    size = y.shape[1]//groups
    idx = fit.argsort(axis=1)[:, :size*groups]
    def group(x):
        return np.take_along_axis(x, idx, axis=1).reshape(len(y), groups, size)
    centers = group(fit).mean(axis=2)
    local = deciles(group(r))
    j = np.sum(centers[rows] < f[...,None], axis=-1).clip(1,groups-1)
    a = centers[rows, j-1]
    t = ((f-a) / np.maximum(centers[rows, j]-a, 1e-12)).clip(0,1)
    lo = local[rows, j-1]
    loc = lo + t[...,None]*(local[rows, j]-lo)
    strength = (eff/(eff+32*groups))[rows, None]
    delta = adj + strength*(loc-adj)
    # Shrink the recent scale toward the global scale on the log scale.
    recent = np.mean(abs(r[:, -y.shape[1]//4:]), axis=1)
    scale = np.sqrt((recent + mae + 1e-12)/(2*mae + 1e-12))
    center = delta[...,4:5]
    return f[...,None] + center + (delta-center)*scale[rows,None]


def forecast(x, ok, H, gap, ps, sparse):
    n = len(x)
    make = features(x, ok, ps)
    start = max(2, max(ps, default=1)-1, n//8)
    horizons = gap + np.arange(1, H+1)
    last = min(H+gap, max(1, n//5))
    knots = [1]
    while knots[-1] < last:
        knots.append(min(last, knots[-1]*3))
    k = np.array(knots)[:, None]
    # Stratify over time, jitter distance within each band.
    rng = np.random.default_rng(0)
    size = min(320, n-start-1)
    h = rng.integers((k+1)//2, (3*k)//2+1, (len(k),size))
    pos = (np.arange(size) + rng.random(h.shape))/size
    i = start + (pos*(n-start-h)).astype(int)
    eff = np.minimum(size, ok.sum()/k[:,0])
    if not ok.all():
        obs = np.flatnonzero(ok)
        obs = obs[obs >= start]
        if len(obs) < 4:
            return np.broadcast_to(deciles(x[ok])[:,None], (9,H))
        for u in range(len(k)):
            good = np.flatnonzero(ok[i[u]] & ok[i[u]+h[u]])
            if len(good) >= size//2:
                take = good[np.arange(size)*len(good)//size]
                i[u], h[u] = i[u,take], h[u,take]
                eff[u] = min(eff[u],len(good))
            else:
                j = obs[1+(pos[u]*(len(obs)-1)).astype(int)]
                i[u] = obs[np.maximum(0, obs.searchsorted(j-h[u], 'right')-1)]
                h[u] = j-i[u]
                eff[u] = min(eff[u], len(obs)-1)
    y = x[i+h]
    a = make(i, h)
    w = stack(a-y[:,None], .04 + 2/eff, sparse)
    fit = np.einsum('ij,ijk->ik', w, a)
    # Blend neighboring horizon models linearly in sqrt(distance).
    hi = np.searchsorted(knots, horizons).clip(1, len(k)-1)
    rows = np.array([np.maximum(0,hi-1), hi])
    f = (w @ make(np.full(H,n-1), horizons))[rows, np.arange(H)]
    q = distribution(y, fit, f, rows, eff, sparse)
    if len(k) == 1:
        return q[0].T
    left, right = np.sqrt(k[:,0][rows])
    alpha = ((np.sqrt(horizons)-left)/(right-left)).clip(0,1)
    out = (q[0] + alpha[:,None]*(q[1]-q[0])).T
    if not sparse and last < H+gap:
        # Beyond the last observable band, extrapolate the width only
        # when historical errors actually grew with lead time.
        width = np.mean(abs(y-fit), axis=1) + 1e-12
        growth = np.log(width[-1]/width[0])/np.log(last)
        factor = np.clip(horizons/last, 1, n/last)**np.clip(growth, 0, .5)
        out = out[4] + (out-out[4])*factor
    return out


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)[-8192:]
    loc = np.flatnonzero(np.isfinite(y))
    if not len(loc):
        return np.zeros((9, H))
    v = y[loc]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    gap = len(y)-1-loc[-1]
    loc = loc-loc[0]
    ok = np.zeros(loc[-1]+1, bool)
    ok[loc] = True
    with np.errstate(all='ignore'):
        nonneg = v.min() >= 0
        sparse = nonneg and np.mean(v == 0) >= .25
        if nonneg:
            pos = v[v > 0]
            j = len(pos)//2
            scale = np.partition(pos, j)[j]
            v = np.log1p(np.minimum(v/scale, 1e100))
        else:
            j = len(v)-1-int(len(v) >= 10)
            scale = np.partition(abs(v), j)[j] or np.max(abs(v))
            v = (v/scale).clip(-8,8)
        if len(v) >= 10:
            b = max(1, len(v)//100)
            a, c = np.partition(v, [b, len(v)-1-b])[[b, -1-b]]
            if c > a:
                v = v.clip(a-3*(c-a), c+3*(c-a))
            elif not sparse:
                v = np.full_like(v, np.median(v[-3:]))
        mu = v.min()
        span = v.max()-mu
        if span > 0:
            x = (v-mu)/span
            if not ok.all():
                x = np.interp(np.arange(len(ok)), loc, x)
            if len(v) < 10:
                ans = np.quantile(x[ok], U)[:, None]
                if not sparse:
                    ans = .5*(ans + x[-1])
                ans = np.broadcast_to(ans, (9, H))
            else:
                ps = periods(m, freq, x)
                ans = forecast(x, ok, H, gap, ps, sparse)
            ans = np.clip(ans, -.5, 1.5)*span + mu
        else:
            ans = np.full((9, H), mu)
        if nonneg:
            ans = np.expm1(ans.clip(0, v.max()+1))
        return np.maximum.accumulate(np.nan_to_num(ans*scale), axis=0)
