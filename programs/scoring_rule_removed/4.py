import numpy as np


def _periods(x, m):
    # Remove linear drift for period detection only.
    n = len(x)
    time = np.arange(n) - (n-1)*.5
    x = x - time*((time @ x)/(time @ time))
    # Mean squared lag distances by FFT, corrected for unequal overlap.
    p = np.arange(2, n // 2 + 1)
    z = np.fft.rfft(x, 1 << (2*n - 1).bit_length())
    ac = np.fft.irfft(z.real**2 + z.imag**2)
    ss = np.cumsum(x*x)
    end = n//2
    d = ss[-2:-end-2:-1] + ss[-1] - ss[:end] - 2*ac[1:end+1]
    d = np.maximum(d, 0.) / np.arange(n-1, n-end-1, -1)
    base = np.cumsum(d[:-1]) / (p-1)
    gain = (base-d[1:]) / (base+1e-12)
    # Prefer a short fundamental. Longer multiples must add information.
    score = gain - p/n - max(.06, 3/np.sqrt(n))
    score[p == m] += .32
    peaks = d[1:] <= d[:-1]
    peaks[:-1] &= d[1:-1] <= d[2:]
    score[~peaks & (p != m)] = -1
    periods = []
    for _ in range(2):
        i = score.argmax()
        if score[i] <= 0:
            break
        a = p[i]
        periods.append(a)
        score[abs(p-a) <= max(1, a//10)] = -1
        multiples = p % a == 0
        score[multiples] -= max(0, gain[i]) * .85
    return periods


def _features(x, periods, t, h):
    # Row t sees only x[:t]. All levels are relative to the last value.
    n = len(x)
    cs = np.empty(n+1)
    cs[0] = 0
    x.cumsum(out=cs[1:])
    lengths = np.arange(1, n+1)

    def avg(w):
        level = cs[1:].copy()
        level[w:] -= cs[1:-w]
        level[w:] /= w
        level[:w] /= lengths[:w]
        return level

    cols = [np.diff(x, prepend=x[0])]
    prev = x
    w = 4
    while w <= n:
        level = avg(w)
        cols.append(prev - level)
        prev = level
        w *= 4
    at = t-1
    extra = []
    for p in periods:
        # Phase mean over the last 16 cycles, centered over one cycle.
        s = np.zeros(((n+p-1)//p, p))
        s.ravel()[:n] = x
        s.cumsum(axis=0, out=s)
        s[16:] -= s[:-16].copy()
        s /= np.minimum(lengths[:len(s)], 16)[:, None]
        profile = s.ravel()[:n]
        sm = np.cumsum(profile)
        sm[p:] -= sm[:-p].copy()
        sm /= p
        level = avg(p)
        cols.extend([level - x, profile - sm])
        i = t - p + (h-1) % p
        extra.extend([profile[i] - sm[at], x[i] - level[at]])
    return np.stack([col[at] for col in cols] + extra, axis=1)


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _fit(f, delta, step, block):
    # Fit all horizons together, separating drift from lag effects.
    num, n, k = f.shape
    denom = _dot(step, step)
    u = np.einsum('ij,ijk->ik', step, f) / denom[:, None]
    v = _dot(step, delta) / denom
    f -= step[:, :, None] * u[:, None, :]
    delta -= step*v[:, None]
    ft = f.transpose(0,2,1)
    g = ft @ f
    i = np.arange(k)
    g[:, i, i] += .005 * (g[:, i, i] + _dot(delta, delta)[:, None] + 1e-18)
    b = np.linalg.solve(g, ft @ delta[..., None])
    r = delta - (f @ b)[..., 0]
    # Block sums estimate how much overlapping forecasts reduce sample size.
    r2 = _dot(r, r) + 1e-18
    totals = np.empty(num)
    for j in range(num):
        s = np.add.reduceat(r[j], np.arange(0, n, block[j]))
        totals[j] = s @ s
    eff = n / np.maximum(1., totals/r2)
    # Robust refit with more weight on recent observations.
    ar = abs(r)
    w = np.minimum(1., (3*ar.mean(axis=1, keepdims=True) + 1e-12) / (ar + 1e-12))
    w *= np.linspace(.5, 1.5, n)
    fw = ft * w[:, None, :]
    g = fw @ f
    noise = _dot(w*r, r) + 1e-18
    g[:, i, i] += ((3*noise[:, None] + .5*g[:, i, i]) / eff[:, None]
                    + 1e-12 * g.trace(axis1=1, axis2=2)[:, None])
    b = np.linalg.solve(g, fw @ delta[..., None])
    err = delta - (f @ b)[..., 0]
    drift = v + _dot(w*step, err) / _dot(w*step, step)
    trust = eff / (eff + 8)
    drift *= trust + (1-trust) * drift**2 / (drift**2 + 4*noise/n)
    err += (v-drift)[:, None]*step
    b = b[:, :, 0]
    return b, drift - _dot(u, b), eff, err


def _quantiles(r, fitted, future, rows, eff):
    # Empirical error quantiles conditional on fitted level, partially pooled.
    num, n = r.shape
    q = np.arange(1, 10) * .1
    pos = np.clip(n*q - .5, 0, n-1)
    i = pos.astype(int)
    s = np.sort(r, axis=1)
    offsets = s[:, i] + (pos-i) * (s[:, np.minimum(i+1,n-1)] - s[:, i])
    offsets -= (r.mean(axis=1) * (16 / (eff+16)))[:, None]
    groups = min(8, n//40)
    if groups < 2:
        return offsets[rows]
    width = n // groups
    order = fitted.argsort(axis=1)
    if width*groups != n:
        order = order[:, np.linspace(0, n-1, width*groups).round().astype(int)]
    ix = order.reshape(num, groups, width)
    index = np.arange(num)[:, None, None], ix
    means = fitted[index].mean(axis=2)
    local = np.sort(r[index], axis=2)[:, :, (q*(width-1)).round().astype(int)]
    j = np.sum(means[rows] < future[:, None], axis=1).clip(1, groups-1)
    lower = means[rows, j-1]
    w = ((future-lower)/np.maximum(means[rows, j]-lower, 1e-12)).clip(0,1)
    part = (1-w[:, None])*local[rows, j-1] + w[:, None]*local[rows, j]
    sd = means.std(axis=1)
    mix = eff/(eff + 24*groups) * sd/(sd + .25*r.std(axis=1) + 1e-12)
    return (1-mix[rows,None])*offsets[rows] + mix[rows,None]*part


def _forecast(x, ok, H, m, gap):
    n = len(x)
    periods = _periods(x, m)
    start = max(3, n//8, *periods)
    limit = min(H+gap, n//6)
    knots = [1]
    while knots[-1] < limit:
        nxt = int(2.5*knots[-1])
        knots.append(limit if nxt*1.25 >= limit else nxt)
    k = np.array(knots)
    # Stratify by observed target dates. Vary leads to avoid phase locking.
    margin = k//4
    first = start + k + margin - 1
    avail = len(ok) - np.searchsorted(ok, first)
    count = min(384, avail[-1])
    if count < 4:
        return np.quantile(x[ok], np.arange(1,10)*.1)[:, None] + np.zeros(H)
    # Golden-ratio rotation breaks up systematic sampling every p points.
    a = np.arange(count)
    pos = (a + (a * .61803398875) % 1.) / count
    target = ok[-1-(avail[:,None]*pos[::-1]).astype(int)]
    shift = ((target * .41421356237 % 1.) * (2*margin[:,None]+1)).astype(int)
    lead = (k-margin)[:,None] + shift
    t = target - lead + 1
    h = np.arange(gap+1, gap+H+1)
    all_t = np.concatenate([t.ravel(), np.full(H, n)])
    all_h = np.concatenate([lead.ravel(), h])
    features = _features(x, periods, all_t, all_h)
    f = features[:-H].reshape(len(k), count, -1)
    block = np.maximum(1, np.rint(k*count/(n-first)).astype(int))
    b, slope, eff, r = _fit(f, x[target]-x[t-1], lead/k[:,None], block)

    # Linear interpolation across horizons, holding target phase fixed.
    hi = np.searchsorted(k, h).clip(0, len(k)-1)
    lo = np.maximum(0, hi-1)
    weight = np.minimum(1., (h-k[lo])/np.maximum(1, k[hi]-k[lo]))
    rows = np.concatenate([lo, hi])
    scale = h
    if H+gap > limit:
        scale = np.minimum(h, limit*np.minimum(4., np.sqrt(h/limit)))
    future = x[-1] + np.einsum('ij,kij->ki', features[-H:], b[rows].reshape(2,H,-1))
    future += (slope/k)[rows].reshape(2,H) * scale
    future = future.ravel()
    errors = _quantiles(r, x[target]-r, future, rows, eff)
    # Correct in-sample shrinkage and adapt partly to recent volatility.
    spread = abs(r).mean(axis=1) + 1e-12
    recent = abs(r[:, -max(1,count//4):]).mean(axis=1)
    change = ((recent/spread-1)*.5).clip(-.25, .25)
    factor = 1 + np.minimum(.25, b.shape[1]/(eff+b.shape[1]))
    inflation = (factor * (1 + change*eff/(eff+64)))[rows]
    if H+gap > limit and len(k) > 1:
        idx = max(0, len(k)-4)
        power = np.log(spread[-1]/spread[idx])/np.log(limit/k[idx])
        growth = np.maximum(1., h/limit)**np.clip(power, 0, .5)
        inflation.reshape(2,H)[:] *= np.minimum(4., growth)
    out = future[:,None] + errors + (errors-errors[:,4:5])*(inflation[:,None]-1)
    return (1-weight)*out[:H].T + weight*out[H:].T


def predict(y, H, m, freq):
    H = int(H)
    y = np.asarray(y, dtype=float)
    ok = np.flatnonzero(np.isfinite(y))
    if H <= 0 or not len(ok):
        return np.zeros((9, max(0, H)))
    complete = len(ok) == len(y)
    obs = y if complete else y[ok]
    low, high = obs.min(), obs.max()
    if low == high:
        return np.full((9, H), obs[0])
    gap = len(y)-1-ok[-1]
    ok -= ok[0]
    n = ok[-1]+1
    # Scale before subtraction, including for subnormals and extreme spikes.
    cut = max(int(len(obs) >= 5), len(obs)//64)
    lo, hi = np.partition(obs, (cut, len(obs)-1-cut))[[cut, len(obs)-1-cut]]
    if lo == hi:
        return np.full((9, H), lo)
    size = max(abs(lo), abs(hi))
    with np.errstate(over='ignore', under='ignore'):
        center = (hi/size + lo/size)*.5
        mag = hi/size - lo/size
        x = ((obs/size - center)/mag).clip(-2.5, 2.5)
        if not complete:
            x = np.interp(np.arange(n), ok, x)
        if len(obs) < 12:
            values = x[ok]
            raw = np.quantile(values, np.arange(1, 10)*.1)[:, None]
            level = raw[4,0]
            variation = np.mean(abs(values-level))
            memory = max(0., 1 - np.mean(abs(np.diff(values)))/(variation+1e-12))
            weight = memory + (1-memory)/(1+np.arange(1, H+1)+gap)
            ans = raw + (x[-1]-level)*weight
        else:
            ans = _forecast(x, ok, H, int(m), gap)
        ans = (center + mag*ans.clip(-2.5, 2.5))*size
        # Repeated endpoints suggest censoring. Otherwise preserve the sign.
        if cut and lo == low:
            np.maximum(ans, low, out=ans)
        elif low >= 0:
            np.maximum(ans, 0, out=ans)
        if cut and hi == high:
            np.minimum(ans, high, out=ans)
        elif high <= 0:
            np.minimum(ans, 0, out=ans)
        if not np.isfinite(ans).all():
            np.nan_to_num(ans, copy=False)
        return np.maximum.accumulate(ans, axis=0)
