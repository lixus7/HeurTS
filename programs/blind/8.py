import numpy as np

_Q = np.arange(1, 10) / 10


def _periods(x, m, freq, H):
    n = len(x)
    f = str(freq).upper()
    digits = f[:len(f) - len(f.lstrip("0123456789"))]
    unit = f[len(digits):].split('-')[0]
    step = int(digits or 1) or 1
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24}.get(unit, 0)
    cal = {'D': (7, 365), 'B': (5, 260), 'W': (52,), 'M': (12,),
           'MS': (12,), 'Q': (4,)}.get(unit, (day, 7*day))
    ps = []
    for p in [int(m)] + [round(c/step) for c in cal]:
        if 2 <= p <= 2*n//3 and p not in ps:
            ps.append(p)
    # Look for a repeated pattern after removing a slow moving baseline.
    if n >= 32 and len(ps) < 3:
        k = min(n//4, max(8, H))
        i = np.arange(n)
        a, b = np.maximum(0, i-k), np.minimum(n, i+k+1)
        cs = np.cumsum(np.r_[0., x])
        d = x - (cs[b]-cs[a])/(b-a)
        size = 1 << (2*n-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(d, size))**2)
        p = np.arange(2, n//3)
        p = p[(ac[p] > ac[p-1]) & (ac[p] >= ac[p+1])]
        if p.size:
            score = ac[p] / (1-p/n)
            score -= .5*np.maximum(0, ac[p//2])
            j = score.argmax()
            if score[j] > .4*ac[0] and p[j] not in ps:
                ps.append(int(p[j]))
    return ps


def _design(n, H, observed):
    # Log-spaced leads, with the same stratified origins for all bands.
    end = min(H, max(1, n//3))
    bands = [1]
    while bands[-1] < end:
        bands.append(min(end, 3*bands[-1]))
    if len(bands) > 2 and bands[-1] < 1.5*bands[-2]:
        bands.pop(-2)
    start = max(n//3, n-max(128, 8*H))
    ends = np.flatnonzero(observed[start-1:-1])+start
    i = np.arange(min(len(ends), 160))
    # Two irrational rotations avoid synchronizing the grid with a season.
    index = ((i+(.41421356237*i % 1))*len(ends)/max(1, len(i))).astype(int)
    base = np.r_[ends[index], n]
    c = np.array(bands)[:, None]
    lo, hi = (c+1)//2, np.minimum((3*c)//2, min(H, n//2))
    h = lo+((i*.61803398875 % 1)*(hi-lo+1)).astype(int)
    t = base[:-1]+h-1
    valid = (t < n) & observed[np.minimum(n-1, t)]
    use = valid.any(axis=1)
    return base, h[use], valid[use], c[use]


def _models(x, o, ix, h, ps, H, positive):
    n = len(x)
    cs = np.cumsum(np.r_[0., x])

    def avg(t, w):
        w = np.minimum(t, w)
        return (cs[t]-cs[t-w])/np.maximum(1, w)

    last = x[o-1]
    origin = o[ix]
    carry = last[ix]
    L = 2*H
    level = avg(o, L)
    fast = avg(o, 4)
    # Sample a local median without constructing long sliding windows.
    def median(w):
        r = np.minimum(o, w)
        half = min(15, w//2)
        idx = ((r-1)[:, None]*np.arange(2*half+1)+half)//max(1, 2*half)
        vals = x[o[:, None]-1-idx]
        vals.partition(half, axis=1)
        return vals[:, half]

    med = median(L)
    near = median(min(15, H))
    cols = [last, fast, near, med, level]
    prior = [2, 1, 1, 2, 1]
    b = np.maximum(1, np.minimum(o//2, H))
    recent = avg(o, b)
    slope = np.where(o >= 2, (recent-avg(o-b, b))/b, 0.)
    cols = [col[ix] for col in cols]
    B = b[ix]
    # Carry recent momentum only until the lag of the fast mean wears off.
    cols += [carry - (last-fast)[ix]*np.expm1(-h/1.5),
             carry - slope[ix]*B*np.expm1(-h/B),
             recent[ix] + slope[ix]*((B-1)/2+np.minimum(h, 2*B))]
    prior += [.7, 1, .7]

    # Direct linear prediction via regularized autocovariances of the prefix.
    k = min(24, n//12)
    if k >= 2:
        z = x[:n//3]
        size = 1 << (2*len(z)-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(z-z.mean(), size))**2)
        j = np.arange(k)
        R = ac[abs(j[:, None]-j)]
        R.flat[::k+1] += .003*ac[0]+1e-30
        # One solve for all horizons. Covariances vanish beyond the prefix.
        steps = np.arange(min(h.max(), len(z))+1)
        cov = ac[np.minimum(steps+j[:, None], len(z))]
        A = (np.linalg.solve(R, np.eye(k)) @ cov).T
        past = x[np.maximum(0, o[:, None]-1-j)] - level[:, None]
        cols.append(level[ix] + np.einsum('ij,ij->i', past[ix], A[np.minimum(h, len(z))]))
        prior.append(1.5)

    for p in ps:
        cycles = np.minimum(o//p, 8)
        reps = cycles[ix]
        offset = -h % p
        pos = origin-1-offset
        j = np.arange(8)[:, None]
        vals = x[np.maximum(0, pos-p*j)]
        ok = origin >= p
        cols.append(np.where(ok, vals[0], carry))
        prior.append(1)
        if n < 2*p:
            continue
        mask = j < reps
        pattern = np.sum(vals*mask, axis=0)/np.maximum(1, reps)
        one = avg(o, p)
        shift = one-avg(o, p*cycles)
        adjusted = pattern + shift[ix]
        # Extrapolate the change between blocks of complete cycles.
        w = np.maximum(1, np.minimum(o//(2*p), 3))*p
        trend = (avg(o, w)-avg(np.maximum(o-w, 0), w))/w
        trend = np.where(o >= 2*p, trend, slope)
        drift = trend[ix]*((reps-1)*p/2 + np.minimum(h+offset, 2*w[ix]))
        prev = x[np.maximum(0, o-1-p*j)]
        anchor = np.sum(prev*(j < cycles), axis=0)/np.maximum(1, cycles)
        correction = (last-anchor-shift)[ix]*np.exp(-h/min(24, max(2, p/6)))
        for col in (pattern, adjusted+correction, pattern+drift):
            cols.append(np.where(ok, col, carry))
        prior += [1.5, 1, .7]
        if positive:
            # Keep phases near zero during a proportional change of level.
            ratio = shift / (np.maximum(one-shift, 0)+.25*level+1e-30)
            scaled = pattern * (1+np.clip(ratio, -1, 1)[ix])
            cols.append(np.where(ok, scaled, carry))
            prior.append(1)
        if n >= 3*p:
            # Lower median is a conservative candidate for intermittent demand.
            ordered = np.where(mask.T, vals.T, 2.)
            ordered.sort(axis=1)
            mid = ordered[np.arange(len(h)), (reps-1)//2]
            cols.append(np.where(ok, mid, carry))
            prior.append(1)
    return np.array(cols), np.array(prior)


def _fit(e, prior, effective):
    # Soft model selection followed by mirror descent on absolute loss.
    loss = abs(e).sum(axis=2)
    best = loss.min(axis=1, keepdims=True) + 1e-30
    strength = np.minimum(12, 3+np.sqrt(effective))
    w = prior*(best/(loss+1e-30))**strength
    w /= w.sum(axis=1, keepdims=True)
    for _ in range(5):
        signs = np.sign(np.einsum('bm,bmi->bi', w, e))
        g = np.einsum('bmi,bi->bm', e, signs)/best
        w *= np.exp(np.clip(-.6*g, -5, 5))
        w /= w.sum(axis=1, keepdims=True)
    return w


def _forecast(x, observed, H, gap, m, freq, positive):
    n = len(x)
    ps = _periods(x, m, freq, H)
    base, hs, valid, c = _design(n, H, observed)
    if not len(c):
        return np.full((9, H), x[-1])
    future = np.arange(1, H+1)+gap
    ix = np.r_[np.tile(np.arange(len(base)-1), len(c)), np.full(H, len(base)-1)]
    F, prior = _models(x, base, ix, np.r_[hs.ravel(), future], ps, H, positive)
    truth = x[np.minimum(n-1, base[:-1]+hs-1)]
    E = truth[:, None, :]-F[:, :-H].reshape(len(F), *hs.shape).transpose(1, 0, 2)
    E *= valid[:, None, :]
    count = valid.sum(axis=1, keepdims=True)
    effective = np.minimum(count, n/c)
    w = _fit(E, prior, effective)
    resid = np.einsum('bm,bmi->bi', w, E)
    point = w @ F[:, -H:]

    # Learn how absolute errors vary with local volatility and level.
    d = np.cumsum(np.r_[0., abs(np.diff(x))])
    start = np.maximum(0, base-1-max(24, H))
    vol = (d[base-1]-d[start])/np.maximum(1, base-1-start)
    vol += .25*d[-1]/n + 1e-30
    proxies = [(vol[:-1], vol[-1])]
    if positive:
        floor = .05*x.mean()+1e-30
        proxies.append((np.maximum(0, truth-resid)+floor, np.maximum(0, point)+floor))
    scale = 1.
    fs = 1.
    for a, b in proxies:
        r = abs(resid)/scale
        v = np.log(a)
        mean = (v*valid).sum(1, keepdims=True)/count
        v = (v-mean)*valid
        var = (v*v).sum(1, keepdims=True)/count
        coef = (v*r).sum(1, keepdims=True)/(r.sum(1, keepdims=True)*(var+.1)+1e-30)
        coef = np.clip(coef*effective/(effective+8), 0, 1)
        scale = scale*np.exp(coef*v)
        fs = fs*np.exp(coef*(np.log(b)-mean))

    errors = np.sort(np.where(valid, resid/scale, np.inf), axis=1)
    pos = np.clip(_Q*count-.5, 0, count-1)
    low = pos.astype(int)
    row = np.arange(len(c))[:, None]
    q = errors[row, low] + (errors[row, np.ceil(pos).astype(int)]-errors[row, low])*(pos-low)
    center = q[:, 4:5]
    # Pool thin bands between constant and random-walk scale (h**.25).
    spread = q-center
    root = c**.25
    pooled = (spread/root*count).sum(0)/count.sum()
    spread = (count*spread+8*root*pooled)/(count+8)
    spread *= 1+.35/np.sqrt(effective)
    q = spread + center*effective/(effective+6)
    out = point[:, None, :] + q[:, :, None]*fs[:, None, :]

    t = np.interp(np.sqrt(future), np.sqrt(c[:, 0]), np.arange(len(c)))
    i = t.astype(int)
    j = np.minimum(i+1, len(c)-1)
    a = np.arange(H)
    result = out[i, :, a].T*(1-(t-i)) + out[j, :, a].T*(t-i)
    if future[-1] > c[-1, 0] and len(c) >= 2:
        widths = spread[:, -1]-spread[:, 0]
        power = np.log((widths[-1]+1e-30)/(widths[0]+1e-30))/np.log(c[-1, 0]/c[0, 0])
        growth = np.minimum(2, np.maximum(1, future/c[-1, 0])**np.clip(power, 0, .5))
        result += (result-result[4])*(growth-1)
    return result


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return nine ordered quantiles, one column per future observation."""
    finite = np.flatnonzero(np.isfinite(y))
    if not finite.size:
        return np.zeros((9, H))
    a, b = finite[0], finite[-1]+1
    raw = y[finite]
    if len(raw) < 3 or raw.min() == raw.max():
        return np.full((9, H), raw[-1])
    positive = raw.min() >= 0
    counts = positive and np.all(raw == np.rint(raw))
    # Bound isolated extremes but keep steps supported by adjacent values.
    if len(raw) >= 4:
        k = max(1, len(raw)//100)
        lo, hi = np.partition(raw, [k, -k-1])[[k, -k-1]]
        if hi == lo and k > 1:
            lo, hi = np.partition(raw, [1, -2])[[1, -2]]
        margin = 3*(hi-lo)
        lo = min(lo-margin, np.maximum(raw[:-1], raw[1:]).min())
        hi = max(hi+margin, np.minimum(raw[:-1], raw[1:]).max())
        raw = np.clip(raw, lo, hi)
        if lo == hi:
            return np.full((9, H), lo)
    unit = np.max(abs(raw))
    x = np.interp(np.arange(a, b), finite, raw/unit)
    out = _forecast(x, np.isfinite(y[a:b]), H, len(y)-b, m, freq, positive)
    out = np.clip(out, 0 if positive else -3, 3)*unit
    if counts:
        out = np.rint(out)
    return np.maximum.accumulate(np.nan_to_num(out, nan=raw[-1]), axis=0)
