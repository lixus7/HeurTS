"""Rolling-origin combination for nine marginal quantiles. Only NumPy is required."""
import numpy as np

LEVELS = np.arange(1, 10) / 10
NORMAL = np.array([-1.282, -.842, -.524, -.253, 0, .253, .524, .842, 1.282])
EPS = 1e-12
AGES = (np.arange(30)/30)**1.3
LEADS = np.linspace(0, 1, 32)**1.4


def _periods(m, freq, n):
    step = int(''.join(c for c in freq if c.isdigit()) or 1)
    candidates = {m}
    if freq.endswith(('S', 'T', 'MIN', 'H')):
        day = 86400 if freq.endswith('S') else 24 if freq.endswith('H') else 1440
        d = round(day / step)
        candidates.update((d, 7*d))
    elif freq.endswith(('D', 'B')):
        candidates.update((7, 365))
    elif freq.endswith(('W', 'M', 'Q')):
        candidates.add({'W': 52, 'M': 12, 'Q': 4}[freq[-1]])
    return sorted(s for s in candidates if 1 < s <= n//2)


def _smooth(x, H, m):
    """Short low-frequency histories: shrink the seasonal profile and drift."""
    n = len(x)
    h = np.arange(1, H+1)
    t = np.arange(n)
    seasonal = 0.
    if 1 < m <= n//2:
        k = min(n//m, 8)
        blocks = x[-m*k:].reshape(k, m)
        drift = (blocks[-1].mean() - blocks[0].mean()) / ((k-1)*m)
        blocks = blocks - blocks.mean(axis=1, keepdims=True) - drift*(np.arange(m)-(m-1)/2)
        shape = blocks.mean(0)
        noise = np.var(blocks-shape) / (k-1)
        shape *= max(0., 1 - noise/(np.var(shape) + EPS))
        x = x - shape[(t-n) % m]
        seasonal = shape[(h-1) % m]

    w = min(n, max(12, 3*H))
    slope = .325*((x[-1]-x[-w])/(w-1) + (x[-1]-x[0])/(n-1))
    alpha = np.array([.12, .35, .65, .9, 1.])
    d = x - slope*t
    kernels = alpha[:, None] * (1-alpha[:, None])**t[:100]
    fits = np.array([np.convolve(d-d[0], ker)[:n] for ker in kernels]) + d[0]
    errors = d[1:] - fits[:, :-1]
    mae = np.mean(abs(errors), axis=1) + EPS
    weights = (mae.min()/mae)**10
    weights /= weights.sum()
    center = weights @ fits[:, -1] + slope*(n-1+np.minimum(h, n)) + seasonal
    e = abs(weights @ errors)
    dev = .5*(e.mean()+e[-w:].mean())
    width = 1.25*dev*np.sqrt(1 + (weights @ alpha)**2*(np.minimum(h, n)-1))
    return center + NORMAL[:, None]*width


def _origins(n, H, periods, p):
    # Sample past cutoffs and lead times separately. Near leads get a finer grid.
    start = max(n//4, periods[-1] if periods else min(n//2, 3),
                n-max(10*H, 8*p, 300))
    ages = np.rint(AGES*(n-start)).astype(int)
    if p > 1 and n-start >= 8*p:
        ages[1::3] = np.minimum(ages[1::3]//p+1, (n-start)//p)*p
    origins = n - np.unique(ages)[::-1]
    grid = LEADS if H >= len(LEADS) else np.linspace(0, 1, H)**1.4
    leads = np.unique(np.rint(grid*(H-1)).astype(int))
    i, j = np.nonzero(origins[:-1, None] + leads < n)
    # Last H columns are for the requested forecast, never used for fitting.
    row = np.concatenate((i, np.full(H, len(origins)-1)))
    a = np.concatenate((leads[j], np.arange(H)))
    return origins, row, a


def _candidates(x, H, periods, p, origins, row, a):
    n = len(x)
    o = origins[row]
    c = np.concatenate(([0.], x.cumsum()))

    def mean(length):
        left = np.maximum(origins-length, 0)
        return ((c[origins]-c[left])/(origins-left))[row]

    last = x[o-1]
    short = mean(4)
    r = max(p, min(64, H), 8)
    base, long = mean(r), mean(5*r)
    cols = [last, short, base, long, mean(30*r)]
    size = min(65, 2*r+1)
    indices = origins[:, None] - np.arange(1, size+1)
    values = x[np.maximum(0, indices)]
    if origins[0] < size:
        # Early cutoffs may have a shorter or even-length median window.
        values[indices < 0] = np.inf
        values.sort(axis=1)
        k = np.arange(len(origins))
        length = np.minimum(origins, size)
        med = .5*(values[k, (length-1)//2] + values[k, length//2])
    else:
        values.partition(size//2, axis=1)
        med = values[:, size//2]
    cols.append(med[row])

    change = base - mean(2*r)
    cols.append(base + change*np.minimum(1 + (a+.5)*2/r, 3))
    length = max(3, min(2*r, 2*H, n//4))
    velocity = (mean(length)-mean(2*length))/length
    step = length * (1-np.exp(-(a+1)/length))
    cols.append(last + velocity*step)

    for s in periods:
        ix = o-s + a % s
        recent = x[ix]
        if n >= 4*s:
            second = x[np.where(ix >= s, ix-s, ix)]
            third = np.where(ix >= 2*s, x[np.maximum(0, ix-2*s)], .5*(recent+second))
            cols.append(np.clip(third, np.minimum(recent, second), np.maximum(recent, second)))

        # Cumulative sums along each seasonal phase, with an empty row prepended.
        blocks = np.zeros((1+(n+s-1)//s, s))
        blocks.ravel()[s:s+n] = x
        np.cumsum(blocks, axis=0, out=blocks)
        acc = blocks.ravel()
        count = ix//s + 1

        def pattern(k):
            used = np.minimum(count, k)
            return (acc[ix+s]-acc[ix+s-used*s])/used

        mid = pattern(4)
        adj = mid + mean(s) - mean(4*s)
        span = max(2, s//8)
        dc = np.zeros(n+1)
        np.cumsum(x[s:]-x[:-s], out=dc[s+1:])
        gap = ((dc[origins]-dc[origins-span])/span)[row]
        if n < 300:
            cols.append(adj + velocity*(step+(s-1)/2))
        old = pattern(24)
        cols.extend((recent, mid, adj, mid+gap*np.exp(-a/s), old))
        if s < 24:
            offset = last - x[np.where(o > s, o-s-1, o-1)]
            cols.append(mid+offset/(1+a/max(4, s/4)))
            continue

        # Smooth phase jitter, then correct the long profile for local departures.
        radius = max(1, s//48)
        left, right = np.maximum(0, ix-radius), np.minimum(o, ix+radius+1)
        cols.append((c[right]-c[left])/(right-left))
        index = np.arange(n-s)
        previous = acc[s:n] - acc[np.maximum(0, index-3*s)]
        residual = np.zeros(n)
        residual[s:] = x[s:] - previous/np.minimum(index//s+1, 4)
        np.cumsum(residual, out=dc[1:])

        def correction(k):
            return ((dc[origins]-dc[origins-k])/k)[row]

        cols.extend((old+correction(span), old+residual[o-1]/(1+a/span),
                     old+correction(max(2, span//4))*np.exp(-a/span)))
        if s > p and s % p == 0:
            cols.append(old+correction(p))
    return np.array(cols), abs(long)+abs(base)


def _combine(errors, absolute, weights, count):
    """Smooth absolute loss, with a diagonal penalty and sum of weights one."""
    mae = absolute @ weights
    reg = mae + .1*mae.mean() + EPS
    b = (reg.min()/reg)**3
    b /= b.sum()
    penalty = reg*(.2 + 4/count)
    ones = np.ones(len(b))
    for _ in range(2):
        residual = abs(b @ errors)
        influence = weights/(residual + .15*(weights @ residual) + EPS)
        gram = (errors*influence) @ errors.T
        gram.flat[::len(b)+1] += penalty + EPS*gram.trace()
        try:
            sol = np.linalg.solve(gram, ones)
        except np.linalg.LinAlgError:
            break
        total = sol.sum()
        if not (0 < total < np.inf):
            break
        b = sol/total
    return b


def _quantiles(fit, target, wt, H, n, count):
    # Estimate lead-specific, possibly asymmetric quantiles around the fit.
    errors = target - fit[:-H]
    order = errors.argsort()
    sorted_err = errors[order]

    def quant(w):
        v = w[order]
        cdf = (np.cumsum(v)-.5*v)/v.sum()
        q = np.interp(LEVELS, cdf, sorted_err)
        q -= (.65 if n < 300 else .1)*q[4]
        return (1+1/count)*q[:, None]

    if n <= 100:
        return fit[-H:] + quant(wt)
    # Overlapping groups keep the distribution continuous in the fitted level.
    center = wt @ fit[:-H]
    spread = wt @ abs(fit[:-H]-center) + EPS
    z = np.clip((fit-center)/(1.35*spread), -1, 1)
    low, high = np.maximum(-z, 0), np.maximum(z, 0)
    q1 = quant(wt*(.04+low[:-H]))
    q2 = quant(wt*(.04+high[:-H]))
    q0 = quant(wt*(1.04-abs(z[:-H])))
    return fit[-H:] + q0 + (q1-q0)*low[-H:] + (q2-q0)*high[-H:]


def _forecast(x, H, periods, positive):
    n = len(x)
    p = periods[0] if periods else 1
    origins, row, a = _origins(n, H, periods, p)
    o = origins[row[:-H]]
    target = x[o + a[:-H]]
    forecasts, mag = _candidates(x, H, periods, p, origins, row, a)
    errors = forecasts[:, :-H] - target
    if positive:
        mag = mag[:-H]
        errors /= mag + .2*mag.mean() + EPS
    absolute = abs(errors)
    prior = np.exp((o-n)/max(H*3, p*4, 100, n/8))
    knots = np.array([.02, .22, .8])*H
    preds = []
    for k in knots:
        wt = prior/(1 + ((a[:-H]+1-k)/(.5*k+1))**2)
        wt /= wt.sum()
        b = _combine(errors, absolute, wt, len(origins))
        preds.append(_quantiles(b @ forecasts, target, wt, H, n, len(origins)))
    mix = np.clip((np.arange(1, H+1)-knots[:-1, None])/np.diff(knots)[:, None], 0, 1)
    return preds[0] + (preds[1]-preds[0])*mix[0] + (preds[2]-preds[1])*mix[1]


def predict(y, H, m, freq):
    """Return a finite (9, H) array of ascending deciles."""
    y = np.asarray(y, dtype=float)
    good = np.isfinite(y)
    if not good.any():
        return np.zeros((9, H))
    if not good.all():
        y = y[good.argmax():]
        good = np.isfinite(y)
    v = y[good]
    lo, hi = v.min(), v.max()
    if hi == lo:
        return np.full((9, H), hi)
    scale = max(abs(lo), abs(hi))
    # Prevent a single huge spike from erasing all other values during scaling.
    if len(v) >= 3:
        second = np.partition(abs(v), -2)[-2]
        if second == 0 and len(v) >= 20:
            return np.zeros((9, H))
        if 0 < second < float(scale)/32:
            scale = second*32
    with np.errstate(under='ignore', over='ignore'):
        x = np.clip(v, -scale, scale) / scale
        if not good.all():
            x = np.interp(np.arange(len(y)), np.flatnonzero(good), x)
        freq, m = freq.upper(), int(m)
        periods = _periods(m, freq, len(x))
        for s in periods:
            if len(x) >= 3*s and np.array_equal(x[s:], x[:-s]):
                cycle = y[-s:] if good.all() else x[-s:]*scale
                return np.tile(cycle[np.arange(H) % s], (9, 1))
        z = np.sqrt(x) if lo >= 0 else x
        ans = _forecast(z, H, periods, lo >= 0)
        if lo >= 0:
            ans = np.maximum(0, ans)**2
        if freq.endswith(('A', 'Y', 'Q', 'M')) and len(x) < 1000:
            if lo >= 0 and m > 4:
                smooth = np.maximum(0, _smooth(z, H, m))**2
            else:
                smooth = _smooth(x, H, m)
            weight = .85 if m <= 4 else .1
            ans = (1-weight)*ans + weight*smooth
        if lo >= 0:
            ans = np.maximum(ans, 0)
        elif hi <= 0:
            ans = np.minimum(ans, 0)
        ans *= scale
        if lo >= 0 and hi < 1e6 and (v == np.rint(v)).all():
            ans = .3*ans + .7*np.rint(ans)
        ans = np.nan_to_num(ans, nan=v[-1])
    return np.maximum.accumulate(ans, axis=0)
