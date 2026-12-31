import numpy as np


def periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1)
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24, 'D': 1}.get(unit, 0)
    options = [m]
    if day:
        options.extend([day/step, 7*day/step, 365*day/step])
    else:
        options.append({'W': 52, 'M': 12, 'MS': 12, 'Q': 4}.get(unit, 0)/step)
    ps = []
    for a in options:
        p = int(round(a))
        if 2 <= p <= n//2 and p not in ps:
            ps.append(p)

    # Look for sharp minima of the mean squared lag difference.
    if n >= 64:
        z = x - x.mean()
        k = 1 << (2*n-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(z, k))**2, k)
        s = np.r_[0., np.cumsum(z*z)]
        i = np.arange(n//3+1)
        d = (s[n-i]+s[n]-s[i]-2*ac[i])/(n-i)
        j = np.where((d[2:-1] <= d[1:-2]) & (d[2:-1] < d[3:]))[0]+2
        if len(j):
            background = np.cumsum(d)[j]/j
            ratio = d[j]/np.maximum(background, 1e-30)
            for a in np.argsort(ratio)[:8]:
                if ratio[a] >= .65:
                    break
                p = j[a]
                if p not in ps and not any(p % q == 0 and d[p] >= .8*d[q]
                                             for q in ps if q < p):
                    ps.append(p)
                    break
    return ps[:4]


def autoreg(x, o, h, H, end):
    # Ridge on increments. Compose the state transition by repeated squaring.
    r = 8
    dx = np.diff(x)
    a = np.lib.stride_tricks.sliding_window_view(dx[:end-1], r+1).copy()
    g = a.T @ a
    c = np.linalg.solve(g[:-1, :-1]+np.eye(r)*(.02*g.trace()/r+1e-30),
                        g[:-1, -1])
    t = np.eye(r+1, k=1)
    t[-2, :-1] = t[-1, :-1] = c
    t[-2, -1] = 0
    t[-1, -1] = 1
    # Each row maps initial increments to a cumulative displacement.
    v = np.eye(r+1)[-1:]
    while len(v) <= min(H, 128):
        v = np.vstack((v, v @ t))
        t = t @ t
    return x[o-1]+(dx[o[:, None]-1-r+np.arange(r)] *
                    v[np.minimum(h, 128), :-1]).sum(axis=1)


def models(x, o, h, H, ps):
    n = len(x)
    s = np.r_[0., np.cumsum(x)]

    def avg(end, w):
        start = np.maximum(0, end-w)
        return (s[end]-s[start])/np.maximum(end-start, 1)

    last = x[o-1]
    w = max(3, min(H, n//6))
    slow = avg(o, 4*w)
    fast = avg(o, 4)
    out = [last, fast, avg(o, w), slow, avg(o, n)]
    if n >= 64:
        out.append(np.r_[autoreg(x, o[:-H], h[:-H], H, o.min()),
                         autoreg(x, o[-H:], h[-H:], H, n)])
    # Block slopes, damped at the time scale used to estimate them.
    for b in (max(2, w//4), w):
        b = np.minimum(b, o//2)
        a = avg(o, b)
        slope = (a-avg(o-b, b))/b
        center = a+slope*(b-1)/2
        out.append(center-slope*b*np.expm1(-h/b))
        if np.max(b) == w:
            out.append(center+slope*np.minimum(h, 2*b))
    out.append(last+(last-fast)*(1-np.exp(-h/2)))
    if np.mean(x == 0) > .2:
        out.append(np.zeros_like(last))
    seasonal = {}
    for p in sorted(ps):
        # Cumulative sums down columns of a cycles-by-phase table.
        buf = np.zeros(n+(-n % p))
        buf[:n] = x
        tab = buf.reshape(-1, p).cumsum(axis=0).ravel()
        idx = o-p+(h-1) % p

        def cycle(count):
            k = np.minimum(count, idx//p+1)
            prior = idx-k*p
            return (tab[idx]-np.where(prior >= 0, tab[prior], 0))/k

        one = x[idx]
        few = cycle(3)
        many = cycle(12)
        out.extend([one, few, many])
        level = avg(o, p)
        base = avg(o, (o//p).clip(1, 12)*p)
        adjusted = many+level-base
        out.append(adjusted)
        if np.min(x) >= 0:
            out.append(many*np.clip(level/np.maximum(base, 1e-30), .5, 2))
        # Current deviation from the previous cycle, sustained or fading.
        z = np.maximum(0, o-p)
        u = max(1, p//6)
        delta = avg(o, u)-avg(z, u)
        out.extend([np.where(z > 0, one+delta, slow),
                    np.where(z > 0, one+delta*np.exp(-h/u), slow)])
        # Extrapolate change between complete cycles, with damping.
        change = level-avg(z, p)
        lead = (h+p-1)//p
        out.append(np.where(o >= 2*p, one+change*(2-0.5**(lead-1)), adjusted))
        seasonal[p] = adjusted
        if p % 7 == 0 and p//7 in seasonal:
            daily = seasonal[p//7]
            out.append((daily+adjusted)/2)
            out.append(many+avg(o, p//7)-base)
    return np.array(out)


def forecast(x, observed, H, m, freq):
    n = len(x)
    # Sample horizons densely near the origin, and stagger validation origins.
    L = min(H, max(1, n//3))
    steps = np.unique(np.rint(np.linspace(1, np.sqrt(L), 28)**2).astype(int))
    ps = periods(x, m, freq)
    start = max(2, n//3, n-max(6*L, 256), *ps)
    count = min(24, n-start-L+1)
    u = np.linspace(0, 1, count)
    origins = n-steps[:, None]-np.rint((n-start-steps[:, None])*
                                       (.7*u+.3*u*u)).astype(int)
    target = origins+steps[:, None]-1
    keep = observed[target]
    o = np.r_[origins[keep], np.full(H, n)]
    h = np.r_[np.broadcast_to(steps[:, None], target.shape)[keep], np.arange(1, H+1)]
    truth = x[target[keep]]
    q = np.arange(1, 10)/10
    if len(truth) < 3:
        return np.repeat(np.quantile(x[observed], q)[:, None], H, axis=1)
    a = models(x, o, h, H, ps)
    span = x.max()-x.min()
    np.clip(a, x.min()-span, x.max()+span, out=a)
    loss = abs(a[:, :-H]-truth)
    # Cap the leverage of isolated shocks across all competitors.
    k = int(.9*len(truth))
    cap = 4*np.partition(loss[0], k)[k]
    if cap > 0:
        np.minimum(loss, cap, out=loss)
    anchors = np.unique(np.rint(np.geomspace(1, L, 10)).astype(int))
    logh = np.log(np.minimum(h, L))
    grid = np.log(anchors)
    dist = logh[None, :-H]-grid[:, None]
    kernel = np.exp(-.5*(dist/.65)**2)
    kernel /= np.maximum(kernel.sum(axis=1, keepdims=True), 1e-30)
    score = .7*(loss @ kernel.T)+.3*loss.mean(axis=1, keepdims=True)
    power = 5+5*min(1, n/(8*L))
    weights = ((score.min(axis=0)+1e-30)/(score+1e-30))**power
    weights /= weights.sum(axis=0)
    # Blend at the anchors first, then interpolate per forecast.
    curves = weights.T @ a
    t = np.interp(logh, grid, np.arange(len(grid)))
    i = t.astype(int)
    j = np.arange(len(t))
    pred = curves[i, j]*(1-(t-i))+curves[np.minimum(i+1, len(grid)-1), j]*(t-i)
    err = truth-pred[:-H]

    # Error quantiles near each lead. Pool neighbouring leads on log scale.
    scale = np.ones_like(pred)
    if x.min() >= 0:
        floor = x.mean()*.25
        scale = np.sqrt(np.maximum(pred, 0)+floor)
        scale = np.maximum(scale, 1e-30)
    err /= scale[:-H]
    bands = []
    for d in dist:
        use = abs(d) <= .8
        if use.sum() < 24:
            use = np.ones_like(use)
        e = np.sort(err[use])
        bands.append(e[(q*len(e)).astype(int)])
    bands = np.array(bands).T
    # A long backtest error can be shared by many overlapping origins.
    # Shrink the location correction towards zero in that case.
    bands -= bands[4]*np.minimum(.8, 2*anchors/n)
    correction = np.array([np.interp(logh[-H:], grid, row) for row in bands])
    return pred[-H:]+scale[-H:]*correction


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    raw = np.asarray(y, dtype=float)[-8192:]
    idx = np.flatnonzero(np.isfinite(raw))
    if not len(idx):
        return np.zeros((9, H))
    vals = raw[idx]
    lo, hi = vals.min(), vals.max()
    if lo == hi:
        return np.full((9, H), lo)
    fallback = vals[-1]
    # Find the bulk scale before normalizing, even for extreme dynamic ranges.
    if len(vals) >= 16:
        k = max(1, len(vals)//100)
        mid = np.partition(vals, [k, len(vals)-1-k])
        low, high = mid[k], mid[-1-k]
        width = high-low
        if width > 0:
            np.clip(vals, low-3*width, high+3*width, out=vals)
        elif np.count_nonzero(vals != low) == 1:
            return np.full((9, H), low)
    norm = np.max(abs(vals))
    vals /= norm
    gap = min(len(raw)-1-idx[-1], 900)
    idx = idx-idx[0]
    if idx[-1]+1 == len(vals):
        x = vals
        observed = np.ones(len(x), bool)
    else:
        x = np.interp(np.arange(idx[-1]+1), idx, vals)
        observed = np.zeros(len(x), bool)
        observed[idx] = True
    if len(vals) < 5:
        result = np.repeat(np.quantile(vals, np.arange(1, 10)/10)[:, None], H, axis=1)
    else:
        result = forecast(x, observed, H+gap, m, freq)[:, gap:]
    if lo >= 0:
        result = np.maximum(result, 0)
    if hi <= 0:
        result = np.minimum(result, 0)
    result = np.nan_to_num(result*norm, nan=fallback)
    return np.maximum.accumulate(result, axis=0)
