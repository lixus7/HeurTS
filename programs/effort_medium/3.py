import numpy as np


def periods(x, m, freq):
    n = len(x)
    unit = freq.upper()
    k = int(''.join(c for c in unit if c.isdigit()) or 1)
    unit = unit.lstrip('0123456789')
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24}.get(unit, 0)
    lags = [m]
    if day:
        lags.extend([round(day/k), round(7*day/k)])
    elif unit == 'D':
        lags.extend([7, 365])
    elif unit.startswith('W'):
        lags.append(52)
    elif unit.startswith('M'):
        lags.append(12)
    elif unit.startswith('Q'):
        lags.append(4)
    lags = list(dict.fromkeys(p for p in lags if 2 <= p <= n//2))
    if n >= 48:
        # Look for repetition after removing a slow background.
        w = min(n//4, max([32] + lags))
        s = np.r_[0., np.cumsum(np.pad(x, (w, w), mode='edge'))]
        z = x - (s[2*w+1:] - s[:-2*w-1])/(2*w+1)
        size = 1 << (2*n-1).bit_length()
        a = np.fft.irfft(abs(np.fft.rfft(z, size))**2)[:n//3+1]
        peaks = np.flatnonzero((a[2:-1] > a[1:-2]) &
                               (a[2:-1] >= a[3:])) + 2
        if peaks.size:
            p = peaks[a[peaks].argmax()]
            if a[p] > .3*a[0] and p not in lags:
                lags.append(int(p))
        if len(lags) > 3:
            lags = lags[:1] + sorted(lags[1:], key=lambda p:
                np.mean(abs(x[p:] - x[:-p])))[:2]
    return lags[:3]


def predict(y, H, m, freq):
    y = np.asarray(y, float)
    valid = np.flatnonzero(np.isfinite(y))
    if not len(valid):
        return np.zeros((9, H))
    v = y[valid]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    positive, negative = v.min() >= 0, v.max() <= 0
    discrete = np.all(v == np.rint(v))
    # Scale before differencing. Winsorize isolated extremes.
    scale = np.max(abs(v))
    with np.errstate(under='ignore'):
        v = v / scale
    center = np.median(v)
    dev = abs(v-center)
    rank = int(.9*(len(v)-1))
    radius = 4*np.partition(dev, rank)[rank]
    if radius > 0:
        v = np.clip(v, center-radius, center+radius)
        peak = np.max(abs(v))
        if 0 < peak < .25:
            scale *= peak
            v /= peak
    offset = valid[0]
    n = valid[-1] - offset + 1
    gap = len(y)-valid[-1]-1
    x = np.interp(np.arange(n), valid-offset, v) if n != len(v) else v
    observed = np.isfinite(y[offset:offset+n])
    probs = np.arange(1, 10)/10
    sparse = np.mean(v == 0)

    ps = periods(x, int(m), freq)
    span = max([1] + ps)
    future = np.arange(1, H+1) + gap
    last = min(future[-1], max(1, n//4))
    knots = [1]
    while knots[-1]*3 < last:
        knots.append(3*knots[-1])
    if last > knots[-1]:
        if len(knots) > 1 and last < 1.5*knots[-1]:
            knots.pop()
        knots.append(last)

    # Quasi-uniform origins and horizons within each distance band.
    rows = min(160, 3*n)
    i = np.arange(rows) + .5
    u = (i*.61803398875) % 1
    hs, ts = [], []
    for d in knots:
        h = np.maximum(1, np.rint(d*(.5 + u))).astype(int)
        h = np.minimum(h, n-1)
        start = max(min(n//2, span), n//4, n-max(256, 8*last, 6*span))
        t = np.floor((i/rows)*np.maximum(1, n-h-start)).astype(int)
        ts.append(np.minimum(start+t, n-h-1))
        hs.append(h)
    t = np.concatenate(ts + [np.full(H, n-1)])
    h = np.concatenate(hs + [future])
    c = np.r_[0., x.cumsum()]

    def avg(w, end=t):
        a = np.maximum(0, end+1-w)
        return (c[end+1]-c[a])/(end+1-a)

    models, prior = [], []

    def add(f, weight):
        models.append(f)
        prior.append(weight)

    now = x[t]
    add(now, 2)
    add(avg(4), 1)
    add(avg(16), 1)
    add(avg(96), 1)
    add(avg(n), .6)
    add(np.median(x[np.maximum(0, t[:, None]-np.arange(7))], axis=1), 1)
    if sparse > .25:
        zero_model = len(models)
        add(np.zeros_like(now), 2)

    def drift(w, a):
        b = avg(w, np.maximum(0, t-w))
        slope = (a-b)/w
        return slope*h/(1+h/(4*w)), slope*(w-1)/2

    for w in (4, 16, 64):
        if 2*w <= n:
            a = avg(w)
            advance, lag = drift(w, a)
            add(a+lag+advance, .6)
            add(now+advance, .6)

    for p in ps:
        j = t - (-h % p)
        z = x[np.maximum(0, j)]
        base = avg(p)
        z = np.where(j >= 0, z, base)
        # Mean of up to eight previous observations at the target phase.
        phase = np.zeros(n+p)
        phase[p:] = x
        a = phase[p:p+n//p*p].reshape(-1, p)
        np.cumsum(a, axis=0, out=a)
        tail = n % p
        if tail:
            phase[-tail:] += phase[-p-tail:-p]
        count = np.clip(j//p+1, 1, 8)
        sm = (phase[j+p]-phase[np.maximum(0, j-8*p+p)])/count
        sm = np.where(j >= 0, sm, base)
        wide = avg(8*p)
        shift = base-wide
        add(z, 1.5)
        add(sm, 2)
        add(sm+shift, 1)
        if positive:
            add(sm*np.clip(base/np.maximum(wide, 1e-100), .25, 4), .8)
        advance, lag = drift(p, base)
        # The last matching phase is t-j steps behind the origin.
        add(z+advance*(h+t-j)/h, .8)
        add(sm+shift+lag+advance, .8)
        w = max(1, min(16, p//6))
        adjust = avg(w)-avg(w, np.maximum(0, t-p))
        add(z+adjust/(1+h/p), 1)
        # Retain a fraction of the most recent deviation from the cycle.
        add(sm+shift+(now-(phase[t]-phase[np.maximum(0, t-8*p)]) /
                      np.clip(t//p, 1, 8)-shift)*np.exp(-h/w), .7)

    f = np.array(models)
    lo, hi = x.min(), x.max()
    width = hi-lo
    lower = max(0 if positive else -np.inf, lo-width)
    upper = min(0 if negative else np.inf, hi+width)
    np.clip(f, lower, upper, out=f)
    prior = np.array(prior)
    prior /= prior.sum()
    size = len(knots)
    pred = f[:, :-H].reshape(len(f), size, rows)
    target = (t[:-H]+h[:-H]).reshape(size, rows)
    if not observed.all():
        # Replace missing targets with valid samples in the same band.
        for b, row in enumerate(target):
            good = np.flatnonzero(observed[row])
            if 0 < len(good) < rows:
                cols = np.resize(good, rows)
                row[:] = row[cols]
                pred[:, b] = pred[:, b][:, cols]
    actual = x[target]
    errors = abs(pred-actual)
    floor = max(width*1e-12, 1e-100)
    # Limit the leverage of isolated shocks using persistence and local mean.
    k = int(.8*rows)
    cap = 4*np.partition(errors[[0, 2]], k, axis=2)[:, :, k].max(axis=0)+floor
    loss = np.minimum(errors, cap[:, None]).mean(axis=2)
    effective = np.minimum(rows, (np.ptp(target, axis=1)+1)/np.array(knots))
    temp = .06 + .35/np.sqrt(effective)
    best = loss.min(axis=0)
    w = prior[:, None]*np.exp(-(loss-best)/(temp*(best+.1*loss.mean(axis=0)+floor)))
    w /= w.sum(axis=0)
    fit = np.einsum('mb,mbr->br', w, pred)
    residual = actual-fit

    # Interpolate on log horizon, holding the last model mix beyond validation.
    pos = np.interp(np.log(future), np.log(knots), np.arange(size))
    left = pos.astype(int)
    right = np.minimum(left+1, size-1)
    frac = pos-left

    def blend(a):
        return a[..., left]*(1-frac)+a[..., right]*frac

    point = (blend(w)*f[:, -H:]).sum(axis=0)
    shrink = np.maximum(.2, 8/(8+effective))

    def correction(e):
        q = np.quantile(e, probs, axis=1)
        return blend(q-q[4]*shrink)

    delta = correction(residual)
    if positive and sparse < .25:
        ref = np.median(abs(fit), axis=1)+floor

        def factor(value, level):
            return np.sqrt(np.clip((abs(value)+level)/(2*level), .25, 4))

        r = correction(residual/factor(fit, ref[:, None]))
        delta = .5*(delta+r*factor(point, blend(ref)))
    growth = np.minimum(2, np.maximum(1, future/last)**.25)
    out = point + delta[4] + (delta-delta[4])*growth
    if sparse > .25:
        # Preserve predictable bursts, pool uninformative forecasts with history.
        baseline = loss[zero_model]
        skill = (baseline-best)/(baseline+floor)
        a = min(1, (sparse-.25)/.5)*(1-blend(skill))
        out = (1-a)*out + a*np.quantile(v[-max(96, 4*span):], probs)[:, None]
    with np.errstate(over='ignore', under='ignore'):
        out = np.clip(out, lower, upper)*scale
    if discrete:
        out = np.rint(out)
    return np.maximum.accumulate(np.nan_to_num(out), axis=0)
