import numpy as np

_Q = np.arange(1, 10) / 10


def _periods(x, m, freq):
    n = len(x)
    s = str(freq).upper().split('-')[0]
    unit = s.lstrip('0123456789')
    step = int(s[:len(s)-len(unit)] or 1) or 1
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24, 'D': 1}.get(unit)
    cand = {int(m)}
    if day:
        cand.update(round(t*day/step) for t in (1, 7, 365.25))
    elif unit:
        cand.add(round({'B': 5, 'W': 52, 'M': 12, 'Q': 4}.get(unit[0], 1)/step))

    # Search for an unlisted cycle after removing low frequencies.
    if n >= 64:
        z = x - x.mean()
        size = 1 << (2*n-1).bit_length()
        power = abs(np.fft.rfft(z, size))**2
        power *= np.minimum(np.arange(len(power))*32/size, 1)**2
        ac = np.fft.irfft(power)
        peaks = np.flatnonzero((ac[2:n//3] > ac[1:n//3-1]) &
                               (ac[2:n//3] >= ac[3:n//3+1])) + 2
        if peaks.size:
            p = peaks[ac[peaks].argmax()]
            if ac[p] > .2*ac[0]:
                cand.add(int(p))

    def dist(k):
        return np.mean(abs(x[k:] - x[:-k]))

    scores = []
    for p in sorted(cand):
        if 2 <= p <= n//2:
            r = max(1, p//4)
            ref = (dist(p-r) + dist(p+r))/2
            score = max(0., 1 - dist(p)/max(ref, 1e-14))
            scores.append((p, score))
    # Prefer the shorter cycle when repeating it explains the longer one.
    scores.sort(key=lambda a: -a[1])
    chosen = []
    for p, score in scores:
        if score < .08 and p != m:
            continue
        if any(p % k == 0 and score <= v+.08 for k, v in chosen):
            continue
        chosen.append((p, score))
    return chosen[:2]


def _fit(x, valid, H, gap, m, freq):
    n = len(x)
    periods = _periods(x, m, freq)
    p, strength = periods[0] if periods else (1, 0.)
    cs = np.r_[0., x.cumsum()]
    cycles = []
    for k, score in periods:
        a = np.pad(x, (0, -n % k)).reshape(-1, k).cumsum(0).ravel()
        a[6*k:] -= a[:-6*k]
        a /= np.minimum(np.arange(len(a))//k+1, 6)
        cycles.append((k, a))

    def mean(t, w):
        start = np.maximum(0, t-w)
        return (cs[t]-cs[start])/np.maximum(1, t-start)

    d = abs(np.diff(x))
    spread = np.mean(abs(x-x.mean()))
    persist = np.clip(1 - d.mean()/max(1.4*spread, 1e-14), 0., 1.)
    # Causal scale proxy, tempered to avoid reacting too much to single jumps.
    vol = np.r_[0., 0., d.cumsum()]
    times = np.arange(n+1)
    start = np.maximum(0, times-max(32, p))
    scale = np.sqrt(np.clip((vol[times]-vol[start]) /
                    (np.maximum(1, times-start)*max(d.mean(), 1e-14)), .25, 4))

    future = np.arange(gap+1, gap+H+1)
    horizon = min(future[-1], max(1, n//6))
    anchors = [1]
    while anchors[-1] < horizon:
        anchors.append(min(5*anchors[-1], horizon))
    obs = np.flatnonzero(valid)
    out = np.zeros((9, H))
    for i, h in enumerate(anchors):
        # Stratify historical forecast origins across dates and lead times.
        left = anchors[i-1] if i else 1
        right = anchors[i+1] if i+1 < len(anchors) else future[-1]
        use = (future >= left) & (future <= right)
        leads = future[use]
        if not leads.size:
            continue
        w = min(n//3, max(16, 2*p, 4*h))
        if strength and w >= p:
            w -= w % p
        L = min(max(p, 8, 2*h), n//5, w)
        burn = max(w, max((k for k, a in cycles), default=0), 2)
        dates = obs[obs >= burn+h-1]
        if len(dates) < 3:
            return np.repeat(np.quantile(x[valid], _Q)[:, None], H, axis=1)
        count = min(512, len(dates))
        row = np.arange(count)
        target = dates[((row + row*.414213562 % 1)*(len(dates)/count)).astype(int)]
        delay = np.maximum(1, (h*(.5 + (row*.618033989 % 1))+.5).astype(int))
        origin = np.maximum(burn, target+1-delay)
        t = np.concatenate((origin, np.full(len(leads), n)))
        j = np.concatenate((target, n-1+leads))
        base = mean(t, w)
        last = x[t-1]
        features = [last-base, mean(t, 4)-base, mean(t, 16)-base,
                    mean(t, 64)-base, mean(t, 256)-base, mean(t, 1024)-base,
                    last-x[t-2], (mean(t, L)-mean(t-L, L))*min(h/L, 1.5)]
        keep = persist**np.sqrt(h)
        prior = [keep, (1-keep)*persist/2, 0., 0., 0., 0., 0., 0.]
        for k, a in cycles:
            idx = t-1-(t-1-j) % k
            avg = a[idx]
            center = mean(t, k*np.minimum(6, t//k))
            features.extend([avg-center, x[idx]-avg, np.where(t > k, last-a[t-1-k], 0.)])
            prior.extend([strength if k == p else 0., 0., 0.])
        if cycles:
            prior[0] *= 1-strength
            prior[1] *= 1-strength
            prior[10] = keep*strength
        X = np.asarray(features).T
        A = X[:count]
        b = x[target]-base[:count]
        coef = np.array(prior)
        err = b-A@coef
        # Shrink more when successive forecasts share most of their errors.
        penalty = 6 + 2*h*count/len(dates)
        diag = penalty*(np.mean(A*A, axis=0) + np.mean(err*err) + 1e-24)
        rhs = diag*coef
        weights = np.ones(count)
        for iteration in range(2):
            mat = A.T*weights
            gram = mat@A
            gram.flat[::len(coef)+1] += diag
            coef = np.linalg.solve(gram, mat@b+rhs)
            err = b-A@coef
            if iteration == 0:
                weights = 1/(abs(err)+.15*np.mean(abs(err))+1e-14)
                weights /= weights.mean()

        fitted = base + X@coef
        residual = err/scale[origin]
        q = np.sort(residual)[np.rint(_Q*(count-1)).astype(int), None]
        pred = fitted[count:]
        # Local residual distributions allow a point mass at zero and skew.
        if count >= 128 and np.mean(abs(fitted[:count]-fitted[:count].mean())) > .1*spread:
            order = fitted[:count].argsort()
            width = count//2
            groups = np.array([order[u:u+width] for u in (0, width//2, count-width)])
            local = np.sort(residual[groups])[:, np.rint(_Q*(width-1)).astype(int)].T
            ranks = np.searchsorted(fitted[order], pred)/count
            mix = np.clip(1-4*abs(ranks[None, :]-np.array([[.25], [.5], [.75]])), 0, 1)
            mix[0, ranks < .25] = 1
            mix[2, ranks > .75] = 1
            q = .25*q + .75*(local@mix)
        q = pred + q*scale[n]
        weight = np.ones(len(leads))
        if i:
            weight = np.minimum(weight, np.log(leads/left)/np.log(h/left))
        if i+1 < len(anchors):
            weight = np.minimum(weight, np.log(right/leads)/np.log(right/h))
        out[:, use] += q*weight
    # Beyond the last estimable lead, extend only a consistent drift.
    if future[-1] > horizon:
        blocks = x[-3*(n//3):].reshape(3, -1).mean(axis=1)
        a, b = np.diff(blocks)
        drift = np.sign(a)*min(abs(a), abs(b)) if a*b > 0 else 0.
        directness = abs(x[-1]-x[0])/max(d.sum(), 1e-14)
        extra = np.maximum(future-horizon, 0)/horizon
        out += (out-out[4]) * persist * np.minimum(.5, (1+extra)**.25-1)
        out += (1-np.exp(-extra))*horizon*directness*drift/(n//3)
    return out


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)
    good = np.flatnonzero(np.isfinite(y))
    if not good.size:
        return np.zeros((9, H))
    gap = len(y)-1-good[-1]
    raw = y[good]
    if raw.min() == raw.max():
        return np.full((9, H), raw[0])
    with np.errstate(all='ignore'):
        # Select a scale before dividing, so a single huge spike cannot
        # underflow the rest of the observations to zero.
        trim = max(1, len(raw)//100) if len(raw) >= 6 else 0
        ordered = np.partition(raw, (trim, len(raw)-1-trim))
        low, high = ordered[trim], ordered[-1-trim]
        if low == high:
            return np.full((9, H), np.median(raw[-5:]))
        norm = max(abs(low), abs(high))
        z = raw/norm
        lo, hi = low/norm, high/norm
        span = hi-lo
        z = np.clip(z, lo-2*span, hi+2*span)
        mid = np.median(z)
        pos = z.min() >= 0
        # Compress the upper tail for multiplicative fluctuations.
        offset = max(mid, hi/20, np.finfo(float).tiny)
        logged = pos and hi > 2*mid
        if logged:
            z = np.log1p(z/offset)
        center = np.log1p(mid/offset) if logged else mid
        unit = np.max(abs(z-center))
        z = (z-center)/unit
        idx = good-good[0]
        x = np.interp(np.arange(idx[-1]+1), idx, z)
        if len(z) < 6:
            result = np.repeat(np.quantile(z, _Q)[:, None], H, axis=1)
        else:
            valid = np.isfinite(y[good[0]:good[-1]+1])
            result = _fit(x, valid, H, gap, m, freq)
        result = np.clip(result, z.min()-1, z.max()+1)*unit+center
        if logged:
            result = np.expm1(result)*offset
        if pos:
            result = np.maximum(0, result)
        if raw.max() <= 0:
            result = np.minimum(0, result)
        result = np.nan_to_num(result*norm, nan=raw[-1])
        if np.all(raw == np.rint(raw)) and np.max(abs(raw)) < 2**53:
            result = np.rint(result)
        return np.maximum.accumulate(result, axis=0)
