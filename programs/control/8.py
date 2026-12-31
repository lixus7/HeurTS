import numpy as np
from scipy.signal import lfilter


def _mean(x, k):
    # Trailing mean, expanding until k samples are available.
    c = np.cumsum(x)
    c[k:] -= c[:-k]
    return c / np.minimum(np.arange(1, len(x)+1), k)


def _high(x, p):
    a = _mean(x, p)[p-1:]
    return x - np.pad(a, (p//2, (p-1)//2), mode='edge')


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    days = {'S': 1/86400, 'T': 1/1440, 'MIN': 1/1440, 'H': 1/24,
            'D': 1, 'B': 7/5, 'W': 7, 'M': 365.25/12, 'MS': 365.25/12,
            'Q': 365.25/4, 'A': 365.25, 'Y': 365.25}
    d = days.get(unit, 0)*step
    ps = {int(m)}
    if d:
        for length in (1/24, 1, 7, 365.25):
            ps.add(round(length/d))
    ps = sorted(p for p in ps if 2 <= p <= .6*n)
    # One extra candidate from a peak of the detrended autocorrelation.
    if n >= 16:
        z = _high(x, n//4)
        size = 1 << (2*n-1).bit_length()
        r = np.fft.irfft(abs(np.fft.rfft(z, size))**2)[:n//4+1]
        peaks = np.flatnonzero((r[1:-1] >= r[2:]) & (r[1:-1] > r[:-2]))
        if peaks.size:
            p = int(1 + peaks[np.argmax(r[peaks+1])])
            if p > 1 and p not in ps and r[p] > .25*r[0]:
                ps.append(p)
    return ps


def _season(x, m, freq):
    n = len(x)
    time = np.arange(n)
    ps = _periods(x, m, freq)
    states = []
    for _ in range(2):
        best = 0.
        pick = None
        for p in ps:
            z = _high(x, p)
            u, v = z[p:], z[:-p]
            energy = u@u + v@v
            if energy < 1e-24*n:
                continue
            near = 2*(u@v)/energy
            # Average cross product between distinct cycles at the same phase.
            k = n//p
            blocks = z[-k*p:].reshape(k, p)
            s = blocks.sum(0)
            far = ((s@s)/(blocks.ravel()@blocks.ravel()+1e-30)-1)/max(k-1, 1)
            corr = near if k < 3 else (near+far)/2
            noise = min(.5, 1/np.sqrt(n-p))
            gain = corr-noise*(.5 if p == m else 1)
            score = gain * (min(1., (n/p-1)/2))**.5
            if score > best:
                pick, best = (p, corr), score
        if pick is None:
            break
        p, r = pick
        ps.remove(p)
        # Use up to eight observations of this phase, all available at origin.
        b = np.pad(x, (0, -n % p)).reshape(-1, p).cumsum(0)
        b[8:] -= b[:-8]
        template = b.ravel()[:n] / np.minimum(time//p+1, 8)
        level = _mean(template, p)
        level[:p-1] = level[p-1]
        avg = _mean(x, p)
        cycles = min(n/p, 8)
        w = r / (r + (1-r)/cycles)
        w *= min(1., n/p-1)
        states.append((p, w, template, level, x, avg))
        x = x-w*(template-level)
    return x, states


def _levels(a, first, period):
    n = a.size
    one = np.ones(n)
    levels = [a]
    for k in (4, 16, 64):
        den = [1., 1/k-1]
        levels.append(lfilter([1.], den, a)/lfilter([1.], den, one))
    levels.append(_mean(a, n))
    levels = np.array(levels)
    e = levels[:, first:-1]-a[first+1:]
    mse = np.mean(e*e, axis=1)+1e-24
    weights = (mse.min()/mse)**4
    base = (weights/weights.sum())@levels
    # Least-squares slope over a recent window, including the origin.
    window = min(n//2, max(12, int(2*np.sqrt(n)), 2*period))
    t = np.arange(n)
    k = np.minimum(t+1, window)
    slope = 12*(_mean(a*t, window)-(t-(k-1)/2)*_mean(a, window))
    slope /= np.maximum(k*k-1, 1)
    return base, np.diff(levels, axis=0), slope, window, mse.min()


def _design(a, states, levels, i, h, floor):
    base, diff, slope, window, _ = levels
    drift = slope[i]*h/(1+2*h/window)
    pred = base[i]+.5*drift
    contrasts = diff[:, i]
    features = list(contrasts)
    # A direct path to the historical mean, without having to estimate
    # a separate large coefficient for every intermediate time scale.
    features.extend([contrasts.sum(0), a[i]-a[i-1], drift])
    for p, w, template, level, x, avg in states:
        j = i-(-h % p)
        seasonal = template[j]-level[i]
        pred += w*seasonal
        features.extend([seasonal, template[i]-level[i], x[j]-avg[i]-seasonal])
        if floor is not None:
            change = (avg[i]-level[i])/(abs(level[i]-floor)+1e-12)
            features.append(seasonal*np.clip(change, -1, 1))
        if p >= 12:
            # Circular smoothing, using exactly the profile known at i.
            s = max(1, round(p/48))
            left = j-s
            right = j+s
            left += (left <= i-p)*p
            right -= (right > i)*p
            features.append((template[left]+template[right])/2-template[j])
    return pred, .5*np.asarray(features)


def _samples(first, n, total):
    # Roughly uniform in log lead time. Each group covers a band of leads.
    end = min(total, max(1, (n-first)//3))
    bands = np.unique(np.rint(np.geomspace(1, end, 1+int(np.ceil(np.log(end))))).astype(int))
    rows = []
    for b in bands:
        span = n-first-b
        u = np.arange(min(span, 512))+.5
        t = n-1-(u+(span-u.size)*(u/u.size)**2).astype(int)
        h = np.maximum(1, np.rint(b*(.5+(u*.61803398875 % 1))).astype(int))
        h = np.minimum(h, t-first)
        rows.append((t-h, h))
    return rows


def _fit(X, y, mass, span, lead, noise):
    # Estimate the amount of independent information in overlapping errors.
    e2 = (mass*y)@y/mass.sum()
    shared = max(0., 1-noise/(e2+1e-24))
    neff = max(1., min(mass.sum(), span/(1+(lead-1)*shared**2)))
    ridge = e2/neff + 1e-12
    weights = mass
    for iteration in range(2):
        gram = (X*weights)@X.T
        rhs = X@(weights*y)
        gram.flat[::len(X)+1] += ridge*weights.sum()
        beta = np.linalg.solve(gram, rhs)
        e = y-beta@X
        if iteration == 0:
            scale = (mass@abs(e))/mass.sum()+1e-12
            weights = mass*(.2+.8*scale/np.maximum(scale, abs(e)))
    return beta, e, neff, shared


_Q = np.arange(1, 10)/10


def _quant(a):
    arr = np.sort(a, axis=-1)
    t = np.clip(_Q*arr.shape[-1]-.5, 0, arr.shape[-1]-1)
    j = t.astype(int)
    return arr[..., j]+(t-j)*(arr[..., np.minimum(j+1, arr.shape[-1]-1)]-arr[..., j])


def _calibrate(fitted, e, f, neff, atom, local):
    # Partial pooling of forecast errors across predicted levels.
    q = _quant(e)[:, None]
    groups = min(8, int(min(len(e), neff)//64))
    prob = None
    if groups >= 2:
        per = len(e)//groups
        order = np.argsort(fitted)[-groups*per:].reshape(groups, per)
        bins = fitted[order].mean(axis=1)
        hi = np.searchsorted(bins, f).clip(1, groups-1)
        lo = hi-1
        t = ((f-bins[lo])/(bins[hi]-bins[lo]+1e-12)).clip(0, 1)
        cond = _quant(e[order])
        mix = per/(per+32)
        q = (1-mix)*q + mix*((1-t)*cond[lo].T+t*cond[hi].T)
        if atom is not None:
            p = (abs(fitted[order]+e[order]-atom)<1e-12).mean(1)
            prob = (1-t)*p[lo]+t*p[hi]
    elif atom is not None:
        prob = np.mean(abs(fitted+e-atom)<1e-12)
    center = q[4]
    spread = q-center
    # Weakly shrink estimated bias for short records, allow for parameter error.
    median = f+center*neff/(neff+4)
    width = np.sqrt(1+min(.5, 7/neff))*local
    forecasts = median+spread*width
    if prob is not None:
        # Never erase a well-resolved peak on the strength of unconditional
        # zero frequency alone.
        near_zero = forecasts <= atom+np.mean(abs(e))
        forecasts = np.where((_Q[:, None] <= prob) & near_zero, atom, forecasts)
    return forecasts


def _forecast(x, seen, steps, m, freq, atom, floor):
    n = x.size
    a, states = _season(x, m, freq)
    period = max([1]+[s[0] for s in states])
    first = max(1, period-1, n//6)
    levels = _levels(a, first, period)
    noise = levels[-1]
    rows = _samples(first, n, steps[-1])
    origins = np.concatenate([i for i, h in rows]+[np.full_like(steps, n-1)])
    leads = np.concatenate([h for i, h in rows]+[steps])
    base, X = _design(a, states, levels, origins, leads, floor)
    out = []
    knots = []
    pos = 0
    future = slice(-len(steps), None)
    change = abs(a[1:]-levels[0][:-1])
    window = int(np.sqrt(n))
    ratio = (change[-window:].mean()+1e-12)/(change.mean()+1e-12)
    for i, h in rows:
        sl = slice(pos, pos+len(h))
        pos += len(h)
        lead = h.mean()
        knots.append(lead)
        t = i+h
        mass = np.where(seen[t], 1., .1)
        beta, e, neff, shared = _fit(X[:, sl], x[t]-base[sl], mass,
                                     n-first-lead, lead, noise)
        f = base[future]+beta@X[:, future]
        valid = seen[t]
        if valid.sum() < 2:
            valid = slice(None)
        recent = np.clip(ratio, .5, 2.)**(.5*window/(window+lead))
        if atom is not None:
            recent = 1.
        out.append(_calibrate((x[t]-e)[valid], e[valid], f, neff, atom, recent))
    # Blend neighbouring lead bands in log time.
    at = np.interp(np.log(steps), np.log(knots), np.arange(len(knots)))
    lo = at.astype(int)
    hi = np.minimum(lo+1, len(knots)-1)
    j = np.arange(len(steps))
    q = np.array(out).transpose(0, 2, 1)
    ans = (q[lo, j]+(at-lo)[:, None]*(q[hi, j]-q[lo, j])).T
    if steps[-1] > knots[-1]:
        growth = np.minimum(4., np.maximum(1., steps/knots[-1]))**(.5*shared)
        ans = ans[4]+(ans-ans[4])*growth
    return ans


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float).ravel()
    ids = np.flatnonzero(np.isfinite(y))
    if not len(ids) or H < 1:
        return np.zeros((9, H))
    v = y[ids]
    low, high = v.min(), v.max()
    if low == high or len(v)<3:
        return np.full((9, H), v[-1])
    steps = np.arange(1, H+1)+(y.size-1-ids[-1])
    ids = ids-ids[0]
    n = ids[-1]+1
    seen = np.zeros(n, bool)
    seen[ids] = True
    with np.errstate(all='ignore'):
        # Limit the leverage of isolated orders-of-magnitude spikes before
        # taking differences or forming any product.
        k = len(v)-1-max(1, len(v)//50)
        bulk = np.partition(abs(v), k)[k]
        mag = max(abs(low), abs(high))
        if bulk:
            mag = min(mag, 16*bulk)
        z = np.clip(v, -mag, mag)/mag
        offset = np.median(z)
        unit = max(offset-z.min(), z.max()-offset)
        if not unit:
            return np.full((9, H), v[-1])
        z = (z-offset)/unit
        x = np.interp(np.arange(n), ids, z) if n != len(v) else z
        zero = -offset/unit
        atom = zero if low == 0 and np.mean(v == 0) >= .1 else None
        q = _forecast(x, seen, steps, m, freq, atom, zero if low >= 0 else None)
        q = np.clip(q, x.min()-1, x.max()+1)
        ans = (offset+unit*q)*mag
        ans = np.nan_to_num(ans, nan=v[-1])
        if low >= 0:
            ans = np.maximum(0., ans)
        if high <= 0:
            ans = np.minimum(0., ans)
        if atom is not None and np.all(v == np.rint(v)):
            ans = np.rint(ans)
        return np.maximum.accumulate(ans, axis=0)
