"""Direct multi-horizon combinations with empirical forecast errors."""
import numpy as np


_Q = np.arange(1, 10) / 10
_BUDGET = 384
_I = np.arange(_BUDGET)
# Two irrational rotations avoid locking onto a fixed calendar phase.
_DATE = _I + (_I*((np.sqrt(5)-1)/2) % 1)
_LEAD = _I*(np.sqrt(2)-1) % 1
_WINDOWS = np.arange(7)[:, None]*(_BUDGET//8) + np.arange(_BUDGET//4)


def _empirical(a):
    return np.interp(_Q*len(a)-.5, np.arange(len(a)), np.sort(a))


def _periods(x, m, freq):
    n = x.size
    if n < 6:
        return []
    unit = str(freq).upper().split('-')[0]
    k = unit.lstrip('0123456789')
    step = max(1, int(unit[:len(unit)-len(k)] or 1))
    day = {'S': 86400, 'T': 1440, 'MIN': 1440, 'H': 24, 'D': 1}.get(k)
    calendar = ([day, 7*day, 365*day] if day else
                {'B': [5, 260], 'W': [52], 'M': [12], 'MS': [12],
                 'ME': [12], 'Q': [4]}.get(k, []))
    known = {round(i/step) for i in calendar} | {m}

    # Squared differences at all lags, after removing a linear drift.
    t = np.arange(n) - (n-1)*.5
    z = x - x.mean()
    z -= t * ((t @ z) / (t @ t))
    limit = 4 * np.sqrt((z @ z) / n)
    if limit <= 1e-12:
        return []
    z = z.clip(-limit, limit)
    length = 1 << (2*n-1).bit_length()
    f = np.fft.rfft(z, length)
    ac = np.fft.irfft(f.real**2 + f.imag**2, length)
    p = np.arange(n//2 + 1)
    s = np.empty(n+1)
    s[0] = 0
    (z*z).cumsum(out=s[1:])
    half = len(p)
    v = (s[::-1][:half] + s[n] - s[:half] - 2*ac[:half]).clip(0) / (n-p)
    v[0] = 0
    ref = v.cumsum() / p.clip(1)
    gain = (ref - v) / np.maximum(ref, 1e-24)
    rank = gain - .5 - p/n
    rank[n//4+1:] = -1
    for j in known:
        if 2 <= j <= n//2:
            rank[j] = gain[j] + (.15 if j == m else -1/np.sqrt(n-j)) - .25*j/n
    rank[:2] = -1
    out = []
    for _ in range(2):
        j = int(rank.argmax())
        if rank[j] <= 0:
            break
        out.append(j)
        # A multiple should explain something beyond the shorter cycle.
        rank[::j] -= max(0., gain[j]) + .05
        rank[j] = -1
    return out


def _samples(n, start, span, lead):
    # Stratify by target date, vary the horizon within each band.
    lo = max(1, round(.5*lead))
    hi = 1 if lead == 1 else min(n-start, round(1.5*lead))
    first = max(start+lo-1, n-span)
    size = n-first
    count = min(size, _BUDGET)
    t = first + (_DATE[:count] * (size/count)).astype(int)
    if hi == lo:
        return t, np.full(count, lo)
    width = np.minimum(hi-lo+1, t-start-lo+2)
    if count*(hi-lo+1) <= _BUDGET:
        row, j = np.nonzero(np.arange(hi-lo+1) < width[:, None])
        return t[row], lo+j
    return t, lo + (_LEAD[:count]*width).astype(int)


def _forecasts(x, periods, o, h, H):
    # o = exclusive end of available history, h = one-based lead
    c = np.empty(len(x)+1)
    c[0] = 0
    x.cumsum(out=c[1:])

    ends = c[o]
    def avg(length):
        return (ends - c[o-length]) / length

    nonnegative = x.min() >= 0
    values = [x[o-1]]
    mass = [2.]

    def add(a, w=1.):
        values.append(a)
        mass.append(w)

    if nonnegative and np.count_nonzero(x) <= .75 * len(x):
        add(np.zeros_like(values[0]))
    # A short rolling median resists isolated shocks without a long lag.
    u, v, z = values[0], x[o-2], x[np.maximum(0, o-3)]
    add(np.maximum(np.minimum(u, v), np.minimum(np.maximum(u, v), z)))
    for b in (4, 16, max(64, 2*H)):
        add(avg(np.minimum(o, b)))
    add(ends / o)
    half = o//2
    for b in (1, 4, max(16, H)):
        w = np.minimum(half, b)
        prev = c[o-w]
        level = (ends-prev)/w
        delta = level - (prev-c[o-2*w])/w
        add(level + delta * ((w-1)*.5 + h/(1+h/(2*w))) / w, .5)

    for p in periods:
        # Prefix sums down each seasonal phase.
        def phases(a):
            tab = np.zeros(((len(x)+p-1)//p + 1, p))
            tab.ravel()[p:p+len(x)] = a
            tab.cumsum(0, out=tab)
            return tab.ravel()

        table = phases(x)
        phase = (h-1) % p
        pos = o + phase
        cycles = o//p
        r = np.minimum(cycles, 4)
        s = np.minimum(cycles, 32)
        top = table[pos]
        fast = (top - table[pos-p*r]) / r
        slow = (top - table[pos-p*s]) / s
        add(x[pos-p])
        add(slow)
        level = avg(p)
        shifted = fast + level - avg(r*p)
        add(shifted)
        # Recent level surprise relative to the same portion of each cycle.
        d = max(1, p//8)
        smooth = table
        if d > 1:
            means = np.zeros_like(x)
            means[d-1:] = (c[d:]-c[:-d])/d
            smooth = phases(means)
        ref = (smooth[o+p-1] - smooth[o+p-1-r*p]) / r
        add(fast + avg(d) - ref)
        if nonnegative:
            add(slow * (level / np.maximum(avg(s*p), 1e-12)).clip(.25, 4))

        b = np.maximum(1, r//2)*p
        prev = np.maximum(o-b, p)
        delta = level - (c[prev]-c[prev-p])/p
        extra = h-1-phase
        add(shifted + (delta/b)*(p + extra/(1+extra/(2*b))), .5)
    return np.asarray(values), np.array(mass)


def _weights(errors, mass, blocks):
    # Exponentiated subgradient steps keep weights on the simplex.
    mae = np.abs(errors).mean(1)
    scale = max(mae.min(), 1e-12)
    w = mass * (scale / np.maximum(mae, scale))**4
    w /= w.sum()
    rate = min(1., np.sqrt(blocks)/4) / (scale*errors.shape[1])
    total = w.copy()
    for _ in range(4):
        grad = errors @ np.sign(w @ errors)
        w *= np.exp(((w @ grad - grad)*rate).clip(-1, 1))
        w /= w.sum()
        total += w
    return total / 5


def _errors(fit, y, pred, blocks):
    # Empirical quantiles, partially pooled across predicted levels.
    e = y - fit
    err = _empirical(e)
    corr = err[:, None]
    pzero = None
    if len(e) >= 128:
        order = fit.argsort()
        k = len(e)//8
        windows = _WINDOWS if len(e) == _BUDGET else np.arange(7)[:, None]*k + np.arange(2*k)
        ix = order[windows]
        centers = fit[ix].mean(1)
        local = np.sort(e[ix], axis=1)[:, (_Q*2*k).astype(int)]
        spread = centers[-1]-centers[0]
        noise = np.abs(e).mean()
        weight = len(e)/(len(e)+256) * spread/(spread + noise + 1e-12)
        if weight > 0:
            hi = centers.searchsorted(pred).clip(1, 6)
            lo = hi-1
            f = ((pred-centers[lo])/np.maximum(centers[hi]-centers[lo], 1e-12)).clip(0,1)
            adj = (local[lo]*(1-f[:, None]) + local[hi]*f[:, None]).T
            corr = corr*(1-weight) + weight*adj
            if y.min() == 0 and np.count_nonzero(y) <= .75*len(y):
                # A point mass cannot be reconstructed by shifting errors.
                pzero = np.interp(pred, centers, (y[ix] == 0).mean(1))
    # Allow for uncertainty in the fitted location with few independent blocks.
    center = pred + corr[4] - err[4]*4/(blocks+4)
    out = center + (corr-corr[4]) * np.sqrt(1+1/blocks)
    if pzero is not None:
        out[_Q[:, None] <= pzero] = 0
    return out


def _predict(x, valid, h, m, freq):
    n = x.size
    periods = _periods(x, m, freq)
    start = max([2, min(n//4, 16)] + periods)
    span = max(512, 8*int(h.size), 8*start)
    end = min(h[-1], max(1, (n-start)//2))
    bands = max(1, round(np.log(end)/np.log(4))) if end > 1 else 0
    anchors = np.geomspace(1, end, 1+bands)
    dates, leads, centers = [], [], []
    for a in anchors:
        t, d = _samples(n, start, span, a)
        ok = valid[t] & valid[t-d]
        if not ok.all():
            t, d = t[ok], d[ok]
        if len(t):
            center = np.sqrt(d).mean()
            if not centers or center > centers[-1]:
                dates.append(t)
                leads.append(d)
                centers.append(center)
    if not dates:
        return np.repeat(_empirical(x[valid])[:, None], h.size, axis=1)
    t = np.concatenate(dates)
    d = np.concatenate(leads)
    o = np.concatenate((t-d+1, np.full(h.size, n)))
    features, mass = _forecasts(x, periods, o, np.concatenate((d, h)), h.size)
    future = features[:, len(t):]
    horizon = np.sqrt(h)
    result = np.empty((9, h.size))
    cuts = horizon.searchsorted(centers, side='right')
    i = 0
    for g, center in enumerate(centers):
        size = len(leads[g])
        j = i + size
        target = x[t[i:j]]
        past = features[:, i:j]
        blocks = max(1., min(size, (np.ptp(t[i:j])+1)/center**2))
        i = j
        # Each horizon needs only the two neighboring fits.
        left = cuts[g-1] if g else 0
        right = cuts[g+1] if g+1 < len(cuts) else h.size
        if left >= right:
            continue
        w = _weights(past - target, mass, blocks)
        est = _errors(w @ past, target, w @ future[:, left:right], blocks)
        mid = cuts[g] if g else 0
        if left < mid:
            mix = (horizon[left:mid]-centers[g-1])/(center-centers[g-1])
            result[:, left:mid] += (est[:, :mid-left]-result[:, left:mid])*mix
        result[:, mid:right] = est[:, mid-left:]
    return result


def predict(y, H, m, freq):
    """Return nine nondecreasing decile forecasts, one column per step."""
    y = np.asarray(y, dtype=float)[-8192:]
    valid = np.isfinite(y)
    h = np.arange(1, H+1)
    if len(y) and valid.all():
        a = y
    else:
        idx = np.flatnonzero(valid)
        if not idx.size:
            return np.zeros((9, H))
        a = y[idx]
        h += len(y)-1-idx[-1]
        valid = valid[idx[0]:idx[-1]+1]
        idx -= idx[0]
    n = len(valid)
    low, high = a.min(), a.max()
    if low == high:
        return np.full((9, H), low)
    with np.errstate(all='ignore'):
        mag = np.abs(a[a != 0])
        k = int(.9*(len(mag)-1))
        scale = np.partition(mag, k)[k]
        z = (a / scale).clip(-64, 64)
        if len(z) >= 10:
            # Limit a single spike, retaining repeated jumps and seasonal peaks.
            bounds = np.partition(z, (1, len(z)-2))
            lo, hi = bounds[1], bounds[-2]
            pad = 4*(hi-lo)
            z = z.clip(lo-pad, hi+pad)
        x = z if len(z) == n else np.interp(np.arange(n), idx, z)
        if n < 4 or len(a) < 3:
            out = np.repeat(_empirical(z)[:, None], H, axis=1)
        else:
            out = _predict(x, valid, h, int(m), freq)
        if low >= 0:
            np.maximum(out, 0, out=out)
        if high <= 0:
            np.minimum(out, 0, out=out)
        out *= scale
        if not np.isfinite(out).all():
            np.nan_to_num(out, copy=False, nan=a[-1])
        if np.all(a == np.rint(a)):
            np.rint(out, out=out)
            if low == 0 and high == 1:
                np.minimum(out, 1, out=out)
        return np.maximum.accumulate(out, axis=0, out=out)
