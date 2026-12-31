"""Direct, multi-horizon quantile forecasts for a single time series."""
import numpy as np
from scipy.signal import lfilter
from scipy.ndimage import uniform_filter1d

Q = np.arange(1, 10) / 10
MAX_ROWS = 800


def periods(m, freq, n):
    candidates = [m]
    if freq.endswith(('T', 'S', 'H', 'MIN')):
        step = max(1, int(''.join(c for c in freq if c.isdigit()) or 1))
        day = {'T': 1440, 'S': 86400, 'H': 24, 'N': 1440}[freq[-1]] // step
        candidates.extend([day, 7 * day])
        if freq.endswith('S'):
            candidates.append(3600 // step)
    else:
        calendar = {'D': [7, 365], 'W': [52], 'M': [12], 'Q': [4]}
        candidates.extend(calendar.get(freq[:1], []))
    return sorted({p for p in candidates if 1 < p <= .46 * n})


def ema(x, span):
    a = 2 / (span + 1)
    return lfilter([a], [1, a-1], x, zi=[(1-a)*x[0]])[0]


def cycle_mean(x, period, count):
    s = np.cumsum(x)
    s[period:] -= s[:-period]
    return s / count


def history(x, ps):
    """Origin features and seasonal profiles, indexed by the last known time."""
    n = len(x)
    levels = [x] + [ema(x, s)-x for s in (4, 16, 64, 256, 1024) if s < n]
    levels.append(np.diff(x, prepend=x[0]))
    seasons = []
    for p in ps:
        count = np.minimum(p, np.arange(1, n+1))
        avg = cycle_mean(x, p, count)
        rows = np.pad(x, (0, -n % p)).reshape(-1, p)
        sm = lfilter([.32], [1, -.68], rows, axis=0, zi=.68*rows[:1])[0].ravel()[:n]
        center = cycle_mean(sm, p, count)
        levels.append(np.concatenate((np.zeros(p), sm[:-p]-center[p:])))
        w = min(12, p//24)
        if w:
            levels.append(avg-x)
        smooth = uniform_filter1d(sm, 2*w+1) if w else None
        seasons.append((p, avg, sm, center, w, smooth))
    return levels, seasons


def features(state, t, h):
    levels, seasons = state
    x = levels[0]
    cols = [a[t] for a in levels[1:]]
    for p, avg, sm, center, w, smooth in seasons:
        # Use the latest matching phase known at t. A centered window
        # crossing t has to move back by another complete cycle.
        i = t + (h-1) % p + 1 - p
        valid = t >= p-1
        z = center[t]
        cols.extend([(x[i]-avg[t])*valid, (sm[i]-z)*valid])
        if w:
            j = np.where(i+w > t, i-p, i)
            cols.append((smooth[j]-z)*(j >= w))
    cols.append(np.ones(t.shape))
    return x[t], np.array(cols)


def fit(state, x, targets, spread, grid, start):
    """Solve all lead-specific ridge systems together, then do one robust refit."""
    h = np.asarray(grid)[:, None]
    d = np.maximum(1, np.rint(h*spread).astype(int))
    t = targets-d
    valid = t >= start-1
    k = valid.sum(axis=1, keepdims=True)
    b, cols = features(state, np.maximum(t, 0), d)
    X = cols.swapaxes(0, 1)
    X *= valid[:, None, :]
    y = x[targets]
    delta = (y-b)*valid
    energy = np.einsum('ijk,ijk->ij', X, X)
    penalty = energy*(1/k + .12*h/len(x)) + 1.5*(delta**2).sum(1, keepdims=True)/k + 1e-28
    penalty[:, -1:] = np.minimum(4*k, 3*h)
    diag = np.arange(X.shape[1])
    Z = X
    for step in range(2):
        A = Z @ X.swapaxes(1, 2)
        A[:, diag, diag] += penalty
        rhs = Z @ delta[:, :, None]
        rhs[:, 0, 0] += .3 * penalty[:, 0]
        beta = np.linalg.solve(A, rhs)
        err = delta - (beta.swapaxes(1, 2) @ X)[:, 0, :]
        if step == 0:
            a = abs(err)
            cutoff = 1.5*a.sum(1, keepdims=True)/k + 1e-14
            Z = X * (cutoff/np.maximum(a, cutoff))[:, None, :]
    return beta[:, :, 0], err, valid, y


def distribution(y, err, dest, sparse):
    """Estimate residual quantiles or, for intermittent demand, raw quantiles."""
    k = len(y)
    pred = y - err
    if sparse:
        groups = max(1, min(10, k//45))
    else:
        q = np.sort(err)[np.rint(Q*(k-1)).astype(int), None]
        if k < 110 or pred.var() < .12**2 * err.var() + 1e-24:
            return dest + q
        groups = min(6, k//55)
    size = k // groups
    order = np.argsort(pred)[:size*groups].reshape(groups, size)
    centers = pred[order].mean(axis=1)
    if sparse:
        ix = (np.arange(1, 10)*size-1)//10
        values = np.sort(y[order], axis=1)[:, ix]
    else:
        ix = np.rint(Q*(size-1)).astype(int)
        values = np.sort(err[order], axis=1)[:, ix]
    local = np.array([np.interp(dest, centers, v) for v in values.T])
    if sparse:
        return local
    weight = min(.85, k/900)
    return dest + (1-weight)*q + weight*local


def direct(x, H, ps, positive, gap, observed):
    n = len(x)
    sparse = positive and np.count_nonzero(x) < .65*n
    state = history(x, ps)
    hs = np.arange(1, H+1) + gap
    base, F = features(state, np.full(H, n-1), hs)
    start = max(1, min(n//8, max(ps, default=2)))
    targets = np.arange(start, n)
    if observed is not None:
        known = observed[observed >= start]
        if len(known) > n//4:
            targets = known
    if len(targets) > MAX_ROWS:
        # Quadratic spacing retains more recent targets.
        u = np.arange(MAX_ROWS) / MAX_ROWS
        offset = (u*(1+u)*.5*len(targets)).astype(int)
        targets = targets[-1-offset[::-1]]
    # Vary training horizons to avoid confounding a lead with a calendar phase.
    spread = .55 + .9*((targets*.618033989) % 1)
    grid = [1]
    end = min(H+gap, n//4)
    while grid[-1] < end:
        grid.append(min(grid[-1]*(4 if end >= 180 else 3), end))
    if len(grid) > 2 and grid[-1] < 1.5*grid[-2]:
        grid.pop(-2)
    beta, errors, valid, y = fit(state, x, targets, spread, grid, start)
    out = np.zeros((9, H))
    for i, g in enumerate(grid):
        lo = grid[i-1] if i else 0
        hi = grid[i+1] if i+1 < len(grid) else H+gap+1
        if hi <= gap+1:
            continue
        idx = slice(max(0, lo-gap), hi-1-gap)
        steps = hs[idx]
        weight = np.minimum(1, (steps-lo)/(g-lo))
        if i+1 < len(grid):
            weight = np.minimum(weight, (hi-steps)/(hi-g))
        ok = valid[i]
        dest = base[idx] + beta[i] @ F[:, idx]
        out[:, idx] += distribution(y[ok], errors[i, ok], dest, sparse) * weight
    return np.maximum(0, out) if positive else out


def trend_model(x, H, p):
    """A damped drift and an ensemble of exponential smoothers."""
    n = len(x)
    h = np.arange(1, H+1)
    t = np.arange(n)
    phase = 0
    if p > 1:
        # Shrink phase differences according to within-phase noise.
        cycle = cycle_mean(x, p, np.minimum(p, t+1))[p-1:]
        i = t[p//2:p//2+n-p]
        d = x[i] - .5*(cycle[:-1]+cycle[1:])
        i = i % p
        k = np.bincount(i)
        s = np.bincount(i, d)/k
        s -= s.mean()
        noise = np.mean((d-s[i])**2)/max(1, k.mean()-1)
        s *= max(0, 1-noise/(np.mean(s*s)+1e-24))*min(1, k.mean()/2)
        x = x - s[t % p]
        phase = s[(h+n-1) % p]
    length = max(4, n//3)
    def slope(a):
        r = t[:len(a)] - (len(a)-1)/2
        return (r @ a)/(r @ r)
    drift = .45*slope(x) + .25*slope(x[-length:])
    u = x-drift*t
    levels = np.array([u] + [ema(u, s) for s in (2, 4, 8, 16)])
    error = abs(levels[:, :-1] - u[1:])
    score = error.mean(1) + .5*error[:, -length:].mean(1) + 1e-12
    weight = (score.min()/score)**8
    level = weight @ levels / weight.sum() + t*drift
    dest = level[-1] + drift*h + phase
    r = np.minimum(h, n//3)
    q = np.empty((9, r[-1]))
    for j in range(1, r[-1]+1):
        stride = (n-j+MAX_ROWS-1)//MAX_ROWS
        e = np.sort(x[j::stride] - level[:-j:stride])
        q[:, j-1] = np.interp(Q*(len(e)-1), np.arange(len(e)), e)
    return dest + (q-q[4])[:, r-1]


def predict(y, H, m, freq):
    """Return the nine deciles at leads 1 through H, with shape (9, H)."""
    y = np.asarray(y, dtype=float)
    good = np.flatnonzero(np.isfinite(y))
    if not len(good):
        return np.zeros((9, H))
    v = y[good]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    gap = len(y)-1-good[-1]
    # Clip isolated extremes, allowing sustained recent changes to set new bounds.
    if len(v) >= 12:
        trim = max(1, len(v)//100)
        u = np.partition(v, (trim, len(v)-trim-1))
        lo, hi = u[trim], u[-trim-1]
        if trim > 1:
            last = np.partition(v[-trim:], (1, trim-2))
            lo, hi = min(lo, last[1]), max(hi, last[-2])
        if lo == hi:
            return np.full((9, H), lo)
        with np.errstate(over='ignore'):
            extra = 4*(hi-lo)
            v = np.clip(v, lo-extra, hi+extra)
    with np.errstate(all='ignore'):
        scale = abs(v).max()
        x = v/scale
        if len(v) < 6:
            return np.repeat(np.quantile(x, Q)[:, None]*scale, H, axis=1)
        obs = None
        if good[-1]-good[0]+1 > len(v):
            obs = good-good[0]
            x = np.interp(np.arange(obs[-1]+1), obs, x)
        freq = freq.upper()
        ps = periods(int(m), freq, len(x))
        slow = freq.startswith(('A', 'Y', 'Q'))
        positive = v.min() >= 0
        if positive and len(x) >= 80 and not slow:
            unit = max(1e-12, x.mean())
            z = np.arcsinh(x/unit)
            out = direct(z, H, ps, True, gap, obs)
            out = unit*np.sinh(np.minimum(out, z.max()+.5))
        else:
            out = direct(x, H, ps, positive, gap, obs)
        if slow and H+gap <= 60:
            alt = trend_model(x, H+gap, max(ps, default=1))[:, gap:]
            out = .35*out + .65*alt
        lo, hi = x.min(), x.max()
        out = np.clip(out, 2*lo-hi, 2*hi-lo)
        if positive:
            out = np.maximum(out, 0)
            if np.mean(v == 0) > .1:
                if np.all(v == np.floor(v)):
                    out = np.rint(out*scale)/scale
                else:
                    out[out < .5*np.min(v[v > 0])/scale] = 0
        if v.max() <= 0:
            out = np.minimum(out, 0)
        return np.maximum.accumulate(np.nan_to_num(out*scale), axis=0)
