import numpy as np

_Q = np.arange(1, 10) / 10
_E = 1e-20
_J = np.arange(512)
_SAMPLE = (_J + (_J*(np.sqrt(5)-1)/2) % 1) / len(_J)


def _avg(x, w):
    if w <= 1:
        return x
    a = np.empty(len(x)+1)
    a[0] = 0
    np.cumsum(x, out=a[1:])
    mean = (a[w:] - a[:-w]) / w
    if w % 2 == 0:
        mean = (mean[1:]+mean[:-1])/2
    return np.pad(mean, w//2, mode="edge")


def _season(x, t, valid, p, width, life):
    # Remove the slowly varying level before folding at the proposed period.
    length = min(len(x), 6*life*p)
    x, t, valid = x[-length:], t[-length:], valid[-length:]
    phase = t % p
    v = valid * np.exp(t / (life*p))
    d = x - _avg(x, p)
    if width > 1:
        d = _avg(d, width)
    mass = np.bincount(phase, v, p)
    k = v.sum()**2 / (p*(v@v + _E))
    if k < 1.4:
        return np.zeros(p), 0.
    b = np.bincount(phase, d*v, p) / np.maximum(mass, _E)
    r = d - b[phase]
    # Reject isolated events without flattening recurring peaks.
    scale = np.sqrt(v @ (r*r) / v.sum())
    b += np.bincount(phase, v*np.clip(r, -2*scale, 2*scale), p) / np.maximum(mass, _E)
    b[mass>0] -= b @ mass / v.sum()
    noise = v @ ((d-b[phase])**2) / (k-1)
    power = mass @ (b*b)
    strength = max(0., 1 - 1.25*noise/(power+_E))
    return b*strength, strength


def _trend(z, p, H):
    n = min(len(z), max(16, 4*p, 4*H))
    a = z[-n:]
    j = n//2
    delta = a[j:] - a[:-j]
    growth = np.median(delta)
    scatter = np.median(np.abs(delta-growth))
    slope = growth/j * growth**2/(growth**2 + 4*scatter**2 + _E)
    return slope, n, scatter/j


def _periods(m, freq, n):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    slow = unit.startswith(('A', 'Y', 'Q', 'M')) and unit != 'MIN'
    seconds = {'S':1, 'T':60, 'MIN':60, 'H':3600}.get(unit, 0)*step
    day = 86400//seconds if seconds and 86400%seconds==0 else 0
    cycles = {}
    if m>1:
        cycles[m] = (1, 5 if slow else 16)
    if day>1:
        cycles[day] = (2*(day//144)+1, 16)
        cycles[7*day] = (2*(day//72)+1, 5)
    elif unit in ('D', 'B') and step==1:
        cycles[7 if unit=='D' else 5] = (1, 16)
        cycles[365 if unit=='D' else 260] = (21, 5)
    elif unit=='W' and step==1:
        cycles[52] = (3, 5)
    elif slow and m==1 and unit.startswith(('M', 'Q')):
        cycles[12 if unit.startswith('M') else 4] = (1, 5)
    return slow, [(p, *cycles[p]) for p in sorted(cycles) if 2*p<=n]


def _quant(x):
    u = np.sort(x)
    j = _Q*(len(u)-1)
    i = j.astype(int)
    return u[i] + (j-i)*(u[np.ceil(j).astype(int)]-u[i])


def _columns(a, k):
    # Each column ends with its missing entries.
    a.sort(axis=0)
    j = _Q[:, None]*np.maximum(0, k-1)
    i = j.astype(int)
    col = np.arange(a.shape[1])
    a[~np.isfinite(a)] = 0
    return a[i, col] + (j-i)*(a[np.ceil(j).astype(int), col]-a[i, col])


def _phase_q(z, valid, p, future, q):
    b = (-len(z)) % p
    a = np.pad(np.where(valid, z, np.inf), (b, 0), constant_values=np.inf).reshape(-1, p)
    k = np.isfinite(a).sum(axis=0)
    return (_columns(a, k)-q[:, None])[:, future%p], k[future%p]


def _zero_prob(y, window, profiles, future, r):
    # A quantile average can smear an atom at zero. Estimate its mass directly.
    z = y[-window:]
    prob = np.full(len(future)+1, (z==0).sum()/np.isfinite(z).sum())
    steps = np.r_[-1, future]
    for p, strength in profiles:
        a = y[-max(window, 12*p):]
        phase = np.arange(-len(a), 0)%p
        k = np.bincount(phase, np.isfinite(a), p)[steps%p]
        zeros = np.bincount(phase, a==0, p)[steps%p]
        prob += strength*(zeros-k*prob)/(k+2)
    # Carry over a surprise at the origin only to uncertain phases.
    base, dest = prob[0], prob[1:]
    carry = np.minimum(1., dest*(1-dest)/(base*(1-base)+_E))
    return dest + carry*r*((y[-1]==0)-base)


def _shift(z, valid, window):
    # Recenter older observations only after a sustained, separated change.
    if window < 16 or not valid[-4:].all():
        return 0
    a = z[-window:]
    j = len(a)-4
    lo, hi = a[j:].min(), a[j:].max()
    end = 3*window//4
    old = a[:end][valid[-window:][:end]]
    if len(old)<8:
        return 0
    q = _quant(old)
    distance = max(lo-q[-1], q[0]-hi)
    if distance <= max(hi-lo, q[-1]-q[0]):
        return 0
    midpoint = (q[4]+(lo+hi)/2)/2
    previous = np.flatnonzero((a[:j]-midpoint)*(q[4]-midpoint)>0)
    if previous.size:
        start = previous[-1]+1-window
        z[:start] += np.median(z[start:])-q[4]
        return start
    return 0


def _dynamics(z, valid, q, leads):
    # Estimate all joint covariances together on a geometric grid of lags.
    n = len(z)
    span = q[-1]-q[0]
    center = q[4]
    x = z-center
    bound = max(2*span, 2*np.mean(abs(x)), abs(np.median(x[-3:])))
    x = np.clip(x, -bound, bound)
    L = min(n//3, leads[-1])
    lags = np.unique(np.rint(np.geomspace(1, L, 16)).astype(int))
    s = np.cumsum(np.r_[0., x])
    features = [x]
    for w in (2, 4, 16, 64):
        if w*3 <= n:
            d = x.copy()
            d[w-1:] -= (s[w:]-s[:-w])/w
            d[:w-1] -= s[1:w]/np.arange(1, w)
            features.append(d)
    F = np.array(features)
    # Stratify over time, jitter deterministically to avoid seasonal aliasing.
    i = np.arange(n-L) if n-L<=len(_J) else (_SAMPLE*(n-L)).astype(int)
    j = i + lags[:, None]
    diff = z[j]-z[i]
    if valid.all():
        A = np.vstack((x[j], F[:, i]))
        A -= A.mean(axis=1, keepdims=True)
        gram = A@A.T / len(i)
        idx = np.arange(len(lags), len(A))
        ix = np.column_stack((np.arange(len(lags)), np.tile(idx, (len(lags), 1))))
        cov = gram[ix[:,:, None], ix[:, None,:]]
        k = mass = np.full(len(lags), len(i))
    else:
        ok = valid[i] & valid[j]
        diff[~ok] = np.inf
        k = ok.sum(axis=1)
        mass = np.maximum(1, k)
        A = np.empty((len(lags), len(F)+1, len(i)))
        A[:, 0] = x[j]
        A[:, 1:] = F[:, i]
        A *= ok[:, None,:]
        A -= (A.sum(axis=2)/mass[:, None])[:,:, None]*ok[:, None,:]
        cov = (A@A.transpose(0, 2, 1))/mass[:, None, None]
    a, b, c = cov[:, 1, 1], cov[:, 0, 1], cov[:, 0, 0]
    reg = np.sqrt(np.maximum(1/mass, lags/(n-L)))
    r = np.clip(2*b/(a+c+_E), 0., 1.)
    r = np.where(k>=5, np.maximum(0., r-reg*(1-r)), 0.)
    # Condition the past movements on today's level, then fit their effects.
    beta = cov[:, 2:, 1]/(a[:, None]+_E)
    gram = cov[:, 2:, 2:] - beta[:,:, None]*cov[:, None, 1, 2:]
    cross = cov[:, 2:, 0] - beta*b[:, None]
    diag = np.arange(len(F)-1)
    gram[:, diag, diag] += (.12+4*reg[:, None])*cov[:, diag+2, diag+2] + _E
    coef = np.linalg.solve(gram, cross[:,:, None])[:,:, 0]
    coef *= np.minimum(1, 4*r[:, None])
    change = (coef * (F[1:, -1] - beta*x[-1])).sum(axis=1)
    gain = (coef*cross).sum(axis=1)/(c*(1-r*r)+_E)
    fraction = np.sqrt(np.clip(1-gain, .1, 1.))
    loc = center + r*x[-1] + np.clip(change, -bound, bound)
    # For equal marginal variances, Var(change) = 2 Var(level) (1-r).
    # Match both empirical spreads to Var(level) (1-r**2) before mixing.
    u = _columns(diff.T, k)
    u = (u-u[4])*np.sqrt((1+r)/2)*fraction*r
    out = np.vstack((loc, r, (1-r)*np.sqrt(1-r*r)*fraction, u))
    return np.array([np.interp(leads, lags, v) for v in out])


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Forecast marginal deciles for leads 1 through H from one history."""
    H, m = int(H), max(1, int(m))
    y = np.asarray(y, dtype=float)[-8192:]
    indices = np.flatnonzero(np.isfinite(y))
    if not len(indices):
        return np.zeros((9, H))
    raw = y[indices]
    if raw.min() == raw.max():
        return np.full((9, H), raw[-1])
    gap = len(y)-1-indices[-1]
    y = y[indices[0]:indices[-1]+1]
    n = len(y)
    valid = np.isfinite(y)
    t = np.arange(-n, 0)
    future = np.arange(gap, gap+H)
    slow, periods = _periods(m, freq, n)
    p = periods[0][0] if periods else 1
    positive = raw.min() >= 0
    count = positive and np.all(raw==np.rint(raw))
    magnitudes = abs(raw[raw!=0])
    rank = 3*(len(magnitudes)-1)//4
    magnitudes.partition(rank)
    size = magnitudes[rank]
    data = np.clip(raw / size, -1e6, 1e6)
    if positive:
        data = np.arcsinh(data)
    if len(data) < 8:
        pred = np.tile(_quant(data)[:, None], (1, H))
        level = np.median(data[-3:])
        pred += .5*(level-pred[4])
    else:
        x = data if len(data)==n else np.interp(t, t[valid], data)
        ordered = np.sort(data)
        cut = max(1, len(data)//100)
        lo, hi = ordered[cut], ordered[-1-cut]
        # Never clip a confirmed new level as if it were an isolated spike.
        if valid[-4:].all():
            lo = min(lo, data[-4:].max())
            hi = max(hi, data[-4:].min())
        pad = hi-lo
        z = np.clip(x, lo-pad, hi+pad)
        seasonal = np.zeros(H)
        profiles = []
        for period, w, life in periods:
            series = z
            if slow:
                j = (n//(2*period))*period
                series = z - t*np.median(z[j:]-z[:-j])/j
            b, strength = _season(series, t, valid, period, w, life)
            if strength:
                seasonal += b[future%period]
                z -= b[t%period]
                profiles.append((period, strength))
        trend = uncertainty = 0.
        if slow:
            slope, n, scatter = _trend(z, p, H)
            z = z[-n:] - slope*(t[-n:]+1)
            valid = valid[-n:]
            horizon = 2*H*(-np.expm1(-(future+1)/(2*H)))
            trend = slope*horizon
            uncertainty = scatter*horizon
        window = min(n, max(64, 4*p, 2*H))
        start = _shift(z, valid, window)
        pool = z[-window:][valid[-window:]]
        q = _quant(pool)
        d = _dynamics(z, valid, q, future+1)
        loc, r, weight = d[:3]
        dist = np.zeros((9, H))
        inflation = 1.
        for period, strength in profiles:
            length = max(window, period*12)
            delta, k = _phase_q(z[-length:], valid[-length:], period, future, q)
            mix = strength*k/(k+6)
            dist += mix*(delta-dist)
            # Account for estimating the seasonal mean from a finite sample.
            inflation += strength*period/len(y)
        dist += (q-q[4])[:, None]
        pred = seasonal + trend + loc + d[3:] + weight*dist
        if profiles:
            pred = pred[4]+inflation*(pred-pred[4])
        if slow:
            spread = pred-pred[4]
            direction = np.sign(_Q[:, None]-.5)
            pred = pred[4] + direction*np.hypot(spread, uncertainty*(_Q[:, None]-.5)*4)
        pred = np.clip(pred, lo-2*pad, hi+2*pad)
        if positive and raw.min()==0:
            prob = _zero_prob(y[start:], window, profiles, future, r)
            pred[_Q[:, None]<=prob] = 0
    if positive:
        pred = np.sinh(np.clip(pred, 0, 20))
    pred = pred*size
    if count:
        pred = np.rint(pred)
    return np.maximum.accumulate(np.nan_to_num(pred), axis=0)
