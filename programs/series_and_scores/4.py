"""Univariate forecasts at the nine interior deciles, using only the supplied history."""
import numpy as np

Q = np.arange(1, 10) / 10
EPS = 1e-100  # after normalization, small enough to use even in squared units
# Normal quantiles in units of mean absolute error, rounded to two decimals.
NORMAL = np.array([-1.61, -1.06, -.66, -.32, 0, .32, .66, 1.06, 1.61])


def avg(x, k):
    """Trailing mean including the current point, with partial windows at the start."""
    s = x.cumsum()
    s[k:] -= s[:-k]
    m = min(k, len(s))
    s[:m] /= np.arange(1, m + 1)
    s[m:] /= k
    return s


def slow(y, h, p):
    """Damped trend with shrinkage of noisy seasonal effects."""
    n = len(y)
    t = np.arange(1, h + 1)
    if n < 2*p:
        p = 1
    season = np.zeros(p)
    if p > 1:
        w = min(n//p, 8)*p
        z = y[-w:]
        # Center the moving average even for even-length periods.
        grid = np.arange(w-p+1) + (p-1)/2
        base = np.interp(np.arange(w), grid, avg(z, p)[p-1:])
        v = (z-base).reshape(-1, p)
        v -= v.mean(1, keepdims=True)
        season = .7*v.mean(0) + .3*np.median(v, 0)
        noise = np.mean((v-season)**2)
        signal = np.mean(season**2)
        season *= np.clip(1 - 1.4*noise/((len(v)-1)*signal+EPS), 0, 1)
        y = y - season[(np.arange(n)-n) % p]

    y = y[-max(20, 8*p):]
    n = len(y)

    def slope(w):
        w = min(n, w)
        x = np.arange(w) - (w-1)*.5
        return (y[-w:] @ x) / (x @ x)

    long = slope(max(8, 6*p))
    short = slope(max(4, p))
    d = np.diff(y)
    noise = np.mean(abs(d-np.median(d))) + EPS
    lag = min(n-1, 4)
    growth = np.mean(abs(y[lag:]-y[:-lag]-lag*long)) / noise
    persistence = np.clip((growth-.8)*.85, .25, 1)
    ratio = abs(long) / (abs(long)+noise)
    rate = (.5+.5*ratio)*long + .2*persistence*(short-long)
    k = min(n, max(p, 6))
    anchor = y[-k:] + rate*np.arange(k-1, -1, -1)
    level = (.35+.65*persistence)*y[-1] + .65*(1-persistence)*anchor.mean()
    drift = rate*10*(1-.9**t)
    center = level + drift + np.resize(season, h)

    # Learn the growth of absolute deviations between lag 1 and a longer lag.
    lag = min(n-1, max(2, min(h, p+4)))
    vol = np.mean(abs(y[lag:]-y[:-lag]-rate*lag))
    exponent = np.clip(np.log((vol+EPS)/noise)/np.log(lag), 0, .85)
    spread = np.hypot(noise*t**exponent, .5*drift)
    return center + NORMAL[:, None]*spread


def add_phases(features, x, i, j, ref, p, freq):
    """For each (origin i, target j), use only past occurrences of j's phase."""
    n = len(x)
    periods = []
    if freq not in ('W', '10S') and n >= 2*p:
        periods.append((p, [1, 4, 16]))
        if freq != 'D' and n > 10*p:
            periods.append((7*p, [1, 6]))
    if freq in ('W', 'D'):
        year = 52 if freq == 'W' else 365
        if n > year*1.5:
            periods.append((year, [3]))

    for period, counts in periods:
        r = (-n) % period
        u = np.zeros(n+r)
        u[:n] = x
        u = u.reshape(-1, period).cumsum(0)
        depth = np.arange(1, len(u)+1)[:, None]
        phase = i - (i-j) % period
        for count in counts:
            if count == 1:
                v = x
            else:
                v = u.copy()
                v[count:] -= u[:-count]
                v /= np.minimum(depth, count)
                v = v.ravel()[:n]
            s = np.where(phase < 0, ref, v[phase])
            features.append(s)
            if count > 1:
                features.append(ref+s-v[i])
                if period >= 24 and count == counts[-1]:
                    radius = max(1, p//36)
                    smooth = avg(v, radius*2+1)
                    last = np.minimum(i, phase+radius)
                    features.append(np.where(phase < 0, ref, smooth[last]))


def fit(X, y, W, scale, n):
    """Batched ridge fits with inverse absolute residual reweighting."""
    reg = (.004+2/n)*(np.mean(X**2, axis=2)+scale**2*.01) + EPS**2
    penalty = np.eye(X.shape[1])*reg[:, :, None]*X.shape[2]
    w = W
    for step in range(4):
        xt = X*w[:, None, :]
        gram = xt @ X.transpose(0, 2, 1) + penalty
        coef = np.linalg.solve(gram, xt @ y[:, :, None])[:, :, 0]
        err = y - (coef[:, None, :] @ X)[:, 0, :]
        if step < 3:
            tau = np.mean(abs(err), 1, keepdims=True)*.15 + EPS
            w = W*tau/(abs(err)+tau)*3
    return coef, err


def intervals(center, b, valid, fitted, err, n, vol, p, t):
    """Pool residuals within lead bands, then condition on the fitted level."""
    correction = np.zeros((9, len(t)))
    for band, good in enumerate(valid):
        if good.sum() < 10:
            continue
        sl = slice(b[band]-1, b[band+1]-1)
        pred = fitted[band, good]
        res = err[band, good]
        blocks = max(1, min(n, len(res))//64)
        idx = pred.argsort()[:len(res)//blocks*blocks].reshape(blocks, -1)
        mid = pred[idx].mean(1)
        q = np.sort(res[idx])[:, (Q*idx.shape[1]).astype(int)].T
        glob = np.sort(res)[(Q*len(res)).astype(int)]
        sd = abs(pred-pred.mean()).mean()
        gain = sd/(sd+.3*abs(res).mean()+EPS)
        u = np.interp(center[sl], mid, np.arange(blocks))
        m = u.astype(int)
        shift = q[:, m] + (u-m)*(q[:, np.minimum(m+1, blocks-1)]-q[:, m])
        correction[:, sl] = 1.05*(gain*shift+(1-gain)*glob[:, None])

    # Local volatility is most informative at short leads.
    ratio = (vol[-1]+.25*vol.mean()+EPS)/(1.25*vol.mean()+EPS)
    factor = np.clip(ratio, .4, 2)**.3
    correction += (correction-correction[4])*np.minimum(1, p/t)*(factor-1)
    for v in b[1:-1]:
        r = v//4
        if r:
            left, right = v-r-1, v+r-1
            a, z = correction[:, left, None], correction[:, right, None]
            correction[:, left:right] = a + (z-a)*(np.arange(2*r)/(2*r))
    return center + correction


def fast(x, h, p, freq, valid):
    """Direct forecasts from sampled historical origin/target pairs."""
    n = len(x)
    k = min(4, round(np.log(h)/1.6)+1)
    b = np.rint(np.geomspace(1, h+1, k+1)).astype(int)
    size = min(384, n*3)
    rng = np.random.default_rng(25)
    lead = rng.integers(b[:-1, None], b[1:, None], size=(k, size))
    start = min(n//3, max(2*p, n//8))
    lead = np.minimum(lead, n//2)
    target = rng.integers(start+lead, n)
    origin = target-lead
    t = np.arange(1, h+1)
    i = np.concatenate((origin.ravel(), np.full(h, n-1)))
    j = np.concatenate((target.ravel(), n-1+t))

    # Fit deviations from a persistence prior, shared by training and prediction.
    # The locality features all share one prefix sum.
    prefix = np.empty(n+1)
    prefix[0] = 0
    x.cumsum(out=prefix[1:])
    def local(span):
        end = i+1
        width = np.minimum(end, span)
        return (prefix[end]-prefix[end-width])/width

    a = prefix[1:].copy()
    a[p:] -= prefix[1:-p]
    a[:p] /= np.arange(1, min(n, p)+1)
    a[p:] /= p
    scale = abs(x-a).mean() + EPS
    delta = abs(np.diff(x, prepend=x[0]))
    memory = max(0, 1-2*delta.mean()/scale)
    ref = a[i] + memory*(x[i]-a[i])
    features = [x[i], local(4), local(max(2, p//4)),
                local(5*p), local(24*p), ref+x[i]-x[i-1]]
    add_phases(features, x, i, j, ref, p, freq)
    features.append(ref+scale)
    F = np.array(features)
    F -= ref
    X = F[:, :-h].reshape(-1, k, size).transpose(1, 0, 2)
    y = x[target] - ref[:-h].reshape(k, size)
    vol = avg(delta, max(12, p//2))
    dv = abs(vol[origin]-vol[-1])/(vol.mean()+EPS)
    dl = abs(a[origin]-a[-1])/scale
    W = valid[target]*(.4+.6*target/n)/(1+.5*dv+.25*dl)
    W *= .75/(W.mean(1, keepdims=True)+.05)
    coef, err = fit(X, y, W, scale, n)

    # Interpolate coefficients on the log-lead axis.
    g = np.log(np.sqrt(b[:-1]*b[1:]))
    xi = np.interp(np.log(t), g, np.arange(k))
    left = xi.astype(int)
    paths = coef @ F[:, -h:]
    lower = paths[left, t-1]
    upper = paths[np.minimum(left+1, k-1), t-1]
    center = ref[-h:] + lower + (xi-left)*(upper-lower)
    return intervals(center, b, valid[target], x[target]-err, err, n, vol, p, t)


def seasonal(y, h, p, z):
    """Blend in phase quantiles when weekly repetition beats daily repetition."""
    d = min(len(y)//p, 56)
    if d < 14:
        return z
    a = y[-p*d:].reshape(d, p)
    day = np.mean(abs(np.diff(a, axis=0))) + EPS
    scale = np.mean(abs(a-a.mean(axis=1, keepdims=True))) + EPS
    strength = min(1, 1.3-day/scale)
    week = np.mean(abs(a[7:]-a[:-7]))
    w = min(3*(1-week/day), .9)
    if strength <= 0 or w <= 0:
        return z
    t = np.arange(h)
    b = np.sort(a[-21:], axis=0)
    base = b[(Q*len(b)).astype(int)][:, t % p]
    s = np.sort(a[-(d//7)*7:].reshape(-1, p*7), axis=0)
    q = s[(Q*len(s)).astype(int)][:, t % (7*p)]
    base += w*(q-base)
    change = a[-2:].mean() - a[-14:].mean()
    shift = change*(.8-.6*w)
    if y.min() >= 0:
        shift = max(-a.mean(), shift)*np.minimum(1, base/(a.mean()+EPS))
    weight = .8*w*strength*np.minimum(1, (t+1)/p)
    return z + weight*(base+shift-z)


def analog(x, h, z):
    """Transfer increments from similar recent shapes on very short time scales."""
    a = np.arange(48, len(x)-h)
    dist = 0
    short = avg(x, 12)
    vol = avg(abs(np.diff(x, prepend=x[0])), 36)
    for v, w in [(x, 2), (vol, 2), (x-short, 1), (short-avg(x, 48), 1)]:
        values = v[a]
        dist += w*abs(values-v[-1])/(abs(values-values.mean()).mean()+EPS)
    size = min(len(a), 96)
    i = a[np.argpartition(dist, size-1)[:size]]
    paths = x[i[:, None]+np.arange(1, h+1)] - x[i, None]
    q = x[-1] + np.sort(paths, axis=0)[(size*Q).astype(int)]
    return .5*(z+q)


def predict(y, H, m, freq):
    """Return rows for probabilities .1 through .9 and columns for steps 1..H."""
    x = np.asarray(y, dtype=float)[-8192:]
    ok = np.isfinite(x)
    vals = x[ok]
    if not vals.size or vals.min() == vals.max():
        return np.full((9, H), vals[0] if vals.size else 0.)
    if len(vals) < 6:
        # Too little history to distinguish a trend from a single jump.
        q = np.sort(vals)[(Q*(len(vals)-1)).round().astype(int)]
        return np.repeat(q[:, None], H, axis=1)

    # Scale before subtracting to handle both subnormals and near-limit values.
    cut = max(1, vals.size//100)
    a, b = np.partition(vals, [cut, -1-cut])[[cut, -1-cut]]
    if cut > 1:
        recent = np.sort(vals[-9:])[4]
        a, b = min(a, recent), max(b, recent)
    if a == b:
        return np.full((9, H), a)
    mx = max(abs(a), abs(b))
    with np.errstate(all='ignore'):
        a, b = a/mx, b/mx
        q = b-a
        data = np.clip(vals/mx, a-2*q, b+2*q)

    ids = np.flatnonzero(ok)
    gap = len(x)-ids[-1]-1
    valid = ok[ids[0]:ids[-1]+1]
    n = len(valid)
    x = data if len(data) == n else np.interp(np.arange(n), ids-ids[0], data)
    p = 7 if freq == 'D' else max(int(m), 1)
    h = H + (gap if gap <= 128 else 128+(gap-128) % min(p, 360))
    if n >= 2*p and p > 1 and np.max(abs(x[p:]-x[:-p])) < 1e-12*q:
        z = np.tile(x[-p:][(gap+np.arange(H)) % p], (9, 1))
    elif freq in ('A', 'Q', 'M') or n < 36:
        z = slow(x, h, p)
    else:
        if p == 1:
            p = 8  # local smoothing span for nonseasonal data
        c = np.mean(abs(x)) + EPS
        if vals.min() >= 0 and x.max() > 2*c and freq != '10S':
            transformed = np.arcsinh(x/c)
            z = fast(transformed, h, p, freq, valid)
            z = c*np.sinh(z.clip(0, transformed.max()+.3))
        else:
            z = fast(x, h, p, freq, valid)
        if freq == '10S' and n > h+200 and h < 160:
            z = analog(x, h, z)
        elif freq not in ('W', 'D', '10S'):
            z = seasonal(x, h, p, z)
        z = np.clip(z, a-q, b+q)

    if vals.min() >= 0:
        z = z.clip(min=0)
        if mx < 1e6 and freq not in ('Q', 'M', 'A') and np.all(vals == np.rint(vals)):
            z = np.rint(z*mx)/mx
    if vals.max() <= 0:
        z = z.clip(max=0)
    with np.errstate(all='ignore'):
        return np.maximum.accumulate(np.nan_to_num(z[:, -H:]*mx), axis=0)
