import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtri


def smooth(x, span, p=1):
    # Normalized exponential mean, separately for each phase.
    r = 1 - 2 / (span + 1)
    if p == 1:
        y = lfilter([1-r], [1, -r], x)
        k = min(len(x), 16*span)
        y[:k] /= 1 - np.exp(np.arange(1, k+1)*np.log(r))
        return y
    t = len(x)
    a = np.zeros(((t+p-1)//p, p))
    a.flat[:t] = x
    b = lfilter([1-r], [1, -r], a, axis=0)
    b /= (1 - r ** np.arange(1, len(a)+1))[:, None]
    return b.ravel()[:t]


def periods(x, m, freq):
    f = str(freq).upper().replace('MIN', 'T')
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    cal = {'S': (86400, 3600), 'T': (1440, 10080), 'H': (24, 168),
           'D': (7, 365), 'B': (5, 260), 'W': (52,), 'M': (12,),
           'Q': (4,)}
    n = len(x)
    ps = [int(m)] + [round(a/step) for a in cal.get(unit[:1], ())]
    # Search for a strong peak after removing slow movement.
    z = x - smooth(x, 32)
    size = 1 << (2*n-1).bit_length()
    c = np.fft.irfft(abs(np.fft.rfft(z, size))**2)[:n//2+1]
    if len(c) > 3 and c[0] > 0:
        k = np.flatnonzero((c[2:-1] > c[1:-2]) & (c[2:-1] >= c[3:])) + 2
        if len(k):
            j = k[c[k].argmax()]
            if c[j] > c[0]*max(.12, 3/np.sqrt(n)):
                ps.append(int(j))
    return list(dict.fromkeys(p for p in ps if 1 < p < n))


def autoreg(x, origins, length, diff):
    # Freeze coefficients within each validation block.
    n = len(x)
    out = np.broadcast_to(x[origins, None], (len(origins), length)).copy()
    z = np.diff(x) if diff else x
    for left, right in ((max(1, n//3), n), (n, n+1)):
        i, j = np.searchsorted(origins, [left-1, right-1])
        k = min(32, (left-diff)//3)
        if i == j or k < 1:
            continue
        a = z[max(0, left-diff-2048):left-diff]
        center = 0. if diff else a.mean()
        a = a - center
        c = np.correlate(np.concatenate((a, np.zeros(k))), a, 'valid')
        if c[0] <= 1e-30:
            continue
        c[0] *= 1.02
        lag = np.arange(k)
        b = np.linalg.solve(c[np.abs(lag[:, None]-lag)], c[1:])
        past = z[origins[i:j, None]-diff-lag] - center
        zi = past @ np.concatenate((b, np.zeros(k)))[lag[:, None]+lag]
        impulse = np.zeros(length+k-1)
        impulse[k-1] = 1
        response = lfilter([1.], np.concatenate(([1.], -b)), impulse)
        windows = np.lib.stride_tricks.sliding_window_view(response, k)
        y = zi @ windows[:, ::-1].copy().T
        if diff:
            out[i:j] += y.cumsum(axis=1)
        else:
            out[i:j] = center + y
    return out


def forecasts(x, ps, orig, row, h):
    n = len(x)
    t = orig[row]
    last = x[t]
    short = smooth(x, 8)
    slow = smooth(x, 64)
    path = []
    prior = []

    def add(a, w=1.):
        path.append(a)
        prior.append(w)

    add(last)
    add(short[t])
    add(slow[t])
    add(smooth(x, 512)[t])
    if np.mean(x == 0) > .1:
        add(np.zeros_like(last))
    change = last - x[np.maximum(0, t-1)]
    add(last + change * (-3*np.expm1(-h/3)), .5)
    # Recent block slope. Unlike a long smoother this also works at startup.
    s = np.empty(n+1)
    s[0] = 0
    np.cumsum(x, out=s[1:])
    b = np.minimum(8, np.maximum(1, (t+1)//2))
    level = (s[t+1]-s[t+1-b])/b
    slope = (level - (s[t+1-b]-s[np.maximum(0, t+1-2*b)])/b)/b
    add(np.where(t > 0, level + slope*((b-1)/2 - 2*b*np.expm1(-h/(2*b))), last), .5)
    trend = (short - slow)/28
    add(short[t] + trend[t]*(3.5 - 32*np.expm1(-h/32)), .5)
    for diff in (0, 1):
        add(autoreg(x, orig, h.max(), diff)[row, h-1])

    for p in ps:
        a = t - (-h % p)
        have = a >= 0
        a = np.maximum(a, 0)
        good = t >= p
        phase = smooth(x, 8, p)
        base = phase[a]
        weight = min(1., (n/p-1)/2)/np.sqrt(len(ps))
        add(np.where(have, x[a], last), .5*weight)
        add(np.where(have, base, slow[t]), weight)
        add(np.where(have, smooth(x, 32, p)[a], slow[t]), weight)

        # Compare the most recent level to the same phases in earlier cycles.
        f = np.empty(n+1)
        f[0] = 0
        np.cumsum(phase, out=f[1:])
        width = np.minimum(t+1, min(p, 5))
        fast = (s[t+1]-s[t+1-width]-f[t+1]+f[t+1-width])/width
        local = np.where(good, base + fast, last)
        add(local, weight)
        i = np.maximum(t+1-p, 0)
        offset = (s[t+1]-s[i]-f[t+1]+f[i])/p
        adj = np.where(good, base + offset, local)
        add(adj, weight)
        d = (s[t+1]-2*s[i]+s[np.maximum(0, i-p)])/(p*p)
        drift = d*((t-a) - 2*p*np.expm1(-h/(2*p)))
        add(np.where(i >= p, adj + drift, adj), .5*weight)

        # Average neighbouring phases on long, imperfect cycles.
        radius = p//32
        if radius:
            left = np.maximum(0, a-radius)
            right = np.minimum(t, a+radius)+1
            blurred = (f[right]-f[left])/(right-left)
            add(np.where(have, blurred, slow[t]), weight)
    return np.array(path).T.copy(), np.array(prior)


def blend(e, prob, prior, support):
    # Multiplicative subgradient steps for regularized absolute loss.
    loss = prob @ np.abs(e) + 1e-12
    base = prior * (loss.min(axis=1, keepdims=True)/loss)**3
    base /= base.sum(axis=1, keepdims=True)
    a = base
    pull = (4/(support+4))[:, None]
    for _ in range(4):
        g = (prob * np.sign(a @ e.T)) @ e
        cost = (a*g).sum(axis=1, keepdims=True)
        a = a * (1 + (cost-g)/(cost+loss))
        a /= a.sum(axis=1, keepdims=True)
        a = (1-pull)*a + pull*base
    return a


def intervals(x, orig, rows, all_h, H, truth, loc, kernel, knots, support):
    # Partially pool recent volatility. Its relevance fades with distance.
    delta = np.abs(np.diff(x, prepend=x[0]))
    vol = (smooth(delta, 32) + .25*delta.mean())/(1.25*delta.mean())
    scale = vol[orig[rows]] ** (.5/(1+all_h/32))
    error = truth - loc[:-H]
    amplitude = kernel @ (np.abs(error)/scale[:-H])
    centered = knots - knots.mean()
    beta = (centered @ np.log2(amplitude + 1e-12))/(centered @ centered + 1)
    scale *= np.minimum(all_h, 4*2**knots[-1])**np.clip(beta, 0., .5)

    # Estimate changes in spread across predicted levels and the atom at zero.
    z = error/scale[:-H]
    v = loc[:-H]
    pzero = None
    if len(z) >= 8:
        grid = np.linspace(.05, .95, 7)
        k = (grid*(len(z)-1)).astype(int)
        centers = np.partition(v, k)[k]
        span = centers[-1]-centers[0]
        if span > 1e-12:
            weights = (1 + ((v-centers[:, None])/(span/6))**2)**-2
            weights /= weights.sum(axis=1, keepdims=True)
            size = np.abs(z)
            size = np.minimum(size, 4*size.mean())
            relative = (weights @ size + 1e-12)/(size.mean()+1e-12)
            reliability = support[0]/(support[0]+16)
            scale *= 1 + reliability*(np.interp(loc, centers, relative)-1)
            z = error/scale[:-H]
            if x.min() == 0:
                pzero = np.interp(loc[-H:], centers, weights @ (truth == 0))

    levels = np.arange(1, 10)/10
    normal = ndtri(levels)
    order = np.argsort(z)
    zs = z[order]
    w = kernel[:, order]
    mid = np.cumsum(w, axis=1) - .5*w
    emp = np.array([np.interp(levels, row, zs) for row in mid])
    # Shrink uncertain tails toward a symmetric law with matched absolute error.
    width = np.sqrt(np.pi/2)*(kernel @ np.abs(z))
    s = support[:, None]
    q = (s*emp + 4*width[:, None]*normal)/(s+4)
    lead = np.log2(all_h[-H:])
    offset = np.array([np.interp(lead, knots, a) for a in q.T])
    out = loc[-H:] + offset*scale[-H:]
    if pzero is not None:
        out[levels[:, None] <= pzero] = 0.
    return out


def run(x, valid, H, gap, m, freq):
    n = len(x)
    ps = periods(x, m, freq)
    avail = np.flatnonzero(valid[:-1])
    limit = min(H+gap, max(1, n//3))
    hs = np.unique(np.rint(np.linspace(1, np.sqrt(limit), 32)**2).astype(int))
    # Irregular spacing avoids aligning the validation origins to one phase.
    age = np.linspace(0, 1, 40)**1.5
    idx = np.unique(np.rint((len(avail)-1)*(1-2*age/3)).astype(int))
    orig = np.r_[avail[idx], n-1]
    target = orig[:-1, None] + hs
    r, col = np.nonzero((target < n) & valid[np.minimum(n-1, target)])
    if not len(r):
        return np.full((9, H), x[-1])
    h = hs[col]
    future = np.arange(1, H+1) + gap
    all_h = np.r_[h, future]
    rows = np.concatenate((r, np.full(H, len(orig)-1)))
    pred, prior = forecasts(x, ps, orig, rows, all_h)
    truth = x[orig[r]+h]
    err = pred[:-H] - truth[:, None]

    # Overlapping windows on logarithmic lead time.
    u = np.log2(all_h)
    end = u[:-H].max()
    knots = np.linspace(0, end, int(np.ceil(end))+1)
    kernel = np.exp(-.5*((knots[:, None]-u[None, :-H])/.8)**2)
    kernel *= np.exp(-2*(n-1-orig[r])/n) / np.sqrt(h)
    kernel /= kernel.sum(axis=1, keepdims=True)
    support = np.minimum(len(idx), n / 2**knots)
    coef = blend(err, kernel, prior, support)
    if end:
        a = np.minimum(u, end)*(len(knots)-1)/end
        left = np.minimum(a.astype(int), len(knots)-2)
        frac = a-left
        loc = (np.einsum('ij,ij->i', pred, coef[left])*(1-frac)
               + np.einsum('ij,ij->i', pred, coef[left+1])*frac)
    else:
        loc = pred @ coef[0]

    return intervals(x, orig, rows, all_h, H, truth, loc, kernel, knots, support)


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float).ravel()
    good = np.flatnonzero(np.isfinite(y))
    if not len(good):
        return np.zeros((9, H))
    obs = y[good]
    lo, hi = obs.min(), obs.max()
    if lo == hi:
        return np.full((9, H), lo)
    gap = len(y)-1-good[-1]
    good = good - good[0]
    mag = np.abs(obs[obs != 0])
    k = len(mag)*3//4
    unit = np.partition(mag, k)[k]
    vals = np.arcsinh(np.clip(obs/unit, -1e8, 1e8))
    idx = np.arange(good[-1]+1)
    x = np.interp(idx, good, vals)
    valid = np.zeros(len(x), bool)
    valid[good] = True
    if x.max() == x.min():
        return np.full((9, H), obs[-1])
    q = run(x, valid, H, gap, m, freq)
    margin = min(np.log(3), np.ptp(x))
    low = max(x.min()-margin, 0 if lo >= 0 else -np.inf)
    high = min(x.max()+margin, 0 if hi <= 0 else np.inf)
    ans = np.sinh(np.clip(q, low, high))*unit
    ans = np.nan_to_num(ans, nan=obs[-1])
    if np.all(obs == np.rint(obs)):
        ans = np.rint(ans)
    return np.maximum.accumulate(ans, axis=0)
