import numpy as np
from numpy.fft import irfft, rfft

U = np.arange(1, 10) / 10
# Gaussian deciles, used only as a small-sample prior for error widths.
Z = np.array([-1.282, -.842, -.524, -.253, 0, .253, .524, .842, 1.282])
EPS = 1e-14


def periods(x, m, freq):
    n = len(x)
    f = freq.upper()
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1)
    ps = {int(m)}
    if unit in ('H', 'T', 'MIN', 'S'):
        hour = {'H': 1, 'T': 60, 'MIN': 60, 'S': 3600}[unit] / step
        ps.update(round(hour*k) for k in (1, 24, 168))
    elif unit == 'D':
        ps.update([7, 365])
    elif unit == 'W':
        ps.add(52)
    elif unit == 'M':
        ps.add(12)
    elif unit == 'Q':
        ps.add(4)
    ps = {p for p in ps if 2 <= p <= n//2}
    if n >= 48:
        # Look for a sharp recurrence in changes, even with a drifting level.
        n = min(n, 2048)
        d = np.diff(x[-n:])
        d -= d.mean()
        size = 1 << (2*n-1).bit_length()
        ac = irfft(abs(rfft(d, size))**2)[:n//4+1]
        peaks = np.flatnonzero((ac[2:-1] > ac[1:-2]) & (ac[2:-1] >= ac[3:]))+2
        if peaks.size:
            p = peaks[np.argmax(ac[peaks])]
            if ac[p] > max(.25, 4/np.sqrt(n))*ac[0] and all(p%q for q in ps):
                ps.add(int(p))
    return sorted(ps)


def season(x, ok, p, full):
    # Centred moving average. Pad with the adjacent cycle plus its level change.
    c = min(64, len(x)//p)
    y = x[-c*p:]
    r = y.reshape(c, p)
    drift = np.diff(r.mean(1))
    s = np.cumsum(np.concatenate(([0.], r[0]-drift[0], y, r[-1]+drift[-1])))
    t = p-p//2
    level = (s[t+p:t+p+y.size+1]-s[t:t+y.size+1])/p
    if p%2 == 0:
        level[:-1] += .5*np.diff(level)
    r = (y-level[:-1]).reshape(c, p)
    mask = ok[-y.size:].reshape(c, p)
    # Shorten memory when adjacent cycles agree better than distant cycles.
    change = np.mean(np.diff(r, axis=0)**2)
    var = np.mean((r-r.mean(0))**2)
    life = 2 + 22*min(1, change/(2*var+EPS))**4
    weights = np.exp(np.arange(1-c, 1)/life)
    if full:
        weights /= weights.sum()
        w = weights[:, None]
        neff = 1/(weights@weights)
    else:
        w = weights[:, None]*mask
        w /= np.maximum(w.sum(0), EPS)
        neff = 1/max((w*w).sum()/p, EPS)

    def average(rows):
        return weights@rows if full else (w*rows).sum(0)

    def shrink(b, rows):
        energy = b@b
        noise = np.sum(w*(rows-b)**2)/max(neff-1, 1)
        return b*max(0., 1-1.5*noise/(energy+EPS**2))

    a = average(r)
    k = p//48
    if k:
        cs = np.cumsum(np.concatenate((r[:, -k-1:], r, r[:, :k]), axis=1), axis=1)
        low = (cs[:, 2*k+1:]-cs[:, :-2*k-1])/(2*k+1)
        b = average(low)
        a = shrink(b, low) + shrink(a-b, r-low)
    else:
        a = shrink(a, r)
    if not full:
        a[mask.sum(0) < 2] = 0
    return a-a.mean()


def features(x):
    # Causal differences between successively smoother estimates.
    n = x.size
    s = np.cumsum(x)
    base = s/np.arange(1, n+1)
    bands = [np.diff(x, prepend=x[0])]
    prev = x
    w = 3
    while w < n:
        avg = base.copy()
        avg[w:] = (s[w:]-s[:-w])/w
        bands.append(prev-avg)
        prev = avg
        w *= 4
    bands.append(prev-base)
    return np.stack(bands, axis=1)


def origins(ok, end):
    # Stratified sampling with a changing offset to avoid locking onto one phase.
    grid = [1]
    while grid[-1] < end:
        grid.append(min(end, round(1.7*grid[-1])))
    k = np.array(grid)
    n = len(ok)
    size = min(384, n-end, ok.sum()-1)
    u = np.arange(size)
    u = (u + (u*.618034)%1)/size
    if ok.all():
        length = n-k
        return k, length[:, None]-1-(length[:, None]*u).astype(int), length
    rows, keep, counts = [], [], []
    minimum = min(3, size)
    for h in k:
        a = np.flatnonzero(ok[h:] & ok[:-h])
        if len(a) >= minimum:
            rows.append(a[(u*len(a)).astype(int)])
            keep.append(h)
            counts.append(len(a))
    if not rows:
        return None
    return np.array(keep), np.array(rows), np.array(counts)


def sparse_q(y, fit, target, near):
    # Empirical conditional quantiles, including the mass at zero.
    size = y.shape[1]
    w = min(size, max(16, int(2*np.sqrt(size))))
    starts = np.linspace(0, size-w, 1+2*(size//w-1)).astype(int)
    order = np.argsort(fit)[:, starts[:, None]+np.arange(w)]
    row = np.arange(len(y))[:, None, None]
    p = fit[row, order].mean(2)
    v = np.sort(y[row, order])[:, :, np.ceil(U*w).astype(int)-1]
    j = (target[:, :, None] > p[near]).sum(2)
    hi = np.minimum(j, len(starts)-1)
    lo = np.maximum(j-1, 0)
    r = p[near, lo]
    a = np.clip((target-r)/(p[near, hi]-r+EPS), 0, 1)
    return v[near, lo]*(1-a[:, :, None])+v[near, hi]*a[:, :, None]


def direct(x, ok, S, ahead, sparse, scale, local):
    n = len(x)
    pairs = origins(ok, min(ahead[-1], max(1, n//4)))
    if pairs is None:
        return None
    grid, idx, count = pairs
    F = features(x)
    end = grid[-1]
    dst = idx+grid[:, None]
    a = F[idx]
    d = x[dst]-x[idx]
    # Estimate the number of independent changes, allowing for overlapping leads.
    power = (d*d).sum(1) + EPS**2
    tau = power/(.5*(np.diff(d, axis=1)**2).sum(1)+EPS**2)
    tau = np.clip(tau, 1, np.maximum(1, grid*idx.shape[1]/count))
    info = np.minimum(count, idx.shape[1]/tau)
    A = a.transpose(0, 2, 1)
    G = A@a
    pen = .03*G.diagonal(axis1=1, axis2=2) + ((1.5/info+.001)*power)[:, None]
    diag = pen[:, :, None]*np.eye(F.shape[1])
    # For white noise, all but the first band telescope to last - running mean.
    dx = np.diff(x)
    dev = x-x.mean()
    prior = -min(1., (dx@dx)/(2*(dev@dev)+EPS**2))
    rhs = pen*prior
    rhs[:, 0] = 0
    beta = np.linalg.solve(G+diag, A@d[:, :, None]+rhs[:, :, None])
    if not sparse:
        # One reweighting step towards absolute loss.
        e = abs(d-(a@beta)[:, :, 0])
        w = np.minimum(1., (.5*e.mean(1, keepdims=True)+EPS)/(e+EPS))
        aw = A*w[:, None, :]
        weight = w.mean(1)[:, None, None]
        beta = np.linalg.solve(aw@a+weight*diag, aw@d[:, :, None]+weight*rhs[:, :, None])
    beta = np.clip(beta[:, :, 0], -1.15, .35)
    e = d-(a@beta[:, :, None])[:, :, 0]
    loc = x[-1] + beta@F[-1]
    i = np.maximum(0, np.searchsorted(grid, ahead)-1)
    j = np.minimum(i+1, len(grid)-1)
    t = np.clip((ahead-grid[i])/np.maximum(1, grid[j]-grid[i]), 0, 1)
    if sparse:
        y = x[dst]+S[dst]
        near = np.array([i, j])
        q = sparse_q(y, y-e, loc[near]+S[n:], near)
        # A rare but predictable peak can be narrower than the smallest bin.
        uncertain = (e*e).mean(1)
        gain = np.maximum(0, 1-4*uncertain/(y.var(1)+EPS**2))
        if gain.any():
            offset = np.sort(e)[:, np.ceil(U*e.shape[1]).astype(int)-1]
            sharp = (loc[near]+S[n:])[:, :, None]+offset[near]
            q += gain[near, None]*(sharp-q)
        return q[0].T*(1-t)+q[1].T*t

    if scale is None:
        errors = np.sort(e)
        m = e.shape[1]//2
        med = .5*(errors[:, m]+errors[:, (e.shape[1]-1)//2])
        errors -= med[:, None]
        e = errors
    else:
        med = np.median(e, axis=1)
        e -= med[:, None]
        errors = np.sort(e/scale[dst])
    center = loc + med*info/(info+4)
    norm = 1.25*np.mean(abs(e), axis=1)
    u = np.clip(U*idx.shape[1]-.5, 0, idx.shape[1]-1)
    l = u.astype(int)
    spread = errors[:, l]*(1-u+l) + errors[:, np.ceil(u).astype(int)]*(u-l)
    # Allow for estimating location and slopes from the same history.
    widen = np.sqrt(1+F.shape[1]/(info+8))
    q = center + widen*(info*spread.T + 8*norm*Z[:, None])/(info+8)
    result = q[:, i]*(1-t)+q[:, j]*t
    excess = np.maximum(0, ahead-end)
    if excess[-1]:
        # Continue coherent drift with damping, and extrapolate width sublinearly.
        t = np.arange(n)-(n-1)/2
        b = (t@x)/(t@t)
        fit = (t*b)@(t*b)/(np.sum((x-x.mean())**2)+EPS**2)
        result += b*fit*(n/3)*(-np.expm1(-3*excess/n))
        growth = np.clip(1-(q[-1,0]-q[0,0])/(q[-1,-1]-q[0,-1]+EPS), 0, 1)
        result += (q[:, -1:]-q[4,-1])*growth*(np.sqrt(1+excess/end)-1)
    if scale is not None:
        local = local*scale[n:]
    return result[4]+S[n:] + (result-result[4])*local


def adjust(x, ok, ahead):
    # In a short terminal region check for an abrupt and sustained level jump.
    n = len(x)
    w = min(n//3, int(2*np.sqrt(n)))
    d = np.diff(x)
    amp = abs(d)
    noise = amp.sum()/(ok.sum()-1)
    j = n-w+np.argmax(amp[-w:])
    jump = d[j-1]
    if abs(jump) > 6*noise and ok[j-1] and ok[j]:
        amp[j-1] = noise
        before = np.median(x[j-w:j])
        after = np.median(x[j:])
        if j == n-1:
            x[j] = before+np.clip(after-before, -3*noise, 3*noise)
        elif (after-before)*np.sign(jump) > .5*abs(jump):
            x[:j] += after-before
    # Let local volatility affect near horizons most.
    recent = (amp[-w:].sum()/(noise+EPS)+16)/(ok[-w:].sum()+16)
    return 1+(np.clip(recent, .35, 3)-1)*w/(w+ahead)


def predict(y, H, m, freq):
    """Return the nine marginal deciles at horizons 1 through H."""
    y = np.asarray(y, dtype=float)[-8192:]
    ix = np.flatnonzero(np.isfinite(y))
    v = y[ix]
    if len(v) < 2 or v.max() == v.min():
        return np.full((9, H), v[0] if len(v) else 0.)
    gap = len(y)-1-ix[-1]
    ix -= ix[0]
    n = int(ix[-1])+1
    full = len(ix) == n
    ok = np.zeros(n, bool)
    ok[ix] = True
    ahead = gap+np.arange(1, H+1)
    nonneg = v.min() >= 0
    sparse = nonneg and np.mean(v == 0) >= .2
    integer = nonneg and np.all(v == np.floor(v))
    with np.errstate(all='ignore'):
        mag = abs(v[v != 0])
        unit = np.partition(mag, (len(mag)-1)//2)[(len(mag)-1)//2]
        z = np.clip(v/unit, -1e6, 1e6)
        if nonneg:
            z = np.arcsinh(z)
        mid = 0.
        if not sparse:
            mid = np.median(z)
            dev = abs(z-mid)
            k = int(.97*(len(v)-1))
            limit = 4*np.partition(dev, k)[k]
            if limit:
                z = np.clip(z, mid-limit, mid+limit)
            elif len(v) > 2 and np.count_nonzero(dev) == 1:
                return np.full((9, H), v[dev == 0][0])
            z -= mid
        t = np.arange(n)
        x = z.copy() if full else np.interp(t, ix, z)
        S = np.zeros(n+H)
        pos = np.concatenate((t-n, ahead-1))
        ps = periods(x, m, freq)
        strength = 0
        for p in ps:
            a = season(x, ok, p, full)
            if a.any():
                S += a[pos%p]
                x = z-S[:n] if full else np.interp(t, ix, z-S[ix])
                if a@a/p > strength:
                    dominant = p
                    strength = a@a/p
        scale = None
        local = adjust(x, ok, ahead) if not sparse and len(v) >= 12 else 1
        if strength and not sparse:
            p = dominant
            d = np.abs(np.diff(x, prepend=x[0]))*ok
            phase = pos[:n]%p
            noise = np.bincount(phase, d)
            count = np.bincount(phase, ok.astype(float))
            avg = d.sum()/ok.sum()
            if avg > EPS:
                ratio = (noise/avg+8)/(count+8)
                scale = np.clip(ratio[pos%p], .35, 3)
        q = direct(x, ok, S, ahead, sparse, scale, local) if len(v) >= 5 else None
        if q is None:
            if sparse:
                vals = np.sort(v)[np.ceil(U*len(v)).astype(int)-1]
                return np.repeat(vals[:, None], H, axis=1)
            change = abs(np.diff(z))/np.sqrt(np.diff(ix))
            q = z[-1] + Z[:, None]*1.25*change.mean()*np.sqrt(ahead)
        span = np.ptp(z)
        q = np.clip(q, z.min()-span, z.max()+(min(span, .7) if nonneg else span))
        q += mid
        if nonneg:
            q = np.sinh(np.maximum(0, q))
        q *= unit
        if integer:
            q = np.rint(q)
        return np.maximum.accumulate(np.nan_to_num(q), axis=0)
