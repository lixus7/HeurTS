import numpy as np


def _sum(z):
    out = np.empty(len(z)+1)
    out[0] = 0.
    np.cumsum(z, out=out[1:])
    return out


def _periods(x, m, freq):
    # Lags with a dip in the variogram, in levels or first differences.
    n = len(x)
    f = str(freq).lower().split('-')[0]
    u = f.lstrip('0123456789')
    step = int(f[:len(f)-len(u)] or 1) or 1
    d = {'h':24, 't':1440, 'min':1440, 's':86400, 'd':1}.get(u, 0)
    cal = [d, 7*d, 365*d] if d else {
        'b':[5], 'w':[52], 'm':[12], 'me':[12], 'ms':[12],
        'q':[4], 'qe':[4], 'qs':[4]}.get(u, [])
    if u == 'ms' and str(freq).endswith('ms'):
        cal = []
    known = {p//step for p in cal if p % step == 0}
    known.add(m)
    L = max([n//3] + [p for p in known if 1 < p <= 3*n//4])
    k = np.arange(L+1)
    size = 1 << (n+L).bit_length()

    left = np.maximum(1, k-k//4-1)
    right = np.minimum(L+1, k+k//4+2)

    def score(z, c):
        ss = _sum(z*z)
        v = (ss[-1]-ss[k]+ss[n-k]-2*c).clip(0)/(n-k)
        u = _sum(v)
        ref = (u[right]-u[left])/(right-left)
        return 1-v/(ref+1e-20) if ss[-1] > 1e-16 else np.zeros_like(v)

    z = x-x.mean()
    F = np.fft.rfft(z, size)
    c = np.fft.irfft(F.real**2+F.imag**2, size)[:L+2]
    a = score(z, c[:-1])
    # Autocovariance of increments from that of levels, with boundary terms.
    d = np.empty(n)
    d[0] = 0
    d[1:] = np.diff(z)
    cd = np.empty(L+1)
    cd[0] = d@d
    cd[1:] = 2*c[1:-1]-c[:-2]-c[2:]-z[0]*d[1:L+1]+z[-1]*d[:-L-1:-1]
    b = score(d, cd)
    s = np.maximum(a, .7*b) - 3/np.sqrt(n-k)
    s[k > n//3] = -2.
    for p in known:
        if 2 <= p <= L:
            s[p] = max(a[p], .7*b[p]) + (.16 if p == m else .1)
    s[:2] = -2.
    found = []
    for _ in range(2):
        p = int(np.argmax(s))
        if s[p] < .09:
            break
        found.append(p)
        s[np.abs(k-p) <= p//10] = -2.
        s[k % p == 0] -= .25
    return found


def _forecast(x, valid, H, gap, periods, atom):
    n = len(x)
    # Group similar leads. Model the first two steps separately.
    end = min(H+gap, n//4)
    dates = np.flatnonzero(valid)
    floor = max(4, n//6, n-4096, dates[1])
    edges = [1, 2, 3]
    while edges[-1] <= end:
        edges.append(2*edges[-1])
    lo = np.array(edges[:-1])
    hi = np.minimum(edges[1:], end+1)-1
    hi = hi[lo <= end]
    first = np.searchsorted(dates, floor+hi)
    B = np.count_nonzero(first <= len(dates)-6)
    if not B:
        return np.broadcast_to(np.quantile(x[valid], np.arange(1, 10)/10)[:, None], (9, H))

    # B lead groups, N examples per group, D regression features.
    N = min(256, 4*(len(dates)//2))
    i = np.arange(N)
    size = (len(dates)-first[:B, None])
    # Two irrational rotations avoid locking to a fixed phase of the series.
    jitter = (i+1)*(2**.5-1) % 1
    j = dates[-np.ceil((i+jitter)*size/N).astype(int)]
    lead = lo[:B, None]+((i*((5**.5-1)/2) % 1)*(hi[:B]-lo[:B]+1)[:, None]).astype(int)
    centers = lead.mean(axis=1)
    if len(dates) < n:
        # An interpolated gap must close before the forecast origin.
        prev = np.maximum.accumulate(np.arange(n)*valid)
        lead = j-prev[j-lead]
    future = np.arange(gap+1, gap+H+1)
    t = np.concatenate(((j-lead).ravel(), np.full(H, n-1)))
    h = np.concatenate((lead.ravel(), future))

    # Causal trailing averages for every forecast origin.
    def avg(c, w, r=t+1):
        l = np.maximum(r-w, 0)
        return (c[r]-c[l])/(r-l)

    y = _sum(x)
    dx = np.diff(x, prepend=x[0])
    ad = _sum(abs(dx))
    base = x[t]
    X = [dx[t], dx[t-1]]
    spans = [1, 2]
    last = base
    for w in (4, 16, 64, 256, n):
        w = min(w, n)
        a = avg(y, w)
        X.append(a-last)
        spans.append(w)
        last = a
        if w == n:
            break

    # Slope of two adjacent blocks, aligned to complete seasons if possible.
    p = periods[0] if periods else 1
    w = np.minimum((t+1)//2, np.maximum(4, (h+p-1)//p*p))
    X.append((avg(y, w)-avg(y, w, t+1-w))*(h/w).clip(max=2))
    spans.append(n)
    # The first two mean increments telescope to the 16-step deviation.
    V = [avg(ad, 16), avg(ad, 128), abs(X[2]+X[3])]
    for p in periods:
        r = np.maximum(0, t-(-h % p))
        ok = t >= p-1
        count = np.maximum((t+1)//p, 1)

        def table(z):
            # Prefix sums along each residue class.
            C = np.zeros(((n+p-1)//p+1)*p)
            C[p:p+n] = z
            C = C.reshape(-1, p)
            np.cumsum(C, axis=0, out=C)
            return C.ravel()

        C = table(x)

        def phase(C, at, k):
            return (C[at+p]-C[at+p-k*p])/k

        recent = np.minimum(count, 4)
        past = np.minimum(count, 32)
        a = phase(C, r, recent)
        X.extend([ok*(x[r]-base), ok*(a-avg(y, recent*p)),
                  ok*(phase(C, r, past)-avg(y, past*p)),
                  ok*(a-phase(C, t, recent))])
        spans.extend([p]*4)
        if p >= 16:
            # A local phase average tolerates timing jitter and few repeats.
            half = min(4, p//16)
            smooth = avg(y, 2*half+1, np.arange(1, n+1))
            at = np.maximum(0, t-(-(h+half) % p))
            X.append(ok*(phase(table(smooth), at, recent)-avg(y, recent*p)))
            spans.append(p)
        activity = abs(x-np.roll(x, p))
        activity[:p] = abs(dx[:p])
        V.append(np.where(ok, phase(table(activity), r, np.minimum(count, 16)), V[0]))

    X = np.array(X)
    spans = np.array(spans)
    V = np.array(V)
    A = X[:, :-H].reshape(len(X), B, N).transpose(1, 0, 2)
    x0 = base[:-H].reshape(B, N)
    b = x[j]-x0

    # Shrink uncertain long-lag coefficients towards persistence.
    weight = 1 + (j-lead)/n
    length = min(n, 4096)*len(dates)/n
    penalty = .003+(3+np.minimum(spans, centers[:, None]))/length
    initial = (b*b).mean(1, keepdims=True)
    noise = initial

    def dot(M, v):
        return (M @ v[..., None])[..., 0]

    def solve(G, rhs, reg):
        k = np.arange(G.shape[-1])
        G[..., k, k] += reg+1e-10*(1+G[..., k, k])
        return np.linalg.solve(G, rhs[..., None])[..., 0]

    def gram(W, A):
        return W @ A.swapaxes(-1, -2)

    def ridge(G):
        diag = G.diagonal(axis1=-2, axis2=-1)
        return penalty*noise*(diag/(initial+1e-12)+weight.sum(1, keepdims=True))

    W = A*weight[:, None, :]
    G = gram(W, A)
    coef = solve(G, dot(W, b), ridge(G))
    err = b-dot(A.swapaxes(1, 2), coef)
    limit = 2*abs(err).mean(1, keepdims=True)+1e-10
    weight *= limit/np.maximum(abs(err), limit)
    noise = (weight*err**2).sum(1, keepdims=True)/weight.sum(1, keepdims=True)

    # Reuse the four block sums for full and held-out fits.
    D = len(X)
    blocks = A.reshape(B, D, 4, -1).swapaxes(1, 2)
    W = blocks*weight.reshape(B, 4, 1, -1)
    G4 = gram(W, blocks)
    rhs4 = dot(W, b.reshape(B, 4, -1))
    G, rhs = G4.sum(1), rhs4.sum(1)
    reg = ridge(G)
    out = solve(G[:, None]-G4, rhs[:, None]-rhs4, .75*reg[:, None])
    coefs = solve(G, rhs, reg)
    cv = dot(blocks.swapaxes(-1, -2), out).reshape(B, N)
    fitted = dot(A.swapaxes(1, 2), coefs)
    mu = x0+.75*cv+.25*fitted
    err = x[j]-mu

    # Conditional residual scale from recent and seasonal activity.
    Z = np.concatenate((V[:, :-H].reshape(len(V), B, N), mu[None], abs(mu)[None]))
    Z = Z.transpose(1, 0, 2)
    zm = Z.mean(2)
    Z -= zm[:, :, None]
    ae = abs(err)
    scale = ae.mean(1, keepdims=True)+1e-10
    G = Z@Z.transpose(0, 2, 1)
    reg = (.2+4*centers[:, None]/length)*G.diagonal(axis1=1, axis2=2)
    beta = solve(G, dot(Z, np.minimum(ae, 4*scale)), reg)/scale
    intercept = 1-(beta*zm).sum(1)
    factor = (1+dot(Z.transpose(0, 2, 1), beta)).clip(.25, 4)
    scales = np.concatenate((intercept[:, None], beta), axis=1)
    q = (N-1)*np.arange(1, 10)/10
    u = q.astype(int)
    errors = np.sort(err/factor, axis=1)
    tails = errors[:, u]*(1-(q-u))+errors[:, u+1]*(q-u)

    # Interpolate entire laws, including the regression coefficients.
    z = np.interp(future, centers, np.arange(B))
    l = z.astype(int)
    r = np.minimum(l+1, B-1)

    def blend(rows):
        return rows[l].T*(1-(z-l))+rows[r].T*(z-l)

    point = base[-H:]+(X[:, -H:]*blend(coefs)).sum(0)
    features = np.vstack((np.ones(H), V[:, -H:], point, abs(point)))
    factor = (features*blend(scales)).sum(0).clip(.25, 4)
    quantiles = blend(tails)
    if B >= 3 and future[-1] > centers[-1]:
        # Beyond observed leads, allow at most diffusive growth of the spread.
        width = tails[:, -1]-tails[:, 0]+1e-10
        power = np.log(width[-1]/width[-3])/np.log(centers[-1]/centers[-3])
        growth = ((future/centers[-1])**power.clip(0, .5)).clip(1, 2)
        quantiles = quantiles[4]+growth*(quantiles-quantiles[4])
    pred = point+factor*quantiles
    if atom:
        # Estimate the probability of zero in four strata of fitted location.
        bound = x.min() if atom > 0 else x.max()
        order = (atom*mu).argsort(1)

        def strata(a):
            return np.take_along_axis(a, order, axis=1).reshape(B, 4, -1).mean(2)

        levels = strata(atom*mu)
        mass = strata(x[j] == bound)
        prob = np.array([np.interp(atom*point, level, rate)
                         for level, rate in zip(levels, mass)])
        ii = np.arange(H)
        prob = prob[l, ii]*(1-(z-l))+prob[r, ii]*(z-l)
        rank = np.arange(1, 10)[:, None]/10
        pred[(rank if atom > 0 else 1-rank) <= prob] = bound
    return pred


def predict(y, H, m, freq):
    """Estimate deciles at each forecast lead using only the supplied history."""
    H = int(H)
    y = np.asarray(y, dtype=float)[-8192:]
    obs = np.flatnonzero(np.isfinite(y))
    if not H or not obs.size:
        return np.zeros((9, H))
    values = np.sort(y[obs])
    n = len(values)
    if values[0] == values[-1]:
        return np.full((9, H), values[0])
    gap = len(y)-1-obs[-1]
    y = y[obs[0]:obs[-1]+1]
    valid = np.isfinite(y)
    with np.errstate(all='ignore'):
        k = max(int(n>=10), n//40)
        if k and values[1] == values[-2]:
            return np.full((9, H), values[n//2])
        unit = max(abs(values[k]), abs(values[-k-1]))
        if not unit:
            unit = max(abs(values[0]), abs(values[-1]))
        v = (values/unit).clip(-8, 8)
        mid = v[n//2]
        width = v[-1-k]-v[k] or v[-1]-v[0]
        if not width:
            return np.full((9, H), values[n//2])
        low, high = (v[[0, -1]]-mid)/width
        low, high = max(low, -3), min(high, 3)
        x = ((y/unit-mid)/width).clip(low, high)
        # A softened log for one-sided, right-skewed magnitudes.
        sign = int(values[0]>=0)-int(values[-1]<=0)
        atom = 0
        scale = None
        if sign:
            magnitudes = v if sign > 0 else -v[::-1]
            if magnitudes[n//10] == 0:
                atom = sign
            elif magnitudes[-1-n//10] > 2*abs(mid):
                offset = max(abs(mid), width/40)
                # Center at the original median so the inverse is accurate.
                scale = (offset+abs(mid))/width
                x = sign*np.log1p(sign*x/scale)
                log_low, log_high = sign*np.log1p(sign*np.array([low, high])/scale)
        if not valid.all():
            x = np.interp(np.arange(len(x)), np.flatnonzero(valid), x[valid])
        periods = _periods(x, int(m), freq) if n>=16 else []
        pred = _forecast(x, valid, H, gap, periods, atom)
        if scale is not None:
            pred = sign*scale*np.expm1(sign*pred.clip(log_low-1, log_high+1))
        pred = pred.clip(low-1, high+1)*width+mid
        if values[0] >= 0:
            pred = pred.clip(min=0)
        if values[-1] <= 0:
            pred = pred.clip(max=0)
        result = np.nan_to_num(pred*unit, nan=values[n//2])
        if n >= 10 and np.all(values == np.rint(values)):
            result = np.rint(result)
        return np.maximum.accumulate(result, axis=0)
