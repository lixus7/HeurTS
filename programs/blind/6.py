"""Direct multi-horizon forecasts with empirical predictive quantiles."""
import numpy as np


_Q = np.arange(1, 10) / 10


def _periods(m, freq, n):
    s = str(freq).upper().split('-')[0]
    unit = s.lstrip("0123456789")
    step = int(s[:len(s)-len(unit)] or 1) or 1
    sec = {"S": 1, "T": 60, "MIN": 60, "H": 3600}.get(unit)
    if sec:
        day = 86400 / (step * sec)
        lags = [day, day * 7, day / 24]
    else:
        lags = {"D": [7, 365], "B": [5, 260], "W": [52],
                "M": [12], "MS": [12], "ME": [12], "Q": [4],
                "QS": [4], "QE": [4]}.get(unit, [])
        lags = [p / step for p in lags]
    return sorted({int(p) for p in [m] + lags if 2 <= p <= n//2 and p == int(p)})


def _cycle(z, p):
    # Align complete cycles at the right edge. Remove level and secular drift.
    # Limit the influence of stale cycles. At 32 repeats the standard error
    # of an independent phase mean is below one fifth of its phase SD.
    c = min(len(z)//p, 32)
    a = z[-c*p:].reshape(c, p)
    level = a.mean(1)
    drift = (level[-1] - level[0]) / (c-1)
    a = a - level[:, None] - drift * ((np.arange(p) - (p-1)/2) / p)

    def shrink(v):
        # Two noise powers protect against chance agreement across phases.
        pattern = v.mean(0)
        power = pattern @ pattern
        noise = ((v - pattern)**2).sum() / (c * (c-1))
        return pattern * max(0., 1 - 2 * noise / (power + 1e-24))

    if p < 24:
        return shrink(a)
    # Separate smooth daily/annual variation from individual phase effects.
    r = p // 24
    u = np.concatenate((a[:, -r-1:], a, a[:, :r]), axis=1).cumsum(1)
    low = (u[:, 2*r+1:] - u[:, :-2*r-1]) / (2*r+1)
    return shrink(low) + shrink(a-low)


def _extra_period(z):
    # Only accept strong recurrences of changes, away from lag zero.
    n = len(z)
    if n < 32:
        return 0
    d = np.diff(z)
    # Pad to a power of two for fast linear (non-circular) autocorrelation.
    fft = np.fft.rfft(d - d.mean(), 1 << (2*n-1).bit_length())
    ac = np.fft.irfft(abs(fft)**2)[:n//5+1]
    p = 2 + ac[2:].argmax()
    return int(p) if ac[p] > max(0.5*ac[0], ac[p//2]) else 0


def _features(z, periods):
    n = len(z)
    pre = np.empty(n+1)
    pre[0] = 0
    np.cumsum(z, out=pre[1:])
    end = np.arange(1, n+1)
    sizes = 2**np.arange(max(2, (n//3).bit_length()))
    means = np.empty((len(sizes), n))
    for i, w in enumerate(sizes):
        means[i, :w] = pre[1:w+1]/end[:w]
        means[i, w:] = (pre[w+1:]-pre[1:-w])/w
    x = means[:-1] - means[1:]
    # Prior for a local level observed with noise, inferred from the variogram.
    lag = min(16, n//4)
    ratio = np.abs(z[lag:] - z[:-lag]).mean() / (np.abs(np.diff(z)).mean()+1e-12)
    f = np.clip((ratio**2-1)/(lag-1), 0., 1.)
    w = sizes[:-1]
    # Across w steps random-walk variance grows as w and averaging reduces
    # observation variance by w, hence the w squared multiplier on the odds.
    prior = w*w*f / (1-f+w*w*f)
    # Phase-wise prefix sums permit arbitrary forecast origins without lookahead.
    def design(t, j):
        rows = [x.T[t].T]
        end = t+1
        total = pre[end]
        for p in periods:
            last = t - (t-j) % p
            # A partial cycle has no usable phase contrast.
            rows.append((z[last]-(total-pre[end-p])/p)*(end >= p))
            if 4*p <= n:
                count = np.minimum(end//p, 8)
                span = p*count
                sums = np.zeros(n+p+(-n)%p)
                sums[p:p+n] = z
                blocks = sums.reshape(-1, p)
                np.cumsum(blocks, axis=0, out=blocks)
                phase = sums[p+last] - sums[p+last-span]
                block_mean = (total-pre[end-span])/p
                rows.append((phase-block_mean)/np.maximum(1, count))
        return np.vstack(rows)

    cycles = [p for p in periods for _ in range(1 + int(4*p <= n))]
    prior = np.concatenate((prior, np.zeros(len(cycles))))
    scales = np.concatenate((w, cycles))
    return design, means[-1], prior, scales, f


def _regress(x, y, prior, penalty, sparse):
    # Solve all lead groups together. The prior is in units of level contrasts.
    err = y - prior @ x
    a = np.abs(err).mean(1, keepdims=True) + 1e-10
    # A diagonal floor also protects the solve for duplicate seasonal rows.
    ridge = penalty * a*a + 1e-10
    weights = np.ones_like(err)
    d = np.arange(len(prior))
    steps = 1 if sparse else 3
    for step in range(steps):
        wx = x * weights[:, None, :]
        mat = wx @ x.swapaxes(1, 2)
        mat[:, d, d] += ridge
        beta = np.linalg.solve(mat, wx @ err[:, :, None])
        resid = err - (beta.swapaxes(1, 2) @ x)[:, 0]
        if step+1 < steps:
            weights = a / (np.abs(resid) + 0.2*a)
    return prior + beta[:, :, 0], resid


def _deciles(y):
    # Median-unbiased plotting positions along the last axis.
    n = y.shape[-1]
    pos = np.clip((n + 1/3)*_Q - 2/3, 0, n-1)
    v = np.sort(y, axis=-1)
    i = pos.astype(int)
    return v[..., i] + (pos-i)*(v[..., np.minimum(i+1, n-1)] - v[..., i])


def _quantiles(y, resid, loc, sparse, stretch):
    k = y.shape[1]
    # Overlapping horizons can leave very few independent errors.
    e = resid - resid.mean(1, keepdims=True)
    rho = (e[:, 1:]*e[:, :-1]).sum(1) / ((e*e).sum(1) + 1e-24)
    rho = np.maximum(0., rho)
    eff = np.maximum(1., k*(1-rho)/(1+rho))
    q = _deciles(resid)
    if k >= 64:
        recent = _deciles(resid[:, -max(32, k//4):])
        q += np.minimum(0.5, eff[:, None]/128)*(recent-q)
    center = loc + (q[:, 4]*eff/(eff+4))[:, None]
    scale = np.sqrt(1 + 1/eff[:, None])*stretch
    if k >= 128 or sparse:
        # Group by fitted location. Shrink bin-specific dispersion estimates
        # by removing sampling noise from the between-bin variance.
        groups = max(1, k//64)
        fitted = y-resid
        ids = fitted.argsort()[:, :k//groups*groups]
        shape = (len(y), groups, -1)
        knots = np.take_along_axis(fitted, ids, 1).reshape(shape).mean(2)
        dev = np.abs(resid - q[:, 4:5])
        bins = np.take_along_axis(dev, ids, 1).reshape(shape)
        levels = bins.mean(2)
        overall = levels.mean(1, keepdims=True)
        noise = bins.var(2).mean(1) * groups / eff
        gain = np.maximum(0., 1 - 2*noise/(levels.var(1)+1e-24))
        factor = 1 + gain[:, None]*(levels-overall)/(overall+1e-12)
        for i in range(len(y)):
            scale[i] *= np.interp(loc[i], knots[i], factor[i])
    pred = center[:, None] + (q-q[:, 4:5])[:, :, None]*scale[:, None]
    if sparse:
        # Keep the atom at zero unless the signal is already well determined.
        vals = _deciles(np.take_along_axis(y, ids, 1).reshape(shape))
        for i in range(len(y)):
            if 2*np.abs(resid[i]).mean() >= np.abs(y[i]-y[i].mean()).mean():
                for j in range(9):
                    pred[i, j] = np.interp(loc[i], knots[i], vals[i, :, j])
    return pred


def _forecast(z, good, h, periods, sparse):
    n = len(z)
    idx = np.arange(n+h[-1])
    fixed = np.zeros(len(idx))
    for p in periods:
        pattern = _cycle(z, p)[(idx-n) % p]
        fixed += pattern
        z -= pattern[:n]
    p = _extra_period(z)
    if p and p not in periods:
        periods.append(p)
        pattern = _cycle(z, p)[(idx-n) % p]
        fixed += pattern
        z -= pattern[:n]

    # Shrink the global slope by the fraction of variation it explains.
    time = idx - (n-1)/2
    past = time[:n]
    slope = (past @ z) / (past @ past)
    strength = min(1., slope*slope * (past @ past) / (n*z.var()+1e-24))
    slope *= strength
    time[n:] = past[-1] + n * np.log1p((time[n:]-past[-1])/n)
    fixed += slope*time
    z -= slope*past
    design, base, prior, scales, persistence = _features(z, periods)
    future = n-1+h
    offset = base[-1] + fixed[future]
    cap = min(n//4, h[-1])
    anchors = [1]
    while anchors[-1] < cap:
        anchors.append(min(cap, 3*anchors[-1]))
    # Deterministic stratified targets with jittered leads to cover all phases.
    a = np.asarray(anchors)[:, None]
    targets = np.flatnonzero(good)
    start = np.minimum(np.searchsorted(targets, a + n//16), len(targets)-4)
    count = len(targets)-start
    k = min(count.min(), 512)
    r = np.arange(k)
    # Golden ratio and sqrt(2) fractional parts avoid a fixed calendar stride.
    j = targets[(start + (r + (r*0.618033989+a*0.414213562) % 1)*count/k).astype(int)]
    lead = np.maximum(1, np.rint(a*(0.5 + r*0.414213562 % 1)).astype(int))
    t = np.maximum(0, j-lead)
    all_x = design(np.concatenate((t.ravel(), np.full_like(h, n-1))),
                   np.concatenate((j.ravel(), future)))
    x = all_x[:, :t.size].reshape(-1, len(a), k).swapaxes(0, 1)
    test = all_x[:, t.size:]
    # Four prior observations plus an allowance for overlap in both directions.
    penalty = 4 + 2*np.minimum(scales, a)*k/count
    beta, resid = _regress(x, z[j]-base[t], prior, penalty, sparse)
    loc = offset + beta @ test
    stretch = np.sqrt(1+len(prior)/k) * np.maximum(1., h/cap)**(0.5*persistence)
    pred = _quantiles(z[j]+fixed[j], resid, loc, sparse, stretch)
    # Piecewise linear interpolation in log horizon.
    coord = np.interp(np.log(h), np.log(anchors), np.arange(len(a)))
    weights = np.maximum(0., 1 - np.abs(coord - np.arange(len(a))[:, None]))
    return np.einsum("ah,aqh->qh", weights, pred)


def predict(y, H, m, freq):
    """Return nine increasing marginal deciles, one column per future step."""
    y = np.asarray(y, dtype=float)[-8192:]
    H = int(H)
    valid = np.flatnonzero(np.isfinite(y))
    if not len(valid) or H == 0:
        return np.zeros((9, H))
    v = y[valid]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    h = np.arange(1, H+1) + len(y)-1-valid[-1]
    valid = valid-valid[0]
    n = valid[-1].item()+1
    good = np.zeros(n, bool)
    good[valid] = True
    with np.errstate(all='ignore'):
        # Bound rare extreme values before computing means or differences.
        sign = -1 if v.max() <= 0 else 1
        v = v * sign
        positive = v.min() >= 0
        unit = np.abs(v)
        rank = max(1, len(v)//200)
        scale = np.partition(unit, -rank-1)[-rank-1] or unit.max()
        u = np.clip(v/scale, -8., 8.)
        center = np.median(u)
        dev = np.abs(u-center)
        radius = np.partition(dev, -rank-1)[-rank-1] or dev.max()
        if not radius:
            return np.full((9, H), v[-1]*sign)
        u = np.clip(u, center-8*radius, center+8*radius)
        sparse = positive and np.mean(v == 0) >= 0.1
        pivot = 0.
        if positive and u.max() > 2*u.min():
            pivot = max(np.median(u[u>0]), 1e-6)
            u = np.arcsinh(u/pivot)
        low, high = u.min(), u.max()
        if low == high:
            return np.full((9, H), v[-1]*sign)
        z = (u-low)/(high-low)
        if len(v) < n:
            z = np.interp(np.arange(n), valid, z)
        if len(v) < 8:
            pred = _deciles(z[good])[:, None] * np.ones(H)
        else:
            pred = _forecast(z, good, h, _periods(m, freq, n), sparse)
        pred = np.clip(pred, -1., 2.)*(high-low) + low
        if pivot:
            pred = pivot*np.sinh(pred)
        if positive:
            pred = np.maximum(0., pred)
        pred = np.clip(pred, -16., 16.) * scale
        if positive and np.all(v == np.rint(v)):
            pred = np.rint(pred)
        if sign < 0:
            pred = -pred[::-1]
        return np.maximum.accumulate(np.nan_to_num(pred, copy=False), axis=0)
