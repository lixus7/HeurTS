"""Direct multi-horizon forecasts with empirical error distributions."""
import numpy as np


_Q = np.arange(1, 10) / 10


def _periods(x, m, freq):
    """Rank calendar periods and sharp autocorrelation peaks after detrending."""
    n = x.size
    stop = 3 * n // 4
    if stop < 2:
        return []
    f = str(freq).upper().split('-')[0]
    num = f[:len(f) - len(f.lstrip('0123456789'))]
    unit = f[len(num):]
    step = max(1, int(num or 1))
    if unit in ('S', 'SEC', 'T', 'MIN', 'H'):
        day = {'S': 86400, 'SEC': 86400, 'T': 1440, 'MIN': 1440, 'H': 24}[unit]
        cal = [day, 7 * day]
    elif unit in ('D', 'B'):
        cal = [7, 365] if unit == 'D' else [5, 261]
    elif unit.startswith('W'):
        cal = [52]
    elif unit.startswith('M'):
        cal = [12]
    elif unit.startswith('Q'):
        cal = [4]
    else:
        cal = []
    known = {round(p / step) for p in cal}
    known.add(int(m))
    known = {p for p in known if 2 <= p <= stop}

    # A symmetric local mean suppresses spurious correlation due to drift.
    i = np.arange(n)
    r = round(np.sqrt(n))
    lo, hi = np.maximum(i - r, 0), np.minimum(i + r + 1, n)
    c = np.r_[0., np.cumsum(x)]
    z = x - (c[hi] - c[lo]) / (hi - lo)
    spec = np.fft.rfft(z, 1 << (2 * n - 1).bit_length())
    dots = np.fft.irfft(spec.real**2 + spec.imag**2)
    v = np.r_[0., np.cumsum(z*z)]
    lag = np.arange(stop + 1)
    ac = 2 * dots[lag] / (v[n-lag] + v[n] - v[lag] + 1e-14)
    # Reward contrast against nearby lags as well as absolute correlation.
    radius = np.maximum(1, lag // 3)
    left, right = np.maximum(lag-radius, 0), np.minimum(stop+1, lag+radius+1)
    sums = np.r_[0., np.cumsum(ac)]
    score = ac - .65 * (sums[right] - sums[left]) / (right - left)
    # A wide, smooth cycle can disappear under the local detrending above.
    # Differencing across opposite phases retains the fundamental.
    for p in known:
        if 2*r < p <= n//2:
            half = p//2
            z = x[half:] - x[:-half]
            z -= z.mean()
            a, b = z[p:], z[:-p]
            rho = 2 * (a @ b) / (a @ a + b @ b + 1e-14)
            ac[p] = max(ac[p], rho)
            score[p] = max(score[p], .65*rho)
    peaks = np.flatnonzero((ac[2:stop] > ac[1:stop-1]) &
                           (ac[2:stop] >= ac[3:stop+1])) + 2
    unknown = peaks[(peaks <= n // 3) & (score[peaks] > .32 + 2 / np.sqrt(n))
                    & (ac[peaks] > .3)]
    candidates = known.union(unknown.tolist())
    ranked = sorted(candidates, key=lambda p: score[p] + .25 * (p in known)
                    + .1 * (p == m) - p / n, reverse=True)
    out = []
    for p in ranked:
        if p not in known and any(p % k == 0 or abs(p-k) <= k / 20 for k, _ in out):
            continue
        if p in known and p != m and ac[p] < .1 and score[p] < .1:
            continue
        out.append((p, float(np.clip(ac[p], 0, 1))))
        if len(out) == 3:
            break
    return out


def _features(x, t, h, d, periods):
    """Origin t only sees x[:t]. h is the lead, d the supported lead."""
    cs = np.r_[0., np.cumsum(x)]

    def mean(w):
        w = np.minimum(t, w)
        return (cs[t] - cs[t-w]) / w

    level = mean(2*d)
    last = x[t-1]
    short = mean(np.rint(np.sqrt(d)).astype(int) + 1)
    w = np.minimum(np.maximum(t//2, 1), 2*d)
    drift = (mean(w) - (cs[t-w] - cs[np.maximum(0, t-2*w)]) / w)
    drift *= np.minimum(d / w, 1.) * (t >= 2)
    features = [last - level, short - level, mean((d+1)//2) - level,
                mean(8*d) - level, cs[t] / t - level,
                last - x[np.maximum(t-2, 0)], last - mean(4), drift]
    s = periods[0][1] if periods else 0.
    prior = [.5*(1-s), .25*(1-s), 0., 0., 0., 0., 0., .4*(1-s)]

    for p, _ in periods:
        # Prefix sums along each phase, plus a sentinel for empty prefixes.
        table = np.zeros(((x.size + p-1)//p, p))
        table.ravel()[:x.size] = x
        acc = np.r_[table.cumsum(axis=0).ravel(), 0.]
        k = np.maximum(1, np.minimum(8, t//p))
        center = mean(k*p)
        j = t - p + (h-1) % p

        total = acc[np.maximum(j, -1)] - acc[np.maximum(j-k*p, -1)]
        avg = np.where(j >= 0, total/k - center, 0.)
        recent = mean(p)
        raw = np.where(j >= 0, x[np.maximum(j, 0)] - recent, 0.)
        ref = t-p-1
        count = np.maximum(1, np.minimum(8, (t-1)//p))
        prev = (acc[np.maximum(ref, -1)] - acc[np.maximum(ref-count*p, -1)])
        prev = np.where(ref >= 0, prev / count - center, 0.)
        features.extend([recent - level, avg, raw, prev])
        prior.extend([s, s, 0., 0.])
        s = 0.
        if p >= 16:
            r = max(1, round(p/64))
            left = np.maximum(0, np.maximum(t-p, j-r))
            right = np.maximum(left+1, np.minimum(t, j+r+1))
            prefix = np.r_[0., acc.cumsum()]
            near = (prefix[right] - prefix[left] -
                    prefix[np.maximum(right-k*p, 0)] + prefix[np.maximum(left-k*p, 0)])
            features.append(np.where(j >= 0, near / ((right-left)*k) - center, 0.))
            prior.append(0.)
    return level, np.column_stack(features), np.array(prior)


def _fit(X, y, prior, penalty):
    """Ridge with a forecast prior and iteratively reweighted absolute loss."""
    rhs = y - X @ prior
    err = rhs
    power = np.mean(rhs**2, axis=1)
    diag = np.mean(X*X, axis=1)
    XT = X.swapaxes(1, 2)
    for iteration in range(3):
        if iteration == 0:
            A = XT
            scale = power
        else:
            width = .35 * np.mean(abs(err), axis=1, keepdims=True) + 1e-10
            weight = width / np.maximum(abs(err), width)
            weight /= weight.mean(axis=1, keepdims=True)
            scale = np.mean(weight * err**2, axis=1)
            A = XT * weight[:, None, :]
        gram = A @ X
        variance = scale + .01*power + 1e-14
        j = np.arange(len(prior))
        gram[:, j, j] += X.shape[1] * penalty[:, None] * (variance[:, None] + .05*diag)
        change = np.linalg.solve(gram, A @ rhs[..., None])
        err = rhs - (X @ change)[..., 0]
    return prior + change[..., 0], err


def _deciles(rows):
    sorted_rows = np.sort(rows, axis=-1)
    index = _Q * (rows.shape[-1]-1)
    left = index.astype(int)
    return sorted_rows[..., left] + (index-left) * (sorted_rows[..., left+1]-sorted_rows[..., left])


def _quantiles(fitted, err, effective, count):
    """Pool residuals by predicted level, shrinking small bins to all levels."""
    bands, size = fitted.shape
    order = np.argsort(fitted, axis=1)
    ordered = np.take_along_axis(fitted, order, axis=1)
    centers = ordered.reshape(bands, 8, -1).mean(axis=2)
    pooled = _deciles(err)
    local = _deciles(np.take_along_axis(err, order, axis=1).reshape(bands, 8, -1))
    mix = effective / (effective + 128)
    # A ranking of nearly equal predictions conveys little about spread.
    absolute = abs(err - pooled[:, 4:5])
    noise = absolute.mean(axis=1) + 1e-10
    signal = centers[:, -1] - centers[:, 0]
    local_weight = mix * signal / (signal + noise)
    bias = pooled[:, 4] / (1 + effective / 12)
    q = pooled[:, None, :] + local_weight[:, None, None] * (local - pooled[:, None, :])
    # Partial adjustment for recent changes in the scale of the noise.
    ratio = (absolute[:, :size//5].mean(axis=1)+1e-10) / noise
    adjust = 1 + .5 * mix * (np.clip(ratio, .5, 2.) - 1)
    adjust *= 1 + 6 / (count + 20)
    q = q[:, :, 4:5] + (q - q[:, :, 4:5]) * adjust[:, None, None]
    q -= bias[:, None, None]
    return q, centers


def _forecast(x, observed, H, gap, periods):
    n = x.size
    lead = gap + np.arange(1, H+1)
    limit = min(H+gap, max(1, n//4))
    knots = np.geomspace(1, limit, 1 + int(np.ceil(np.log(limit)/np.log(3))))
    # Sample origins more densely near the end, and vary lead inside each band.
    size = 512
    i = np.arange(size) + .5
    u = (i / size)**1.5
    jitter = np.exp((i * ((np.sqrt(5)-1)/2) % 1 - .5) * np.log(3))
    h = 1 + np.rint((knots[:, None]-1) * jitter).astype(int)
    warm = max(2, n//6)
    lower = np.searchsorted(observed, warm + h - 1)
    pick = observed[-1 - (u * (len(observed) - lower)).astype(int)]
    t = pick + 1 - h
    if len(observed) != n:
        # Do not interpolate through a future observation at the origin.
        t = observed[np.searchsorted(observed, t)-1] + 1
        h = pick + 1 - t
    origins = np.r_[t.ravel(), np.full(H, n)]
    horizon = np.r_[h.ravel(), lead]
    level, X, prior = _features(x, origins, horizon, np.minimum(horizon, limit), periods)

    # Adjacent models interpolate on the log-lead scale.
    position = np.interp(np.log(lead), np.log(knots), np.arange(len(knots)))
    result = np.zeros((9, H))
    count = len(observed)
    effective = count / (1 + (knots - 1)/5)
    train = X[:-H].reshape(len(knots), size, -1)
    target = x[pick]
    beta, err = _fit(train, target - level[:-H].reshape(target.shape), prior, 2/effective)
    points = level[-H:] + beta @ X[-H:].T
    q, centers = _quantiles(target-err, err, effective, count)
    for b in range(len(knots)):
        weight = np.maximum(0., 1 - abs(position-b))
        test = weight > 0
        point = points[b, test]
        offset = np.array([np.interp(point, centers[b], row) for row in q[b].T])
        result[:, test] += weight[test] * (point + offset)

    if lead[-1] > limit:
        # Past the longest supported lead, allow subdiffusive broadening.
        widen = np.minimum(1.6, np.maximum(1., lead / limit)**.25)
        result = result[4] + (result - result[4]) * widen
    return result


def predict(y, H, m, freq):
    """Return deciles 0.1,...,0.9 as an array of shape (9, H)."""
    y = np.asarray(y, dtype=float)[-8192:]
    valid = np.flatnonzero(np.isfinite(y))
    if not valid.size:
        return np.zeros((9, H))
    values = y[valid]
    if len(values) > 10:
        # One isolated extreme has less mass than the outermost decile.
        # Bound its leverage even if it is the very last observation.
        low, high = np.partition(values, (1, len(values)-2))[[1, -2]]
        with np.errstate(over='ignore', under='ignore'):
            margin = 2 * (high - low)
            values = np.clip(values, low - margin, high + margin)
    if values.max() == values.min():
        return np.full((9, H), values[0])
    gap = len(y) - 1 - valid[-1]
    valid = valid - valid[0]
    # Bound extreme ratios before subtracting. Clipping after the inverse
    # also catches overflow from roundoff near the largest finite float.
    with np.errstate(under='ignore', over='ignore'):
        a = np.sort(abs(values[values != 0]))
        unit = max(a[(len(a)-1)//2], a[int(.9*(len(a)-1))]/4)
        z = np.arcsinh(np.clip(values/unit, -64, 64))
        bottom, top = z.min(), z.max()
        span = top - bottom
        if span == 0:
            return np.full((9, H), values[-1])
        x = np.interp(np.arange(valid[-1]+1), valid, (z-bottom)/span)
        if len(valid) == 2:
            pred = np.full((9, H), x[-1])
            pred += (_Q[:, None] - .5) * 2
        else:
            pred = _forecast(x, valid, H, gap, _periods(x, m, freq))

        extra = min(.75, .6*span)
        lo = bottom - extra
        hi = top + extra
        if values.min() >= 0:
            lo = max(0., lo)
        if values.max() <= 0:
            hi = min(0., hi)
        if np.count_nonzero(z == bottom) > max(1, .1*len(z)):
            lo = bottom
        if np.count_nonzero(z == top) > max(1, .1*len(z)):
            hi = top
        out = unit * np.sinh(np.clip(bottom + pred*span, lo, hi))
        out = np.clip(out, -np.finfo(float).max, np.finfo(float).max)
        if np.all(values == np.rint(values)):
            out = np.rint(out)
        return np.maximum.accumulate(out, axis=0)
