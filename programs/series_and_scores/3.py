"""Single-series probabilistic forecasts. All fits use only the supplied history."""
import numpy as np

Q = np.arange(1, 10) / 10
EPS = 1e-12


def rolling(x, w):
    """Trailing mean, with shorter windows at the left boundary."""
    c = np.empty(len(x) + 1)
    c[0] = 0
    np.cumsum(x, out=c[1:])
    w = min(w, len(x))
    return np.concatenate((c[1:w] / np.arange(1, w), (c[w:] - c[:-w]) / w))


def phase(x, period, cycles):
    """Trailing mean of observations at the same phase, including x[t]."""
    n = len(x)
    z = np.zeros(((n + period - 1) // period, period))
    z.ravel()[:n] = x
    z = np.cumsum(z, axis=0)
    z[cycles:] -= z[:-cycles]
    z /= np.minimum(cycles, np.arange(1, len(z) + 1))[:, None]
    return z.ravel()[:n]


def detect(x):
    # Variance of lag differences, allowing for a constant drift.
    z = x[-2048:]
    z = z - z.mean()
    n = len(z)
    lag = np.arange(1, n // 4 + 1)
    c = np.concatenate(([0.], np.cumsum(z*z)))
    a = np.concatenate(([0.], np.cumsum(z)))
    spectrum = np.fft.rfft(z, 1 << (2*n - 1).bit_length())
    ac = np.fft.irfft(spectrum.real**2 + spectrum.imag**2)
    score = (c[-1] - c[lag] + c[n-lag] - 2*ac[lag]) / (n-lag)
    score -= ((a[lag] + a[n-lag]) / (n-lag))**2
    j = np.argmin(np.maximum(score, 0) * (1 + lag/n))
    var = c[-1] / n
    if score[j] < 1e-10*var or (j and score[j] < min(.75*score[0], .8*var)):
        return int(lag[j])
    return 0


def features(x, i, d, p, secondary, extra):
    # i is the last available index, d the forecast lead. Grab the latest
    # occurrence of the target phase at or before each origin.
    level = rolling(x, p)[i]
    cols = [x[i], rolling(x, 4)[i], rolling(x, max(10, p//5))[i],
            rolling(x, 5*p)[i], rolling(x, 20*p)[i]]
    if extra > 1 and extra not in (p, secondary):
        cols.append(phase(x, extra, 12)[i - ((-d) % extra)])
    for s in (p, secondary):
        if s > .8*len(x):
            continue
        lag = i - ((-d) % s)
        avg = phase(x, s, 16 if s == p else 6)
        if s == p:
            primary = avg[lag]
            cols.extend((primary, x[lag], phase(x, s, 3)[lag], avg[i],
                         level + rolling(x-avg, max(4, p//6))[i]))
        else:
            cols.append(np.where(lag >= 0, avg[np.maximum(lag, 0)], primary))
            if s == p*7:
                offset = rolling(x-avg, max(4, p//5))[i]
                cols.append(level + np.where(i >= s, offset, 0.))
        if s >= 24:
            # Average neighbouring phases, stopping at the origin.
            w = max(1, s // (36 if s == p else 252))
            sm = rolling(avg, 2*w+1)
            idx = np.clip(lag+w, 0, i)
            cols.append(np.where(lag >= w, sm[idx], primary))
    X = np.array(cols)
    X -= level
    return level, X.T


def regression(A, y, weights, penalty, floor):
    """Ridge fit followed by one robust reweighting for absolute error."""
    var = np.minimum(y*y, (y-A[:, :, 0])**2).mean(1)
    eye = np.eye(A.shape[2])
    for it in range(2):
        At = (A * weights[:, :, None]).transpose(0, 2, 1)
        reg = (var + floor**2) * penalty
        coef = np.linalg.solve(At @ A + reg[:, None, None]*eye, At @ y[:, :, None])
        err = y - (A @ coef)[:, :, 0]
        if it == 0:
            weights /= np.maximum(1, abs(err) / (.8*abs(err).mean(1, keepdims=True) + floor))
            var = (weights * err**2).mean(1)
    return coef[:, :, 0], err


def residuals(e, fit, pred):
    """Blend pooled errors with those from similar fitted levels."""
    pooled = np.sort(e)[np.rint((len(e)-1)*Q).astype(int), None]
    if len(e) <= 90:
        return pooled
    order = fit.argsort()
    size = min(61, len(e)//2)
    left = np.clip(np.searchsorted(fit[order], pred) - size//2, 0, len(e)-size)
    idx = order[left[:, None] + np.arange(size)]
    gap = fit[idx] - pred[:, None]
    # Preserve point masses if the neighbours have almost identical levels.
    fraction = .75 * np.minimum(1, abs(e).mean() / (4*abs(gap).mean(1, keepdims=True) + EPS))
    local = np.sort(e[idx] + fraction*gap)[:, np.rint(Q*(size-1)).astype(int)].T
    return .2*pooled + .8*local


def direct(x, valid, H, m, freq, extra):
    n = len(x)
    p = {'D': 7, 'W': 52}.get(freq, m)
    if p < 2 or n < 2*p:
        p = min(24, n//3)
    secondary = {'D': 365, 'W': n+1}.get(freq, 7*p)
    lead = np.arange(1, H+1)
    cap = min(H, n//6)
    group = np.searchsorted([4, 16, 64, 256], np.minimum(lead, cap), side='right')
    groups = int(group[-1]) + 1
    k = min(512 if groups <= 3 else 384, n)
    # Stratify origins across time and vary the lead inside each bin.
    rng = np.random.default_rng(17)
    lo = 4**np.arange(groups)[:, None]
    h = rng.integers(lo, np.minimum(4*lo, cap+1), size=(groups, k))
    start = max(p, extra, n-6000)
    a = start + ((n-h-start) * (np.arange(k) + rng.random((groups, k))) / k).astype(int)
    i = np.concatenate((a.ravel()-1, np.full(H, n-1)))
    d = np.concatenate((h.ravel(), lead))
    level, X = features(x, i, d, p, secondary, extra)

    noise = abs(np.diff(x)).mean()
    delta = abs(x[p:] - x[:-p]).mean()
    persistence = np.clip(1 - 3*noise/(delta+EPS), 0, 1)
    base = level + persistence*np.exp(-d/p)*(x[i]-level)
    target = a+h-1
    observed = valid[target]
    weights = observed * (.25 + .75*((a-start)/(n-start))**2)
    floor = x.std()*1e-4 + 1e-8
    penalty = 2 + np.minimum(64, 4*k*h.mean(1)/n)
    A = X[:-H].reshape(groups, k, -1)
    y = x[target] - base[:-H].reshape(groups, k)
    coef, err = regression(A, y, weights, penalty, floor)

    # Interpolate both the regression and the uncertainty on a sqrt-time axis.
    centers = np.sqrt(h.mean(1))
    time = np.sqrt(lead)
    pos = np.interp(time, centers, np.arange(groups))
    left = pos.astype(int)
    blend = (pos-left)[:, None]
    beta = coef[left]*(1-blend) + coef[np.minimum(left+1, groups-1)]*blend
    pred = base[-H:] + (X[-H:]*beta).sum(1)
    fit = x[target] - err
    out = np.empty((9, H))
    for t in range(groups):
        ix = slice(lo[t, 0]-1, 4*lo[t, 0]-1 if t < groups-1 else H)
        ok = observed[t]
        if ok.all() or ok.sum() < 8:
            ok = slice(None)
        out[:, ix] = pred[ix] + residuals(err[t, ok], fit[t, ok], pred[ix])
    widths = abs(err).mean(1) + floor
    adjust = np.interp(time, centers, widths) / widths[group]
    out = out[4] + (out-out[4])*np.clip(adjust, .7, 1.5)

    if persistence > .3 and H < n:
        step = abs(x[H:] - x[:-H]).mean()
        weight = np.clip(1 - 1.5*step/(delta+EPS), 0, 1)*persistence
        out += weight*(x[-1]-out[4])
        flat = abs(x[-min(H, p):]-x[-1]).mean()/(step+EPS)
        out += weight*np.clip(1-2*flat, 0, 1)*(x[-1]-out)
    if n >= 4*p and H >= p:
        lag = p
        if n >= 4*secondary:
            big = abs(x[secondary:] - x[:-secondary]).mean()
            if big < .9*delta:
                lag, delta = secondary, big
        half = lag//2
        width = abs(x[half:] - x[:-half]).mean()
        if delta < .65*width:
            count = min(16, n//lag)
            levels = np.sort(x[-lag*count:].reshape(count, lag), axis=0)
            pos = (count-1)*Q
            left = pos.astype(int)
            empirical = levels[left] + (pos-left)[:, None]*(levels[left+1]-levels[left])
            blend = (.65 - delta/width)*np.minimum(.4, lead/lag)
            out += blend*(empirical[:, (lead-1) % lag] - out)
    return out


def short(x, H, m):
    """Damped trend with partial pooling of the seasonal profile."""
    n = len(x)
    d = np.arange(1, H+1)
    seasonal = np.zeros(n+H)
    if m > 1 and n >= 2*m:
        mid = rolling(x, m)
        trend = np.interp(np.arange(n), np.arange(m-1, n)-(m-1)/2, mid[m-1:])
        k = min(n//m, 6)
        a = (x-trend)[-k*m:].reshape(k, m)
        a -= a.mean(1, keepdims=True)
        v = a.mean(0)
        noise = np.mean((a-v)**2)/(k-1)
        strength = np.clip(1 - noise/(np.mean(v*v)+EPS), 0, 1)
        seasonal = v[np.arange(-n, H) % m]*strength

    z = x - seasonal[:n]
    w = min(n//2, max(m, 5))
    noise = abs(np.diff(z)).mean()
    ratio = abs(z[w:] - z[:-w]).mean()/(noise + EPS)
    r = np.clip((ratio-1)/(np.sqrt(w)-.7), 0, 1)
    level = (.15+.6*r)*z + .1*rolling(z, 3) + (.75-.6*r)*rolling(z, w)
    slope = (z[-w:].mean() - z[-2*w:-w].mean())/w
    length = min(n, 5*w)
    time = np.arange(length) - (length-1)/2
    long = (time @ z[-length:])/(time @ time)
    change = (z[-1]-z[-w-1])/w
    drift = .25*long + .25*r*slope + .1*r*change
    pred = level[-1] + seasonal[n:] + drift*(1 + 2*w*(1-np.exp(-d/(2*w))))

    # Use recent multi-step errors, borrowing a normal scale on short samples.
    h = np.minimum(d, max(1, min(n//3, 48)))
    t = np.arange(max(1, n-95), n)
    origin = t - h[:, None]
    err = z[t] - level[np.maximum(0, origin)]
    err[origin < 0] = np.inf
    ix = np.rint(Q[:, None]*(np.minimum(len(t), n-h)-1)).astype(int)
    q = np.sort(err)[np.arange(H), ix]
    normal = np.array([-1.28, -.84, -.52, -.25, 0, .25, .52, .84, 1.28])[:, None]
    sd = noise*np.sqrt(1 + .6*r*(np.minimum(d, n)-1))
    return pred + .6*(q-q[4]) + .7*sd*normal


def predict(y, H, m, freq):
    """Return deciles in rows and future times in columns."""
    y = np.asarray(y, dtype=float)[-8192:]
    valid = np.isfinite(y)
    a = y[valid]
    n = len(a)
    if not n:
        return np.zeros((9, H))
    values = np.sort(a)
    low, high = values[0], values[-1]
    if low == high:
        return np.full((9, H), low)

    # Limit isolated outliers, retaining a change confirmed by the final pair.
    trim = max(int(n >= 6), n//50)
    lower = min(values[trim], max(a[-2:]))
    upper = max(values[-1-trim], min(a[-2:]))
    if lower == upper:
        return np.full((9, H), lower)
    scale = max(abs(lower), abs(upper))
    with np.errstate(over='ignore', under='ignore'):
        a = a/scale
    lower, upper = lower/scale, upper/scale
    margin = 2*(upper-lower)
    a = a.clip(lower-margin, upper+margin)
    x = a if valid.all() else np.interp(np.arange(len(y)), np.flatnonzero(valid), a)

    extra = detect(x) if n >= 8 else 0
    out = None
    if extra:
        diff = x[extra:] - x[:-extra]
        if diff.std() < 1e-9*x.std():
            t = np.arange(H)
            path = x[-extra:][t % extra] + diff.mean()*(1 + t//extra)
            out = np.tile(path, (9, 1))
    if out is None:
        if low >= 0:
            x = np.sqrt(x)
        if len(y) < 75 or freq in ('M', 'Q', 'A'):
            out = short(x, H, 7 if freq == 'D' else m)
        else:
            out = direct(x, valid, H, m, freq, extra)
        if low >= 0:
            out = np.maximum(out, 0)**2
    if low >= 0:
        np.maximum(out, 0, out=out)
    if high <= 0:
        np.minimum(out, 0, out=out)
    with np.errstate(over='ignore', under='ignore'):
        out = np.nan_to_num(out*scale)
    if np.all(y[valid] == np.rint(y[valid])):
        np.rint(out, out=out)
    return np.maximum.accumulate(out, axis=0)
