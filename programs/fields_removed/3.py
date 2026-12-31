import numpy as np
from numpy import fft


def _periods(x, m):
    """Look for dips in the lag variogram, relative to nearby lags."""
    n = len(x)
    p = np.arange(2, n // 3 + 1)
    picks = []
    if p.size:
        size = 1 << (2*n - 1).bit_length()
        z = x - x.mean()
        ac = fft.irfft(abs(fft.rfft(z, size))**2)
        s = np.concatenate(([0.], np.cumsum(z*z)))
        j = np.arange(n//2 + 1)
        r = len(j)
        d = np.maximum(0., (s[::-1][:r] + s[n] - s[:r] - 2*ac[:r]) / (n-j))
        a, b = p//2, p + p//2 + 1
        t = np.concatenate(([0.], d.cumsum()))
        near = (t[b] - t[a]) / (b-a)
        score = (1 - d[p] / (near + 1e-14)) / (1 + 2*p/n)
        score[(d[p] > d[p-1]) | (d[p] > d[p+1])] = 0
        for _ in range(2):
            i = score.argmax()
            if score[i] < .2:
                break
            k = p[i]
            picks.append(k)
            score[(p % k == 0) & (d[p] >= .9*d[k] - 1e-14)] = 0
            score[i] = 0
    if 1 < m <= n//2 and m not in picks[:2]:
        picks = picks[:1] + [m]
    return picks


def _ar(x, origins, steps, train, integrated):
    """Stable Yule-Walker predictors. Double the forecast matrix by squaring."""
    z = np.diff(x) if integrated else x
    r = train - int(integrated)
    p = min(32, r//8)
    o = origins - int(integrated)
    mu = 0. if integrated else z[:r].mean()
    y = z[:r] - mu
    c = np.correlate(np.concatenate((y, np.zeros(p))), y, 'valid')
    c[0] = c[0]*1.01 + 1e-14
    j = np.arange(p)
    A = np.eye(p, k=-1)
    A[0] = np.linalg.solve(c[abs(j[:, None]-j)], c[1:])
    h = np.minimum(steps, len(x))
    d = int(h.max())
    # With only one origin, reuse the first p forecasts as a block recurrence.
    limit = min(p, d) if len(o) == 1 else d
    W = np.empty((limit, p))
    W[0] = A[0]
    k = 1
    while k < limit:
        np.matmul(W[:min(k,limit-k)], A, out=W[k:2*k])
        k *= 2
        if k < limit:
            A = A @ A
    past = z[o[:, None]-1-j] - mu
    if len(o) == 1:
        pred = np.empty(d)
        pred[:limit] = W @ past[0]
        for a in range(p, d, p):
            pred[a:a+p] = W[:d-a] @ pred[a-p:a][::-1]
        if integrated:
            pred = pred.cumsum()
        return pred[h.ravel()-1] + (x[origins[0]-1] if integrated else mu)
    pred = past @ W.T
    if integrated:
        pred.cumsum(axis=1, out=pred)
    pred += x[origins-1, None] if integrated else mu
    return pred[np.arange(len(o))[:, None], h-1].ravel()


def _fit(x, observed, H, gap, m, zero):
    n = len(x)
    periods = _periods(x, m)
    start = max(1, n//3, *periods)
    # Stratified origins and horizons. The final row is for deployment.
    eligible = np.flatnonzero(observed[start-1:n-1]) + start
    if not len(eligible):
        return np.full((9, H), x[-1])
    rows = min(len(eligible), max(32, 128//H))
    i = np.arange(rows)
    origins = eligible[::-1][((i + (i*.618 % 1)) * len(eligible)/rows).astype(int)]
    origins = np.append(origins, n)
    end = min(H+gap, max(1, n//3))
    blocks, anchors, hs = [], [], []
    a, b, offset = 1, 1, 0
    while a <= end:
        last = min(b, end)
        k = min(12, last-a+1)
        h = a + ((np.arange(k) + (i[:, None]*.618 % 1)) * (last-a+1)/k).astype(int)
        hs.append(h)
        blocks.append(slice(offset, offset+k))
        anchors.append((a+last)/2)
        offset += k
        a, b = b+1, b*4
    h = np.hstack(hs)
    target = origins[:-1, None]+h-1
    safe = np.minimum(target, n-1)
    ok = (target < n) & observed[safe]
    y = x[safe]
    future = gap + np.arange(1, H+1)
    ri = np.concatenate((np.repeat(i, offset), np.full(H, rows)))
    step = np.concatenate((h.ravel(), future))
    o = origins[ri]
    # Prefix sums allow different window lengths at each origin.
    s = np.concatenate(([0.], x.cumsum()))

    def mean(w):
        w = np.minimum(origins, w)
        return (s[origins] - s[origins-w])/w

    def med(w):
        w = min(start, w)
        return np.median(x[origins[:, None]-1-np.arange(w)], axis=1, overwrite_input=True)

    width = periods[0] if periods else 16
    w = max(1, min(start//2, max(8, width)))
    lev = mean(w)
    slope = 2*(lev-mean(2*w))
    models = [x[o-1], mean(4)[ri], lev[ri], med(32)[ri], med(256)[ri],
              (s[origins]/origins)[ri]]
    # Recover half a block of lag, then damp the estimated local drift.
    u = (step-.5)/w
    models += [lev[ri] + slope[ri]*(.5 + 2*(-np.expm1(-u/2)))]
    long = np.maximum(1, origins//2)
    baseline = mean(long)
    models += [baseline[ri] + (2*(baseline-mean(2*long)))[ri]
               * (.5 + (step-.5)/long[ri])]
    if start >= 9:
        for diff in (False, True):
            models.append(np.concatenate((_ar(x, origins[:-1], h, start, diff),
                                          _ar(x, origins[-1:], future, n, diff))))

    # Estimate the local innovation scale, with a global floor.
    d = np.concatenate(([0.], np.abs(np.diff(x))))
    sd = np.concatenate(([0.], d.cumsum()))
    r = np.minimum(origins, max(32, width))
    vol = ((sd[origins]-sd[origins-r])/r + d.mean() + 1e-12)[ri]
    for p in periods:
        cycles = np.minimum(8, origins//p)
        length = cycles*p
        base = o-p + (step-1)%p
        # Column prefix sums aligned by phase. Include only complete cycles.
        def prefix(values):
            buf = np.zeros(((n+p-1)//p+1)*p)
            buf[p:p+n] = values
            grid = buf.reshape(-1, p)
            grid.cumsum(axis=0, out=grid)
            return buf

        sums = prefix(x)
        first = base + p - length[ri]
        phase = (sums[base+p]-sums[first])/cycles[ri]
        avg = mean(length)
        change = mean(p) - avg
        correction = change[ri]
        drift = 2*correction / np.maximum(1, cycles[ri]-1)
        tail = origins-1+p
        shift = x[origins-1] - (sums[tail]-sums[tail-length])/cycles
        models.extend([x[base], phase, phase + correction, phase + shift[ri],
                       phase + correction + drift*(1+(step-1)//p)])
        if zero is not None:
            ratio = np.clip(change/(avg-zero+1e-12), -.5, 1.)
            models.append(phase + (phase-zero)*ratio[ri])
        if p == periods[0]:
            # Shrink phase-specific dispersion towards its cycle average.
            changes = np.concatenate((np.zeros(p), abs(x[p:]-x[:-p])))
            diffs = prefix(changes)
            variation = diffs[base+p] - diffs[first+p]
            av = np.concatenate(([0.], changes.cumsum()))
            normal = (av[origins]-av[origins-length+p])/p
            vol *= np.clip((variation+normal[ri]+1e-12)/(2*normal[ri]+1e-12), .5, 2)

    M = np.asarray(models)
    residuals = y.ravel() - M[:, :-H]
    positions = np.arange(y.size).reshape(y.shape)
    levels = np.arange(1, 10)/10
    weights, errors, centers = [], [], []
    for sl, center in zip(blocks, anchors):
        idx = positions[:, sl][ok[:, sl]]
        if not idx.size:
            continue
        E = residuals.take(idx, axis=1)
        # Inverse MAE weighting followed by greedy L1 ensemble selection.
        loss = abs(E).mean(axis=1) + 1e-12
        wt = (loss.min()/loss)**8
        wt /= wt.sum()
        for k in range(2, 6):
            best = abs(k*(wt @ E) + E).sum(axis=1).argmin()
            wt *= k
            wt[best] += 1
            wt /= k+1
        err = (wt @ E)/vol[idx]
        if len(err) < len(levels):
            err = np.concatenate((err, -err, [0.]))
        err.sort()
        q = np.interp(levels*(len(err)+1)-1, np.arange(len(err)), err)
        # Overlapping multi-step residuals contain few independent signs.
        q -= q[4] * (4*center/(n-start+4*center))
        weights.append(wt)
        errors.append(q)
        centers.append(center)

    if not weights:
        return np.full((9, H), x[-1])
    # Smooth transitions on log time and keep the outer weights fixed.
    z = np.log(future)
    knots = np.log(centers)
    right = np.minimum(np.searchsorted(knots, z), len(knots)-1)
    left = np.maximum(0, right-1)
    f = np.clip((z-knots[left])/(knots[right]-knots[left]+1e-14), 0, 1)
    preds = np.asarray(weights) @ M[:, -H:]
    j = np.arange(H)
    mid = (1-f)*preds[left, j] + f*preds[right, j]
    q = np.array([np.interp(z, knots, row) for row in np.asarray(errors).T])
    # Outside the last measured horizon, allow up to diffusion-rate growth.
    if len(errors) > 1 and future[-1] > centers[-1]:
        w0 = errors[0][-1] - errors[0][0]
        w1 = errors[-1][-1] - errors[-1][0]
        power = np.clip(np.log((w1+1e-12)/(w0+1e-12))/(knots[-1]-knots[0]), 0, .5)
        growth = np.clip((future/centers[-1])**power, 1, 2)
        q += (q-q[4])*(growth-1)
    return mid + q*vol[-H:]


def predict(y, H, m, freq):
    """Return ordered marginal deciles. Discover cycles in steps, independent of freq."""
    y = np.asarray(y, dtype=float)
    valid = np.flatnonzero(np.isfinite(y))
    if not len(valid) or H == 0:
        return np.zeros((9, H))
    v = y[valid]
    lo, hi = v.min(), v.max()
    if lo == hi:
        return np.full((9, H), lo)
    gap = len(y)-1-valid[-1]
    t = valid-valid[0]
    with np.errstate(all='ignore'):
        # Normalize before interpolation to avoid overflow in differences.
        center = np.partition(v, len(v)//2)[len(v)//2]
        largest = max(abs(lo), abs(hi))
        dev = v-center
        k = int(.95*(len(v)-1))
        unit = np.partition(abs(dev), k)[k]
        if unit == 0:
            rare = abs(dev[dev != 0])
            if len(rare) == 1 and len(v) > 10:
                return np.full((9, H), center)
            unit = np.partition(rare, len(rare)//2)[len(rare)//2]
        if not np.isfinite(unit):
            unit = largest
            z = v/unit - center/unit
        elif largest > np.finfo(float).max/2 and unit >= largest/4:
            z = np.clip(v/unit-center/unit, -4, 4)
        else:
            z = np.clip(dev/unit, -4, 4)
        x = z if t[-1]+1 == len(t) else np.interp(np.arange(t[-1]+1), t, z)
        observed = np.isfinite(y[valid[0]:valid[-1]+1])
        zero = -center/unit if lo >= 0 and center/unit <= 4 else None
        out = _fit(x, observed, H, gap, int(m), zero)
        bound = x.max()-x.min()
        out = np.clip(out, x.min()-bound, x.max()+bound)
        if unit > np.finfo(float).max/16:
            out = (out + center/unit)*unit
        else:
            out = out*unit + center
        out = np.nan_to_num(out, nan=center)
        if lo >= 0:
            out = np.maximum(0., out)
        if hi <= 0:
            out = np.minimum(0., out)
    return np.maximum.accumulate(out, axis=0)
