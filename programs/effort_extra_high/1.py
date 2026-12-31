import numpy as np
import math


def _phases(x, p):
    # Phase averages over up to eight cycles, including the current value.
    n = len(x)
    grid = np.concatenate((x, np.zeros(-n % p))).reshape(-1, p)
    acc = grid.cumsum(axis=0)
    acc[8:] -= acc[:-8]
    acc /= np.minimum(8, np.arange(1, len(grid)+1))[:, None]
    return acc.ravel()[:n]


def _periods(freq, m, n):
    f = str(freq).lower().split('-')[0].strip()
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    s = {'s': 1, 'sec': 1, 't': 60, 'min': 60, 'h': 3600,
         'd': 86400, 'w': 604800}.get(unit, 0) * k
    ps = [int(m)]
    if s:
        if s < 3600:
            ps.append(round(3600/s))
        ps.extend([round(86400/s), round(604800/s), round(365.25*86400/s)])
    elif unit.startswith('m'):
        ps.append(round(12/k))
    elif unit.startswith('q'):
        ps.append(round(4/k))
    return sorted(set(p for p in ps if 2 <= p <= n*2//3))


def _ar(y, t, h, start):
    # Fit once before the validation region and once at the forecast origin.
    # Rows of W are the first rows of successive powers of the companion matrix.
    d = min(16, start//6)
    out = np.empty(len(h))
    history = np.lib.stride_tricks.sliding_window_view(y, d+1)
    cut = np.argmax(t == len(y))
    for stop, ix in ((start, slice(0, cut)), (len(y), slice(cut, None))):
        mu = y[:stop].mean()
        v = y[:stop]-mu
        # Gram of all (d+1)-point windows. Moving both lag indices by
        # one drops a single product and adds another on each diagonal.
        g = np.empty((d+1, d+1))
        g[0] = g[:, 0] = np.correlate(v, v[:-d], 'valid')
        change = np.outer(v[-d:], v[-d:]) - np.outer(v[:d], v[:d])
        for i in range(d):
            g[i+1, 1:] = g[i, :-1] + change[i]
        reg = np.diff(v)
        reg = reg @ reg / (stop-1) + 1.e-10
        g.flat[::d+2] += reg
        rhs = g[:d, d].copy()
        rhs[-1] += reg
        A = np.eye(d, k=1)
        try:
            A[-1] = np.linalg.solve(g[:d, :d], rhs)
        except np.linalg.LinAlgError:
            return None
        W = np.zeros((h[ix].max()+1, d))
        W[0, -1] = 1
        step = 1
        while step < len(W):
            block = W[step:step*2]
            block[:] = W[:len(block)] @ A
            step *= 2
            if step < len(W):
                A = A @ A
                if np.abs(A).max() > 1.e6:
                    return None
        if stop == start:
            x = history[t[ix]-d, :d]
            x -= mu
            out[ix] = mu + np.einsum('ij,ij->i', x, W[h[ix]])
        else:
            out[ix] = mu + (W @ (y[-d:]-mu))[h[ix]]
    return out


def _forecasts(y, t, h, periods, start):
    n = len(y)
    last = y[t-1]
    models, priors = [], []

    def add(x, weight=1.):
        models.append(x)
        priors.append(weight)

    def sums(x):
        return np.concatenate(([0.], x.cumsum()))

    c = sums(y)
    ct = c[t]

    def recent(w):
        return (ct-c[t-w])/w

    def preceding(w):
        end = np.maximum(1, t-w)
        w = np.minimum(end, w)
        return (c[end]-c[end-w])/w

    add(last, 2)
    add(recent(np.minimum(t, 4)))
    add(recent(np.minimum(t, 32)))
    add(ct/t)
    if np.count_nonzero(y == 0) >= n/10:
        add(np.zeros_like(last))
    x1, x2 = y[np.maximum(t-2, 0)], y[np.maximum(t-3, 0)]
    add(np.clip(last, np.minimum(x1, x2), np.maximum(x1, x2)))
    # Slopes between window centers, with exponential damping.
    for win in (4, t//3):
        w = np.maximum(1, np.minimum(win, t//2))
        delta = recent(w)-preceding(w)
        run = -np.expm1(-h/(2*w))*2
        add(last + delta*run)
    if start >= 36:
        a = _ar(y, t, h, start)
        if a is not None:
            add(a, 2)

    previous = 0
    for p in periods:
        profile = _phases(y, p)
        cp = sums(profile)
        pos = (h-1) % p
        u = t-p+pos
        season = profile[u]
        level = recent(p)
        cpt = cp[t]
        cycle = cpt-cp[t-p]
        shift = level-cycle/p
        base = season+shift
        add(y[u])
        add(season, 2)
        add(base)
        # Gradually forget the latest phase error.
        add(base+(last-profile[t-1]-shift)*np.exp(-(h-1)/math.sqrt(p)))
        r = max(1, round(math.sqrt(p)))
        add(season+recent(r)-(cpt-cp[t-r])/r)
        drift = (level-preceding(p))*np.minimum(1, (t-p)/p)
        add(base+drift*(1-2*np.expm1(-(h-1-pos)/(2*p))))

        if p >= 24:
            # Circular box average, using only phases available at t.
            width = r
            separate = previous and p % previous and p >= 2*previous
            if separate:
                width = previous*max(1, round(r/previous))
            left = t-p+(pos-width//2) % p
            right = t-p+(pos-width//2+width) % p
            total = cp[right]-cp[left]+(right < left)*cycle
            smooth = total/width+shift
            add(smooth)
            if separate:
                add(smooth+short_pattern)
        if previous and not p % previous:
            # Long cycle plus the recent short-cycle pattern of its residual.
            add(season+_phases(y-profile, previous)[short_u])
        previous, short_u, short_pattern = p, u, base-level

    f = np.array(models)
    lo, hi = y.min(), y.max()
    pad = min(math.log(2), (hi-lo)*.5)
    np.clip(f, lo-pad if lo < 0 else max(0, lo-pad),
            hi+pad if hi > 0 else min(0, hi+pad), out=f)
    return f, np.array(priors)


def _predict(y, H, gap, periods, observed):
    n = len(y)
    start = max(1, n//3, *periods)
    span = n-start
    top = max(1, min(H+gap, span//2))
    anchors = np.exp(np.linspace(0, math.log(top), 1+round(math.log(top, 3))))
    # Stratify by target time, dither the lead within each logarithmic band.
    # Limit both work per band and total memory for the model-by-origin table.
    k = min(256, 1024//len(anchors), span)
    index = np.arange(k)
    u = (index+(.5+index*math.sqrt(2)) % 1)/k
    offset = (index*(math.sqrt(5)-1)/2) % 1 - .5
    lead = np.rint(anchors[:, None]*3**offset).astype(int)
    lead[0] = 1
    j = n-1-((span+1-lead)*u).astype(int)
    t = j+1-lead
    future = np.arange(gap+1, gap+H+1)
    # Limit the leverage of a single extreme on the candidate forecasts.
    history = y
    if n >= 4:
        bounds = np.partition(y, (1, n-2))
        history = np.clip(y, bounds[1]-math.log(2), bounds[-2]+math.log(2))
    origins = np.concatenate((t.ravel(), np.full(H, n)))
    horizons = np.concatenate((lead.ravel(), future))
    f, prior = _forecasts(history, origins, horizons, periods, start)
    val = f[:, :-H].reshape(len(f), len(anchors), k)
    test = f[:, -H:]
    valid = observed[j] & observed[t-1]
    err = val - y[j]
    if not observed.all():
        valid = np.where((valid.sum(axis=1) >= 4)[:, None], valid, observed[j])
    use = valid | ~valid.any(axis=1, keepdims=True)
    # MAE in original units up to a common scale, with twice the weight
    # for recent targets as for the earliest validation targets.
    loss = np.sinh(val)
    loss -= np.sinh(y[j])
    np.abs(loss, out=loss)
    mass = use*(2-u)
    loss = np.einsum('ijk,jk->ij', loss, mass)/mass.sum(axis=1)

    size = use.sum(axis=1)/np.sqrt(anchors)
    power = 3 + np.sqrt(size)
    loss += 1.e-12
    weights = prior[:, None]*(loss.min(axis=0)/loss)**power
    weights /= weights.sum(axis=0)
    resid = -np.einsum('ij,ijk->jk', weights, err)
    # Interpolate weights and quantile offsets in log lead time.
    loc = np.interp(np.log(future), np.log(anchors), np.arange(len(anchors)))
    left_band = loc.astype(int)
    right_band = np.minimum(left_band+1, len(anchors)-1)
    mix = loc-left_band

    def blend(x):
        return x[..., left_band]*(1-mix) + x[..., right_band]*mix

    scores = weights.T @ test
    col = np.arange(H)
    point = scores[left_band, col]*(1-mix)+scores[right_band, col]*mix
    fitted = y[j]-resid

    # Normalize errors for local changes in volatility. Partial scaling
    # avoids assuming that a single shock will persist for the full horizon.
    moves = np.concatenate(([0.], np.abs(np.diff(y)).cumsum()))
    vol = moves.copy()
    vol[32:] -= moves[:-32]
    vol[1:] /= np.minimum(np.arange(1, n), 32)
    vol[0] = moves[-1]/n
    vol = np.sqrt(np.clip((vol+1.e-12)/(moves[-1]/n+1.e-12), .25, 4))
    resid *= vol[-1]/vol[t-1]

    # Empirical errors pooled across levels, plus two partially pooled
    # conditional distributions to distinguish e.g. evening and night loads.
    quant = np.arange(1, 10)/10
    rank = np.arange(k)
    adj = np.empty((3, 9, len(anchors)))
    center = np.empty(len(anchors))
    spread = np.empty(len(anchors))
    for b in range(len(anchors)):
        e = resid[b, use[b]]
        f0 = fitted[b, use[b]]
        count = len(e)
        center[b] = f0.mean()
        spread[b] = (np.abs(f0-center[b]).mean()+np.abs(e).mean()*.5+1.e-12)
        adj[0, :, b] = np.interp(quant*count-.5, rank[:count], np.sort(e))
        if count < 32:
            adj[1:, :, b] = adj[0, :, b]
        else:
            ordered = e[f0.argsort()]
            half = count//2
            for side, part in enumerate((ordered[:half], ordered[-half:]), 1):
                adj[side, :, b] = np.interp(quant*half-.5, rank[:half], np.sort(part))
    adj -= adj[:, 4:5, :]*(6/(size+6))
    q, low, high = blend(adj)
    z = np.clip((point-blend(center))/blend(spread), -1, 1)
    z *= blend(size/(size+32))
    left = np.minimum(z, 0)
    right = np.maximum(z, 0)
    q = q*(1+left-right) - low*left + high*right
    widen = np.clip(future/top, 1, 8)**.25
    result = point + q[4] + (q-q[4])*widen
    # Preserve a shared atom at the boundary of a one-sided distribution.
    zero = (y == 0)
    if zero.mean() >= .1 and (y.min() >= 0 or y.max() <= 0):
        mass = min(zero.mean(), zero[-4:].mean(), zero[-32:].mean())
        for p in periods:
            frac = _phases(zero.astype(float), p)
            mass = np.minimum(mass, frac[n-p+(future-1) % p])
        levels = quant if y.min() >= 0 else quant[::-1]
        result = np.where(levels[:, None] <= mass, 0., result)
    return result


def predict(y, H, m, freq):
    """Return nine ordered deciles, with shape (9, H)."""
    y = np.asarray(y, dtype=float)[-8192:]
    good = np.flatnonzero(np.isfinite(y))
    if not len(good):
        return np.zeros((9, H))
    a = y[good]
    if a.min() == a.max():
        return np.full((9, H), a[0])
    gap = len(y)-1-good[-1]
    n = good[-1]-good[0]+1
    scale = np.abs(a[a != 0])
    scale = np.partition(scale, len(scale)//2)[len(scale)//2]
    with np.errstate(over='ignore', under='ignore'):
        x = np.arcsinh(np.clip(a/scale, -1.e4, 1.e4))
        obs = np.isfinite(y[good[0]:good[-1]+1])
        if not obs.all():
            x = np.interp(np.arange(n), good-good[0], x)
        z = _predict(x, H, gap, _periods(freq, m, n), obs)
        lo = 0. if a.min() >= 0 else x.min()-math.log(2)
        hi = 0. if a.max() <= 0 else x.max()+math.log(2)
        out = scale*np.sinh(np.clip(z, lo, hi))
        if np.all(a == np.rint(a)):
            np.rint(out, out=out)
    return np.nan_to_num(out)
