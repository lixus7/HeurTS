import numpy as np
from scipy.special import ndtri

Q = np.arange(1, 10) / 10
NORMAL = ndtri(Q) * np.sqrt(np.pi / 2)
EPS = 1e-12


def periods(m, freq, n):
    f = str(freq).upper().split('-')[0]
    u = f.lstrip('0123456789')
    k = max(1, int(f[:len(f)-len(u)] or 1))
    a = [m]
    if u in ('S', 'SEC', 'T', 'MIN', 'H', 'HR'):
        minute = 60 if u in ('S', 'SEC') else 1
        hour = 1 if u in ('H', 'HR') else 60 * minute
        a += [l//k for l in (minute, hour, hour*24, hour*168) if l % k == 0]
    elif u:
        cycles = {'B': [5, 260], 'D': [7, 365], 'W': [52],
                  'M': [12], 'Q': [4]}.get(u[0], [])
        a += [round(l/k) for l in cycles]
    return sorted({int(p) for p in a if 2 <= p <= n//2})


def smooth(x, p):
    # Centred p-term moving average with half endpoints for even p.
    c = np.empty(len(x)+1)
    c[0] = 0.
    np.cumsum(x, out=c[1:])
    s = (c[p:] - c[:-p]) / p
    v = np.empty_like(x)
    half = p//2
    v[:half], v[-half:] = s[0], s[-1]
    if p % 2 == 0:
        s = (s[:-1] + s[1:]) / 2
    v[half:-half] = s
    return v


def extra_period(x, ps):
    # Require a peak at both one and two repeats, distinct from the half lag.
    n = len(x)
    if n < 32:
        return
    z = x - smooth(x, n//4)
    power = abs(np.fft.rfft(z, 1 << (2*n-1).bit_length()))**2
    ac = np.fft.irfft(power)
    lag = np.arange(2, n//4+1)
    score = np.minimum(ac[lag], ac[2*lag]) - np.maximum(0., ac[lag//2])
    i = score.argmax()
    p = int(lag[i])
    if score[i] > ac[0]/2 and all(abs(q-p) > p/24 for q in ps):
        ps.append(p)
        ps.sort()


def seasons(x, ps):
    r = x.copy()
    out = []
    for p in ps:
        z = r - smooth(r, p)
        # Average the last seven cycles at each phase.
        blocks = np.zeros(((len(z)+p-1)//p, p))
        blocks.ravel()[:len(z)] = z
        s = np.cumsum(blocks, axis=0)
        s[7:] -= s[:-7]
        s /= np.minimum(7, np.arange(1, len(s)+1))[:, None]
        s = s.ravel()[:len(z)]
        stop = len(z) - p//2
        y = z[p:stop]
        d = np.diff(z)
        ne = len(y) * min(1., np.sqrt(d@d / (z@z + EPS**2)))
        yy = y@y
        best = 0.
        for w in sorted({1, 2*(p//48) + 1}):
            v = smooth(s, w) if w > 1 else s
            a = v[:stop-p]
            xy = max(0., y@a)
            xx = a@a + EPS**2
            gain = xy*xy/xx
            reliable = 1 - (yy - gain) / (max(1, ne) * gain + EPS**2)
            if gain > best and reliable > 0:
                best = gain
                profile = v * min(1., xy/xx * reliable)
                delay = p//2 + w//2
        if best:
            out.append((p, profile, delay))
            r[p:] -= profile[:-p]
            r[:p] -= profile[:p]
    return r, out


def ar_path(r, o, h):
    # Stable Yule-Walker recursion. Propagate only the basis states.
    k = min(24, len(r)//8, o[0]+1)
    u = r - np.mean(r)
    c = np.array([u[i:]@u[:len(u)-i] for i in range(k+1)])
    if np.max(np.abs(c[1:])) <= 2*c[0]/np.sqrt(len(r)):
        return None
    c[0] = c[0] * (1 + 1/len(r)) + EPS**2
    idx = np.arange(k)
    T = np.eye(k, k, -1)
    T[0] = np.linalg.solve(c[np.abs(idx[:, None]-idx)], c[1:])
    basis = np.empty((h, k))
    basis[0] = T[0]
    l = 1
    while l < h:
        basis[l:2*l] = basis[:min(l, h-l)] @ T
        l *= 2
        if l < h:
            T = T @ T
    return basis.T


def models(x, r, season, o, i, h, H, d, j):
    # o stores the last observed index at each origin, i indexes o.
    c = np.concatenate(([0.], np.cumsum(r)))
    t = o + 1
    def avg(w):
        return (c[t] - c[t-w]) / w

    last = r[o]
    ema = r[0] + np.convolve(r-r[0], .4*.6**np.arange(32))[o]
    w = np.minimum(t//2, max(6, H))
    drift = (avg(w) - avg(2*w)) * 2 / w
    level = avg(np.minimum(t, max(32, H*2)))
    # Guard a long mean against a persistent change of level.
    short = np.minimum(t, 12)
    local = avg(short)
    c2 = np.concatenate(([0.], np.cumsum(r*r)))
    sd = np.sqrt(np.maximum(0., (c2[t]-c2[t-short])/short - local**2))
    level = local + np.clip(level-local, -2*sd, 2*sd)
    s = np.zeros(len(h))
    for p, profile, delay in season:
        end = o[i] - delay
        s += profile[end - (end-o[i]-h) % p]
    # Damped short tangent and slower drift at two strengths.
    step = last - r[o-1]
    run = np.minimum(h, 2*w[i])
    P = [s + last[i], s + ema[i], s + level[i],
         s + (ema[i]+last[i])/2 + .5*drift[i]*(.75+run),
         s + ema[i] + drift[i]*(1.5+run),
         s + last[i] - 4*np.expm1(-h/4)*step[i],
         s + local[i]]
    prior = [3, 3, 2, 3, 1, 1, 2]
    if season:
        p = season[-1][0]
        P.extend([x[o[i]], x[o[i]-(-h) % p]])
        prior.extend([1, 1])
    if len(r) >= 32:
        for diff in (False, True):
            series = r
            if diff:
                series = np.empty_like(r)
                series[0] = 0
                np.subtract(r[1:], r[:-1], out=series[1:])
                if series@series > r@r - r.sum()**2/len(r):
                    break
            B = ar_path(series, o, h[-1])
            if B is None:
                continue
            past = series[o[:, None]-np.arange(len(B))]
            if diff:
                B = B.cumsum(axis=1)
                anchor = last
            else:
                past -= level[:, None]
                anchor = level
            recent = past[:-1] @ B[:, d-1]
            effect = np.concatenate((recent[i[:-H], j], past[-1] @ B[:, -H:]))
            P.append(s + anchor[i] + effect)
            prior.append(1 if diff else 2)
    return np.array(P).T, prior


def blend(P, prior, truth, scale, d, j, h, n):
    # Pool nearby leads in log time for the absolute loss comparison.
    M = len(j)
    starts = np.searchsorted(j, np.arange(len(d)))
    counts = np.diff(np.append(starts, M))
    lg = np.log2(d)
    K = np.maximum(0., 1 - np.abs(lg[:, None] - lg)/1.5)
    K /= (K @ counts)[:, None]
    loss = P[:M] - truth[:, None]
    np.abs(loss, out=loss)
    loss /= scale[:, None]
    cost = K @ np.add.reduceat(loss, starts, axis=0) + EPS
    power = 4 + np.minimum(20, np.sqrt(n/d))
    W = prior * (cost.min(1)[:, None] / cost)**power[:, None]
    W /= W.sum(1)[:, None]
    wh = np.array([np.interp(h, d, a) for a in W.T]).T
    fit = np.einsum('ij,ij->i', W[j], P[:M])
    pred = np.einsum('ij,ij->i', wh, P[M:])
    err = (truth - fit) / scale
    mae = np.add.reduceat(abs(err), starts)
    size = .5 * (K @ mae + mae/counts) + EPS
    # Forecast distances beyond the observed range.
    growth = np.clip(np.log(size[-1]/size[0]) / np.log(max(2, d[-1])), 0, .6)
    spread = np.interp(h, d, size) * np.maximum(1, h/d[-1])**growth
    return pred, fit, err / size[j], spread


def quantiles(x):
    a = np.sort(x)
    t = (len(a)-1)*Q
    i = t.astype(int)
    return a[i] + (a[np.minimum(i+1, len(a)-1)] - a[i])*(t-i)


def calibrate(err, d, j, lead, n):
    knots = d[np.searchsorted(d, 2**np.arange(int(np.log2(d[-1]))+1))]
    knots = np.unique(np.append(knots, d[-1]))
    starts = np.searchsorted(d[j], knots/2)
    ends = np.searchsorted(d[j], 2*knots+1)
    curves = []
    for h, a, b in zip(knots, starts, ends):
        q = quantiles(err[a:b])
        independent = n / h
        q -= q[4] * (8/(8+independent))
        weight = 1 / (1 + 6/len(err[a:b]) + 1/independent)
        curves.append(weight*q + (1-weight)*NORMAL)
    return np.array([np.interp(lead, knots, row) for row in np.array(curves).T])


def conditional(pred, fit, truth, n):
    # Local empirical distributions retain atoms, particularly at zero.
    order = np.argsort(fit)
    f, y = fit[order], truth[order]
    groups = min(16, max(1, n//32))
    if groups == 1:
        return quantiles(y)[:, None]
    knots = np.unique(f[np.linspace(0, len(f)-1, groups+1).astype(int)])
    radius = len(f)//groups
    a = np.searchsorted(f, knots)
    b = np.searchsorted(f, knots, side='right')
    qs = [quantiles(y[max(0, i-radius):j+radius]) for i, j in zip(a, b)]
    return np.array([np.interp(pred, knots, row) for row in np.array(qs).T])


def forecast(x, H, ps, observed, zeros, lead):
    n = len(x)
    extra_period(x, ps)
    r, season = seasons(x, ps)
    start = max(3, n//8, *(p+lag-1 for p, _, lag in season))
    # Stratified origins, staggered to avoid locking onto a calendar phase.
    count = min(n-1-start, 128)
    u = np.arange(count)
    o = start + ((u + (u*.618034) % 1)*(n-1-start)/count).astype(int)
    o[-1] = n-2
    o = np.append(o, n-1)
    limit = min(lead[-1], n//3, n-1-start)
    d = np.unique(np.exp(np.linspace(0, np.log(limit), 32)).round().astype(int))
    targets = o[None, :-1] + d[:, None]
    mask = targets < n
    if not observed.all():
        known = mask & observed[targets.clip(max=n-1)]
        paired = known & observed[o[:-1]]
        if paired.any():
            known = paired
        good = known.any(axis=1)
        d, mask = d[good], known[good]
    j, i = np.nonzero(mask)
    truth = x[o[i]+d[j]]
    rows = np.concatenate((i, np.full(H, count)))
    h = np.concatenate((d[j], lead))
    P, prior = models(x, r, season, o, rows, h, H, d, j)
    delta = np.abs(np.diff(r))
    base = delta.mean() + EPS
    v = np.concatenate(([0.], np.cumsum(delta-base)))
    vol = base + (v[o]-v[np.maximum(0, o-32)])/32
    vol = np.sqrt(np.clip(vol/base, .125, 8.))
    pred, fit, err, width = blend(P, prior, truth, vol[i], d, j, lead, n)
    z = calibrate(err, d, j, lead, n)
    # An error-dependent ridge shrinks level effects for weak forecasts.
    if n >= 32:
        center = fit.mean()
        u, e = fit-center, truth-fit
        slope = (u @ np.minimum(np.abs(err), 3.)) / (u@u + e@e + EPS)
        width *= np.clip(1 + slope*(pred-center), .5, 2.)
    answer = pred + z * (width*vol[-1])
    if zeros >= .1:
        mad = np.abs(truth - np.median(truth)).mean()
        mix = min(1., 2*zeros, np.abs(fit-truth).mean()/(mad+EPS))
        local = conditional(pred, fit, truth, observed.sum())
        answer = (1-mix)*answer + mix*local
    return answer


@np.errstate(all='ignore')
def predict(y, H, m, freq):
    """Return nine marginal quantiles, with leads in the second dimension."""
    y = np.asarray(y, dtype=float)[-8192:]
    finite = np.isfinite(y)
    obs = np.flatnonzero(finite)
    if not len(obs):
        return np.zeros((9, H))
    complete = len(obs) == len(y)
    v = y if complete else y[obs]
    lo, hi = v.min(), v.max()
    if lo == hi:
        return np.full((9, H), v[0])
    a = np.abs(v[v != 0]) if lo <= 0 <= hi else np.abs(v)
    one_side = lo >= 0 or hi <= 0
    zeros = (len(v)-len(a))/len(v) if one_side else 0.
    k = (len(a)-1)//2
    unit = np.partition(a, k)[k]
    vals = np.clip(v/unit, -1e6, 1e6)
    if one_side:
        vals = np.arcsinh(vals)
    if len(vals) >= 8:
        # Only replace isolated excursions well outside the central range.
        a = max(1, len(vals)//20)
        s = np.partition(vals, [a, len(vals)-1-a])
        band = 3*(s[-1-a]-s[a])
        if (band or not zeros) and vals.max()-vals.min() > band:
            left, right = np.roll(vals, 1), np.roll(vals, -1)
            left[0], right[-1] = vals[1], vals[-2]
            spike = ((vals > np.maximum(left, right)+band) |
                     (vals < np.minimum(left, right)-band))
            vals[spike] = (left[spike]+right[spike])/2
    offset = np.median(vals)
    amp = np.max(np.abs(vals-offset))
    if not amp:
        return np.full((9, H), np.partition(v, len(v)//2)[len(v)//2])
    x = (vals-offset)/amp
    if not complete:
        x = np.interp(np.arange(obs[0], obs[-1]+1), obs, x)
    gap = len(y)-1-obs[-1]
    ps = periods(m, freq, len(x))
    lead = gap + np.arange(1, H+1)
    if len(v) < 8:
        noise = np.mean(abs(np.diff(vals))/np.sqrt(np.diff(obs)))/amp
        z = x[-1] + NORMAL[:, None]*noise*np.sqrt(lead/2)
    else:
        observed = finite[obs[0]:obs[-1]+1]
        z = forecast(x, H, ps, observed, zeros, lead)
    extra = min(amp, 1.) if one_side else amp
    z = np.clip(z*amp + offset, vals.min()-extra, vals.max()+extra)
    if one_side:
        z = np.sinh(z)
    result = np.nan_to_num(z*unit, nan=v[-1])
    if lo >= 0:
        result = np.maximum(result, 0.)
    if hi <= 0:
        result = np.minimum(result, 0.)
    if zeros and np.all(v == np.rint(v)):
        result = np.rint(result)
    return np.maximum.accumulate(result, axis=0)
