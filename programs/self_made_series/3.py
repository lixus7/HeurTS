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
    return sorted({int(p) for p in [m] + lags if 2 <= p <= 2*n//3 and p == int(p)})


def _cycle(z, p):
    # Estimate the repeating shape separately in broad and fine frequency bands.
    c = min(len(z)//p, 40)
    if c == 1:
        old = z[:-p]
        new = z[p:]
        if p<10 or np.mean((new-old)**2) > .65*z.var():
            return np.zeros(p)
        a = np.array([z[-p:],z[-p:]])
    else:
        a = z[-c*p:].reshape(c,p)
    level = a.mean(1)
    drift = (level[-1]-level[0])/max(1,c-1)
    a = a-level[:,None]-drift*((np.arange(p)-(p-1)/2)/p)
    if p < 10:
        shape = a.mean(0)
        noise = ((a-shape)**2).sum()/(c*(c-1))
        return shape*max(0.,1-1.5*noise/(shape@shape+1e-24))
    v = np.fft.rfft(a)[:,1:]
    mean = v.mean(0)
    power = abs(mean)**2
    noise = (abs(v-mean)**2).mean(0)/max(1,c-1)
    if c == 1:
        noise[:] = power.mean()*2
    cuts = np.array([i for i in (0,1,4,16,64) if i<len(mean)])
    gain = np.maximum(0,1-1.5*np.add.reduceat(noise,cuts)/
                      (np.add.reduceat(power,cuts)+1e-20))
    mean *= np.repeat(gain,np.diff(np.r_[cuts,len(mean)]))
    return np.fft.irfft(np.r_[0,mean],n=p)


def _extra_period(z):
    n = len(z)
    if n < 36:
        return 0
    w = min(n//6,int(2*np.sqrt(n)))
    u = np.arange(n)
    l,r = np.maximum(0,u-w),np.minimum(n,u+w+1)
    sums = np.r_[0,z.cumsum()]
    d = z-(sums[r]-sums[l])/(r-l)
    ft = np.fft.rfft(d,1 << (2*n-1).bit_length())
    ac = np.fft.irfft(ft.real**2+ft.imag**2)
    # Compare multiple repeats with the intervening half-periods.
    p = np.arange(2,n//5+1)
    peaks = (ac[p]+ac[2*p]+ac[3*p])/3
    score = peaks-.5*ac[p//2]
    i = score.argmax()
    if peaks[i]>.24*ac[0] and score[i]>.32*ac[0]:
        return int(p[i])
    return 0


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
        rows = [x.take(t, axis=1)]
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
    err = y - (prior[:,None] @ x)[:,0]
    a = np.abs(err).mean(1, keepdims=True) + 1e-10
    # A diagonal floor also protects the solve for duplicate seasonal rows.
    ridge = penalty * a*a + 1e-10
    weights = np.ones_like(err)
    d = np.arange(prior.shape[1])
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


def _quantiles(y, resid, loc, sparse, stretch, support):
    k = y.shape[1]
    # Overlapping horizons can leave very few independent errors.
    e = resid - resid.mean(1, keepdims=True)
    rho = (e[:, 1:]*e[:, :-1]).sum(1) / ((e*e).sum(1) + 1e-24)
    rho = np.maximum(0., rho)
    eff = np.maximum(1., k*(1-rho)/(1+rho))
    q = _deciles(resid)
    if k >= 64:
        recent = _deciles(resid[:, -max(32, k//4):])
        q += np.minimum(.5, np.minimum(eff,support)[:, None]/128)*(recent-q)
    center = loc + (q[:, 4]*eff/(eff+4)*support/(support+6))[:, None]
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
        # Weak phase variation may just be due to sampling noise.
        for i in range(len(y)):
            if 2*np.abs(resid[i]).mean() >= np.abs(y[i]-y[i].mean()).mean():
                if fitted[i].var()*k < 16*resid[i].var():
                    pred[i] = _deciles(y[i])[:,None]
                else:
                    for j in range(9):
                        pred[i,j] = np.interp(loc[i],knots[i],vals[i,:,j])
    return pred


def _forecast(z, good, h, periods, sparse):
    n = len(z)
    idx = np.arange(n+h[-1])
    fixed = np.zeros(len(idx))
    periods = [p for p in periods if 2*p<=n or np.mean((z[p:]-z[:-p])**2)<.65*z.var()]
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
    # A direction persisting into the last third deserves more extrapolation.
    k = max(5,n//3)
    x = past[-k:]-past[-k:].mean()
    recent = x @ z[-k:]/(x @ x)
    sd = np.abs(np.diff(z)).mean()
    match = np.clip((slope*recent + (sd/k)**2)/(slope*slope + 2*(sd/k)**2+1e-20),0,1)
    slope *= strength * (.2+.8*match)
    time[n:] = past[-1] + n/3 * np.log1p(3*(time[n:]-past[-1])/n)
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
    k = min(count.min(), 384)
    r = np.arange(k)
    # Golden ratio and sqrt(2) fractional parts avoid a fixed calendar stride.
    j = targets[(start + (r + (r*0.618033989+a*0.414213562) % 1)*count/k).astype(int)]
    lead = np.maximum(1, np.rint(a*(0.5 + r*0.414213562 % 1)).astype(int))
    t = np.maximum(0, j-lead)
    all_x = design(np.concatenate((t.ravel(), np.full_like(h, n-1))),
                   np.concatenate((j.ravel(), future)))
    x = all_x[:, :t.size].reshape(-1, len(a), k).swapaxes(0, 1)
    test = all_x[:, t.size:]
    # A plateau of the variogram suggests reversion rather than diffusion.
    delta = z[j]-z[t]
    power = np.mean(abs(delta),axis=1,keepdims=True)**2
    plateau = np.clip((power/(z.var()+1e-16)-.45)*1.5,0,1)
    plateau[1:] *= np.clip(2*power[:-1]/(power[1:]+1e-16)-.7,0,1)
    plateau *= np.minimum(1,n/(12*a))
    before = prior * (1-.8*plateau)
    overlap = a*persistence*(1-plateau)
    penalty = 7 + 2*(np.minimum(scales,a)+overlap)*k/count
    beta, resid = _regress(x, z[j]-base[t], before, penalty, sparse)
    loc = offset + beta @ test
    # Weak long-term direction: hedge long horizons toward a slower level.
    anchor = z.mean()+fixed[future]
    blend = .45*(1-strength)*np.minimum(1,8*a/n)
    loc += blend*(anchor-loc)
    stretch = np.sqrt(1+len(prior)/k+2*overlap/count) * np.maximum(1., h/cap)**(0.5*persistence)
    if k>=96 and not sparse:
        # Do quiet or turbulent stretches predict future absolute errors?
        d = abs(np.diff(z))
        u = np.r_[0.,np.minimum(d,5*d.mean()).cumsum()]
        w = 24
        rough = (u-u[np.maximum(0,np.arange(n)-w)])/w
        rough[:w] = rough.mean()
        signal = rough/(rough.mean()+1e-12)
        g = signal[t]
        g -= g.mean(1,keepdims=True)
        dev = abs(resid)
        dev = np.minimum(dev/(dev.mean(1,keepdims=True)+1e-12),4.)
        gain = np.clip((g*dev).sum(1,keepdims=True)/((g*g).sum(1,keepdims=True)+.06*k),0,1)
        stretch *= np.clip(1+gain*(signal[-1]-1),.4,2.5)
    pred = _quantiles(z[j]+fixed[j], resid, loc, sparse, stretch, n/a[:,0])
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
        # Isolated large reversals have little information about the next level.
        if len(u)>=20 and not sparse:
            d = np.abs(np.diff(u))
            limit = 5*np.partition(d,len(d)*3//4)[len(d)*3//4]
            if limit>0:
                left, right = u[:-2], u[2:]
                peak = np.minimum(abs(u[1:-1]-left),abs(u[1:-1]-right))
                bad = (peak>limit) & (abs(left-right)<.6*peak)
                for p in _periods(m, freq, len(u)):
                    pair = bad[p:] & bad[:-p]
                    bad[p:] &= ~pair
                    bad[:-p] &= ~pair
                u[1:-1][bad] = ((left+right)*.5)[bad]
                if bad.sum()>=2 and np.max(abs(u[-2:]-u[-3]))>1.5*limit:
                    u[-2:] = np.where(abs(u[-2:]-u[-3])>limit,u[-3],u[-2:])
                elif bad.sum()>=2 and abs(u[-1]-u[-2])>1.5*limit:
                    u[-1] = u[-2]
        pivot = 0.
        if positive and u.max() > 2*u.min() and (sparse or u.max()-center > 1.4*(center-u.min())):
            pivot = max(np.median(u[u>0]), 1e-6)
            if not sparse and len(u)>=32:
                d = abs(np.diff(u))
                high = u[:-1]+u[1:]>2*center
                if high.any() and (~high).any() and d[high].mean()>1.3*d[~high].mean():
                    pivot *= .35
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
