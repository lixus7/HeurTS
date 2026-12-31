import numpy as np

Q=np.arange(1, 10)/10


def predict(y, H, m, freq):
    """Return nine deciles, from 0.1 through 0.9, in rows."""
    y = np.asarray(y, float)
    j = np.flatnonzero(np.isfinite(y))
    if not len(j):
        return np.zeros((9, H))
    z = y[j]
    m = max(1, int(m))
    if m>len(y):
        m = 1
    gap = len(y)-1-j[-1]
    with np.errstate(all='ignore'):
        if len(z)>=6:
            # A single isolated outlier must not set the scale.
            a, b = np.partition(z, [1, len(z)-2])[[1, -2]]
            if b>a or len(z)>=12:
                z = z.clip(a-5*(b-a), b+5*(b-a))
        lo, hi = z.min(), z.max()
        if lo==hi:
            return np.full((9, H), lo)
        scale = max(abs(lo), abs(hi))
        v = z/scale
        if len(z)<6:
            p = .5*(np.quantile(v, Q)[:, None]+v[-1])
            p = np.repeat(p, H, axis=1)
        else:
            valid = np.isfinite(y[j[0]:j[-1]+1])
            x = np.interp(np.arange(len(valid)), j-j[0], v)
            changes = np.flatnonzero(x[1:]!=x[:-1])
            if len(changes)==1 and len(x)-changes[0]>=4:
                return np.full((9, H), z[-1])
            p = _forecast(x, H, m, freq, gap, valid)
        p = np.clip(np.nan_to_num(p), 0 if lo>=0 else -4, 0 if hi<=0 else 4)
        out = np.nan_to_num(p*scale)
        if lo>=0 and np.all(y[j]==np.rint(y[j])) and np.median(y[j])<10:
            out = np.rint(out)
        return np.maximum.accumulate(out, axis=0)


def _forecast(x, H, m, f, gap, valid):
    n = len(x)
    slow = f in ('M', 'Q', 'A', 'Y')
    # Repeat a deterministic pattern only after three complete cycles.
    if valid.all():
        lags = np.flatnonzero(x[-2:-(n//3)-2:-1]==x[-1])+1
        for lag in ([m] if 3*m<=n else [])+list(lags[:6]):
            if np.array_equal(x[lag:], x[:-lag]):
                return np.tile(x[-lag+(gap+np.arange(H))%lag], (9, 1))
    if f=='D' and m==1:
        m = 7
    # t is the number of observations available to each forecast.
    # Stack backtests and the actual H forecasts to reuse candidate code.
    start = max(1, min(n//2, max(2*m, n//5)))
    if f in ('D', 'W'):
        start = max(start, min(365 if f=='D' else 52, n//2))
    if m>=12 and not slow:
        start = max(start, min(7*m, n//2))
    length = min(n-start, max(10*H, 22*m, 180))
    L = min(H, max(1, (n-start)//2))
    hs = np.unique(np.rint(1+(L-1)*np.linspace(0, 1, min(24, 2*L))**1.5).astype(int))
    k = min(length, 600//len(hs))
    u = (np.arange(k)[:, None]+(np.arange(len(hs))*.618034%1))/k
    i = n-1-(u*np.minimum(length, n-start-hs+1)).astype(int)
    ok = valid[i] & valid[i-hs]
    h = np.r_[np.broadcast_to(hs, i.shape)[ok], np.arange(1, H+1)+gap]
    t = np.r_[i[ok]-h[:-H]+1, np.full(H, n)]
    truth = x[i[ok]]
    if len(truth)<2:
        return np.tile(np.quantile(x[valid], Q)[:, None], H)
    cs = np.r_[0., np.cumsum(x)]
    def avg(w, end=t):
        b = np.maximum(0, end-w)
        return (cs[end]-cs[b])/(end-b)
    def median(w):
        return np.sort(x[np.maximum(0, t[:, None]-np.arange(1, w+1))], axis=1)[:, w//2]

    last = x[t-1]
    fast = avg(4)
    w = max(8, m)
    level = avg(w)
    long = avg(4*w)
    models = [last, fast, level, long, median(9)]

    damp = H*(1-np.exp(-h/H))
    if slow:
        # Damped drift, measured over one to several cycles
        for r in (max(m, 3), max(3*m, 8)):
            b = np.maximum(1, t-r)
            v = (last-x[b-1])/np.maximum(t-b, 1)
            models.append(last+v*damp)
        models.append(.7*last+.3*fast+.5*v*h)
        models.append(.5*(fast+last)+v*h)
        models.append(last+(last-x[np.maximum(0, t-3)])*.25*h)

        d = max(4, m)
        for r in [d, 3*d]:
            # slope from adjacent blocks
            b = np.maximum(1, t-r)
            v = (avg(r)-avg(r, b))/r
            models.append(avg(r)+v*((r-1)/2+damp))
            models.append(fast+v*damp)

        # Long trend and partially smoothed anchor
        r = max(3*m, 10)
        l = np.minimum(t, r)
        cv = np.r_[0., (x*np.arange(n)).cumsum()]
        v = 12*((cv[t]-cv[t-l])/l-(t-(l+1)/2)*avg(r))/np.maximum(l*l-1, 1)
        anchor = .7*last+.3*fast
        theta = anchor+v*(.5*h+.5)
        models.extend([theta, avg(r)+v*((l-1)/2+h), anchor+v*h])
    else:
        models.append(avg(max(60, 12*m)))
        # Mean reversion and short momentum
        models.append(long+(last-long)*np.exp(-h/max(4, m//3)))
        v = (last-x[np.maximum(0, t-3)])*.5
        d = min(6, H/2)
        models.append(last+v*d*(1-np.exp(-h/d)))
        models.append(last+(last-fast)*(1-np.exp(-h/d)))
    if f=='W':
        for r in (4, 12):
            v = (avg(r)-avg(r, np.maximum(1, t-r)))/r
            models.append(fast+v*damp)

    def season(s):
        # Same phase at the most recent occurrence and up to 11 earlier ones.
        ix = t-s+(h-1)%s
        k = min(12, n//s)
        past = x[np.maximum(0, ix[:, None]-s*np.arange(k))]
        num = (ix//s+1).clip(1, k)
        base = np.where(np.arange(k)<num[:, None], past, 0).sum(1)/num
        med = np.sort(past[:,:5], axis=1)[:, min(5, k)//2]
        med = np.where(num>=5, med, base)
        return past[:, 0], med, base

    if m>1 and n>=2*m:
        prev, med, base = season(m)
        models.extend([prev, med, base])
        delta = avg(m)-avg(m, np.maximum(1, t-m))
        models.append(prev+delta)
        dev = last-x[np.maximum(0, t-1-m)]
        models.append(prev+dev*np.exp(-h/m))
        center = avg(5*m)
        models.extend([med+level-center, base+last-avg(12*m)])
        if slow:
            # Estimate a seasonal shape after removing the level
            s = avg(m)
            adjust = s-avg(min(3*m, n), t)
            models.append(med+adjust)
            # Estimate detrended phase from recent years
            k = min(4, n//m)
            dist = ((h-1)//m+1)*m
            idx = t-1+h-dist
            num = np.minimum(np.arange(k)[:, None], idx//m)
            seq = x[idx-num*m]
            tr = (s-avg(m, np.maximum(1, t-(k-1)*m)))/((k-1)*m)
            trend = seq+(num*m+dist-h)*tr
            shape = trend.mean(0)
            models.extend([shape+tr*damp, shape+tr*h])
            if x.min()>=0:
                ratio = (s+1e-12)/(avg(k*m)+1e-12)
                models.append(seq.mean(0)*ratio)
                models.append(prev*((s+1e-12)/(s-delta+1e-12)).clip(.65, 1.6))
            g = np.maximum(1, t-2*m)
            slope = (avg(m)-avg(m, g))/(2*m)
            models.extend([prev+slope*((h-1)//m+1)*m, med+level-center+slope*(h+(m-1)/2)])
        elif m>=12:
            r = max(2, m//12)

            past_ends = t-np.arange(1, min(5, n//m)+1)[:, None]*m
            shift = avg(r)-np.mean(avg(r, np.maximum(1, past_ends)), 0)
            models.extend([med+shift*np.exp(-3*h/m), med+shift])

            def smooth(s, k):
                center = t-s+(h-1)%s
                idx = center-np.arange(0, min(k, n//s))[:, None]*s
                b = max(1, m//48)
                sm = avg(2*b+1, np.maximum(1, np.minimum(t, idx+b+1)))
                return np.sum(np.where(idx>=0, sm, 0), 0)/np.maximum(1, (idx>=0).sum(0))

            shape = smooth(m, 7)
            models.extend([shape, shape+shift*np.exp(-5*h/m)])
            models.append(base+(last-avg(12*m))*np.exp(-6*h/m))
            models.append(prev+dev)
            models.append(shape+(last-avg(12*m))*np.exp(-6*h/m))

    second = {'D':365, 'W':52}.get(f, 7*m if m>=12 and not slow else 0)
    if second and second!=m and n>second*1.25:
        week, wm, wa = season(second)
        models.extend([week, wm, wa])
        if f not in ('D', 'W'):
            weekly = smooth(second, 4)
            models.append(weekly)
            models.append(wm+avg(second)-avg(4*second))
            models.append(weekly+avg(second)-avg(4*second))
            models.append(wm+avg(m)-avg(m, np.maximum(1, t-second)))
            models.append(week+last-x[np.maximum(0, t-1-second)])
            if x.min()>=0:
                ratio = (avg(second)+1e-12)/(avg(4*second)+1e-12)
                models.append(wa*ratio.clip(.5, 2))
            models.append(wm+(.7*last+.3*fast-x[np.maximum(0, t-1-second)])*np.exp(-3*h/m))
        r = max(m, 4)
        off = avg(r)-avg(r, np.maximum(1, t-second))
        models.append(week+off*np.exp(-h/r))
        if f in ('D', 'W'):
            a = t-second+(h-1)%second
            r = 7 if f=='D' else 1
            seasonal = avg(2*r+1, np.minimum(t, np.maximum(1, a+r+1)))
            models.append(seasonal)
            if n>=2*second:
                models.append(seasonal+last-avg(2*r+1, np.maximum(1, t-second+r)))

    P = np.array(models)
    if x.min()>=0:
        P = P.clip(0)
    E = P[:,:-H]-truth
    # Fit the ensemble against out-of-sample absolute errors.
    scale = max(1e-15, np.abs(E).mean(1).min())
    fit = _combine(P, E, scale, slow, h, m, H, L)
    if slow:
        # Reduce drift when a seasonal lag already explains most variation.
        strength = 1.
        if m>1 and n>2*m:
            strength = min(1., np.mean(abs(x[m:]-x[:-m]))/(np.mean(abs(np.diff(x)))+1e-12))
        fit += .15*strength*(theta-fit).clip(-2*scale, 2*scale)
    return _calibrate(truth, fit, h, H, L, slow or n<4*H)


def _combine(P, E, scale, slow, h, m, H, L):
    """Compare each candidate alone and as a one-third addition to the blend."""
    E = E.clip(-12*scale, 12*scale)/scale

    if not slow and m>=12 and L>=3:
        # Refine weights for different lead ranges
        grid = np.array([1, max(2, min(m//3, L//3)), L])
        dist = np.log(h/grid[:, None])
        w = np.exp(-dist*dist*.75)
        w = w[:,:-H]+.1
        w /= w.sum(1)[:, None]
        loss = w@np.abs(E).T
        c = np.clip(1-np.abs(h-grid[1])/np.maximum(1, np.where(h<=grid[1], grid[1]-1, L-grid[1])), 0, 1)
        def blend(p):
            q = c[:p.shape[1]]
            return p[1]*q+np.where(h[:len(q)]<=grid[1], p[0], p[2])*(1-q)
        for j in range(3):
            a = np.exp(-20*(loss-loss.min(1)[:, None]))
            a /= a.sum(1)[:, None]
            if j<2:
                grad = np.abs(E+2*blend(a@E))@w.T
                loss += .5*(grad.T-loss)
        fit = blend(a@P)
    else:
        temp = 9 if slow else 18
        loss = np.abs(E).mean(1)
        for j in range(3):
            a = np.exp(-temp*(loss-loss.min()))
            a /= a.sum()
            if j<2:
                grad = np.abs(E+2*(a@E)).mean(1)
                loss += .5*(grad-loss)
        fit = a@P
    return fit


def _calibrate(truth, fit, h, H, L, short):
    """Interpolate empirical error deciles over lead time and level."""
    resid = truth-fit[:-H]
    # Quantile curves by horizon
    bins = np.unique(np.rint(np.geomspace(1, L, 6)).astype(int))
    quant = []
    for b in bins:
        sub = resid[(h[:-H]>=b*.55)&(h[:-H]<=b*1.75)]
        if len(sub)<10:
            sub = resid
        quant.append(np.sort(sub)[np.rint((len(sub)-1)*Q).astype(int)])
    bias = np.array([np.interp(h[-H:], bins, row) for row in np.array(quant).T])
    if short:
        bias -= bias[4]*.5
    elif len(resid)>120:
        # Learn how the dispersion depends on the predicted level
        j = np.argsort(fit[:-H])
        r = resid[j]
        size = max(60, len(j)//6)
        ix = np.linspace(0, len(j)-size, 10).astype(int)[:, None]+np.arange(size)
        curve = np.sort(r[ix], 1)[:, np.rint((size-1)*Q).astype(int)]
        pos = fit[j[ix[:, size//2]]]
        local = np.array([np.interp(fit[-H:], pos, row) for row in curve.T])
        q = np.sort(resid)[np.rint((len(resid)-1)*Q).astype(int)]
        width = (local[8]-local[0])/(q[8]-q[0]+1e-15)
        bias = .5*bias*(.5+.5*width.clip(0, 2))+.5*(local-.5*local[4])
    return fit[-H:]+bias
