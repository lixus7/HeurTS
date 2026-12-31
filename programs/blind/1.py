import numpy as np


def _acf(x):
    z = x-x.mean()
    a = np.fft.rfft(z,1 << (2*len(z)-1).bit_length())
    r = np.fft.irfft(a.real**2 + a.imag**2)[:len(z)]
    r /= r[0] + 1e-15
    return r


def _cycles(x, m, freq):
    n = x.size
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    day = {'S':86400, 'SEC':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}.get(unit)
    if day:
        cal = [day, 7*day, 365*day]
    else:
        cal = [{'B':5, 'W':52, 'M':12, 'MS':12, 'ME':12, 'Q':4, 'QE':4}.get(unit, 1)]
    cal = [round(p/step) for p in cal]
    periods = [m] if 1 < m and 4*m <= 3*n else []
    # Prefer calendar cycles. Search for a repeated peak above the local
    # autocorrelation background as well, particularly for unknown sampling.
    candidates = [p for p in cal if 1 < p <= n//2 and p != m]
    r = None
    if n >= 24:
        r = _acf(x)
        # A secondary calendar cycle needs some evidence in the history.
        candidates = [p for p in candidates if r[p] > max(.08,1.5/np.sqrt(n))]
        j = np.arange(2, n//3+1)
        contrast = r[j] - (r[j//2] + r[j+j//2])*.5
        score = r[j] + .5*contrast
        score[(r[j] < r[j-1]) | (r[j] <= r[j+1]) | (j == m)] = -1
        i = score.argmax()
        if score[i] > max(.28, 3/np.sqrt(n)) and contrast[i] > .12:
            candidates.append(int(j[i]))
        candidates.sort(key=lambda p: r[p] + .5*(r[p]-r[p//2]) + .18*(p in cal),
                        reverse=True)
    for p in candidates:
        if p not in periods and len(periods) < 2:
            periods.append(p)
    return periods, r


def _ar(x, periods, origins, leads, i, j, future, acf):
    # Direct linear projections. Use prefix autocovariances for validation
    # and refit on the full history at the forecast origin.
    def project(t, h, c):
        n = len(c)
        lags = list(range(min(12,n//6)))
        for p in periods:
            lags.extend([p-1,p,p+1,2*p,3*p,7*p])
        lags = np.array(sorted({p for p in lags if p < n*.8}))
        gram = c[np.abs(lags[:,None]-lags)]
        gram.flat[::lags.size+1] += .005 + .5*lags.size/n
        mu = x[:n].mean()
        coef = np.linalg.solve(gram, x[t-1-lags[:,None]]-mu)
        return mu + c[np.minimum(h[:,None]+lags,n-1)] @ coef

    back = project(origins[:-1],leads,_acf(x[:origins[0]]))
    fwd = project(origins[-1:],future,acf)
    return np.concatenate((back[i,j],fwd[:,0]))


def _models(x, t, h, periods, H):
    n = len(x)
    cs = np.concatenate(([0.], x.cumsum()))

    def avg(w):
        return (cs[t]-cs[t-w])/w

    base = max(8, H, periods[0] if periods else 1)
    slow = avg(np.minimum(t, 4*base))
    last = x[t-1]
    models = [last, avg(np.minimum(t,5)), avg(np.minimum(t,base)), slow]
    # A local line through two neighbouring block means. Integrate its
    # slope with exponential damping, starting at the newer block centre.
    for span in (max(2,round(np.sqrt(H))), base):
        w = np.minimum(span, t//2)
        end = avg(w)
        slope = 2*(end-avg(2*w))
        models.append(end + slope*((w-1)/(2*w) - 2*np.expm1(-h/(2*w))))

    # Let short-term shocks persist while extrapolating half of the
    # longer-term drift, even if an extrapolated line misses the level.
    models.append(last - slope*np.expm1(-h/(2*w)))

    for p in periods:
        # Cumulative sums along columns of equal seasonal phase.
        pad = np.zeros((2+n//p,p))
        pad[1:].ravel()[:n] = x
        np.cumsum(pad, axis=0, out=pad)
        ps = pad.ravel()
        enough = t >= p
        cycles = np.maximum(1,t//p)
        ahead, phase = np.divmod(h-1,p)
        end = t + phase
        level = avg(np.minimum(p,t))
        for k in (1,4,24):
            count = np.minimum(k,cycles)
            wave = (ps[end]-ps[end-count*p])/count
            models.append(np.where(enough,wave,slow))
            if k == 4:
                profile = wave - avg(np.minimum(t,count*p))
                # The last observation's own phase has one fewer
                # predecessor at origins exactly on a cycle boundary.
                prev = np.minimum(k,np.maximum(1,(t-1)//p))
                prior = (ps[t-1]-ps[np.maximum(0,t-1-prev*p)])/prev
                shifted = wave + last - prior
        adj = level + profile
        models.append(np.where(t > p,shifted,last))
        models.append(np.where(enough,adj,slow))
        # Estimate a change per cycle using whole cycles only.
        u = min(4,max(1,base//p))
        k = np.minimum(u,cycles//2).clip(1)
        w = np.minimum(k*p,t//2)
        delta = 2*(avg(w)-avg(2*w))/k
        trend = -2*k*np.expm1(-(1+ahead)/(2*k))*delta
        models.append(np.where(t >= 2*p,adj+trend,models[-1]))
    return models


def _weights(errors, bins, centres, n):
    # Reduce the influence of surprises shared by the entire panel.
    # Pack one regularised linear system per lead group for a batch solve.
    trust = np.sqrt(np.minimum(1., n/(12*centres)))
    d = len(errors)
    gram = np.empty((len(bins), d, d))
    root = np.empty((len(bins), d))
    loss = np.abs(errors)
    scales = loss.mean(axis=0)
    for i, section in enumerate(bins):
        scale = scales[section]
        obs = 1/np.maximum(scale, 4*scale.mean()+1e-12)
        obs /= obs.sum()
        mae = loss[:,section] @ obs + 1e-10
        best = mae.min()
        prior = (best/mae)**(2+5*trust[i])
        prior /= prior.sum()
        # One reweighted least-squares step towards absolute loss. Solve
        # in scaled coordinates so a nearly perfect model is harmless.
        e = errors[:,section]/best
        r = obs/np.maximum(.15, np.abs(prior @ e))
        root[i] = np.sqrt(prior)
        e *= root[i,:,None]
        gram[i] = (e*r) @ e.T
        gram[i].flat[::d+1] += .035+.22*(1-trust[i])
    v = root*np.linalg.solve(gram, root[:,:,None])[:,:,0].clip(0)
    return v/v.sum(axis=1,keepdims=True)


_Q = np.arange(1,10)/10


def _intervals(pred, target, future, lead, n, atom):
    error = target-pred
    q = np.sort(error)[np.rint(_Q*(len(error)-1)).astype(int)]
    # Shrink systematic corrections if a few long stretches account for
    # most of the evidence. Preserve asymmetric tails.
    q -= q[4]*(lead/(lead+.18*n))
    out = future + q[:,None]
    if atom:
        mass = np.mean(target == 0)
    if len(error) >= 96:
        # Conditional errors matter for intermittent demand and for
        # seasonal peaks whose noise differs from the quiet phases.
        order = np.argsort(pred)
        parts = order[:len(order)//4*4].reshape(4,-1)
        centres = pred[parts].mean(axis=1)
        span = centres[-1]-centres[0]
        if span > 1e-9:
            local = np.sort(error[parts],axis=1)[:,np.rint(_Q*(parts.shape[1]-1)).astype(int)].T
            mix = .8*span/(span + q[-1]-q[0]+1e-10)*min(1., n/(16*lead))
            for j in range(9):
                out[j] += mix*(np.interp(future,centres,local[j])-q[j])
            if atom:
                rates = np.mean(target[parts] == 0, axis=1)
                mass = np.interp(future,centres,rates)
    if atom:
        # Additive errors can smear the probability mass at exactly zero.
        # Only snap predictions within the range supported by validation.
        zeros = np.sort(pred[target == 0])
        if zeros.size:
            limit = zeros[int(.9*(zeros.size-1))]
            out[(_Q[:,None] <= mass) & (future <= limit+1e-10)] = 0.
    return out


def _forecast(x, valid, H, gap, config, floor):
    periods, acf = config
    n = x.size
    # Sample origins without synchronising their phase with any one cycle.
    first = max(2,n//3,n-max(12*H,512,4*max(periods,default=1)))
    # A filled value at an origin could have used its own future.
    possible = np.flatnonzero(valid[first-1:-1])+first
    count = min(48,len(possible))
    if count < 2:
        return np.broadcast_to(np.quantile(x[valid],_Q)[:,None],(9,H))
    a = np.arange(count)
    stride = len(possible)/count
    idx = (a*stride + (a*.618034%1)*(stride-1)).astype(int)
    origins = np.concatenate((possible[idx],[n]))
    limit = min(H+gap, n//2)
    leads = np.unique(np.rint(np.linspace(1,np.sqrt(limit),36)**2).astype(int))
    index = leads[:,None]+origins[None,:-1]-1
    i,j = np.nonzero((index<n) & valid[np.minimum(index,n-1)])
    target = x[index[i,j]]
    if len(i) < 2:
        return np.broadcast_to(np.quantile(x[valid],_Q)[:,None],(9,H))
    oi = np.concatenate((j,np.full(H,count)))
    h = np.concatenate((leads[i], gap+np.arange(1,H+1)))
    models = _models(x,origins[oi],h,periods,H)
    if first >= 5:
        # A sample median is particularly useful when the mode is zero.
        w = min(31,first)
        block = x[origins[:,None]-np.arange(1,w+1)]
        models.append(np.partition(block,w//2)[:,w//2][oi])
    if n >= 48:
        models.append(_ar(x,periods,origins,leads,i,j,h[-H:],acf))
    mat = np.array(models).clip(-1,2)
    atom = floor == 0 and np.mean(x == 0) >= .1
    if floor is not None and floor < .5:
        np.maximum(mat, -floor/(1-floor), out=mat)
    # Each bin covers a factor of three in lead time. Skip empty bins.
    cuts = np.searchsorted(h[:-H], [2,6,16,47,141,422])
    edges = [0]
    for cut in cuts:
        if cut-edges[-1] >= 9 and len(i)-cut >= 9:
            edges.append(cut)
    edges.append(len(i))
    bins = [slice(a,b) for a,b in zip(edges,edges[1:])]
    centres = np.array([h[section].mean() for section in bins])
    past = mat[:,:len(i)]
    errors = past-target
    if floor is not None:
        # Difference of squares gives loss on the original scale.
        errors *= (1-floor)*(past+target)+2*floor
    weights = _weights(errors,bins,centres,n)
    predictions = weights @ mat
    # Interpolate in log horizon, keeping each seasonal phase intact.
    b = np.interp(np.log(h[-H:]),np.log(centres),np.arange(len(bins)))
    bounds = np.searchsorted(b,np.arange(-1,len(bins)+1))
    out = np.zeros((9,H))
    for k, section in enumerate(bins):
        lo,hi = bounds[k],bounds[k+2]
        if hi > lo:
            future = predictions[k,len(i)+lo:len(i)+hi]
            band = _intervals(predictions[k,section],target[section],
                              future,centres[k],n,atom)
            out[:,lo:hi] += band*(1-np.abs(b[lo:hi]-k))
    return out


def predict(y, H, m, freq):
    """Return the nine deciles of the next H observations, in rows."""
    y = np.asarray(y,dtype=float)
    real = np.flatnonzero(np.isfinite(y))

    def flat(value):
        return np.full((9,H),value,dtype=float)

    if real.size == 0:
        return flat(0.)
    v = y[real]
    low, high = v.min(),v.max()
    if low == high or H == 0:
        return flat(low)
    gap = len(y)-1-real[-1]
    real -= real[0]
    # Clip on the original scale so that one astronomically large value
    # cannot make ordinary observations underflow during normalisation.
    k = len(v)//20
    if k:
        l,r = np.partition(v,[k,len(v)-1-k])[[k,len(v)-1-k]]
        if r > l:
            with np.errstate(over='ignore'):
                margin = 3*(r-l)
                v = np.clip(v,l-margin,r+margin)
    scale = np.max(np.abs(v))
    sign = -1 if high <= 0 else 1
    positive = low >= 0 or high <= 0
    v = sign*(v/scale)
    if positive:
        v = np.sqrt(v)
    offset = v.min()
    size = v.max()-offset
    if size == 0:
        return flat(y[-1-gap])
    v = (v-offset)/size
    n = real[-1]+1
    valid = np.zeros(n,bool)
    valid[real] = True
    x = v if real.size == n else np.interp(np.arange(n),real,v)
    if n < 5:
        out = .5*flat(x[-1])+.5*np.quantile(v,_Q)[:,None]
    else:
        floor = offset if positive else None
        out = _forecast(x,valid,H,gap,_cycles(x,int(m),freq),floor)
    out = offset + size*out
    if positive:
        out = np.maximum(0,out)**2
    if sign < 0:
        out = -out[::-1]
    with np.errstate(over='ignore'):
        out *= scale
    if not np.isfinite(out).all():
        np.nan_to_num(out,copy=False)
    return np.maximum.accumulate(out,axis=0)
