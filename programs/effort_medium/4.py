import numpy as np


def _periods(x, m, freq):
    n = len(x)
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1)
    day = {'S':86400, 'T':1440, 'MIN':1440, 'H':24, 'D':1}.get(unit, 0) // max(k, 1)
    candidates = [m, day, 7*day]
    if day == 1:
        candidates.append(365)
    if unit in ('W','M','MS','ME','Q','QE','QS'):
        candidates.append(52 if unit == 'W' else 12 if unit[0]=='M' else 4)
    ps = list(dict.fromkeys(int(p) for p in candidates if 2 <= p <= n*2//3))
    # Search for an unlisted repeating pattern after removing slow drift.
    if n >= 64:
        z = x[-4096:]
        d = min(128, len(z)//8)
        c = np.concatenate(([0.], z.cumsum()))
        z = z[d-1:] - (c[d:]-c[:-d])/d
        z = z.clip(-4*z.std(), 4*z.std())
        size = 1 << (2*len(z)-1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(z, size))**2, size)[:len(z)//3+1]
        peaks = np.flatnonzero((ac[1:-1]>ac[:-2]) & (ac[1:-1]>=ac[2:]))+1
        if len(peaks):
            p = peaks[ac[peaks].argmax()]
            if ac[p] > .35*ac[0] and not any(p%a==0 for a in ps):
                ps.append(p)
    return ps[:4]


def _design(n, H, span):
    # Rows are (number of available observations, lead). Last H rows are live.
    stop = min(H, max(1, n//3))
    edges = [0, 1]
    while edges[-1] < stop:
        edges.append(min(stop, 3*edges[-1]+1))
    if len(edges)>3 and stop-edges[-2] < (edges[-2]-edges[-3])/2:
        edges.pop(-2)
    starts, leads, groups = [], [], []
    i = np.arange(96)
    grid = (i+((i*41+17)%96+.5)/96)/96
    for a,b in zip(edges, edges[1:]):
        low = max(2, n//4, n-span)
        count = n-b-low+1
        if count <= 0:
            continue
        width = b-a
        if count*width <= 96:
            h = np.repeat(np.arange(a+1,b+1), count)
            t = np.tile(np.arange(count),width)+low
        else:
            h = a+1+((i*.61803398875 % 1)*width).astype(int)
            t = low+(grid*(n-stop-low+1)).astype(int)
            tail = t > n-2*stop
            t[tail] += ((stop-b)*(t[tail]-n+2*stop)/stop).astype(int)
        starts.append(t)
        leads.append(h)
        groups.append(len(h))
    return np.concatenate(starts+[np.full(H,n)]), np.concatenate(leads+[np.arange(1,H+1)]), groups


def _features(x,t,h,H,ps):
    n = len(x)
    j = t-1
    c = np.concatenate(([0.],x.cumsum()))
    def mean(y, w):
        cs = c if y is x else np.concatenate(([0.],y.cumsum()))
        i = np.maximum(0,t-w)
        return (cs[t]-cs[i])/(t-i)
    u, back = np.unique(t, return_inverse=True)
    def med(w):
        v = np.minimum(u,w)
        loc = u[:,None]-1-(np.arange(min(w,31))*(v[:,None]/min(w,31))).astype(int)
        z = np.sort(x[loc],axis=1)
        k = z.shape[1]
        return ((z[:,k//2]+z[:,(k-1)//2])*.5)[back]
    def drift(w, tau):
        v = np.minimum(t//2, w)
        slope = ((c[t]-c[t-v])-(c[t-v]-c[t-2*v]))/v**2
        lead = -tau*np.expm1(-h/tau) if tau else np.minimum(h,2*v)
        return slope*(lead+(v-1)/2)
    r = max(3,round(H**.5))
    w = max(6,min(n//4,H))
    last = x[j]
    near = mean(x,r)
    base = mean(x,w)
    slow = mean(x,4*w)
    fast_trend = drift(r, r)
    trend = drift(w,2*w)
    decay = np.exp(-h/r)
    F = [last,med(5),near,med(2*r+1),base,med(w),slow,med(4*w),
         near+fast_trend,base+trend,base+(last-base)*decay,
         base+drift(w,None)]
    for p in ps:
        # Use the latest fully observed phase, never a value past the origin.
        loc = j-((-h)%p)
        ok = loc>=0
        loc = np.maximum(loc,0)
        prev = np.concatenate((x[:p],x[:-p]))
        prof = x.copy()
        for i in range(1,min(6,(n+p-1)//p)):
            seg = prof[i*p:]
            seg += (x[:-i*p]-seg)/(i+1)
        mid = x[np.maximum(0,loc-p)]
        old = x[np.maximum(0,loc-2*p)]
        raw = x[loc]
        robust = np.where(loc>=2*p,np.maximum(np.minimum(raw,mid),
                          np.minimum(np.maximum(raw,mid),old)),prof[loc])
        diff = x-prof
        level = mean(diff,p)
        recent = mean(diff,min(p,r))
        phase = prof[loc]
        adj = phase+level
        jump = mean(x-prev,min(p,r))
        seasonal = [raw, phase, robust,adj,
                    phase+recent,raw+jump*decay]
        if p <= n//3:
            seasonal.append(adj+drift(p,2*p)*(2*h/(2*h+p)))
        if x.min()>=0:
            norm = mean(prof,p)
            ratio = level/(norm+1.e-30)
            seasonal.append(phase*(1+ratio.clip(-1,2)))
        F.extend(np.where(ok,s,near) for s in seasonal)
    return np.array(F)


def _weights(e, weight, independent):
    # Minimize smoothed absolute error on the simplex by reweighted ridge.
    weight = weight / weight.sum()
    mae = abs(e) @ weight
    floor = max(np.median(mae)*1.e-9,1.e-30)
    scale = mae+floor
    best = scale.min()
    temp = .10 + .5/np.sqrt(independent)
    prior = np.exp(-(scale/best-1)/temp)
    prior /= prior.sum()
    w = prior
    z = e/scale[:,None]
    inv = best/scale
    reg = .03+1/independent
    for _ in range(3):
        err = w @ e
        a = weight*best/(abs(err)+.06*best)
        gram = (z*a) @ z.T
        gram.flat[::len(w)+1] += reg
        rhs = reg*prior/inv
        active = np.arange(len(w))
        while True:
            mat = gram[np.ix_(active,active)]
            u,v = np.linalg.solve(mat,np.stack((rhs[active],inv[active]),axis=1)).T
            b = inv[active]
            sol = u+v*((1-b@u)/(b@v))
            if sol.min() >= 0 or len(active)==1:
                break
            active = active[sol>0]
        w = np.zeros_like(w)
        w[active] = np.maximum(sol*b,0)
        w /= w.sum()
    return w


def predict(y, H, m, freq):
    """Return nine ordered predictive deciles, with one column per lead."""
    y = np.asarray(y,dtype=float)
    valid = np.isfinite(y)
    if not valid.any():
        return np.zeros((9,H))
    begin = valid.argmax()
    y,valid = y[begin:],valid[begin:]
    obs = y[valid]
    lo,hi = obs.min(),obs.max()
    if lo==hi or len(y)<3:
        return np.full((9,H),obs[-1])
    with np.errstate(all='ignore'):
        # A vanishingly small bulk must survive a single enormous observation.
        mag = abs(obs)
        rank = max(1,len(obs)//100)
        ref = np.partition(mag,-rank-1)[-rank-1]
        peak = max(abs(lo),abs(hi))
        unit = min(peak,32*ref) if ref else peak
        x = obs.clip(-unit,unit)/unit
        n = len(y)
        if not valid.all():
            x = np.interp(np.arange(n),np.flatnonzero(valid),x)
        ps = _periods(x,m,freq)
        span = max(512,8*H,12*max(ps,default=1))
        t,h,groups = _design(n,H,span)
        F = _features(x,t,h,H,ps)
        target = t[:-H]+h[:-H]-1
        e = x[target]-F[:,:-H]
        weight = np.sqrt(h[:-H]) * valid[target]
        if not weight.any():
            weight = np.sqrt(h[:-H])
        independent = max(1,min(n,span)/H)
        try:
            w = _weights(e,weight,independent)
        except np.linalg.LinAlgError:
            w = np.zeros(len(F))
            w[(abs(e) @ weight).argmin()] = 1
        pred = w @ F
        # Normalize errors by local roughness and (for positive data) level.
        cs = np.concatenate(([0.,0.],abs(np.diff(x)).cumsum()))
        left = np.maximum(1,t-max(32,H//2))
        vol = (cs[t]-cs[left])/(t-left)
        scale = ((vol+vol.mean()+1.e-30)/(2*vol.mean()+1.e-30))**.5
        if lo >= 0:
            avg = x.mean()+1.e-30
            scale *= ((np.maximum(pred,0)+avg*.5)/(1.5*avg))**.4
        scale = scale.clip(.5,2.)
        err = (x[target]-pred[:-H])/scale[:-H]
        center = pred[-H:]
        q = np.arange(1,10)/10
        knots, curves = [], []
        a = 0
        for size in groups:
            b = a+size
            sample = err[a:b]
            mask = valid[target[a:b]]
            if mask.any():
                sample = sample[mask]
            knots.append(h[a:b].mean())
            curve = np.interp(q*(len(sample)-1),np.arange(len(sample)),np.sort(sample))
            curve -= curve[4]*.5
            curves.append(curve)
            a = b
        grid, nodes = np.sqrt(h[-H:]),np.sqrt(knots)
        offsets = np.array([np.interp(grid,nodes,row)
                            for row in np.array(curves).T])
        out = center+offsets*scale[-H:]
        if lo==0 and x.max()>0 and np.count_nonzero(obs) < len(obs)/2:
            # Restore the atom at zero for intermittent demand.
            out[out < .5*x[x>0].min()] = 0
        if lo>=0:
            out = out.clip(min=0)
        if hi<=0:
            out = out.clip(max=0)
        out = np.nan_to_num(out*unit,nan=obs[-1])
        if lo>=0 and hi<2**53 and (obs==np.rint(obs)).all():
            out = np.rint(out)
        return np.maximum.accumulate(out,axis=0)
