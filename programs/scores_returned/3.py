import numpy as np

Q = np.arange(1, 10) / 10


def periods(m, freq):
    f = freq.upper().split('-')[0]
    unit = f.lstrip("0123456789")
    step = max(1, int(f[:len(f)-len(unit)] or 1))
    seconds = {'S':1, 'T':60, 'MIN':60, 'H':3600}
    p = [int(m)]
    if unit in seconds:
        day = round(86400 / (step*seconds[unit]))
        p.extend([day, 7*day])
    elif unit == 'D':
        p.extend([round(7/step),round(365/step)])
    elif unit == 'W':
        p.append(round(52/step))
    elif unit in ('M','MS','ME','Q','QS','QE'):
        p.append(round((12 if unit[0]=='M' else 4)/step))
    return sorted(set(k for k in p if k > 1))


def combine(e):
    # Regularized absolute loss over the simplex
    a = np.abs(e)
    weight = 1/(np.mean(a,axis=1) + np.mean(a)*.7 + 1e-14)
    e = e*(weight/weight.mean())[:,None]
    s = abs(e).mean(axis=0)
    if s.min() < 1e-13:
        w = (s < 1e-13).astype(float)
        return w / w.sum()
    keep = s.argsort()[:20]
    z = e[:,keep]/s.min()
    full = np.zeros_like(s)
    s = s[keep]
    r = s/s.min()
    w = r**-5
    w /= w.sum()
    for _ in range(3):
        u = 1/(.15 + abs(z@w))
        g = z.T @ (z*u[:,None]) / len(z)
        g.flat[::len(w)+1] += .3*r*r
        i = np.arange(len(w))
        for step in range(2):
            b = np.linalg.solve(g[np.ix_(i,i)], np.ones(len(i)))
            if step or b.min() >= 0:
                break
            i = i[b>0]
        w[:] = 0
        b = b.clip(0)
        w[i] = b/b.sum()
    full[keep] = w
    return full


def forecast(x,H,m,freq):
    n = len(x)
    v = min(H,n//4)
    periods_ok = [p for p in periods(m,freq) if p <= (n-v)*.8]
    if len(periods_ok)>2:
        periods_ok = [m, next(p for p in periods_ok if p!=m)]
        periods_ok.sort()
    if len(periods_ok)<2 and n>=96:
        # Peaks of the autocorrelation after differencing.
        g = max(2,int(n**.5/4))
        z = x[g:]-x[:-g]
        fft = np.fft.rfft(z-z.mean(),1<<(2*n-1).bit_length())
        ac = np.fft.irfft(abs(fft)**2)[:n//3+1]
        peaks = np.flatnonzero((ac[2:-1]>ac[1:-2])&(ac[2:-1]>=ac[3:]))+2
        if len(peaks):
            p = int(peaks[ac[peaks].argmax()])
            if ac[p]>.45*ac[0] and p not in periods_ok:
                periods_ok = sorted(periods_ok+[p])
    d = periods_ok[0] if periods_ok else 1
    start = max(n//3, n-v-max(12*H,8*d,96),max(periods_ok,default=1))
    b = min(28,n-v-start+1)
    origins = np.r_[np.rint(np.linspace(start,n-v,b)).astype(int), n]
    # Stack backtests and the final forecast in a single design matrix.
    # Use a stratified grid of horizons for scoring
    l = min(22,v)
    h0 = ((np.arange(l)+((np.arange(b)*.618034)%1)[:,None])*v/l).astype(int).ravel()
    if v>l:
        h0[::l] = 0
    h = np.r_[h0,np.arange(H)]
    row = np.r_[np.repeat(np.arange(b),l),np.full(H,b)]
    t = origins[row]
    target = x[t[:-H]+h0]
    cs = np.r_[0.,x.cumsum()]
    def avg(k):
        j = np.maximum(origins-k,0)
        return (cs[origins]-cs[j])/(origins-j)
    def med(k):
        k = min(start,k)
        size = min(k,127)
        return np.median(x[origins[:,None]-1-np.arange(size)*k//size],axis=1)
    last = x[origins-1]
    cols = []
    def add(*ys):
        cols.extend(y[row] if y.size==b+1 else y for y in ys)
    k = max(3,d,min(H,start//3))
    base = avg(d)
    long = max(3*k,4*d,12)
    add(last,avg(4),base,avg(k),avg(long),med(long),med(k))
    lead = h+1.
    for w in sorted(set([max(2,d),k,max(k,min(3*k,start//2))])):
        if 2*w>start:
            continue
        slope = 2*(avg(w)-avg(2*w))/w
        add(avg(w)[row]+slope[row]*(w/2 + w*1.5*(1-np.exp(-lead/(1.5*w)))))
    if start>=6:
        w = start//3
        slope = (avg(w)-avg(3*w))/w
        add(last[row]+slope[row]*np.minimum(lead,w))
    # Drift over a longer baseline and several levels of smoothing
    span = np.maximum(2,origins//(3*d))*d
    span = np.minimum(span,origins//2)
    recent = avg(span)
    drift = (recent-avg(2*span))*2/span
    damp = np.minimum(lead,span[row]*1.5)
    add(last[row]+drift[row]*damp,base[row]+drift[row]*(damp+(d-1)/2))
    if 1<d<=12:
        # Theta-style extrapolation. Estimate trend on all past points.
        ac = np.r_[0.,(x*np.arange(n)).cumsum()]
        slope = 12*(ac[origins]/origins-(origins-1)*avg(n)/2)/(origins**2-1)
        theta = slope[row]*lead*.5
        add(last[row]+theta,avg(3)[row]+theta+slope[row])

    nonnegative = x.min()>=0
    for p in periods_ok:
        ix = t-p+h%p
        prev = x[ix]
        add(prev)
        for cycles in sorted(set([min(3,n//p), min(12,n//p)])):
            if cycles<2:
                continue
            c = np.minimum(origins//p,cycles)
            cnt = c[row]
            j = ix - p*np.arange(cycles)[:,None]
            complete = start>=p*cycles
            if complete:
                vals = x[j]
                good = True
            else:
                good = np.arange(cycles)[:,None]<cnt
                vals = np.where(good,x[j],0.)
            phase = vals.sum(axis=0)/cnt
            center = (cs[origins]-cs[origins-p*c])/(p*c)
            delta = phase-center[row]
            local = avg(p)
            add(phase,delta+local[row])
            if cycles>3:
                a = np.sort(vals.T if complete else np.where(good,vals,np.inf).T,axis=1)
                idx = np.arange(len(t))
                add((a[idx,cnt//2]+a[idx,(cnt-1)//2])*.5)
            if cycles == min(12,n//p):
                add(delta+local[row]+drift[row]*(damp+(p-1)/2))
                if p==d and d<=12:
                    add(local[row]+delta+theta+slope[row]*(p-1)/2)
                    add(phase + slope[row]*((p*c[row]-1)/2+lead))
                if p==d:
                    add(phase + (local-center)[row]*lead/(p+lead))
                phase0 = x[origins[:,None]-1-p*np.arange(cycles)]
                init = (phase0*(np.arange(cycles)<c[:,None])).sum(axis=1)/c
                add(phase+(last-init)[row],delta+base[row])
                if p>=12:
                    # Adjust the seasonal profile for recent innovations.
                    u = max(2,d//8)
                    ends = origins[:,None] - p*np.arange(cycles)
                    tail = cs[ends.clip(0)]-cs[(ends-u).clip(0)]
                    offset = avg(u)-(tail*(np.arange(cycles)<c[:,None])).sum(axis=1)/(c*u)
                    add(phase+offset[row],phase+(last-init)[row]*np.exp(-lead*4/d))
                    add(phase+offset[row]*np.exp(-lead/d))
                    if nonnegative:
                        ratio = (avg(u)+center*.25)/(avg(u)-offset+center*.25+1e-12)
                        add(phase*ratio.clip(.25,3)[row])
                    if cycles<=3:
                        add(phase,phase+(base-center)[row])
                        continue
                    w = max(1,p//32)
                    left = np.maximum(j-w,0)
                    right = np.minimum(j+w+1,t).clip(1)
                    smooth = ((cs[right]-cs[left])*good/np.maximum(1,right-left)).sum(axis=0)/cnt
                    add(smooth,smooth+(base-center)[row])
    mat = np.column_stack(cols)
    errors = target[:,None]-mat[:-H]
    w = combine(errors)
    point = mat[-H:]@w
    err = errors@w
    if v>=12:
        near = h0 < v/4
        short = combine(errors[near])
        alpha = np.exp(-h/(v/6))
        point += alpha[-H:]*(mat[-H:]@short-point)
        err += alpha[:-H]*(errors@short-err)
    if n<64:
        # Shrink short-sample fits toward a local level with half drift.
        j = min(d,n//4)
        slow = (x[t-1]-x[t-np.minimum(t,3*j+v)]) / (np.minimum(t,3*j+v)-1)
        anchor = x[t-j+h%j]+.5*slow*(j+h//j*j)
        loss = abs(target-anchor[:-H]).mean()
        amount = .4*min(1.,abs(err).mean()/(loss+1e-13))
        point += amount*(anchor[-H:]-point)
        err += amount*(target-anchor[:-H]-err)
    # Pool neighboring horizons
    knots = np.unique(np.array([0,v//8,v//3,2*v//3,v-1]))
    table = []
    for a in knots:
        radius = max(1,v//24 if a==0 else (v+a)//5)
        z = err[abs(h0-a)<=radius]
        a = np.sort(z if len(z) else err)
        table.append(np.interp(Q*(len(a)-1),np.arange(len(a)),a))
    table = np.array(table)
    adj = np.array([np.interp(np.arange(H),knots,u) for u in table.T])
    width = 1.
    if n>=20:
        lag = min(d,n//5)
        change = abs(x[lag:]-x[:-lag])
        tail = max(12,2*v,2*d)
        ratio = change[-tail:].mean()/(change[-tail*4:].mean()+1e-13)
        width = np.clip(ratio,.3,2.)**.5
    return point + width*(adj-adj[4])


def predict(y, H, m, freq):
    """Return deciles as rows, with one column per future time step."""
    y = np.asarray(y,dtype=float)
    ok = np.flatnonzero(np.isfinite(y))
    if not len(ok):
        return np.zeros((9,H))
    a = y[ok]
    if len(a)>=9:
        ranked = np.partition(a,[1,len(a)-2])
        with np.errstate(over='ignore'):
            span = ranked[-2]-ranked[1]
            a = a.clip(ranked[1]-3*span,ranked[-2]+3*span)
    lo,hi = a.min(),a.max()
    if lo==hi:
        return np.full((9,H),lo)
    scale = max(abs(lo),abs(hi))
    x = np.interp(np.arange(ok[0],len(y)),ok,a/scale)
    if len(ok)<9:
        f = np.repeat(np.quantile(a/scale,Q)[:,None],H,axis=1)
    else:
        if lo>=0 and len(x)>=max(48,4*H) and x.std()>.3*x.mean():
            offset = .4*x.mean()
            f = offset*np.expm1(forecast(np.log1p(x/offset),H,m,freq).clip(0,20))
        else:
            f = forecast(x,H,m,freq)
    # Bound extrapolation even when H is much longer than the history.
    span = hi/scale-lo/scale
    f = f.clip(lo/scale-3*span, hi/scale+3*span)
    if lo>=0:
        f = f.clip(0)
        if np.mean(a==0)>.3 and np.all(a==np.floor(a)):
            with np.errstate(over='ignore'):
                return np.nan_to_num(np.rint(f*scale))
    if hi<=0:
        f = np.minimum(f,0)
    with np.errstate(over='ignore'):
        return np.nan_to_num(f*scale)
