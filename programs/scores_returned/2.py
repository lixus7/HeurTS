"""Direct multi-horizon prediction with empirical conditional quantiles."""

import numpy as np

Q = np.arange(1, 10) / 10


def predict(y, H, m, freq):
    """Return the nine deciles, with one column per future step."""
    values = np.asarray(y, float)[-8192:]
    ok = np.flatnonzero(np.isfinite(values))
    if not len(ok):
        return np.zeros((9,H))
    data = values[ok]
    if data.min() == data.max():
        return np.full((9,H), data[0])
    scale = np.abs(data).max()
    y = data/scale
    if len(ok) < ok[-1]-ok[0]+1:
        y = np.interp(np.arange(ok[0],ok[-1]+1),ok,y)
    gap = len(values)-1-ok[-1]
    # Keep a wider margin when trimming even one observation costs over 1%.
    tail = max(int(len(y)>=12), len(y)//100)
    ends = np.partition(y,(tail,len(y)-1-tail))
    lo,hi = ends[tail],ends[-1-tail]
    if hi == lo and (np.all(y[-3:]==lo) or np.count_nonzero(y!=lo)==1):
        return np.full((9,H),lo*scale)
    if hi > lo:
        margin = (2 if len(y)>=100 else 8)*(hi-lo)
        y = y.clip(lo-margin, hi+margin)
    bound = np.max(np.abs(y))
    if not bound:
        return np.zeros((9,H))
    y /= bound
    low,high = y.min(),y.max()
    if low >= 0 and len(y) >= 36:
        c = .6*y.mean()
        pred = forecast(np.log1p(y/c),H,int(m),freq,gap)
        pred = c*np.expm1(np.minimum(pred,np.log1p(2/c)))
    else:
        pred = forecast(y,H,int(m),freq,gap)
    pred = pred.clip(max(-2,low-2*(high-low)),min(2,high+2*(high-low)))
    if low >= 0:
        pred = np.maximum(0, pred)
    if low == 0:
        nz = y[y>0]
        unit = nz.min()
        if unit>=1e-5 and np.mean(y==0)>.1 and np.allclose(nz/unit,np.rint(nz/unit)):
            pred = np.rint(pred/unit)*unit
        # shrink toward a long recent plateau
        run = len(y)-1-np.flatnonzero(y!=y[-1])[-1]
        if run>=max(12,H//2):
            stay = np.minimum(1.,run/(4*(gap+np.arange(1,H+1))))
            pred = (1-stay)*pred + stay*y[-1]
    if high <= 0:
        pred = np.minimum(0, pred)
    with np.errstate(over='ignore',invalid='ignore'):
        pred *= bound*scale
        if not np.isfinite(pred).all():
            np.nan_to_num(pred,copy=False)
    return np.maximum.accumulate(pred,axis=0)


def smooth(y, h, p):
    """Short low-frequency histories have too few distinct rolling origins."""
    n = len(y)
    phase = np.zeros(p)
    if p>1 and n>=3*p:
        # phase means after removal of a centered moving average
        ma = np.convolve(y,np.ones(p)/p,'valid')
        if p%2==0:
            ma = .5*(ma[1:]+ma[:-1])
        diff = y[p//2:n-p//2]-ma
        k = min(12,len(diff)//p)
        cycles = diff[-k*p:].reshape(k,p)
        phase = cycles.mean(0)
        gain = max(0.,1-cycles.var(0).mean()/((k-1)*phase.var()+1e-15))
        phase = np.roll(phase,-(p//2)) * gain
        phase -= phase.mean()
        y = y-phase[np.arange(-n,0)%p]
    dy = np.diff(y)
    v = (np.mean(dy**2)+1.e-15)
    corr = np.mean(dy[1:]*dy[:-1])/v
    alpha = np.clip(.9+1.5*corr,.15,1)
    t = np.arange(n)
    weight = (1-alpha)**t[::-1]
    level = weight@y/weight.sum()
    slope = (t-t.mean())@y * 12/(n**3-n)
    trend = .6*(slope+dy.mean())/2
    sd = 1.25*np.mean(np.abs(dy-trend))
    z = np.array([-1.28,-.84,-.52,-.25,0,.25,.52,.84,1.28])
    point = level + trend*np.minimum(h,.5*n) + phase[(h-1)%p]
    scale = sd*np.sqrt(1+alpha**2*(np.minimum(h,n)-1))
    # dispersion from empirical multistep errors
    path = y.copy()
    for j in range(1,n):
        path[j] = alpha*y[j]+(1-alpha)*path[j-1]
    steps = np.minimum(h,n//2)
    i = np.arange(n)[None,:]-steps[:,None]
    err = np.where(i>=0, np.abs(y-path[i]-trend*steps[:,None]),0)
    width = 1.25*err.sum(1)/(n-steps)
    return point + z[:,None]*(.5*scale+.5*width)


def forecast(y, H, m, freq, gap):
    """Build predictors at sampled historical origins and the final origin."""
    n = len(y)
    horizon = gap+np.arange(1,H+1)
    if 6 <= n <= 240 and freq in ('Q','A'):
        return smooth(y,horizon,4 if freq=="Q" else 1)
    if n < 6:
        return np.repeat(np.quantile(y,Q)[:,None], H, 1)
    cs = np.r_[0., y.cumsum()]
    def avg(i,w):
        k = np.minimum(i,w)
        return (cs[i]-cs[i-k])/k
    def dev(x):
        return np.mean(np.abs(x))
    cycle = {'H':24, 'D':7, 'W':52, 'M':12, 'Q':4}.get(freq,0)
    if freq.endswith(('T','S','H')):
        step = max(1,int(freq[:-1])) if freq[:-1].isdigit() else 1
        cycle = {'T':1440,'S':86400,'H':24}[freq[-1]] // step
    week = 7*cycle if freq.endswith(('H','T','S')) else 0
    periods = []
    for p in (m,cycle,week,365 if freq=='D' else 0):
        if p in periods or p < 2 or p*2 > n:
            continue
        periods.append(p)
    periods.sort()
    seasons = []
    for p in periods:
        # phase averages over recent cycles
        cyc = np.pad(y,(0,(-n)%p)).reshape(-1,p).cumsum(0).ravel()
        dif = dev(y[p:]-y[:-p])
        ref = dev(y[p:]-avg(np.arange(p,n),p))
        s = max(0., 1.-.72*dif/(ref+1.e-14))
        seasons.append((p,cyc,s))
    p0, strength = (max(((p,s) for p,_,s in seasons),key=lambda z:z[1])
                    if seasons else (1,0.))
    d1 = dev(np.diff(y))
    noise = min(1., d1/(dev(y[2:]-y[:-2])+1.e-14))
    # Logarithmically spaced groups of leads. Preserve calendar phase
    # across trailing gaps, without forecasting unneeded intermediate rows.
    limit = H+min(gap,H)
    starts = 3**np.arange(8)  # 3**7 > 2*900
    starts = starts[starts<=limit]
    ends = np.minimum(starts*3-1,limit)
    a = min(max(3,p0 if strength>.15 else 3),n//2)
    last = np.minimum(ends,(n-a)//2)
    first = np.minimum(starts,(last+1)//2)
    B = len(starts)
    size = min(384,6*n)
    rng = np.random.default_rng(42)
    leads = rng.integers(first[:,None],last[:,None]+1,(B,size))
    span = n-a-leads+1
    # Stratify two thirds across all dates and one third over recent dates.
    split = 2*size//3
    span[:,split:] = np.minimum(span[:,split:], max(6*H,128,4*p0))
    grid = rng.random(leads.shape)+np.arange(size)
    grid[:,:split] /= split
    grid[:,split:] = (grid[:,split:]-split)/(size-split)
    origins = n-leads-(grid*span).astype(int)
    t = origins+leads-1
    # i is the first unseen index, j the target, d the lead.
    # The last H columns are used for inference only.
    i = np.r_[origins.ravel(),np.full(H,n)]
    j = np.r_[t.ravel(),n-1+horizon]
    d = np.r_[leads.ravel(),horizon]
    w = np.maximum(3,d)
    long = avg(i,4*w)
    mid = avg(i,w)
    recent = avg(i,3)
    latest = y[i-1]
    past = avg(i,16*w)
    X = [latest-long,recent-long,mid-long,past-long,
         latest-y[i-2],avg(i,8)-long]
    # level + damped long-term drift
    white = np.clip((noise-.65)*3,0,1)
    short = .8*latest+.2*recent
    b = short + white*(.5*(mid+long)-short)
    span = np.minimum(np.maximum(8*d,12),i)
    change = avg(i,span//2)-avg(i,span)
    X.append(change)
    drift = .5*np.minimum(d,.5*span)*(latest-y[i-span])/(span-1)
    b += drift*(1-white)*np.minimum(1,4*d/i)
    # shrink seasonal shapes towards a slowly varying template
    for p,cyc,s in seasons:
        X.append(np.where(i>p,latest-y[i-1-p],0.))
        X.append(np.where(i>p,recent-avg(np.maximum(i-p,1),3),0.))
        pos = i-1-(i-1-j)%p
        for count in (1,4,16):
            if count==16 and n < 6*p:
                continue
            if count == 1:
                base = avg(i,p)
                adj = np.where(i>=p,y[pos]-base,0.)
            else:
                k = np.minimum(count,i//p)
                base = avg(i,np.maximum(1,k*p))
                total = cyc[pos]-np.where(pos>=k*p,cyc[pos-k*p],0.)
                adj = np.where(k>0,total/np.maximum(k,1)-base,0.)
            X.append(adj)
            if p==p0 and strength>0 and count<=4:
                if count==1:
                    b += s*(base-b)
                    X.append(base-long)
                b += (.2 if count==1 else .8)*s*adj

        if p>=12:
            # approximate phase matches with a narrow smoothing window
            rad = min(8, max(1,p//32))
            length = 2*rad+1
            sm = (cs[length:]-cs[:-length])/length
            sm = np.pad(sm,(rad,rad+(-n)%p)).reshape(-1,p).cumsum(0).ravel()
            end = pos-p*(pos+rad>=i)
            k = np.minimum(4,1+(end-rad)//p)
            total = sm[end]-np.where(end>=k*p,sm[end-k*p],0.)
            X.append(np.where(k>0,total/np.maximum(k,1)-avg(i,4*p),0.))

    # Fit corrections to the baseline b. Penalize long leads more heavily
    # because adjacent forecast errors share much of their future path.
    X = np.array(X)
    u = X[:,:-H].reshape(len(X),B,size).transpose(1,0,2).copy()
    e = y[t]-b[:-H].reshape(B,size)
    def mae(r):
        return np.mean(np.abs(r),axis=1,keepdims=True)+1.e-12
    reg = np.minimum(2., (1.5*(starts+ends)+6)/n)[:,None]
    diag = reg*(np.einsum("ijk,ijk->ij",u,u)/size+mae(e)**2)
    # train on regimes similar to current state
    state = avg(i,np.maximum(12,2*d))
    diff = state[:-H].reshape(B,size)-state[-H:][np.maximum(0,(starts+ends)//2-1-gap),None]
    bw = np.abs(diff).mean(axis=1,keepdims=True)+mae(e)
    similar = 1/(1+4*(diff/bw)**2)
    blend = min(.8,n/(20*H))
    similar = 1-blend+blend*similar/similar.mean(axis=1,keepdims=True)
    # One ridge fit and one inverse-residual reweighting towards L1.
    weight = similar
    for iteration in range(2):
        G = u * weight[:,None,:]
        mat = G@u.transpose(0,2,1)
        k = np.arange(len(X))
        mat[:,k,k] += diag*size
        coef = np.linalg.solve(mat,G@e[:,:,None])[:,:,0]
        r = e-(coef[:,None,:]@u)[:,0]
        if iteration==0:
            weight = similar/np.maximum(.5,np.abs(r)/mae(r))
    # interpolate fitted parameters in log lead
    knots_h = np.log(.5*(starts+ends))
    loc = np.interp(np.log(horizon),knots_h,np.arange(B))
    left = loc.astype(int)
    right = np.minimum(left+1,B-1)
    frac = (loc-left)[:,None]
    def mix(arr):
        return arr[left]*(1-frac)+arr[right]*frac
    point = b[-H:]+(mix(coef).T*X[:,-H:]).sum(0)
    # conditional uncertainty from forecast level, recent volatility and lead
    dc = np.r_[0.,0.,np.abs(np.diff(y)).cumsum()]
    win = np.minimum(i,np.maximum(16,2*d))
    vol = (dc[i]-dc[i-win])/win
    Z = np.array([np.r_[(y[t]-r).ravel(),point], vol, np.log(d)])
    V = Z[:,:-H].reshape(len(Z),B,size).transpose(1,0,2)
    means = V.mean(2,keepdims=True)
    V = V-means
    D = np.mean(V**2,axis=2,keepdims=True)+1e-16
    A = V@V.transpose(0,2,1)/size
    A += np.eye(len(Z))*D*(.25+3*reg[:,:,None])
    mag = np.minimum(4,np.abs(r)/mae(r))
    beta = np.linalg.solve(A,V@mag[:,:,None]/size)
    adj = (1+(beta.transpose(0,2,1)@V)[:,0]).clip(.35,2.5)
    scale = (1+(mix(beta[:,:,0])*(Z.T[-H:]-mix(means[:,:,0]))).sum(1)).clip(.35,2.5)
    # A common positive scale and convex interpolation preserve ordering.
    residual = r/adj
    order = np.argsort(residual,axis=1)
    weights = np.take_along_axis(similar,order,axis=1)
    knots = (np.cumsum(weights,1)-.5*weights)/size
    sorted_r = np.take_along_axis(residual,order,axis=1)
    q = np.array([np.interp(Q,x,y) for x,y in zip(knots,sorted_r)]).T
    center = q[4].copy()
    q -= np.minimum(.9,3*(starts+ends)/n)*center
    spread = np.minimum(1.16,1+.6*(starts+ends)/n)
    return point+scale*mix((q[4]+spread*(q-q[4])).T).T
