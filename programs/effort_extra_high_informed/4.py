import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.optimize import nnls

A,clip = np.arange,np.clip
Q = A(1,10)/10
E = 1e-12

def unit(x):
    return clip(x,0,1)

def med(x,axis=None,keepdims=False):
    if axis is None:
        return np.median(x)
    a = np.sort(x if axis else x.T)
    k = a.shape[-1]
    b = (a[:,k//2]+a[:,(k-1)//2])*.5
    return np.expand_dims(b,axis) if keepdims else b

def cycles(x,p,k=48):
    return x[-min(k,len(x)//p)*p:].reshape(-1,p)

def blur(x,p):
    return smooth(x,2*(p//24)+1,mode='wrap')

def calendar(m,f,n):
    f = f.upper().replace('MIN','T')
    s = f.lstrip('0123456789')
    b = max(1,int(f[:len(f)-len(s)] or 1))
    u = s[:1]
    day = {'S':86400,'T':1440,'H':24}.get(u,0)//b
    d = day or {'D':7,'B':5,'W':52,'M':12,'Q':4}.get(u,1)//b
    ps = {int(m),d}
    if day:
        ps.update((7*d,d//24,d//1440))
    if u=='D':
        ps.add(round(365/b))
    ps = sorted(p for p in ps if 1<p<=n//2)
    if d not in ps:
        d = ps[-1] if ps else 1
    return d,ps,day==d and n>=14*d and d>1

def fill(x,p):
    ok = np.isfinite(x)
    i = A(len(x))
    def level(v):
        a = smooth(np.where(ok,v,0),p)
        b = smooth(ok.astype(float),p)
        l = np.maximum.accumulate(np.where(ok,i,0))
        r = np.minimum.accumulate(np.where(ok,i,len(i))[::-1])[::-1]
        return np.where(b>E,a/(b+E),(v[l]+v[r])/2)
    z = x-level(x)
    # Median residual by phase, skipping empty phases.
    j = i[ok]%p
    c = np.bincount(j,minlength=p)
    h = c.cumsum()-1
    a = z[ok][np.lexsort((z[ok],j))]
    pat = np.where(c,(a[h-c//2]+a[h-np.maximum(0,c-1)//2])/2,0)[i%p]
    return np.where(ok,x,pat+level(x-pat))

def clean(x,p):
    a = cycles(x,p,len(x))
    e = a-med(a,1,keepdims=True)
    e -= med(e,0)
    lim = 4*(1.48*blur(med(abs(e),0),p)+.15*abs(e).mean()+E)
    bad = (abs(e)>lim).ravel()
    if bad.mean()<=.1 and bad.any():
        adj = (clip(e,-lim,lim)-e).ravel()
        adj[len(adj)-np.argmax(~bad[::-1]):] = 0
        a += adj.reshape(a.shape)

def template(x,p,coverage):
    z = cycles(x,p)
    k = len(z)
    l = z.mean(1)
    z = z-l[:,None]-np.gradient(l)[:,None]*((A(p)+.5)/p-.5)
    if k>=4:
        c = med(z,0)
        e = z-c
        b = 3*(1.48*blur(med(abs(e),0),p)+.15*abs(e).mean()+E)
        z = c+clip(e,-b,b)
    w = np.exp(A(1-k,1)/max(6,k/2.5))
    w /= w.sum()
    ne = (1/(w@w)-1)*coverage
    def shrink(y):
        t = w@y
        noise = w@((y-t)**2).mean(1)/(ne+E)
        return t*unit(1-2*noise/((t*t).mean()+E))
    if p>=24:
        a = blur(z,p)
        t = shrink(a)+shrink(z-a)
    else:
        t = shrink(z)
    return t-t.mean()

def oscillation(x,idx,ok):
    z = x[-1536:]
    n = len(z)*2//3
    window = 2*(len(z)//12)+1
    train = z[:n]-smooth(z[:n],window)
    z = z-smooth(z,window)
    t = (A(len(z))-n/2)*(2*np.pi/n)
    m = 1 << (4*n-1).bit_length()
    e = train
    power = e@e
    live = ok[-len(z)+n:]
    hold = z[n:][live]
    best = .85*(hold@hold)
    opt = None
    f = np.empty(0)
    def wave(t,f):
        a = f[:,None]*t
        return np.vstack((np.cos(a),np.sin(a)))
    # Small diagonal terms keep adjacent frequencies numerically separable.
    def ls(a,y):
        g = a@a.T
        g.flat[::len(g)+1] += 1e-7*len(y)
        return np.linalg.solve(g,a@y)
    def fit(f,t,y,grid):
        a = wave(t,f)
        b = ls(a,y)
        c,s = b.reshape(2,-1,1)
        u,v = np.split(a,2)
        g = np.vstack((a,(s*u-c*v)*t))
        f = f+clip(ls(g,y-a.T@b)[-len(f):],-.3,.3)
        a = wave(grid,f)
        return f,ls(a[:,:len(y)],y),a
    for _ in range(10):
        peak = abs(np.fft.rfft(e,m))
        peak[:int(5*m/n)]=0
        j = peak.argmax()
        if 2*peak[j]**2 < .022*n*power+E:
            break
        f,b,a = fit(np.append(f,j*n/m),t[:n],train,t)
        pred = b@a
        e = train-pred[:n]
        err = hold-pred[n:][live]
        loss = err@err
        if loss<best:
            best,opt = loss,f
    if opt is None:
        return 0.
    f,b,_ = fit(opt,t,z,t)
    return b@wave((idx+len(z)-n/2)*(2*np.pi/n),f)

def similar(x,d,h):
    a = cycles(x,d,84)
    k = (len(a)-7)//7*7
    y = a[-k:]
    c = np.array([abs(y-a[-k-j:-j]).reshape(-1,7,d).mean(0)
                  for j in range(1,8)])
    c = blur(c,d)
    c += .35*c.mean(0)+E
    days = ((h-1)//d)%7
    J,inverse = np.unique(days,return_inverse=True)
    j = J[:,None]
    lag = np.r_[1:15,21,28]
    w = c[(lag-1)%7,j]**-4
    w *= ((lag>j)&(lag<=len(a)+j))[:,:,None]
    v = (a-a.mean(1,keepdims=True))[(j-lag)%len(a)]
    v = np.ascontiguousarray(v.transpose(0,2,1))
    order = v.argsort()
    v = np.take_along_axis(v,order,-1)
    w = np.take_along_axis(w.transpose(0,2,1),order,-1)
    w /= w.sum(-1,keepdims=True)
    u = w.cumsum(-1)
    a = (v*(clip(u,.25,.75)-clip(u-w,.25,.75))).sum(-1)*2
    return (a-a.mean(1,keepdims=True))[inverse,(h-1)%d]

def csum(x):
    return np.r_[0.,x.cumsum()]

def distant(x,w,h,means):
    # Integrated covariance of sums of length j for exponential kernels
    # and a random walk (intrinsic covariance -|lag|).
    n = len(x)
    a = 2**A(int(np.log2(n/5))+1)
    rates = np.r_[50.,1/a]
    q = np.exp(-rates)
    def sums(j):
        # Covariance sums over a j x j square of time indices.
        b = (j*(1+q)-2*q*(1-np.exp(-j*rates))/(1-q))/(1-q)
        return np.concatenate((b,-j*(j*j-1)/3),-1)
    j = a[:,None]
    design = (4*sums(j)-sums(2*j))/(2*j*j)
    s = csum(x)
    v = np.array([np.mean((s[2*j:]-2*s[j:-j]+s[:-2*j])**2)/(2*j*j)
                  for j in a])
    scale = v+.01*v.mean()+E
    try:
        coef = nnls(design/scale[:,None],v/scale)[0]
    except RuntimeError:
        return means[-1]
    u = w[:,None]
    b = sums(u)@coef
    C = (b[:,None]+b-sums(abs(u-w)[:,:,None])@coef)/(2*u*w)
    cross = coef[:-1]*(1-np.exp(-u*rates))/(1-q)/u
    g = cross@np.exp(-rates[:,None]*h)-coef[-1]*(u-1)/2
    # Fit nested mean contrasts with unit total weight.
    g -= C[:, -1:]
    C = np.diff(np.diff(C,axis=0),axis=1)
    C.flat[::len(C)+1] += 1e-6*np.max(abs(C))+E
    return means[-1]+np.linalg.solve(C,np.diff(means))@np.diff(g,axis=0)

def holt(x,d,h):
    n = len(x)
    seasonal = 0.
    mult = x.min()>0
    if d>1:
        a = cycles(x,d)
        l = a.mean(1,keepdims=True)
        z = (a-l)/(l if mult else 1)
        t = med(z,0)
        t -= t.mean()
        strength = unit(1-2*((z-t)**2).mean()/((len(z)-1)*(t@t/d+E)))
        seasonal = np.maximum(-.8,t*strength) if mult else t*strength
        x = x/(1+seasonal[A(-n,0)%d]) if mult else x-seasonal[A(-n,0)%d]
        seasonal = seasonal[(h-1)%d]
    a,b,p = np.indices((5,4,5)).reshape(3,-1)
    a = np.array([.1,.3,.55,.8,1])[a]
    b = np.array([0,.04,.16,.5])[b]*a
    p = np.array([.8,.9,.96,.99,1])[p]
    l = np.full((n,len(a)),x[0])
    t = np.zeros_like(l)
    for i in range(1,n):
        base = l[i-1]+p*t[i-1]
        err = x[i]-base
        l[i] = base+a*err
        t[i] = p*t[i-1]+b*err
    def steps(k):
        return np.where(p==1,k,p*(1-p**k)/(1-p+E))
    end = min(h[-1],max(1,n//3))
    loss = 0.
    for j in np.unique(np.linspace(1,end,12).round().astype(int)):
        loss += abs(x[j:,None]-l[:-j]-steps(j)*t[:-j]).mean(0)
    w = ((loss.min()+E)/(loss+E))**6
    y = (l[-1]+t[-1]*steps(h[:,None]))@(w/w.sum())
    return y*(1+seasonal) if mult else y+seasonal

def robust(x,d,drift):
    p = max(4,d)
    n = len(x)
    a = np.pad(x,((-n)%p,0),mode='edge').reshape(-1,p)
    b = med(a,1,keepdims=True)
    m = med(b)
    def cap(e,k):
        v = abs(e)
        s = k*(1.48*med(v)+.1*v.mean())
        return clip(e,-s,s)
    z = (m+cap(b-m,1.5)+cap(a-b,1)).ravel()[-n:]
    return z+(x-z)*drift

def quantiles(x):
    a = np.sort(x.T).T
    r = Q*(len(a)-1)
    j = r.astype(int)
    return a[j]+(a[np.ceil(r).astype(int)]-a[j])*(r-j).reshape((9,)+(1,)*(x.ndim-1))

def distribution(x,d,ok):
    # Pool adjacent clocks only at sufficiently high sampling rates.
    def stack(a):
        z = cycles(a,d,28)
        if d>=24:
            return np.vstack((z,np.roll(z,1,1),np.roll(z,-1,1)))
        return z
    z = stack(x)
    if ok.all():
        return quantiles(z)
    mask = stack(ok)
    mask[:,~mask.any(0)] = True
    a = np.sort(np.where(mask,z,np.inf).T).T
    r = Q[:,None]*(mask.sum(0)-1)
    j = r.astype(int)
    u = A(d)
    return a[j,u]+(a[np.ceil(r).astype(int),u]-a[j,u])*(r-j)

def forecast(x,truth,ok,d,ps,h,season,local,exposure,pos):
    n = len(x)
    def gap(j):
        return abs(x[j:]-x[:-j]).mean()
    r = min(max(1,h[-1]//2),max(1,n//10))
    a = np.array([r,max(1,2*r//3),max(1,4*r//3)])
    ratio = sum(gap(2*j) for j in a)/(sum(gap(j) for j in a)+E)
    noise = unit((gap(1)/(gap(min(13,n//3))+E))**2)
    drift = unit((ratio-1)/.41)
    drift += (.8-drift)*unit(1-n/110)
    w = np.r_[3**A(max(1,int(np.ceil(np.log(n/1.5)/np.log(3))))),n]
    u = w[:-1]
    g = (1-noise**2/np.sqrt(u))
    def prior(lead):
        return g*(drift+(1-drift)*np.exp(-lead/(2.5*u))*n/(n+2*u))
    # Tables indexed by the number of observations available.
    i = A(n+1)
    s = csum(x)
    b = csum(robust(x,d,drift))
    M = np.empty((len(w),n+1))
    for row,l in zip(M,w):
        c = b if l>=max(4,d) else s
        row[:l] = c[:l]/np.maximum(i[:l],1)
        row[l:] = (c[l:]-c[:-l])/l
    X = -np.diff(M,axis=0).T
    def lags(o,lead):
        return np.stack([np.where(o>=p,
            x[o-p+(lead-1)%p]-(s[o]-s[o-p])/p,0.) for p in ps],-1)
    train = np.flatnonzero(ok)
    # Conditional scale by clock, recent variability and predicted level.
    clock = np.ones(d)
    if d>1 and n>=4*d:
        z = cycles(x,d)
        v = blur(abs(z-med(z,0)).mean(0),d)+E
        clock = (len(z)*v/v.mean()+4)/(len(z)+4)
    win = max(24,2*d,int(n**.5))
    v = csum(abs(np.diff(x,prepend=x[0])))
    k = np.maximum(0,i-win)
    vol = (v-v[k])/np.maximum(1,i-k)/(v[-1]/n+E)
    vol = clip(vol,.3,3)**.5-1
    center = abs(truth+season[:n]).mean()+E
    def scale(o,t,lead,level):
        vm = 1+vol[o]*win/(win+lead)
        if pos:
            vm *= clip(.5+.5*abs(level+season[t])/center,.5,3)**.4
        return vm*clock[(t-n)%d]
    # Use the older cycles for validating the phase distribution.
    k = n//d
    emp = k>=5 and d>1
    if emp:
        raw = truth+local[A(-n,0)%d]
        split = n-(k//2)*d
        check = distribution(raw[:split],d,ok[:split])
    knots = np.unique(np.geomspace(1,h[-1],int(np.ceil(np.log(h[-1])/np.log(3)))+1).round().astype(int))
    # One batched ridge system per distance, with one robust reweighting.
    J = np.minimum(knots,max(1,n//3))
    start = train.searchsorted(max(2,n//16)+J-1)
    # Keep 250 distinct observed targets if possible, shortening the earliest leads.
    start = np.minimum(start,max(train.searchsorted(2),len(train)-250))
    L = (len(train)-start)[:,None]
    size = min(256,L.min())
    z = (A(size)+.5)/size
    t = train[start[:,None]+(z*(L+(L-size)*.55*(1-z))).astype(int)]
    lag = np.rint(J[:,None]*(.65+.7*((A(size)*.618034)%1))).astype(int)
    lag = np.minimum(t-1,np.maximum(1,lag))
    o = t-lag
    F = X[o]
    base = M[-1,o]+(F*prior(lag[:,:,None])).sum(-1)
    if ps:
        F = np.concatenate((F,lags(o,lag)),-1)
    y = x[t]-base
    eff = np.minimum(size,len(train)/(1+.65*J))
    # About 1/sqrt(12) prior s.d. for a standardized coefficient correction.
    reg = (12/eff[:,None])*(abs(y).mean(1,keepdims=True)**2+.1*(F*F).mean(1))+E
    recent = (1+t/n)*np.minimum(1,lag/J[:,None])
    wt = recent
    ix = A(F.shape[-1])
    for _ in range(2):
        f = (F*wt[:,:,None]).transpose(0,2,1)
        C = f@F
        C[:,ix,ix] += reg*wt.sum(1,keepdims=True)
        coef = np.linalg.solve(C,f@y[:,:,None])
        pred = base+(F@coef)[:,:,0]
        error = abs(x[t]-pred)
        wt = recent*np.minimum(1,(.55*error.mean(1,keepdims=True)+E)/(error+E))
    sc = scale(o,t,lag,pred)
    error = truth[t]-pred
    offset = med(error,1)
    q = quantiles(((error-offset[:,None])/sc).T)
    bias = offset*eff/(eff+4)
    extra = (1+exposure+2/(size+8))*np.sqrt(1+drift*(knots/J-1))
    q = (q-q[4])*extra
    weight = np.zeros_like(bias)
    if emp:
        mask = o>=split
        def score(e):
            pin = np.maximum(Q[:,None,None]*e,(Q[:,None,None]-1)*e)
            return ((pin.mean(0)+.25*abs(e[4]))*mask).sum(1)
        main = score(error-bias[:,None]-q[:,:,None]*sc)
        alt = score(raw[t]-check[:,(t-n)%d])
        weight = .8*unit(.5+4*(main-alt)/(main+alt+E))*mask.any(1)
    def interpolate(rows):
        return np.array([np.interp(h,knots,v) for v in rows])
    adjust = interpolate(coef[:,:,0].T)
    level = M[-1,n]+(prior(h[:,None])+adjust[:len(u)].T)@X[n]
    if n>200:
        other = distant(x,w,h,M[:,n])
        level += unit((n-200)/200)*h/(h+n/4)*smooth(other-level,min(d,len(h)))
    if ps:
        level += (lags(n,h)*adjust[len(u):].T).sum(1)
    width = scale(n,n+A(len(h)),h,level)
    out = level+np.interp(h,knots,bias)+interpolate(q)*width
    if emp:
        alt = distribution(raw,d,ok)[:,(h-1)%d]-local[(h-1)%d]
        out += np.interp(h,knots,weight)*(alt-out)
    return out+season[n:]

def intermittent(out,z,ok,d,h,rate):
    # Estimate the atom at zero separately from the positive sizes.
    n = len(z)
    active = (z>0)&ok
    i = A(-n,0)%d
    j = (h-1)%d
    w = min(n,max(28,4*d))
    base = (active[-w:].sum()+28*rate)/(ok[-w:].sum()+28)
    k = min(n,48*d)
    count = np.bincount(i[-k:],ok[-k:],minlength=d)
    hits = np.bincount(i[-k:],active[-k:],minlength=d)
    p = (hits+4*base)/(count+4)
    e = (active-p[i])*ok
    rho = clip((e[1:]@e[:-1])/(e[:-1]@e[:-1]+1),-.99,.99)
    prob = unit(p[j]+e[-1]*rho**h)
    distance = Q[:,None]+prob-1
    if rate<.5:
        sizes = np.sort(z[active])
        u = unit(distance/(prob+E))
        alt = np.interp(u,(A(len(sizes))+.5)/len(sizes),sizes)
        strength = unit(1-p.var()/(base*(1-base)+E))
        out += (1-2*rate)*strength*(1-abs(rho))*(alt-out)
    return out*unit(.5+10*distance)

@np.errstate(all='ignore')
def predict(y,H,m,freq):
    """Return the nine marginal deciles at each future step, oldest first."""
    y = np.asarray(y,dtype=float)
    valid = np.flatnonzero(np.isfinite(y))
    if len(valid)==0:
        return np.zeros((9,H))
    v = y[valid]
    if v.min()==v.max():
        return np.full((9,H),v[0])
    h = A(1,H+1)+len(y)-1-valid[-1]
    y = y[valid[0]:valid[-1]+1]
    ok = np.isfinite(y)
    n = len(y)
    pos = v.min()>=0
    # Normalize before any differences, even when the input is near float limits.
    a = np.sort(abs(v[v!=0]))
    size = a[-1-max(int(len(a)>=8),len(a)//50)]
    z = clip(y/size,-30.,30.)
    raw = z[ok]
    z[~ok] = np.nan
    if len(v)<4:
        return np.repeat(quantiles(z[ok])[:,None],H,1)*size
    d,ps,weekly = calendar(m,freq,n)
    trans = False
    if pos and len(v)>=64:
        lo,hi = np.sort(raw)[[len(raw)//20,-1-len(raw)//50]]
        if hi>1.5*lo:
            trans = True
            f = max(med(z[z>0]),hi/100)
            z = np.arcsinh(z/f)
    shift = 0.
    span = np.ptp(z[ok])
    if not span:
        return np.full((9,H),v[-1])
    if span<.001:
        shift = z[0]
        z = (z-shift)/span
    else:
        span = 1.
    if not ok.all():
        z = fill(z,d)
    x = z.copy()
    if d>1 and n>=4*d:
        clean(x,d)
    short = holt(x,d,h) if n<250 else None
    # Phase zero is the sample immediately after the last observation.
    idx = np.r_[A(-n,0),h-1]
    season = np.zeros(len(idx))
    local = np.zeros(d)
    week = np.zeros(7*d if weekly else 1)
    exposure = 0.
    sigma = x.std()+E
    coverage = ok.mean()
    for p in ps:
        t = template(x-season[:n],p,coverage)
        season += t[idx%p]
        if d%p==0:
            local += t[A(d)%p]
        if weekly and 7*d%p==0:
            week += t[A(7*d)%p]
        exposure += unit(4*t.std()/sigma)/(min(n//p,48)+1)
    if weekly and week.any():
        a = similar(x,d,h)
        base = week.reshape(7,d)
        delta = a-(base-base.mean(1,keepdims=True)).ravel()[(h-1)%(7*d)]
        energy = week.std()
        rel = energy/(energy+.15*sigma)
        season[n:] += .5*rel*delta
    if n>=144:
        season += oscillation(x-season[:n],idx,ok)
    out = forecast(x-season[:n],z-season[:n],ok,d,ps,h,season,local,exposure,pos)
    if short is not None:
        out += .4*unit((250-n)/100)*(short-out[4])
    if pos and np.count_nonzero(v)<.9*len(v):
        out = intermittent(out,z,ok,d,h,np.count_nonzero(v)/len(v))
    out = out*span+shift
    if trans:
        out = f*np.sinh(clip(out,0,np.arcsinh(60/f)))
    # Allow one historical range of overshoot and space for continued drift.
    margin = np.ptp(raw)*(1+h/n)
    lower = raw.min()-margin
    out = clip(out,np.maximum(0,lower) if pos else lower,raw.max()+margin)
    return np.maximum.accumulate(np.nan_to_num(out*size,nan=v[-1]),0)
