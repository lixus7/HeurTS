import numpy as np
from scipy.ndimage import uniform_filter1d as box
from scipy.optimize import nnls
from scipy.special import ndtri

Q = np.arange(1, 10)/10
# Standardized units. 1e-10 guards division, 1e-6 regularizes small solves.
eps = 1e-10
mean, clip = np.mean, np.clip
ar, exp = np.arange, np.exp


def med(a,axis=-1):
    n = a.shape[axis]
    i = n//2
    b = np.partition(a,(i-(1-n%2),i),axis=axis)
    b = b if axis==-1 or axis==a.ndim-1 else b.T
    return b[...,i] if n%2 else .5*(b[...,i-1]+b[...,i])


def quant(a):
    a = np.sort(a)
    t = Q*(a.shape[-1]-1)
    i = t.astype(int)
    return a[...,i]+(t-i)*(a[...,np.ceil(t).astype(int)]-a[...,i])


def periods(m, freq, n):
    s = freq.upper()
    k = max(1,int(''.join(c for c in s if c.isdigit()) or 1))
    u = s.lstrip('0123456789')
    day = {'H':24, 'T':1440, 'MIN':1440, 'S':86400}.get(u,0)//k
    cal = {'D':[7,365], 'W':[52], 'M':[12], 'Q':[4]}.get(u,[])
    ps = sorted({int(m), day, 7*day, day//24, *cal})
    ps = [p for p in ps if 1 < p <= n//2]
    p = next((d for d in [day, *cal, int(m)] if d in ps), ps[0] if ps else 1)
    return ps, p, day


def fill(x, ok, p):
    if ok.all():
        return x
    # Interpolate only the slowly varying component.
    t = ar(len(x))
    # At least five samples keep single observations from defining the baseline.
    w = max(p, 5)
    a = box(ok*1., w)
    i = a > eps
    base = np.interp(t,t[i],box(np.where(ok,x,0),w)[i]/a[i])
    r = np.pad(x-base, (-len(x)%p,0), constant_values=np.nan).reshape(-1,p)
    count = np.isfinite(r).sum(0)
    r.sort(axis=0)
    phase = .5*(r[(count-1)//2,ar(p)]+r[count//2,ar(p)])
    phase[count==0] = 0
    return np.where(ok,x,base+phase[(t-len(x))%p])


def clean(x,p):
    if len(x)<4*p:
        return
    a = x[len(x)%p:].reshape(-1,p)
    level = med(a,1)[:,None]
    center = level+med(a-level,0)
    d = a-center
    s = 1.48*med(abs(d),0)
    # Radius p/32 pools close phases without smoothing a whole peak.
    s = box(s,1+2*(p//32),mode='wrap')+.12*mean(abs(d))
    bad = abs(d)>4*s
    if mean(bad)<.1:
        change = bad & np.maximum.accumulate(~bad.ravel()[::-1])[::-1].reshape(a.shape)
        a[change] = (center+clip(d,-4*s,4*s))[change]


def template(z,p):
    k = min(48,len(z)//p)
    a = z[-k*p:].reshape(k,p)
    # Estimate slope between cycles to avoid removing the seasonal
    # component of a within-cycle slope (especially at small periods).
    b = mean(a,1)
    a = a-b[:,None]-np.gradient(b)[:,None]*((ar(p)+.5)/p-.5)
    if k>=4:
        u = med(a,0)
        bound = 3*(1.48*med(abs(a-u),0)+.15*mean(abs(a-u)))
        a = u+clip(a-u,-bound,bound)
    # At 48 cycles the oldest has about 2% of the latest weight.
    wt = exp((ar(k)-k)/12)
    wt /= wt.sum()
    v = wt@wt
    def shrink(r):
        h = wt@r
        e = mean(h*h)
        err = (wt@mean(r*r,1)-e)*v/(1-v)
        return h*clip(1-2*err/(e+eps**2),0,1)
    smooth = box(a,1+2*(p//16),mode='wrap')
    h = shrink(smooth)+shrink(a-smooth)
    return h-h.mean()


def waves(z,H):
    n = min(len(z),1536)
    if n<96:
        return 0.
    x = z[-n:]
    l = 2*n//3
    y = x-box(x,65)
    y[:l] = x[:l]-box(x[:l],65)
    loss = initial = y[l:]@y[l:]
    if loss<eps**2:
        return 0.
    t = ar(n)-l//2
    def basis(f,t):
        # Uniform samples: one complex rotation per step.
        a = np.empty((len(f),len(t)),complex)
        a[:] = exp(1j*f[:,None])
        a[:,0] = exp(1j*f*t[0])
        np.cumprod(a,1,out=a)
        return np.concatenate((a.real,a.imag))
    def fit(f,m,it):
        k = len(f)
        for j in range(it+1):
            A = basis(f,t[:m])
            b = np.linalg.solve(A@A.T+1e-6*np.eye(2*k),A@y[:m])
            r = y[:m]-b@A
            if j==it:
                return r,b
            D = (b[k:,None]*A[:k]-b[:k,None]*A[k:])*(t[:m]/m)
            G = np.vstack((A,D))
            step = np.linalg.solve(G@G.T+1e-6*np.eye(3*k),G@r)
            # Restrict the update to about a third of a Fourier bin.
            f += clip(step[-k:],-2,2)/m
    r = y[:l]
    f = np.empty(0)
    best = None
    for _ in range(10):
        # A quarter-bin grid resolves peaks before joint refinement.
        # Allow several weak peaks to separate a pair of nearby lines.
        if len(f) >= (0 if best is None else len(best))+4:
            break
        power = abs(np.fft.rfft(r,4*l))
        # Require >2 cycles, period <=96. Reject duplicate peaks within half a bin.
        power[:max(9,4*l//96)] = 0
        j = power.argmax()
        if 2*power[j]**2 < .025*l*(r@r)+eps**2:
            break
        w = j*np.pi/(2*l)
        if np.any(abs(f-w)<3/l):
            break
        f = np.append(f,w)
        r,b = fit(f,l,1)
        e = y[l:]-b@basis(f,t[l:])
        if e@e < loss:
            loss,best = e@e,f.copy()
    gain = 1-loss/initial
    if gain < .15:
        return 0.
    y = x-box(x,65)
    r,b = fit(best,n,2)
    # Keep 75% at acceptance, reaching full amplitude at 40% explained.
    return min(1,.6+gain)* (b@basis(best,ar(n-len(z),n+H)-l//2))


def distant(z,w,avg,h):
    # Variance of partial sums under OU kernels and a random walk.
    n = len(z)
    c = np.r_[0,z.cumsum()]
    d = 2.**ar(1+int(np.log2(n/5)))
    a = np.array([(mean(abs(np.diff(c[::int(k)],2)))/k)**2 for k in d])
    r = np.r_[0.,exp(-1/(3.**ar(1+int(np.log(n)/np.log(3)))))]
    def F(u):
        t = u[...,None]
        v = t*(1+r)/(1-r)-2*r*(1-r**t)/(1-r)**2
        return np.concatenate((v,(t-t**3)/3),-1)
    M = (4*F(d)-F(2*d))/d[:,None]**2
    # Fit relative errors. Normalize columns before solving.
    a = a/(a.max()+eps**2)
    # Floor the denominator at 4% of peak energy to limit noise amplification.
    y = a+.04
    M /= y[:,None]
    norm = np.linalg.norm(M,axis=0)
    try:
        b = nnls(M/norm,a/y)[0]/norm
    except RuntimeError:
        return avg[-1]
    # Constrain weights to sum to one by including a Lagrange multiplier.
    V = F(w)@b
    C = (V[:,None]+V-F(abs(w[:,None]-w))@b)/(2*w[:,None]*w)
    C += np.eye(len(w))*1e-6
    L = np.pad(C,(0,1),constant_values=1)
    L[-1,-1] = 0
    try:
        u = np.linalg.solve(L,np.r_[avg,0])
    except np.linalg.LinAlgError:
        return avg[-1]
    g = ((1-r**w[:,None])/(1-r)/w[:,None]).T@u[:-1]
    return u[-1]+r**h[:,None]@(b[:-1]*g)-b[-1]*(h+u[:-1]@(w-1)/2)


def holt(x,p,h,positive):
    n = len(x)
    if p>1:
        k = n//p
        a = x[-k*p:].reshape(k,p)
        level = mean(a,1)[:,None]
        a = a-level-np.gradient(level[:,0])[:,None]*((ar(p)+.5)/p-.5)
        if positive:
            a = a/(level+eps)
        f = med(a,0)
        f = f-f.mean()
        f *= clip(1-2*mean((a-f)**2)/(k*mean(f*f)+eps**2),0,1)
        pat = f[ar(-n,h[-1])%p]
        if positive:
            # Reciprocal fivefold bounds protect ratios near zero.
            pat = clip(1+pat,.2,5)
            x = x/pat[:n]
        else:
            x = x-pat[:n]
    al,be,phi = np.indices((5,4,5)).reshape(3,-1)
    al = np.array([.12,.35,.65,.9,1])[al]
    be = np.array([0,.04,.18,.5])[be]*al
    phi = np.array([.65,.85,.94,.98,1])[phi]
    a = np.full((n,len(al)),x[0])
    b = np.zeros_like(a)
    for i in range(1,n):
        f = a[i-1]+phi*b[i-1]
        a[i] = f+al*(x[i]-f)
        b[i] = phi*b[i-1]+be*(x[i]-f)
    def slope(j):
        return np.where(phi==1,j,phi*(1-phi**j)/np.maximum(1-phi,eps))
    err = 0.
    for j in np.unique(np.linspace(1,min(h[-1],max(1,n//3)),9).astype(int)):
        err += mean(abs(x[j:,None]-a[:-j]-slope(j)*b[:-j]),0)
    wt = ((err.min()+eps)/(err+eps))**8
    z = (a[-1]+slope(h[:,None])*b[-1])@(wt/wt.sum())
    if p==1:
        return z
    return z*pat[n+h-1] if positive else z+pat[n+h-1]


def peers(x,p,pattern):
    # Forecast one week, pooling days with similar intraday profiles.
    k = min(len(x)//p,35)
    a = x[-k*p:].reshape(k,p)
    a = a-mean(a,1)[:,None]
    weeks = k//7
    days = a[-weeks*7:].reshape(weeks,7,p)
    cost = mean(abs(days[:,:,None]-days[:,None]),0)
    day = ar(7)
    cost[day,day] = mean(abs(days[1:]-days[:-1]),0)
    day = day[:,None]
    cost = cost[day,(day-ar(7))%7]
    # Pool about an hour on either side. Borrow two weeks and 30% pooled cost.
    cost = box(cost,1+2*(p//24),mode='wrap')
    cost += 2/weeks*mean(cost,0)+eps
    cost += .3*mean(cost,1,keepdims=True)
    lag = np.r_[1:15,21,28]
    i = k+day-lag
    z = a[i%k].transpose(0,2,1).copy()
    wt = ((i>=0)&(i<k))[:,None,:]/cost.transpose(0,2,1)[:,:,lag%7]**4
    order = z.argsort()+ar(7*p).reshape(7,p,1)*len(lag)
    wt = wt.ravel()[order]
    u = clip(wt.cumsum(2)/wt.sum(2,keepdims=True),.25,.75)
    u[:,:,1:] -= u[:,:,:-1]
    u[:,:,0] -= .25
    pred = 2*(u*z.ravel()[order]).sum(2)
    f = pattern.reshape(7,p)
    f = f-mean(f,1)[:,None]
    s = mean(f*f)
    return (.5*s/(s+mean((pred-f)**2)+eps**2)*(pred-f)).ravel()


def levels(z,p,H):
    n = len(z)
    def gap(j):
        j = min(n-1,max(1,j))
        return mean(abs(z[j:]-z[:-j]))+eps
    # Keep several double-length comparisons for estimating drift.
    l = min(H,max(1,n//7))
    ratio = (gap(2*l)+gap(l))/(gap(l)+gap(l//2))
    # Fade a ~75% discount on noisy estimates from 30 to 150 points.
    small = clip((150-n)/120,0,1)
    drift = clip((ratio-1.03)/.38,0,1)
    drift += .75*small*(1-drift)
    noise = min(1,(gap(1)/gap(12))**2)*(1-.7*small)

    # Separate winsorization of block locations and local fluctuations.
    # Without a season use the third triadic window for a local median.
    b = p if p>1 else 9
    a = np.pad(z,(-n%b,0),mode='edge').reshape(-1,b)
    v = med(a,1)
    u = np.repeat(v,b)[-n:]
    def robust(d,k):
        s = k*(1.48*med(abs(d))+.1*mean(abs(d)))
        return clip(d,-s,s)
    center = med(v)
    slow = center+robust(u-center,1.5)+robust(z-u,1)
    slow += drift*(z-slow)
    w = np.r_[3**ar(1+int(np.log(max(1,n/2))/np.log(3))),n]
    c = np.r_[0,z.cumsum()]
    cs = np.r_[0,slow.cumsum()]
    def averages(o):
        i = np.maximum(0,o[:,None]-w)
        a = c[o,None]-c[i]
        v = cs[o,None]-cs[i]
        return np.where(w<=b,a,v)/(o[:,None]-i)
    return w,averages,c,drift,noise


def phase_stats(z,y,ok,p):
    k = min(28,len(z)//p)
    s = np.ones(p)
    if k>=4 and p>1:
        a = z[-k*p:].reshape(k,p)
        a = a-med(a,1)[:,None]
        v = mean(abs(a-med(a,0)),0)
        v = box(v,1+2*(p//32),mode='wrap')+eps
        s = (k*v/v.mean()+4)/(k+4)
    if k<5:
        return s,None,None,0
    a = y[-k*p:].reshape(k,p)
    mask = ok[-k*p:].reshape(k,p)
    def empirical(a):
        end = len(y)-(k-len(a))*p
        valid = mask[:len(a)]
        if not valid.all():
            a = np.where(valid,a,np.nan)
        if p>=12:
            a = np.vstack([np.roll(a,j,1) for j in (-1,0,1)])
        if valid.all():
            return quant(a.T)
        # Rank only observed entries, falling back to the pooled law.
        a = np.sort(a.T)
        count = np.isfinite(a).sum(1)
        r = np.maximum(0,count[:,None]-1)*Q
        j = r.astype(int)
        rows = ar(p)[:,None]
        q = a[rows,j]+(r-j)*(a[rows,np.ceil(r).astype(int)]-a[rows,j])
        if np.any(count==0):
            q[count==0] = quant(y[:end][ok[:end]])
        return q
    return s,empirical(a),empirical(a[:k//2]),len(y)-(k-k//2)*p


def forecast(z,y,ok,h,p,ps,leak):
    n,H = len(z),h[-1]
    w,averages,c,drift,noise = levels(z,p,H)
    s,emp,old,split = phase_stats(z,y,ok,p)
    cols = np.r_[w[:-1],ps,n]
    v = np.r_[0,0,abs(np.diff(z)).cumsum()]
    # 18-96 differences balance recency and precision.
    span = min(96,max(18,p))
    # Limit volatility ratios to 0.2-3 and pass 55% of the change.
    def vol(o):
        j = np.maximum(0,o-span)
        r = (v[o]-v[j])/(o-j)
        return clip(r/(v[-1]/n+eps)-1,-.8,2)
    def design(o,t):
        a = averages(o)
        diff = a[:,:-1]-a[:,1:]
        extra = []
        for d in ps:
            j = o-1-(o-1-t)%d
            mid = (c[o]-c[np.maximum(0,o-d)])/d
            extra.append(np.where(o>=d,z[j]-mid,0))
        # A separate local slope allows for short-run momentum or reversal.
        extra.append(z[o-1]-z[np.maximum(0,o-2)])
        diff = np.column_stack([diff,*extra])
        return diff,a[:,-1]
    def prior(d):
        a = w[:-1]
        keep = exp(-d[:,None]/(2.5*a))/(1+2*a/n)
        return (drift+(1-drift)*keep)*(1-noise/np.sqrt(a))
    # Stratify observed targets towards the present. Vary the lead
    # within each band using a golden-ratio rotation to avoid phase locking.
    J = len(w)-1
    ds = np.minimum(H,4**ar(1+int(np.ceil(np.log(H)/np.log(4)))))
    pos = np.interp(np.log(h),np.log(ds),ar(len(ds)))
    B = np.maximum(0,1-abs(ar(len(ds))[:,None]-pos))
    obs = np.flatnonzero(ok)
    N = min(320,len(obs)-1)
    # Beyond n/3 extrapolate the prior, fading learned corrections.
    d = np.minimum(ds,max(1,n//3))
    first = np.minimum(obs.searchsorted(d),len(obs)-N)[:,None]
    u = (ar(N)+.5)/N
    t = obs[first+ar(N)+((len(obs)-N-first)*(2*u-u*u)).astype(int)]
    # Spread leads by +/-45% within bands while keeping one-step leads exact.
    step = np.minimum(t,np.rint(d[:,None]*(.55+.9*((ar(N)*.618034)%1))).astype(int))
    o = t-step+1
    X,base = design(o.ravel(),t.ravel())
    err = (y[t]-base.reshape(t.shape)
           -np.einsum('ij,ij->i',X[:,:J],prior(step.ravel())).reshape(t.shape))
    X = X.reshape(len(ds),N,-1)
    # Robust ridge fits, one small normal equation per lead band.
    pen = (12+12*(ar(len(cols))>=J))*(1+np.minimum(cols,d[:,None]))*N/len(obs)
    pen *= mean(abs(err),1)[:,None]**2+eps**2
    # A 0.3% diagonal floor stabilizes almost collinear predictors.
    pen += .003*np.einsum('ijk,ijk->ik',X,X)+eps**2
    P = pen[:,:,None]*np.eye(len(cols))
    e = err
    for _ in range(2):
        wt = np.minimum(1,(mean(abs(e),1)[:,None]+eps)/(abs(e)+eps))
        A = X.transpose(0,2,1)*wt[:,None]
        beta = np.linalg.solve(A@X+P,A@err[:,:,None])
        e = err-(X@beta)[:,:,0]
    coef = B.T@(beta[:,:,0]*np.sqrt(d/ds)[:,None])
    avg = averages(np.array([n]))[0]
    level = avg[-1]+(prior(h)+coef[:,:J])@(avg[:-1]-avg[1:])
    if n>200:
        far = distant(z,w,avg,h)
        level += min(1,(n-200)/200)*h/(h+n/4)*(far-level)
    level += coef[:,-1]*(z[-1]-z[-2])
    for j,k in enumerate(ps):
        level += coef[:,J+j]*(z[(h-1)%k-k]-(c[n]-c[n-k])/k)

    idx = (t-n)%p
    scale = s[idx]*(1+.55*vol(o)*exp(-step/span))
    q = quant(e/scale)
    if N<24:
        # Few residuals: pool with a symmetric law based on the mean
        # absolute increment, with diffusion only for persistent series.
        zscore = ndtri(Q)
        sigma = mean(abs(np.diff(y[obs])))*np.sqrt(np.pi*(1+drift*(d-1))/2)
        q += (1-N/24)*(sigma[:,None]*zscore-(q-q[:,4:5]))
    # Shrink bias by four independent spans. Cap degrees-of-freedom inflation at 25%.
    bias = q[:,4]*len(obs)/(len(obs)+4*d)
    q = (q-q[:,4:5])*(1+leak+min(.25,(len(cols)+2)/N))+bias[:,None]
    bands = q.T@B
    phase = (h-1)%p
    width = s[phase]*(1+.55*vol(n)*exp(-h/span))
    width *= 1+drift*(np.sqrt(np.maximum(1,h/max(1,n//3)))-1)
    out = level+bands[4]+(bands-bands[4])*width
    if emp is not None:
        # Compare the earlier half of cycles against the same later targets.
        cut = np.searchsorted(t[0],split)
        if N-cut>=4:
            def loss(r):
                return mean(np.maximum(-Q*r,(1-Q)*r),(1,2))
            l1 = loss(old[idx[:,cut:]]-y[t[:,cut:],None])
            center = bias[:,None,None]
            l2 = loss((q[:,None]-center)*scale[:,cut:,None]+center-e[:,cut:,None])
            mix = clip(.4+2*(l2-l1)/(l2+eps),0,.8)*(1-.8*drift)
            out += (mix@B)*(emp[phase].T-out)

    return out


def zero_mass(y,ok,h,p,day):
    # Shrink zero frequencies towards the parent calendar, then estimate
    # persistence of zero runs after accounting for that calendar.
    n = len(y)
    state = (y==0)*1.
    rate = state.sum()/ok.sum()
    for k in ([p,7*p] if p==day and n>=28*p else [p]):
        count = min(48,n//k)
        a = state[-count*k:].reshape(count,k).sum(0)
        b = ok[-count*k:].reshape(count,k).sum(0)
        rate = (a+4*np.resize(rate,k))/(b+4)
    u = (state-rate[ar(-n,0)%k])*ok
    # Cap run correlation at .95 so a single run fades within tens of steps.
    rho = clip((u[1:]@u[:-1])/(u@u+eps),0,.95)
    prob = rate[(h-1)%k]+u[-1]*rho**h
    return clip(1+(Q[:,None]-prob)*np.sqrt(count+4),0,1)


@np.errstate(all='ignore')
def predict(y,H,m,freq):
    """Return conditional deciles as rows, with columns ordered by lead."""
    y = np.asarray(y,dtype=float)
    # A trailing gap advances the lead. Filled values do not become
    # observations for the regression or empirical distributions.
    t = np.flatnonzero(np.isfinite(y))
    if not t.size:
        return np.zeros((9,H))
    obs = y[t]
    if obs.max()==obs.min():
        return np.full((9,H),obs[0])
    gap = len(y)-1-t[-1]
    h = ar(1,H+1)+gap
    y = y[t[0]:t[-1]+1]
    n = len(y)
    ok = np.isfinite(y)
    ps,p,day = periods(m,freq,n)
    # Nonzero P90 avoids division by zero. Cap ratios at 1e5 for headroom.
    nz = abs(obs[obs!=0])
    j = int(.9*(len(nz)-1))
    unit = np.partition(nz,j)[j]
    raw = np.where(ok,clip(y/unit,-1e5,1e5),np.nan)
    lo,hi = raw[ok].min(),raw[ok].max()
    nonneg = obs.min()>=0
    j = (np.array([.1,.95])*(len(obs)-1)).astype(int)
    a,b = np.partition(raw[ok],j)[j]
    trans = nonneg and len(obs)>=64 and b>1.5*a
    # Floor the scale at 1% for local linearity. Limit sinh to +/-30 to avoid overflow.
    typ = max(.01,med(raw[raw>0])) if trans else 1
    x = np.arcsinh(raw/typ) if trans else raw
    loc = med(x[ok])
    scale = max(x[ok].std(),eps)
    full = fill((x-loc)/scale,ok,p)
    x = full.copy()
    if mean(obs==0)<.5:
        clean(x,7*p if day==p and n>=28*p else (p if p>1 else 9))

    season = np.zeros(n+h[-1])
    time = ar(-n,h[-1])
    leak = 0
    for d in ps:
        z = x-season[:n]
        f = template(z,d)
        season += f[time%d]
        strength = mean(f*f)/(mean(f*f)+mean(np.diff(z)**2)+eps)
        # Half-variance correction plus margin. Exponential weights give ~24 effective cycles.
        leak += .6*strength/min(24,n//d)
    adjust = 0.
    if day==p and p>1 and n>=14*p and leak>0:
        adjust = peers(x,p,season[n-7*p:n])[(h-1)%(7*p)]
    try:
        season += waves(x-season[:n],h[-1])
    except np.linalg.LinAlgError:
        pass
    z = x-season[:n]
    out = forecast(z,full-season[:n],ok,h,p,ps,leak)
    out = (out+season[n+h-1]+adjust)*scale+loc
    if trans:
        out = typ*np.sinh(clip(out,-30,30))
    if n<250:
        history = x*scale+loc
        if trans:
            history = typ*np.sinh(clip(history,-30,30))
        center = holt(history,p,h,history.min()>0)
        out += .4*min(1,(250-n)/100)*(center-out[4])
    # Allow two ranges of extrapolation while bounding explosive trends.
    bound = 2*(hi-lo)
    out = clip(out,0 if nonneg else lo-bound,hi+bound)
    if nonneg and lo==0:
        out *= zero_mass(y,ok,h,p,day)
    out = np.minimum(out*unit,np.finfo(float).max)
    if nonneg and np.all(obs==np.rint(obs)):
        # 80% rounding near zero halves at four counts as resolution matters less.
        out += .8/(1+out/4)*(np.rint(out)-out)
    return np.maximum.accumulate(np.nan_to_num(out,nan=obs[-1]),axis=0)
