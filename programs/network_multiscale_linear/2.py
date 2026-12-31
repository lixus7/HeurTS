"""Fixed multiscale convolution, lag attention and order-statistic readout."""
import numpy as np
from functools import lru_cache
from scipy.special import ndtri


def _calendar(m, freq):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or 1) or 1
    day = {'S':86400,'T':1440,'MIN':1440,'H':24}.get(unit)
    if day:
        cycles = [day/24, day, 7*day]
    else:
        cycles = {'D':[7,365], 'B':[5,260], 'W':[52], 'M':[12], 'MS':[12],
                  'ME':[12], 'Q':[4], 'QS':[4], 'QE':[4]}.get(unit, [])
    return sorted({m} | {round(c/step) for c in cycles})


def _head(n, d):
    # Columns are past and final origins. Two adjacent rectangular kernels
    # per scale, implemented by three taps on the integral signal.
    u = min(d, max(1,n//5))
    k = min(384, n//2)
    lead = np.maximum(1, np.rint(u*(.5+np.arange(k)*.61803398875%1))).astype(int)
    lo = max(2,n//4)
    t = np.rint(lo + (n-lead-lo)*np.arange(k)/max(1,k-1)).astype(int)
    origin = np.r_[t,n]
    size = np.minimum(2**np.arange((n-1).bit_length()+1)[:,None],origin)
    half = np.maximum(1,size//2)
    far = origin-size
    mid = origin-half
    # Damping starts at two spans. Gain on the half-block contrast tends to four.
    lead = np.r_[lead,d]
    rate = (half-1+2*lead)/size
    gain = rate/(1+.25*(lead/size)**2)**.5
    prior = np.r_[np.ones(len(size)),.55*np.minimum(1,size[2:,-1]/d)]
    prior[-1] *= 2
    prior[len(size)-1] *= 2
    time = np.exp(2*(t-n)/n)
    time /= time.sum()
    strength = min(24.,4+2*np.sqrt(n/u))
    return (origin, t+lead[:-1]-1, far, mid, 1./size, 1./half, gain[2:],
            np.log(prior),time,strength,min(1.,np.sqrt(d/u)-1),u/n)


@lru_cache(32)
def build(m, freq, H, L):
    n = L
    periods = tuple(p for p in _calendar(m,freq) if 2<=p<=n//2)
    lag = np.arange(2,n//4+1)
    width = max(2,n//12)
    i = np.arange(n)
    hp = (np.maximum(0,i-width), np.minimum(n,i+width+1))
    q = np.arange(1,10)/10
    h = np.arange(1,H+1)
    d = [1]
    while d[-1]<min(H,max(1,n//4)):
        d.append(min(3*d[-1],H))
    if d[-1]<H: d.append(H)
    # Linear interpolation on the square-root time axis
    blend = np.stack([np.interp(np.sqrt(h),np.sqrt(d),row) for row in np.eye(len(d))])
    heads = [_head(n,v) for v in d] if n>=8 else []
    primary = [m] if m in periods else periods[:1]
    grid = i[:n//2]+.5
    W = dict(n=n,h=h,periods=periods,lag=lag,hp=hp,q=q,grid=grid,
             heads=heads,blend=blend,primary=primary)
    if not heads:
        W['short'] = 1/(1+np.sqrt(h))
        return W
    if primary:
        p = primary[0]
        route = .5+(h-1)//p
        W['envelope'] = 1+2*route/(n//p+route)

    # Comparison matrix for the final-origin gate, shared by all heads.
    inv, half = heads[0][4:6]
    span = 1/inv[:,-1]
    sub = 1/half[2:,-1]
    z = span[None,:]
    contrast = (sub[:,None]-z)/span[2:,None]
    active = 2*z <= np.r_[span,span[2:]][:,None]
    end = n-span.astype(int)
    W['terminal'] = (end, np.maximum(0,end-span.astype(int)), contrast,
                     .35+2/np.sqrt(z),active)

    # Nine-channel signed residual readout. The central four nonzero
    # coefficients estimate a reference scale by interquantile distances.
    bell = ndtri(q)
    scale = np.array([0,-1,-1,0,0,0,1,1,0])/(2*(bell[7]+bell[6]))
    center = np.eye(9)-np.eye(9)[4]
    target = np.outer(bell,scale)
    matrices = []
    for head in heads:
        extra, r = head[-2:]
        spread = (center+(.35+r)*(target-center))*np.sqrt(1.08+2*r)*(1+.4*extra)
        matrices.append((spread,1/(1+8*r),.8/(1+n*r/96)))
    W['readout'] = matrices
    return W


def _recurrence(x,W):
    # Top-1 attention between a high-pass channel and its translated copies.
    lag = W['lag']
    left,right = W['hp']
    s = np.r_[0,x.cumsum()]
    z = x-(s[right]-s[left])/(right-left)
    z = np.clip(z,-4*np.mean(abs(z)),4*np.mean(abs(z)))
    fft = np.fft.rfft(z,2*len(z))
    a = np.fft.irfft(abs(fft)**2)
    a /= a[0]+1e-24
    score = (a[lag]-.35*a[lag//2])*(a[lag]>=a[lag-1])*(a[lag]>a[lag+1])
    j = np.argmax(score)
    return lag[j], np.clip((score[j]-.36)*5,0,1)


def _phase(x,p,grid):
    # Remove block means and a within-block ramp before pooling cycles.
    k = min(64,len(x)//p)
    v = x[-p*k:].reshape(k,p)
    center = v.mean(1,keepdims=True)
    slope = (center[-1]-center[0])/(k-1)
    v = v-center-slope*(grid[:p]/p-.5)
    # Frequency-wise energy gates. Shared high band retains sharp edges.
    z = np.fft.rfft(v,axis=1)
    a = z.mean(0)
    power = abs(a)**2
    noise = np.mean(abs(z-a)**2,axis=0)/(k-1)
    local = np.maximum(0,1-3*noise/(power+1e-24))
    joint = max(0,1-1.6*noise.sum()/(power.sum()+1e-24))
    weight = np.maximum(local,joint)
    return np.fft.irfft(a*weight,n=p)


def _terminal(x,s,head,weights):
    # Compare each channel's implied recent averages with successively
    # finer observations. All rows use the same short-memory noise floor.
    _,_,far,mid,inv,half,*_ = head
    l = (s[-1]-s[far[:,-1]])*inv[:,-1]
    a = (s[-1]-s[mid[:,-1]])*half[:,-1]
    b = (s[mid[2:,-1]]-s[far[2:,-1]])/(mid[2:,-1]-far[2:,-1])
    end,prev,contrast,tolerance,active = weights
    trend = a[2:,None]+(a[2:]-b)[:,None]*contrast
    delta = np.vstack([l[:,None]-l,trend-l])
    diff = abs(l-(s[end]-s[prev])/np.maximum(end-prev,1))
    floor = np.mean(abs(np.diff(x[-96:])))+1e-12
    tol = floor*tolerance+.7*diff
    error = (abs(delta)/tol*active).max(1)
    return 1.5*np.log1p(np.maximum(0,error-1)**2)


def _attend(x,s,W,penalty):
    origin,target,far,mid,inv,invhalf,gain,bias,time,temp,extra,fraction = W
    level = (s[origin]-s[far])*inv
    recent = (s[origin]-s[mid])*invhalf
    older = (s[mid[2:]]-s[far[2:]])/(mid[2:]-far[2:])
    trend = recent[2:]+(recent[2:]-older)*gain
    v = np.concatenate((level,trend))
    residual = x[target]-v[:,:-1]
    loss = abs(residual)@time
    logits = bias-penalty-temp*np.log(loss+1e-12)
    attn = np.exp(logits-logits.max())
    attn /= attn.sum()
    return attn@v[:,-1],attn@residual,time


def _pool(e,w,q):
    order = e.argsort()
    mass = w[order]
    return np.interp(q,mass.cumsum()-.5*mass,e[order])


def _robust(x,periods):
    # Max pooling over repeated innovations protects recurring narrow peaks.
    m = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(x,2,mode='reflect'),5),axis=1)
    m[:2] = np.median(x[:5])
    m[-2:] = np.median(x[-5:])
    r = x-m
    agree = np.zeros_like(x)
    for p in periods:
        a = np.concatenate((np.zeros(p),r[:-p]))
        b = np.concatenate((r[p:],np.zeros(p)))
        agree = np.maximum(agree,np.maximum(a*np.sign(r),b*np.sign(r)))
    d = abs(np.diff(x))
    radius = 5*np.median(d)+.5*d.mean()+1e-12
    return m+np.clip(r,-radius-2*agree,radius+2*agree)


def _atom(x,W,pred):
    # A second order-statistic path on the original support. In the
    # multiplicative branch, cycle totals and within-cycle shares factor.
    n,q,h = W['n'],W['q'],W['h']
    gate = np.clip(((x==0).mean()-.06)*6,0,1)*(x.min()>=0)
    if not gate: return pred
    pooled = np.quantile(x,q)[:,None]
    prob = (x==0).mean()
    for p in W['primary']:
        k = n//p
        a = x[-p*k:].reshape(k,p)
        phi = a.mean(0)
        noise = np.mean((a-phi)**2)/(k-1)
        power = np.var(phi)
        strength = np.clip((power/(noise+1e-24)-2)/4,0,1)
        # Contrast of half-history means drives the cycle envelope.
        level = a.mean(1)
        change = level[-k//2:].mean()-level[:k//2].mean()
        jitter = np.mean(abs(np.diff(level)))
        trend = np.clip(abs(change)/(jitter+1e-12)-.5,0,1)
        target = level.mean()+trend*change*W['envelope']
        ratio = np.clip(target/(level.mean()+1e-12),.4,2)
        adjusted = a*(level.mean()/(level[:,None]+1e-12)).clip(.5,2)
        profile = np.quantile(adjusted,q,axis=0)
        profile += .4*(adjusted.mean(0)-profile[4])
        shape = profile[:,(h-1)%p]*ratio
        same = (a==0).mean(0)[(h-1)%p]
        prob = prob+(same-prob)*strength*k/(k+4)
        pooled = np.maximum(0,pooled+strength*(shape-pooled))
    readout = gate*pooled+(1-gate)*pred
    return readout*(q[:,None]>prob)


def _volatility(x):
    delta = abs(np.diff(x))
    a = np.mean(delta)+1e-12
    delta = np.minimum(delta,4*a)
    recent = np.mean(delta[-48:])
    rel = (recent+.2*a)/(np.mean(delta)+.2*a)
    return np.clip(rel,.4,2.5)


def _link(x):
    # Volatility and level channels over adjacent observations. A large
    # normalized inner product activates a near-logarithmic nonlinearity.
    level = (x[1:]+x[:-1])*.5
    noise = abs(np.diff(x))
    level -= level.mean()
    noise -= noise.mean()
    affinity = (level@noise)/np.sqrt((level@level)*(noise@noise)+1e-24)
    gate = np.clip((affinity-.05)*4,0,1)*(x.min()>0)
    return (.2*np.median(abs(x))+2*(1-gate)+1e-10) if gate else 0.


def forward(x,W):
    n,h,q = W['n'],W['h'],W['q']
    if n<8:
        y = np.quantile(x,q)[:,None]
        return y+(x[-1]-y)*W['short']
    z = _robust(x,W['periods'])
    link = _link(z)
    if link: z = np.arcsinh(z/link)
    season = np.zeros(len(h))
    paths = [(p,1.) for p in W['periods']]
    if len(W['lag'])>=8:
        p,g = _recurrence(z,W)
        if p not in W['periods'] and g>0:
            paths.insert(0,(p,g))
    for p,g in paths:
        a = g*_phase(z,p,W['grid'])
        season += np.resize(a,len(h))
        z -= np.tile(a,(n+p-1)//p)[-n:]
    s = np.r_[0,z.cumsum()]
    penalty = _terminal(z,s,W['heads'][0],W['terminal'])
    vol = _volatility(z)
    out = []
    for head,(matrix,bias,power) in zip(W['heads'],W['readout']):
        mu,e,mass = _attend(z,s,head,penalty)
        v = _pool(e,mass,q)
        out.append(mu+bias*v[4]+(matrix@v)*vol**power)
    pred = np.stack(out,axis=1)@W['blend']+season
    if link: pred = np.minimum(3,link*np.sinh(np.clip(pred,-32,32)))
    if x.min()>=0: pred = np.maximum(0,pred)
    if x.max()<=0: pred = np.minimum(0,pred)
    return _atom(x,W,pred)


def predict(y,H,m,freq):
    y = np.asarray(y,dtype=float)[-8192:]
    good = np.flatnonzero(np.isfinite(y))
    if not good.size: return np.zeros((9,H))
    tail = len(y)-1-good[-1]
    x = y[good]
    if x.min()==x.max(): return np.full((9,H),x[0])
    # Keep ordinary magnitudes representable even beside a huge glitch.
    mag = abs(x)
    scale = mag.max()
    ref = np.partition(mag,-2)[-2]
    if ref > 0 and scale*1e-8 > ref:
        scale = ref
    with np.errstate(over='ignore',under='ignore'):
        scaled = np.clip(x/scale,-32,32)
    x = np.interp(np.arange(good[0],good[-1]+1),good,scaled)
    # Logarithmic length buckets, discarding less than 1/16 at the left.
    block = 1 << max(0,len(x).bit_length()-5)
    n = len(x)//block*block
    yhat = forward(x[-n:],build(int(m),str(freq),int(H+tail),int(n)))[:,-H:]
    with np.errstate(over='ignore'):
        return np.sort(np.nan_to_num(yhat*scale),axis=0)
