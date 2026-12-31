"""Fixed-weight causal filter bank with a quantile-pooling decoder."""
from functools import lru_cache
import numpy as np

_E = 1e-12


def _clock(freq):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip("0123456789")
    step = int(f[:len(f)-len(unit)] or 1) or 1
    day = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, HR=24).get(unit)
    if day:
        return [round(d*day/step) for d in (1, 7, 365)]
    periods = dict(D=[7,365], B=[5,260], W=[52], M=[12], ME=[12], MS=[12],
                   Q=[4], QE=[4], QS=[4])
    return [round(p/step) for p in periods.get(unit, [])]


@lru_cache(maxsize=48)
def build(m, freq, H, L):
    """L is the upper end of a length bucket. All kernels are shared in time."""
    periods = sorted({p for p in [m]+_clock(freq) if 2 <= p <= L//2})
    widths = [1]
    while widths[-1]*3 <= L//2:
        widths.append(widths[-1]*3)
    b = np.array(widths)
    h = np.arange(1, H+1)
    leads = [1]
    while leads[-1] < H:
        leads.append(min(H, leads[-1]*3+1))

    # Synthesis by linear B-splines in sqrt(time).
    root = np.sqrt(leads)
    mix = np.stack([np.interp(np.sqrt(h), root, row)
                    for row in np.eye(len(leads))])
    j = np.arange(320)
    grid = (j+.5)/len(j)
    jitter = .5+(j*((5**.5-1)/2))%1
    prior = np.r_[np.ones(len(b)), np.full(len(b), .55)]
    prior[0] = 1.5
    return dict(
        # Linear weights. A shared difference on prefix sums implements
        # all the box convolutions. The second use is dilated by b.
        pair=np.array([[.5,.5],[1.,-1.]]),
        bands=np.array([[1.,0.],[-1.,1.]]),
        inv=1./b[:,None], offset=(b-1)*.5, prior=prior,
        decay=np.exp(-2*grid), mix=mix, h=h,
        # Routing, subsampling and pooling coordinates.
        periods=periods, b=b, leads=np.array(leads), grid=grid,
        jitter=jitter, q=np.arange(1,10)/10, lags=np.arange(L//4+1))


def _box(x, k):
    z = np.empty(len(x)+1)
    z[0] = 0
    np.cumsum(x, out=z[1:])
    return (z[k:]-z[:-k])/k


def _lag_pool(x, W):
    # FFT evaluates all inner products of a signal with its delayed copies.
    # d[t] is the mean squared output of the dilated difference at lag t.
    n = len(x)
    t = W['lags']
    t = t[t<=n//4]
    x = x-x.mean()
    a = np.fft.rfft(x, 1 << (2*n-1).bit_length())
    c = np.fft.irfft(a*a.conj())[:len(t)]
    v = np.r_[0., np.cumsum(x*x)]
    d = np.maximum(v[-1]-v[t]+v[n-t]-2*c, 0)/(n-t)
    score = 1-d*t/(np.cumsum(d)+_E)-t/n
    score[:2] = -1
    k = score.argmax()
    return int(k), np.clip((score[k]-.45)*5, 0, 1)


def _fold(x, p, W):
    # Delay-align a causal box filter on the observed segment only.
    n = len(x)
    a = _box(x, p)
    c = (p-1)//2
    if p%2 == 0:
        a = .5*(a[:-1]+a[1:])
        c += 1
    d = x-np.pad(a, c, mode='edge')
    k = n//p
    block = d[-k*p:].reshape(k, p)
    # Low and high circular bands, followed by dilation-p mean pooling.
    r = p//24
    z = block
    if r:
        z = _box(np.concatenate([block[:,-r:],block,block[:,:r]],axis=1).ravel(), 2*r+1)
        z = z[np.arange(k)[:,None]*(p+2*r)+np.arange(p)]
    bands = (W['bands'] @ np.stack([z,block]).reshape(2,-1)).reshape(2,k,p)
    avg = bands.mean(1)
    noise = np.mean((bands-avg[:,None])**2, axis=(1,2))/(k-1)
    signal = np.mean(avg*avg, axis=1)
    gate = np.maximum(0, 1-1.4*noise/(signal+_E))
    return gate @ avg


def _season(x, W):
    n = len(x)
    H = len(W['h'])
    p0, g = _lag_pool(x, W)
    out = np.zeros(n+H)
    t = np.arange(-n, H)
    periods = W['periods']
    for p in periods+([] if p0 in periods else [p0]):
        gain = 1. if p in periods else g
        if gain and 2 <= p <= n//2:
            a = _fold(x-out[:n], p, W)
            out += gain*a[t%p]
    return out


def _levels(x, W, t):
    # Causal box filters evaluated just at pooled positions and the endpoint.
    # Prefix sums at negative indices are the left padding integrated backwards.
    b = W['b'][:, None]
    pad = 2*int(b[-1,0])
    c = np.empty(len(x)+1+pad)
    c[0] = 0
    np.cumsum(x, out=c[1:len(x)+1])
    c[-pad:] = x[0]*np.arange(-pad,0)
    idx = t-b
    z = c[idx]
    a = (c[t]-z)*W['inv']
    prev = (z-c[idx-b])*W['inv']
    return a, (a-prev)*W['inv']


def _deciles(e, valid, q):
    # Equivalent to linear quantile pooling on the unmasked part of each row.
    count = valid.sum(1)
    full = count<4
    count[full] = e.shape[1]
    y = np.sort(np.where(valid | full[:,None], e, np.inf), axis=1)
    t = q[:,None]*(count-1)
    k = t.astype(int)
    j = np.arange(len(count))
    lo = y[j,k]
    hi = y[j,np.ceil(t).astype(int)]
    return lo+(t-k)*(hi-lo)


def _read(x, target, W, mask):
    n = len(x)
    b = W['b']
    leads = W['leads']
    # Strided pooling positions with fixed jitter to avoid phase locking.
    u = np.minimum(leads, max(1,n//6))
    lag = np.maximum(1, np.rint(u[:,None]*W['jitter'])).astype(int)
    lag[u==1] = 1
    i = n-lag-((n-lag)*.75*W['grid']).astype(int)
    i = i.clip(1, n-1)
    truth = i+lag-1
    valid = mask[truth] & mask[i-1]
    a, d = _levels(x, W, np.append(i,n))
    levels = a[:,:-1].reshape(len(b), *i.shape)
    slopes = d[:,:-1].reshape(levels.shape)
    trends = levels+slopes*(lag+W['offset'][:,None,None])
    bank = np.concatenate([levels,trends]).transpose(1,0,2)
    y = target[truth]
    loss = abs(bank-y[:,None])
    common = np.median(loss, axis=1)
    w = (valid*W['decay']+1e-6)/(1+common/(6*common.mean(1,keepdims=True)+_E))

    # Channel attention from pooled absolute differences.
    mass = W['prior']*np.minimum(1,n/np.r_[3*b,6*b])**2
    dist = (loss@w[:,:,None])[:,:,0]/w.sum(1,keepdims=True)+_E
    gate = mass*(dist.min(1,keepdims=True)/dist)**8
    gate /= gate.sum(1,keepdims=True)
    v, r = np.split(gate, 2, axis=1)
    endpoint = (v+r)@a[:,-1]+r@(d[:,-1]*W['offset'])
    slope = r@d[:,-1]
    e = y-(gate[:,None]@bank)[:,0]
    q = _deciles(e,valid,W['q'])
    center = np.sqrt(np.minimum(1.,n/(12*u)))*q[4]
    width = (1+.6*np.sqrt(u/n))*(leads/u)**.25
    pos = endpoint@W['mix']+W['h']*(slope@W['mix'])
    return pos+(center+(q-q[4])*width)@W['mix']


def _compress(x, W):
    if len(x)<=32 or x.min()<0<x.max():
        return x, 0.
    n = len(x)
    coarse, fine = abs(W['pair'] @ np.stack([x[1:],x[:-1]]))
    mid = np.median(coarse)
    hi = coarse>mid
    contrast = (np.median(fine[hi]) if hi.any() else 0)/(np.median(fine[~hi])+_E)
    gate = np.clip((contrast-1.25)*2,0,1)*np.clip((n-32)/96,0,1)
    if not gate:
        return x, 0.
    scale = max(.25*mid,.125*np.quantile(abs(x),.95),_E)/max(gate,_E)
    return np.arcsinh(x/scale), scale


def _despike(x, W):
    # Three-sample median residual with phase-aligned max pooling.
    med = x.copy()
    med[1:-1] = np.clip(x[1:-1],np.minimum(x[:-2],x[2:]),np.maximum(x[:-2],x[2:]))
    med[0], med[-1] = med[1], med[-2]
    impulse = x-med
    lo, hi = np.quantile(x, [.05,.95])
    width = 6*np.median(abs(np.convolve(x,W['pair'][1],'valid')))+.05*(hi-lo)+_E
    support = np.zeros_like(x)
    for p in W['periods']:
        aligned = np.minimum(abs(impulse[p:]), abs(impulse[:-p]))
        aligned *= impulse[p:]*impulse[:-p]>0
        support[p:] = np.maximum(support[p:], aligned)
        support[:-p] = np.maximum(support[:-p], aligned)
    return med+impulse/(1+(impulse/(width+3*support))**4)


def forward(x, W):
    """Input channels are scaled values and a binary observation mask."""
    original, mask = x
    n = len(original)
    x, scale = _compress(original, W)
    clean = _despike(x, W)
    s = _season(clean, W)
    out = _read(clean-s[:n], x-s[:n], W, mask)+s[n:]
    # Sparse skip
    empty = 1-np.mean(abs(np.sign(x[mask])))
    modulation = np.mean(abs(s[:n]))/(np.mean(abs(x-x.mean()))+_E)
    skip = np.clip(4*empty-1,0,1)*np.clip(2-3*modulation,0,1)
    if skip:
        out = (1-skip)*out+skip*np.quantile(x[mask],W['q'])[:,None]
    # Range activation with one span of extrapolation.
    lo, hi = np.min(x), np.max(x)
    out = np.clip(out, 0 if lo==0 else lo-(hi-lo), 0 if hi==0 else hi+(hi-lo))
    if scale:
        span = np.ptp(original)
        out = np.clip(scale*np.sinh(out), original.min()-span, original.max()+span)
    return out


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)[-8192:]
    valid = np.flatnonzero(np.isfinite(y))
    if len(valid)<2:
        return np.full((9,H), y[valid[0]] if valid.size else 0.)
    start, end = valid[0], valid[-1]+1
    gap = len(y)-end
    z = y[valid]
    if z.min()==z.max():
        return np.full((9,H), z[0])
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        scale = np.max(abs(z))
        # Keep at least ten bits of headroom for a lone extreme reading.
        runner_up = np.partition(abs(z),-2)[-2]
        if runner_up > 0:
            scale = min(scale, 1024*runner_up)
        t = np.arange(start,end)
        x = np.clip(z/scale,-1.,1.)
        if len(x)<len(t):
            x = np.interp(t,valid,x)
        e = 1 << (len(t)-1).bit_length()
        L = e*3//4 if len(t)<=e*3//4 else e
        W = build(int(m), str(freq), int(H+gap), L)
        q = forward((x,np.isfinite(y[start:end])), W)[:,gap:]
        return np.sort(np.nan_to_num(q*scale), axis=0)
