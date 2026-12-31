"""Tied phase and scale attention. All times are indexed from the right."""
import numpy as np
from functools import lru_cache

E = 1.e-12


def _calendar(m, freq):
    s = str(freq).upper().split('-')[0]
    unit = s.lstrip('0123456789')
    step = int(s[:len(s)-len(unit)] or 1) or 1
    base = dict(S=86400, T=1440, MIN=1440, H=24).get(unit)
    if base:
        lags = [base, 7*base, base/24]
    else:
        lags = dict(D=[7,365], B=[5,260], W=[52], M=[12], MS=[12],
                    ME=[12], Q=[4], QS=[4], QE=[4]).get(unit, [])
    return tuple(dict.fromkeys([m]+[round(p/step) for p in lags]))


@lru_cache(maxsize=48)
def build(m, freq, H, L):
    """Create fixed projections and sparse relative positions for length bucket L."""
    # Sparse relative attention. For each query store positions of keys,
    # and the two endpoints of each constant segment of a value kernel.
    periods = tuple(p for p in _calendar(m,freq) if 1 < p <= L//2)
    far = max(1, min(H, L//4))
    h = np.unique(np.rint(np.geomspace(1,far,1+int(np.ceil(np.log(far)/np.log(3)))))).astype(int)
    B = h.size
    count = min(384, max(8, int(.56*L)))
    u = np.arange(count)
    delay = np.maximum(1,np.rint(h[:,None]*(.5+(u*np.sqrt(2))%1))).astype(int)
    delay = np.minimum(far,delay)
    # First token in a row is the actual future query.
    ages = (u+((u+1)*.61803398875)%1)/count
    lo = max(1,L//3)
    age = ((L-lo-delay)*ages).clip(0).astype(int)
    origin = np.column_stack((np.zeros(B,int), age+delay))
    lead = np.column_stack((h,delay))
    width = np.unique(np.minimum(max(1,L//2),[1,3,9,27,81,243,729,L]))
    trend = np.unique(np.maximum(1,[L//40,L//12,L//5]))
    width = np.r_[width,trend]
    slope = np.r_[np.zeros(len(width)-len(trend)),np.ones(len(trend))]
    prior = -.25*slope+.45*(width==1)
    w = width[:,None,None]
    offset = slope[:,None,None]*(lead+(w-1)*.5)/w
    offset = offset/(1+lead/(16*w))
    # Query projection on [1, reliability], key on four pooled features.
    Wq = np.array([[-2.,-2.,1.,0.],[-5.,-3.,0.,-1.]])
    Wk = np.eye(4)
    Wv = np.array([[1.,0.],[0.,1.]])
    # ReLU pair gives a signed residual.
    up = np.array([[1.,-1.],[-1.,1.]])
    down = np.array([.875,-.875])
    tau = np.arange(1,10)/10
    return dict(periods=periods, h=h, age=age, origin=origin, widths=w,
                slope_start=len(width)-len(trend), offset=offset, prior=prior, q=Wq, k=Wk, v=Wv, up=up, down=down,
                tau=tau, H=H, clock=np.arange(1,H+1), length=L)


def _avg(x,w):
    # Centered box convolution, replicated full windows at the edges.
    w = min(w,len(x))
    c = np.concatenate(([0.],x.cumsum()))
    v = (c[w:]-c[:-w])/w
    start = w//2
    buf = np.empty_like(x)
    buf[:start] = v[0]
    buf[start:start+v.size] = v
    buf[start+v.size:] = v[-1]
    return buf


def _lag(x):
    # Relative position dot products via convolution; one hard attention head.
    n = x.size
    z = x-_avg(x,max(4,n//5))
    z = z.clip(-4*z.std(),4*z.std())
    fft = np.fft.rfft(z,1 << (2*n-1).bit_length())
    p = np.arange(1,n//4+1)
    dot = np.fft.irfft(fft*fft.conj())[p]
    c = np.r_[0.,np.cumsum(z*z)]
    diff = np.maximum(0,(c[n-p]+c[n]-c[p]-2*dot)/(n-p))
    ref = diff.cumsum()/p
    score = 1-diff/(ref+E)-.6*p/n
    i = np.argmax(score)
    return p[i] if i and score[i]>.38 else 1


def _smooth(t,r):
    # All three circular convolutions use the same padding and kernel.
    t = np.concatenate((t[:,-r:],t,t[:,:r]),axis=1)
    c = np.empty((len(t),t.shape[1]+1))
    c[:,0] = 0
    np.cumsum(t,axis=1,out=c[:,1:])
    return (c[:,2*r+1:]-c[:,:-2*r-1])/(2*r+1)


def _phase_masks(mask, periods):
    # Position-only masks are unchanged across recurrent passes.
    n = len(mask)
    pos = np.arange(n)-n
    a = (.25+.75*mask)*np.exp(2.5*pos/n)
    masks = []
    for p in periods:
        phase = pos%p
        split = -(n//(2*p))*p
        weights = (a*(pos<split),a*(pos>=split),a)
        masks.append((p,phase,tuple((w,np.bincount(phase,w,minlength=p)+E)
                                     for w in weights)))
    return masks


def _phase(x, slot):
    p,phase,heads = slot
    y = x-_avg(x,p)
    templates = np.stack([np.bincount(phase,y*w,minlength=p)/norm
                          for w,norm in heads])
    halves,full = templates[:2],templates[2]
    halves -= halves.mean(1,keepdims=True)
    full -= full.mean()
    def gate(z):
        prod = 2*(z[0]@z[1])/(np.sum(z*z)+E)
        return min(1.,max(0.,(2*prod-.04)/(1+max(0.,prod))))
    if p<16:
        return full*gate(halves)
    r = max(1,p//32)
    smooth = _smooth(templates,r)
    low,base = smooth[:2],smooth[2]
    return gate(low)*base + gate(halves-low)*(full-base)


def _softmax(a,axis):
    v = np.exp(a-a.max(axis,keepdims=True))
    return v/v.sum(axis,keepdims=True)


def _positions(n,W):
    # Index arrays for the causal convolution. Only nonzero trend
    # channels need a second block and a half-window.
    j = W['origin']
    w = W['widths']
    k = np.minimum(j+w,n)
    t = W['slope_start']
    w = w[t:]
    l = np.minimum(k[t:]+w,n)
    mid = np.minimum(j+np.maximum(1,w//2),n)
    return k,k-j,l,np.maximum(1,l-k[t:]),mid,mid-j,(l-k[t:])/w


def _bank(x,W,positions):
    k,length,l,span,mid,half,fraction = positions
    t = W['slope_start']
    c = np.concatenate(([0.],x[::-1].cumsum()))
    end = c[W['origin']]
    start = c[k]
    tokens = (start-end)/length
    recent = tokens[t:]
    older = (c[l]-start[t:])/span
    first = (c[mid]-end)/half
    speed = recent-older
    kink = 4*(first-recent)-speed
    agreement = speed*speed/(speed*speed+1.5*kink*kink+E)
    recent += W['offset'][t:]*speed*(.15+.85*agreement)*fraction
    return tokens


def _block(x, mask, slots, state, W, positions):
    clean, memory, hidden = state
    n = len(x)
    resid = clean.copy()
    for slot,t in zip(slots,memory):
        resid -= t[slot[1]]
    newmem = []
    for slot,t in zip(slots,memory):
        j = slot[1]
        resid += t[j]
        update = _phase(resid,slot)
        t = t+.85*(update-t)
        newmem.append(t)
        resid -= t[j]
    raw = x-clean+resid
    # Local residual FFN rejects isolated, non-repeating impulses.
    prev = np.r_[raw[1],raw[:-1]]
    nxt = np.r_[raw[1:],raw[-2]]
    prev[0] = nxt[0] = np.median(raw[1:4])
    prev[-1] = nxt[-1] = np.median(raw[-4:-1])
    scale = np.median(abs(np.diff(raw)))+E
    limit = 6*scale+2*abs(prev-nxt)
    delta = raw-.5*(prev+nxt)
    clip = -delta*np.clip(abs(delta)/(limit+E)-1,0,1)
    clean = x+clip
    tokens = _bank(raw+clip,W,positions)
    # Lead queries cross-attend to scale tokens. Each token carries a vector
    # of values at parallel positions, including the masked future position.
    age = W['age']
    h = W['h']
    target = raw[n-1-age]
    weights = mask[n-1-age]
    loss = abs(tokens[:,:,1:]-target)
    cap = 6*np.median(loss,axis=(0,2))[:,None]+E
    loss = np.minimum(loss,cap)
    def pool(a):
        return (loss*a).sum(-1)/(a.sum(-1)+E)
    avg = pool(weights)+E
    local = pool(weights*np.exp(-12*age/n))+E
    stability = np.mean(abs(tokens-hidden),axis=-1)/(avg+E)
    keys = np.stack((np.log(avg),np.log(local),
                     np.broadcast_to(W['prior'][:,None],avg.shape),stability),-1)@W['k']
    queries = np.stack((np.ones(len(h)),np.sqrt(n/(n+16*h))),-1)@W['q']
    attention = _softmax(np.sum(queries*keys,axis=-1),0)
    context = np.einsum('kb,kbt->bt',attention,tokens)
    # Shared position-wise MLP and residual path.
    value = np.stack((context,hidden),-1)@W['v']
    hidden = hidden + np.maximum(0,value@W['up'])@W['down']
    return clean,newmem,hidden


def _decode(raw,mask,hidden,season,W,gap):
    # Rank-position attention on signed innovations.
    n = len(raw)
    age,h = W['age'],W['h']
    e = raw[n-1-age]-hidden[:,1:]
    valid = mask[n-1-age]
    ranks = np.argsort(e,axis=1)
    ordered = np.take_along_axis(e,ranks,axis=1)
    mass = np.take_along_axis(valid,ranks,axis=1)
    mass = mass+.0001
    cdf = (mass.cumsum(1)-mass*.5)/mass.sum(1,keepdims=True)
    tau = W['tau']
    q = np.stack([np.interp(tau,c,v) for c,v in zip(cdf,ordered)])
    q = (q-q[:,4:5])*(1+np.minimum(.3,5/n+.33*np.sqrt(h[:,None]/n))) + q[:,4:5]*n/(n+12*h[:,None])
    d = W['clock']+gap
    ix = np.searchsorted(h,d).clip(0,h.size-1)
    left = np.maximum(0,ix-1)
    mix = np.minimum(1,(np.sqrt(d)-np.sqrt(h[left]))/(np.sqrt(h[ix])-np.sqrt(h[left])+E))
    def interp(v):
        return v[left].T*(1-mix)+v[ix].T*mix
    return season+interp(hidden[:,0])+interp(q)*np.maximum(1,d/h[-1]).clip(max=4)**.22


def _atoms(y,mask,p,out,W,gap):
    # Phase tokens summarize activity. RBF dot-product attention pools
    # observations from phases with similar probability of being active.
    n = len(y)
    phase = (np.arange(n)-n)%p
    count = np.bincount(phase,mask,minlength=p)
    on = np.bincount(phase,mask*(y!=0),minlength=p)
    prob = (on+2*on.sum()/(count.sum()+E))/(count+2)
    strength = max(0,1-np.mean(prob*(1-prob)/(count+2))/(prob.var()+E))
    rate = prob.mean()+strength*(prob-prob.mean())
    # Conditional magnitude with a separate zero atom, rolled forward by
    # a scalar recurrent persistence gate on centered binary activations.
    recent = np.exp(3*np.arange(-n,0)/n)
    j = (W['clock']+gap-1)%p
    d = W['clock']+gap
    binary = (y!=0).astype(float)
    delta = (binary-rate[phase])*mask
    carry = np.clip(delta[1:]@delta[:-1]/(delta@delta+1),0,.995)**d
    mass = rate[j]*(1-carry)+binary[-1]*carry
    sign = 1 if y.max()>0 else -1
    rank = W['tau'][:,None] if sign>0 else 1-W['tau'][:,None]
    level = 1-(1-rank)/(mass+E)
    centers = np.linspace(0,1,21)
    order = np.argsort(abs(y))
    keys = rate[phase[order]]
    att = np.exp(-.5*((centers[:,None]-keys)/.11)**2)
    att *= (mask*binary*(.5+recent))[order]
    c = (att.cumsum(1)-att*.5)/(att.sum(1,keepdims=True)+E)
    row = np.rint(20*rate[j]).astype(int)
    value = np.zeros_like(out)
    for z in np.unique(row):
        value[:,row==z] = np.interp(level[:,row==z],c[z],y[order])
    occupancy = np.clip(level*mass*np.sqrt(n)+.5,0,1)
    empirical = value*occupancy
    use = np.clip((1-mass)*3,.2,1)
    base = use*empirical+(1-use)*out
    coherence = rate.var()/(rate.mean()*(1-rate.mean())+E)
    gate = np.clip(3*coherence-1,0,1)
    if gate==0:
        return base
    cycle = _avg(y,p)
    ratio = y/(cycle+np.sign(cycle)*.15*np.mean(abs(y))+E)
    pattern = np.bincount(phase,ratio*mask,minlength=p)/(count+E)
    pattern = pattern/(pattern.mean()+E)
    radius = max(p,(n//(5*p))*p)
    last = y[-radius:].mean()
    diff = last-y[-2*radius:-radius].mean()
    d = W['clock']+gap
    future = last+diff*(d/radius+.5)/(1+(d/radius)**2/3)
    center = pattern[j]*future
    residual = y-pattern[phase]*cycle
    weight = mask*rate[phase]**2*recent
    ii = np.argsort(residual)
    w = weight[ii]+E
    quant = np.interp(W['tau'],(w.cumsum()-.5*w)/w.sum(),residual[ii])
    value = center+quant[:,None]*np.minimum(1,2*mass)
    return base+gate*(value-base)


def forward(x,W):
    """x is the normalized history, observed-position mask and trailing gap."""
    signal,mask,gap=x
    n = len(signal)
    low,high = signal.min(),signal.max()
    if n < 5:
        return np.broadcast_to(np.quantile(signal,W['tau'])[:,None],(9,W['H']))
    side = (low>=0 or high<=0)
    factor = max(.03,.7*np.median(abs(signal)))
    compress = side and np.quantile(abs(signal),.9)>2.25*factor
    y = np.arcsinh(signal/factor) if compress else signal
    extra = _lag(y) if n>=32 else 1
    periods = tuple(dict.fromkeys((extra,*W['periods'])))
    periods = [p for p in periods if p>1]
    slots = _phase_masks(mask,periods)
    positions = _positions(n,W)
    # Initialize only the unit-width convolution, using the same sums.
    prefix = np.concatenate(([0.],y[::-1].cumsum()))
    hidden = prefix[W['origin']+1]-prefix[W['origin']]
    state = y,[np.zeros(p) for p in periods],hidden
    for _ in range(3):
        state = _block(y,mask,slots,state,W,positions)
    clean,memory,hidden = state
    raw = y.copy()
    season = np.zeros(W['H'])
    for p,t in zip(periods,memory):
        raw -= t[(np.arange(n)-n)%p]
        season += t[(W['clock']+gap-1)%p]
    out = _decode(raw,mask,hidden,season,W,gap)
    pad = high-low
    if compress:
        out = factor*np.sinh(out.clip(-12,12))
    if side and np.sum(mask*(signal==0))>=.12*mask.sum():
        out = _atoms(signal,mask,W['periods'][0] if W['periods'] else (periods[0] if periods else 1),out,W,gap)
    return out.clip(0 if low>=0 else low-pad,0 if high<=0 else high+pad)


def predict(y,H,m,freq):
    """Forecast deciles 0.1 through 0.9 as rows, future steps as columns."""
    y = np.asarray(y,dtype=float)[-8192:]
    idx = np.flatnonzero(np.isfinite(y))
    if idx.size==0:
        return np.zeros((9,H))
    a = y[idx]
    if np.all(a==a[0]):
        return np.full((9,H),a[0])
    gap = len(y)-idx[-1]-1
    idx -= idx[0]
    n = int(idx[-1]+1)
    with np.errstate(all='ignore'):
        b = abs(a[a!=0])
        k = int(.98*(len(b)-1))
        scale = np.partition(b,k)[k]
        values = (a/scale).clip(-8,8)
        grid = np.interp(np.arange(n),idx,values)
        mask = np.zeros(n)
        mask[idx] = 1.
        stride = max(1,2**(n.bit_length()-5))
        W = build(int(m),str(freq),int(H),n//stride*stride)
        result = forward((grid,mask,gap),W)
        return np.sort(np.nan_to_num(result*scale),axis=0)
