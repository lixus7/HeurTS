"""Fixed-weight recurrent transformer for univariate deciles."""
import numpy as np
from functools import lru_cache

_E = 1.e-12


@lru_cache(64)
def build(m, freq, H, L):
    s = freq.upper().split('-')[0]
    unit = s.lstrip('0123456789')
    step = max(1, int(s[:len(s)-len(unit)] or 1))
    day = dict(S=86400, T=1440, MIN=1440, H=24, D=1).get(unit)
    periods = (day, 7*day, 365*day) if day else dict(
        B=(5,260), W=(52,), M=(12,), MS=(12,), ME=(12,),
        Q=(4,), QS=(4,), QE=(4,)).get(unit, ())
    cal = sorted({m, *(round(p/step) for p in periods)}-{0,1})
    # Positional codes for sparse attention and stratified patches
    idx = np.arange(L+H)
    j = idx[:min(384,L)]
    jitter = np.mod(j*((5**.5-1)/2),1)
    jitter2 = np.mod(j*(2**.5-1),1)
    steps = 3.**np.arange(1+int(np.ceil(np.log(min(L,H)+1)/np.log(3))))
    widths = 4**np.arange(1+int(np.log(L)/np.log(4)))
    # Haar filter bank, each pair reads the newest and preceding mean
    prior = np.ones((2,len(widths)))
    prior[0,0] = 2
    prior[1] = .45
    # Pointwise hidden projection, attention Q,K and residual mixer
    proj = np.array([[1.,0.],[1.,-1.]])
    Q = np.array([[1.,0.],[0.,1.],[.5,.5]])
    K = np.array([[1.,0.],[.5,.5],[.75,.25]])
    mix = np.array([.3,.35,.35])
    # The feed-forward residual has a capped ReLU in each direction.
    hidden = np.array([[1.,-1.],[-1.,1.]])
    read = np.array([.25,-.25])
    return dict(hidden=hidden,read=read,cal=cal,idx=idx,j=j,jit=jitter,off=jitter2,steps=steps,
                widths=widths,dilated=np.log([.45,.65]),bias=np.log(prior),proj=proj,Q=Q,K=K,mix=mix,sharp=np.array([1.,1.,3.])[:,None,None],
                dec=np.arange(1,10)/10,lead=np.arange(1,H+1))


def _lags(x, W):
    # Hard relative-position attention. Squared patch distances via FFT.
    n = len(x)
    p = W['idx'][1:n//3+1]
    known = [k for k in W['cal'] if k*2<=n]
    if len(p)<12:
        return known
    v = x-x.mean()
    v = np.clip(v,-4*v.std(),4*v.std())
    f = np.fft.rfft(v,1<<(2*n-1).bit_length())
    a = np.fft.irfft(f.real**2+f.imag**2)[1:len(p)+1]
    c = np.r_[0.,np.cumsum(v*v)]
    d = np.maximum(0,(c[n]-c[p]+c[n-p]-2*a)/(n-p))
    score = 1-d/(d.cumsum()/p+_E)
    score -= p/n
    for lag in known:
        if lag<=len(score):
            score[lag-1] += .08
    score[0] = -1
    best = score.argmax()
    k = int(p[best])
    if score[best]>.48 and k not in known:
        known.append(k)
    return sorted(known)


def _phase(x, p, W):
    # Right-aligned phase attention on complete patches, with two
    # frequency bands. The ramp projection removes inter-patch drift.
    n = len(x)
    r = n//p
    a = x[-r*p:].reshape(r,p)
    b = a.mean(1)
    slope = np.diff(b)
    ramp = (W['idx'][:p]-(p-1)*.5)/p
    a = (a-b[:,None]) - (.5*(np.r_[slope[0],slope]+np.r_[slope,slope[-1]]))[:,None]*ramp
    def pool(u):
        center = u.mean(0)
        noise = ((u-center)**2).sum()/(r*(r-1))
        energy = center @ center
        shrink = max(0.,1-2*noise/(energy+_E))
        # Dyadic attention on the cycle axis. Add a detail band only
        # when its energy exceeds the white-noise floor. Reuse the
        # final cycle state outside the observed interval.
        value = center*shrink
        if r>=4:
            diff = np.diff(u,axis=0)
            rough = np.sum(diff*diff,axis=1)[::-1].cumsum()
            width = r
            while width>=4:
                short = width//2
                delta = u[-short:].mean(0)-u[-width:].mean(0)
                floor = max(rough[width-2]/(2*(width-1)),rough[-1]/(2*(r-1)))
                power = delta @ delta
                gate = max(0.,1-2*floor*(1/short-1/width)/(power+_E))
                value += gate*delta
                width = short
        return value
    w = p//24
    if not w:
        return pool(a)
    cs = np.concatenate([a[:,-w-1:],a,a[:,:w]],1).cumsum(1)
    smooth = (cs[:,2*w+1:]-cs[:,:-2*w-1])/(2*w+1)
    return pool(smooth)+pool(a-smooth)


def _embed(x, h, W):
    n = len(x)
    t = W['idx'][:n]-n
    s = np.zeros(n)
    u = np.zeros(len(h))
    for p in _lags(x,W):
        v = _phase(x-s,p,W)
        s += v[t%p]
        u += v[(h-1)%p]
    z = x-s
    # Median of three, expressed with max/min pooling. Bounded residual.
    a,b,c = z[:-2],z[1:-1],z[2:]
    mid = np.maximum(np.minimum(a,b),np.minimum(np.maximum(a,b),c))
    lim = 5*np.mean(np.abs(np.diff(z)))+_E
    robust = np.r_[mid[0],mid,mid[-1]]
    z = robust+np.clip(z-robust,-lim,lim)
    return z,s,u


def _tokens(z, at, lead, W):
    # Parallel causal convolutions. Use prefix sums to fuse box kernels.
    pre = np.r_[0.,z.cumsum()]
    widths = W['widths']
    widths = widths[widths<=max(1,len(z)//3)]
    w = np.minimum(widths[:,None],np.maximum(1,at//2))
    mid = pre[at-w]
    recent = (pre[at]-mid)/w
    old = (mid-pre[np.maximum(0,at-2*w)])/w
    filters = W['proj'] @ np.array([recent.ravel(),old.ravel()])
    base,change = filters.reshape(2,*recent.shape)
    phase = (.5*(w-1)+lead/(1+lead/(3*w)))/w
    trend = base+change*phase
    features,bias = np.vstack([base,trend,pre[at]/at]), np.r_[W['bias'][:,:len(w)].ravel(),0.]
    # Phase-masked attention to recent residuals, in addition to the
    # fixed-position embedding. A prefix over repetitions implements
    # the two sparse heads with a constant number of gathers.
    banks = [features]
    prior = [bias]
    for p in W['cal']:
        if 2*p>len(z):
            continue
        table = np.zeros(len(z)+p+(-len(z))%p)
        table[p:p+len(z)] = z
        tab = table.reshape(-1,p)
        np.cumsum(tab,axis=0,out=tab)
        end = at+(lead-1)%p
        count = np.minimum(4,at//p)
        start = end-p*count
        lag = np.where(count>0,z[np.maximum(0,end-p)],base[0])
        pool = (table[end]-table[start])/np.maximum(1,count)
        pool = np.where(count>0,pool,base[0])
        banks.append(np.stack([lag,pool]))
        prior.append(W['dilated'])
    return np.vstack(banks), np.concatenate(prior)



def _block(tokens, truth, state, fresh, temp, bias, W, keys, scratch):
    # Star attention, one summary token and F convolution tokens per band.
    # Each historical coordinate is a channel of the query and key.
    N = truth.shape[1]
    d = state[:,:N]-truth
    # GLU: downweight coordinates dominated by an unpredictable shock
    mag = np.abs(d)
    gate = 1/(1+mag/(4*mag.mean(1,keepdims=True)+_E))
    q = W['Q'] @ np.stack([fresh, fresh*gate],1)
    q = q/(q.sum(-1,keepdims=True)+_E)
    np.add(keys, W['K'][:,1,None,None,None]*d[:,None,:], out=scratch)
    np.abs(scratch,out=scratch)
    dot = (scratch @ q.transpose(1,0,2)[...,None])[...,0]
    # Log-distance attention, common power temperature across heads
    dist = dot+_E
    logits = -W["sharp"]*temp*np.log(dist)+bias
    a = np.exp(logits-logits.max(-1,keepdims=True))
    a /= a.sum(-1,keepdims=True)
    value = (a.transpose(1,0,2) @ tokens)
    update = W['mix'] @ value
    # Gated feed-forward sublayer: soft trust region from context scale
    radius = 4*(mag.mean(1,keepdims=True)+_E)
    hidden = W['hidden'] @ np.stack((state,update),axis=1)
    hidden = np.minimum(np.maximum(hidden,0.),radius[:,None,:])
    return update + W['read'] @ hidden


def _decile(a,W):
    # GroupSort followed by sparse linear projection (type 8 ranks).
    u = np.sort(a,axis=-1)
    n = u.shape[-1]
    pos = np.clip(W['dec']*(n+1/3)-2/3,0,n-1)
    i = pos.astype(int)
    return u[...,i]+(pos-i)*(u[...,np.minimum(i+1,n-1)]-u[...,i])


def _read(state, target, lead, h, W, s, u, atom, n):
    N = target.shape[1]
    err = target-state[:,:N]
    loc = state[:,N:]
    q = _decile(err,W)
    center = q[:,4:5]
    # Pooling along the sample axis estimates the effective context size.
    e = err-err.mean(1,keepdims=True)
    rho = ((e[:,1:]*e[:,:-1]).sum(1)/((e*e).sum(1)+_E)).clip(0,.98)
    eff = np.maximum(1,N*(1-rho)/(1+rho))
    bias = center*eff[:,None]/(eff[:,None]+6)
    # Bias from attending to a finite, correlated memory. Widen more
    # when history only covers a few effectively independent windows.
    shrink = 1/np.sqrt(eff)
    gain = 1+.45*shrink+.18*np.sqrt(lead/n)
    stretch = gain[:,None,None]*(np.maximum(1,h/lead[-1])**.25)
    out = (loc+bias)[:,None,:]+(q-center)[:,:,None]*stretch
    # Second read head, local to a band of levels. Sorting implements
    # sparse one-dimensional attention, with linear two-neighbour splats.
    fit = state[:,:N]+s
    raw = target+s
    loc = loc+u
    out += u
    G = max(1,N//(32 if atom else 64))
    B = N//G
    ix = fit.argsort(1)[:,:G*B]
    def gather(v):
        return np.take_along_axis(v,ix,1).reshape(len(fit),G,B)
    knots = gather(fit).mean(-1)
    qlocal = _decile(gather(raw if atom else err),W)
    signal = knots[:,-1]-knots[:,0]
    noise = np.abs(err).mean(1)
    alpha = .6*signal/(signal+noise+_E)
    for i in range(len(lead)):
        hi = knots[i].searchsorted(loc[i]).clip(0,G-1)
        lo = np.maximum(0,hi-1)
        g = ((loc[i]-knots[i,lo])/(knots[i,hi]-knots[i,lo]+_E)).clip(0,1)
        local = qlocal[i,lo].T*(1-g)+qlocal[i,hi].T*g
        if atom:
            out[i] = local
        else:
            out[i] += alpha[i]*(local-q[i,:,None])
    pos = np.interp(np.sqrt(h),np.sqrt(lead),np.arange(len(lead)))
    weights = np.maximum(0,1-abs(pos-np.arange(len(lead))[:,None]))
    return np.einsum('dh,dqh->qh',weights,out)


def forward(x, W):
    v,valid,gap,zero,unit,source = x
    h = W['lead']+gap
    n = len(v)
    if n<8 or valid.sum()<5:
        return _decile(v[valid],W)[:,None]+np.zeros_like(h)
    # A reversible activation: covariance of level and variation
    # drives compression. A symmetric signal gets the identity.
    raw = v
    if np.isfinite(zero) and zero<=v.min():
        y = v-zero
        pivot = np.mean(y)+_E
        level = .5*(y[1:]+y[:-1])
        level = np.minimum(level,3*pivot)
        amp = abs(np.diff(y))
        amp = np.minimum(amp,4*amp.mean())
        a,b = level-level.mean(),amp-amp.mean()
        sim = (a@b)/np.sqrt((a@a)*(b@b)+_E)
        scale = pivot*(.12+3*max(0.,.45-sim))
        scale = max(scale,.02)
        if sim>.2:
            v = np.arcsinh(y/scale)
        else:
            scale = None
    else:
        scale = None
    z,s,u = _embed(v,h,W)
    cap = min(max(1,n//5),h[-1])
    lead = np.r_[W['steps'][W['steps']<cap],float(cap)]
    # Deterministic sparse patch mask. Position 0 denotes the first sample.
    observed = np.flatnonzero(valid)
    first = np.minimum(len(observed)-4,observed.searchsorted(n//8+lead))
    count = len(observed)-first
    N = min(count.min(),len(W['j']))
    j = W['j'][:N]
    offsets = (j+W['jit'][:N])*count[:,None]/N
    t = observed[first[:,None]+offsets.astype(int)]
    d = np.maximum(1,np.rint(lead[:,None]*(.5+W['off'][:N])).astype(int))
    o = np.maximum(2,t+1-d)
    at = np.r_[o.ravel(),np.full_like(h,n)]
    horizon = np.r_[d.ravel(),h]
    f,bias = _tokens(z,at,horizon,W)
    context = f[:,:t.size].reshape(len(f),*t.shape).transpose(1,0,2)
    tokens = np.concatenate([context,np.broadcast_to(f[:,t.size:],(len(lead),len(f),len(h)))],2)
    state = tokens[:,0]
    truth = z[t]
    fresh = np.exp(2*(t-n)/n)*(.1+.9*valid[o-1])
    temp = (4+6*np.minimum(1,np.sqrt(n/(32*lead))))[:,None]
    # The token projection is invariant across recurrent steps.
    keys = W['K'][:,0,None,None,None]*(tokens[:,:,:N]-truth[:,None,:])
    scratch = np.empty_like(keys)
    for _ in range(3):
        state = _block(tokens,truth,state,fresh,temp,bias,W,keys,scratch)
    atom = np.mean(raw[valid]==zero) >= .2
    out = _read(state,v[t]-s[t],lead,h,W,s[t],u,atom,n)
    if scale is not None:
        out = zero+scale*np.sinh(np.clip(out,0,v.max()+.7))
    if raw.min()>=zero:
        out = np.maximum(zero,out)
    if raw.max()<=zero:
        out = np.minimum(zero,out)
    if unit>0 and np.isfinite(unit) and np.all(source==np.rint(source)):
        out = zero+unit*np.rint((out-zero)/unit)
    return out


def predict(y,H,m,freq):
    y = np.asarray(y,dtype=float)[-8192:]
    H = int(H)
    ids = np.flatnonzero(np.isfinite(y))
    if not ids.size or H==0:
        return np.zeros((9,H))
    a = y[ids]
    if a.max()==a.min():
        return np.full((9,H),a[-1])
    gap = len(y)-1-ids[-1]
    ids -= ids[0]
    n = int(ids[-1]+1)
    valid = np.zeros(n,bool)
    valid[ids] = True
    L = max(8,1<<(n-1).bit_length())
    W = build(int(m),str(freq),H,L)
    with np.errstate(all='ignore'):
        # Keep a lone extreme from flushing the rest of the signal to
        # zero. Only rescale twice for extreme dynamic ranges.
        scale = np.abs(a).max()
        if len(a)>=8:
            runner = np.partition(np.abs(a),-2)[-2]
            if runner>0 and runner<scale*1.e-100:
                scale = runner
        v = a/scale
        center = np.median(v)
        dist = np.abs(v-center)
        k = max(1,len(a)//200)
        rad = np.partition(dist,-k-1)[-k-1]
        if not rad:
            if len(a)>=8:
                return np.full((9,H),center*scale)
            rad = dist.max()
        v = np.clip((v-center)/rad,-8,8)
        x = np.interp(np.arange(n),ids,v)
        out = forward((x,valid,gap,-center/rad,1/scale/rad,a),W)
        # Anchor the inverse affine map at zero wherever it is exact.
        out = np.where(out==-center/rad,0.,(out.clip(-12,12)*rad+center)*scale)
        return np.sort(np.nan_to_num(out,nan=a[-1]),axis=0)
