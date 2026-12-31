"""Fixed temporal filters, routed phase filters and absolute-loss attention."""
import numpy as np
from functools import lru_cache

_E = 1e-12


@lru_cache(64)
def build(m, freq, H, L):
    # The box filters are stored as two taps on an integral channel.
    widths = (1, 3, 8, 20, 50, 128, 320, 800, 2048)
    base, rate, prior = [], [], []
    eye = np.eye(2*len(widths))
    for i, w in enumerate(widths):
        level = eye[2*i]
        # Two adjacent blocks: mean of the first minus mean of the second
        contrast = 2*(level-eye[2*i+1])
        for gain, limit, mass in [(0,1,1), (.5,1,.36), (1,3,.32)]:
            base.append(level)
            rate.append(contrast*gain)
            prior.append((w, limit, mass))
    unit = str(freq).upper().split('-')[0]
    tag = unit.lstrip('0123456789')
    step = max(int(unit[:len(unit)-len(tag)] or 1),1)
    day = {'H':24,'T':1440,'MIN':1440,'S':86400,'D':1}.get(tag)
    periods = ([day,7*day,365*day] if day else
               {'W':[52], 'M':[12], 'ME':[12], 'MS':[12], 'Q':[4],
                'B':[5,260]}.get(tag,[]))
    cal = np.zeros(L+1)
    for p in periods:
        if 1 < round(p/step) <= L:
            cal[round(p/step)] = 1
    if 1 < m <= L:
        cal[m] = 2
    # Channels: phase, 3 recent offsets, secular change.
    phase = np.array([[1,0,0,0,0],[1,1,0,0,0],[1,0,1,0,0],
                      [1,0,0,1,0],[1,0,0,1,1]],float)
    i = np.arange(224)
    return dict(cal=cal, win=np.outer(widths,[1,2]).ravel(),
                base=np.array(base),rate=np.array(rate),prior=np.array(prior).T,
                phase=phase, pprior=np.array([1,.42,.7,.85,.45]),
                spans=np.array([1,4,32]), pool=np.array([0,1/24]),
                q=np.arange(1,10)/10,
                grids=np.array([i+(i*.61803398875)%1, (i*np.sqrt(2))%1]),
                leads=3**np.arange(1+int(np.ceil(np.log(L)/np.log(3)))),
                future=np.arange(1,H+1))


def _prefix(x):
    return np.r_[0.,x.cumsum()]


def _avg(c, end, width):
    k = np.minimum(end,width)
    return (c[end]-c[end-k])/k


def _route(x,W):
    # Autocorrelation attention. Compare each lag with the surrounding lags.
    n = len(x)
    t = np.arange(n)
    r = max(3,n//12)
    a,b = np.maximum(0,t-r),np.minimum(n,t+r+1)
    c = _prefix(x)
    z = x-(c[b]-c[a])/(b-a)
    lim = 4*np.sqrt(z@z/n)
    z = z.clip(-lim,lim)
    f = np.fft.rfft(z,1 << (2*n-1).bit_length())
    ac = np.fft.irfft(f.real**2+f.imag**2)
    p = np.arange(1, n//2+1)
    c = _prefix(z*z)
    d = ((c[-1]-c[p]+c[n-p]-2*ac[p])/(n-p)).clip(0)
    gain = 1-d/(_E**2+d.cumsum()/p)
    cal = W['cal'][p]
    score = gain - np.where(cal>0, .1-.22*(cal-1), .48+p/n)
    score[(p==1)|((cal==0)&(p>n//4))] = -1
    out = []
    for _ in range(2):
        j = score.argmax()
        if score[j]<=0:
            break
        period = int(p[j])
        out.append((period,1. if cal[j] else .48))
        score[period-1::period] -= max(0,gain[j])+.05
        score[abs(p-period)<max(1,period//12)] = -1
    return out


def _sample(n, good, W, horizon):
    limit = min(horizon,max(1,n//4))
    centers = W['leads'][W['leads']<limit]
    centers = np.append(centers,limit)
    if len(centers)>1 and centers[-2]*1.5>limit:
        centers = np.delete(centers,-2)
    splits = [0]
    origins, leads = [], []
    for d in centers:
        low = max(1,(d+1)//2)
        high = min((3*d)//2,n//2)
        start = n//4+high
        size = n-start
        count = min(W['grids'].shape[1],size*(high-low+1))
        a,b = W['grids'][:,:count]
        y = start+(a*(size/count)).astype(int)
        h = low+(b*(high-low+1)).astype(int)
        o = y-h+1
        mask = good[y]&good[o-1]
        if mask.sum()<4:
            mask = good[y]
        if not mask.any():
            mask = y==y.max()
        origins.append(o[mask])
        leads.append(h[mask])
        splits.append(splits[-1]+int(mask.sum()))
    return centers,splits,np.concatenate(origins),np.concatenate(leads)


def _memory(x,W,o,h):
    c = _prefix(x)
    u = _avg(c,o,W['win'][:,None])
    w,cap,prior = W['prior'][:,:,None]
    reach = np.minimum(cap,(h+(w-1)*.5)/w)
    a = W['base']@u + reach*(W['rate']@u)
    # No extrapolation without two blocks. Pool longer memories just once.
    mask = np.where(W['rate'].any(1)[:,None], 2*w <= o, w < 2.5*o)
    return np.where(mask,a,u[0]),prior[:,0]*mask[:,-1]


def _season(x,W,p,o,h,trust):
    # o is the number of observations available. Every lag in the
    # phase convolution ends strictly before o, including smoothing.
    n = len(x)
    end = np.arange(1,n+1)
    c = _prefix(x)
    out, pri = [], []
    repeats = 1+(end-1)//p
    fallback = x[o-1]
    co = c[o]
    trends = {}
    for scale in (1,4):
        length = np.minimum(o//2,scale*p).clip(1)
        drift = 2*(_avg(c,o,length)-_avg(c,o,2*length))
        trends[scale] = drift*np.minimum(2,(h+(length-1)/2)/length)
    for frac in W['pool']:
        r = round(frac*p)
        if frac and not r:
            continue
        z = _avg(c,end,2*r+1) if r else x
        buf = np.zeros(((n+p-1)//p,p))
        buf.flat[:n] = z
        acc = buf.cumsum(axis=0)
        idx = (o-p+(h+r-1)%p).clip(0)
        valid = (o>=p+r)
        e = (o-p+r).clip(1)
        windows = []
        for w in (1,max(3,p//6),p):
            length = np.minimum(e,w)
            windows.append(((co-c[o-length])/length,e-length,length))
        # Mean offset from the last K complete cycles at matching phases.
        for k in W['spans']:
            if k>1 and n<=(k//4+1)*p:
                continue
            tmp = acc.copy()
            tmp[k:] -= acc[:-k]
            profile = tmp.ravel()[:n]/np.minimum(k,repeats)
            ref = _prefix(profile)
            re = ref[e]
            offsets = [level-(re-ref[start])/length for level,start,length in windows]
            feat = np.array([profile[idx],*offsets,trends[min(4,k)]])
            block = W['phase']@feat
            out.append(np.where(valid,block,fallback))
            pri.append(trust*W['pprior']*(.5 if k==1 else 1))
    return out,pri


def _quant(x,q):
    return np.interp(q*len(x)-.5,np.arange(len(x)),np.sort(x))


def _decode(q,past,target,now,eff,zero):
    residual = target-past
    bias = _quant(residual,q)
    center = bias[4]
    spread = bias-center
    width = 1+.68/np.sqrt(eff)
    bias = center*eff/(eff+10) + width*spread
    ans = now[None,:]+bias[:,None]
    # Cross-attend to past predictions of comparable magnitude.
    groups = min(8,len(target)//(20 if zero else 32))
    strength = 0.
    if groups>=2:
        size = len(past)//groups
        idx = np.linspace(0,len(past)-1,size*groups).round().astype(int)
        idx = past.argsort()[idx].reshape(groups,size)
        xs = past[idx].mean(1)
        def local_quant(x):
            ranks = np.sort(x[idx])
            vals = np.array([np.interp(q*size-.5,np.arange(size),r) for r in ranks])
            return np.array([np.interp(now,xs,v) for v in vals.T])
        sn = past.std()/(abs(residual).mean()+_E)
        strength = sn/(sn+.35)
        local = now+local_quant(residual)
        ans += (.85 if zero else .55*eff/(eff+12))*strength*(local-ans)
    if zero:
        unconditional = _quant(target,q)[:,None]
        atom = unconditional
        if groups>=2:
            atom = atom+strength*(local_quant(target)-atom)
        # Gate translation by how well the zero/active process is resolved.
        risk = abs(residual).mean()/(abs(target-np.median(target)).mean()+_E)
        mix = np.clip(2*(.95-risk),0,1)
        ans = atom+mix*(ans-atom)
        ans *= np.clip(np.maximum(now,0)/(target.mean()*.12+_E),0,1)**mix
    return ans


def _shrink(x,cycles):
    # Redescending activation around a causal median. Recurrent excursions
    # receive a skip connection via the lag that agrees with them.
    delta = abs(np.diff(x))
    typical = np.partition(delta,len(delta)*3//4)[len(delta)*3//4]
    left = np.pad(x,(3,0),mode='edge')
    u,v,w = left[:-3],left[1:-2],left[2:-1]
    ref = np.maximum(np.minimum(u,v),np.minimum(w,np.maximum(u,v)))
    gap = abs(x-ref)
    for p,_ in cycles:
        gap[p:] = np.minimum(gap[p:],abs(x[p:]-x[:-p]))
    limit = 5*typical + _E
    gate = np.minimum(1,limit/(gap+_E))**3
    return ref+gate*(x-ref)


def forward(x,W):
    obs,good,scale,tail = x
    n = len(obs)
    q = W['q']
    future = W["future"]+tail
    if good.sum()<6:
        return np.broadcast_to(_quant(obs[good],q)[:,None],(9,len(future)))
    # Signed variance stabilization for one-sided time series.
    positive = obs.min()>=0
    zero = positive and (obs==0).mean()>=.25
    a = np.median(abs(obs))
    turn = max(a,abs(obs).max()/32,_E)
    squash = positive and not zero
    z = np.arcsinh(obs/turn) if squash else obs
    cycles = _route(z,W)
    centers,splits,o,h = _sample(n,good,W,future[-1])
    truth = z[o+h-1]
    # A bank of short-lead probes ending in the most recent block.
    end = np.arange(max(n//2,n-48),n)
    end = end[good[end]]
    lag = np.minimum(end,1+np.arange(len(end))%min(12,max(1,n//12)))
    recent = z[end]
    o,h = np.r_[o,end-lag+1],np.r_[h,lag]
    if not zero:
        clean = _shrink(z,cycles)
        if not np.array_equal(z,clean):
            z = clean
            cycles = _route(z,W)
    o,h = np.r_[o,np.full(len(future),n)],np.r_[h,future]
    values,prior = _memory(z,W,o,h)
    bank,mass = [values],[prior]
    for p,trust in cycles:
        v,s = _season(z,W,p,o,h,trust)
        bank.extend(v)
        mass.extend(s)
    bank = np.vstack(bank)
    prior = np.concatenate(mass)
    query = bank[:,-len(future):]
    # Excess short-lead risk after a possible change of regime.
    local = abs(bank[:,splits[-1]:-len(future)]-recent).mean(1)
    j = splits[min(3,len(centers))]
    usual = abs(bank[:,:j]-truth[:j]).mean(1)
    extra = np.maximum(0.,local-1.25*local.min()-(usual-usual.min()))
    excess = extra/(local.min()+usual.min()+.05*usual.mean()+_E)
    prior *= (1+excess)**(-8*min(1,len(end)/24))
    outs = []
    for i,d in enumerate(centers):
        s = slice(splits[i],splits[i+1])
        history = bank[:,s]
        target = truth[s]
        error = abs(history-target)
        common = np.mean(error,axis=0)
        weight = np.exp(2*(o[s]/n-1))/np.maximum(1,common/(4*common.mean()+_E))
        loss = (error@weight)/weight.sum()
        eff = max(1,min(len(target),n/d))
        temp = min(28,4+2*np.sqrt(eff))
        cost = loss+.025*loss.mean()+_E
        attention = prior*(cost.min()/cost)**temp
        attention /= attention.sum()
        past = attention@history
        now = attention@query
        outs.append(_decode(q,past,target,now,eff,zero))
    # Tent attention on log distance. Outside its support widen slowly.
    d = np.log(centers)
    loc = np.interp(np.log(future),d,np.arange(len(d)))
    mix = np.maximum(0,1-abs(loc-np.arange(len(d))[:,None]))
    ans = np.einsum('dh,dqh->qh',mix,np.array(outs))
    factor = np.clip(future/centers[-1],1,4)**.33
    if not zero:
        ans = ans[4]+(ans-ans[4])*factor
    lo,hi = z.min(),z.max()
    bound = min(hi-lo,.8) if squash else hi-lo
    ans = ans.clip(max(0,lo-bound) if positive else lo-bound,hi+bound)
    ans = turn*np.sinh(ans) if squash else ans
    if positive and 1<=scale<=1e9:
        raw = obs[good]*scale
        if np.max(abs(raw-np.rint(raw)))<1e-8:
            ans = np.rint(ans*scale)/scale
    return ans


def predict(y,H,m,freq):
    H = int(H)
    y = np.asarray(y,float)[-8192:]
    valid = np.flatnonzero(np.isfinite(y))
    if not valid.size:
        return np.zeros((9,H))
    data = y[valid]
    if data.min()==data.max():
        return np.full((9,H),data[0])
    tail = len(y)-1-valid[-1]
    n = int(valid[-1]-valid[0]+1)
    v = abs(data[data!=0])
    j = max(0,len(v)-1-max(1,len(v)//100))
    scale = np.partition(v,j)[j]
    with np.errstate(over='ignore',under='ignore'):
        u = (data/scale).clip(-16,16)
        t = np.arange(n)+valid[0]
        x = np.interp(t,valid,u)
        good = np.isfinite(y[t])
        W = build(int(m),str(freq),H,1<<(n-1).bit_length())
        pred = forward((x,good,scale,tail),W)*scale
        return np.sort(np.nan_to_num(pred),axis=0)
