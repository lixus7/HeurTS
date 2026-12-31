"""Fixed multiscale convolution, phase attention and rank pooling.

All temporal matrices are shared across tokens. A box convolution is
stored as its support and evaluated by subtracting prefix sums.
"""
import numpy as np
from functools import lru_cache

_E=1.e-12


def build(m,freq,H,L):
    """Map valid context length to a cached length bucket."""
    b=16
    while b<L:
        b=b*3//2
    return _weights(int(m),str(freq).upper(),int(H),b)

@lru_cache(maxsize=96)
def _weights(m,f,H,b):
    periods={'Q':(4,), 'M':(12,), 'W':(52,), 'D':(7,365),
             'H':(24,168),'T':(1440,10080),'5T':(288,2016),
             '15T':(96,672),'10S':(6,360)}
    ps=sorted({p for p in (m,)+periods.get(f,()) if 1<p<=b//2})
    widths=np.array([w for w in [1,3,9,27,81,243,729,2187,6561] if w<=b])
    # Linear readouts on the box filters: stationary and constant velocity.
    I=np.eye(len(widths))
    U=np.vstack([I,I[1:]])
    V=np.vstack([I*0,I[1:]/widths[1:,None]])
    prior=np.r_[2.,np.ones(len(I)-1),np.full(len(I)-1,.45)]
    h=np.array([1,3,8,21,55,144,377,987,2584,6765])
    h=h[h<=min(max(1,b//4),3*H)]
    offsets=np.arange(min(384,b))
    # Quasi-uniform grid of relative time offsets.
    jitter=((offsets+.5)*.61803398875)%1-.5
    span=np.maximum(1,np.rint(h[:,None]*(1+jitter))).astype(int)
    q=np.arange(1,10)/10
    # Age of the mean at each velocity output. Shared two-tap filters
    # operate on neighbours, interleaved cycles and lag similarities.
    age=(U@widths[:,None]-1)*.5*(V.sum(1)>0)[:,None]
    filters=np.array([[.5,.5],[.5,-.5],[1.,-.5]])
    return dict(filters=filters,age=age,nodes=np.linspace(.05,.95,6),
                ps=ps,primary=max(1,m,periods.get(f,(1,))[0]),widths=widths,U=U,V=V,bias=np.log(prior),h=h,span=span,
                q=q,steps=np.arange(1,H+1),time=np.arange(b),
                lag=np.arange(2,1+b//4),fft_size=1<<(b+b//4-1).bit_length())


def _center(x,w):
    n=len(x)
    i=np.clip(np.arange(n)-w//2,0,n-w)
    s=np.r_[0.,np.cumsum(x)]
    return x-(s[i+w]-s[i])/w


def _cycle(x,p,valid,W):
    # Aligned phase pooling and interleaved differences.
    k=len(x)//p
    a=_center(x,p)[-k*p:].reshape(k,p)
    mask=valid[-k*p:].reshape(k,p)
    def pool(z,w):
        return (z*w).sum(0)/np.maximum(w.sum(0),1)
    f=pool(a,mask)
    even,odd=W['filters'][1]
    d=even*pool(a[::2],mask[::2])+odd*pool(a[1::2],mask[1::2])
    f-=f.mean()
    d-=d.mean()
    def smooth(z):
        r=p//24
        if not r:return z*0
        c=np.r_[0.,np.cumsum(np.r_[z[-r:],z,z[:r]])]
        return (c[2*r+1:]-c[:-2*r-1])/(2*r+1)
    def gate(z,e):
        return z*np.maximum(0,1-1.55*(e@e)/(z@z+_E**2))
    g=smooth(f)
    e=smooth(d)
    phase=gate(g,e)+gate(f-g,d-e)
    # Late-cycle skip connection, gated by slow vs alternating change.
    z=np.exp(-np.arange(k-1,-1,-1)[:,None]/4)
    tail=pool(a,mask*z)
    tail-=tail.mean()
    change=tail-f
    var=(d@d)*(k*(z*z).sum()/z.sum()**2-1)
    confidence=np.clip(1-2*var/(change@change+_E**2),0,1)
    return phase+confidence*change*min(1,(k-2)/8)


def _period(x,W):
    # One head of hard lag attention, with a null token.
    n=len(x)
    l=W['lag']
    z=_center(x,min(n,max(8,n//10)))
    a=np.fft.rfft(z,W['fft_size'])
    ac=np.fft.irfft(a*a.conj())[:l[-1]+1]/(z@z+_E**2)
    direct,sub=W['filters'][2]
    score=direct*ac[l]+sub*np.maximum(0,ac[l//2])
    j=score.argmax()
    return int(l[j]) if score[j]>max(.28,3/np.sqrt(n)) else 1


def _channels(x,W,index):
    i=index+1
    w=W['widths'][:,None]
    s=np.r_[0.,x.cumsum()]
    a=(s[i]-s[np.maximum(0,i-w)])/np.minimum(w,i)
    j=np.maximum(1,i-w)
    d=a-(s[j]-s[np.maximum(0,j-w)])/np.minimum(w,j)
    v=W['V']@d
    u=W['U']@a+v*W['age']
    return u,v


def forward(x,W):
    """Inputs are scaled samples, observation mask, lag and scaled origin."""
    x,mask,gap,offset=x
    # Variance stabilizing activation with a level-dependent gain.
    y=x+offset
    above=x>0
    delta=abs(np.diff(x))
    high=above[1:]&above[:-1]
    low=~above[1:]&~above[:-1]
    def pool(which):
        return (delta@which)/(which.sum()+1)
    gain=np.clip(2*(pool(high)-pool(low))/(pool(high)+pool(low)+_E),0,1)
    gain*=float(y.min()>=-_E)*min(1,min(high.sum(),low.sum())/12)
    alpha=gain/(.25*abs(offset)+.05+_E)
    def inverse(z):
        return np.sinh(np.clip(z,-8,8))/alpha-offset if alpha>_E else z
    if alpha>_E:
        x=np.arcsinh(alpha*y)
    n=len(x)
    t=W['time'][:n]
    steps=W['steps']+gap
    raw=x
    # Suppress impulses unsupported by either neighbours or phase.
    left,right=np.r_[x[1],x[:-1]],np.r_[x[1:],x[-2]]
    a,b=W['filters'][0]
    local=a*left+b*right
    noise=np.quantile(abs(np.diff(x)),.8)+_E
    err=np.maximum(0,np.maximum(np.minimum(left,right)-x,x-np.maximum(left,right)))
    peak=err
    for p in W['ps']:
        if n>=2*p:
            err=np.minimum(err,np.minimum(abs(x-np.r_[x[p:2*p],x[:-p]]),
                                          abs(x-np.r_[x[p:],x[-2*p:-p]])))
    clean=x-(x-local)*np.clip((err-.35*peak)/(3*noise)-1,0,1)
    # Series and forecast tokens share the same periodic embedding.
    season=np.zeros(len(steps))
    for p in (*W['ps'],_period(clean,W)):
        if 1<p<=n//2:
            f=_cycle(clean,p,mask,W)
            clean=clean-f[(t-n)%p]
            x=x-f[(t-n)%p]
            season+=f[(steps-1)%p]
    # A short-context lag head follows changes in phase or period.
    recent=min(n,max(64,8*W['primary']))
    z=_center(clean[-recent:],max(2,recent//6))
    l=W['lag'][W['lag']<=recent//4]
    if len(l):
        a=np.fft.rfft(z,W['fft_size'])
        corr=np.fft.irfft(a*a.conj())/(z@z+_E**2)
        score=corr[l]-.8*np.maximum(0,corr[l//2])
        j=score.argmax()
        p=l[j]
        strength=np.clip((score[j]-max(.32,3/np.sqrt(recent)))*3,0,1)
        if strength>0:
            f=strength*_cycle(clean[-recent:],p,mask[-recent:],W)
            phase=f[(t[-recent:]-n)%p]
            clean[-recent:]-=phase
            x=x.copy()
            x[-recent:]-=phase
            season+=f[(steps-1)%p]
    grid=W['h']
    count=max(1,np.searchsorted(grid,n//4,side='right'))
    grid=grid[:count]
    q=W['q']
    # Stationary head pools the unshifted marginal order statistics.
    marginal=np.quantile(raw[mask>0],q)
    flat=abs(raw-marginal[4])
    mobility=np.mean(abs(np.diff(raw)))/(flat.mean()+_E)
    stationary=np.clip(2*mobility-1,0,1)
    # Grid attention, batch all horizons and evaluate just the queried tokens.
    warm=min(n-2,max(1,n//5))
    size=min(W['span'].shape[1],n-warm)
    end=np.linspace(warm,n-1,size).astype(int)
    dist=np.minimum(W['span'][:count,:size],np.minimum(end,max(1,n//3)))
    src=end-dist
    weight=mask[end]*mask[src]+.01
    weight*=np.exp(3*(end/n-1))
    weight/=weight.sum(axis=-1,keepdims=True)
    u,v=_channels(clean,W,np.r_[src.ravel(),n-1])
    forecast=(u[:,:-1]+v[:,:-1]*dist.ravel()).reshape(len(u),count,size)
    energy=np.einsum('ij,kij->ik',weight,abs(clean[end]-forecast))+_E
    neff=n/grid
    logits=W['bias']-np.minimum(24,4+np.sqrt(neff[:,None]))*np.log(energy)
    att=np.exp(logits-logits.max(axis=-1,keepdims=True))
    att/=att.sum(axis=-1,keepdims=True)
    mu=att@u[:,-1]+grid*(att@v[:,-1])
    residual=x[end]-np.einsum('kij,ik->ij',forecast,att)

    # Order-statistic pooling. The same gate acts on all nine outputs.
    cost=(abs(residual-np.median(residual,axis=1,keepdims=True))*weight).sum(1)
    reference=weight@flat[end]
    gates=stationary*np.clip(1+6*(cost-reference)/(reference+_E),0,1)
    idx=np.argsort(residual,axis=1)
    w=np.take_along_axis(weight,idx,1)
    prob=np.cumsum(w,axis=1)-w/2
    values=np.take_along_axis(residual,idx,1)
    quant=np.stack([np.interp(q,p,r) for p,r in zip(prob,values)])
    width=1+.38/np.sqrt(neff)
    knots=(mu+quant[:,4]*neff/(neff+6))[:,None]+(quant-quant[:,4,None])*width[:,None]
    root,anchors=np.sqrt(steps),np.sqrt(grid)
    out=np.array([np.interp(root,anchors,row) for row in knots.T])
    out+=season
    # Cross-attention to similarly sized signals, with rank pooling
    # at a few query levels. Keep the marginal head for short contexts.
    key=raw[end]-residual
    level=out[4]
    scale=cost+_E
    sd=np.mean(abs(key-key.mean(axis=1,keepdims=True)),axis=1)
    gain=.7*np.clip(1-.5*scale/(sd+_E),0,1)*min(1,size/256)
    nodes=np.quantile(key,W['nodes'],axis=1).T
    window=scale*.6+sd*.24
    dx=np.take_along_axis(key,idx,1)[:,None,:]-nodes[:,:,None]
    local=w[:,None,:]/(1+(dx/window[:,None,None])**2)**2
    mass=local.sum(axis=2)
    cdf=(local.cumsum(axis=2)-local*.5)/mass[:,:,None]
    pooled=np.array([[np.interp(q,p,v) for p in group]
                     for group,v in zip(cdf,values)])
    shrink=gain[:,None]*mass/(mass+.10)
    delta=(pooled-quant[:,None,:])*shrink[:,:,None]
    adjust=[[np.interp(level,node,d) for d in row.T]
            for node,row in zip(nodes,delta)]
    pos=np.interp(root,anchors,np.arange(count))
    at=np.arange(len(steps))
    lo=pos.astype(int)
    add=np.asarray(adjust)
    out+=((1-(pos-lo))[:,None]*add[lo,:,at]+(pos-lo)[:,None]*add[np.minimum(count-1,lo+1),:,at]).T
    gate=np.interp(root,anchors,gates)
    # Repeated zeros create a point mass at the lower support boundary.
    z=inverse(gate*marginal[:,None]+(1-gate)*out)
    floor=np.clip(10*np.mean(abs(y)<_E),0,1)*float(y.min()>=-_E)
    return z+floor*np.maximum(0,-offset-z)


def predict(y,H,m,freq):
    """Return deciles as a (9,H) float64 array, including any tail lag."""
    y=np.asarray(y,dtype=float)[-8192:]
    j=np.flatnonzero(np.isfinite(y))
    if not len(j):return np.zeros((9,H))
    z=y[j]
    if z.min()==z.max():return np.full((9,H),z[0])
    scale=np.max(abs(z))
    z=z/scale
    # Protect wide dynamic ranges with a scale supported by two readings.
    a,b=np.quantile(z,[.01,.99])
    if len(z)>=10:
        a=max(a,np.partition(z,1)[1])
        b=min(b,np.partition(z,-2)[-2])
    radius=b-a
    if radius>0:z=z.clip(a-4*radius,b+4*radius)
    shift=np.median(z)
    fac=np.max(abs(z-shift))
    if not fac:return np.full((9,H),shift*scale)
    t=np.arange(j[0],j[-1]+1)
    x=np.interp(t,j,(z-shift)/fac)
    mask=np.isfinite(y[t]).astype(float)
    W=build(m,freq,H,len(t))
    result=forward((x,mask,len(y)-1-j[-1],shift/fac),W)
    with np.errstate(over='ignore',under='ignore'):
        result=(shift+fac*result.clip(-3,3))*scale
    return np.sort(np.nan_to_num(result),axis=0)
