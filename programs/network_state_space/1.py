"""Fixed gated state-space network for marginal forecast deciles."""
import numpy as np
from scipy.signal import lfilter
from functools import lru_cache

E = 1e-12

@lru_cache(128)
def build(m, freq, H, L):
    # Diagonal recurrent cells, with an extra integrator.
    age = np.array([0.,1.,4.,16.,64.,256.,1024.])
    age = age[age <= L/4]
    pole = np.r_[age/(1+age),1.]
    A = np.diag(pole)
    B = np.ones(len(pole))
    blocks = np.array([2,8,32,128,512,2048])
    blocks = np.r_[blocks[blocks<L/4],L]
    prior = np.r_[2.,np.ones(len(age)-1),2.,np.full(len(blocks)-1,.5),1.]
    cal = {'10S':(360,6),'5T':(288,2016),'15T':(96,672),'H':(24,168),
           'D':(7,365),'W':(52,),'M':(12,),'Q':(4,)}
    periods = sorted({m,*cal.get(freq.upper(),())})
    periods = tuple(p for p in periods if 1<p<=L//2)
    # Lag convolution, horizon anchors, stratified position encodings.
    lags = np.arange(1,L+1)
    h = np.arange(1,H+1)
    grid = np.unique(np.rint(np.geomspace(1,max(1,min(H,L//4)),
                       1+int(np.ceil(np.log(max(1,min(H,L//4)))/np.log(2.6))))).astype(int))
    sample = np.arange(min(512,L))
    pos = (sample+.5)/len(sample)
    jitter = .55+((sample+.5)*.61803398875%1)*.95
    K=np.array([.1,.2,.4,.2,.1])
    R=np.array([.25,.5,.25])
    return (A,B,blocks,prior,periods,lags,h,grid,pos,jitter,np.arange(1,10)*.1,K,R)

def frac(a,b):
    return a/(b+E)

def unit(x):
    return np.clip(x,0.,1.)

def lag_head(x,lags):
    # Hard attention on autocorrelation, normalized by lagged difference energy.
    n=len(x)
    p=lags[:n//5]
    z=np.fft.rfft(x,2**(2*n-1).bit_length())
    dot=np.fft.irfft(abs(z)**2)[p]
    ss=np.r_[0.,np.cumsum(x*x)]
    d=np.maximum(0,(ss[-1]-ss[p]+ss[n-p]-2*dot)/(n-p))
    score=1-(d+E)/(d.cumsum()/p+E)
    score[:2]=0
    score-=p/n
    i=score.argmax()
    return p[i],unit(5*(score[i]-.38))

def season(x,p,mask,K):
    # Centered p-point comb rejection, then a rotating phase accumulator.
    n=len(x)
    k=n//p
    s=np.r_[0.,x.cumsum()]
    ma=(s[p:]-s[:-p])/p
    level=np.pad(ma,((p-1)//2,p//2),mode='edge')
    if p%2==0:
        level=.5*(level+np.r_[level[0],level[:-1]])
    r=(x-level)[-k*p:].reshape(k,p)
    w=mask[-k*p:].reshape(k,p)
    template=(r*w).sum(0)/np.maximum(1,w.sum(0))
    # Circular shift state in the Fourier basis. Gate each mode by coherence.
    u=np.fft.rfft(template)
    u[0]=0
    res=np.fft.rfft((r-template)*w,axis=1)
    v=(abs(res)**2).mean(0)/(k-1)
    smooth=np.convolve(np.pad(v,2,mode="edge"),K,"valid")
    v=v+np.maximum(smooth-v,0)*min(1,4/k)
    power=abs(u)**2
    total=frac(power.sum(),v.sum())
    shared=unit(1-2/np.maximum(total,E))**2
    ratio=frac(power,v+.05*v.mean())
    gain=shared+(1-shared)*unit(1-2.5/np.maximum(ratio,E))**2
    return np.fft.irfft(u*gain,n=p),gain.mean()/k

def encode(x,A,B,blocks):
    # Parallel scans of (value, mass) with the same transition.
    inp=np.stack((x,np.ones_like(x)))
    states=np.empty((len(B),len(x)))
    for row,a,b in zip(states,A.diagonal(),B):
        s=lfilter([b],[1.,-a],inp)
        np.divide(s[0],s[1],out=row)
    return states,np.r_[0.,x.cumsum()],blocks

def decode(states,t,h):
    # Gather the integrator taps only at the queried positions.
    value,c,blocks=states
    j=t+1
    d=np.minimum(blocks.reshape((-1,)+(1,)*np.ndim(t)),np.maximum(1,j//2))
    recent=(c[j]-c[j-d])/d
    old=(c[j-d]-c[np.maximum(0,j-2*d)])/d
    slope=np.where(j==1,0.,(recent-old)/d)
    trend=recent+slope*(d-1)*.5
    trend=trend+slope*np.minimum(h,2*d)
    return np.concatenate((np.broadcast_to(value[:,t],(len(value),)+trend.shape[1:]),trend))


def attend(x,mask,states,prior,h,grid,pos,jitter,probs,df,R):
    n=len(x)
    anchors=np.unique(np.minimum(grid,max(1,n//4)))
    N=min(len(pos),max(4,n*2//3))
    # Each row attends to past states at a similar forecast distance.
    target=np.minimum(n-1,((.5+.5*pos[:N]*len(pos)/N)*n).astype(int))
    step=np.maximum(1,np.rint(anchors[:,None]*jitter[:N]).astype(int))
    step[0]=1
    origin=np.maximum(0,target-step)
    Y=decode(states,origin,step)
    w=.1+.9*mask[target]*mask[origin]
    w=w/w.sum(1,keepdims=True)
    err=x[target]-Y
    ae=abs(err)
    mae=(ae*w).sum(2)
    temp=6+np.minimum(34,.65*n/anchors)
    att=prior[:,None]*np.exp(-temp*np.log((mae+E)/(mae.min(0)+E)))
    # A second time scale detects persistent prediction failures.
    loc=w*np.exp((target+1-n)/(6+np.sqrt(anchors[:,None])))
    loc/=loc.sum(1,keepdims=True)
    risk=(ae*loc).sum(2)
    surprise=np.log((risk+E)/(risk.min(0)+E))
    shock=np.maximum.accumulate(np.maximum(0,surprise-np.log(1.8)),axis=1)
    stable=(att*np.exp(-2*shock)).sum(0)/att.sum(0)
    att*=np.exp(-np.minimum(60,10*shock))
    att/=att.sum(0)
    residual=(att[:,:,None]*err).sum(0)
    # Rank attention: linear interpolation between adjacent weighted ranks.
    order=residual.argsort(axis=1)
    v=np.take_along_axis(residual,order,1)
    z=np.take_along_axis(w,order,1)
    q=np.array([np.interp(probs,rank,a) for rank,a in zip(z.cumsum(1)-z*.5,v)]).T
    noise=np.sum(w*abs(residual),1)
    overlap=np.minimum(anchors,(noise/(noise[0]+E))**2)
    strength=overlap/n
    bias=stable*q[4]/(1+6*strength)
    spread=(q-q[4])*(1+1.5*strength+df)
    # Small samples: smooth the rank curves in the log-horizon direction,
    # compensating for the square-root growth of integrated innovations.
    grow=np.maximum(1,overlap)**.25
    shape=spread/grow
    shift=np.pad(shape,((0,0),(1,1)),mode='edge')
    spread=grow*(R[1]*shape+(R[0]*shift[:,:-2]+R[2]*shift[:,2:]))
    # Symmetric innovations prior for strongly overlapping horizons.
    diffuse=unit((overlap-1)/4)
    confidence=diffuse*unit(4*np.sqrt(strength))
    bias*=1-.6*confidence
    spread=(spread-.5*confidence*(spread+spread[::-1]))*(1+.12*confidence)
    lh,la=np.log(h),np.log(anchors)
    def read(a):
        return np.stack([np.interp(lh,la,row) for row in a])
    mid=(read(att)*decode(states,np.array([n-1]),h)).sum(0)
    extension=np.maximum(1,h/anchors[-1])**(.5*unit((overlap[-1]-1)/4))
    return mid+read(bias[None])+read(spread)*np.minimum(2,extension)

def atoms(x,mask,periods,probs,h):
    # Phase-keyed rank attention with a global rank token.
    n=len(x)
    base=np.quantile(x[mask],probs,method='inverted_cdf')[:,None]
    out=base+0*h
    confidence=0.
    for p in periods:
        k=n//p
        if k<2: continue
        y=x[-k*p:].reshape(k,p)
        w=mask[-k*p:].reshape(k,p)
        counts=w.sum(0)
        mu=(y*w).sum(0)/np.maximum(1,counts)
        energy=mu.var()
        noise=((y-mu)**2*w).mean()
        snr=unit(1-1.5*noise/((k-1)*energy+E))
        gate=snr*unit(6*k*energy/(noise+E)-6)
        if gate==0: continue
        # Rank attention over repeated phases, with exponential memory.
        # A shared activity state permits multiplicative changes even
        # when many phases are always closed.
        level=(y*w).sum(1)/np.maximum(1,w.sum(1))
        a=k//2
        drift=level[-a:].mean()-level[:a].mean()
        jitter=np.mean(np.diff(level)**2)/a
        rise=drift*unit(1-3*jitter/(drift**2+E))
        mean=level.mean()
        denom=mean+E if mean>=0 else mean-E
        slope=rise/(k-a)
        ratio=np.clip(1+slope*(np.arange(k)-(k-1)/2)/denom,.35,2)
        advance=np.clip(1+slope*(k*.5+np.minimum(h/p,k*.25))/denom,.35,2)
        y=y/ratio[:,None]
        order=y.argsort(0)
        val=np.take_along_axis(y,order,0)
        wt=np.take_along_axis(w*np.exp(-np.arange(k)[::-1,None]/max(4,k/5)),order,0)
        c=wt.cumsum(0)
        idx=(c[None,:,:]<probs[:,None,None]*c[-1]).sum(1)
        q=np.take_along_axis(val,idx,0)
        key=(h-1)%p
        alpha=gate*(1-confidence)*unit(counts[key]/3)
        out+=alpha*(advance*q[:,key]-out)
        confidence+=gate*(1-confidence)
    return out

def forward(x,W):
    A,B,blocks,prior,periods,lags,h,grid,pos,jitter,probs,K,R=W
    x,mask=x
    n=len(x)
    if n<8:
        return .5*(x[-1]+np.quantile(x,probs)[:,None])+0*h
    # Robust input normalization and local saturation.
    center=np.median(x)
    radius=np.quantile(abs(x-center),.95)+E
    x0=x
    x=center+np.clip(x-center,-4*radius,4*radius)
    # Local and seasonal support for isolated measurements.
    pad=np.pad(x,2,mode='reflect')
    # Median-of-five sorting network.
    a,b,c,d,e=(pad[j:j+n] for j in range(5))
    lo=np.maximum(np.minimum(a,b),np.minimum(c,d))
    hi=np.minimum(np.maximum(a,b),np.maximum(c,d))
    med=np.clip(e,np.minimum(lo,hi),np.maximum(lo,hi))
    bound=7*np.median(abs(np.diff(x)))+E
    typical=abs(x-med)
    support=0.
    for p in periods:
        if n>=2*p:
            same=abs(x[p:]-x[:-p])
            mismatch=np.minimum(np.r_[same,typical[-p:]],np.r_[typical[:p],same])
            support=np.maximum(support,unit(2-4*mismatch/(typical+E)))
    x=med+np.clip(x-med,-bound,bound)+support*(x-med-np.clip(x-med,-bound,bound))
    # The difference and pair mean channels probe scale dependence.
    mag=abs(x)
    avg=(mag[1:]+mag[:-1])*.5
    inc=abs(np.diff(x))
    key=avg>np.median(avg)
    rms=lambda v,s: ((v**2*s).sum()/(s.sum()+E))**.5
    high,low=rms(inc,key),rms(inc,~key)
    amp=rms(avg,key)+E
    contrast=unit((high-low)/(high+E))
    gate=unit((contrast-.18)*3)*unit(n/96)*(np.min(x)>=0)
    turn=(.15*np.median(mag)+.02*amp+E)+(1-gate)*amp*3
    if gate>0: x=np.arcsinh(x/turn)
    center=np.median(x)
    sea=np.zeros(len(h))
    df=0.
    for p in periods:
        if n>=2*p:
            u,shrink=season(x,p,mask,K)
            x=x-u[np.arange(-n,0)%p]
            sea+=u[(h-1)%p]
            df+=shrink
    if n>=32:
        p,g=lag_head(x-center,lags)
        if g>0:
            u,shrink=season(x,p,mask,K)
            x=x-g*u[np.arange(-n,0)%p]
            sea+=g*u[(h-1)%p]
            df+=g*shrink
    # Isolated transients have bounded influence on the recurrent input.
    dif=abs(np.diff(x))
    lim=6*np.median(dif)+E
    left,right=np.r_[x[0],x[:-1]],np.r_[x[1:],x[-2]]
    local=np.clip(x,np.minimum(left,right),np.maximum(left,right))
    x=local+np.clip(x-local,-lim,lim)
    states=encode(x,A,B,blocks)
    out=sea+attend(x,mask,states,prior,h,grid,pos,jitter,probs,df,R)
    if gate>0: out=turn*np.sinh(np.clip(out,-32,32))
    sparse=unit((np.mean(x0==0)-.09)*6)
    if sparse>0: out=(1-sparse)*out+sparse*atoms(x0,mask,periods,probs,h)
    return np.clip(out,min(0,x0.min()-radius)*(x0.min()<0),
                   max(0,x0.max()+radius)*(x0.max()>0))

def predict(y,H,m,freq):
    y=np.asarray(y,dtype=float)[-8192:]
    ix=np.flatnonzero(np.isfinite(y))
    if not len(ix): return np.zeros((9,H))
    z=y[ix]
    scale=np.max(abs(z))
    if z.min()==z.max(): return np.full((9,H),z[0])
    n=ix[-1]-ix[0]+1
    tail=len(y)-1-ix[-1]
    # Keep an isolated extreme from underflowing the rest of the history.
    runner=np.partition(abs(z),-2)[-2]
    if 0<runner<scale*1e-6:
        scale=runner
        z=np.clip(z,-8*scale,8*scale)
    x=np.interp(np.arange(n),ix-ix[0],z/scale)
    mask=np.isfinite(y[ix[0]:ix[-1]+1])
    W=build(int(m),str(freq),int(H+tail),2**(int(n)-1).bit_length())
    q=forward((x,mask),W)[:,tail:]
    with np.errstate(over='ignore',invalid='ignore'):
        return np.sort(np.nan_to_num(q*scale),axis=0)
