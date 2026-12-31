"""Fixed-weight patch transformer, with one group of queries per lead scale."""
from functools import lru_cache
import numpy as np


def _calendar(m, freq, n):
    periods = {'10S':(360,6), '5T':(288,2016), '15T':(96,672),
               'H':(24,168), 'D':(7,365), 'W':(52,13), 'M':(12,),
               'Q':(4,), 'B':(5,260)}
    return [p for p in dict.fromkeys((m,)+periods.get(freq,()))
            if 1<p<=n*.45][:3]


@lru_cache(32)
def build(m, freq, H, L):
    """Return compressed linear maps. Integer arrays are gather indices.
    Identity, first-difference and box-sum operators use their implicit
    sparse representations. No input values enter this cache.
    """
    n=L
    end=max(1,min(H,n//4))
    b=1+int(np.ceil(np.log(end)/np.log(3)))
    center=np.geomspace(1,end,b)
    s=min(112,max(2,n//2))
    j=np.arange(s)
    a=(j+.5)/s
    h=np.arange(1,H+1)
    lead=np.maximum(1,np.rint(center[:,None]*(.55+(j*.41421356237)% .9))).astype(int)
    lead[0]=1
    start=np.minimum(n-1,n//4+lead)
    dest=np.minimum(n-1,(start+(n-start)*(j+(j*.61803398875)%1)/s).astype(int))
    o=np.r_[(dest-lead+1).ravel(),np.full(H,n)]
    d=np.r_[lead.ravel(),h]
    # Distances for the masked positional heads.
    horizons=np.sqrt(h)
    basis=np.eye(b)
    mix=np.stack([np.interp(horizons,np.sqrt(center),v) for v in basis],axis=1)
    blocks=n/center
    rec=np.minimum(6.,blocks/3)
    pool=np.exp(rec[:,None]*(a-1))
    # Coarse patches at the scale of a sixteenth of history.
    lag16=max(1,n//16)
    t16=np.maximum(1,n-np.arange(16)*lag16)
    w16=np.minimum(t16,lag16)
    slow=(t16,w16)
    temp=6+np.minimum(10,np.sqrt(blocks))
    q=np.column_stack([.25*temp,.75*temp,np.ones(b)])
    # Sparse patch embeddings. Each prefix difference is a box convolution.
    spans=[1,4,16,64,256,n]
    spans=sorted(set(min(n,v) for v in spans))
    l=np.minimum(o,np.array(spans)[:,None])
    trend=sorted(set(max(1,min(n//2,v)) for v in (3,12,48,n//3,n//10)))
    u=np.minimum(np.maximum(1,o//2),np.array(trend)[:,None])
    gain=(.5*(u-1)+d/(1+(d/u/3)**2)**.5)/u
    mass=[2.5]+[1.]*(len(spans)-1)+[.45]*len(trend)
    seasons=[]
    for p in _calendar(m,freq,n):
        pos=o+(d-1)%p
        cycles=o//p
        k=cycles.clip(1,32)
        valid=cycles>=1
        radius=p//24
        short=max(1,p//8)
        seasons.append((p,pos,k,valid,radius,short))
        mass.extend([.4,1.,1.,1.,.6,.6,.5,.4,.3]+[1.,.7,.6]*(radius>0))
    # Relative-lag self-attention: offsets, bias and null token.
    lag=np.arange(1,1+min(512,n//4))
    bias=.39-.5*lag/n
    for p,*_ in seasons:
        bias[lag==p]-=2
    if len(lag)>1:
        bias[0]=-1
        mass.extend([.6,.9,.9,.7])
    bank=(lag,bias,d)
    # Attention masks for decile queries, plus readout interpolation.
    # [rank, rank^2, log validity] keys. Drop the query-only constant
    # from squared distance before softmax.
    sharp=(s/(.52+.008*s))**2
    levels=np.column_stack((sharp*np.arange(1,10)/10,
                            np.full(9,-.5*sharp),np.ones(9)))
    correct=blocks/(blocks+12)
    widen=np.sqrt(1+1.4/blocks)
    read=np.eye(9)[None]*widen[:,None,None]
    read[:,:,4]+=(correct-widen)[:,None]
    # Gates and fixed projections, grouped by block.
    t=np.arange(n)
    adjacent=tuple((np.where(t>=r,t-r,np.minimum(n-1,t+r+1)),
                    np.where(t+r<n,t+r,np.maximum(0,t-r-1))) for r in (1,2))
    encoder=np.array([7.,1.3,.12,-.8,2.,32.])
    pool_gate=np.array([.03,.2])
    support=np.array([1.e7,.12,.2,.25,.45,.7,.3])
    residual=np.array([1.5,.6,1.25,2.,.55,.45,.85,.46,.02])
    layers=(adjacent,encoder,pool_gate,support,residual,
            .68/np.sqrt(blocks),j*1.e-14)
    return (n,b,s,dest,o,l,u,gain,seasons,bank,pool,slow,q,np.log(mass),
            mix,levels,read,np.minimum(2.,np.maximum(1.,h/end)**.25),layers)


def _softmax(logits):
    a=np.exp(logits-logits.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def _embed(x,W,zero,positive):
    n,b,s,dest,o,l,u,gain,seasons=W[:9]
    _,_,pad,lo_gain,hi_gain,scale=W[-1][1]
    c=np.r_[0.,x.cumsum()]
    hi=c[o]
    level=(hi-c[o-l])/l
    mid=c[o-u]
    slope=(hi-2*mid+c[np.maximum(0,o-2*u)])/u
    emb=[level,(hi-mid)/u+gain*slope]
    # Causal convolution with stride p, evaluated by a prefix recurrence.
    def phase(v):
        t=np.zeros(((n-1)//p+2,p))
        t.ravel()[p:p+n]=v
        np.cumsum(t,axis=0,out=t)
        return t.ravel()
    def project(v):
        return (v[pos]-v[pos-p*k])/k
    def box(r):
        t=np.arange(n)
        return (c[t+1]-c[np.maximum(0,t+1-r)])/np.minimum(t+1,r)
    # Relative magnitude path shared by all calendar patches.
    mag=np.maximum(x-zero,0.)
    anchor=pad*mag.mean()+1.e-10
    logx=np.log(mag+anchor)
    prefix=np.r_[0.,logx.cumsum()]
    for p,pos,k,valid,radius,short in seasons:
        z=phase(x)
        slow=project(z)
        last=x[pos-p]
        avg=(hi-c[o-p])/p
        base=(hi-c[o-p*k])/(p*k)
        shifted=slow+avg-base
        v=phase(box(short))
        now=o+p-1
        inc=(hi-c[o-short])/short-(v[now]-v[now-p*k])/k
        features=[last,slow,shifted,slow+inc,slow+level[0]-(z[now]-z[now-p*k])/k]
        ratio=(avg-base)/np.maximum(base-zero,1.e-10)
        factor=positive*np.clip(ratio,lo_gain,hi_gain)
        features.extend([shifted+factor*(slow-base),slow+inc+factor*(slow-base)])
        phase_log=phase(logx)
        shape=project(phase_log)-(prefix[o]-prefix[o-p*k])/(p*k)
        level_log=(prefix[o]-prefix[o-p])/p
        count=np.maximum(1,k//2)
        span=p*count
        move=(prefix[o]-2*prefix[o-span]+prefix[np.maximum(0,o-2*span)])/span
        speed=move/np.maximum(count,1)
        drift=speed*(1+(W[9][2]-1)//p/(1+W[9][2]/(2*span)))
        center=level_log+shape
        logits=np.array([center,center+np.where(k>1,drift,0).clip(-1,1)])
        rel=np.exp(logits.clip(-32,5))-anchor+zero
        features.extend(shifted+positive*(rel-shifted))
        if radius:
            t=np.arange(n)
            lo=np.maximum(t-radius,0)
            ri=np.minimum(t+1+radius,n)
            w=phase((c[ri]-c[lo])/(ri-lo))
            smooth=project(w)
            features.extend([smooth+avg-base,smooth+inc,smooth+avg-base+factor*(smooth-base)])
        emb.append(np.where(valid,features,level[0]))
    # All shifted dot products via convolution. Only materialize the
    # value projection of the largest non-null logit (sparse attention).
    lag,bias,d=W[9]
    gate=0.
    if len(lag)>1:
        f=np.fft.rfft(x-x.mean(),n*2)
        ac=np.fft.irfft(f*f.conj(),n*2)
        t=np.r_[0.,np.cumsum((x-x.mean())**2)]
        dist=(t[-1]-t[lag]+t[n-lag]-2*ac[lag]).clip(0)/(n-lag)
        logits=bias-dist/(dist.cumsum()/lag+1.e-14)
        index=logits.argmax()
        gate=np.logaddexp(0.,-scale*logits[index])
        p=lag[index]
        pos=o+(d-1)%p
        k=(o//p).clip(1,32)
        z=phase(x)
        slow=project(z)
        avg=(hi-c[o-p])/p
        base=(hi-c[o-p*k])/(p*k)
        r=max(1,p//10)
        v=phase(box(r))
        now=o+p-1
        inc=(hi-c[o-r])/r-(v[now]-v[now-p*k])/k
        emb.append(np.array([slow,slow+avg-base,slow+inc,slow+level[0]-(z[now]-z[now-p*k])/k]))
    return np.concatenate(emb),gate


def forward(x,W):
    """Encode patches, then apply temporal, channel and decile attention."""
    n,b,s,dest,o,_,_,_,seasons,_,pool,slow,q,prior,mix,levels,read,growth,layers=W
    adjacent,encoder,pool_gate,support,residual,diffusion,tie=layers
    y,mask,zero,positive=x
    # Two dilated local residual paths and a saturating gate.
    delta=abs(y[1:]-y[:-1])
    sigma=np.minimum(delta,delta.mean()).mean()+1.e-10
    def bump(pair):
        a,c=y[pair[0]],y[pair[1]]
        return y-np.clip(y,np.minimum(a,c),np.maximum(a,c))
    u,v=map(bump,adjacent)
    spike=np.where(abs(u)>abs(v),u,v)
    coherence=np.zeros_like(y)
    for p,*_ in seasons:
        coherence[p:]=np.maximum(coherence[p:],abs(spike[:-p]))
        coherence[:-p]=np.maximum(coherence[:-p],abs(spike[p:]))
    limit=encoder[0]*sigma+encoder[1]*coherence+delta.mean()
    clean=y-spike*np.clip(abs(spike)/limit-1,0,1)
    z,gate=_embed(clean,W,zero,positive)
    prior=prior.copy()
    prior[-4:]-=gate
    # Within each lead band the S historical patches carry C channels.
    # Two positional heads pool their absolute innovations with validity
    # masks. Multiplicative weights are exp(logits) before normalization.
    mem=z[:,:b*s].reshape(len(z),b,s).transpose(1,0,2)
    target=y[dest]
    err=abs(mem-clean[dest][:,None,:])
    valid=(pool_gate[0]+mask[dest])*(pool_gate[1]+mask[o[:b*s].reshape(b,s)-1])
    weights=np.stack([valid,valid*pool],axis=2)
    keys=-np.log(1.e-10+err@(weights/weights.sum(1,keepdims=True)))
    keys=np.concatenate([keys,np.broadcast_to(prior[None,:,None],(b,len(z),1))],axis=2)
    # Transpose the patch grid. Lead queries now attend across C tokens.
    # Their values include both historical and future patch projections.
    a=_softmax((keys@q[:,:,None])[:,:,0])
    pred=((mix@a)*z[:,b*s:].T).sum(1)
    fit=(a[:,None,:]@mem)[:,0]
    e=target-fit
    # An atom at the lower endpoint breaks translation equivariance.
    steep,lower,span,offset,ramp,allband,oneband=support
    fraction=positive*np.mean(np.maximum(0.,1.-abs(y-zero)*steep))
    sparse=np.clip((fraction-lower)/span,0.,1.)
    ratio=abs(e).mean(1)/(abs(target-zero).mean(1)+1.e-10)
    atom=sparse*np.clip((ratio-offset)/ramp,0.,1.)
    e=e+atom[:,None]*(fit-zero)
    pred=pred+(mix@atom)*(zero-pred)
    # Decile layer: pairwise threshold FFN and nine rank queries.
    prob=valid/valid.sum(1,keepdims=True)
    r=e+tie
    delta=r[:,:,None]-r[:,None,:]
    np.sign(delta,out=delta)
    rank=.5+.5*(delta@prob[:,:,None])[:,:,0]
    rk=np.stack([rank,rank*rank,np.log(valid)],axis=1)
    r=_softmax(levels@rk)@e[:,:,None]
    direct=r.mean(0)[:,0]
    v=(read@r)[:,:,0]
    v+=atom[:,None]*(allband*direct+oneband*r[:,:,0]-v)
    # Diffusion: distance-dependent scale gate from paired attention values.
    size=abs(e).mean(1)
    diffusive=np.clip(1.-size[0]/(size+1.e-10),0.,1.)
    strength=(diffusion*diffusive+residual[-1])*(1.-sparse)
    v+=strength[:,None]*(v-v[:,4:5])
    adj=mix@v
    # Low-resolution residual connection to the output projection.
    rise,bias,cap,fall,l1,l5,shift,shrink,_=residual
    t16,w16=slow
    c=np.r_[0.,clean.cumsum()]
    patch=(c[t16]-c[t16-w16])/w16
    velocity=patch[:-1]-patch[1:]
    mean=velocity[2:].mean()
    noise=abs(velocity[2:]-mean).mean()+sigma
    coherence=np.clip(rise*abs(mean)/noise-bias,0.,1.)
    decay=np.clip(cap-fall*abs(velocity[:2].mean())/(abs(mean)+1.e-10),0.,1.)
    short=l1*clean[-1]+l5*clean[-5:].mean()
    pred+=shift*coherence*decay*(short-pred-adj[:,4])
    width=growth*(1-shrink*coherence*decay)
    return (pred[:,None]+adj+(width[:,None]-1)*(adj-adj[:,4:5])).T


def predict(y,H,m,freq):
    """Nine nondecreasing deciles for one univariate history."""
    y=np.asarray(y,dtype=float)[-8192:]
    ix=np.flatnonzero(np.isfinite(y))
    if not ix.size:
        return np.zeros((9,H))
    a=y[ix]
    if a.min()==a.max():
        return np.full((9,H),a[0])
    with np.errstate(all='ignore'):
        n=ix[-1]-ix[0]+1
        step=1<<max(0,int(n).bit_length()-4)
        L=int(n//step*step)
        gap=int(len(y)-1-ix[-1])
        start=ix[-1]+1-L
        t=np.arange(start,ix[-1]+1)
        magnitude=abs(a)
        peak=magnitude.max()
        # An isolated extreme must not erase all significant digits of
        # the other samples in the subsequent prefix sums.
        if len(a)>3:
            k=int(.975*(len(a)-1))
            reference=np.partition(magnitude,k)[k]
            if reference>0 and peak>1.e6*reference:
                peak=reference
        unit=np.clip(a/peak,-6,6)
        mid=np.median(unit)
        dev=abs(unit-mid)
        scale=np.quantile(dev,.975) or dev.max()
        if not scale:
            return np.full((9,H),a[-1])
        z=np.clip((unit-mid)/scale,-6,6)
        x=np.interp(t,ix,z),np.isfinite(y[t]),float(np.clip(-mid/scale,-6,6)),float(unit.min()>=0)
        W=build(int(m),str(freq).upper(),int(H+gap),L)
        out=forward(x,W)[:,gap:]*scale+mid
        out=out.clip(0 if unit.min()>=0 else -3,0 if unit.max()<=0 else 3)
        return np.sort(np.nan_to_num(out*peak),axis=0)
