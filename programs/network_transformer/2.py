"""Fixed-weight axial patch transformer. Positions are relative to the right edge."""
import numpy as np
from functools import lru_cache

def soft(x):
    a = np.exp(x-x.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)

def sat(x):
    return np.clip(x,0.,1.)

def calendar(m,f):
    s = f.upper().split('-')[0]
    unit = s.lstrip('0123456789')
    step = int(s[:len(s)-len(unit)] or 1) or 1
    day = {'S':86400,'T':1440,'MIN':1440,'H':24}.get(unit)
    lags = [day,7*day,day/24] if day else {
        'D':[7,365],'B':[5,260],'W':[52],'M':[12],'MS':[12],'ME':[12],
        'Q':[4],'QS':[4],'QE':[4]}.get(unit,[])
    return sorted({m}|{int(p/step) for p in lags if p%step==0})

@lru_cache(512)
def _ramp(p):
    return (np.arange(p)-(p-1)/2)/p

@lru_cache(48)
def _pool(k):
    return np.ones(k)/k

@lru_cache(16)
def build(m, freq, H, L):
    """Construct a full set of weights. L is a patch bucket (at least 8).

    Sparse matrices use integer gather indices. FFTs are fast products
    with the fixed Fourier matrices specified by their dimensions.
    """
    L=max(8,int(L))
    # Relative masks, patch projection kernels, attention temperatures and FFNs.
    phases=[]
    position=np.arange(L+H)-L
    for p in calendar(m,freq):
        if 2 <= p <= L//2:
            k=min(48,L//p)
            phases.append((p,k,_ramp(p),position%p,_pool(k)))
    A=[1]
    while A[-1]<min(H,L//5):
        A.append(min(H,L//5,A[-1]*3))
    a=np.array(A)[:,None]
    h=np.arange(1,H+1)
    pos=np.interp(np.log(h),np.log(A),np.arange(len(A)))
    read=sat(1-abs(pos-np.arange(len(A))[:,None]))
    # Strided overlapping patches with irrational positional offsets.
    k=max(1,min(288,L//2))
    i=np.arange(k)
    lead=np.maximum(1,np.rint(a*(.5+(i*np.sqrt(2))%1))).astype(int)
    left=np.maximum(L//4,a*3//2+1)
    j=np.minimum(L-1,(left+(i+(i*.618033989)%1)*(L-left)/k).astype(int))
    o=np.maximum(2,j-lead+1)
    t=np.concatenate((o,np.full((len(A),1),L)),1)[:,:,None]
    d=np.concatenate((lead,a),1)[:,:,None]
    w=np.unique(np.rint(2.**np.arange(0,np.log2(max(2,L/2))+.6,1))).astype(int)
    u=np.minimum(w,t)
    v=np.maximum(1,np.minimum(w,t//2))
    # Two rectangular convolutions per scale. Fuse with prefix-sum matrices.
    taps=(t,t-u,t-v,t-2*v,1./u,1./v,
          np.minimum(2.,(d+(v-1)*.5)/v))
    bias=np.r_[np.zeros(len(w)), np.full(len(w),-1.)]
    bias[0]=.65
    rec=2*(j/L-1)
    temp=6+np.minimum(26,1.7*np.sqrt(L/a))
    # Piecewise-linear CDF features, then integrate the inverse with a dense FFN.
    grid=6*np.sinh(np.linspace(-2,2,193))/np.sinh(2)
    mid=(grid[:-1]+grid[1:])/2
    width=np.diff(grid)
    q=np.arange(1,10)/10
    sharp=1/min(.22,1/np.sqrt(k))
    # A sparse relative-position attention head. Compare dilated and
    # half-shifted patches at short, medium and long offsets.
    lags=np.arange(2,min(512,L//4)+1)
    span=np.maximum(1,L//(2*lags))
    d=lags*np.array([np.ones_like(span),np.minimum(2,span),
                     (span+1)//2,span])
    search=(lags,d,d-lags//2,1<<(2*L-1).bit_length(),
            .42+np.sqrt(2./L)+.45*lags/L)
    # All dilations have fixed value projections. Attention only
    # chooses which row to gather. The repeated blocks share storage.
    cycles=np.minimum(48,L//lags)
    bank=(tuple(_ramp(p) for p in range(2,int(lags[-1])+1)),
          tuple(_pool(k) for k in range(1,int(cycles.max())+1)),cycles)
    t0=np.arange(L)
    offsets=(position,np.maximum(0,t0-L//10),np.minimum(L,t0+L//10+1),
             t0,np.maximum(0,t0-32))
    # Positional key/value memory of continuous and clipped ramps.
    t=np.r_[(np.arange(L)+1-L)/L,np.log1p(h/L)]
    knots=-np.geomspace(.03,.6,15)[:,None]
    proto=np.vstack([t,np.minimum(t,knots),t-.5*np.maximum(t-knots,0),
                     t-1.5*np.maximum(t-knots,0)])
    proto-=proto[:,:L].mean(1,keepdims=True)
    proto/=np.linalg.norm(proto[:,:L],axis=1,keepdims=True)
    prior=np.log(np.repeat([12.,1.,.3,.3],[1,15,15,15]))
    return dict(phases=phases,j=j,o=o,h=h,read=read,taps=taps,bias=bias,
                bank=bank,offsets=offsets,
                trend=(proto,prior,5.),
                rec=rec,temp=temp,mid=mid,width=width,q=q,sharp=sharp,search=search,
                tiny=1.e-12,cut=3.5,power=1.6,penalty=6.,stretch=2.,
                overlap=a/L,small=4./k,tail=np.minimum(2.,np.maximum(1,h/A[-1])),
                anchor=np.linspace(-4,4,65),atom=1.e6,band=.55,
                despike=4.,slope=2.,blur=np.array([1,2,3,2,1])/9,
                vol=32/(32+a))

def clean(x,W):
    # Local ReLU envelope, with a redescending residual gate.
    l=np.r_[x[1],x[:-1]]
    r=np.r_[x[1:],x[-2]]
    spike=x-np.clip(x,np.minimum(l,r),np.maximum(l,r))
    d=abs(np.diff(x))
    norm=np.minimum(d,3*d.mean()).mean()+W['tiny']
    excess=abs(spike)/norm-W['despike']
    return x-spike*sat(excess/W['slope'])

def lag_attention(x,W):
    L=x.size
    lags,d,b,n,bias=W['search']
    c=np.r_[0.,x.cumsum()]
    position,i,j,_,_=W['offsets']
    z=x-(c[j]-c[i])/(j-i)
    z=np.clip(z,-4*abs(z).mean(),4*abs(z).mean())
    # Dot products of overlapping, shifted tokens via FFT convolution.
    ac=np.fft.irfft(abs(np.fft.rfft(z,n))**2)
    norm=np.r_[0.,(z*z).cumsum()]
    def dist(u):
        return np.maximum(0,norm[L-u]+norm[L]-norm[u]-2*ac[u])/(L-u)
    key=1-dist(d).sum(0)/(dist(b).sum(0)+W['tiny']**2)-bias
    # Top-1 attention, followed by a saturating gate against the null token.
    u=key.argmax()
    p=lags[u]
    ramps,pools,cycles=W['bank']
    k=cycles[u]
    return p,k,ramps[u],position%p,pools[k-1],sat(5*key[u])

def phase_block(x,W):
    """Patch attention across repetitions, spectral gated MLP across channels."""
    L=len(x)
    pe=np.zeros(L+len(W['h']))
    for layer in range(len(W['phases'])+1):
        if layer<len(W['phases']):
            p,k,r,idx,pool=W['phases'][layer]
            gain=1.
        else:
            p,k,r,idx,pool,gain=lag_attention(x-pe[:L],W)
        z=(x-pe[:L])[-p*k:].reshape(k,p)
        means=z.mean(1,keepdims=True)
        vel=np.diff(means,axis=0)
        vel=.5*(np.vstack((vel[:1],vel))+np.vstack((vel,vel[-1:])))
        z=z-means-vel*r
        # Orthonormal per-patch linear layer, tied sine/cosine pairs.
        v=np.fft.rfft(z,axis=1,norm='ortho')
        mean=pool@v
        power=abs(mean)**2
        noise=pool@(abs(v-mean)**2)/(k-1)
        floor=np.convolve(np.pad(noise,(2,2),mode='edge'),W['blur'],mode='valid')
        noise=.5*(noise+floor)
        gate=sat(1-W['power']*(1+2/k)*noise/(power+W['tiny']**2))
        pe+=gain*np.fft.irfft(mean*gate,n=p,norm='ortho')[idx]
    return pe

def patches(z,W):
    # Isolated large excursions: bounded residual connection to neighbor envelope.
    limit=W['cut']*abs(np.diff(z)).mean()
    left=np.r_[z[1],z[:-1]]
    right=np.r_[z[1:],z[-2]]
    v=np.clip(z,np.minimum(left,right)-limit,np.maximum(left,right)+limit)
    t,b,c,d,inv,iv,g=W['taps']
    acc=np.r_[0.,v.cumsum()]
    low=(acc[t]-acc[b])*inv
    fast=(acc[t]-acc[c])*iv
    band=fast-(acc[c]-acc[d])*iv
    return np.concatenate((low,fast+band*g),axis=2)

def thresholds(x,W):
    # A wide affine + hard sigmoid layer, using one activation buffer.
    z=W['mid']-x[...,None]
    z/=W['width']
    z+=.5
    return np.clip(z,0.,1.,out=z)

def inverse(cdf,W):
    return (sat(.5+W['sharp']*(W['q'][:,None]-cdf[:,None,:]))@W['width']
            -W['width'].sum()/2)

def support_attention(y,mask,season,loc,size,dec,W):
    # A parallel head for boundary atoms. Zero gates skip the matrix product.
    mass=sat(1-W['atom']*np.minimum(y-y.min(),y.max()-y))@mask/(mask.sum()+W['tiny'])
    gate=sat(5*(mass-.13))
    if gate==0:
        return dec
    j=W['j'][-1]
    values=y[j]
    mid=values.mean()
    scale=abs(values-mid).mean()+W['tiny']
    key=(season[j]+loc[-1,:-1]-mid)/scale
    query=(season[len(y):]+(loc[:,-1]@W['read'])-mid)/scale
    u=W['anchor']
    sd=W['band']*size[-1]/scale+.1
    # Quadratic attention: Q=(2u,-1), K=(key,key^2).
    weight=soft(-.5*((u[:,None]-key)/sd)**2+W['rec'][-1]+np.log(.01+mask[j]))
    bins=thresholds((values-mid)/scale,W)
    direct=mid+scale*inverse(weight@bins,W)
    proj=sat(1-8*abs(np.clip(query,-4,4)[:,None]-u))
    return dec+gate*(direct.T@proj.T-dec)

def forward(x,W):
    """Input is (normalized patch, observation mask), output is 9 by H."""
    y,mask=x
    eps=W['tiny']
    y0=clean(y,W)
    season=phase_block(y0,W)
    basis,prior,beta=W['trend']
    flat=y0-season[:len(y)]
    query=flat-flat.mean()
    amp=basis[:,:len(y)]@query
    energy=sat(amp**2/(query@query+eps**2))
    att=soft(prior-beta*np.log(1-energy+eps))
    season+=(att*amp*sat((energy-.6)/.34))@basis
    z=y-season[:len(y)]
    V=patches(y0-season[:len(y)],W)
    j,o=W['j'],W['o']
    target=z[j]
    logits=W['rec']+np.log(.02+mask[j]*mask[o-1])
    # CLS attention along time, values are rectified projections |target - V|.
    att=soft(logits)
    diff=abs(V[:,:-1]-target[:,:,None])
    mae=(att[:,None,:]@diff)[:,0]
    # Scale tokens: keys in log units, values carry all the time positions.
    key=np.log(mae+eps)
    mix=soft(W['bias']-W['temp']*key)
    loc=(V@mix[:,:,None])[:,:,0]
    e=target-loc[:,:-1]
    # Uniform and recent heads. Estimate overlap from adjacent error channels.
    p=soft(.5*W['rec']+np.log(.01+mask[j]*mask[o-1]))
    # Context attention. Scale of recent increments is a feature for
    # matching histories with a similar innovation level.
    change=abs(np.diff(y0-season[:len(y)]))
    cm=np.r_[0.,np.minimum(change,4*change.mean()).cumsum()]
    t,u=W['offsets'][-2:]
    scale=np.log((cm[t]-cm[u])/np.maximum(1,t-u)+.1*change.mean()+eps)
    match=soft(np.log(p)-4*(scale[o-1]-scale[-1])**2)
    p+=W['vol']*(match-p)
    mu=(e*p).sum(1,keepdims=True)
    centered=e-mu
    size=(p*abs(centered)).sum(1,keepdims=True)+eps
    r=centered/size
    rho=(r[:,1:]*r[:,:-1]).sum(1,keepdims=True)/((r*r).sum(1,keepdims=True)+eps)
    n=r.shape[1]*(1-sat(rho))/(1+sat(rho))
    memory=sat(1-(size[:1]/size)**2)
    n=n/(1+n*W['overlap']*memory)
    s=n/(n+W['penalty'])
    # Time pooling on threshold channels and a nine-output inverse-CDF layer.
    bins=thresholds(r,W)
    cdf=(p[:,None,:]@bins)[:,0,:]
    q=inverse(cdf,W)
    q=mu+size*q
    center=loc[:,-1:]+s*q[:,4:5]
    scale=np.sqrt(1+W['small']+W['stretch']/(n+1))
    width=(scale*(q-q[:,4:5])).T@W['read']
    spread=np.sqrt(1+memory[-1]*(W['tail']-1))
    dec=center.T@W['read']+width*spread+season[len(y):]
    return support_attention(y,mask,season,loc,size,dec,W)

def predict(y,H,m,freq):
    y=np.asarray(y,dtype=float)[-8192:]
    H=int(H)
    idx=np.flatnonzero(np.isfinite(y))
    if not len(idx) or not H:
        return np.zeros((9,H))
    v=y[idx]
    if v.min()==v.max():
        return np.full((9,H),v[0])
    n=int(idx[-1]-idx[0]+1)
    gap=len(y)-1-int(idx[-1])
    # Quarter-octave length buckets, minimum patch padded on the left.
    L=max(8,int(2**(np.floor(4*np.log2(n))/4)))
    with np.errstate(all='ignore'):
        unit=abs(v)
        drop=min(len(v)-1,max(1,len(v)//100))
        scale=np.partition(unit,-drop-1)[-drop-1] or unit.max()
        u=np.clip(v/scale,-8.,8.)
        pivot=0.
        if v.min()>=0 or v.max()<=0:
            pivot=max(1.e-5,np.median(abs(u[u!=0])))
            u=np.arcsinh(u/pivot)
        center=np.median(u)
        amp=abs(u-center)
        radius=np.partition(amp,-drop-1)[-drop-1] or amp.max()
        if radius==0:
            return np.full((9,H),v[-1])
        z=np.clip((u-center)/radius,-6.,6.)
        pos=np.arange(L)+idx[-1]-L+1
        x=np.interp(pos,idx,z)
        mask=np.isfinite(y[np.maximum(0,pos)]) & (pos>=idx[0])
        W=build(int(m),str(freq),H+gap,L)
        out=forward((x,mask),W)[:,gap:]
        out=np.clip(out,z.min()-np.ptp(z),z.max()+np.ptp(z))
        res=center+radius*out
        if pivot:
            res=np.clip(pivot*np.sinh(res),-16.,16.)
        res=res*scale
        if v.min()>=0: res=np.maximum(res,0.)
        if v.max()<=0: res=np.minimum(res,0.)
        return np.sort(np.nan_to_num(res,copy=False),axis=0)
