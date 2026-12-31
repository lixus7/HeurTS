"""A fixed, gated multirate state space network for marginal deciles."""
import numpy as np
from scipy.signal import lfilter
from scipy.ndimage import uniform_filter1d, median_filter
from functools import lru_cache

def sat(x):
    return np.clip(x,0.,1.)

def mix(a,b,g):
    return a+(b-a)*g

@lru_cache(128)
def build(m,freq,H,L):
    """L is a power-of-two upper bound. Diagonal and shift maps stored sparsely."""
    f=freq.upper().split('-')[0]
    u=f.lstrip('0123456789')
    d=max(1,int(f[:len(f)-len(u)] or 1))
    sec={'S':1,'T':60,'MIN':60,'H':3600}.get(u)
    periods=([86400/sec,604800/sec,3600/sec] if sec else
             {'D':[7,365],'W':[52],'B':[5,260],'M':[12],'MS':[12],
              'ME':[12],'Q':[4],'QS':[4],'QE':[4]}.get(u,[]))
    ps=sorted({int(p) for p in [m]+[v/d for v in periods] if 2<=p<=L//2 and int(p)==p})
    # leaky integrators and their input/decay diagonals
    delay=np.r_[0,3**np.arange(8)]
    delay=delay[delay<L]
    b=1./(1+delay)
    bank=np.stack((1-b,b))
    # triangular lead embedding, deterministic staggered delay-line taps
    a=3**np.arange(8)
    a=a[a<=L]
    i=np.arange(min(512,L))
    taps=np.stack(((i+.5*(1+(2*(i*.618033989%1)-1)))/len(i),
                   .5+i*.414213562%1))
    spans=3**np.arange(1,8)
    return dict(
        periods=ps, lags=np.arange(2,L//5+1), span=spans[spans<=L//2],
        lead=a, h=np.arange(1,H+1), taps=taps, bank=bank,
        spike=np.array([4.,8.,.15,.5,12]),
        norm=np.array([.5,.5,1.]),
        linear=np.array([1.6,4.,12.]),
        season=np.array([48,32,1.65,2.5,.1]),
        clock=np.array([301,.30,1.5,.25,.12]),
        att=np.array([2.,11.,4.,.45,1.5,.2,2.]),
        cal=np.array([6.,.35,.25]),
        q=np.arange(1,10)*.1,
        atom=np.array([17.,24.,.12,.08,.18]),
        amplitude=np.array([3.,.5,2.,.25]),
    )

def recurrence(x,W):
    # normalized exponential state; integrate a parallel constant for warmup
    a,b=W['bank']
    n=x.size
    t=np.arange(1,n+1)
    s=np.array([lfilter([v],[1,-u],x) for u,v in zip(a,b)])
    return np.vstack((s/(1-a[:,None]**t),x.cumsum()/t))

def periodic(x,p,mask,W):
    # Bidirectional DC rejection; sparse phase shift plus accumulator.
    cap,w,lam,detail,floor=W['season']
    n=x.size
    k=min(int(cap),n//p)
    r=k*p
    j=np.arange(n-r,n)
    trend=uniform_filter1d(x,p,mode='nearest')
    if not p%2:
        trend[:-1]=(trend[:-1]+trend[1:])*.5
    a=(x[j]-trend[j]).reshape(k,p)
    v=mask[j].reshape(k,p)*(1-floor)+floor
    def shrink(z,l):
        mu=(v*z).sum(0)/v.sum(0)
        mu-=mu.mean()
        noise=((z-mu)**2*v).sum()/v.sum()/(k-1)
        return mu*sat(1-l*noise/(mu@mu/p+1e-24))
    width=2*int(p/w)+1
    low=uniform_filter1d(a,width,axis=1,mode='wrap')
    return shrink(low,lam)+shrink(a-low,detail)

def resonator(x,W):
    # Hard lag attention. Keys at harmonics require coherent phase
    # over several recurrences. Half-lag anti-keys reject slow drift.
    n=len(x)
    lags=W['lags']
    p=lags[lags<=n//5]
    if not p.size: return 0
    radius,threshold,penalty,anti,cost=W['clock']
    z=x-uniform_filter1d(x,min(int(radius),n//5))
    k=1<<(2*n-1).bit_length()
    energy=abs(np.fft.rfft(z,k))**2
    ac=np.fft.irfft(energy)[:n]
    ac/=ac[0]+1e-24
    sim=(ac[p]+ac[2*p]+ac[3*p])/3
    key=sim-anti*np.maximum(0,ac[p//2])-cost*p/n
    best=key.argmax()
    return int(p[best]) if key[best]>threshold+penalty/np.sqrt(n) else 0

def phase(x,mask,h,W):
    n=len(x)
    future=np.zeros(len(h))
    for p in W['periods']:
        if n>=2*p:
            profile=periodic(x,p,mask,W)
            future+=profile[(h-1)%p]
            x=x-np.resize(profile[::-1],n)[::-1]
    p=resonator(x,W)
    if p:
        profile=periodic(x,p,mask,W)
        future+=profile[(h-1)%p]
        x=x-np.resize(profile[::-1],n)[::-1]
    return x,future

def readout(z,mask,h,W):
    # Matched delays compare today's content with earlier hidden states.
    n=z.size
    beta,sharp,soft,prior,decay,missing,skip=W['att']
    bias,pad,growth=W['cal']
    level=recurrence(z,W)
    valid=np.flatnonzero(mask)
    cap=max(1,n//4)
    anchors=W['lead']
    anchors=anchors[anchors<min(h[-1],cap)]
    anchors=np.append(anchors,min(h[-1],cap))
    a=anchors[:,None]
    u,v=W['taps']
    # Sample observed queries; stagger the lag within each receptive field
    start=np.minimum(valid.searchsorted(a+max(1,n//8)),valid.size-2)
    j=valid[(start+(valid.size-start)*u).astype(int)]
    t=np.maximum(0,j-np.maximum(1,np.rint(a*v).astype(int)))
    steps=j-t
    err=z[j]-level[:,t]
    # Two adjacent box states, in difference coordinates.
    span=W['span']
    span=span[span<=n//3,None,None]
    pre=np.r_[0,z.cumsum()]
    def ramp(end,lead):
        w=np.minimum(span,np.maximum(1,end//2))
        cur=(pre[end]-pre[end-w])/w
        slope=(cur-(pre[end-w]-pre[np.maximum(0,end-2*w)])/w)/w
        return cur+slope*((w-1)/2+lead/np.sqrt(1+(lead/(decay*w))**2))
    delta=z[j]-ramp(t+1,steps)
    e=np.concatenate((err,delta))
    # Attention logits from normalized pooled absolute distance.
    recent=np.exp(beta*(j/n-1))*np.where(mask[t],1.,missing)
    recent/=recent.sum(1,keepdims=True)
    mae=(np.abs(e)*recent).sum(2)+1e-12
    k=np.minimum(sharp,soft+np.sqrt(n/a.T))
    prob=(mae.min(0)/mae)**k
    prob[len(level):]*=prior
    prob[0]*=skip
    prob/=prob.sum(0)
    # Horizon-conditioned linear readout.
    residual=(prob[:,:,None]*e).sum(0)
    out=prob[:len(level)].T@level[:,-1]
    out=out[:,None]+prob[len(level):].T@ramp(n,h)[:,0]
    # Rank pooling of signed innovations
    r=locate(residual,W['q'])
    center=r[4]
    eff=np.minimum(valid.size,n/a[:,0])
    out+= (center*eff/(eff+bias))[:,None]
    spread=(r-center)*np.sqrt(1+pad**2*10/eff)
    coord=np.interp(np.sqrt(h),np.sqrt(anchors),np.arange(len(anchors)))
    blend=np.maximum(0,1-abs(coord-np.arange(len(anchors))[:,None]))
    loc=(blend*out).sum(0)
    scale=np.maximum(1,h/cap)**growth
    return loc+(spread@blend)*scale

def atoms(y,mask,h,W):
    # Two channels of phase memory drive attention on observation ranks.
    z=y[mask]
    pulse=(y>0).astype(float)
    a,f=phase(pulse,mask,h,W)
    b,g=phase(np.sqrt(y),mask,h,W)
    s=np.mean(np.sqrt(z))+1e-12
    signal=(pulse-a)+(np.sqrt(y)-b)/s
    key=signal[mask]
    query=f+g/s
    knots,prior,bw=W['atom'][:3]
    grid=np.linspace(key.min(),key.max()+1e-10,int(knots))
    d=np.sort(abs(key[:,None]-grid),axis=0)
    width=d[min(len(d)-1,int(prior))]+bw
    attention=np.exp(-((key[:,None]-grid)/width)**2)
    order=z.argsort()
    c=attention[order].cumsum(0)
    # Inverse of pooled CDF, as a hard rank attention
    ids=(c[:,None,:]<W['q'][None,:,None]*c[-1]).sum(0)
    return np.array([np.interp(query,grid,row) for row in z[order[ids]]])

def locate(x,q):
    a=np.sort(x,axis=-1)
    t=np.clip((a.shape[-1]+1/3)*q-2/3,0,a.shape[-1]-1)
    i=t.astype(int)
    return mix(a[...,i],a[...,np.minimum(i+1,a.shape[-1]-1)],t-i).T

def intensity(y,mask,h,W,pred):
    # Positive amplitude divided by exposure. The same two accumulator
    # states run on both sides of each block contrast.
    n=len(y)
    prior,lo,hi,base=W['amplitude']
    event=(y>0)&mask
    s=np.r_[0.,np.cumsum(y*mask)]
    c=np.r_[0.,np.cumsum(event)]
    mean=s[-1]/(c[-1]+1.e-12)
    period=max([p for p in W['periods'] if 3*p<=n]+[1])
    block=max(1,n//period//3)*period
    bt=np.maximum(0,n-np.arange(4)*block)
    v=-(np.diff(s[bt]))
    d=-(np.diff(c[bt]))
    m=(v+mean*prior)/(d+prior)
    rate=(m[0]-m[2])/2
    noise=abs(m[0]+m[2]-2*m[1])+np.std(y[event])/np.sqrt(d.min()+1)
    gate=rate**2/(rate**2+noise**2+1e-24)
    step=.5+h/(block+h)
    ratio=(m[0]+rate*step*gate)/(mean+1e-12)
    return pred*mix(1.,np.clip(ratio,lo,hi),base+(1-base)*gate)

def impulses(z,mid,clip,W):
    # Phase coincidence of suprathreshold innovations opens the input gate.
    j=z-mid
    hi=j-np.clip(j,-clip,clip)
    n=len(z)
    gate=np.zeros(n)
    for p in W['periods']:
        k=min(int(W['spike'][4]),n//p)
        if k>=2:
            r=hi[-k*p:].reshape(k,p)
            count=np.sign(r).sum(0)
            conf=sat((abs(count)-1)/max(1,k/2-1))
            gate[-k*p:]=np.maximum(gate[-k*p:],np.tile(conf,k))
    return z-hi*(1-gate)

def forward(x,W):
    y,mask,gap=x
    h=W['h']+gap
    x=y[mask]
    eps=1e-12
    knee,lim,margin,cap,_=W['spike']
    softness,reach,limit=W['norm']
    # Soft log coordinates on non-negative channels.
    pos=x.min()>=0
    pivot=max(np.median(abs(x[x!=0]))*softness,eps)
    pivot=mix(1.,pivot,float(pos))
    # In a persistent travel direction the linear channel keeps distances.
    w=max(1,len(y)//4)
    path=(y[-w:].mean()-y[:w].mean())
    total=abs(y-y.mean()).mean()+eps
    diff=abs(np.diff(y)).mean()+eps
    edge,smooth,boost=W['linear']
    flow=sat(abs(path)/total-edge)*sat(total/(smooth*diff))
    pivot*=1+boost*flow**2
    z=np.arcsinh(y/pivot) if pos else y
    # local impulsive noise gate
    mid=median_filter(z,3,mode='nearest')
    noise=np.median(abs(np.diff(z)))+eps
    clip=knee*noise+margin*np.std(z)
    clean=impulses(z,mid,clip,W)
    clean[-1]=mix(z[-1],mid[-2],sat(abs(z[-1]-mid[-2])/(lim*noise+cap*np.ptp(mid[:-1])+eps)-1))
    z,f=phase(clean,mask,h,W)
    pred=readout(z,mask,h,W)+f
    s=np.ptp(clean)
    pred=np.clip(pred,clean.min()-reach*s,clean.max()+reach*s)
    if pos:
        pred=pivot*np.sinh(np.clip(pred,0,clean.max()+limit))
    start,width=W['atom'][3:]
    mass=sat((np.mean(x==0)-start)/width)*pos
    if mass>0:
        pred=mix(pred,atoms(y,mask,h,W),mass)
        pred=intensity(y,mask,h,W,pred)
    return pred

def predict(y,H,m,freq):
    y=np.asarray(y,dtype=float)[-8192:]
    H=int(H)
    ind=np.flatnonzero(np.isfinite(y))
    if not ind.size or H<=0:
        return np.zeros((9,max(H,0)))
    v=y[ind]
    if v.min()==v.max():
        return np.full((9,H),v[0])
    with np.errstate(all='ignore'):
        sign=-1. if v.max()<=0 else 1.
        rank=max(1,len(v)//200)
        unit=abs(v)
        scale=np.partition(unit,-1-rank)[-1-rank] or unit.max()
        val=np.clip(v*sign/scale,-8.,8.)
        gap=len(y)-1-int(ind[-1])
        ind=ind-ind[0]
        n=int(ind[-1])+1
        grid=np.arange(n)
        z=np.interp(grid,ind,val)
        mask=np.zeros(n,bool)
        mask[ind]=True
        W=build(int(m),str(freq),H,1<<(n-1).bit_length())
        q=forward((z,mask,gap),W)
        return np.sort(np.nan_to_num(q*scale*sign),axis=0)
