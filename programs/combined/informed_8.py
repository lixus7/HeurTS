import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import nnls

A=np.arange
clip=np.clip
Q=A(1,10)/10
eps=1e-12

def med(x,axis=None):
  if axis is None or x.shape[axis]>64:return np.median(x,axis)
  z=np.sort(x if axis==0 else x.T,axis=0)
  return (z[(len(z)-1)//2]+z[len(z)//2])*.5

def smooth(x,w):
  return uniform_filter1d(x,2*(w//2)+1,mode='wrap')

def periods(freq,m,n):
  f=freq.upper().split('-')[0]
  a=f.rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
  d=float(a or 1) if not a or a.isdecimal() else 1
  unit=f[len(a):]
  u={'S':86400,'T':1440,'MIN':1440,'H':24,'D':1}.get(unit,0)/d
  cal=([u/1440,u/24,u,7*u,365*u] if u else
       [{'W':52,'M':12,'MS':12,'Q':4}.get(unit,1)/d])
  ps=sorted({int(round(i)) for i in cal+[m] if 2<=round(i)<=n//2})
  p=next((i for i in [round(u),round(7*u),m]+ps if i in ps),1)
  return ps,int(p),round(u)

def fill(x,ok,p):
  n=len(x)
  t=A(n)
  ix=t[ok]
  j=ix.searchsorted(t).clip(0,len(ix)-1)
  l=ix[np.maximum(0,j-1)]
  r=ix[j]
  y=x[np.where(t-l<r-t,l,r)]
  if p>1:
    base=uniform_filter1d(y,p,mode='nearest')
    b=(x-base)[-(n//p)*p:]
    z=b.reshape(-1,p).copy()
    count=np.isfinite(z).sum(0)
    z.sort(axis=0)
    col=A(p)
    same=(z[count//2,col]+z[(count-1)//2,col])*.5
    same[count==0]=0
    y[~ok]=base[~ok]+same[(t[~ok]-n)%p]
  return y

def clean(y,p):
  k=len(y)//p
  if k<4: return
  z=y[-k*p:].reshape(k,p)
  r=z-med(z,1)[:,None]
  r-=med(r,0)
  s=1.48*smooth(med(abs(r),0),p//12+2)
  bound=4*np.maximum(s,.25*s.mean()+eps)
  bad=(abs(r)>bound).ravel()
  if bad.mean()>.1: return
  c=(r-clip(r,-bound,bound)).ravel()
  c[len(c)-np.cumprod(bad[::-1]).sum():]=0
  z-=c.reshape(k,p)

def template(x,p):
  # Rows end at the forecast origin. Column zero is tomorrow's first phase.
  k=min(len(x)//p,42)
  z=x[-k*p:].reshape(k,p)
  b=z.mean(1)
  z=z-b[:,None]-np.gradient(b)[:,None]*((A(p)+.5)/p-.5)
  if k>=4:
    c=med(z,0)
    r=abs(z-c)
    s=4.5*(med(r,0)+.3*med(r))+eps
    z=clip(z,c-s,c+s)
  w=np.exp(A(1-k,1)/12)
  w/=w.sum()
  def shrink(a):
    mu=w@a
    energy=mu@mu
    noise=(w@np.einsum('ij,ij->i',a,a)-energy)/(1/(w@w)-1)
    return mu*clip(1-2*noise/(energy+eps**2),0,1)
  if p<12: v=shrink(z)
  else:
    g=smooth(z,p//10+2)
    v=shrink(g)+shrink(z-g)
  return v-v.mean()

def waves(x,t):
  # Select the number of sinusoids before refitting on the whole window.
  n=min(len(x),1536)
  if n<96:return 0
  z=x[-n:]
  k=2*n//3
  def detrend(v):
    return v-uniform_filter1d(v,n//8)
  train=detrend(z[:k])
  test=detrend(z[k:])
  norm=max(abs(train).max(),eps)
  train/=norm
  test/=norm
  N=1<<(4*k-1).bit_length()
  f=[]
  def fit(y,it):
    nonlocal f
    u=A(len(y))*2*np.pi/k
    for j in range(it+1):
      a=np.outer(f,u)
      c,s=np.cos(a),np.sin(a)
      X=np.vstack((c,s))
      b=np.linalg.solve(X@X.T+1e-6*np.eye(len(X)),X@y)
      r=y-b@X
      if j<it:
        B,C=np.split(b,2)
        D=(-B[:,None]*s+C[:,None]*c)*(u-u.mean())
        D-=np.linalg.solve(X@X.T+1e-6*np.eye(len(X)),X@D.T).T@X
        f+=clip(np.linalg.solve(D@D.T+eps*np.eye(len(f)),D@r),-.3,.3)
    return r,b
  def calc(b,i):
    a=np.outer(f,i*(2*np.pi/k))
    return b@np.vstack((np.cos(a),np.sin(a)))
  r=train
  best=.85*(test@test)
  keep=None
  for j in range(10):
    spec=abs(np.fft.rfft(r,N))
    spec[:8*N//k]=0
    i=spec.argmax()
    if spec[i]**2<.009*k*(r@r)+eps**2:break
    f=np.append(f,i*k/N)
    r,b=fit(train,1)
    e=test-calc(b,A(k,n))
    if e@e<best:
      best=e@e
      keep=f.copy()
    if j>=2 and (keep is None or j>=len(keep)+1):break
  if keep is None:return 0
  f=keep
  _,b=fit(detrend(z)/norm,2)
  return norm*calc(b,t+n)

def analog(y,p):
  # Cost by weekday, clock phase and lag.
  d=len(y)//p
  a=y[-d*p:].reshape(d,p)
  a=a-a.mean(1,keepdims=True)
  l=np.r_[1:15,21,28]
  l=l[l<=d]
  k=min(5,d//7-1)
  i=A(d-7*k,d)
  j=i[:,None]-l
  delta=abs(a[i,None]-a[j])
  delta[j<0]=0
  cost=delta.reshape(k,7,len(l),p).sum(0)
  cnt=(j>=0).reshape(k,7,len(l)).sum(0)
  avg=cost.sum(1,keepdims=True)/cnt.sum(1)[:,None,None]
  cost=smooth((cost+2*avg)/(cnt[:,:,None]+2),p//12)
  v=a[-((l-A(7)[:,None]-1)%7+1+7*((l-1)//7))]
  w=(np.maximum(cost,0)+eps)**-4
  idx=v.argsort(1)
  v=np.take_along_axis(v,idx,1)
  w=np.take_along_axis(w,idx,1)
  b=clip(w.cumsum(1)/w.sum(1,keepdims=True),.25,.75)
  return 2*(v*np.diff(b,axis=1,prepend=.25)).sum(1).ravel()

def structural(x,w,means,h):
  # Fit variance of adjacent block contrasts, then ordinary kriging.
  n=len(x)
  widths=2.**A(int(np.log2(n/5))+1)
  c=np.r_[0,x.cumsum()]
  v=[]
  for a in widths.astype(int):
    v.append((abs(c[2*a:]-2*c[a:-a]+c[:-2*a]).mean()/a)**2)
  rate=1/np.r_[.04,widths]
  r=np.exp(-rate)
  def F(a):
    a=a[...,None]
    return np.concatenate([a+2*r/(1-r)*(a+np.expm1(-a*rate)/(1-r)),
                           (a-a**3)/6],-1)
  M=(4*F(widths)-F(2*widths))/widths[:,None]**2
  scale=np.maximum(v,.05*np.mean(v)+eps**2)
  try:
    coef=nnls(M/scale[:,None],v/scale)[0]
  except RuntimeError:
    return np.full(len(h),means[-1])
  w=w.astype(float)
  g=F(w)@coef
  C=(g[:,None]+g-F(abs(w[:,None]-w))@coef)/(2*np.outer(w,w))
  D=(-np.expm1(-w[:,None]*rate)/(w[:,None]*(1-r))*coef[:-1])@np.exp(-np.outer(rate,h))
  D-=.5*coef[-1]*(h+(w[:,None]-1)/2)
  L=C[:-1]-C[-1]
  V=L[:,:-1]-L[:,[-1]]
  b=np.linalg.solve(V+np.eye(len(V))*(1e-5*V.max()+eps**2),means[:-1]-means[-1])
  return means[-1]+b@(D[:-1]-D[-1]-L[:,[-1]])

def holt(y,p,h):
  n=len(y)
  phase=(A(n)-n)%p
  mul=y.min()>eps
  z=y[-(n//p)*p:].reshape(-1,p)
  b=z.mean(1,keepdims=True)
  if len(z)>1 and p>1:
    line=b+np.gradient(b[:,0])[:,None]*((A(p)+.5)/p-.5)
    r=z/np.maximum(line,.5*b)-1 if mul else z-line
  else:
    r=np.zeros_like(z)
  v=med(r,0)
  v-=v.mean()
  v*=max(0,1-r.var(0).sum()/((v@v+eps**2)*max(1,len(r)-1)))
  if mul:v=np.maximum(v,-.95)
  x=y/(1+v[phase]) if mul else y-v[phase]
  alpha,beta,phi=np.mgrid[.1:1:5j,0:.6:5j,.82:1:4j].reshape(3,-1,1)
  beta=beta**2
  S=np.empty((2,len(phi),n))
  a,b=S
  a[:,0],b[:,0]=x[0],0
  for i in range(1,n):
    slope=phi[:,0]*b[:,i-1]
    level=a[:,i-1]+slope
    e=x[i]-level
    a[:,i]=level+alpha[:,0]*e
    b[:,i]=slope+beta[:,0]*e
  def damp(u):
    return phi*(1-phi**u)/np.maximum(1-phi,eps)+(phi==1)*u
  err=0
  for j in np.unique(np.linspace(1,min(h[-1],max(1,n//3)),7).astype(int)):
    err+=abs(x[j:]-a[:,:-j]-damp(j)*b[:,:-j]).mean(1)
  wt=((err.min()+eps)/(err+.15*err.mean()+eps))**6
  wt/=wt.sum()
  pred=wt@a[:,-1]+(wt*b[:,-1])@damp(h)
  s=v[(h-1)%p]
  return pred*(1+s) if mul else pred+s

def empirical(x,p):
  k=min(len(x)//p,28 if p>1 else 96)
  z=x[-k*p:].reshape(k,p)
  scale=np.ones(p)
  if k>=4 and p>1:
    s=smooth(abs(z-med(z,0)).mean(0),p//12+2)
    scale=1+k/(k+4)*(s-s.mean())/(s.mean()+eps)
  if k<5:return scale,None,None,0
  def quant(a):
    if p>=16:
      a=np.vstack((np.roll(a,-1,1),a,np.roll(a,1,1)))
    return quantiles(a.T)
  return scale,quant(z),quant(z[:(k+1)//2]),k//2*p

def quantiles(a):
  z=np.sort(a,axis=-1).T
  f,i=np.modf(Q*(len(z)-1))
  i=i.astype(int)
  return z[i]+f[:,None]*(z[np.minimum(i+1,len(z)-1)]-z[i])

def level(x,raw,ok,h,p,lags,correction):
  n=len(x)
  offset=x.mean()
  x=x-offset
  raw=raw-offset
  def gap(d):
    return abs(x[d:]-x[:-d]).mean()
  l=min(h[-1],n//5)
  drift=clip((gap(2*l)/(gap(l)+eps)-1)/.414,0,1)
  drift+=.7*max(0,1-n/120)*(1-drift)
  noise=min(1,gap(1)/(np.mean([gap(min(i,n//2)) for i in (11,13,17)])+eps))**2
  b=p if p>1 else min(n,16)
  u=x[-(n//b)*b:].reshape(-1,b)
  base=np.repeat(med(u,1),b)
  base=np.r_[np.full(n-len(base),base[0]),base]
  def winsor(a,f):
    c=med(a)
    s=f*1.48*med(abs(a-c))/max(.05,1-drift)
    return clip(a,c-s,c+s)
  slow=x if drift==1 else winsor(base,1.5)+winsor(x-base,1)
  w=np.r_[3**A(int(np.ceil(np.log(n)/np.log(3)))),n]
  w=np.unique(w)
  cs=np.zeros((2,n+1))
  cs[0,1:]=x.cumsum()
  cs[1,1:]=slow.cumsum()
  offset_row=(w>b).astype(int)[:,None]*(n+1)
  def tails(cut):
    start=np.maximum(0,cut-w[:,None])
    return (cs.take(offset_row+cut)-cs.take(offset_row+start))/(cut-start)
  def recent(cut,j):
    if not len(lags):return np.zeros((0,max(np.size(cut),np.size(j))))
    a=lags[:,None]
    idx=cut-a+(j-1)%a
    return np.where(cut>=a,x[idx]-(cs[0,cut]-cs[0,cut-a])/a,0)
  def prior(j):
    a=w[:-1,None]
    decay=drift+(1-drift)*np.exp(-j/(2.5*a))
    return decay*(1-noise/a**.6)*(1-(1-drift)*a/(n+a))
  last=tails(n)[:,0]
  delta=-np.diff(last)
  shape=recent(n,h)
  phase=(h-1)%p
  scale,dist,trial,val=empirical(raw,p)
  ix=np.flatnonzero(ok)
  top=min(h[-1],max(1,n//3))
  grid=np.unique(np.geomspace(1,top,1+int(np.ceil(np.log2(top)))).round().astype(int))
  # All lead times share one batched solve.
  start=ix.searchsorted(grid+min(24,n//6))
  start=np.maximum(ix.searchsorted(grid),np.minimum(start,max(0,len(ix)-250)))
  count=len(ix)-start
  B=min(256,count.max())
  r=(A(B)+.5)/B
  pos=r*np.minimum(count,B)[:,None]+np.maximum(0,count-B)[:,None]*r*(1.6-.6*r)
  t=ix[start[:,None]+pos.astype(int)]
  cut=(t-grid[:,None]+1).ravel()
  a=tails(cut)
  X=np.vstack((a[:-1]-a[1:],recent(cut,grid.repeat(B)))).reshape(-1,len(grid),B)
  e=raw[t]-a[-1].reshape(t.shape)-np.einsum('ij,ijk->jk',prior(grid),X[:len(delta)])
  eff=np.minimum(np.minimum(count,B),n/grid)
  size=med(abs(e),1)+.1*abs(e).mean(1)+eps
  weight=size[:,None]/(abs(e)+.4*size[:,None])
  X=X.swapaxes(0,1)
  Y=X*weight[:,None]
  G=Y@X.swapaxes(1,2)
  idx=A(len(X[0]))
  G[:,idx,idx]+=(G[:,idx,idx]+.2*B*size[:,None]**2)*(12/eff[:,None])+eps**2
  coef=np.linalg.solve(G,Y@e[:,:,None])[:,:,0]
  e-=np.einsum('ij,ijk->ik',coef,X)
  s=scale[(t-n)%p]
  q=quantiles(e/s)
  q+=(q-q[4])*np.minimum(.3,1/np.sqrt(eff)+p/n*.5)
  q-=q[4]*(8/(eff+8))*(.3+.7*drift)
  blend=np.zeros(len(grid))
  if val:
    i,j=np.nonzero(t>=n-val)
    def loss(d):
      err=(abs(d)-d*(2*Q[:,None]-1)).mean(0)+abs(d[4])
      return np.bincount(i,err,minlength=len(grid))
    z=loss(e[i,j]-q[4,i]-(q[:,i]-q[4,i])*s[i,j])
    v=loss(raw[t[i,j]]-trial[:,(t[i,j]-n)%p])
    blend=clip(.4+1.6*(z-v)/(z+v+eps),0,.8)
  U=np.vstack((coef.T,q,blend))
  logh=np.log(h)
  logg=np.log(grid)
  par=np.array([np.interp(logh,logg,row) for row in U])
  far=np.maximum(1,h/grid[-1])
  coef=par[:-10]/far
  m=len(delta)
  center=last[-1]+delta@(prior(h)+coef[:m])
  if n>200:
    alt=structural(x,w,last,h)
    center+=min(1,(n-200)/200)*h/(h+n/4)*uniform_filter1d(alt-center,min(p,len(h)))
  center+=(coef[m:]*shape).sum(0)
  q=par[-10:-1]
  q+=(q-q[4])*(far**(.5*drift)-1)
  vol=abs(np.diff(x))
  width=min(n-1,max(24,2*p))
  adjust=clip(vol[-width:].mean()/(vol.mean()+eps),.5,2)
  spread=1+.5*(adjust-1)*np.exp(-h/width)
  pred=center+correction+q[4]+(q-q[4])*scale[phase]*spread
  if val:pred+=(dist[:,phase]-pred)*par[-1]
  return pred+offset

@np.errstate(all='ignore')
def predict(y,H,m,freq):
  """Return deciles (9, H), with leads measured from the last observation."""
  y=np.asarray(y,dtype=float)
  good=np.flatnonzero(np.isfinite(y))
  if not len(good):return np.zeros((9,H))
  h=A(1,H+1)+len(y)-1-good[-1]
  y=y[good[0]:good[-1]+1]
  ok=np.isfinite(y)
  z=y[ok]
  lo,hi=z.min(),z.max()
  if lo==hi:return np.full((9,H),lo)
  n=len(y)
  ps,p,day=periods(freq,m,n)
  mag=abs(z[z!=0])
  k=int(.95*(len(mag)-1)) if len(z)>=4 else len(mag)-1
  size=np.partition(mag,k)[k]
  size=max(size,np.finfo(float).smallest_subnormal)
  x=clip(y/size,-1e6,1e6)
  x[~ok]=np.nan
  transform=False
  if lo>=0 and len(z)>=64:
    low,mid,high=np.quantile(x[ok],[.05,.5,.95])
    transform=high>1.5*low
    unit=max(mid,high*.1,eps)
    if transform:x=np.arcsinh(x/unit)
  if not ok.all():x=fill(x,ok,p)
  if n<6 or len(z)<4:
    change=np.diff(x[ok])
    out=x[-1]+np.quantile(np.r_[change,-change],Q)[:,None]*np.sqrt(np.minimum(h,len(z)))
  else:
    raw=x.copy()
    clean(x,max([i for i in ps if i<=n//4]+[p if p>1 else min(n,12)]))
    t=A(-n,h[-1])
    shape=np.zeros(len(t))
    daily=np.zeros_like(shape)
    for i in ps:
      term=template(x-shape[:n],i)[t%i]
      if i in (day,7*day):daily+=term
      shape+=term
    shape+=waves(x-shape[:n],t)
    lags=np.array(sorted({i for i in [p,7*day,m] if 1<i<=n//2}),int)
    correction=0
    if p==day and p>=2 and n>=14*p and daily.any():
      alt=analog(x-shape[:n]+daily[:n],p)
      weekly=daily[:n][-7*p:].reshape(7,p)
      diff=alt-(weekly-weekly.mean(1,keepdims=True)).ravel()
      signal=weekly.var(1).mean()
      scatter=(x-shape[:n]).var()
      trust=signal/(signal+scatter/(n//p)+eps**2)
      correction=.5*trust*diff[(h-1)%(7*p)]
    out=level(x-shape[:n],raw-shape[:n],ok,h,p,lags,correction)+shape[n+h-1]
    if n<250:
      data=np.sinh(x)*unit if transform else x
      classic=holt(data,p,h)
      if transform:classic=np.arcsinh(classic/unit)
      out+=.4*min(1,(250-n)/100)*(classic-out[4])
  if transform:out=unit*np.sinh(clip(out,0,x.max()+1))
  if lo>=0:out=np.maximum(out,0)
  if hi<=0:out=np.minimum(out,0)
  return np.maximum.accumulate(np.nan_to_num(out*size,nan=float(z[-1])),axis=0)
