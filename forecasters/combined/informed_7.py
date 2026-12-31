import numpy as np

Q=np.arange(1,10)*.1
E=1e-10
clip=np.clip
med=np.median

def avg(x,w):
  c=np.cumsum(x)
  c[w:]-=c[:-w]
  c[:w]/=np.arange(1,w+1)
  c[w:]/=w
  return c

def blur(x,r):
  if not r: return x
  c=np.cumsum(np.concatenate((x[...,:1]*0,x[...,-r:],x,x[...,:r]),axis=-1),axis=-1)
  return (c[...,2*r+1:]-c[...,:-2*r-1])/(2*r+1)

def periods(m,f,n):
  f=f.upper()
  u=f.lstrip('0123456789')
  k=max(1,int(f[:len(f)-len(u)] or 1))
  day={'S':86400,'T':1440,'MIN':1440,'H':24}.get(u,0)//k
  a=[m]
  if day>1: a.extend([day,7*day])
  elif u=='D': a.extend([7,365])
  elif u.startswith('W'): a.append(52)
  elif u in ('M','MS','ME'): a.append(12)
  elif u.startswith('Q'): a.append(4)
  return sorted(set(p for p in a if 1<p<=n//2)),day

def fill(x,p):
  ok=np.isfinite(x)
  n=len(x)
  z=np.where(ok,x,0)
  r=max(2,p//2)
  i=np.arange(n)
  a,b=np.maximum(i-r,0),np.minimum(i+r+1,n)
  def sums(v):
    c=np.r_[0,v.cumsum()]
    return c[b]-c[a]
  count=sums(ok)
  level=sums(z)/np.maximum(1,count)
  level[count==0]=med(x[ok])
  j=(i-n)%p
  v=np.pad(x-level,((-n)%p,0),constant_values=np.nan).reshape(-1,p)
  v[0,~np.isfinite(v).any(0)]=0
  phase=np.nanmedian(v,0)
  return np.where(ok,x,level+phase[j])

def seasonal(x,p):
  b=min(len(x)//p,36)
  y=x[-b*p:].reshape(b,p)
  r=p//16
  center=med(y,1)[:,None]
  z=y-center
  a=med(z,0)
  e=z-a
  d=abs(e).mean(0)
  s=blur(d,r)
  vol=(b*s/(d.mean()+E)+4)/(b+4) if b>=4 else np.ones(p)
  if b>=4:
    bound=4*(.5*s+blur(med(abs(e),0),r)+.12*d.mean()+E)
    out=abs(e)>bound
    if out.mean()<.1:
      out.flat[np.flatnonzero(~out)[-1]+1:]=False
      y[out]-=(e-clip(e,-bound,bound))[out]
    y=center+a+clip(y-center-a,-.65*bound,.65*bound)
  l=y.mean(1)
  z=y-l[:,None]-np.gradient(l)[:,None]*((np.arange(p)+.5)/p-.5)
  w=np.exp(np.arange(1-b,1)/12)
  w/=w.sum()
  k=w@w
  def shrink(v):
    t=w@v
    err=k/(1-k)*(w@(v*v).mean(1)-np.mean(t*t))
    return t*clip(1-2*err/(np.mean(t*t)+E**2),0,1)
  low=blur(z,r)
  return shrink(low)+shrink(z-low),clip(vol,.25,3)

def waves(x,h):
  n=min(1536,len(x))
  if n<96: return 0,0
  r=n//24
  def detrend(z):
    c=np.r_[0,np.pad(z,r,'reflect').cumsum()]
    return z-(c[2*r+1:]-c[:-2*r-1])/(2*r+1)
  m=n*2//3
  y=np.concatenate((detrend(x[-n:m-n]),detrend(x[m-n:])))
  fftlen=1<<(4*n-1).bit_length()
  t=np.arange(n)/n
  def basis(t,f):
    # Constant phase increments, including for the held-out block.
    a=np.empty((len(f),len(t)),complex)
    a[:]=np.exp(1j*f[:,None]/n)
    a[:,0]=np.exp(1j*f*t[0])
    a.cumprod(axis=1,out=a)
    return np.concatenate((a.real,a.imag))
  def fit(y,f,steps=1):
    t0=t[:len(y)]
    for _ in range(steps):
      v=basis(t0,f)
      a=np.linalg.solve(v@v.T+1e-6*np.eye(len(v)),v@y)
      u,b=np.split(v,2)
      q,d=np.split(a,2)
      g=(d[:,None]*u-q[:,None]*b)*(t0-t0[-1]/2)
      f=f+clip(g@(y-a@v)/((g*g).sum(1)+E),-2,2)
    v=basis(t0,f)
    a=np.linalg.solve(v@v.T+1e-6*np.eye(len(v)),v@y)
    return f,a,y-a@v
  target=y[m:]
  best=target@target
  cap=.85*best
  fs=None
  f=np.empty(0)
  e=y[:m]
  # Bound the quadratic cost of joint refits.
  for _ in range(8):
    spec=abs(np.fft.rfft(e,fftlen))
    spec[:9*fftlen//n]=0
    i=spec.argmax()
    if spec[i]**2<max(7,.012*m)*(e@e)+E: break
    f,a,e=fit(y[:m],np.append(f,2*np.pi*n*i/fftlen))
    err=target-a@basis(t[m:],f)
    if err@err<best:
      best=err@err
      fs=f
    if len(f)>=3 and best>=cap: break
    if fs is not None and len(f)-len(fs)>=2: break
  if best>=cap: return 0,0
  y=detrend(x[-n:])
  f,a,e=fit(y,fs,2)
  return np.r_[np.zeros(len(x)-n),y-e],a@basis(1+(h-1)/n,f)

# Variance of partial sums for AR components and intrinsic random walk.
def distant(x,w,tail,h):
  n=len(x)
  l=2**np.arange(int(np.log2(n/5))+1)
  c=np.r_[0,x.cumsum()]
  v=np.array([np.mean(((c[2*i:]-2*c[i:-i]+c[:-2*i])/i)**2) for i in l])
  a=1/np.r_[.03,l[::2]]
  r=np.exp(-a)
  def S(t):
    u=np.asarray(t,dtype=float)[...,None]
    return np.concatenate((u*(1+r)/(1-r)+2*r*np.expm1(-u*a)/(1-r)**2,(u-u**3)/6),-1)
  A=(4*S(l)-S(2*l))/l[:,None]**2
  scale=v+.02*v.mean()+E**2
  B=A/scale[:,None]
  norm=np.linalg.norm(B,axis=0)+E**2
  B/=norm
  # projected least squares
  M=B.T@B
  g=B.T@(v/scale)
  z=g*0
  rate=1/M.sum(1).max()
  for _ in range(40):
    z=np.maximum(z+rate*(g-M@z),0)
  def C(t): return S(t)@(z/norm)
  u=C(w)
  cov=(u+u[:,None]-C(abs(w[:,None]-w)))/(2*np.outer(w,w))
  mat=np.diff(np.diff(cov,axis=0),axis=1)
  coef=np.linalg.solve(mat+np.eye(len(w)-1)*(.01*v[0]+E**2),np.diff(tail))
  # Covariance of target and tail differences.
  t=np.geomspace(h[0],h[-1],32)[:,None]
  def D(t):
    return ((1+r)/(1-r)-2*np.exp(-t[...,None]*a)/(1-r))@(z[:-1]/norm[:-1]) - t*(t-1)/2*z[-1]/norm[-1]
  cross=(D(t+w)-D(t))/(2*w)
  return tail[-1]+np.interp(h,t[:,0],(np.diff(cross,axis=1)-np.diff(cov[-1]))@coef)

# Clock-time analogues with costs learned across weeks.
def similar(x,p):
  b=min(8,len(x)//(7*p))
  z=x[-7*b*p:].reshape(b,7,p)
  z=z-z.mean(-1,keepdims=True)
  rows=z.reshape(-1,p)
  k=np.r_[1:15,21,28]
  j=np.arange(7)[:,None]-k
  ok=(j<0)&(j>=-len(rows))
  j%=len(rows)
  u=z.mean(0)
  d=blur(abs(z-u).mean(0),p//16)
  cost=blur(abs(u[:,None]-u[j%7]),p//16)+d[:,None]+d[j%7]
  cost=(b*cost+3*cost.mean(1,keepdims=True))/(b+3)
  w=ok[...,None]/(cost+cost.mean()*.1+E)**4
  v=rows[j]
  ix=v.argsort(1)
  v=np.take_along_axis(v,ix,1)
  w=np.take_along_axis(w,ix,1)
  cum=clip((w/w.sum(1,keepdims=True)).cumsum(1),.25,.75)
  return 2*(v*np.diff(cum,axis=1,prepend=.25)).sum(1).ravel()

def holt(x,h,p):
  n=len(x)
  season=0
  mult=False
  if p>1:
    y=x[-(n//p)*p:].reshape(-1,p)
    mult=x.min()>0 and x.min()>.03*x.mean()
    l=y.mean(1,keepdims=True)
    # Remove the slope across cycles before estimating seasonal ratios.
    z=y-l-np.gradient(l[:,0])[:,None]*((np.arange(p)+.5)/p-.5)
    if mult: z/=l
    q=med(z,0)
    q-=q.mean()
    f=1-np.mean((z-q)**2)/(len(z)*np.mean(q*q)+E**2)
    s=q*clip(f,0,1)
    season=s[(h-1)%p]
    v=s[np.arange(-n,0)%p]
    x=x/np.maximum(1+v,.1) if mult else x-v
  a,b,d=np.array(np.meshgrid([.08,.25,.5,.8,1],[0,.03,.12,.35,.8],[.75,.9,.97,1])).reshape(3,-1)
  L=np.empty((n,len(a)))
  T=np.zeros_like(L)
  L[0]=x[0]
  for i in range(1,n):
    t=T[i-1]*d
    err=x[i]-L[i-1]-t
    L[i]=L[i-1]+t+a*err
    T[i]=t+a*b*err
  g=np.cumsum(d**np.arange(1,h[-1]+1)[:,None],axis=0)
  loss=0
  for j in np.unique(np.linspace(1,min(h[-1],n//3+1),10).astype(int)):
    loss+=abs(x[j:,None]-L[:-j]-T[:-j]*g[j-1]).mean(0)
  w=((loss.min()+E)/(loss+E))**6
  pred=(L[-1]+T[-1]*g[h-1])@(w/w.sum())
  return pred*(1+season) if mult else pred+season

def robust(x,p,drift):
  n=len(x)
  k=max(p,3)
  b=med(x[-(n//k)*k:].reshape(-1,k),axis=1)
  base=np.repeat(b,k)
  base=np.r_[np.full(n-len(base),b[0]),base]
  def trim(y,f):
    m=med(y)
    d=abs(y-m)
    r=(1.48*med(d)+.08*d.mean())*f
    return clip(y,m-r,m+r)
  z=trim(base,1.5)+trim(x-base,1)
  return z+drift*(x-z)

def deciles(z):
  v=np.sort(z.T,axis=-1).T
  t=Q*(len(v)-1)
  i=t.astype(int)
  return v[i]+(v[np.minimum(i+1,len(v)-1)]-v[i])*(t-i)[:,None]

def loss(e):
  return abs(e[4]).mean()+4*np.maximum(e*Q[:,None],e*(Q[:,None]-1)).mean()

def empirical(x,p,h):
  b=min(28,len(x)//p)
  y=x[-b*p:].reshape(b,p)
  def quant(z):
    if p>=12:
      z=np.concatenate((np.roll(z,1,1),z,np.roll(z,-1,1)))
    return deciles(z)
  u=quant(y[:b//2])
  err=y[b//2:]-u[:,None,:]
  return quant(y)[:,(h-1)%p],loss(err.reshape(9,-1)),(b-b//2)*p

def levels(x,h,p,ps,ok,vol,emp,strength):
  n=len(x)
  def gap(i): return np.mean(abs(x[i:]-x[:-i]))+E
  l=max(1,min(n//6,h[-1]))
  drift=clip(((gap(2*l)/gap(l)+gap(4*l)/gap(2*l))/2-1)/.414,0,1)
  drift+=max(0,1-n/120)*(.68-drift)*.8
  noise=clip((gap(1)/gap(min(13,n//3))-.25)/.75,0,1)
  z=robust(x,p,drift)
  w=np.r_[3**np.arange(int(np.ceil(np.log(n)/np.log(3)))),n]
  W=w[:-1]
  L=np.array([avg(x if i<=p or i<=3 else z,i) for i in w])
  X=L[:-1]-L[1:]
  # Near and far horizons share a persistence prior.
  def prior(d):
    keep=np.exp(-np.asarray(d)[...,None]/(2.5*W))/(1+3*W/n)
    return (drift+(1-drift)*keep)*(1-noise/(W**.55))
  lag=[i for i in ps if i*3<=n][:2]
  offset=[avg(x,i) for i in lag]
  def features(o,d):
    v=[X[:,o]]
    for i,a in zip(lag,offset):
      ix=o-i+1+(d-1)%i
      v.append(np.where(ix>=0,x[ix]-a[o],0)[None])
    return np.concatenate(v) if lag else v[0]
  # Local scale known at each origin.
  dx=abs(np.diff(x,prepend=x[0]))
  rec=avg(dx,min(n,max(24,p)))
  rec=clip(((rec+.3*dx.mean()+E)/(1.3*dx.mean()+E))**.5,.5,2)
  last=min(h[-1],n//4)
  edges=[1]
  while edges[-1]<=last:
    edges.append(min(last+1,int(edges[-1]*2.4)))
  lo=np.array(edges[:-1])
  hi=np.array(edges[1:])-1
  anchor=(lo+hi)/2
  # Stratified target dates, denser near the end, always observed.
  obs=np.flatnonzero(ok)[1:]
  first=obs.searchsorted(hi+min(n//6,max(3,p//2)))
  first=np.minimum(first,np.maximum(obs.searchsorted(lo),len(obs)-250))
  count=len(obs)-first
  N=min(384,max(count))
  u=(np.arange(N)+.5)/N
  ix=first[:,None]+np.minimum(count[:,None],N)*u+np.maximum(count[:,None]-N,0)*(1-(1-u)**1.6)
  dates=obs[ix.astype(int)]
  # A prime stride spreads horizons over different phases.
  d=np.minimum(dates,lo[:,None]+np.arange(N)*137%(hi-lo+1)[:,None])
  o=dates-d
  f=features(o,d).transpose(1,2,0).copy()
  res=x[dates]-L[-1,o]-(prior(d)*f[:,:,:len(W)]).sum(2)
  spread=abs(res).mean(1)+E
  a=np.minimum(1,3*spread[:,None]/(abs(res)+E))
  ft=f.transpose(0,2,1)
  gram=ft@(f*a[...,None])
  # Overlapping forecast errors carry less independent information.
  lam=9*(1+(anchor-1)*(.15+.85*drift))/np.minimum(count,N)
  diag=np.arange(f.shape[-1])
  gram[:,diag,diag]+=lam[:,None]*(gram[:,diag,diag]+.15*N*spread[:,None]**2)+E**2
  beta=np.linalg.solve(gram,ft@((a*res)[...,None]))
  beta=clip(beta,-.8,.8)
  res-=(f@beta)[:,:,0]
  memory=max(p,24)
  scale=vol[(dates-n)%p]*(1+(rec[o]-1)*memory/(memory+d))
  q=deciles((res/scale).T)
  inflate=1+min(.25,strength*p/n+.5/np.sqrt(N))
  q=(q-q[4])*inflate+q[4]*np.minimum(.95,count/(count+8*anchor))
  weights=np.zeros_like(anchor)
  if emp is not None:
    j=max(12,int(np.sum(dates[0]>=n-emp[2])))
    err=res[None,:,-j:]-q[:,:,None]*scale[None,:,-j:]
    cost=abs(err[4]).mean(1)+4*np.maximum(err*Q[:,None,None],err*(Q[:,None,None]-1)).mean((0,2))
    weights=clip(.4+2*(cost-emp[1])/(cost+emp[1]+E),0,.8)
  def interp(a):
    return np.array([np.interp(h,anchor,t) for t in a])
  fade=np.minimum(1,last/h)
  beta=interp(beta[:,:,0].T)*fade
  base=L[-1,-1]+prior(h)@X[:,-1]+beta[:len(W)].T@X[:,-1]
  if n>200:
    far=distant(x,w,L[:,-1],h)
    base+=(far-base)*h/(h+n/4)*min(1,(n-200)/200)
  if lag:
    base+=(beta[len(W):]*features(np.full_like(h,n-1),h)[len(W):]).sum(0)
  q=interp(q)
  size=vol[(h-1)%p]*(1+(rec[-1]-1)*memory/(memory+h))
  q=q[4]*fade+(q-q[4])*np.minimum(3,fade**(-drift/2))
  return base+size*q,np.interp(h,anchor,weights)

def forecast(y,h,m,f,center):
  n=len(y)
  ps,day=periods(m,f,n)
  p=ps[0] if ps else 1
  ok=np.isfinite(y)
  raw=fill(y,p) if not ok.all() else y.copy()
  if n<6:
    return np.quantile(raw,Q)[:,None]*.4+.6*raw[-1]+np.zeros_like(h)
  x=raw.copy()
  past=np.arange(-n,0)
  future=h-1
  shape=np.zeros(len(h))
  vol=np.ones(p)
  primary=0
  week=0
  strength=0
  for i in ps:
    t,v=seasonal(x,i)
    shape+=t[future%i]
    x-=t[past%i]
    if i==7*p and p==day:
      vweek=t.reshape(7,p)
      week=(vweek-vweek.mean(1,keepdims=True)).ravel()[future%i]
    if i==p:
      vol=v
      primary=t[past%i]
      strength=t.std()/(t.std()+x.std()+E)
  hist,extra=waves(x,h)
  x-=hist
  shape+=extra
  emp=None
  if n>=5*p and p>1:
    e,c,b=empirical(x+primary,p,h)
    emp=e+shape-primary[-p:][future%p],c,b
  if p==day and n>=14*p and strength>0:
    v=similar(raw,p)
    shape+=.5*min(1,2*strength)*(v[future%(7*p)]-primary[-p:][future%p]-week)
  q,weight=levels(x,h,p,ps,ok,vol,emp,strength)
  q+=shape
  if emp is not None: q+=weight*(emp[0]-q)
  if n<250:
    alt=holt(raw+center,h,p)-center
    q+=.4*min(1,(250-n)/100)*(alt-q[4])
  return q

# For intermittent observations, estimate the atom at zero separately.
def sparse(q,y,h,p):
  ok=np.isfinite(y)
  t=np.flatnonzero(ok)[-max(256,28*p):]
  zero=y[t]==0
  rate=zero.mean()
  if rate<.4 or len(t)<2: return q
  phase=(t-len(y))%p
  prob=(np.bincount(phase,zero,minlength=p)+8*rate)/(np.bincount(phase,minlength=p)+8)
  mass=prob[(h-1)%p]
  # Decay short runs towards the phase probability.
  corr=clip(1-np.mean(zero[1:]!=zero[:-1])/(2*rate*(1-rate)+E),0,.98)
  mass=mass+(float(zero[-1])-mass)*corr**h
  weight=clip((rate-.4)/.3,0,1)
  return q*(1-weight*clip((mass-Q[:,None]+.05)*10,0,1))

def predict(y,H,m,freq):
  """Nine marginal deciles, rows ordered from 0.1 through 0.9."""
  y=np.asarray(y,float)
  obs=np.flatnonzero(np.isfinite(y))
  if len(obs)==0: return np.zeros((9,H))
  a=y[obs]
  if a.min()==a.max(): return np.full((9,H),a[0])
  h=len(y)-obs[-1]+np.arange(H)
  y=y[obs[0]:obs[-1]+1].copy()
  y[~np.isfinite(y)]=np.nan
  with np.errstate(all='ignore'):
    lo,hi=np.quantile(abs(a),[.1,.95])
    scale=hi if hi>0 else np.max(abs(a))
    z=clip(y/scale,-1e4,1e4)
    trans=a.min()>=0 and len(a)>=96 and hi>1.5*lo
    if trans:
      k=max(.05,med(z[z>0]))
      z=np.arcsinh(z/k)
    center=np.nanmedian(z)
    unit=np.nanmax(abs(z-center))
    if not unit: return np.full((9,H),a[-1])
    q=forecast((z-center)/unit,h,int(m),freq,center/unit)
    q=clip(q,-4,4)*unit+center
    if trans: q=k*np.sinh(q)
    low,high=np.nanmin(y/scale),np.nanmax(y/scale)
    span=high-low
    q=clip(q,0 if low>=0 else low-2*span,high+2*span)
    if low==0 and len(a)>=24 and (a==0).mean()>.4:
      ps,_=periods(m,freq,len(y))
      q=sparse(q,y,h,ps[0] if ps else 1)
    return np.sort(np.nan_to_num(q*scale,nan=a[-1]),axis=0)
