import numpy as np
from scipy.optimize import nnls

# All time indices are in samples. Phase zero is the first unobserved step.
A,ab=np.arange,np.abs
Q=A(1,10)*.1
E=1e-10

def med(x,axis=-1):
  if axis==0: x=x.T
  k=x.shape[-1]
  a=np.sort(x)
  return .5*(a[...,(k-1)//2]+a[...,k//2])

def unit(x):
  return np.minimum(1,np.maximum(0,x))

def roll(a,r):
  if not r: return a
  b=np.concatenate((a[...,-r-1:],a,a[...,:r]),-1).cumsum(-1)
  return (b[...,2*r+1:]-b[...,:-2*r-1])/(2*r+1)

def rows(x,p,k=40):
  return x[-min(k,len(x)//p)*p:].reshape(-1,p)

def periods(freq,m,n):
  f=freq.upper()
  u=f.lstrip('0123456789')
  a=int(f[:len(f)-len(u)] or 1)
  d=dict(S=86400,T=1440,MIN=1440,H=24).get(u,0)
  p,q=(d,7*d) if d else dict(D=(7,365),B=(5,260),W=(52,0),M=(12,0),Q=(4,0)).get(u[:1],(0,0))
  p,q=round(p/a),round(q/a)
  hour=d//(24*a) if d%(24*a)==0 else 0
  ps=sorted(i for i in {hour,p,q,int(m)} if 1<i<=n//2)
  return ps,p if p in ps else (ps[0] if ps else 1),d

def fill(x,p,ok):
  if ok.all(): return
  n=len(x)
  w=max(p,5)
  l=A(n)-w//2
  def sums(v):
    c=np.r_[0.,v.cumsum()]
    return c[np.minimum(n,l+w)]-c[np.maximum(0,l)]
  count=sums(ok)
  b=sums(np.where(ok,x,0))/np.maximum(1,count)
  # Carry local levels across empty windows. Estimate phase on observations.
  gap=np.flatnonzero(count==0)
  if len(gap):
    valid=np.flatnonzero(count)
    j=valid.searchsorted(gap)
    u=valid[np.maximum(0,j-1)]
    v=valid[np.minimum(len(valid)-1,j)]
    b[gap]=b[np.where(gap-u<v-gap,u,v)]
  r=np.sort(np.r_[np.full(-n%p,np.nan),x-b].reshape(-1,p),0)
  k=np.isfinite(r).sum(0)
  s=np.nan_to_num((r[(k-1)//2,A(p)]+r[k//2,A(p)])/2)
  x[~ok]=(b+s[A(-n,0)%p])[~ok]

def clean(x,p):
  a=rows(x,p,len(x))
  if len(a)<4 or p==1: return
  z=a-med(a,1)[:,None]
  z-=med(z,0)
  s=med(ab(z),0)
  b=6*(.5*s+.5*roll(s,p//12))+E
  mask=ab(z)>b
  if mask.mean()<=.1:
    mask.flat[np.flatnonzero(~mask)[-1]+1:]=False
    a-=mask*(z-z.clip(-b,b))

def pattern(x,p):
  # Slopes from adjacent cycle means preserve ramps repeated within a cycle.
  a=rows(x,p)
  k=len(a)
  b=a.mean(1)
  a=a-b[:,None]-np.gradient(b)[:,None]*((A(p)+.5)/p-.5)
  if k>=4:
    c=med(a,0)
    s=med(ab(a-c),0)
    t=4*(.5*s+.5*roll(s,p//12)+.2*s.mean())+E
    a=c+(a-c).clip(-t,t)
    a-=a.mean(1)[:,None]
  w=np.exp(A(-k,0)/16)
  w/=w.sum()
  ne=1/(w@w)
  def shrink(v):
    f=w@v
    power=f@f
    err=(w@np.einsum('ij,ij->i',v,v)-power)/(ne-1)
    g=unit((power-2*err)/(power+E))
    return g*f,g
  if p<10:
    f,g=shrink(a)
  else:
    b=roll(a,max(1,p//16))
    f,g=shrink(b)
    d,j=shrink(a-b)
    f+=d
    g=.5*(g+j)
  return f,g,ne

def harmonics(x,h):
  n=len(x)
  if n<180: return 0
  y=x[-1296:]
  N=len(y)
  r=N//16
  def detrend(z):
    c=np.r_[0,np.pad(z,r,mode='edge').cumsum()]
    return z-(c[2*r+1:]-c[:-2*r-1])/(2*r+1)
  k=2*N//3
  full=detrend(y)
  y=detrend(y[:k])
  # Start each complex exponential once, then propagate by multiplication.
  def waves(first,count):
    z=np.empty((len(freq),count),complex)
    z[:]=np.exp(1j*freq[:,None])
    z[:,0]=np.exp(1j*first*freq)
    np.cumprod(z,axis=1,out=z)
    return np.vstack((z.real,z.imag))
  def fit(k,loops):
    t=(A(k)-k//2)/k
    l=len(freq)
    def ls(w):
      return np.linalg.solve(w@w.T+1.e-8*np.eye(len(w)),w@y[:k])
    w=waves(-(k//2),k)
    for _ in range(loops):
      b=ls(w)
      mag=np.hypot(b[:l],b[l:])+E
      v=(w[:l]*b[l:,None]-w[l:]*b[:l,None])*t/mag[:,None]
      step=ls(np.vstack((w,v)))[-l:]/mag
      freq[:]+=step.clip(-3,3)/k
      w=waves(-(k//2),k)
    b=ls(w)
    return b,y[:k]-b@w
  e=y
  base=full[k:]@full[k:]
  best=.85*base
  keep=None
  freq=np.empty(0)
  size=1<<(4*k-1).bit_length()
  for it in range(10):
    s=ab(np.fft.rfft(e,size))
    s[:int(6*size/k)]=0
    i=s.argmax()
    if s[i]**2<max(8,k*.009)*(e@e+E): break
    freq=np.append(freq,2*np.pi*i/size)
    b,e=fit(k,1)
    err=full[k:]-b@waves(k-k//2,N-k)
    if err@err<best:
      best=err@err
      keep=freq.copy()
    if it==2 and keep is None and err@err>base: break
  if keep is None: return 0
  y=full
  freq=keep
  b,_=fit(N,2)
  limit=4*y.std()
  pred=(b@waves(N-n-N//2,n+h[-1])).clip(-limit,limit)
  return np.concatenate((pred[:n],pred[-len(h):]))

def similar(x,p,h):
  a=rows(x,p,28)
  a=a-a.mean(1)[:,None]
  cost=roll(np.array([ab(a[j:]-a[:-j]).mean(0) for j in range(1,8)]),p//16)
  wt=(cost+.3*cost.mean(0)+E)**-4
  j=np.r_[A(1,15),21,28]
  j=j[j<=len(a)]
  v=a[-j]
  i=np.argsort(v,0)
  v=np.take_along_axis(v,i,0)
  first=(h[0]-1)//p
  days=A(first,min(first+7,(h[-1]-1)//p+1))
  w=wt[(days[:,None]+j-1)%7]*np.exp(-j[:,None]/21)
  w=np.take_along_axis(w,i[None],1)
  w/=w.sum(1,keepdims=True)
  c=w.cumsum(1)
  z=(v*(unit(2*c-.5)-unit(2*(c-w)-.5))).sum(1).ravel()
  return z[(h-1-first*p)%(7*p)]

# Variances of block sums for exponential kernels and a random walk
def covariance(x,w,v,h):
  n=len(x)
  L=2.**A(int(np.log2(n/5))+1)
  c=np.r_[0,x.cumsum()]
  d=[]
  for l in L.astype(int):
    b=(c[2*l:]+c[:-2*l]-2*c[l:-l])/l
    d.append(b@b/len(b))
  r=np.r_[0,np.exp(-1/3.**A(len(w)))]
  def var(l):
    j=l[...,None]
    return j*(1+r)/(1-r)-2*r*(1-r**j)/(1-r)**2
  M=np.column_stack(((4*var(L)-var(2*L))/L[:,None]**2,(2*L+1/L)/3))
  s=np.array(d)+E
  a=nnls(M/s[:,None],np.ones(len(s)))[0]
  def V(l):
    return var(l)@a[:-1]-a[-1]*(l**3-l)/6
  # Polarization for two nested sums. For the walk use -|lag|/2 since
  # the forecast weights sum to one. Eliminate the last weight below.
  t=V(w)
  C=(t+t[:,None]-V(ab(w-w[:,None])))/(2*w*w[:,None])
  F=(r**h[:,None]*a[:-1])@((1-r[:,None]**w)/(1-r[:,None]))/w-a[-1]*w/4
  C+=np.eye(len(w))*(E+s[0]*.005)
  b=np.linalg.solve(C[:-1,:-1]-C[-1,:-1]-C[:-1,-1,None]+C[-1,-1],v[:-1]-v[-1])
  f=F-C[-1]
  return v[-1]+(f[:,:-1]-f[:,-1:])@b

def holt(x,p,h,ok):
  n=len(x)
  mul=x.min()>E and p>1
  f=np.zeros(p)
  if p>1:
    a=rows(x,p)
    b=a.mean(1)
    z=a-b[:,None]-np.gradient(b)[:,None]*((A(p)+.5)/p-.5)
    if mul: z/=b[:,None]
    f=med(z,0)
    f-=f.mean()
    f*=unit(1-2*np.mean((z-f)**2)/((len(a)-1)*(np.mean(f*f)+E)))
  if mul: f=f.clip(-.9,5)+1
  s=f[A(-n,0)%p]
  y=x/s if mul else x-s
  a,b,d=np.array(np.meshgrid([.15,.35,.6,.85,1],[0,.05,.2,.5,.9],[.8,.93,.98,1])).reshape(3,-1)
  L=np.empty((n,len(a)))
  B=np.zeros_like(L)
  L[0]=y[0]
  for i in range(1,n):
    z=L[i-1]+d*B[i-1]
    e=a*(y[i]-z)
    L[i]=z+e
    B[i]=d*B[i-1]+b*e
  k=min(h[-1],max(1,n//3))
  g=np.cumsum(d**A(1,k+1)[:,None],0)
  cost=np.zeros(len(a))
  for j in np.unique(np.linspace(1,k,min(12,k)).round().astype(int)):
    cost+=ab(L[:-j]+B[:-j]*g[j-1]-y[j:,None])[ok[j:]].mean(0)
  w=(cost.min()+E)/(cost+E)
  w=w**6
  w/=w.sum()
  trend=np.where(d==1,h[:,None],d*(1-d**h[:,None])/np.maximum(E,1-d))
  t=L[-1]@w+trend@(B[-1]*w)
  f=f[(h-1)%p]
  return t*f if mul else t+f

def level(x,p,H):
  n=len(x)
  def delta(l):
    l=min(l,n-1)
    return ab(x[l:]-x[:-l]).mean()+E
  l=max(1,min(H,n//5))
  r=.5*(delta(2*l)/delta(l)+delta(l)/delta(max(1,l//2)))
  drift=unit((r-1.02)/.38)
  drift+=unit(1-n/100)*(.85-drift)
  noise=unit((delta(1)/delta(min(13,n-1))-.28)/.72)
  k=max(5,p)
  b=med(x)
  a=np.pad(x,(-n%k,0),mode='edge').reshape(-1,k)
  z=med(a,1).repeat(k)[-n:]
  s=2.2*med(ab(z-b))+E
  t=1.5*med(ab(x-z))+E
  y=b+(z-b).clip(-s,s)+(x-z).clip(-t,t)
  return drift,noise,y+(x-y)*drift

def empirical(z,ok):
  def pool(a):
    if a.shape[1]<20: return a
    return np.vstack((a,np.roll(a,1,1),np.roll(a,-1,1)))
  v=pool(z).T
  if ok.all(): return deciles(v).T
  mask=pool(ok).T
  mask[~mask.any(1)]=True
  v=np.sort(np.where(mask,v,np.nan))
  i=Q[:,None]*(mask.sum(1)-1)
  l=i.astype(int)
  j=A(len(v))
  return v[j,l]+(i-l)*(v[j,np.ceil(i).astype(int)]-v[j,l])

def deciles(x):
  v=np.sort(x)
  i=(x.shape[-1]-1)*Q
  l=i.astype(int)
  return v[...,l]+(i-l)*(v[...,np.ceil(i).astype(int)]-v[...,l])

def volatility(x,t,h,p):
  # Estimate recent noise with bounded increments and shrink it toward one.
  L=max(32,p)
  if len(x)<3*L: return np.ones(len(t))
  d=ab(np.diff(x))
  d=np.minimum(d,4*d.mean())
  c=np.r_[0,0,d.cumsum()]
  j=np.maximum(0,t-L)
  r=(c[t]-c[j])/(d.mean()+E)
  return 1+(np.sqrt((r+L/2)/(t-j+L/2))-1)*L/(h+L)

def regress(x,y,target,ok,p,ps,h,sd,drift,noise,direct,infl):
  # x is the residual, y its robust version for long windows. target
  # preserves the actual values, including the outliers removed from x.
  n,H=len(x),len(h)
  idx=np.flatnonzero(ok)
  # One row per range of horizons, newest targets sampled more densely.
  top=min(h[-1],max(1,idx[-1]//3))
  hi=(3**A(1,12)-1)//2
  hi=np.append(hi[hi<top],top)
  lo=np.r_[1,hi[:-1]+1]
  start=idx.searchsorted(hi+min(12,idx[-1]//6))
  size=min(256,len(idx)-start[-1])
  k=A(size)
  u=1-(1-(k+.5)/size)**1.5
  i=idx[start[:,None]+k+((len(idx)-size-start[:,None])*u).astype(int)]
  j=lo[:,None]+((k*.618033989%1)*(hi-lo+1)[:,None]).astype(int)
  mid=j.mean(1)
  t=np.append((i-j+1).ravel(),np.full(H,n))
  a=np.append(j,h)
  w=np.append(3**A(int(np.ceil(np.log(n*.8)/np.log(3)))),n)
  c=np.r_[0,x.cumsum()]
  b=np.r_[0,y.cumsum()]
  l=np.maximum(0,t[:,None]-w)
  cut=w.searchsorted(p,'right')
  m=np.empty(l.shape)
  m[:,:cut]=c[t,None]-c[l[:,:cut]]
  m[:,cut:]=b[t,None]-b[l[:,cut:]]
  m/=t[:,None]-l
  f=m[:,:-1]-m[:,1:]
  u=w[:-1]
  pri=(drift+(1-drift)*np.exp(-a[:,None]/(2.5*u))/(1+2*u/n))*(1-noise**2/u)
  base=m[:,-1]+np.einsum('ij,ij->i',pri,f)
  # Recent change and last observed value at each target phase have
  # zero prior weight. A correction needs evidence at this horizon.
  F=[f,x[t-1]-x[np.maximum(0,t-2)]]
  for q in ps:
    r=t-1-(-a)%q
    k=np.maximum(0,t-q)
    F.append(np.where(r>=0,x[r]-(c[t]-c[k])/(t-k),0))
  f=np.column_stack(F)
  # Corrections to the prior, with one robust reweighting step.
  X=f[:-H].reshape(len(hi),size,-1)
  D=f.shape[1]
  err=target[i]-base[:-H].reshape(i.shape)
  reg=(.012+(10+5*mid[:,None])/n)*(np.einsum('ijk,ijk->ik',X,X)+.05*size*ab(err).mean(1,keepdims=True)**2)+E
  mat=np.eye(D)*reg[:,None,:]
  def solve(B):
    return np.linalg.solve(B@X+mat,B@err[:,:,None])[:,:,0].clip(-1.5,1.5)
  def residual(v):
    return err-np.einsum('ijk,ik->ij',X,v)
  T=X.transpose(0,2,1)
  e=ab(residual(solve(T)))
  coef=solve(T/(.4+e/(e.mean(1,keepdims=True)+E))[:,None])
  r=residual(coef)
  vol=volatility(x,t,a,p)
  scale=sd[(i-n)%p]*vol[:-H].reshape(i.shape)
  # The median minimizes absolute error on the original residuals.
  center=med(r,1)[:,None]
  q=deciles((r-center)/scale)
  center=center*n/(n+2*mid[:,None])
  q=center+(q-q[:,4:5])*(infl+min(.25,D/size))
  alpha=np.zeros(len(hi))
  if direct is not None:
    split,test,actual=direct
    row,col=np.nonzero(i-j+1>=split)
    def loss(e):
      s=(np.maximum(0,-e)+e*Q[:,None]).sum(0)
      return np.array([np.bincount(row,v,minlength=len(hi)) for v in (ab(e[4]),s)])
    ix=i[row,col]-split
    alt=loss(actual[ix]-test[:,ix%p])
    bias=center[row,0]
    main=loss(r[row,col]-bias-(q[row].T-bias)*scale[row,col])
    alpha=.8*unit(.5+3*((main-alt)/(main+alt+E)).mean(0))
    count=np.bincount(row,minlength=len(hi))
    alpha*=unit(count/12)
    good=count>=min(12,count.max())
    alpha=np.interp(mid,mid[good],alpha[good])
  # Interpolate in log horizon. Keep the phase corrections separate.
  pos=np.interp(np.log(h),np.log(mid),A(len(mid)))
  l=pos.astype(int)
  b=np.column_stack((coef,q,alpha))
  z=(b[l]+(pos-l)[:,None]*(b[np.ceil(pos).astype(int)]-b[l])).T
  v=z[:D]*f[-H:].T
  lev=base[-H:]+v[:len(u)].sum(0)
  if n>200:
    try:
      change=covariance(x,w,m[-1],h)-lev
      if p>1:
        cuts=A(0,H,p)
        change=np.repeat(np.add.reduceat(change,cuts)/np.minimum(p,H-cuts),p)[:H]
      lev+=unit((n-200)/200)*h/(h+n/4)*change
    except (RuntimeError,np.linalg.LinAlgError):
      pass
  lev+=v[len(u):].sum(0)
  q=z[D:-1]
  spread=np.sqrt(1+drift*np.maximum(0,h/mid[-1]-1))
  q=q[4]+(q-q[4])*spread*sd[(h-1)%p]*vol[-H:]
  if size<10:
    # Too few targets to estimate both tails, pool signed increments.
    d=np.diff(target[idx])
    sym=deciles(np.r_[d,-d])[:,None]
    q+=((q[4]+sym*spread)-q)*(1-size/10)
  return lev+q,z[-1]

def model(x,h,m,freq,ok):
  n=len(x)
  ps,p,d=periods(freq,m,n)
  fill(x,p,ok)
  short=holt(x,p,h,ok) if n<250 else None
  # Resolve small variation accurately even on a very large constant level.
  scale=min(1.,np.ptp(x)) or 1.
  shift=x.min() if scale<1 else 0.
  x=(x-shift)/scale
  raw=x.copy()
  clean(x,p)
  index=np.r_[A(-n,0),h-1]
  season=np.zeros(len(index))
  long=season.copy()
  infl=1.
  trust=0.
  for q in ps:
    f,g,ne=pattern(x-season[:n],q)
    if q in (p,7*p): trust=max(trust,g)
    y=f[index%q]
    infl+=.85*g/ne
    season+=y
    if q>p: long+=y
  wave=harmonics(x-season[:n],h)
  shape=season+wave
  u=x-shape[:n]
  a=rows(u,p,28)
  k=len(a)
  sd=np.ones(p)
  if k>=4 and p>1:
    a=a-med(a,1)[:,None]
    s=roll(ab(a-med(a,0)).mean(0),p//24)
    sd+=(s-s.mean())/(s.mean()+E)*k/(k+4)
  direct=None
  if k>=5:
    z=rows(raw-long[:n],p,28)
    mask=rows(ok,p,28)
    j=k//2
    split=n-j*p
    direct=(split,empirical(z[:-j],mask[:-j]),z[-j:].ravel())
  drift,noise,y=level(u,p,h[-1])
  out,w=regress(u,y,raw-shape[:n],ok,p,ps,h,sd,drift,noise,direct,infl)
  out+=shape[n:]
  if d and p>1 and 7*p in ps and k>=14 and trust>0:
    same=similar(x,p,h)
    out+=.45*min(1,2*trust)*(same-season[n:])
  if direct is not None:
    alt=empirical(z,mask)[:,(h-1)%p]+long[n:]
    out+=(alt-out)*w
  out=out*scale+shift
  if short is not None:
    out+=.4*unit((250-n)/100)*(short-out[4])
  return out

def predict(y,H,m,freq):
  """Return nine ordered predictive deciles, one column per future step."""
  with np.errstate(all='ignore'):
    ok=np.isfinite(y)
    z=y[ok]
    if len(z)<2 or z.min()==z.max():
      return np.full((9,H),z[0] if len(z) else 0.)
    start=ok.argmax()
    gap=ok[::-1].argmax()
    y=y[start:len(y)-gap]
    ok=ok[start:len(ok)-gap]
    scale=np.sort(ab(z))[int(.99*(len(z)-1))] or ab(z).max()
    x=np.where(ok,(y/scale).clip(-1000,1000),np.nan)
    positive=z.min()>=0
    trans=0
    if positive and len(z)>=72:
      b,c,d=np.quantile(x[ok],[.1,.5,.95])
      if d>1.5*b:
        trans=max(c,d*.1,E)
        x=np.arcsinh(x/trans)
    h=A(1,H+1)+gap
    out=model(x,h,m,freq,ok)
    if trans:
      # Allow a doubling plus linear growth, guard against exponential
      # extrapolation of an uncertain trend after inverse transformation.
      upper=np.arcsinh(np.sinh(x[ok].max())*(2+h/len(x)))
      out=np.sinh(out.clip(0,upper))*trans
    if positive: out=np.maximum(0,out)
    out=np.nan_to_num(out*scale)
    if positive and z.min()==0 and (np.rint(z)==z).all():
      out=np.rint(out)
    return np.maximum.accumulate(out,0)
