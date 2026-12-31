import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
from scipy.optimize import nnls
R=np.arange
M=np.median
Q=np.arange(1,10)[:,None]/10
C=np.clip
def avg(x):
 return x.mean(-1,keepdims=True)
def mad(x):
 return M(abs(x-M(x)))
def fold(x,p,k):
 return x[-p*min(k,len(x)//p):].reshape(-1,p)
def ring(x,p):
 return smooth(x,p,mode='wrap')
def loss(x):
 return (abs(x)+(2*Q[...,None]-1)*x).mean((0,2))
def quant(x):
 return np.sort(x,0)[(Q[:,0]*len(x)).astype(int)]
@np.errstate(all='ignore')
def predict(y,H,m,freq):
 I=np.where(np.isfinite(y))[0]
 if not I.size or np.min(y[I])==np.max(y[I]):return np.full((9,H),y[I[0]] if I.size else 0.)
 s=I[0]
 I=I-s
 n=len(y)-s
 t=R(n)
 h=R(1,H+1)
 v=y[s:][I]
 a=np.sort(abs(v[v!=0]))
 a=a[int(.9*(len(a)-1))]
 v=C(v/a,-100,100)
 l,b,u=np.quantile(v,[.05,.5,.95])
 log=v.min()>=0 and u>1.5*l and len(v)>80
 if log:
  unit=max(.001,M(v[v>0]))
  v=np.arcsinh(v/unit)
  b=np.arcsinh(b/unit)
 freq=(freq or "A").upper().split("-")[0].replace("MIN","T")
 if freq[-2:] in ('MS','ME','QS','QE','YS','AS'):freq=freq[:-1]
 d=round(dict(S=86400,T=1440,H=24,D=7,B=5,W=52,M=12,Q=4).get(freq[-1],1)/int("".join(filter(str.isdigit,freq)) or 1))
 P=sorted(i for i in {d,int(m),d*7 if freq[-1] in 'STH' else 365 if d==7 else 1} if 1<i<=n//2)
 p=P[0] if P else 1
 x=np.zeros(n)
 x[I]=v
 if len(I)<n:
  w=np.zeros(n)
  w[I]=1
  j=max(5,p)
  r=smooth(w,j)
  z=np.divide(smooth(x,j),r,out=np.full(n,b),where=r>1e-8)
  A=fold(np.where(w,x-z,np.inf),p,n)
  a0=np.isfinite(A).sum(0)//2
  u=np.sort(A,0)[a0,R(p)]
  x=z+np.where(np.isfinite(u),u,0)[(t-n)%p]
  x[I]=v
 # Keep untrimmed targets for calibration.
 y=x.copy()
 f=np.zeros(H)
 e=1e-12
 widen=gain=0
 for j in P:
  A=fold(x,j,48)
  k=len(A)
  B=A-M(A,1)[:,None]
  B-=M(B,0)
  U=A.copy()
  if k>=4:
   r=ring(M(abs(B),0),1+2*(j//40))
   r=5*r+M(r)+e
   E=B-C(B,-r,r)
   if (E!=0).mean()<.1:
    A-=E*np.maximum.accumulate((E==0).ravel()[::-1])[::-1].reshape(A.shape)
    U-=B-C(B,-.7*r,.7*r)
  U-=avg(U)+np.gradient(U.mean(1))[:,None]*((R(j)+.5)/j-.5)
  if j==p:days=U[-28:]
  w=np.exp(R(k)/16)
  w/=w.sum()
  G=ring(U,1+2*(j//12))
  for D in G,U-G:
   g=w@D
   c=max(0,1-2*(w@((D-g)**2).mean(1))*(w@w)/(1-w@w)/(g@g/j+e*e))
   shape=c*g[(t-n)%j]
   x-=shape
   y-=shape
   f+=c*g[(h-1)%j]
   widen+=c*(w@w)
   gain=max(gain,c)
 # Trim phase-matched residuals by cumulative weight.
 if p==d and 7*p in P and n>=14*p and gain:
  cost=np.array([abs(days[i:]-days[:-i]).mean(0) for i in range(1,8)])
  cost=ring(cost,1+2*(p//24))
  k=len(days)
  j=(h-1)%p
  l=R(k,0,-1)[:,None]+(h-1)//p%7
  W=((l<=14)|(l==21)|(l==28))/(cost[(l-1)%7,j]+.3*cost.mean(0)[j]+e)**4
  A=fold(x,p,k)
  A=(A-avg(A))[:,j]
  i=A.argsort(0)
  W=np.take_along_axis(W,i,0)
  W=C(W.cumsum(0)/W.sum(0)-.25,0,.5)
  f+=gain*(np.diff(W,axis=0,prepend=0)*np.take_along_axis(A,i,0)).sum(0)
 # Validate off-grid frequencies before fitting all recent points.
 if n>=150:
  z=x[-1536:]
  i=len(z)*2//3
  z=np.r_[z[:i]-smooth(z[:i],97),z[i:]-smooth(z[i:],97)]
  T=R(len(z)+H)*2*np.pi/4096
  r=z[:i]
  best=.85*(z[i:]@z[i:])
  promising=False
  F=[]
  good=[]
  def fit(F,i):
   B=(T[:,None]*F).astype('f')
   D=np.hstack((np.cos(B),np.sin(B))).astype(float)
   A=D[:i]
   g=np.linalg.solve(A.T@A+np.eye(D.shape[1])*1e-6,A.T@z[:i])
   return D@g,g,A
  for _ in range(8):
   a0=abs(np.fft.rfft(r,4096))
   j=a0[32:].argmax()+32
   if a0[j]**2<max(8,i*.012)*(r@r)+e*e:break
   F=np.r_[F,j]
   y0,g,D=fit(F,i)
   k=len(F)
   D=(D[:,:k]*g[k:]-D[:,k:]*g[:k])*(T[:i,None]-T[i//2])
   F+=C(D.T@(z[:i]-y0[:i])/((D*D).sum(0)+e),-2,2)
   y0,g,D=fit(F,i)
   r=z[:i]-y0[:i]
   E=z[i:]-y0[i:len(z)]
   promising|=E@E<best/.85
   if k>=2 and not promising:break
   if E@E<best:
    best=E@E
    good=F.copy()
  if len(good):
   y0,g,D=fit(good,len(z))
   f+=y0[-H:]
   x[-len(z):]-=y0[:-H]
   y[-len(z):]-=y0[:-H]
 def dist(j):
  return abs(x[j:]-x[:-j]).mean()
 j=max(1,min(n//5,H))
 drift=C((dist(2*j)/(dist(j)+e)-1)*2.5,0,1) if n>5 else 1
 drift=max(drift,1-n/120)
 noise=min(1,dist(1)/(dist(min(13,n-1))+e))**2
 j=min(n,max(5,p))
 z=M(fold(x,j,n),1)
 r=2.2*mad(z)+e
 z=z[np.maximum(0,len(z)+(t-n)//j)]
 q=1.5*mad(x-z)+e
 z=M(z)+C(z-M(z),-r,r)+C(x-z,-q,q)
 z+=drift*(x-z)
 W=np.r_[3**R(int(np.log(n-.5)/np.log(3))+1),n]
 J=t+1
 def means(x,w):
  cs=np.r_[0,x.cumsum()]
  L=np.minimum(w[:,None],J)
  return (cs[1:]-cs[J-L])/L
 L=np.vstack((means(x,W[W<j]),means(z,W[W>=j])))
 X=L[:-1]-L[1:]
 w=W[:-1,None]
 prior=(drift+(1-drift)*np.exp(-.4*h/w)/(1+2*w/n))*(1-noise/np.sqrt(w))
 if n>200:
  # Partial-sum kernels. Second differences cancel the unknown level.
  b=np.exp(-3.**R(1,-len(w),-1))
  def G(u):
   u=abs(u)[...,None]*1.
   return np.concatenate((u*(1+b)/(1-b)-2*b*(1-b**u)/(1-b)**2,-u**3/3),-1)
  j=2**R(int(np.log2(n/5))+1)
  cs=np.r_[0,x.cumsum()]
  D=np.array([((cs[2*i:]+cs[:-2*i]-2*cs[i:-i])**2).mean() for i in j])+e*e
  A=(4*G(j)-G(2*j))/D[:,None]
  d=A.max(0)
  try:a1=nnls(A/d,np.ones(len(j)))[0]/d
  except RuntimeError:a1=d*0
  u=W[:,None]
  A=((G(u)+G(W)-G(u-W))@a1/u/W)
  B=u*a1[-1]-2*((1-b**u)/(1-b)*a1[:-1])@(b[:,None]**h)/u
  V=np.diff(A,axis=0)
  g=np.linalg.solve(np.diff(V)+e*np.eye(len(w)),np.diff(B,axis=0)+V[:, -1:])
  prior+=min(1,(n-200)/200)*h/(h+n/4)*(g-prior)
 hist=fold(y,p,32)
 k=len(hist)
 scale=np.ones(p)
 if k>=4:
  D=abs(hist-M(hist,0)).mean(0)
  scale=(k*ring(D,1+2*(p//30))/(D.mean()+e)+4)/(k+4)
 def empirical(A):
  if p>12:A=np.vstack([np.roll(A,l,1) for l in (-1,0,1)])
  return quant(A)
 if k>=5:
  direct=empirical(hist)[:,(h-1)%p]
  val=empirical(hist[:k//2])
 cs=np.r_[0,x.cumsum()]
 def design(i,l):
  cols=[(x[np.maximum(0,i-(j-l)%j)]-(cs[i+1]-cs[np.maximum(0,i+1-j)])/np.minimum(j,i+1))*(i+1>=j) for j in P[:2]]
  return np.concatenate([X[:,i]]+[a[None] for a in cols])
 U=design(np.full(H,n-1),h)
 prior=np.vstack([prior,np.zeros((len(U)-len(X),H))])
 g=np.unique(np.geomspace(1,min(H,max(1,n//3)),int(np.log2(H))+2).round().astype(int))
 i=I[I>=max(g[-1],n//6)]
 if not len(i):i=I[-1:]
 if len(i)>384:i=i[(R(384)+(len(i)-384)*(1-np.linspace(1,0,384)**2)).astype(int)]
 l=g[:,None]
 o=np.maximum(0,i-l)
 # Batched robust regression around the scale-dependent prior.
 A=design(o,l).transpose(1,0,2)
 r=x[i]-L[-1,o]-(prior.T[g-1,:,None]*A).sum(1)
 B=A/(1+abs(r)[:,None]/(2*M(abs(r),1)[:,None,None]+e))
 V=B@A.transpose(0,2,1)
 j=R(len(U))
 # Overlapping forecast windows limit the effective sample size.
 inv=np.maximum(1/len(i),l/len(I))
 V[:,j,j]+=(V[:,j,j]+(r*r).sum(1)[:,None])*4*inv+e*e
 b0=np.linalg.solve(V,B@r[...,None])
 r=y[i]-x[i]+r-(b0.transpose(0,2,1)@A)[:,0]
 j=(i-n)%p
 E=quant((r/scale[j]).T)
 E-=E[4]*6*inv.T/(1+6*inv.T)
 alpha=g*0
 if k>=5:
  keep=i>=n-p*(k-k//2)
  if keep.any():
   err=loss((y[i[keep]]-val[:,j[keep]])[:,None])
   ref=loss(r[:,keep]-E[...,None]*scale[j[keep]])
   alpha=C(.4+1.5*(ref-err)/(ref+e),0,.8)
 T=np.vstack((b0[:,:,0].T,E,alpha))
 a1=np.log(h)
 a0=np.log(g)
 D=np.array([np.interp(a1,a0,a) for a in T])
 level=L[-1,-1]+((prior+D[:-10])*U).sum(0)
 j=max(p,24)
 vol=C(abs(np.diff(x[-j:])).mean()/(dist(1)+e),.5,2)
 width=(1+min(.3,widen*.5))*np.maximum(1,h/g[-1])**(drift/2)*vol**(.5*np.exp(-h/j))
 q=level+D[-6]+(D[-10:-1]-D[-6])*scale[(h-1)%p]*width
 if k>=5:q=(1-D[-1])*q+D[-1]*direct
 # Damped Holt ensemble for short histories.
 if n<250:
  A,B,F=np.mgrid[.1:1:5j,0:.3:5j,.85:1:4j].reshape(3,-1,1)
  B*=min(1,(n-2)/10)
  G=(F**h).cumsum(1)
  L=x[0]
  T=score=0
  j=g-1
  for i in range(n-1):
   r=x[i]-L
   L=L+A*r
   T=T+A*B*r
   j=j[j<n-i-1]
   score+=abs(x[i+j+1]-L-T*G[:,j]).mean(1)
   T=T*F
   L=L+T
  r=x[-1]-L
  w=((score.min()+e)/(score+e))**8
  holt=w@(L+A*r+(T+A*B*r)*G)/w.sum()
  q+=min(1,(250-n)/100)*.4*(holt-q[4])
 q+=f
 q=C(q,v.min()-2*np.ptp(v),v.max()+2*np.ptp(v))
 if log:q=np.sinh(C(q,0,v.max()+1))*unit
 if v.min()>=0:q=np.maximum(q,0)
 return np.nan_to_num(q*a)
