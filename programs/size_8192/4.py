import numpy as np
from scipy.ndimage import uniform_filter1d as F
from scipy.optimize import nnls

A=np.arange
M=lambda x,*a:x.mean(*a)
D=lambda x:M(abs(x))
C=np.clip
q9=A(1,10)/10
def Q(x):
 return np.sort(x,axis=0)[np.rint((len(x)-1)*q9).astype(int)]
B=np.median
E=np.exp
e=1e-20
def loss(x):
 return M(x*(q9[:,None,None]-(x<0)))
def fit(x,y,p):
 return np.linalg.lstsq(x.T@x+np.eye(x.shape[1])*p,x.T@y,1e-12)[0]

def waves(x,H):
 n=min(len(x),1536)
 a=n*2//3
 y=x[-n:]-F(x[-n:],81)
 y[:a]=x[-n:][:a]-F(x[-n:][:a],81)
 t=A(n+H)
 z=y[:a]
 best=.85*D(y[a:])
 out=np.zeros(len(x)+H)
 f=np.empty((0,1))
 for _ in range(9):
  g=abs(np.fft.rfft(z,4096))
  g[:51]=0
  i=g.argmax()
  if g[i]<=3*np.linalg.norm(z):break
  f=np.vstack((f,i*np.pi/2048))
  for j in range(3):
   u=(t if j==2 else t[:a])*f
   u=u.astype('f')
   b=np.vstack((np.cos(u),np.sin(u))).T.astype(float)
   h=b[:a]
   w=fit(h,y[:a],1)
   z=y[:a]-h@w
   if j<2:
    l,r=np.split(h,2,1)
    v,s=np.split(w,2)
    k=(l*s-r*v)*(t[:a,None]/a-.5)
    f+=C(fit(k,z,M(z*z)+1e-10),-1,1)[:,None]/a
  p=b@w
  d=D(y[a:]-p[a:n])
  if d<best:
   best=d
   out[-n-H:]=p
  elif _>=2 and best==.85*D(y[a:]):break
 return out

def far(x,w,u):
 n=len(x)
 l=2.**A(int(np.log2(n/5))+1)
 s=np.r_[0,x.cumsum()]
 b=np.array([M(np.diff(s[::int(k)],2)**2)/2/k**2 for k in l])
 p=E(-1/np.r_[.1,w[:-1]])
 def V(l):
  k=l[...,None]*1.
  return np.concatenate((k*(1+p)/(1-p)-2*p*(1-p**k)/(1-p)**2,(k-k**3)/3),-1)
 G=(4*V(l)-V(2*l))/(2*l[:,None]**2)
 d=b+.05*b.mean()+e
 try:a=nnls(G/d[:,None],b/d)[0]
 except RuntimeError:return lambda t:u[-1]
 a/=a.sum()+e
 v=V(w)@a
 K=(v[:,None]+v-V(abs(w[:,None]-w))@a)/(2*w[:,None]*w)
 Z=np.eye(len(w))[:-1]
 Z[:,-1]=-1
 h=np.linalg.solve(Z@K@Z.T+np.eye(len(Z))*1e-6,Z@u)
 def level(t):
  c=(1-p**w[:,None])/(1-p)*p**t/w[:,None]@a[:-1]-a[-1]*(t+(w-1)/2)
  return u[-1]+h@Z@(c-K[-1])
 return level

def holt(x,T):
 a,b,f=np.indices((5,4,4)).reshape(3,-1)
 a=(a+1)/5
 b=np.array([0,.04,.2,.6])[b]
 f=np.array([.75,.92,.98,1])[f]
 g=np.cumsum(f**A(1,len(T)+1)[:,None],0)
 l=x[0]
 r=0
 U=[]
 for v in x:
  d=a*(v-l-f*r)
  l=l+f*r+d
  r=f*r+b*d
  U.append((l,r))
 j=np.unique(np.linspace(1,min(len(T),len(x)//3),9).astype(int))
 i=A(1,len(x)-j[-1],1+len(x)//48)
 h,z=np.array(U)[i].transpose(1,0,2)
 d=M(abs(x[i+j[:,None],None]-h-z*g[j-1,None]),(0,1))
 w=((d.min()+e)/(d+e))**6
 return (l+g*r)@(w/w.sum())

@np.errstate(all='ignore')
def predict(y,H,m,freq):
 y=np.asarray(y,float)
 o=np.isfinite(y)
 if not o.any():return np.zeros((9,H))
 gap=o[::-1].argmax()
 y=y[o.argmax():len(y)-gap]
 v=y[np.isfinite(y)]
 if v.min()==v.max():return np.full((9,H),v[0])
 n=len(y)
 t=A(n+H)
 t[n:]+=gap
 a=abs(v).max()
 x=y/a
 pos=v.min()>=0
 lo,b,hi=np.quantile(v/a,[.05,.5,.95])
 log=pos and len(v)>80 and hi>1.5*lo
 if log:
  b=max(b,hi/10,e)
  x=np.arcsinh(x/b)
 u=np.isfinite(x)
 f=freq.lower()
 d=int(dict(s=86400,t=1440,min=1440,h=24,d=1).get(f.lstrip('0123456789'),0)/int(f[:len(f)-len(f.lstrip('0123456789'))] or 1))
 P=sorted({p for p in [m,d,7*d,d//24 if 2*d>n else 0,365 if d==1 else 52 if f[0]=='w' else 0] if 1<p<=n//2})
 L=P[0] if P else 1
 if not u.all():
  l=F(np.where(u,x,0.),L)/F(u*1.,L)
  l=np.interp(t[:n],t[:n][u],l[u])
  j=t[:n]%L
  h=np.nanmedian(np.r_[np.where(u,x-l,np.nan),np.zeros(2*L-n%L)].reshape(-1,L),0)
  x=np.where(u,x,l+h[j])
 S=np.zeros(n+H)
 V=np.ones(n+H)
 R=strength=0
 daily=np.zeros(L)
 for p in P:
  k=min(n//p,40)
  j=(t-n)%p
  r=x[-k*p:].reshape(k,p)
  w=E(A(1-k,1)/12)
  w/=w.sum()
  g=max(1,p//16*2+1)
  if k>=4:
   h=r-B(r,1)[:,None]
   h-=B(h,0)
   s=F(M(abs(h),0),g,mode='wrap')
   z=4*(s+.1*M(s)+e)
   mask=abs(h)>z
   if M(mask)<.1:
    mask.ravel()[np.cumprod(mask.ravel()[::-1])[::-1]>0]=False
    r-=mask*(h-C(h,-z,z))
   if p==L:
    V=(4+k*s/(M(s)+e))[j]
    V/=M(V)
  l=M(r,1)
  h=r-l[:,None]-np.gradient(l)[:,None]*((A(p)+.5)/p-.5)
  if k>=4:
   a0=B(h,0)
   h=a0+C(h-a0,-z*.7,z*.7)
  b0=F(h,g,axis=1,mode='wrap')
  v2=w@w
  for c in [b0,h-b0]:
   q=w@c
   err=(w@M(c*c,1)-M(q*q))*v2/(1-v2)
   fac=C(1-2*err/(M(q*q)+e),0,1)
   R+=fac/k
   if p==d:strength=max(strength,fac)
   q=fac*(q-M(q))
   x-=q[j[:n]]
   S+=q[j]
   if p==L:daily+=q
 shape=0
 if strength and 7*d in P:
  k=min(28,n//d)
  y=(x+S[:n])[-k*d:].reshape(k,d)
  y-=M(y,1)[:,None]
  c=F(np.array([M(abs(y[j:]-y[:-j]),0) for j in range(1,8)]),d//8+1,mode='wrap')
  c+=M(c,0)/3+e
  j=np.r_[A(1,15),21,28]
  j=j[j<=k,None]
  i=t[n:]-n
  z=y[-j,i%d]
  a0=c[(i//d+j-1)%7,i%d]**-4
  ix=z.argsort(0)
  a0=np.take_along_axis(a0,ix,0)
  a0/=a0.sum(0)
  h=a0.cumsum(0)
  r=2*(np.take_along_axis(z,ix,0)*(C(h,.25,.75)-C(h-a0,.25,.75))).sum(0)
  s=S[n-k*d:n].reshape(k,d)
  shape=.5*strength*(r-S[n:]+M(s[-7:],1)[i//d%7])
 if n>=240:
  S0=waves(x,H+gap)[t]
  S+=S0
  x-=S0[:n]
 def diff(h):
  return D(x[h:]-x[:-h])+e
 l=min(H,max(1,n//6))
 drift=C((diff(2*l)/diff(l)-1)*2.4,0,1) if n>2 else 1
 drift+=max(0,1-n/100)*(.7-drift)
 noise=min(1,diff(1)/diff(min(n-1,13)))**2
 p=min(max(5,L),n)
 z=B(x[n%p:].reshape(-1,p),1)
 l=np.interp(t[:n],A(len(z))*p+n%p+(p-1)/2,z)
 def rob(x):
  h=B(x)
  g=2*B(abs(x-h))
  return h+C(x-h,-g,g)
 r=rob(l)+rob(x-l)
 r+=drift*(x-r)
 w=3**A(int(np.log(n)/np.log(3)+.5))
 G=np.array(P,int)
 def avg(y,w):
  s=y.cumsum()
  z=np.empty((len(w),n))
  for r,h in zip(z,w):
   r[:h]=s[:h]/(t[:h]+1)
   r[h:]=(s[h:]-s[:-h])/h
  return z.T
 U=np.column_stack((avg(x,w[w<=p]),avg(r,np.append(w[w>p],n))))
 X=-np.diff(U)
 J0=avg(x,G)
 T=t[n:]-n+1
 Z0=np.empty((H,X.shape[1]+len(G)))
 Z0[:,:X.shape[1]]=X[-1]
 Z0[:,X.shape[1]:]=x[n+(T[:,None]-1)%G-G]-J0[-1]
 N=512
 ids=A(N)
 bias=(ids/(N-1))**1.6
 vol=avg(abs(np.diff(x,prepend=x[0])),[min(n,max(24,L))])[:,0]
 vol=C((vol+M(vol)+e)/(2*M(vol)+e),.5,2)
 K=min(28 if P else N,n//L)
 if K>=5 and (P or pos and M(v==0)>.2):
  Y=x[-K*L:].reshape(K,L)+daily
  if L>=16:Y=np.vstack((Y,np.roll(Y,1,1),np.roll(Y,-1,1))).reshape(3,K,L).transpose(1,0,2).reshape(-1,L)
  J=len(Y)//2
  W=(Q(Y)-daily)[:,(T-1)%L]
  cost=loss(Y[J:]-Q(Y[:J])[:,None])
 else:cost=None
 if n>200:level=far(x,np.append(w,n),U[-1])
 out=np.zeros((9,H))
 ix=np.flatnonzero(u)
 for h in np.unique(np.r_[3**A(int(np.log(T[-1])/np.log(3))+1),T[-1]]):
  j=min(h,max(1,n//4),ix[-1])
  if len(ix)>250:j=min(j,ix[-250])
  i=ix[ix>=j]
  if len(i)>N:i=i[-1-ids-((len(i)-N)*bias).astype(int)]
  I=i-j
  b0=U[I,-1]
  Z=X[I]
  a0=I[:,None]+(j-1)%G+1-G
  z=np.concatenate((Z,(x[a0]-J0[I])*(a0>=0)),1)
  b1=(drift+(1-drift)*E(-h/(2.5*w))*n/(n+2*w))*(1-noise*E((1-w)/3))
  b1=np.concatenate((b1,np.zeros(len(G))))
  r0=x[i]-b0-z@b1
  reg=6*j/n*len(i)*(M(r0*r0)+.03*M(z*z,0)+e)
  b2=fit(z,r0,reg)
  r1=abs(r0-z@b2)
  s=np.sqrt(np.minimum(1,(M(r1)+e)/(r1+e)))
  b2=fit(z*s[:,None],r0*s,reg)
  y0=U[-1,-1]+Z0@(b1+b2)
  r1=r0-z@b2
  decay=1/(1+h/max(24,L))
  sc=V[i]*vol[I]**decay
  q=Q(r1/sc)
  f0=y0+q[4]*n/(n+5*j)
  q0=(q-q[4])[:,None]*(1+R+2*j/n)**.5*(h/j)**(.5*drift)
  if n>200:
   v0=U[-1,-1]+X[-1]@(b1+b2)[:len(w)]
   f0+=min(1,(n-200)/200)*h/(h+n/4)*(level(h)-v0)
  pred=f0+shape+q0*V[n:]*vol[-1]**decay
  if cost is not None:
   c=loss((r1-q[:,None]*sc)[:,None])
   pred+=C(.4+2*(c-cost)/(c+e),0,.8)*(W-pred)
  if h>1:
   g=slice(max(0,last-gap),max(0,h-gap))
   out[:,g]=prev[:,g]+(pred-prev)[:,g]*(T[g]-last)/(h-last)
  else:out[:,0]=pred[:,0]
  prev=pred
  last=h
 if 6<=n<250 and not gap:
  if P and not log and v.min()>0:
   y=x+S[:n]
   r=(y/(F(y,L)+e))[n%L:].reshape(-1,L)
   z=B(r,0)
   z=z/(M(z)+e)-1
   a0=C(1-2*M((r-1-z)**2)/(len(r)*M(z*z)+e),0,1)
   g=1+a0*C(z,-.9,3)[(t-n)%L]
   h=holt(y/g[:n],T)*g[n:]-S[n:]
  else:h=holt(x,T)
  out+=.4*min(1,(250-n)/100)*(h-out[4])
 out+=S[n:]
 out=np.nan_to_num(out)
 out.sort(axis=0)
 if log:out=b*np.sinh(C(out,0,np.arcsinh(3/b)))
 return np.nan_to_num(out.clip(0 if pos else -3,3)*a)
