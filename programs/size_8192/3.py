import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import uniform_filter1d as smooth

A=np.arange
M=np.median
Q=A(1,10)/10
C=np.clip
J=np.concatenate
def qu(x):
 return np.sort(x,axis=0)[(Q*len(x)).astype(int)]

def waves(x,H):
 n=min(len(x),1200)
 t=A(n+H)
 y=x[-n:]-smooth(x[-n:],n//8)
 k=n*2//3
 r=y[:k]
 v=y[k:]@y[k:]*.85
 best=[]
 f=[]
 def fit(f,k):
  for _ in range(2):
   u=np.outer(f,t if k==n else t[:n])
   B=np.vstack((np.cos(u),np.sin(u)))
   X=B[:,:k]
   a=np.linalg.solve(X@X.T+np.eye(len(X))*1e-6,X@y[:k])
   l=len(f)
   b,c=a[:l],a[l:]
   g,h=X[:l],X[l:]
   D=(c[:,None]*g-b[:,None]*h)*(t[:k]-k/2)
   z=a@B
   f=f+C(D@(y[:k]-z[:k])/((D*D).sum(1)+1e-20),-2/k,2/k)
  return f,z
 for i in range(6):
  power=abs(np.fft.rfft(r,8*k))
  j=power[48:].argmax()+48
  if power[j]**2<.018*k*(r@r)+1e-22:break
  f,z=fit(np.append(f,j*np.pi/(4*k)),k)
  r=y[:k]-z[:k]
  e=y[k:]-z[k:n]
  if e@e<v:v=e@e;best=f
 if len(best):return fit(best,n)[1]
 return 0

def distant(x,H,W,L):
 n=len(x)
 d=2**A(int(np.log2(n/5))+1)
 y=J(([0.],x.cumsum()))
 v=[]
 for l in d:
  i=A(2*l,n+1,max(1,l//3))
  v.append((((y[i]-2*y[i-l]+y[i-2*l])/l)**2).mean())
 s=1/d[::2]
 s[0]=100
 r=np.exp(-s)
 # Variance of a sum under each covariance component.
 def G(i):
  j=i[...,None]
  b=(j*(1+r)-2*r*(1-np.exp(-s*j))/(1-r))/(1-r)
  return J((b,(j-j**3)/3),-1)
 B=(4*G(d)-G(d*2))/d[:,None]**2
 scale=np.array(v)+1e-12
 try:a=nnls(B/scale[:,None],v/scale)[0]
 except RuntimeError:return np.full(H,L[-1])
 j=W[:,None]
 D=((G(W)+G(j)-G(abs(W-j)))@a)/(2*W*j)
 h=A(1,H+1)
 U=((np.exp(-s*W[:,None])*-1+1)/(W[:,None]*(1-r))*a[:-1])@np.exp(-s[:,None]*h)-a[-1]*(j-1)/2
 D+=np.eye(len(W))*(sum(a)*.001+1e-15)
 F=(D[:-1]-D[-1]).T
 weights=np.linalg.solve(F[:-1]-F[-1],U[:-1]-U[-1])
 return L[-1]+(L[:-1]-L[-1])@weights

def holt(x,H):
 n=len(x)
 a,b,d=np.indices((5,4,5)).reshape(3,-1)
 a=(a+1)/5
 b=a*b**2/30
 d=1-d**2/80
 L=np.empty((n,100))
 B=L.copy()
 l=x[0]
 g=0
 for i,y in enumerate(x):
  g=g*d
  e=y-l-g
  l=l+g+a*e
  g=g+b*e
  L[i]=l
  B[i]=g
 U=(d**A(1,H+1)[:,None]).cumsum(0)
 c=0
 for j in np.unique(np.linspace(1,min(H,n//3),6).astype(int)):
  c+=abs(x[j:,None]-L[:-j]-B[:-j]*U[j-1]).mean(0)
 w=(c.min()+1e-12)/(c+1e-12)
 w=w**6
 return (l+g*U)@(w/w.sum())

def predict(y,H,m,freq):
 m=max(1,int(m))
 good=np.isfinite(y)
 a=y[good]
 if not len(a) or a.min()==a.max():return np.full((9,H),a[0] if len(a) else 0.)
 if len(a)<4:
  z=np.sort(a)[(Q*len(a)).astype(int)]
  return (z/2+a[-1]/2)[:,None].repeat(H,1)
 y=y[good.argmax():]
 n=len(y)
 good=np.isfinite(y)
 o=A(n)[good]
 count=a.min()==0 and (a==np.rint(a)).all()
 s=abs(a).max()
 a=a/s
 lbound=a.min()
 pos=lbound>=0
 l,b,u=np.sort(a)[(np.array([.1,.6,.95])*len(a)).astype(int)]
 d=max(b,u/8,1e-30) if pos and n>64 and u>1.5*l else 0
 if d:a=np.arcsinh(a/d)
 b=M(a)
 scale=12*(np.partition(abs(a-b),9*len(a)//10)[9*len(a)//10] or 1)
 center=b
 a=C(a-b,-scale,scale)/scale
 low,high=a.min(),a.max()
 t=A(n+H)
 x=np.interp(t[:n],o,a)
 f=freq.lstrip('0123456789').upper()
 p=round(dict(S=86400,T=1440,MIN=1440,H=24,D=7,W=52,M=12,Q=4).get(f,m)/int(freq[:-len(f)] or 1))
 p=max(1,p if n>=2*p else m if n>=2*m else 1)
 w=7*p if p>1 and f in ('S','T','H','MIN') else 365 if f=='D' else 1
 if len(o)<n and p>1:
  u=x-smooth(x,p)
  k=n//p
  r=u[-k*p:].reshape(k,p)
  mask=good[-k*p:].reshape(k,p)
  j=mask.sum(0)//2
  z=np.sort(np.where(mask,r,np.inf),0)[j,A(p)]
  x+=np.where(good,0,np.where(np.isfinite(z),z,0)[(t[:n]-n)%p]-u)
 T=0*t+0.
 R=T+1
 daily=np.zeros(p)
 for h in sorted({p,w,m}):
  if h<2:continue
  k=min(n//h,40)
  if k<2:continue
  I=(t-n)%h
  S=T.copy()
  def block(x):return x[-k*h:].reshape(k,h)
  r=block(x-smooth(x,h))
  if k>=4:
   z=r-M(r,0)
   g=smooth(abs(z).mean(0),max(1,h//20),mode='wrap')
   if h==p and g.mean()>1e-15:R=(k*g/g.mean()+4)[I]/(k+4)
   G=5*g+g.mean()
   bad=(abs(z)>G).ravel()
   if bad.mean()<.1:
    delta=z-C(z,-G,G)
    delta.ravel()[np.where(~bad)[0][-1]+1:]=0
    block(x)[:]-=delta
    r-=z-C(z,-.7*G,.7*G)
  a=.9**A(k)[::-1]
  a/=a.sum()
  L=smooth(r,2*(h//24)+1,axis=1,mode='wrap')
  for B in (L,r-L):
   q=a@B
   v=a@((B-q)**2).mean(1)*(a@a)/(1-a@a)
   T+=q[I]*max(0,1-2*v/(q@q/h+1e-24))
  if h==w==7*p and n>=14*p and (S!=T).any():
   b=x[-min(n//p,42)*p:].reshape(-1,p)
   b=b-b.mean(1,keepdims=True)
   days=A(7)[:,None]
   lag=J((A(1,15),[21,28]))
   lag=lag[lag<len(b)]
   cost=np.array([abs(b[i:]-b[:-i]).mean(0) for i in lag])
   cost=smooth(cost,max(1,p//8),axis=1,mode='wrap')
   cost=(cost+.3*cost.mean(0)+1e-10)**-4
   j=days-lag
   data=b[j]
   order=data.argsort(1)
   data=np.take_along_axis(data,order,1)
   u=np.take_along_axis(cost*(j<0)[:,:,None],order,1)
   c=u.cumsum(1)
   v=c[:, -1:]*.25
   shape=(data*(C(c-v,0,2*v)-C(c-u-v,0,2*v))).sum(1)/(2*v[:,0])
   profile=(T-S)[-h:].reshape(7,p)
   T+=.5*(shape-profile+profile.mean(1,keepdims=True)).ravel()[I]
  if h==p:daily=(T-S)[-p:]
  x=x+S[:n]-T[:n]
  if len(o)<n:x=np.interp(t[:n],o,x[o])
 if n>=180:
  z=waves(x,H)
  if np.ndim(z):
   T[-len(z):]+=z
   x[H-len(z):]-=z[:-H]
 def diff(j):
  return abs(x[j:]-x[:-j]).mean()+1e-15
 l=max(1,min(H,n//5))
 D=C((diff(2*l)/diff(l)-1)*2.5,0,1) if n>4 else 1
 N=C((diff(1)/diff(min(13,n-1)))**2,0,1)
 D+=(1-D)*(1-N)*100/(100+n)
 h=max(3,p)
 z=np.pad(x,(-n%h,0),'edge')
 z=M(z.reshape(-1,h),1).repeat(h)[-n:]
 def cut(x,b,c):
  g=c*(1+4*D)*M(abs(x-b))*1.48
  return b+C(x-b,-g,g)
 u=cut(z,M(z),1.5)+cut(x-z,0,1)
 W=3**A(int(np.log(n)/np.log(3))+2)
 def avg(x,W):
  y=J(([0.],x.cumsum()))
  i=A(n+1)
  return [(y-y[np.maximum(i-g,0)])/np.minimum(i.clip(1),g) for g in W]
 W[-1]=n
 L=np.array(avg(x,W[W<h])+avg(u,W[W>=h]))
 B=L[-1]
 y=J(([0.],x.cumsum()))
 i=A(n+1)
 day=(y-y[np.maximum(i-p,0)])/np.minimum(i.clip(1),p)
 change=abs(np.diff(x))
 span=min(n,max(32,p*2))
 vol=C(((change[-span:].mean()+1e-14)/(change.mean()+1e-14))**.5,.6,1.6)
 # Differences of nested trailing means.
 F=L[:-1]-L[1:]
 far=distant(x,H,W,L[:,-1]) if n>200 else None
 k=min(n//p,28)
 if k>=5:
  def dist(b):
   if p>=12:b=J((b,np.roll(b,1,1),np.roll(b,-1,1)))
   return qu(b)-daily
  b=x[-k*p:].reshape(k,p)+daily
  E=dist(b)
  V=dist(b[:k//2])
 def loss(e):return (e*(Q[:,None]-(e<0))).mean()
 out=np.empty((9,H))
 grid=np.linspace(1,0,320)**1.5
 start=0
 while start<H:
  end=min(H,2*start+1)
  h=(start+end+1)//2
  r=min(h,max(1,n//4))
  j=o[o>=r]
  if not len(j):j=o[-1:]
  if len(j)>320:j=j[A(320)+((1-grid)*(len(j)-320)).astype(int)]
  # Stack historical origins and future targets.
  i=J((j-r+1,np.full(end-start,n))).clip(1)
  a=J((j,A(n+start,n+end)))
  b=(D+(1-D)*np.exp(-h/(2.5*W[:-1])))*(1-N**.5/W[:-1])
  extra=[]
  for g in {p,w,m}:
   if 1<g<=n//2:
    ix=i-1-(i-1-a)%g
    endday=(i-(i-1-ix)//p*p).clip(1)
    extra.append(np.where(ix>=0,x[ix]-day[endday] if p>1 else x[ix]-L[1,i],0))
  X=F[:,i]
  if extra:
   X=J((X,extra))
   b=J((b,np.zeros(len(extra))))
  X=X.T
  Y=X[:len(j)]
  e=x[j]-B[i[:len(j)]]-Y@b
  weight=np.minimum(1,(2*abs(e).mean()+1e-12)/(abs(e)+1e-12))
  Z=Y.T*weight
  G=Z@Y
  b+=np.linalg.solve(G+np.eye(len(b))*((weight*e)@e*12*r/len(o)+G.trace()*1e-7+1e-18),Z@e)
  f=B[i]+X@b
  y=x[j]
  lo,q=f[:len(j)],f[len(j):]
  err=(y-lo)/R[j]
  v=qu(err)[:,None]
  med=v[4].copy()
  v=(v-med)*(1+.5*p/n)*(h/r)**(.5*D)
  lo+=med
  q+=med
  if far is not None:
   q=q+(far[start:end]-q.mean())*(h/(h+n/4))*min(1,(n-200)/200)
  P=q+R[n+start:n+end]*v*(1+(vol-1)*span/(span+h))
  if k>=5:
   I=j>=n-k//2*p
   if I.any():
    c=loss((y-lo)[I]-R[j[I]]*v)
    g=loss(y[I]-V[:,(j[I]-n)%p])
    t=C(.4+2*(c-g)/(c+g+1e-15),0,.8)
    P=(1-t)*P+t*E[:,A(start,end)%p]
  out[:,start:end]=P
  start=end
 if 5<n<250:
  trend=holt(x,H)
  if lbound>0 and center>1e-12 and not d and T.any():
   ratio=C(T*(scale/center),-.6,1.5)
   z=holt(x/(1+ratio[:n]),H)
   trend=(trend+z*(1+ratio[n:]))/2
  out+=(trend-out[4])*.4*min(1,(250-n)/100)
 gmin=low-(high-low)
 gmax=high+(high-low)
 out=C(out+T[n:],gmin,gmax)*scale+center
 if d:out=d*np.sinh(C(out,-80,high*scale+center+1))
 if pos:out=out.clip(0)
 with np.errstate(over='ignore'):
  out=np.nan_to_num(out*s)
  if count:out[out<.5]=0
  return out
