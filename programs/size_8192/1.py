import numpy as np
from scipy.ndimage import uniform_filter1d as smooth

A=np.arange
M=np.median
C=np.clip
E=1e-12
def mad(x):return abs(x).mean()
def filt(x,w):return smooth(x,w,mode='wrap')

def predict(y,H,m,freq):
 v=np.isfinite(y);u=y[v]
 if len(u)<2 or u.min()==u.max():return np.full((9,H),u[0] if u.size else 0.)
 n=len(y);t=A(n+H)-n
 scale=abs(u).max();pos=u.min()>=0
 y=y/scale
 a,b,c=np.quantile(y[v],[.05,.5,.95])
 r=max(E,b or M(y[y>0])) if pos and n>=80 and c>1.5*a else 0
 if r:y=np.arcsinh(y/r)
 def fill(x):return np.interp(A(n),np.flatnonzero(v),x[v])
 x=fill(y);s=t*0.
 missing=not v.all()
 f=freq.upper().replace('MIN','T')
 d=dict(S=86400,T=1440,H=24).get(f[-1:],0)//(max(1,int(f[:-1])) if f[:-1].isdigit() else 1)
 p=dict(D=7,W=52,M=12,Q=4).get(f,d) or m
 if n<3*p:p=m
 periods={m,p,d,7*d,365*(d or (f=='D'))}
 for j in sorted(periods):
  if j<2 or n<2*j:continue
  k=min(40,n//j)
  X=x[-k*j:].reshape(k,j)
  if missing:
   q=M(X-M(X,1)[:,None],0)[t[:n]%j]
   x[:]=fill(x-q)+q
  h=A(j)-(j-1)/2
  z=X-X.mean(1)[:,None]-np.gradient(X.mean(1))[:,None]*h/j
  if k>=4:
   a=M(X,1)[:,None]
   e=X-a-np.gradient(a[:,0])[:,None]*h/j
   e-=M(e,0)
   g=M(abs(e),0)
   l=5*(.5*g+.5*filt(g,1+2*(j//32))+.2*mad(e)+E)
   out=abs(e)>l
   if out.mean()<.1:
    B=e-C(e,-l,l)
    B.ravel()[np.logical_and.accumulate(out.ravel()[::-1])[::-1]]=0
    X-=B
    z+=C(e,-.7*l,.7*l)-e
  w=np.exp(A(k)*.07);w/=w.sum()
  f=filt(z,1+2*(j//12))
  for Z in (f,z-f):
   q=w@Z
   noise=w@((Z-q)**2).mean(1)/(1/(w@w)-1)
   q=(q-q.mean())*max(0,1-2*noise/(q@q/j+E))
   s+=q[t%j]
   x-=q[t[:n]%j]

 # oscillations
 N=min(n,1152)
 if N>=150:
  a=x[-N:]-smooth(x[-N:],N//5)
  best=.85
  for L in (2*N//3,N):
   a[:L]=x[-N:][:L]-smooth(x[-N:][:L],N//5)
   R=a[:L];F=[];T=A(L)-L/2
   for i in range(7 if L<N else 1):
    if L<N:
     P=abs(np.fft.rfft(R,4096))
     P[:20480//L]=0
     j=P.argmax()
     if P[j]**2<.018*L*(R@R)+E:break
     F=np.append(F,j*np.pi/2048)
    else:F=k
    for step in (1,0):
     U=np.empty((len(F),L if step else N if L<N else N+H),complex)
     U[:]=np.exp(1j*F[:,None])
     U[:,0]=np.exp(-.5j*L*F)
     U.cumprod(1,out=U)
     B=np.vstack((U.imag,U.real))
     D=B[:,:L]
     b=np.linalg.solve(D@D.T+.001*np.eye(len(B)),D@a[:L])
     R=a[:L]-b@D
     if step:
      j=len(F)
      G=(b[:j,None]*D[j:]-b[j:,None]*D[:j])*T
      F+=C((G@R)/((G*G).sum(1)+E),-1/L,1/L)
    if L<N:
     score=(mad(a[L:]-b@B[:,L:N])+E)/(mad(a[L:])+E)
     if score<best:best=score;k=F.copy()
   if best==.85:break
  if best<.85:
   s[-N-H:]+=b@B
   x[-N:]-=b@D

 def diff(l):return mad(x[l:]-x[:-l])
 l=max(1,min(n//5,H))
 drift=C((diff(2*l)/(diff(l)+E)-1)*2.5,0,1) if n>2 else 1
 drift=max(drift,1-n/120)
 noise=C(diff(1)/(diff(min(n-1,13))+E),0,1)**2
 j=min(max(1,p),n//4+1)
 base=np.repeat(M(x[-(n//j*j):].reshape(-1,j),1),j)
 base=np.pad(base,(n-len(base),0),'edge')
 def trim(a,b,f):
  g=f*1.48*M(abs(a-b))+E
  return b+C(a-b,-g,g)
 z=trim(base,M(base),1.5)+trim(x-base,0,1)
 z+=drift*(x-z)
 Q=A(1,10)/10
 V=np.ones(n+H)
 k=min(28,n//p)
 if k>=4 and p>1:
  Z=x[-k*p:].reshape(k,p)
  g=filt(abs(Z-M(Z,0)).mean(0),1+2*(p//24))
  V=1+k/(k+4)*(g-g.mean())[t%p]/(g.mean()+E)
  data=Z if p<24 else np.vstack([np.roll(Z,i,1) for i in (-1,0,1)])
  phase=np.sort(data,axis=0)[(Q*(len(data)-1)).round().astype(int)]

 # short series
 if n<250:
  a,b,f=np.array(np.meshgrid([.1,.35,.65,1],[0,.05,.2,.6],[.8,.94,.98,1])).reshape(3,-1,1)
  L=[x[0]+0*a];B=[0*a]
  for u in x[1:]:
   e=u-L[-1]-f*B[-1]
   L.append(u-(1-a)*e)
   B.append(f*B[-1]+a*b*e)
  L=np.hstack(L);B=np.hstack(B)
  F=np.cumsum(f**A(1,H+1),1)
  loss=sum(abs(x[h:]-L[:,:-h]-F[:,h-1:h]*B[:,:-h]).mean(1) for h in range(1,min(max(1,n//4),H)+1))
  w=(loss+E)**-6
  holt=w@(L[:, -1:]+B[:, -1:]*F)/w.sum()

 h=A(1,H+1)
 lag=np.unique(np.minimum(3**A(11),min(H,max(1,n//4))))
 g=np.searchsorted(lag,h)
 g=np.minimum(g,len(lag)-1)
 prev=np.maximum(0,g-1)
 mix=np.minimum(1,(h-lag[prev])/np.maximum(1,lag[g]-lag[prev]))
 ids=np.flatnonzero(v)
 ids=ids[ids>=lag[-1]+n//8]
 if not ids.size:
  ids=np.flatnonzero(v)[-1:]
  lag=np.minimum(lag,ids[0])
 if len(ids)>320:ids=ids[-1-A(320)-(np.linspace(0,1,320)**2*min(len(ids)-320,1728)).astype(int)]
 l=len(ids);K=len(lag);L=l*K
 a=np.r_[lag.repeat(l),h]
 i=np.r_[np.tile(ids,K)+1,n+h]-a
 W=np.unique(np.minimum(3**A(11),n))
 R=np.vstack([np.r_[0,b.cumsum()] for b in (x,z)])
 J=i[:,None]
 c=(W>=j).astype(int)
 b=np.minimum(J,W)
 F=(R[c,J]-R[c,J-b])/b
 X=-np.diff(F)
 # Window covariances from adjacent averages
 if n>200:
  u=2**A(int(np.log2(n/5))+1)
  a0=A(n+H+1)[:,None]
  G=np.column_stack((1-np.exp(-a0/W[:-1]),a0/n))
  def area(g):return 2*(g.cumsum(0)-g).cumsum(0)
  T=area(G[:2*u[-1]+1])
  loss=np.array([mad(np.diff(R[0,n::-b],2)/b)**2 for b in u])
  D=(T[2*u]-4*T[u])/(u*u*(loss+E))[:,None]
  b=1/(D.sum(0)+E)
  for _ in range(16):b*=D.sum(0)/(D.T@(D@b)+E)
  z=G@b
  T=area(z);z=z.cumsum()-z
  U=W[:,None]
  B=(T[W]+T[U]-T[abs(W-U)])/(2*W*U)
  B-=np.eye(len(W))*(abs(B).max()*.0001+E)
  D=(z[h+U]-z[h])/U
  b=np.ones((len(W)+1,)*2)
  b[:-1,:-1]=B;b[-1,-1]=0
  c=np.linalg.solve(b,np.r_[F[-1],0])
  level=c[:-1]@D+c[-1]
 W=W[:-1]
 prior=(drift+(1-drift)*np.exp(-a[:,None]/(2.5*W)))*(1-noise/W)*(1-(1-drift)*W/n)
 y0=F[:,-1]+(prior*X).sum(1)
 for w in {p,7*d,m}:
  if 1<w<n//2:
   b=i-1-(w-a%w)%w
   u=np.minimum(i,w)
   X=np.c_[X,np.where(b>=0,x[b]-(R[0,i]-R[0,i-u])/u,0)]
 B=X[:L].reshape(K,l,-1)
 err=x[ids]-y0[:L].reshape(K,l)
 weight=np.minimum(1,(2*abs(err).mean(1,keepdims=True)+E)/(abs(err)+E))
 U=B.transpose(0,2,1)*weight[:,None]
 reg=5*lag*(weight*err**2).mean(1)+E+1e-8*(B*B).sum((1,2))
 coef=np.linalg.solve(U@B+np.eye(X.shape[1])*reg[:,None,None],U@err[:,:,None])
 err=(err-(B@coef)[:,:,0])/V[ids]
 c=coef[prev,:,0]*(1-mix[:,None])+coef[g,:,0]*mix[:,None]
 split=len(W)
 pred=y0[L:]+(X[L:,:split]*c[:,:split]).sum(1)
 if n>200:pred+=min(1,n/200-1)*h/(h+n/4)*(level-pred)
 shape=(X[L:,split:]*c[:,split:]).sum(1)
 if p==d and p>1 and k>=14:
  U=Z-Z.mean(1)[:,None]
  cost=filt(np.array([abs(U[i:]-U[:-i]).mean(0) for i in range(1,8)]),1+2*(p//24))
  days=np.r_[1:15,21,28]
  days=days[days<=k]
  cost+=.25*cost.mean(0)+E
  i=A(min(H,7*p));j=i%p
  w=cost[(days[:,None]-1+i//p)%7,j]**-4
  B=U[-days[:,None],j]
  order=B.argsort(0)
  w=np.take_along_axis(w,order,0)
  w=w.cumsum(0)/w.sum(0)
  alt=(np.diff(C(2*w-.5,0,1),axis=0,prepend=0)*np.take_along_axis(B,order,0)).sum(0)
  shape+=.5*(alt[(h-1)%len(i)]-shape)
 pred+=shape
 q=np.quantile(err,Q,axis=1)
 q=q[:,prev]*(1-mix)+q[:,g]*mix
 age=ids.max()-ids.min()+10
 width=np.sqrt(1+2*(drift*h+(1-drift)*np.minimum(h,age/8))/age+(1/k if p>1 and k>1 else 0))
 # Local changes inform the near-term spread
 w=max(32,p)
 if n>2*w:
  change=abs(np.diff(x)/V[1:n])
  vol=(change[-w:].mean()+E)/(change.mean()+E)
  width*=1+.5*C(vol-1,-.7,1)*w/(w+h)
 out=pred+(q-q[4])*V[n:]*width+q[4]*np.minimum(1,l/(6*np.minimum(h,lag[-1])))
 if p>1 and k>=5:
  test=ids>=n-(k-k//2)*p
  if test.any():
   u=ids[test]
   ratio=mad((x[u]-M(Z[:k//2],0)[(u-n)%p])/V[u])/(abs(err[:,test]).mean(1)+E)
   out+=C(.4+1.6*(1-ratio[g]*mix-ratio[prev]*(1-mix)),0,.8)*(phase[:,(h-1)%p]-out)
 if n<250:out+=C((250-n)/250,0,.4)*(holt-out[4])
 out+=s[n:]
 if r:out=r*np.sinh(C(out,0,np.arcsinh(3/r)))
 limit=min(3,1.79769e308/max(1.,scale))
 return np.maximum.accumulate(C(out,0 if pos else -limit,limit))*scale
