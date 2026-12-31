from numpy import *
from scipy.ndimage import uniform_filter1d as U
def predict(y,H,m,freq):
 B=lambda a:a.clip(0,1)
 A=arange
 Q=A(1,10)/10
 o=isfinite(y)
 u=y[o]
 if len(u)<3 or u.min()==u.max():return full((9,H),u[-1] if u.size else 0.)
 if not o[0]:return predict(y[flatnonzero(o)[0]:],H,m,freq)
 if not o[-1]:
  j=flatnonzero(o)[-1]+1
  return predict(y[:j],H+len(y)-j,m,freq)[:,-H:]
 n=len(y)
 a=abs(u).max()
 y=y/a
 l,r=quantile(y[o],[.1,.95])
 P=u.min()>=0
 k=maximum(median(y[y>0]),1e-6) if P and n>60 and r>1.5*l else 0
 if k:y=arcsinh(y/k)
 t=A(-n,H)
 x=interp(t[:n],t[:n][o],y[o])
 s=zeros(H)
 d={'10S':360,'D':7,'H':24,'15T':96,'5T':288,'10T':144,'30T':48}.get(freq,m)
 g=365 if freq=='D' else 7*d if d>=24 and freq not in ('W','10S') else m
 V=ones(n+H)
 for p in sorted({m,d,g}):
  c=minimum(n//p,32)
  if p<2 or c<2:continue
  X=x[-c*p:].reshape(c,p)
  z=2*(p//24)+1
  if p==d and not o.all():
   b=U(x,p)
   x[~o]=(b+median(X-b[-c*p:].reshape(c,p),0)[t[:n]%p])[~o]
  if c>=4:
   R=X-median(X,1)[:,None]
   e=R-median(R,0)
   b=6*U(median(abs(e),0),z)
   E=e-e.clip(-b,b)
   if (E!=0).mean()<.1:
    E[-1,cumprod(E[-1,::-1]!=0)[::-1]>0]=0
    X-=E
  R=(x-U(x,p))[-c*p:].reshape(c,p)
  if c>=4 and p==d:
   v=U(abs(R-median(R,0)).mean(0),z)
   V=(1+c/(c+4)*(v/(v.mean()+1e-12)-1))[t%p].clip(.35,3)
  w=.9**A(c)[::-1]
  w/=w.sum()
  L=U(R,z)
  for Z in L,R-L:
   v=w@Z
   v-=v.mean()
   f=v*B(1-2*(w@(Z*Z)-v*v).mean()*(w@w)/((v*v).mean()+1e-16))
   x-=f[t[:n]%p]
   s+=f[A(H)%p]
 if n>180:
  r=x[-1200:]
  r=r-U(r,51)
  j=len(r)*2//3
  b=.8*sum(r[j:]**2)
  T=zeros(len(r)+H)
  h=0
  for i in range(6):
   F=abs(fft.rfft(r[:j],8192))
   f=argmax(F[40:])+40
   if F[f]**2<=.015*j*sum(r[:j]**2):break
   Z=exp(2j*pi*f*t[-len(T):]/8192)
   v=(Z*(2*r[:j]@Z[:j].conj()/j)).real
   h=h+v
   r-=v[:-H]
   if sum(r[j:]**2)<b:b=sum(r[j:]**2);T=h
  x[-len(r):]-=T[:-H]
  s+=T[-H:]
 e=1e-10
 D=lambda p:abs(x[p:]-x[:-p]).mean()+e
 l=minimum(H,n//5+1)
 u=minimum(n/100,1)
 C=u*B(2.5*(D(2*l)/D(l)-1))+.75*(1-u)
 R=u*B(D(1)/D(minimum(n-1,13)))**2
 p=minimum(n,d)
 b=median(x[-(n//p)*p:].reshape(-1,p),1).repeat(p)
 b=pad(b,(n%p,0),'edge')
 M=median(b)
 v=2.2*median(abs(b-M))
 r=x-b
 z=1.5*median(abs(r))
 r=C*x+(1-C)*(b.clip(M-v,M+v)+r.clip(-z,z))
 W=3**A(10)
 I=A(n+1)
 L=[]
 U0=r_[0,x.cumsum()]
 U1=r_[0,r.cumsum()]
 for w in W:
  z=U0 if w<=d else U1
  L.append((z-z[(I-w).clip(0)])/minimum(I,w).clip(1))
 F=-diff(L,axis=0)
 O=flatnonzero(o)[-1024:]
 c=minimum(n//d,28)
 if d>1 and c>=5:
  X=x[-c*d:].reshape(c,d)
  v=abs(X[c//2:]-median(X[:c//2],0)).mean()+e
  E=quantile(vstack([roll(X,j,1) for j in (-1,0,1)]),Q,axis=0)
 else:c=0
 if d>1 and n>=2*d:V[n:]*=1+.5/minimum(n//d,32)
 u=(abs(diff(x[-64:])).mean()+e)/D(1)
 V[n:]*=1+(u.clip(.5,2)-1)*32/(64+A(H))
 V[n:]*=sqrt(1+C*(3*(A(H)+1)/n-1).clip(0,3))
 Y=zeros((9,H))
 i=0
 while i<H:
  j=minimum(H,i*2+1)
  h=(i+j+1)//2
  J=O[O>=minimum(j,n//3)+n//5]
  N=len(J)
  T=r_[J+1-minimum(n//3,i+1+37*A(N)%(j-i)),full(j-i,n)]
  K=r_[J,n+A(i,j)]
  X=vstack([F[:,T]]+[x[T+(K-T)%p-p]-(U0[T]-U0[T-p])/p for p in {m,d,g} if 1<p<=n//5])
  y=x[J]-L[-1][T[:N]]
  Z=X[:,:N]
  W0=W[:-1]
  b=r_[(C+(1-C)*exp(-h/(2.5*W0)))*(1-R/sqrt(W0)),zeros(len(X)-9)]
  q=abs(y-b@Z)
  G=Z/(1+q/(q.mean()+e))
  A0=G@Z.T
  b+=linalg.solve(A0+diag(15*h/N*(A0.diagonal()+y@y*.2)+e),G@(y-b@Z))
  z=y-b@Z
  q=quantile(z/V[J],Q)
  r=L[-1][-1]+b@X[:,N:]+(q-.5*q[4]*h/(h+N/8))[:,None]*V[n+i:n+j]
  if c:
   w=abs(z).mean()+e
   r+=.8*(1-C)*B(.5+2*(w-v)/(w+v))*h/(h+d)*(E[:,A(i,j)%d]-r)
  Y[:,i:j]=r
  i=j
 if n<250:
  L=[]
  T=[]
  al,be,ph=indices((4,3,3)).reshape(3,-1)
  al=.15+.28*al
  ph=1-.1*ph
  r=x[0]
  v=0
  for z in x:
   b=z-r-ph*v
   r=z-(1-al)*b
   v=ph*v+al*be**2*.08*b
   L.append(r)
   T.append(v)
  F=cumsum(ph**A(1,H+1)[:,None],0)
  h=minimum(H,n//4+1)
  w=e
  for j in {1,h,(h+1)//2}:
   w=w+abs(x[j:,None]-array(L[:-j])-array(T[:-j])*F[j-1]).mean(0)
  w=(w.min()/w)**6
  Y+=.4*minimum(1,(250-n)/100)*((r+v*F)@w/w.sum()-Y[4])
 Y+=s
 if k:Y=k*sinh(Y.clip(-20,20))
 b=1 if a>8e307 else 2
 return sort(Y,0).clip(0 if P else -b,b)*a
