import numpy as np
def predict(y,H,m,freq):
 E=1e-60
 T=np.percentile
 r=np.arange
 n=len(y)
 t=r(n)
 j=r(H)
 f=t[np.isfinite(y)]
 if not len(f):return np.zeros((9,H))
 s=abs(y[f]).max()or 1
 y=y/s
 a=y[f].min()>=0
 l,b,u=T(y[f],[10,50,90])
 g=a and n>70 and u>1.5*l
 b=max(b,u/5,E**.5)
 if g:y=np.arcsinh(y/b)
 x=np.interp(t,f,y[f])
 z=j*0.
 P=[]
 S=np.ones(n+H)
 F=freq
 p={'D':1,'H':24}.get(F,0)
 if F[-1:]in('T','S')and('0'+F[:-1]).isdigit():p=(1440 if F[-1]=='T'else 86400)//int(F[:-1]or 1)
 for p in sorted({m,p,7*p,{'D':365,'W':52}.get(F,0)}):
  if 1<p<=n/2:
   k=min(32,n//p)
   A=x[-k*p:].reshape(k,p)
   v=A.mean(1)
   A=A-v[:,None]-np.gradient(v)[:,None]*((r(p)+.5)/p-.5)
   if k>=4:
    M=np.median(A,0)
    L=5*np.median(abs(A-M),0)
    A=M+(A-M).clip(-L,L)
    L=abs(np.diff(A,axis=0)).mean(0)
    S*=((k*L+6*L.mean()+E)/((k+6)*L.mean()+E))[(r(n+H)-n)%p]**.5
   d=np.average(A,0,weights=2**(r(k)/12))
   d*=max(0,1-2*A.var(0).mean()/(k-1)/(d@d/p+E))
   x-=d[(t-n)%p]
   z+=d[j%p]
   P.append(p)
 x=np.interp(t,f,x[f])
 c=np.r_[0,x.cumsum()]
 w=3**r(9)
 O=t[:,None]+1
 W=np.minimum(w,O)
 A=(c[O]-c[O-W])/W
 Q=[]
 D=lambda l:abs(x[l:]-x[:-l]).mean()
 l=max(1,min(H,n//5))
 v=np.clip(2.5*(D(2*l)/(D(l)+E)-1),0,1)if n>10 else 1
 C=np.r_[0,x.clip(*T(x,[10,90])).cumsum()]
 A+=(1-v)*(w>=max(9,m))*((C[O]-C[O-W])/W-A)
 h=1
 while h<=H:
  J=j[h-1:2*h-1]
  k=min(h+h//3,max(1,n//4))
  F=f[f>=k][-768:]
  N=len(F)
  i=np.r_[F,n+J]
  o=np.r_[F-k+1,J*0+n]
  B=A[o-1]
  X=B[:,:-1]-B[:,1:]
  d=B[:,-1]+X@(v+(1-v)*np.exp(-.4*(h+h//3)/w[:-1]))
  for p in P:
   X=np.c_[X,(x[i-((i-o)//p+1)*p]-(c[o]-c[o-p])/p)*(o>=p)]
  Y=x[F]-d[:N]
  U=X[:N]
  R=1/(abs(Y)+(Y@Y/(N+1)+E)**.5)
  V=U.T*R
  G=V@U
  d+=X@np.linalg.solve(G+np.eye(len(G))*(R@Y**2*k/(N+1)+G.trace()*1e-8+E),V@Y)
  q=T((x[F]-d[:N])/S[F],r(1,10)*10)if N else r(9)*0.
  q+=(q-q[4])*min(.6,.5*k/(N+1)+v*max(0,h/k-1)**.5/3)
  Q.append(d[N:]+z[J]+q[:,None]*S[n+J])
  h*=2
 q=np.hstack(Q)
 if g:q=np.sinh(q.clip(-1,y[f].max()+1))*b
 u=2 if s<8.98e307 else 1
 return q.clip(0 if a else -u,u)*s
