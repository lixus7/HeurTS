from numpy import *
def predict(y,H,m,freq):
 r=arange;n=len(y);i=r(n);h=r(H);q=r(1,10)/10
 v=isfinite(y)
 if not v.any():return zeros((9,H))
 a=max(abs(y[v])) or 1
 y=interp(i,i[v],y[v]/a)
 if not ptp(y):return full((9,H),a*y[0])
 l,c,u=quantile(y,q[::4])
 N=min(y)>=0
 g=N and u>1.5*l and n>48
 if g:
  c=max([c,u/8,1e-10])
  y=arcsinh(y/c)
 l,u=quantile(y,[.05,.95])
 if u>l:y=y.clip(4*l-3*u,4*u-3*l)
 s=zeros(n+H);P=[];R=0
 M={'H':24,'D':7,'5T':288,'15T':96,'M':12,'Q':4}.get(freq,m)
 for p in sorted({m,M,365 if freq=='D' else 7*M if M>12 else M}):
  k=min([n//p,32])
  if p>1 and k>1:
   P.append(p)
   x=(y-s[:n])[-p*k:].reshape(k,p)
   l=x.mean(1)[:,None]
   x-=l+gradient(l,axis=0)*((r(p)+.5)/p-.5)
   t=median(x,0)
   b=4*median(abs(x-t))
   if b:x=t+(x-t).clip(-b,b)
   t=average(x,0,r(k)+k/2)
   e=max([0,1-2*x.var(0).sum()/(k-1)/(t@t+1e-20)])
   s+=e*t[r(-n,H)%p]
   R+=e/k
 y=interp(i,i[v],(y-s[:n])[v])
 w=3**r(10)[:,None];C=r_[0,cumsum(y)]
 X=diff((C[1:]-C[maximum(0,i+1-w)])/minimum(i+1,w),axis=0)
 A=lambda d:abs(y[d:]-y[:-d]).mean()
 d=max([1,min([H,n//8])])
 U=clip(3*A(2*d)/(A(d)+1e-12)-3,0,1) if n>3 else 1
 k=min([32,n//M])
 V=ones(n+H)
 if k>=5:
  T=y[-k*M:].reshape(k,M)
  u=abs(T-median(T,0)).mean(0)+1e-10
  V=sqrt(4+k*u[r(-n,H)%M]/u.mean())
 F=array([*repeat(X[:,[-1]],H,1),*[y[h%p-p]-y[-1] for p in P]])
 Q=[];j=0
 while j<H:
  I=h[j:2*j+1]
  d=min([I[-1]+1,max([1,n//4])])
  t=i[d:][v[d:]][-640-2*d:]
  if not t.size:t=i[d:]
  D=d-t*377//233%((d+1)//2)
  o=t-D
  x=array([*X[:,o],*[y[maximum(0,o+(D-1)%p-p+1)]-y[o] for p in P]])
  B=zeros(len(x));B[:9]=(1-exp(-.3*d/w[:-1,0]))*(1-U)
  z=y[t]-y[o]
  e=z-B@x
  G=eye(len(x))*(4*d*mean(e**2)+1e-8)
  S=lambda W:B+linalg.solve(W@x.T+G,W@e)
  E=abs(z-S(x)@x)
  b=S(x/(.5+E/(E.mean()+1e-10)))
  Q.append(y[-1]+b@F[:,I]+quantile((z-b@x)/V[t],q)[:,None]*(1+R)*V[n+I])
  j+=len(I)
 Q=hstack(Q)
 if k>=5:Q+=(quantile(T,q,axis=0)[:,h%M]-Q)*.45*(1-U)*(h+1)/(h+M)
 Q+=s[n:]
 Q.sort(0)
 if g:Q=c*sinh(Q.clip(0,25))
 B=1.79e308/max([8.95e307,a])
 return Q.clip(0 if N else -B,B)*a
