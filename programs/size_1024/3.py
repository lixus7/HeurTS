import numpy as n
def predict(y,H,m,freq):
 A=n.arange;N=len(y);t=A(N);a=y==y
 if not a.any():return n.zeros((9,H))
 y=y[a];v=abs(y).max() or 1
 y=n.interp(t,t[a],y/v)
 w=2-(v>8e307);u=y.min()<0
 r=0 if u else y.mean()+(30/N)**2
 if r:y=n.arcsinh(y/r)
 h=A(H)
 s=h*0.
 P=m,7*m
 for p in P:
  k=min(24,N//p)
  if k>2:
   x=y[-k*p:].reshape(k,p)
   x=x-(x[-1]-x[0]).mean()*A(p)/p/(k-1)
   x-=x.mean(1)[:,None]
   b=(x.mean(0)+n.median(x,0))/2
   b*=max(0,1-2*x.var(0).sum()/k/(b@b+1e-20))
   y-=b[(t-N)%p];s+=b[h%p]
 c=n.r_[0,y.cumsum()]
 X=[(c[t+1]-c[i])/(t+1-i)-y for j in 3**A(1,7) for i in [(t+1-j).clip(0)]]
 R=n.tile(s+y[-1],(9,1))
 j=0
 while j<H:
  l=min(j*7//5+1,H);k=min((j+l+1)//2,N//3)
  D=n.array(X+[y[(t-(-k%p)).clip(0)]-y for p in P])[:,:N-k];d=y[k:]-y[:N-k]
  b=n.linalg.solve(D@D.T+n.eye(8)*(5*k/N*(d@d)+1e-8),D@d)
  R[:,j:l]+=n.quantile(d-b@D,A(1,10)/10)[:,None]+b[:6]@[x[-1] for x in X]+b[6:]@[y[(h[j:l]%p-p).clip(-N)]-y[-1] for p in P]
  j=l
 if r:R=r*n.sinh(R.clip(0,20))
 return R.clip(-w*u,w)*v
