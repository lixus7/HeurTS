from numpy import *
R=arange
def predict(y,H,m,freq):
 n=len(y)
 i=R(n)
 g=where(isfinite(y))[0]
 y=y[g]
 if (y==y[:1]).all():return full((9,H),y[:1].sum())
 s=abs(y).max()
 y=interp(i,g,y/s)
 a=abs(y).mean()
 L=y.min()<0
 y=arcsinh(y/a)
 p=0
 for k in m,{7:365}.get(m,7*m):
  d=y[n%k:].reshape(-1,k)[-28:]
  r=len(d)
  if r>1:
   u=d.mean(1)
   d=d-u[:,None]-R(k)*diff(u).mean()/k
   b=(d.mean(0)+median(d[-7:],0))/2
   b-=b.mean()
   q=b[R(-n,H)%k]*(1-2*d.var(0).mean()/((r-1)*b.var()+1e-15)).clip(0)
   y-=q[:n]
   p+=q[n:]
 y=interp(i,g,y[g])
 i+=1
 c=r_[0,cumsum(y)]
 w=minimum(i,3**R(8)[:,None])
 x=(c[i]-c[i-w])/w
 f=[]
 J=unique(clip(2**R(11),0,(g[-1]+1)//3))
 for l in J:
  t=g[g>=l]-l
  X=x.take(t,1)
  v=X.mean(1)
  X-=v[:,None]
  u=x[int(log(l+1)*.7)]
  z=y[t+l]-u[t]
  b=linalg.solve(X@X.T+eye(8)*(1+3*l)*(var(y)+1e-15),X@z)
  f.append(u[-1]+b@(x[:,-1]-v)+quantile(z-b@X,R(1,10)/10))
 F=array([interp(R(H)+1,J,q)for q in array(f).T])
 F.sort(0)
 M=1+.5*(s<1e308)
 return clip(sinh(clip(F+p,-11,11))*a,-M*L,M)*s
