from numpy import *
def predict(y,H,m,freq):
 R=arange
 n=len(y)
 i=where(isfinite(y))[0]
 v=y[i]
 N=len(v)
 if all(v==v[:1]):return full((9,H),v[0] if N else 0.)
 s=abs(v).max()
 a=v.min()>=0
 x=interp(R(n),i,v/s)
 x[m:]+=(x[:-m]-x[m:])*isnan(y[m:])/2
 b=x.mean()+12/N if a else 2
 x=arcsinh(x/b)
 c=r_[0,x.cumsum()]
 Q=[]
 l=1
 while l<=H:
  k=minimum(l,1+N//6)
  t=r_[i[i>=2*k-1][-1280:],n+l-1+R(l)]
  d=where(t<n,k+(k*(t*.618%1)).astype(int),t-n+1)
  j=t-d+1
  def A(w):return (c[j]-c[maximum(0,j-w)])/minimum(w,j)
  u=A(k+1)
  X=[A(w) for w in(1,2,4,12,36,108,324,n)]
  for p in m,7*m if m%7 else m//7 if m>7 else 365:
   f=j-1-(-d)%p
   X+=[where(f>=d,x[j-1]+x[f%n]-x[(f-d)%n],u)]
   for _ in R(5):
    X+=[where(f<0,u,x[f%n])]
    f-=p
  X=(array(X)-u).T
  B=X[:-l]
  z=x[t[:-l]]-u[:-l]
  w=linalg.solve(B.T@B+eye(20)*(z@z/len(z)*(6+k)+1e-9),B.T@z)
  Q+=[u[-l:]+X[-l:]@w+quantile((z-B@w)*(1+6/(len(z)+12)),R(1,10)/10)[:,None]]
  l*=2
 e=2-(s>8e307)
 return clip(sinh(hstack(Q)[:,:H].clip(-9,9))*b,0 if a else -e,e)*s
