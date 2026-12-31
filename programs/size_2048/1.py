from numpy import *
from scipy.ndimage import uniform_filter1d as F
@errstate(all='ignore')
def predict(y,H,m,freq):
 T=arange
 n=len(y)
 i=T(n)
 j=i[isfinite(y)]
 s=abs(y[j]).max(initial=0)
 if not s:return zeros((9,H))
 y=interp(i,j,y[j]/s)
 a=y.min()>=0
 b=a and n>60 and y.min()<.65
 if b:
  z=maximum(median(y),y.mean()/3)
  y=arcsinh(y/z)
 M=y.max()
 t=T(-n,H)
 f=t*0.
 P=[]
 for p in unique([m,m*7,{'H':24,'D':7}.get(freq,1)]):
  k=min([32,n//p])
  if p<2 or k<2:continue
  P+=[p]
  x=(y-F(y,p))[-k*p:].reshape(k,p)
  v=median(x,0)
  d=median(abs(x-v),0)*5
  if k>4:x=v+clip(x-v,-d,d)
  l=F(x,p//16*2+1,mode='wrap')
  for r in l,x-l:
   u=r.mean(0)
   w=u[t%p]*maximum(0,1-1.7*r.var(0).sum()/((k-1)*(u@u)+1e-24))
   y-=w[:n]
   f+=w
 l=min([512,n//3])
 if l>64:
  x=(y-F(y,31))[-3*l:]
  for _ in range(6):
   r=fft.rfft(x[:-l],8192)
   h=abs(r).argmax()
   w=(exp(2j*pi*h*(t+3*l)/8192)*r[h]/l).real
   v=x[-l:]
   if mean((v-w[n-l:n])**2)>=.85*mean(v*v):break
   x-=w[n-3*l:n]
   y-=w[:n]
   f+=w
 y=interp(i,j,y[j])
 def d(h):return mean(abs(y[h:]-y[:-h]))
 l=min([H,n//4])
 g=clip((d(2*l)/(d(l)+1e-15)-1)*2.5,0,1) if n>40 else .8
 c=r_[0,y.cumsum()]
 W=3**T(9)[:,None]
 def X(i,w,c=c):return(c[i]-c[maximum(i-w,0)])/minimum(w,i)
 V=X(i+1,W)
 v=median(y)
 d=(1.6+5*g)*median(abs(y-v))
 c=r_[0,clip(y,v-d,v+d).cumsum()]
 D=diff(where(W>m*2,X(i+1,W,c),V),axis=0)
 h=1
 U=T(1,10)/10
 A=[]
 while h<=H:
  e=min([H+1,2*h])
  q=min([(e+h-1)//2,j[-1]//3])
  J=j[j>=q][-1024:]
  o=J-q
  def B(i,h):return vstack([D[:,i]]+[y[maximum(0,i-(-h%p))]-X(i+1,p) for p in P])
  L=B(o,q)
  u=r_[(1-g)*(1-exp(-q/(2.5*W[:-1,0]))),zeros(len(P))]
  r=y[J]-y[o]
  C=L@L.T
  u+=linalg.solve(C+eye(len(u))*(q*3*mean(r*r)+1e-10*trace(C)+1e-24),L@(r-u@L))
  Q=quantile(r-u@L,U)
  A+=[y[-1]+u@B(full(e-h,n-1),T(h,e))+Q[:,None]]
  h=e
 R=hstack(A)
 p=(P or [1])[0]
 k=min([32,n//p])
 h=t[n:]
 if k>4:R+=(quantile(y[-k*p:].reshape(k,p),U,0)[:,h%p]-R)*(1-g)*k/(k+32)*h/(h+p)
 R=clip(R+f[n:],0 if a else -1.3,M+.3)
 return sort(nan_to_num((sinh(R)*z if b else R)*s),0)
