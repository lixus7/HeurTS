from numpy import *
def predict(y,H,m,freq):
 n=len(y)
 I=arange(n)
 F=arange(H)
 Q=arange(1,10)/10
 J=I[isfinite(y)]
 if len(J)<2 or all(y[J]==y[J[0]]):return full((9,H),y[J[0]] if len(J) else 0.)
 A=max(abs(y[J]))
 x=interp(I,J,y[J]/A)
 a,b,c=quantile(x,[.1,.6,.95])
 s=maximum(b,1e-100) if b>0 and n>60 and min(x)>=0 and c>1.5*a else 0
 if s:x=arcsinh(x/s)
 t=F*0.
 f=freq.upper().replace('MIN','T').split('-')[0]
 d={'S':3600,'T':1440,'H':24,'D':7,'W':52,'M':12,'Q':4}.get(f[-1],1)//(int(f[:-1]) if f[:-1].isdigit() else 1)
 P=[]
 r=0
 def smooth(e):return (roll(e,1,-1)+roll(e,-1,-1)+e)/3
 for p in sorted({m,d,365 if d==7 else 7*d if f[-1] in "TH" else 1}):
  if p<2 or n<2*p:continue
  k=minimum(n//p,36)
  z=x[-k*p:].reshape(k,p)
  h=median(z,1)[:,None]
  e=z-h
  u=median(e,0)
  if len(J)<n:
   a=~isfinite(y[-k*p:]).reshape(k,p)
   z[a]=(u+h)[a]
  v=abs(z-h-u)
  g=median(v,0)
  b=5*(smooth(g)+mean(g)*.4)
  if k>3 and mean(v>b)<.1:
   b=where((v>b).ravel()[::-1].cumprod()[::-1].reshape(k,p),v,b)
   z[:]=h+u+clip(z-h-u,-b,b)
   z=h+u+clip(z-h-u,-.75*b,.75*b)
  w=.92**arange(k-1,-1,-1)[:,None]
  w/=sum(w)
  h=z.mean(1)
  e=z-h[:,None]-gradient(h)[:,None]*((arange(p)+.5)/p-.5)
  def add(f):
   q=w.T@f
   return q[0]*maximum(0,1-2*k/(k-1)*sum((w*(f-q))**2)/(sum(q*q)+1e-30))
  j=smooth(e) if p>6 else e
  B=add(j)+add(e-j)
  x-=B[(I-n)%p]
  t+=B[F%p]
  P.append(p)
  if not r or p==d:r=p
 if n>200:
  z=x[-1536:]
  k=len(z)//3*2
  j=arange(len(z)+H)
  e=z-convolve(pad(z,k//20,'edge'),ones(k//20*2+1)/(k//20*2+1),'valid')
  b=.85*linalg.norm(e[k:])
  f=j*0.
  B=None
  S=[]
  for _ in range(6):
   a=abs(fft.rfft(e[:k]-f[:k],4096))
   i=argmax(a[16384//k:-1])+16384//k
   if a[i]**2<=.014*k*((e[:k]-f[:k])**2).sum():break
   u,v,w=a[i-1:i+2]
   q=exp(2j*pi/4096*(i+.5*(w-u)/maximum(2*v-u-w,abs(w-u)+1e-30))*j)
   S.extend([q.real,q.imag])
   f+=(q*(q[:k].conj()@(e[:k]-f[:k]))).real*2/k
   l=linalg.norm(e[k:]-f[k:len(z)])
   if l<b:b=l;B=array(S)
  if B is not None:
   B=linalg.lstsq(B[:,:len(z)].T,e,.01)[0]@B
   x[-len(z):]-=B[:-H]
   t+=B[-H:]
 def D(i):return mean(abs(x[i:]-x[:-i]))+1e-15
 l=clip(H,1,n//4)
 o=clip((D(2*l)/D(l)-1)*2.5,0,1) if n>8 else 1
 o+=.6*(1-o)*exp(-n/100)
 a=minimum(D(1)/D(minimum(12,n-1)),1)
 W=3**arange(ceil(log(n)/log(3)),dtype=int)
 w=r_[W,n][:,None]
 c=(w>=maximum(r,9))*(n+1)
 M=median(x)
 b=median(abs(x-M))*(2+8*o)
 C=r_[0,x.cumsum()]
 p=maximum(9,r)
 h=median(pad(x,(-n%p,0),'edge').reshape(-1,p),1).repeat(p)[-n:]
 g=median(abs(x-h))*(1.6+6*o)
 G=r_[0,(clip(h,M-b,M+b)+clip(x-h,-g,g)).cumsum()]
 r=r or 1
 k=minimum(n//r,28)
 z=x[-k*r:].reshape(k,r)
 g=smooth(mean(abs(z-median(z,0)),0)) if k>3 else zeros(r)
 b=mean(g)*6/k+1e-15
 V=(g+b)/(mean(g)+b)
 T=quantile(vstack([z,roll(z,1,1),roll(z,-1,1)]),Q,axis=0)
 E=r_[C,G]
 volatility=clip((mean(abs(diff(x[-64:])))+1e-15)/D(1),.4,2.5)
 a=(1-a**(2*sqrt(W))/(1+o*(W-1)))[:,None]
 sample=linspace(0,1,384)**.8
 l=maximum(n//4,1)
 trend=o*exp(-n/160)*(mean(x[-l:])-mean(x[:l]))/(n-l)
 R=empty((9,H))
 L=0
 while L<H:
  U=minimum(H,2*L+1)
  H1=(L+U+1)//2
  h=minimum(H1,maximum(n//3,1))
  i=J[J>=h][-384*h:]
  if len(i)>384:i=i[((len(i)-1)*sample).astype(int)]
  N=len(i)
  j=r_[i-h+1,full(U-L,n)]
  u=r_[i,n+F[L:U]]
  g=(E[c+j]-E[c+maximum(0,j-w)])/minimum(j,w)
  X=vstack([g[:-1]-g[1:]]+[(j>=p)*(x[j-p+(u-j)%p]-(C[j]-C[j-p])/p) for p in P])
  f=g[-1]+sum((o+(1-o)*exp(-(u-j+1)/2.5/w[:-1]))*a*X[:len(W)],0)
  e=x[i]-f[:N]
  Z=X[:,:N]
  if N>10:
   D1=Z/(1+abs(e)/(2*mean(abs(e))+1e-15))
   v=linalg.solve(D1@Z.T+eye(len(Z))*(3*h*mean(e*e)+1e-9*sum(Z*Z)+1e-24),D1@e)
   f+=v@X
   e=(e-v@Z)/V[(i-n)%r]
  else:e=diff(x);h=1
  q=interp(Q*(len(e)-1),arange(len(e)),sort(e))
  d=H1/(H1+N/8)
  q=q[:,None]
  j=F[L:U]%r
  l=F[L:U]+1
  B=f[N:]+V[j]*(q[4]*(1-d)+(q-q[4])*(1+.5/sqrt(k))*volatility**(16/(32+l))*(1-o+o*sqrt(minimum(l/h,4))))
  a1=.38*(1-o)*h/(h+6)*clip((k-4)/8,0,1)
  R[:,L:U]=(1-a1)*B+a1*T[:,j]+trend*d*l/(1+l/n)
  L=U
 R+=t
 if s:R=s*sinh(clip(R,-250,250))
 b=1.797e308/maximum(A,6e307)
 return clip(R,0 if min(y[J])>=0 else -b,b)*A
