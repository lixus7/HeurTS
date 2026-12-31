from numpy import *
def predict(y,H,m,freq):
 A=arange;M=median;C=clip;Q=A(1,10)/10
 i=flatnonzero(isfinite(y))
 a=y[i]
 if not i.size or all(a==a[0]):return full((9,H),a[0] if i.size else 0.)
 h=A(H)+len(y)-i[-1]
 i=i-i[0]
 n=i[-1]+1
 s=abs(a).max()
 a=a/s
 l,b,u=sort(a)[(array([.05,.5,.95])*len(a)).astype(int)]
 pos=a.min()>=0
 g=len(i)>60 and pos and u>1.5*l and maximum(maximum(b,u/5),1e-60)
 if g:a=arcsinh(a/g)
 x=interp(A(n),i,a)
 z=zeros((9,H))
 f=freq.upper().replace('MIN','T')
 d={'H':24,'D':1,'T':1440,'S':86400}.get(f[-1:],0)//(int(f[:-1]) if f[:-1].isdigit() else 1)
 P=[]
 for p in sorted({int(m),d,7*d,365*(d==1)}):
  if p<2:continue
  k=minimum(n//p,36)
  if k<2:continue
  P.append(p)
  v=x[-k*p:].reshape(k,p)
  t=v.mean(1)
  r=v-t[:,None]-gradient(t)[:,None]*linspace(-.5,.5,p)
  if k>3:
   e=r-M(r,0)
   f=4*(M(abs(e),0)+M(abs(e)))
   j=e-C(e,-f,f)
   if mean(j!=0)<.1:
    j.ravel()[maximum.accumulate((j.ravel()==0)[::-1])[::-1]==0]=0
    v-=j
    r-=j
  w=.92**A(k)[::-1]
  w/=w.sum()
  def B(r):
   b=w@r
   return b*maximum(0,1-2*(w@w)/(1-w@w)*(w@mean((r-b)**2,1))/(mean(b*b)+1e-24))
  t=(roll(r,1,1)+r+roll(r,-1,1))/3
  b=B(t)+B(r-t)
  x-=b[A(-n,0)%p]
  z+=b[(h-1)%p]
  if len(i)<n:x=interp(A(n),i,x[i])
 if n>=120:
  l=minimum(n//3,512)
  r=x[-3*l:]
  r=r-convolve(pad(r,32,mode='edge'),ones(65)/65,'valid')
  a=A(3*l+h[-1])
  def wave(y):
   k=len(y)
   f=abs(fft.rfft(y,8192))
   b=argmax(f[32:])+32
   if 32<b<4096:b+=.5*(f[b+1]-f[b-1])/(2*f[b]-f[b+1]-f[b-1]+1e-18)
   v=exp((2j*pi*b/8192)*a)
   return 2*(v*(y@v[:k].conj())/k).real,b
  for _ in range(4):
   e=r[-l:]
   v,b=wave(r[:2*l])
   if mean((e-v[2*l:3*l])**2)>=.85*mean(e*e):break
   v,t=wave(r)
   if abs(b-t)*l>2048:break
   r-=v[:3*l]
   x[-3*l:]-=v[:3*l]
   z+=v[3*l+h-1]
 D=lambda l:mean(abs(x[l:]-x[:-l]))
 l=maximum(1,minimum(n//4,H))
 B=D(2*l)/(D(l)+1e-12) if n>4 else 1.4
 R=C(2.5*(B-1),0,1)
 R+=(1-R)*60/(n+60)
 N=C(1-(D(1)/(D(minimum(16,n-1))+1e-12))**2,0,1)
 p=d if d in P else min(P or [1])
 k=minimum(n//p,28 if p>1 else 256)
 r=x[-k*p:].reshape(k,p)
 e=abs(r-M(r,0)).mean(0)
 v=(2*e+roll(e,1)+roll(e,-1))/4
 V=1+(k>=4)*(v/(v.mean()+1e-14)-1)*k/(k+6)
 c=M(r[:k//2],0)
 if p>=24:r=vstack([r,roll(r,1,1),roll(r,-1,1)])
 q=sort(r,0)[(Q*len(r)).astype(int)]
 b=M(x)
 a=repeat(M(pad(x,(-n%p,0),'edge').reshape(-1,p),1),p)[-n:]
 u=M(abs(a-b))*2/(1.1-R)
 j=M(abs(x-a))*1.6/(1.1-R)
 S=array([r_[0,y.cumsum()] for y in (x,C(a,b-u,b+u)+C(x-a,-j,j))])
 W=3**A(10)
 w=W[:-1]
 J=(W>maximum(8,p))*1
 Z=z[4].copy()
 U=floor(log(h)/log(3))
 for j in unique(U):
  I=U==j
  L=minimum(int(mean(h[I])),maximum(n//3,1))
  t=i[i>=L]
  K=minimum(len(t),448)
  t=t[::-1][A(K)+((len(t)-K)*linspace(0,1,K)**2).astype(int)]
  o=r_[t-L+1,full(I.sum(),n)]
  a=o[:,None]
  X=(S[J,a]-S[J,maximum(a-W,0)])/minimum(a,W)
  F=-diff(X)
  Y=X[:,-1]
  Hs=r_[full(K,L),h[I]][:,None]
  Y+=(F*((R+(1-R)*exp(-Hs/(2.5*w)))*(1-(1-N)/w))).sum(1)
  r=argmin(abs(w-maximum(3,l/2)))
  Y+=C((B-1.4)*1.5,0,1)*(X[:,r]-X[:,r+1])/w[r]*minimum(Hs[:,0],l)
  F=column_stack([F]+[(o>=r)*(x[maximum(0,o-r+(Hs[:,0]-1)%r)]-X[:,argmin(abs(W-r))]) for r in P])
  T=F[:K]
  E=x[t]-Y[:K]
  G=T.T/(1+abs(E)/(mean(abs(E))+1e-12))
  Y+=F@linalg.solve(G@T+eye(T.shape[1])*(E@E*(L/n+4/K)+1e-9*(T*T).sum()+1e-24),G@E)
  D=x[t]-Y[:K]
  j=(t-n)%p
  E=interp(Q,linspace(0,1,K),sort(D/V[j]))
  a=(h[I]-1)%p
  y=Y[K:]+V[a]*(E[4]+(E[:,None]-E[4])*(1+1.5/sqrt(K))*(h[I]/L)**(.4*R))
  I2=t>=n-k*p//2
  b=C(2*log((sum(abs(D[I2]))+1e-12)/(sum(abs((x[t]-c[j])[I2]))+1e-12))+.4,0,.8)
  b=b*(k>=5)*(1-R)*h[I]/(h[I]+p/2)
  z[:,I]+=y*(1-b)+q[:,a]*b
 if n<250:
  a,b,d=indices((3,3,3)).reshape(3,-1)
  d=1-.06*d
  l=x[0];r=e=0
  for t in x[1:]:
   r=r*d
   u=t-l-r
   e=e+abs(u)
   l=l+r+(.2+.4*a)*u
   r+=.04*b*b*u
  w=(e/(e.mean()+1e-24)+.05)**-8
  z+=minimum(.4,(250-n)/250)*(Z+(l+r*cumsum(d**A(1,h[-1]+1)[:,None],0)[-H:])@w/w.sum()-z[4])
 if g:z=g*sinh(C(z,-60,60))
 with errstate(over='ignore'):return nan_to_num(z.clip(0 if pos else -3,3)*s)
