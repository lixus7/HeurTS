import numpy as np
@np.errstate(all="ignore")
def predict(y,H,m,freq):
 r=np.arange
 a=abs
 M=np.median
 C=np.clip
 Q=np.quantile
 q=r(1,10)/10
 n=len(y)
 m=int(m)
 j,=np.where(np.isfinite(y))
 F=np.zeros((9,H))
 if not len(j):return F
 u=y[j]
 if u.min()==u.max():return F+u[0]
 s=a(u).max()
 u=u/s
 b,d,e=Q(u,[.05,.5,.95])
 g=u.min()>=0
 l=g and n>64 and e>1.5*b
 if l:
  d=max(d,e/8,1e-20)
  u=np.arcsinh(u/d)
 t=r(n+H)-n
 y=np.interp(r(n),j,u)
 f=freq.upper().replace('MIN','T')
 v=f.lstrip('0123456789')
 p=max(1,dict(H=24,T=1440,S=86400,D=7,W=52,M=12,Q=4).get(v[:1],m)//int(f[:len(f)-len(v)] or 1))
 o=7*p if v in ('H','T','S') else 365 if v=='D' else 1
 z=0
 for k in sorted({p,m,o}):
  if k<2 or n<2*k:continue
  c=min(40,n//k)
  X=y[-k*c:].reshape(c,k)
  B=X.mean(1)
  X=X-B[:,None]-np.gradient(B)[:,None]*((r(k)+.5)/k-.5)
  if c>3:
   D=M(X,0)
   E=a(X-D)
   L=6*(M(E,0)+M(E)/2)
   if (E>L).mean()<.1:
    A=X-D-C(X-D,-L,L)
    X-=A
    A.ravel()[np.flatnonzero(A==0)[-1]:]=0
    y[-k*c:]-=A.ravel()
  w=.9**r(c)[::-1,None]
  w/=w.sum()
  P=0
  S=sum(np.roll(X,i,1) for i in range(-2,3))/5
  for A in S,X-S:
   T=w.T@A
   P+=T[0]*max(0,1-2*((w*(A-T))**2).sum()/(1-(w*w).sum())/((T*T).sum()+1e-30))
  U=P[t%k]
  y-=U[:n]
  z+=U[n:]
  if len(j)<n:y=np.interp(r(n),j,y[j])
 R=min(n,1200)
 if R>120:
  def detrend(x):
   return x-np.convolve(np.pad(x,40,'edge'),np.ones(81)/81,'valid')
  A=y[-R:]
  I=r(R+H)
  def fit(N,K):
   V=[]
   Y=detrend(A[:N])
   L=1<<(6*N).bit_length()
   for i in range(K*(1+(N==R))):
    if i>=K:Y+=V.pop(0)[:N]
    D=np.fft.rfft(Y,L)
    k=a(D[L*4//N:]).argmax()+L*4//N
    if i and N<R and a(D[k])**2<=.01*N*(Y@Y):break
    U=((1+(2*k<L))*D[k]/N*np.exp(2j*np.pi*k*I/L)).real
    Y-=U[:N]
    V.append(U)
   return np.cumsum(V,0)
  N=R*2//3
  E=detrend(A)[N:]
  D=a(fit(N,6)[:,N:R]-E).mean(1)
  if D.min()<.88*a(E).mean():
   U=fit(R,D.argmin()+1)[-1]
   y[-R:]-=U[:R]
   z+=U[R:]
 D=lambda h:a(y[h:]-y[:-h]).mean()+1e-20
 h=max(1,min(H,n//6))
 G=C(((D(2*h)+D(2*h+1))/(D(h)+D(h+1))-1)*2.5,0,1) if n>5 else 1
 G=max(G,1-n/100)
 N=min(1,D(1)/D(min(n-1,12)),n/40)**2
 k=max(3,min(p,n//4))
 B=np.repeat(M(np.pad(y,((-n)%k,0),'edge').reshape(-1,k),1),k)[-n:]
 def cut(x,r):
  b=M(x)
  l=r*M(a(x-b))
  return C(x,b-l,b+l)
 Z=G*y+(1-G)*(cut(B,2.2)+cut(y-B,1.5))
 W=3**r(10)
 W=np.append(W[W<n],n)
 K=np.array([k for k in {p,o,m} if 1<k<=n//3],int)
 i=r(1,n+1)
 def avg(x,w):
  S=x.cumsum()
  A=np.empty((len(w),n))
  for b,k in zip(A,w):
   b[:k]=S[:k]/i[:k]
   b[k:]=(S[k:]-S[:-k])/k
  return A.T
 h=W.searchsorted(max(9,k))
 A=np.hstack((avg(y,W[:h]),avg(Z,W[h:])))
 X=-np.diff(A)
 B=A[:,-1]
 Y=avg(y,K)
 def features(i,h):
  return np.hstack((X[i],y[(i[:,None]-(-h[:,None]%K)).clip(0)]-Y[i]))
 k=p if n>=5*p else 1
 c=min(28,n//k)
 A=y[-k*c:].reshape(c,k)
 Z=a(A[c//2:]-M(A[:c//2],0)).mean()+1e-20
 if k>=24:A=np.vstack((A,np.roll(A,1,1),np.roll(A,-1,1)))
 D1=D(1)
 x=q*(len(A)-1)
 h=x.astype(int)
 A=np.sort(A,0)
 D=A[h]+(x-h)[:,None]*(A[h+1]-A[h])
 S=a(A-D[4]).mean(0)
 S=1+c/(c+5)*(S-S.mean())/(S.mean()+1e-20)
 v=C(a(np.diff(y[-max(p,32):])).mean()/D1,.3,3)-1
 h=1
 while h<=H:
  J=r(h,min(2*h,H+1))
  T=j[j>=min(2*h,(j[-1]+1)//2,j[max(1,len(j)-250)])][::-1]
  x=r(min(len(T),512))
  T=T[(x*max(1,min(len(T)/512,h/31))).astype(int)]
  O=np.minimum(J[(x*.618%1*len(J)).astype(int)],np.minimum(T,n//3+1))
  I=T-O
  V=features(np.append(I,J*0+n-1),np.append(O,J))
  V,U=V[:len(T)],V[len(T):]
  P=np.append((G+(1-G)*np.exp(-J.mean()/(2.5*W[:-1])))*(1-N/W[:-1])*(1-(1-G)*W[:-1]/n),K*0.)
  E=y[T]-B[I]-V@P
  Wt=V.T/(.5+a(E)/(a(E).mean()+1e-20))
  R=Wt@V
  P+=np.linalg.solve(R+np.eye(len(P))*((E@E+R.trace())*min(1,2*h/(T[0]-T[-1]+1))+1e-20),Wt@E)
  E=y[T]-B[I]-V@P
  L=C(.4+1.5*(a(E).mean()/Z-1),0,.8)*(1-G)
  A=np.interp(q*x[-1],x,np.sort(E/S[(T-n)%k]/O**(G/2)))[:,None]*J**(G/2)
  b=J-1
  F[:,b]=(1-L)*(B[-1]+U@P+A[4]+(A-A[4])*S[b%k]*(1+min(.2,2/c)+.5*v*np.exp(-J/max(32,p))))+L*D[:,b%k]
  h*=2
 F+=z
 if l:F=d*np.sinh(C(F,-50,50))
 return np.nan_to_num(F.clip(0 if g else -2,2)*s)
