import numpy as N
def predict(y,H,m,freq):
 A=N.arange;Q=N.quantile;n=len(y);I=A(n);J=I[N.isfinite(y)];F=A(H);y=y[J]
 if len(y)<2:return N.full((9,H),y.sum())
 s=abs(y).max()or 1;M=1+(s<8e307)
 x=N.interp(I,J,y/s)
 q=A(1,10)/10;l,b,u=Q(x,q[::4]);b+=.01
 g=n>50 and y.min()>=0 and u>1.5*l
 if g:x=N.arcsinh(x/b)
 f=F*0.
 d=dict(S=86400,T=1440,H=24,D=1).get(freq[-1:].upper(),0)//int(''.join(filter(str.isdigit,freq))or 1)
 P=sorted(p for p in {int(m),d,7*d,365*(freq=='D')}if 1<p<=n//2)
 Z=lambda p:x[n%p:].reshape(-1,p)[-32:]
 for p in P:
  z=Z(p);k=len(z)
  z=z-A(p)*(z[-1]-z[0]).mean()/p/(k-1)
  z-=N.median(z,1)[:,None]
  a=N.median(z,0)
  e=abs(z-a).mean()
  z=a+(z-a).clip(-3*e,3*e)
  z-=z.mean(1)[:,None]
  a=z.mean(0)
  a*=max(0,1-2*z.var(0).mean()/(k-1)/((a*a).mean()+1e-20))
  f+=a[F%p];x=N.interp(I,J,x[J]-a[(J-n)%p])
 for _ in A(4):
  z=x[-1536:];l=len(z);k=l*2//3
  if k<64:break
  a=z[:k]-z[:k].mean()
  j=abs(N.fft.rfft(a,k*8))[48:].argmax()+48
  t=N.exp(.785398j*j*A(n+H)/k)
  e=(t.conj()*(t[n-l:n-l+k]@a)*2/k).real
  if (z[k:]-e[n-l+k:n]).var()>=.85*z[k:].var():break
  x-=e[:n];f+=e[n:]
 c=N.r_[0,x.cumsum()]
 w=3**A(9)
 D=lambda k:abs(x[k:]-x[:-k]).mean()+1e-15
 l=min(n//4,H)
 G=(3.5-2.5*D(2*l)/D(l)).clip(0,1)*n/(n+60)if l else 0
 V=min(1,D(1)/D(min(n-1,12)))**2
 j=I[:,None]+1;r=N.minimum(j,w);w=w[:-1]
 u=N.diff((c[j]-c[j-r])/r)
 X=lambda i,h:N.array([*u[i-1].T,*[x[(i+(h-1)%p-p).clip(0)]-(c[i]-c[(i-p).clip(0)])/N.minimum(i,p)for p in P]]).T
 R=[]
 L=0
 while L<H:
  U=min(H,L*2+1)
  h=min((L+U+1)//2,(J[-1]+2)//3)
  j=J[J>=h][-1280:]
  d=N.minimum(j,h+13*j%(2*(h//3)+1)-h//3)
  i=j+1-d
  a=X(i,d)
  t=X(F[L:U]*0+n,F[L:U]+1)
  B=N.r_[1-(1-G+G*N.exp(-.4*h/w))*N.exp(-2*V/w),N.zeros(len(P))]
  e=x[j]-x[i-1]-a@B
  C=N.linalg.solve(a.T@a+N.eye(len(B))*(e@e*(h+3)/len(i)+1e-8),a.T@e)
  R.append(x[-1]+t@(B+C)+Q(e-a@C,q)[:,None]*(1+2/len(i)**.5))
  L=U
 r=N.hstack(R)
 p=min(P or[1])
 if n>=5*p:r+=(Q(Z(p),q,0)[:,F%p]-r)*G*.45*F/(F+p)
 r.sort(0)
 r+=f
 if g:r=b*N.sinh(r.clip(-10,10))
 return r.clip(0 if y.min()>=0 else -M,M)*s
