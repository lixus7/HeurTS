import numpy as n
def predict(y,H,m,freq):
 a=n.arange
 N=len(y)
 t=a(N)[y==y]
 if len(t)<2:return n.full((9,H),y[t].sum())
 s=n.sort(abs(y[t]))
 s=min(n.finfo('d').max,2*float(s[-2]))
 x=n.interp(a(N),t,y[t].clip(-s,s)/(s or 1))
 v=abs(x).mean()or 1
 x=n.arcsinh(x/v)
 c=n.r_[0,x.cumsum()]
 D=t[-1]//3 or 1
 r=[]
 h=1
 while h<=H:
  k=min(3*h-2,H)
  b=t[t>=min(k,D)][-1200:]
  l=len(b)
  j=n.r_[b,N+h-1:N+k]
  u=j-(h+j*.618034%1*(k-h+1)).astype(int).clip(1,D)
  u[l:]=N-1
  z=x[u]
  X=[((c[u+1]-c[(u+1-w).clip(0)])/(u+1).clip(1,w)-z)*min(1,N/w)for w in 2*3**a(8)]
  for p in m,m*7,24 if m==168 else 24*m:
   q=u-(u-j)%p
   for w in 0,1,2:
    X+=[x[n.where(q<0,u,q)]-z]
    q-=p
  B=n.array(X)
  W=A=B[:,:l]
  e=x[b]-z[:l]
  for _ in 1,0:
   f=z+e@W.T@n.linalg.inv(A@W.T+n.eye(17)*(e@e*(.006+(3+h/3)/l)+1e-9))@B
   E=x[b]-f[:l]
   if _:W=A/(.3+abs(E)/(abs(E).mean()+1e-9))
  r.extend((f[l:]+n.quantile(E,a(1,10)/10)[:,None]*(1+5/(l+20))).T)
  h=k+1
 return (n.sinh(n.array(r).T.clip(-10,10))*v).clip(-1*(x.min()<0),1)*s
