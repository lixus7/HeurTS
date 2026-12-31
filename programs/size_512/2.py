from numpy import*
@errstate(all='ignore')
def predict(y,H,m,freq):
 s=nanquantile(r_[abs(y[y!=0]),0],.7)or 1
 y=arcsinh(clip(y/s,-9,9))
 y[y!=y]=nanmedian(r_[y,y,0])
 N=len(y)
 p=[]
 h=1
 while h<=H:
  t=arange(N+2*h-1)
  d=h+abs(t-N+1)%h
  i=t-d
  j=-d%m
  X=array([i**0]+[y[maximum(0,i-k)]for k in(0,1,3,9,-d%(7*m),j,j+m,j+2*m)])
  A=X[:,:N]
  b=linalg.solve(A@A.T+(E:=eye(9)*.3),A@y+E[1])
  p+=[b@X[:,-h:]+quantile(y-b@A,c_[.1:1:.1])]
  h*=2
 return nan_to_num(sinh(hstack(p)[:,:H].clip(y.min(),y.max()))*s)
