from numpy import *
def predict(y,H,m,freq):
 A=arange
 n=len(y)
 y=nan_to_num(y[fmax.accumulate(A(n)*isfinite(y))])
 s=abs(y).max()or 1
 y=arcsinh(y/s*8)
 l=fmin((n+1)//2,251)
 a=array([1,1,m,m,7*m])
 k=A(H)[:,None]//a*a+a+[0,3,0,m,0]
 t=A(-l,1)*n//l//2
 x=y[t-k.clip(0,n//2)[:,:,None]]
 z=x[:,:,:l]
 x-=z.mean(2)[:,:,None]
 b=y[t[:l]]
 r=(linalg.solve(z@z.mT+eye(5)*(b.var()*4+1e-9),z@(b-b[0])[:,None]).mT@x)[:,0]
 return sinh(clip(sort(b-r[:,:l])[:,A(1,10)*l//10].T+r[:,-1],y.min(),y.max()+.3*(s<1e308)))/8*s
