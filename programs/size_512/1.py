from numpy import*
def predict(y,H,m,freq):
 M=minimum
 r=arange
 l=len(y)
 y=nan_to_num(y[maximum.accumulate((y==y)*r(l))])
 s=abs(y).max()or 1
 y=arcsinh(y/s*5)
 h=r(H)
 k=~h%m
 i=r(81)[:l//2+2]
 x=y[~M(l-1,c_[h*0,h*0+1,h,k,k+m,k+m*2,~h%(m*7)][:,:,None]+(i+(i>0)*M(h,l//3//m*m+h%m)[:,None,None]))]
 b=y[-i[1:]]
 z=x[:,:,1:]
 a=z-z.mean(2)[:,:,None]
 w=linalg.solve(a@a.mT+eye(7)*(b.var()*3+1e-9),a@b[:,None])
 return s*(sinh(quantile(b+(w.mT@(x[:,:,:1]-z))[:,0],r(1,10)/10,1)).clip(-5*any(y<0),5+(s<1e308))/5)
