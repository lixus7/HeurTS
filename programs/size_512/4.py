from numpy import *
def predict(y,H,m,freq):
 j=sum(y==y)//2;c=sort(y)[j];y=y-c;s=sort(abs(y))[j]or 1
 y=asinh(nan_to_num(y/s))
 t,k,r=y[-1024:],1,[]
 while k<=H:
  i=arange(-len(t),k);h=k+minimum(i,i*k*377//610)%k;i[-k:]+=k-1
  a=y[maximum(i-[h,h+1,h+3,h+8,*[-(-h//p)*p for p in(m,2*m,7*m)]],-len(y))].T
  x=a[:-k];a-=x.mean(0)
  b=linalg.solve(x.T@x+eye(7)*(t@t*.03+1e-4),x.T@t)
  r+=[*a[-k:]@b[:,None]+quantile(t-x@b,arange(1,10)/10)]
  k*=2
 return nan_to_num(c+s*sinh(array(r[:H]).T.clip(y.min(),y.max())))
