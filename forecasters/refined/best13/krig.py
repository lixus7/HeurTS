# Z 八份共同的余项做法，照 Z3 改成 NumPy、任意长度：
# 相邻等长块的均值差多少（Allan 方差）→ 配出协方差 → 用一组尾部均值直接算每一步的最优线性预测
import numpy as np
from functools import lru_cache
@lru_cache(64)
def tab(n,T,W0=None):
    s=[1]
    while s[-1]*2<=n//5:s.append(s[-1]*2)
    if n//3>1.4*s[-1]:s.append(n//3)
    s=np.array(s);W=[1]
    while W[-1]*3<=max(1,n*2//5):W.append(W[-1]*3)
    W=np.array(W0 if W0 else W+([n] if W[-1]<n else []));L=np.arange(max(2*n,n+T)+2.);tau=[t for t in(2.,8.,32.,128.,512.,2048.) if t<=max(2,n/5)]
    C=np.array([(L==0)*1.]+[np.exp(-L/t) for t in tau]+[(1+L/t)*np.exp(-L/t) for t in tau]+[-.5*L]);P=np.c_[np.zeros(len(C)),np.cumsum(C,1)];v=np.c_[np.zeros(len(C)),np.cumsum(2*P[:,1:]-C[:,:1],1)]
    A=((4*v[:,s]-v[:,2*s])/(2*s*s)).T;I,J=W[:,None],W[None];K=(v[:,I]+v[:,J]-v[:,abs(I-J)])/(2*I*J);h=np.arange(1,T+1);X=(P[:,h+W[:,None]]-P[:,None,h])/W[:,None]
    Kd=K[:,:-1,:-1]-K[:,:-1,-1:]-K[:,-1:,:-1]+K[:,-1:,-1:];Xd=X[:,:-1]-X[:,-1:]-K[:,:-1,-1:]+K[:,-1:,-1:];return s,W,A,Kd,Xd
def coef(z,T,W0=None):
    """每个尾部均值（减全段均值）在每一步上该留多少：(窗口数-1, T)"""
    n=len(z);s,W,A,Kd,Xd=tab(n,T,W0);c=np.r_[0.,np.cumsum(z)];g=np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]);w=1/(g+.01*g.max()+1e-12);D=A*w[:,None];nr=np.sqrt((D*D).sum(0))+1e-12;D=D/nr;G=D.T@D;b=D.T@(g*w);e=.03*np.eye(len(G));on=(np.linalg.solve(G+e,b)>0)*1.;q=np.maximum(np.linalg.solve(G*on*on[:,None]+e,b*on),0)/nr
    Kq=np.tensordot(q,Kd,1);Kq=Kq+(1e-5*Kq[0,0]+1e-10)*np.eye(len(Kq));return np.linalg.solve(Kq,np.tensordot(q,Xd,1)),W,c
def krig(z,T):
    B,W,c=coef(z,T);n=len(z);m=(c[-1]-c[n-W])/W;return m[-1]+(m[:-1]-m[-1])@B
