# 自己找节拍：周期可以是任意小数。逐条从频谱里找最强的峰，联合最小二乘微调频率，剩下的用自回归接上
import numpy as np
from scipy.special import ndtri
Q=np.arange(1,10)/10
O=dict(nl=12,sig=40.,ref=3,ar=1,lam=1e-3,win=2200,mn=6.,gap=.8,o=60,rid=.01)
def design(f,t):return np.concatenate([np.cos(2*np.pi*np.outer(t,f)),np.sin(2*np.pi*np.outer(t,f))],1)
def lines(x):
    n=len(x);t=np.arange(n)-(n-1.);w=np.hanning(n+2)[1:-1];N=8*(1<<int(np.ceil(np.log2(n))));fr=np.arange(N//2+1)/N;F=np.zeros(0);r=x-x.mean();mn=O['mn']/n
    for it in range(int(O['nl'])):
        I=abs(np.fft.rfft(r*w,N))**2;ok=(fr>mn)&(fr<.5-1e-9)
        for f in F:ok&=abs(fr-f)>O['gap']/n
        J=np.where(ok,I,0);j=int(J.argmax());f0=fr[j]
        nb=(abs(fr-f0)<20/n)&(abs(fr-f0)>2.5/n)&ok;bg=np.median(I[nb])/.69+1e-12*I.max() if nb.sum()>10 else I.mean()
        if I[j]<O['sig']*bg or I[j]<1e-5*(w@w)*(w.sum()**2/(w@w))*x.var()/4:break
        F=np.r_[F,f0]
        for _ in range(int(O['ref'])): # 高斯牛顿微调频率
            A=np.c_[np.ones(n),design(F,t)];K=len(F);G=A.T@A;G[np.diag_indices(len(G))]+=O['lam']*n;c=np.linalg.solve(G,A.T@x);a,b=c[1:K+1],c[K+1:];C=A[:,1:K+1];S=A[:,K+1:];D=(2*np.pi*t)[:,None]*(b*C-a*S);r=x-A@c;AA=np.c_[A,D];G=AA.T@AA;s=np.sqrt(np.diag(G))+1e-9;G=G/np.outer(s,s)+1e-4*np.eye(len(G));d=(np.linalg.solve(G,(AA.T@r)/s)/s)[-K:];F=F+d.clip(-.2/n,.2/n)
        A=np.c_[np.ones(n),design(F,t)];G=A.T@A;G[np.diag_indices(len(G))]+=O['lam']*n;c=np.linalg.solve(G,A.T@x);r=x-A@c
    return F,(c if len(F) else np.array([x.mean()])),(r if len(F) else x-x.mean())
def fit(x,H):
    n=len(x);F,c,r=lines(x);h=np.arange(1,H+1.);f=np.c_[np.ones(H),design(F,h)]@c if len(F) else np.full(H,c[0]);return F,f,r
def tail(r,H): # 残差：岭回归自回归往前递推，给出均值和逐步方差
    n=len(r);o=min(int(O['o']),n//8);X=np.stack([r[o-1-k:n-1-k] for k in range(o)],1);y=r[o:];G=X.T@X;a=np.linalg.solve(G+(O['rid']*np.trace(G)/o+1e-12)*np.eye(o),X.T@y);s2=((y-X@a)**2).mean();b=list(r[-o:]);psi=np.zeros(H);psi[0]=1;f=[]
    a=a*.999**np.arange(1,o+1)
    for h in range(H):f.append(float(a@np.array(b[-1:-o-1:-1])));b.append(f[-1])
    for h in range(1,H):k=min(h,o);psi[h]=a[:k]@psi[h-1::-1][:k]
    v=s2*np.cumsum(psi**2);return np.array(f).clip(-3*r.std(),3*r.std()),np.sqrt(np.minimum(v,1.5*r.var()))
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-int(O['win']):];g=np.isfinite(y);v=y[g]
    if len(v)<48 or v.min()==v.max():return np.repeat(np.quantile(v,Q)[:,None],H,1) if len(v) else np.zeros((9,H))
    y=np.interp(np.arange(len(y)),np.flatnonzero(g),v);mu,sd=y.mean(),y.std();x=(y-mu)/sd;F,f,r=fit(x,H);a,s=tail(r,H);return (f+a+ndtri(Q)[:,None]*s)*sd+mu
