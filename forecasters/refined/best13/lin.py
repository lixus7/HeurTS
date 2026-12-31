"""近处专用：对第 h 步，用眼前这条历史当场解一个小线性方程。输入是最近几步的走势（按 1、2、3、4-5、6-8… 步分段平均）、
昨天和上周同一时刻、最近一天的平均，都减去最后一个值。两轮稳健加权最小二乘，范围用样本外误差的分位数。没有事先学好的数。"""
import numpy as np
Q=np.arange(1,10)/10
O=dict(N=2500,ed=(1,2,3,4,6,9,13,20,32,64),rd=3e-3,hub=1.5,far=96,ys=1,n0=300.)
KN=np.array([1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,80,96,128,192,256,384,480,720])
def core(x,H,m):
    n=len(x);E=[e for e in O['ed'] if e<=n//6];c=np.r_[0,np.cumsum(x)];K=KN[KN<H];K=np.r_[K,H] if H not in K else K;out=np.zeros((9,len(K)));sk=np.zeros(len(K));P=[m] if 1<m<=n//4 else [];P+=[7*m] if m>=20 and 7*m<=n//3 else []
    T=np.arange(max(E[-1],1),n+1)  # t 是“已看到的个数”，最后一个就是现在
    def seg(t,a,b):return (c[t-a]-c[t-b])/(b-a) # 往回 a..b 步的平均
    x0=x[T-1];B=[seg(T,a,b)-x0 for a,b in zip(E,E[1:])]
    for k,h in enumerate(K):
        F=[*B];s=max([E[-1]]+[p+2 for p in P]);j=T>=s
        for p in P:
            L=p*int(np.ceil(h/p));w=1 if L>h+1 else 0;i=T-1+h-L;i0=i.clip(0,n-1);v=x[i0] if not w else (x[(i0-1).clip(0)]+2*x[i0]+x[(i0+1).clip(0,n-1)])/4;b=T-1-L;F.append(np.where(i-L>=-L,v-x0,0));F.append(np.where(b>=0,x[b.clip(0)]-x0,0));j=j&(b>=0)
            if p==P[0]:F.append(np.where(T>=p,(c[T]-c[(T-p).clip(0)])/p-x0,0))
        X=np.stack(F,1);tr=np.flatnonzero(j&(T-1+h<n))[-O['N']:]
        if len(tr)<4*X.shape[1]+10:out[:,k]=np.nan;continue
        Y=x[T[tr]-1+h]-x0[tr];A=X[tr];g=A.std(0)+1e-9;A=A/g;b=np.zeros(A.shape[1]);w=np.ones(len(Y))
        nv=len(tr)//4;a1=A[:-nv-h] if len(tr)-nv-h>30 else A[:max(len(tr)//2,5)];y1=Y[:len(a1)];G=a1.T@a1;G[np.diag_indices_from(G)]+=O['rd']*len(y1)+3*h**.5;b=np.linalg.solve(G,a1.T@y1);e=y1-a1@b;w1=1/np.maximum(1,abs(e)/(O['hub']*np.median(abs(e))*1.48+1e-12));G=(a1*w1[:,None]).T@a1;G[np.diag_indices_from(G)]+=O['rd']*len(y1)+3*h**.5;b=np.linalg.solve(G,(a1*w1[:,None]).T@y1);ev=abs(Y[-nv:]-A[-nv:]@b)
        for it in range(2):
            Aw=A*w[:,None];G=Aw.T@A;G[np.diag_indices_from(G)]+=O['rd']*len(Y)*w.mean()+3*h**.5;R=np.linalg.inv(G);b=R@(Aw.T@Y);e=Y-A@b;sg=np.median(abs(e))*1.48+1e-12;w=1/np.maximum(1,abs(e)/(O['hub']*sg))
        lv=((A@R)*A).sum(1)*w;e=e/np.maximum(1-lv*min(h,8),.5);out[:,k]=x[-1]+X[-1]/g@b+np.quantile(e,Q);V=A[-nv:]*g;yv=Y[-nv:];o=[abs(yv)]
        if P:q0=len(B);f2=V[:,q0];f1=f2-V[:,q0+1];o+=[abs(yv-f1),abs(yv-f2),abs(yv-(f1+f2)/2),abs(yv-f1/2)]
        sk[k]=(1-ev.mean()/(min(v.mean() for v in o)+1e-12))*len(tr)/(len(tr)+O['n0'])
    ok=np.isfinite(out).all(0)
    if ok.sum()<1:return None
    h=np.arange(1,H+1);return np.array([np.interp(h,K[ok],o[ok]) for o in out]),np.interp(h,K[ok],sk[ok])
def predict(y,H,m,freq,ret=0):
    y=np.asarray(y,float)[-4096:];g=np.isfinite(y)
    if g.sum()<20:return np.repeat(np.quantile(y[g],Q)[:,None],H,1)
    x=np.interp(np.arange(len(y)),np.flatnonzero(g),y[g]);s=x.std()+1e-12;mu=x.mean();r=core((x-mu)/s,H,max(int(m),1))
    if r is None:q=np.repeat(np.quantile(x[-50:],Q)[:,None],H,1);return (q,np.zeros(H)) if ret else q
    q=np.sort(r[0]*s+mu,0);q=np.maximum(q,0) if y[g].min()>=0 else q;return (q,r[1]) if ret else q
