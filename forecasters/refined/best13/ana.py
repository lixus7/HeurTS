"""看状态：在历史里找跟“现在”最像的时刻（多高、往哪边走、走多快、几点钟），把它们后来的变化接在最后一个值上，加权取分位。
几种找法各在历史上考十几次，考得好的多给份额。起点永远接着最后一个值，不会一上来就跳。没有事先学好的数。"""
import numpy as np
Q=np.arange(1,10)/10
O=dict(N=6000,K=60,B=14,lags=(1,2,4,8,16,32),pw=4.)
CF=[(1.,1.,0.),(3.,.6,0.),(.3,1.,0.),(1.,1.,2.),(.4,.6,6.)] # 高度、走势、钟点 各看多重
def wq(X,w): # X (K,H) 沿第 0 维加权分位，X 里 nan 不算
    o=np.argsort(X,0);X=np.take_along_axis(X,o,0);W=np.take_along_axis(np.broadcast_to(w[:,None],X.shape)*np.isfinite(X),o,0);c=np.cumsum(W,0);t=c[-1];c=(c-W/2)/np.maximum(t,1e-12);i=(c[None]<Q[:,None,None]).sum(1).clip(0,len(X)-1);return X[i,np.arange(X.shape[1])[None]]
def feats(x,m):
    n=len(x);c=np.r_[0,np.cumsum(x)];t=np.arange(n);F=[x]
    for a in O['lags']:
        if a<n//8:F.append(x-(c[t+1]-c[np.maximum(t+1-a-1,0)]-x)/a*1. if a>2 else x-x[np.maximum(t-a,0)])
    if 1<m<n//4:F.append(x-(c[t+1]-c[np.maximum(t+1-m,0)])/np.minimum(t+1,m))
    F=np.array(F);s=np.mean(abs(F-np.median(F,1,keepdims=True)),1)+1e-9;return F/s[:,None]
def core(x,H,m,cal):
    n=len(x);F=feats(x,m);nf=len(F);st=max(1,n//O['N']);cand=np.arange(max(8,min(m,n//4)),n-1,st);per=1<m<=n//3;ph=np.arange(n)%m if per else np.zeros(n)
    def fc(now,H,cf,lim): # 站在 now，只用 lim 以前的数
        u=lim-1-min(H,max((lim-8)//3,1));t=cand[cand<=u];t=t if len(t)>3 else np.arange(max(1,lim-5),lim-1);wl,ws,wp=cf;d=wl*abs(F[0,t]-F[0,now])+ws*abs(F[1:,t]-F[1:,now,None]).sum(0)/max(nf-1,1)*2
        if wp and per:e=abs(ph[t]-ph[now]);d=d+wp*np.minimum(e,m-e)/m*8
        k=min(O['K'],max(len(t)//6,5));j=np.argpartition(d,k-1)[:k] if len(t)>k else np.arange(len(t));t=t[j];dd=d[j];b=np.sort(dd)[min(len(dd)-1,k//3)]+1e-6;w=(np.exp(-dd/b)+1e-5)*(.5+.5*t/now)
        I=t[:,None]+np.arange(1,H+1)[None];X=np.where(I<lim,x[np.minimum(I,n-1)]-x[t][:,None],np.nan);bad=~np.isfinite(X).any(0)
        if bad.any():X[:,bad]=0
        return x[now]+wq(X,w)
    CC=[c for c in CF if per or not c[2]];Hb=min(H,64);R=np.unique(np.linspace(n*.45,n-Hb-1,O['B']).astype(int));R=R[(R>12)&(R>=n*.3)&(R<n-1)];L=np.zeros(len(CC));base=np.zeros(2)
    for o in R:
        y=x[o+1:o+1+Hb];Hc=len(y)
        for i,c in enumerate(CC):e=y-fc(o,Hc,c,o+1);L[i]+=np.nan_to_num(np.maximum(Q[:,None]*e,(Q[:,None]-1)*e)).mean()
    w=(L.min()+1e-12)/(L+1e-12);w=w**O['pw'];w/=w.sum();q=0
    for a,c in zip(w,CC):
        if a>.05:q=q+a*fc(n-1,H,c,n)
    return q/sum(a for a in w if a>.05),L.min()/max(len(R),1)
def predict(y,H,m,freq,ret=0):
    y=np.asarray(y,float)[-8192:];g=np.isfinite(y)
    if g.sum()<24:q=np.repeat(np.quantile(y[g],Q)[:,None],H,1);return (q,9.) if ret else q
    x=np.interp(np.arange(len(y)),np.flatnonzero(g),y[g]);s=np.mean(abs(x-np.median(x)))+1e-12;mu=np.median(x);q,l=core((x-mu)/s,H,max(int(m),1),None);q=np.sort(q*s+mu,0);q=np.maximum(q,0) if y[g].min()>=0 else q;return (q,l) if ret else q
