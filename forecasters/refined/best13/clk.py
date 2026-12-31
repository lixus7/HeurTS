"""夏令时：一年里钟拨来拨去，每天的形状有几个月整体早一小时或晚一小时。把历史一周一周往回看，每周挑“不挪、早一小时、晚一小时”里最像近期的，
换挡要付代价，免得来回跳；挪了以后明显更像才算数。分界再细到哪一天。y2 = align(y, m)。只用 NumPy。"""
import numpy as np
O=dict(pen=.12,ratio=.5,end=.1,gap=.01,back=8192,minw=4)
def _prof(D):
    P=np.nanmean(D,0);P=P-P.mean();return P/(np.sqrt((P**2).mean())+1e-12)
def plan(y,m):
    y=np.asarray(y,float);p=m//24
    if m<24 or m%24:return None
    y=y[-O['back']:];n=len(y);w=n//(7*m)
    if w<O['minw']:return None
    X=y[n-w*7*m:].reshape(w,7,m)
    if np.isfinite(X).mean()<.7:return None
    X=X-np.nanmean(X,2,keepdims=True);ok=np.isfinite(X).mean((1,2))>.6
    P=np.array([_prof(X[i]) if ok[i] and np.isfinite(np.nanmean(X[i],0)).all() else np.zeros(m) for i in range(w)])       # 每周一条平均的一天，星期几都占一份
    L=(0,p,-p);S=np.zeros(w,int);ref=P[-min(2,w):].mean(0)
    for it in range(4):
        E=np.array([((np.roll(P,l,1)-ref)**2).mean(1) for l in L]).T;E[~ok]=0
        C=np.full(3,1e9);C[0]=E[-1,0];B=np.zeros((w,3),int)
        for i in range(w-2,-1,-1):
            M=C[None,:]+O['pen']*(np.arange(3)[:,None]!=np.arange(3)[None,:]);B[i]=M.argmin(1);C=M.min(1)+E[i]
        s=np.zeros(w,int);k=int(C.argmin());s[0]=k
        for i in range(w-1):k=B[i][k];s[i+1]=k
        A=np.array([np.roll(P[i],L[s[i]]) for i in range(w)]);v=ok*np.exp(-np.arange(w)[::-1]/8.);new=(A*v[:,None]).sum(0)/(v.sum()+1e-12)
        if (s==S).all() and it:break
        S=s;ref=new
    if not S.any():return None
    j=S>0;e0=E[j,0].mean();e1=E[j,S[j]].mean()
    if not(e1<O['end'] and e1<O['ratio']*e0 and e0-e1>O['gap']):return None
    d=np.repeat(S,7);D=X.reshape(w*7,m);Z=np.where(np.isfinite(D),D,0);q=np.sqrt((Z**2).mean(1))+1e-12;Z=Z/q[:,None];ed=np.array([((np.roll(Z,l,1)-ref)**2).mean(1) for l in L]).T       # 分界细到天
    for b in np.flatnonzero(np.diff(S))+1:
        a,c=S[b-1],S[b];r=range(max(0,b*7-7),min(len(d),b*7+7)+1);best=min(r,key=lambda t:ed[r[0]:t,a].sum()+ed[t:r[-1],c].sum());d[r[0]:best]=a;d[best:r[-1]]=c
    return d,p,e0,e1
def align(y,m):
    y=np.asarray(y,float);r=plan(y,int(m))
    if r is None:return y
    d,p,_,_=r;n=len(y);o=y.copy();s=np.repeat(np.array([0,p,-p])[d],m);i0=n-len(s);t=np.arange(i0,n)-s;t=np.clip(t,0,n-1);o[i0:]=y[t];return o
