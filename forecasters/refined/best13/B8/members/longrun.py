# 长预测骨架：形状按“重复得有多好”分频段打折，近期水平用多尺度均值做岭回归，误差从历史回放里取
import math,numpy as np
from scipy.special import ndtri
Q=np.arange(1,10)/10
O=dict(tr=1,k=1.25,hl=3.,hw=3.,org=300,rid=1.,sp=1.,te=12.,infl=1.,far=.5,maxn=8192,wk=1,mix=1.,sm=64,lof=.15,cap=.47,varr=1,wst=0,sdm=0)
def box(x,w): # 居中滑动平均，两端用最近的完整窗口
    s=np.r_[0,x.cumsum()];y=(s[w:]-s[:-w])/w;a=w//2;return np.r_[np.full(a,y[0]),y,np.full(w-1-a,y[-1])]
def band(z,w): # z:(段,周期) 加权平均的形状，按倍频程打折
    p=z.shape[1];w=w/w.sum();ne=1/(w@w);F=np.fft.rfft(z);a=w@F;v=(w@abs(F-a)**2)/max(ne-1,.5);k=np.arange(len(a));g=np.zeros(len(a),int);g[1:]=np.log2(k[1:]).astype(int)+1
    P=np.bincount(g,abs(a)**2);N=np.bincount(g,v);s=(1-O['k']*N/(P+1e-12)).clip(0,1);s[0]=0;return np.fft.irfft(a*s[g],p)
def cycle(x,p,day=0): # 返回 (历史上的形状, 相位函数)：相位 0 是预测第一步
    n=len(x)//p;y=x-box(x,p);z=y[len(x)-n*p:].reshape(n,p)
    if day:z=(z.reshape(n,-1,day)-z.reshape(n,-1,day).mean(1,keepdims=True)).reshape(n,p)
    age=np.arange(n)[::-1];return band(z,.5**(age/max(O['hw' if day else 'hl']*(1 if day else 7)*(1 if n<30 else n/30),1)))
def level(r,H):
    n=len(r);S=[k for k in(1,4,16,64,256) if k<=O['sm'] and k<=n/6] or [1];s=np.r_[0,r.cumsum()];lo=max(S[-1],int(n*O['lof']),1);last=n-1;E=[0,1,3,7,15,31,63,127,255,511,1023][:];E=[e for e in E if e<H]+[H]
    X=[];c=[]
    def feat(t):b=s[t]/t;return np.stack([(s[t]-s[t-k])/k-b for k in S],-1),b
    x0,b0=feat(np.array([n]));kn=[];h=[];R=[]
    for a,b in zip(E,E[1:]):
        cp=max(int(n*O['cap']),1);b_=min(b,cp)
        if b_<=a or n-lo-b_<3:kn.append(kn[-1]*O['far'] if kn else 0.);h.append((a+1+b)/2);continue
        t=np.unique(np.linspace(lo,n-b_,int(O['org'])).astype(int));F,bs=feat(t);D=np.diff(F,axis=1,append=0)*-1;y=(s[t+b_]-s[t+a])/(b_-a)-bs;sc=(r.var() if O['varr'] else (F[:,0]**2).mean())+1e-12
        c_=(a+1+b_)/2;pr=np.array(S)/(c_+np.array(S));lam=O['rid']*(c_+1)/n*len(t)*sc+1e-9*sc*len(t);w=np.linalg.solve(D.T@D+lam*np.eye(len(S)),D.T@y+lam*pr).clip(-.15,1.15);d0=np.diff(x0,axis=1,append=0)[0]*-1;kn.append(float(w@d0));h.append((a+1+b)/2)
        R.append(w)
    kn=np.array(kn);h=np.array(h);t=np.arange(1,H+1);return b0[0]+np.interp(np.log(t),np.log(h),kn),(S,h,R,lo)
def core(y,H,m,freq):
    n=len(y);P=[]
    if m>1 and n>=2*m:P.append((m,0))
    if O['wk'] and m>=24 and n>=14*m:P.append((7*m,m))
    r=y.copy();f=np.zeros(H)
    for p,d in P:c=cycle(r,p,d);r=r-np.resize(c,n+p)[(p-n%p)%p:][:n];f+=np.resize(c,H)
    L,(S,h,W,lo)=level(r,H);c=f+L
    # 误差：回放若干起点，按提前量取分位
    s=np.r_[0,r.cumsum()];hm=min(H,max(1,n-lo-1));t=np.unique(np.linspace(lo,n-max(1,min(hm,n//4)),200).astype(int));b=s[t]/t;D=np.stack([(s[t]-s[t-k])/k-b for k in S],-1);D=-np.diff(D,axis=1,append=0)
    le=np.unique(np.round(np.geomspace(1,hm,14)).astype(int));q=[]
    z=ndtri(Q)
    if W:
        KW=np.array([D@w for w in W]);hh=h[:len(W)]
        for l in le:
            u=t[t+l<=n];i=len(u)
            if i<4:break
            x=np.log(l);j=np.interp(x,np.log(hh),np.arange(len(hh)));a=int(j);g=j-a;v=(1-g)*KW[a][:i]+g*KW[min(a+1,len(hh)-1)][:i];w=max(1,int(l*.25));e=[]
            for o in sorted({max(1,l-w),l,min(l+w,hm)}):
                k=u[u+o<=n];e.append(r[k+o-1]-b[:len(k)]-v[:len(k)])
            e=np.concatenate(e);e=e-np.median(e)*0;q.append((l,np.quantile(e,Q)))
    if not q:sd=r.std()+1e-12;return c+z[:,None]*sd
    l,q=np.array([a for a,_ in q]),np.stack([a for _,a in q],1);q=q-q.mean(0)*O['mix'];t_=np.log(np.arange(1,H+1));q=np.stack([np.interp(t_,np.log(l),a) for a in q]);return c+q*O['infl']
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-int(O['maxn']):];g=np.isfinite(y);v=y[g]
    if not len(v):return np.zeros((9,H))
    if v.min()==v.max():return np.full((9,H),v[0])
    n=len(y);y=np.interp(np.arange(n),np.flatnonzero(g),v);sc=abs(v).max();y=y/sc;pos=v.min()>=0;m=max(1,int(m))
    if n<8:return np.repeat(np.quantile(v,Q)[:,None],H,1)
    fw=bw=lambda a:a
    if O['tr']==1 and pos:fw,bw=np.sqrt,lambda a:a.clip(0)**2
    x=fw(y);mu,sd=x.mean(),x.std()+1e-12;q=core((x-mu)/sd,H,m,freq)*sd+mu;lo,hi=x.min(),x.max();q=q.clip(lo-.5*(hi-lo),hi+.5*(hi-lo));q=np.sort(bw(q),0)*sc
    if not np.isfinite(q).all():return np.repeat(np.quantile(v,Q)[:,None],H,1)
    if pos and np.all(v==np.rint(v)):q=np.rint(q)
    return q
