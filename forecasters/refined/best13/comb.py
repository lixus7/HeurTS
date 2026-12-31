"""定时尖峰：机器任务常常“干完活再睡固定时间”，间隔不是整数步，也不是一天的零头，按天对齐找不到。
从历史的自相关里找带小数的间隔 p，把相位相近的最近几次摊开取分位；在历史上往回考几次，比“不分相位”和“按天折”都准才用，份额按准多少给。
接法：q = comb.add(q, y, H, m)，q 是任何程序的 (9,H) 分位数。只用 NumPy、SciPy。"""
import numpy as np
from scipy.ndimage import median_filter as mf
Q=np.arange(1,10)/10
O=dict(K=20,W=61,lo=2.5,hi=200.,cmp=.97,top=1.,k=4.,mn=.1,taus=(2.,6.,25.),bws=(.3,.6),far=.9,kr=40,lm=1500,last=.9,mx=1.,pk=1.5)
def pin(x,q):e=x-q;return np.maximum(Q[:,None]*e,(Q[:,None]-1)*e).mean()
def period(r,hi): # 小数间隔：把尖峰拍平成 -1..1，看自相关在 p、2p、3p… 处的平均
    s=np.quantile(abs(r),.95)+1e-12;z=np.clip(r/s,-1,1);z=np.convolve(z-z.mean(),[.25,.5,.25],'same');n=len(z);a=np.fft.irfft(abs(np.fft.rfft(z,2*n))**2)[:n//2]
    if a[0]<=0:return []
    a=a/a[0]*n/(n-np.arange(len(a)));P=np.exp(np.arange(np.log(O['lo']),np.log(hi),.0015));k=np.arange(1,9);L=P[:,None]*k;ok=L<len(a)-1;L=np.minimum(L,len(a)-1.001);i=L.astype(int);f=L-i;v=(a[i]*(1-f)+a[i+1]*f);S=(v*ok).sum(1)/ok.sum(1)
    pk=np.flatnonzero((S[1:-1]>=S[:-2])&(S[1:-1]>S[2:]))+1;pk=pk[S[pk]>O['mn']]
    if not len(pk):return []
    o=pk[np.argsort(-S[pk])];b=S[o[0]];c=[P[j] for j in o[:3]]+[P[j] for j in np.sort(pk) if S[j]>.85*b][:1];R=[]
    for p in dict.fromkeys(c): # 精修：看到第四十圈，间隔差百分之几步也分得出来
        G=p*(1+np.linspace(-.012,.012,121));k=np.arange(1,O['kr']+1);L=G[:,None]*k;ok=L<min(len(a)-1,O['lm']);L=np.minimum(L,len(a)-1.001);i=L.astype(int);f=L-i;v=((a[i]*(1-f)+a[i+1]*f)*ok).sum(1)/ok.sum(1);R.append(float(G[v.argmax()]))
    u=[]
    for p in R:
        if all(abs(p/q-1)>.004 for q in u):u.append(p)
    return u
def fold(r,p,H,K,tau,bw): # 从 r 的末尾往后 H 步：相位差得越小、离得越近的旧点权重越大，取加权分位
    n=len(r);h=np.arange(H);k=(np.floor(h/p)+1)[:,None]+np.arange(K);t=n+h[:,None]-p*k;c=np.rint(t).astype(int);w=np.exp(-np.arange(K)/tau);X=[];V=[]
    for j in(-1,0,1):
        i=c+j;ok=(i>=0)&(i<n);X.append(r[i.clip(0,n-1)]);V.append(w*np.exp(-.5*((i-t)/bw)**2)*ok)
    X=np.concatenate(X,1);V=np.concatenate(V,1)+1e-12;o=X.argsort(1);X=np.take_along_axis(X,o,1);V=np.take_along_axis(V,o,1);c=V.cumsum(1)-V/2;c/=V.sum(1,keepdims=True);i=(c[None]<Q[:,None,None]).sum(2).clip(0,X.shape[1]-1);return X[h[None],i]
def comb(y,H,m):
    y=np.asarray(y,float)[-4096:];g=np.isfinite(y)
    if g.sum()<150:return None
    x=np.interp(np.arange(len(y)),np.flatnonzero(g),y[g]);n=len(x);W=O['W'];hi=min(O['hi'],n/8.,m*O['far'])
    if m<24 or hi<=O['lo']*1.2:return None
    r=x-mf(x,W,mode='nearest')
    if np.mean(r!=0)<.05:return None
    pk=np.mean(abs(r))/(np.median(abs(r))+1e-3*np.mean(abs(r))) # 有多尖：正弦波约 0.9，隔一阵冒一下的在 1.5 以上
    if pk<O['pk']:return None
    B=min(H,160);R=[n-B*(j+1) for j in range(4 if B<100 else 3)];R=[o for o in R if o>=n//2]
    if not R:return None
    P=[p for p in period(r,hi) if abs(p/m-1)>.03]
    if not P:return None
    f=[np.repeat(np.quantile(r[max(0,o-600):o],Q)[:,None],B,1) for o in R];L0=sum(pin(r[o:o+B],a) for o,a in zip(R,f))+1e-12
    if n//2>3*m:L0=min(L0,sum(pin(r[o:o+B],fold(r[:o],m,B,O['K'],8.,.6)) for o in R)+1e-12)
    ls=lambda p,a,b:sum(pin(r[o:o+B],fold(r[:o],p,B,O['K'],a,b)) for o in R)/L0
    l,p=min((ls(p,O['taus'][1],O['bws'][-1]),p) for p in P)
    if l>O['cmp']+.05:return None
    l,a,b=min((ls(p,a,b),a,b) for a in O['taus'] for b in O['bws'])
    if l>O['cmp']:return None
    z=[pin(r[o:o+B],fold(r[:o],p,B,O['K'],a,b))/(pin(r[o:o+B],v)+1e-12) for o,v in zip(R,f)]
    if z[0]>O['last'] or max(z)>O['mx']:return None
    return fold(r,p,H,O['K'],a,b),l,p
def add(q,y,H,m):
    c=comb(y,H,m)
    if c is None:return q
    q=np.sort(q,0);c,l,p=c;v=mf(q[4],O['W'],mode='nearest');w=O['top']*min(1,O['k']*(O['cmp']-l));r=np.sort((1-w)*q+w*(v+c),0);y=np.asarray(y,float);g=np.isfinite(y);return np.maximum(r,0) if y[g].min()>=0 else r
