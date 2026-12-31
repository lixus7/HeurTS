# 整条序列当平稳高斯过程：相关函数 = 短期衰减 + 按天重复×慢慢变 + 按周重复×慢慢变，几十个权重在频谱上做最大似然（考虑了有限长度的漏能），再用 Toeplitz 解精确外推
import numpy as np
from scipy.special import ndtri
from scipy.linalg import cho_factor,cho_solve
Q=np.arange(1,10)/10
O=dict(tr=3,c0=.05,N=2000,it=25,pw=8.,rob=3.5,ri=1,het=.7,sp=1.,big=0.,ex=.5,ps=0.,wp=.12,dc=0.,neg=1.3,all=0,tol=1e-5,nv=500)
def fill(y,m): # 空缺按同一时刻补
    g=np.isfinite(y)
    if g.all():return y
    n=len(y);t=np.arange(n);z=np.interp(t,t[g],y[g])
    if m>1 and n>=3*m:
        p=-(-n//m);A=np.full(p*m,np.nan);A[-n:]=y;A=A.reshape(p,m);B=np.full_like(A,np.nan)
        for i in range(p):
            for w in(3,8,p):
                a=A[max(0,i-w):i+w+1];c=np.isfinite(a).any(0)&~np.isfinite(B[i])
                if c.any():B[i,c]=np.nanmedian(a[:,c],0)
        B=B.ravel()[-n:];u=~g&np.isfinite(B);z[u]=B[u]
    return z
def cov(L,m,P2,kind): # 每行一条相关函数，lag 0..L-1；第二个返回值是先验占比
    t=np.arange(L)/m;C=[];w=[];hr=1/24
    def add(c,p):C.append(c);w.append(p)
    add((np.arange(L)==0)*1.,.05)
    if m>=8:
        for T,p in((1*hr,.05),(3*hr,.08),(8*hr,.06))+(((1.5/m,.05),(5/m,.05)) if m>=96 else ((1.5/m,.05),) if m>=48 else ()):add(np.exp(-t/T),p)
    for T,p in((1,.05),(3,.04),(10,.03),(40,.03)):add(np.exp(-t/T),p)
    if m>1:
        ed=[(1,1),(2,2),(3,4),(5,8),(9,m//2)] if m>=8 else [(1,m//2)]
        for a,b in ed:
            if b<a or a>m//2:continue
            b=min(b,m//2);ph=2*np.pi*(np.arange(L)%m)/m;g=sum(np.cos(k*ph) for k in range(a,b+1))/(b-a+1);r=.45/len(ed)/a**.5
            for T,p in((3,.08),(12,.12),(50,.2),(300,.6)):add(g*np.exp(-t/T),r*p)
    if P2 and L>=2*P2:
        q=np.arange(L)%P2;R=P2//m;full=(q==0)*1.;F=np.fft.rfft(np.eye(1,P2)[0])
        for a,b in((1,3),(4,24),(25,P2//2)):
            k=np.arange(P2//2+1);u=((k>=a)&(k<=b)&(k%R!=0))*1.
            if not u.any():continue
            g=np.fft.irfft(u,P2);g=(g/g[0])[q]
            for T,p in((14,.3),(300,.7)):add(g*np.exp(-t/T),O['wp']/3*p)
    return np.array(C),np.array(w)/sum(w)
def tsolve(c,B): # 对称 Toeplitz 方程组：共轭梯度，循环矩阵做预条件，矩阵乘向量走 FFT
    n=len(c);N=1<<(2*n-1).bit_length();f=np.fft.rfft(np.r_[c,np.zeros(N-2*n+1),c[:0:-1]]).real[:,None];j=np.arange(n);p=((n-j)*c+j*np.r_[0,c[:0:-1]])/n;g=np.fft.rfft(p).real;g=g.clip(1e-4*c[0]*0+max(g.max()*1e-9,1e-12))[:,None]
    mv=lambda x:np.fft.irfft(f*np.fft.rfft(x,N,axis=0),N,axis=0)[:n];pc=lambda x:np.fft.irfft(np.fft.rfft(x,axis=0)/g,n,axis=0);x=pc(B);r=B-mv(x);z=pc(r);d=z.copy();rz=(r*z).sum(0);b0=(B*B).sum(0)
    for _ in range(80):
        q=mv(d);al=rz/((d*q).sum(0)+1e-300);x+=al*d;r-=al*q
        if ((r*r).sum(0)<O['tol']**2*b0).all():break
        z=pc(r);rn=(r*z).sum(0);d=z+rn/(rz+1e-300)*d;rz=rn
    return x
def isday(m,freq): # 一轮是不是正好一天
    import re
    k=re.match(r'(\d*)([A-Z]+)',str(freq).upper().split('-')[0]);s={'S':1,'T':60,'MIN':60,'H':3600}.get(k[2],0) if k else 0
    return s*int(k[1] or 1)*m==86400 if s else False
def predict(y,H,m,freq,ret=0):
    y=np.asarray(y,float);g=np.isfinite(y);v=y[g];m=max(1,int(m))
    if not len(v):return np.zeros((9,H))
    if v.min()==v.max():return np.full((9,H),v[0])
    u=str(freq).upper().split('-')[0].lstrip('0123456789');p=7 if m==1 and u=='D' else 5 if m==1 and u=='B' else m;P2=7*m if m>=24 and isday(m,freq) else 0
    y=fill(y,p);pos=v.min()>=0;off=0.
    o_=v.min()-(O['neg']-1)*(np.median(v)-v.min())
    if O['neg'] and (not pos or O['all'] and o_>0):off=o_;y=(y-off).clip(0);v=v-off;pos=True
    if O['tr']==3 and pos:md=np.median(v[v>0]);c0=md*O['c0'];fw=lambda a:((a+c0)/md)**.25;bw=lambda a:(a.clip(0)**4*md-c0).clip(0)
    elif O['tr'] and pos:c0=np.median(v[v>0])*O['c0'];fw=lambda a:np.log(a+c0);bw=lambda a:(np.exp(a.clip(-50,50))-c0).clip(0)
    else:fw=bw=lambda a:a
    n=int(min(len(y),max(O['N'],min(8*p,4000))));cy=P2 if P2 and n>=3*P2 else p;n=n//cy*cy if n>=3*cy else n
    x=fw(y[-n:]);mm=x.mean();sd=x.std()+1e-12;x=(x-mm)/sd
    rp=np.ones(p)
    if O['ps'] and p>=12 and n>=5*p: # 各时刻波动不一样：先按时刻把波动拉平
        L=P2 if P2 and n>=3*P2 else p;d=abs(x[L:]-x[:-L]);ph=(np.arange(L,n)-n)%p;r=np.array([np.median(d[ph==j]) for j in range(p)]);r=np.sqrt(O['ps']*r**2+(1-O['ps'])*np.median(r)**2+1e-9);r=(np.roll(r,1)+2*r+np.roll(r,-1))/4;rp=(r/np.sqrt((r**2).mean())).clip(.4,2.5);z=(np.arange(n)-n)%p;pm=np.array([np.median(x[z==j]) for j in range(p)]);x=(x-pm[z])/rp[z]
    else:pm=np.zeros(p)
    if n<8:return np.repeat(np.quantile(v,Q)[:,None],H,1)+off
    C,pi=cov(n+H,p,P2 if n>=2*P2 else 0,u);tri=1-np.arange(n)/n;E=(2*np.fft.rfft(C[:,:n]*tri,axis=1).real-C[:,:1])[:,1:].clip(1e-9)
    S0=pi@E;x0=x.copy();one=np.ones(n)
    for r in range(int(O['ri'])+1):
        I=abs(np.fft.rfft(x-x.mean())[1:])**2/n;k=O['pw']/n*np.ones(len(I));I=(I+O['pw']/len(I)*S0*(I.mean()/S0.mean()))/(1+O['pw']/len(I));a=pi*I.mean()/S0.mean()
        for _ in range(int(O['it'])):s=a@E;a=(a*((E@(I/s**2))/(E@(1/s)))**O['ex']).clip(1e-9)
        c=a@C
        if not np.isfinite(c).all():return np.repeat(np.quantile(v,Q)[:,None],H,1)+off
        A=tsolve(c[:n]+(np.arange(n)==0)*1e-6*c[0],np.c_[x,one]);mu=A[:,0].sum()/A[:,1].sum();al=A[:,0]-mu*A[:,1]
        if r<O['ri']:
            d=np.mean(1/(a@E));e=al/d;z=1.48*np.median(abs(e))+1e-9;x=x-(e-e.clip(-O['rob']*z,O['rob']*z))
    if ret:return a,C,x
    i=n-np.arange(n);f=mu+np.array([c[i+h]@al for h in range(H)])
    nv=min(n,O['nv']);hs=np.unique(np.r_[np.arange(min(H,4)),np.geomspace(1,H,9).astype(int)-1]);iv=nv-np.arange(nv);ks=np.array([c[iv+h] for h in hs]).T;i_=np.arange(nv);K_=c[abs(i_[:,None]-i_)];K_[i_,i_]+=1e-6*c[0];B=cho_solve(cho_factor(K_,overwrite_a=True,check_finite=False),ks,check_finite=False);var=(c[0]-(ks*B).sum(0)).clip(1e-9);s=np.sqrt(np.interp(np.arange(H),hs,var))
    if O['het'] and p>=4 and n>=4*p and not O['ps']:
        L=P2 if P2 and n>=3*P2 else p;d=abs(x0[L:]-x0[:-L]);ph=(np.arange(L,n)-n)%p;r=np.array([np.median(d[ph==j]) for j in range(p)]);r=np.sqrt(O['het']*r**2+(1-O['het'])*np.median(r)**2+1e-9)
        if p>=12:r=(np.roll(r,1)+2*r+np.roll(r,-1))/4
        zz=x0[n-n//p*p:].reshape(-1,p);r=np.where((abs(zz-np.median(zz,0))<1e-9).mean(0)>.7,.05*r,r)
        r/=np.sqrt((r**2).mean());s=s*r[np.arange(H)%p]
    hh=np.arange(H)%p;return bw(((f+ndtri(Q)[:,None]*s*O['sp'])*rp[hh]+pm[hh])*sd+mm)+off
