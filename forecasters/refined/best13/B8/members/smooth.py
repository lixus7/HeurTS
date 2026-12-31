# 低频数据：去季节 + 阻尼趋势指数平滑。几百组参数一起递推，按历史上的多步误差加权混合；宽窄用同一批多步误差
import numpy as np
from scipy.special import ndtri
Q=np.arange(1,10)/10
O=dict(tr=3,c0=.05,N=400,k=12.,al=.6,sea=1,b0=1.,w0=1.,rec=.0)
def per(m,freq):
    u=str(freq).upper().split('-')[0].lstrip('0123456789');return m if m>1 else 7 if u=='D' else 5 if u=='B' else 52 if u=='W' else 1
def season(x,p,H): # 返回去季节后的序列和未来的季节项（按“有多可信”收缩，近几年权重大）
    n=len(x)
    if p<2 or n<max(2*p+2,8) or n<2.5*p:return x,np.zeros(H)
    k=np.ones(p+1 if p%2==0 else p);k[[0,-1]]=.5 if p%2==0 else 1;k/=k.sum();h=len(k)//2;tr=np.convolve(np.pad(x,h,'edge'),k,'valid');d=x-tr;d[:h]=np.nan;d[n-h:]=np.nan
    ph=(np.arange(n)-n)%p;s=np.zeros(p);v=np.zeros(p);c=np.zeros(p)
    for j in range(p):
        i=np.flatnonzero((ph==j)&np.isfinite(d));i=i[-12:]
        if len(i)==0:continue
        w=.93**np.arange(len(i))[::-1];s[j]=(w@d[i])/w.sum();v[j]=((d[i]-s[j])**2).mean();c[j]=len(i)
    if p>12:kk=np.array([1,2,3,2,1])/9 if p>30 else np.array([0,0,1,0,0.]);s=np.convolve(np.r_[s[-2:],s,s[:2]],kk,'valid')
    s-=s.mean();ne=np.maximum(c-1,1);se=(v/ne).mean()*1.;sh=max(0,1-se/(s.var()+1e-12))*O['sea'];s=s*sh;return x-s[ph],s[np.arange(H)%p]
def predict(y,H,m,freq):
    y=np.asarray(y,float);g=np.isfinite(y);v=y[g]
    if not len(v):return np.zeros((9,H))
    if v.min()==v.max():return np.full((9,H),v[0])
    y=np.interp(np.arange(len(y)),np.flatnonzero(g),v)
    if len(y)<4:return np.repeat(np.quantile(v,Q)[:,None],H,1)
    pos=v.min()>=0
    if pos and O['tr']==3:md=np.median(v[v>0]);c0=md*O['c0'];fw=lambda a:((a+c0)/md)**.25;bw=lambda a:(a.clip(0)**4*md-c0).clip(0)
    elif pos and O['tr']==1:c0=np.median(v[v>0])*O['c0'];fw=lambda a:np.log(a+c0);bw=lambda a:(np.exp(a.clip(-50,50))-c0).clip(0)
    else:fw=bw=lambda a:a
    p=per(int(m),freq);x=fw(y)[-int(max(O['N'],4*p)):];mm=x.mean();sd=x.std()+1e-12;x=(x-mm)/sd;x,sf=season(x,p,H);n=len(x)
    A,B,F=[a.ravel() for a in np.meshgrid([.02,.06,.13,.25,.4,.6,.8,.99],[0,.03,.1,.25],[.8,.9,.96,1.],indexing='ij')];k=(B>0)|(F==.8);A,B,F=A[k],B[k],F[k]
    n0=min(n,max(4,min(10,n//3)));tt=np.arange(n0);sl=np.polyfit(tt,x[:n0],1)[0]*.5 if n0>2 else 0.;l=np.full(len(A),x[:min(3,n)].mean());b=np.full(len(A),sl)*(B>0);Ls=np.empty((n,len(A)));Bs=np.empty_like(Ls);z=1.48*np.median(abs(np.diff(x)))+1e-3
    for t in range(n):
        f=l+F*b;e=np.clip(x[t]-f,-5*z-abs(b),5*z+abs(b));nl=f+A*e;b=F*b+A*B*e;l=nl;Ls[t]=l;Bs[t]=b
    hs=np.unique(np.r_[1,np.geomspace(1,H,min(H,8)).astype(int)]);G=np.array([np.where(F<1,F*(1-F**h)/(1-np.minimum(F,.9999)),h) for h in range(1,H+1)]);st=max(2,min(n//4,30));L=0;nn=0;ER={}
    for h in hs:
        t=np.arange(st,n-h)
        if len(t)<3:continue
        e=x[t+h][:,None]-Ls[t]-G[h-1]*Bs[t];ER[h]=(t,e);a=abs(e).mean(0);L=L+np.log(a+.02);nn+=1
    pr=-.5*(B>.05)-.7*(F>.97)*(B>0)-.3*(A>.9)
    if nn:L=L/nn;ne=np.mean([len(ER[h][0])/max(1,h/2) for h in ER]);w=np.exp(-O['k']*min(ne/10,3)*(L-L.min())+pr)
    else:w=np.exp(pr)
    w/=w.sum();f=(Ls[-1]+G*Bs[-1])@w
    # 宽窄：混合后的多步误差
    s=np.full(H,np.nan);sk=[]
    for h,(t,e) in ER.items():
        r=e@w;s[h-1]=np.sqrt((r**2).clip(0,(4*np.median(abs(r))+1e-6)**2).mean()*(1+2*h/len(t)));sk.append(r/(s[h-1]+1e-9))
    i=np.flatnonzero(np.isfinite(s));s0=1.25*abs(np.diff(x)).mean()+.02
    if len(i):s=np.interp(np.arange(H),i,s[i]);lh=i[-1];s[lh:]=s[lh]*np.sqrt((np.arange(lh,H)+1)/(lh+1));k=len(sk[0])/(len(sk[0])+8.);pri=s0*np.sqrt(.5+.5*np.arange(1,H+1)**.9);s=np.sqrt(k*s**2+(1-k)*pri**2);z=np.concatenate(sk);qz=np.quantile(z,Q);qz=qz-0*qz[4];al=O['al']*len(sk[0])/(len(sk[0])+20.);qz=(1-al)*ndtri(Q)+al*qz.clip(-3,3)
    else:s=s0*np.sqrt(np.arange(1,H+1));qz=ndtri(Q)
    return bw((f+sf+qz[:,None]*s*O['w0'])*sd+mm)
