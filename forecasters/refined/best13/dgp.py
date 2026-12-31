# 按天高斯过程：一天一行，形状按粗细分频段。每段的协方差 = 若干“隔几天有多像”的曲线 + 一张七天之间的相似表，用最大似然当场学
import numpy as np
from scipy.special import ndtri
from scipy.linalg import solve_triangular as st
Q=np.arange(1,10)/10
O=dict(tr=3,win=70,win1=120,c0=.05,rob=2.,rl=5.,cl2=0,mw=1,w2=30,nl=2,it=1,carry=2,em=12,wk=1,big=30.,wdk=1,shr=5.,sp=1,het=0,mix=0,tail=1.,kp=0.,dc=1,v0=0.,ps=1.,nsh=8,lam=.07,nc=.5,cs=1,d2=.5,reml=0,mat=0,clu=1,nrm=0,lev=0,oct=0,emp=1.,ek=12.,pk=20.,neg=0.,all=0)
O["mw"]=0
PI=np.array([[.12,.09,.13,.14,.14,.03],[.40,.11,.07,.06,.06,.04],[.52,.10,.05,.04,.04,.05],[.60,.10,.05,.04,.03,.05]]) # 各段一般的样子：当天噪声、1.5/5/15/50 天、整周
TS=(1.5,5,15,50)
def isday(m,freq): # 一轮是不是正好一天
    import re
    k=re.match(r'(\d*)([A-Z]+)',str(freq).upper().split('-')[0]);s={'S':1,'T':60,'MIN':60,'H':3600}.get(k[2],0) if k else 0
    return s*int(k[1] or 1)*m==86400 if s else False
def cyc(m,freq): # (一行多长, 几行一轮)
    u=str(freq).upper().split('-')[0].lstrip('0123456789');m=max(1,int(m))
    if u in('S','T','MIN','H') and m>=8:return m,7 if isday(m,freq) else 1
    if u in('D','B'):return 1,7 if u=='D' else 5
    if u=='W':return 1,52
    return 1,max(m,1)
_M=[((np.arange(7)-s)%7<w).astype(float) for s in range(7) for w in(1,2,3)];_T=np.array([np.eye(7)]+[.85*(np.outer(g,g)+np.outer(1-g,1-g))+.15*np.eye(7) for g in _M]);_Ti=np.linalg.inv(_T);_ld=np.linalg.slogdet(_T)[1]
def target(S1,df):
    if not O['clu'] or len(S1)!=7:return np.eye(len(S1))
    sc=-.5*min(df,12.)*(np.einsum('mij,ji->m',_Ti,S1)/(np.trace(S1)/7+1e-12)+_ld);sc[0]+=1;w=np.exp(sc-sc.max());return np.tensordot(w/w.sum(),_T,1)
def fit(C,h,P,win,b=0): # C:(行,系数)；返回 未来权重、方差、K^-1
    n,q=C.shape;big=O['big'];rm=O['reml'];s2=((C-C.mean(0))**2).mean()+1e-12;C=C/np.sqrt(s2);l=np.arange(n+h).astype(float);T_=[(l==0)*1.]+[np.exp(-l/t) for t in TS]
    if O['wdk'] and P>1:T_+=[(l%P==0)*np.exp(-l/(30. if P<12 else 200.))]
    if O['mat']:T_+=[(1+1.732*l/t)*np.exp(-1.732*l/t) for t in(2.5,8.,24.)]
    T_=np.array(T_);J=len(T_);i=np.arange(n);j=n+np.arange(h);I=abs(i[:,None]-i[None]);B=T_[:,I].reshape(J,-1);a=np.r_[.4,np.full(J-1,.6/(J-1))];wk=O['wk'] and P>1 and n>=2*P and P<=12;kp=O['kp']
    if wk:G=np.eye(P)[i%P];S=np.eye(P)*.3;M7=(i[:,None]%P,i[None]%P);sh=O['shr']*7
    for t in range(int(O['em'])):
        K=(a@B).reshape(n,n)+big
        if wk:K=K+S[M7]
        Ki=np.linalg.inv(K)
        if rm:u1=Ki.sum(1);Ki=Ki-np.outer(u1,u1)/u1.sum()
        A=Ki@C;num=B@(A@A.T/q).ravel();den=B@Ki.ravel();a=(a*np.sqrt((num*q+kp)/(den*q+kp+1e-9))).clip(1e-6)
        if wk:U=S@G.T;M=U@A;S1=M@M.T/q+S-U@Ki@U.T;S=(q*S1+sh*target(S1,q*n/P)*np.trace(S1)/P)/(q+sh)
    if O['pk'] and len(a)==6 and win and P==7:rho=O['pk']/(O['pk']+n);a=np.exp((1-rho)*np.log(a)+rho*np.log(PI[min(b,3)]*a.sum()/PI[min(b,3)].sum()))
    K=(a@B).reshape(n,n)+big;kf=(a@T_[:,abs(j[:,None]-i[None]).ravel()]).reshape(h,n)+big;v0=a.sum()+big
    if wk:K=K+S[M7];kf=kf+S[j[:,None]%P,i[None]%P];v0=v0+np.diag(S)[j%P]
    Ki=np.linalg.inv(K);W=kf@Ki;return W,(v0-(W*kf).sum(1)).clip(1e-9)*s2,Ki,K
def basis(p):
    t=np.arange(p);E=[np.ones(p)/np.sqrt(p)];g=[0]
    for k in range(1,p//2+1):
        c=np.cos(2*np.pi*k*t/p);E.append(c/np.linalg.norm(c));b=(1 if k<3 else 2 if k<7 else 3) if not O['oct'] else (1 if k<3 else 2 if k<7 else 3 if k<15 else 4);g.append(b)
        if 2*k<p:s=np.sin(2*np.pi*k*t/p);E.append(s/np.linalg.norm(s));g.append(b)
    return np.array(E).T,np.array(g)
def core(x,H,p,P):
    n=min(len(x)//p,int(O['win'] if p>1 else O['win1']));raw=x[len(x)-n*p:].reshape(n,p);h=-(-H//p);E,g=basis(p);Y=raw;hs=np.ones(p)
    if O['het'] and p>1:d=np.diff(raw,axis=0);hs=np.median(abs(d),0);hs=(hs+.3*hs.mean()+1e-9);hs=hs/hs.mean();raw=raw/hs;Y=raw
    KS={};rr=np.full((n,1),O['rob']);rr[n-int(O['nl']):]=O['rl'] or O['rob']
    for t in range(int(O['it'])+1):
        C=Y@E;F=np.zeros((h,p));L=np.zeros((n,p));V=np.zeros((h,p))
        for b in np.unique(g):
            z=C[:,g==b];be=0;dn=1.
            if O['lev'] and b in(1,2) and n>=10:u=C[:,0]-C[:,0].mean();zc=z-z.mean(0);be=(u@zc)/((u@u)*(1.25+8/n)+1e-12);be=be*(1-((zc-np.outer(u,be))**2).sum()/((zc**2).sum()+1e-12)>.05);z=z-np.outer(u,be)
            if O['nrm']:dn=np.sqrt(z.var(0)+.15*z.var(0).mean()+1e-12);z=z/dn
            W,v,Ki,KS[b]=fit(z,h,P,n,b);F[:,g==b]=W@z*dn;L[:,g==b]=(Ki@z)/np.diag(Ki)[:,None]*dn;V+=v[:,None]@((E[:,g==b]**2*np.square(dn)).sum(1)[None])
            if np.ndim(be):F[:,g==b]+=np.outer(F[:,0]-C[:,0].mean(),be)
        F=F@E.T;L=L@E.T;pr=Y-L;R=raw-pr;sr=np.median(abs(R))*1.48+1e-9;sh=np.sqrt(.7*(np.median(abs(R),0)*1.48)**2+.3*sr**2)
        if t<O['it'] and O['rob']:Y=pr+np.clip(R,-rr*sh,rr*sh)
    if p>1:md=np.median(raw,0);sh=np.where((abs(raw-md)<1e-9).mean(0)>.7,.05*sh,sh) # 夜里总是零的时刻：几乎不留宽度
    sc=sh/np.sqrt((sh**2).mean());s=np.sqrt(V.mean(1)[:,None]*(sc**2)[None])*O['sp']
    cr=np.zeros((h,p));qz=ndtri(Q)
    if n>=10:
        LL={b:np.linalg.cholesky(KS[b]) for b in KS}
        def inn(Z):
            o=np.zeros_like(Z);C=Z@E
            for b in LL:L=LL[b][:len(Z),:len(Z)];o[:,g==b]=st(L,C[:,g==b],lower=True)*np.diag(L)[:,None]
            return o@E.T
        if O['emp'] and not(H>=100 and 4*H>len(x)): # 真实的偏斜形状：一天前误差的分位数，只取形状和中位偏移，宽度不变
            U=inn(raw)[max(4,n//5):];sg=1.48*np.median(abs(U),0);sg=np.sqrt(.7*sg**2+.3*np.median(sg)**2)+1e-9;ok=sg>.3*sg.max();zq=np.quantile((U/sg)[:,ok],Q);zq=zq/max((zq[8]-zq[0])/2.563,1e-6);al=O['emp']*len(U)/(len(U)+O['ek']);qz=(1-al)*qz+al*zq.clip(-3,3)
    if O['carry']==2 and p>1 and n>=10: # 只用当时能看到的信息：第 d 天由前面各天预测，误差留下来；错开切几遍当样本
        full=(x[len(x)-n*p:].reshape(n,p)/hs);cc=rr if O['cl2'] else O['rob'];cl=np.clip(full,Y-1e-9-cc*sh,Y+1e-9+cc*sh).ravel() if O['cs'] else full.ravel()
        r=max(1,p/24);S=[max(1,int(round(k*r))) for k in(1,3,6,12,24)]+([1,3] if r>2 else [1] if r>1 else []);S=sorted(set(k for k in S if k<=p));ed=sorted(set([0]+[min(p,max(1,int(round(k*r)))) for k in(1,2,3,5,8,12,17,24)]+([1,2,4,7] if r>2 else [1] if r>1 else [])));d0=max(4,n//5);XX=[];YY=[]
        for a in np.unique((np.arange(int(O['nsh']))*p/O['nsh']).astype(int)):
            z=cl[p-a:len(cl)-a] if a else cl;U=inn(z.reshape(-1,p));cu=np.cumsum(U[:,::-1],1);Xf=np.stack([cu[:,k-1]/k for k in S],1)
            if a==0:x0=Xf[-1]
            XX.append(Xf[d0:-1]);YY.append(U[d0+1:])
        X_=np.concatenate(XX);Y_=np.concatenate(YY);X_=np.c_[X_[:,:-1]-X_[:,1:],X_[:,-1]];x0=np.r_[x0[:-1]-x0[1:],x0[-1]];sx=X_.std(0)+1e-9;G=X_.T@X_/sx/sx[:,None];lam=O['lam']*len(X_)+3*O['nsh'];c1=[]
        for a,b in zip(ed,ed[1:]):w=np.linalg.solve(G+lam*np.eye(len(S)),(X_/sx).T@Y_[:,a:b].mean(1));c1.append(float(w@(x0/sx)))
        mid=[(a+1+b)/2 for a,b in zip(ed,ed[1:])];cr[0]=np.interp(np.arange(1,p+1),mid,c1)
        if h>1:cr[1]=cr[0].mean()*O['d2']
    return ((F+cr)*hs).ravel()[:H],(s*hs).ravel()[:H],(R*hs).ravel(),qz
def carry(e,H,m):
    n=len(e);S=[1,4,12] if m>=12 else [1,3];s=np.median(abs(e))*1.48+1e-12;e=e.clip(-4*s,4*s);c0=np.r_[0,e.cumsum()];lo=max(S)+1;t=np.arange(max(lo,n-40*m),n-1);X=np.stack([(c0[t]-c0[t-k])/k for k in S],1);x0=np.array([(c0[n]-c0[n-k])/k for k in S]);kn=[];hh=[]
    ed=[a for a in(0,1,2,4,8,16,32,64,128,256) if a<H]+[H]
    for a,b in zip(ed,ed[1:]):
        hh.append((a+1+b)/2);b=min(b,n-lo-20)
        if b<=a or a>=2*m:kn.append(0.);continue
        j=t+b<=n;yy=(c0[t[j]+b]-c0[t[j]+a])/(b-a);A=X[j];G=A.T@A;lam=(.02*len(A)+30)*np.trace(G)/len(A)/len(S);kn.append(float(np.linalg.solve(G+lam*np.eye(len(S)),A.T@yy)@x0))
    return np.interp(np.log(np.arange(1,H+1)),np.log(hh),kn)
def one(y,H,m,freq):
    y=np.asarray(y,float);g=np.isfinite(y);v=y[g]
    if not len(v):return np.zeros((9,H))
    if v.min()==v.max():return np.full((9,H),v[0])
    y=np.interp(np.arange(len(y)),np.flatnonzero(g),v);pos=v.min()>=0;off=0.
    o_=v.min()-(O['neg']-1)*(np.median(v)-v.min())
    if O['neg'] and (not pos or O['all'] and o_>0):off=o_;y=y-off;v=v-off;pos=True
    tr=O['tr'] if pos else 0
    if tr==1:c=np.median(v[v>0])*O['c0'];fw=lambda a:np.log(a+c);bw=lambda a:(np.exp(a)-c).clip(0)
    elif tr==3:c=np.median(v[v>0]);c0=c*O['c0'];fw=lambda a:((a+c0)/c)**.25;bw=lambda a:(a.clip(0)**4*c-c0).clip(0)
    elif tr==2:c=v.max();fw=lambda a:np.sqrt(a/c);bw=lambda a:a.clip(0)**2*c
    else:fw=bw=lambda a:a
    p,P=cyc(m,freq)
    if len(y)<4*p:p,P=1,1
    if len(y)<6:return np.repeat(np.quantile(v,Q)[:,None],H,1)+off
    x=fw(y);mm=x.mean();sd=x.std()+1e-12;x=(x-mm)/sd;f,s,e,qz=core(x,H,p,P)
    if O['carry']==1 and p>1:f=f+carry(e,H,p)*O['carry']
    return bw((f+qz[:,None]*s)*sd+mm)+off
def predict(y,H,m,freq): # 只看最近一个月、看两个多月，各算一遍取平均
    if not O['mw'] or m<8 or len(y)<O['w2']*1.4*m:return one(y,H,m,freq)
    w=O['win'];a=one(y,H,m,freq);O['win']=O['w2'];b=one(y,H,m,freq);O['win']=w;return (a+b)/2
if __name__=='__main__':
    import sys;sys.path.insert(0,'v2');import bench as b;b.main(predict,O)
