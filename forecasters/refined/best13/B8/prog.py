"""第二轮的组合。每条历史先往回截几天，让所有成员自考一遍，按“谁准、谁跟别人互补”重分份额，再正式预测。历史有负数时先平移。"""
import importlib.util,os,re
import numpy as np
from scipy.special import ndtri
Q=np.arange(1,10)/10
NEW=1.,.7,.5;LAM=.2;SP=1,4
def share(n,H,m,h,day,g): # 各成员的默认份额。n 历史长，h 提前几步，day 一轮是不是一天，g 有多少起伏不合日历。g 大时份额几乎全给节拍成员
    lg=H>=100 and 4*H>n;near=.25+.75*np.minimum(h/m,1);d=day and n>=8*m;o=0. if lg else 1.
    s={'replay1.0':.23,'replay1.1':.16,'replay1.2':.16,'replay1.3':.15,'replay2.0':.1,'replay2.1':.05,'replay2.2':.1,'replay2.3':.05,'spectrum':.6 if lg else .3,'filter':.25,'amplitude':.25,'block':.15*o,'block.half':.15*o,'block.log':.15*o,'neighbor':.2*o,'longrun':1. if lg else .15,'day':1.1*d*near,'day.rank':.5*d*near,'wave':.6*d*near,'smooth':.6*(m<20),'beat':(.1*o+20*np.clip((g-.25)/.2,0,1))*(m>=20 and n>=300)};return s

def _load(n):
    s=importlib.util.spec_from_file_location('m_'+n,os.path.join(os.path.dirname(os.path.abspath(__file__)),'members',n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
M={n:_load(n) for n in('replay1','replay2','spectrum','filter','block','amplitude','neighbor','longrun','day','wave','smooth','beat')}

def _pool(qs,ws): # 按概率混合：所有分位点摊在一起，带着份额（可随步数变）重新取分位
    x=np.array(qs);w=np.array(ws);z=x.reshape(-1,x.shape[2]);i=z.argsort(0);z=np.take_along_axis(z,i,0);p=np.take_along_axis(np.repeat(w/w.sum(0)/9,9,0),i,0);c=p.cumsum(0)-p/2;j=(c[None]<Q[:,None,None]).sum(1).clip(1,len(z)-1);l=np.take_along_axis(c,j-1,0);r=np.take_along_axis(c,j,0);a=((Q[:,None]-l)/(r-l+1e-300)).clip(0,1);return (1-a)*np.take_along_axis(z,j-1,0)+a*np.take_along_axis(z,j,0)

def oneday(m,freq): # 一轮是不是正好一天
    k=re.match(r'(\d*)([A-Z]+)',str(freq).upper().split('-')[0]);s={'S':1,'T':60,'MIN':60,'H':3600}.get(k[2],0) if k else 0;return s*int(k[1] or 1)*m==86400 if s else False

def offbeat(y,m): # 历史里“对不上日历的节拍”占多少起伏，比如潮位
    v=y[np.isfinite(y)]
    if len(v)<300:return 0.
    y=np.interp(np.arange(len(y)),np.flatnonzero(np.isfinite(y)),v)[-2200:];n=len(y);x=(y-y.mean())/(y.std()+1e-12);F,c,r=M['beat'].lines(x);K=len(F)
    if not K:return 0.
    p=(c[1:K+1]**2+c[K+1:]**2)/2;q=7*m if m>=24 else 7 if m==1 else m;o=(abs(F*q-np.round(F*q))/q>1./n)&(F>3/n);return p[o].sum()/(p.sum()+r.var())

def far(q,y,s=1.): # 越远越把整组分位数挪到“平均值等于中位数”；零很多的历史不挪
    v=y[np.isfinite(y)];h=np.arange(1,q.shape[1]+1);q=q-s*h/(h+60)*np.clip(1.5-10*np.mean(v==0),0,1)*(q.mean(0)-q[4]);return q.clip(0) if v.min()>=0 else q

def _half(f,y,H,m,freq): # 隔点抽样：奇数步、偶数步各用一条历史
    if len(y)<400 or m%2 or m<4 or H<4:return f(y,H,m,freq)
    q=np.empty((9,H));h=H//2+1;q[:,1::2]=f(y[::-1][::2][::-1],h,m//2,freq)[:,:H//2];q[:,0::2]=f(y[::-1][1::2][::-1],h,m//2,freq)[:,:(H+1)//2];return q

def _log(f,y,H,m,freq): # 取对数再预测
    v=y[np.isfinite(y)]
    if v.min()<0:return f(y,H,m,freq)
    s=np.median(v[v>0]);c=0 if v.min()>0 else 1;return s*(np.exp(f(np.log(y/s+c),H,m,freq).clip(-50,50))-c).clip(0)

def _rank(f,y,H,m,freq): # 名次眼镜：历史按名次换成正态分数，预测完按历史分布换回来
    ok=np.isfinite(y);v=y[ok];v_=v[-90*m:];u,k=np.unique(v_,return_counts=True)
    if len(u)<12:return f(y,H,m,freq)
    z=ndtri((k.cumsum()-k/2)/len(v_));x=np.full(len(y),np.nan);x[ok]=np.interp(v,u,z);O=M['day'].O;p=O['tr'],O['neg'];O['tr']=0;O['neg']=0.
    try:q=f(x,H,m,freq)
    finally:O['tr'],O['neg']=p
    c=max(2,len(u)//20);a=(u[c]-u[0])/(z[c]-z[0]);b=(u[-1]-u[-1-c])/(z[-1]-z[-1-c]);r=np.interp(q,z,u)+a*np.minimum(q-z[0],0)+b*np.maximum(q-z[-1],0);return r.clip(0) if v.min()>=0 else r

def _win(f,w,y,H,m,freq): # 按天高斯过程只看最近 w 天
    O=M['day'].O;p=O['win'];O['win']=w
    try:return f(y,H,m,freq)
    finally:O['win']=p

def _one(k,y,y1,o,H,m,freq): # 一个成员的九条分位数
    n,_,s=k.partition('.');A=M[n]
    if n in('replay1','replay2'):q=A.view(int(s),y1,H,m,freq)
    elif n=='day':q=_rank(A.predict,y,H,m,freq) if s=='rank' else _win(A.predict,int(s),y,H,m,freq) if s else A.predict(y,H,m,freq)
    elif n in('wave','beat'):q=A.predict(y,H,m,freq)
    else:q=(_half if s=='half' else _log)(A.predict,y1,H,m,freq) if s else A.predict(y1,H,m,freq)
    q=np.sort(np.asarray(q,float),0);return q if n in('day','wave','beat') else q.clip(0)+o

def _all(ks,y,H,m,freq): # 所有成员各预测一遍；出错或非数的不算
    v=y[np.isfinite(y)];o=v.min()-.05*(np.median(v)-v.min()) if v.min()<0 else 0.;y1=y-o;r={} # 有负数：先移到非负，开方、对数才用得上
    for k in ks:
        try:
            q=_one(k,y.copy(),y1.copy(),o,H,m,freq)
            if q.shape==(9,H) and np.isfinite(q).all():r[k]=q
        except Exception:pass
    return r

def exam(S,y,H,m,freq): # 自考：最近三天每天考一次，再从七天前考到今天（低频只考两次），看哪组份额混出来的 CRPS 最小，往默认份额收
    K=[k for k in S if S[k].max()>0];n=len(y);A=0.;D=0.;p=0.;tot=0.;hi=m>=20;CUT=[((c+1)*m,min(H,m),u) if hi else (H+c*max(1,H//2),H,u) for c,u in enumerate(NEW if hi else NEW[:2])]+([(7*m,min(H,7*m),1.)] if hi else [])
    for d,he,u in CUT: # 从倒数第 d 步出发，考 he 步，这份卷占 u
        e=n-d;h=y[:max(e,0)];t=y[max(e,0):max(e,0)+he];g=np.flatnonzero(np.isfinite(t));v=h[np.isfinite(h)]
        if len(h)<max(2*he if hi else 3*he,4*m if hi else 12) or len(v)<12 or len(g)<max(1,he//2) or v.min()==v.max():continue
        r=_all(K,h,he,m,freq)
        if len(r)<len(K):continue
        g=g[np.unique(np.linspace(0,len(g)-1,min(len(g),24)).astype(int))];X=np.array([r[k][:,g] for k in K]);t=t[g];w=np.array([S[k][:he][g].mean() for k in K]);w=w/w.sum();a=abs(X-t).mean((1,2));c=np.zeros((len(K),)*2)
        for j in range(len(g)): # E|X-X'| 由分布函数积分得到
            v=X[:,:,j].ravel();i=v.argsort();b=np.zeros((len(v),len(K)));b[np.arange(len(v)),np.repeat(np.arange(len(K)),9)[i]]=1/9;b=b.cumsum(0)[:-1];q=(b*np.diff(v[i])[:,None]).T;z=q.sum(1);c+=(z[:,None]+z[None]-2*q@b)/len(g)
        b=w@a-.5*w@c@w # 每份卷先按默认份额的成绩归一再加，越近的卷越重
        if np.isfinite(b) and b>0:A=A+u*a/b;D=D+u*c/b;p=p+u*w;tot+=u
    if not tot:return {}
    A,D,p=A/tot,D/tot,p/tot+1e-12;l=np.log(p);w=p.copy()
    for _ in range(60):g=A-D@w;g=g-(w*g).sum();x=np.log(w+1e-12);x=x-.5*(g+LAM*(x-l));w=np.exp(x-x.max());w/=w.sum()
    return dict(zip(K,w/p))

def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];v=y[np.isfinite(y)];m=max(1,int(m))
    if not len(v):return np.zeros((9,H))
    if v.min()==v.max():return np.full((9,H),v[0])
    big=abs(v).max()
    with np.errstate(all='ignore'):
        if big>1e100 or big<1e-100:return np.nan_to_num(predict(y/big,H,m,freq)*big)
        try:g=offbeat(y,m) if m>=20 else 0.
        except Exception:g=0.
        S={k:s*np.ones(H) for k,s in share(len(y),H,m,np.arange(1.,H+1),oneday(m,freq),g).items() if np.max(s)>0};lg=H>=100 and 4*H>len(y);r=_all(S,y,H,m,freq)
        if not r:return np.repeat(np.quantile(v,Q)[:,None],H,1)
        try:e={} if lg else exam({k:S[k] for k in r},y,H,m,freq)
        except Exception:e={}
        q=far(_pool(list(r.values()),[S[k]*e.get(k,1.)+1e-12 for k in r]),y,.5 if lg else 1.)
    k=min(4*m,H)
    if lg and m>=20 and 4*k<=len(y): # 长预测的头几天当成一道短题单独做（能用上全部成员和自考），再平滑接上
        z=np.arange(1,k+1);w=np.clip((SP[1]*m-z)/((SP[1]-SP[0])*m),0,1);q[:,:k]=(1-w)*q[:,:k]+w*predict(y,k,m,freq)
    if v.min()>=0 and np.all(v==np.rint(v)):q=np.rint(q)
    return np.maximum.accumulate(q,0)
