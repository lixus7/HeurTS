# best7 再加三样：③ 掺两成“按天高斯过程”（来自 blind 的 v2/day12）：一天当一行，水平和形状随天怎么变、星期几之间多像，用最大似然当场学；
# ④ 按天或更粗的数据，再看一眼最近四分之一的历史；⑤ 远处推消退减半，范围收窄 5%，外来份额加到一半、信任门槛收紧。前两样是：
# ① eda 和 K8 各多看一眼开过平方的历史，中间线朝那一眼挪一半（有地板的数据峰会按比例缩放，地板不动）；
# ② 掺进从空白写起的四份程序（来自 blind 的 A4）：平常掺“振幅”和“整段映射”，预测很长而历史不够长时掺“长预测骨架、频谱、振幅”。
# 外来的几份跟我们差得比我们自己的范围还大时，自动少听。对所有序列同一种算法，不看数据名。源码快照在 best8/
import importlib.util,numpy as np
R=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/'
def _ld(n):s=importlib.util.spec_from_file_location('best13_'+n,f'{R}{n}.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
_M=[_ld(n) for n in('phy2','eda','phi','ind2','K8')];_S=[_ld(n) for n in('K5','A5','K4')];_E=_M[1];_K=_ld('krig');_P=_ld('early');_T=_ld('still');_X={n:_ld(n) for n in('amplitude','block','longrun','spectrum')}
_G=_ld('dgp')
OPT=dict(a=.5,c=.2,al=.35,sq=.5,g=.2,gc=.4,near=.25,krig=.5,wd=.95)
def _run(m,y,H,s,f):
    try:
        with np.errstate(all='ignore'):q=np.sort(np.asarray(m.predict(y.copy(),H,s,f),float),0)
    except Exception:return None
    return q if q.shape==(9,H) and np.isfinite(q).all() else None
def _ma(x,p):
    if p<=1:return x
    H=len(x);s=np.r_[0.,np.cumsum(x)];a=(s[p:]-s[:-p])/p;l=(p-1)//2;return np.r_[np.repeat(a[0],l),a,np.repeat(a[-1],H-l-len(a))]
def _mid(P):   # 范围形状取平均，整组平移到各份九条线混在一起的正中间
    P=np.asarray(P,float);b=P.mean(0);return b+np.median(P.reshape(-1,P.shape[2]),0)-b[4] if len(P)>2 else b
def _floor(y,p):   # 开平方从哪里算起：全非负从零算；有负数时，每天都落回同一低处才算有地板
    g=y[np.isfinite(y)]
    if len(g)<8 or np.ptp(g)==0:return None
    if g.min()>=0:return 0.
    n=len(y)//p
    if p<8 or n<4:return None
    D=y[len(y)-n*p:].reshape(n,p);D=D[np.isfinite(D).any(1)];d=np.nanmin(D,1)
    return g.min() if np.median(d-d.min())/(np.percentile(g,98)-d.min()+1e-12)<.12 else None
def more(q,P,y,H,m,freq):
    """q 是五份合成的结果，P 是五份各自的；返回加了两样以后的"""
    b0=q;g=np.isfinite(y);v=y[g]
    if len(v)<8 or np.ptp(v)==0:return q
    pos=v.min()>=0;fl=_floor(y,int(m));k=OPT['sq']
    if k and fl is not None:
        z=np.sqrt(np.maximum(y-fl,0));d=[]
        for j in(1,4):
            u=_run(_M[j],z,H,m,freq) if P[j] is not None else None;d.append(np.zeros(H) if u is None else np.maximum(u[4],0)**2+fl-P[j][4])
        q=q+k*np.mean(d,0)
    s=np.clip(4*H/len(y)-1,0,1)*np.clip(H/48-1,0,1);sp=(b0[7]-b0[1]).mean()+1e-12;C={}      # s：预测长度相对历史有多长
    for ns,a,c,cn in((('amplitude','block'),OPT['a']*(1-s),OPT['c'],.5),(('longrun','spectrum','amplitude'),OPT['al']*s,None,1.)):
        if a<=0:continue
        d=0.
        for n in ns:
            if n not in C:C[n]=_run(_X[n],y,H,m,freq)
            d=d+(0. if C[n] is None else (np.maximum(C[n],0) if pos else C[n])-b0)/len(ns)
        if np.ndim(d)<2:continue
        u=1. if c is None else 1/(1+(abs(d[4]).mean()/sp/c)**4);q=q+a*u*((1-cn)*d+cn*d[4])
    q1=q;sp=(q1[7]-q1[1]).mean()+1e-12;x=_run(_G,y,H,m,freq)
    if x is not None:d=x-q1;q=q+OPT['g']/(1+(abs(d[4]).mean()/sp/OPT['gc'])**4)*(.5*d+.5*d[4])
    if str(freq).upper().split('-')[0].lstrip('0123456789') not in('S','SEC','T','MIN','H'):
        p=int(m);L=max(len(y)//4,28*p if p>=8 else 0,200)
        if L<=.8*len(y):
            e=[]
            for j in(0,1,4):u=_run(_M[j],y[-L:],H,m,freq) if P[j] is not None else None;e.append(np.zeros((9,H)) if u is None else u-P[j])
            q=q+OPT['near']*np.mean(e,0)
    return q if np.isfinite(q).all() else b0
def fin(P,U,y,H,m,freq,ext=1):
    """P 是五份的分位数（出错的给 None），U() 给短历史用的几份"""
    n=len(y);I=[p for p in P if p is not None]
    if not I:return np.repeat(np.nan_to_num(np.nanmedian(y) if np.isfinite(y).any() else 0.)*np.ones((1,H)),9,0)
    q=_mid(I);h=np.arange(1,H+1);ps=_E.periods(m,freq,n);g=np.flatnonzero(np.isfinite(y));pos=len(g)>0 and y[g].min()>=0
    if ext:q=more(q,P,y,H,m,freq)
    w=.8*np.clip(2-n/100,0,1)
    if w>0:
        u=[p for p in [P[4]]+U() if p is not None]
        if u:q=q*(1-w)+_mid(u)*w
    if len(g)<4 or np.ptp(y[g])==0:return np.sort(q,0)
    if n>=200:
        x=np.interp(np.arange(n),g,y[g]);sc=x.std();z=x/sc;F=np.zeros(H);t=np.arange(n+H)-n;c=np.clip(n/200-1,0,1)
        for p in ps:e=_E.template(z,p)[t%p];z=z-e[:n];F+=e[n:]
        u=(F+np.clip(_K.krig(z,H),z.min(),z.max()))*sc;r=q+_ma(u-q.mean(0),min(min([p for p in ps if p>=4],default=1),H))*h/(h+n/4)*c*OPT['krig']
        if pos:r=np.maximum(r,0)
        r=r+((F+np.median(z))*sc-r.mean(0))*.5*c*(h/(h+n/2))**2
        if np.isfinite(r).all():q=r
    if pos:q=np.maximum(q,0)
    return np.sort(_T.still(np.sort(_P.shift(np.sort(q,0),y,H,freq),0),y,m),0)
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];q=fin([_run(g,y,H,m,freq) for g in _M],lambda:[_run(g,y,H,m,freq) for g in _S],y,H,m,freq)
    r=q[4]+(q-q[4])*OPT['wd'];g=np.isfinite(y);return np.sort(np.maximum(r,0) if g.any() and y[g].min()>=0 else r,0)
