# prog.py is the file that we scored. This copy adds one line for histories whose last 4,096 values are all missing.
# best13 = best12 加一条：一天一轮、又长时间贴在最低值上的（比如光伏，夜里全是零），不算“没有日夜规律”，不多掺近邻。
# best12 = best10 把 B1 换成 blind 的 B8（B7 补回认潮位节拍的开关）：同一批成员，但每条历史先往回截几天自考一遍，按谁准重分份额。慢三倍，更准。历史短时逐渐不掺它。
# best10 = best9 再加四样：① 自己认潮位，先减掉天文潮再预测，最后加回来（philosophy）；② 几分钟一格又没日夜规律的数据，多听 B1，再掺两成近邻（limits）；
# ③ 刚跳到一个少见的水平而且停得稳，按“停了多久”估计还停多久；④ 日、周数据补上去年同期的样子，只补我们没画够的一半。
# ⑤ 夏令时一年拨两次钟，按周往回找，每段挪到跟近期对齐（旧的只认得出一次）。
# 顺序：清一次性尖峰、对钟、换掉歇一天的日子 → 减天文潮 → best8 加 B1 加近邻 → 加回潮 → 卡住、状态、新水平、去年同期、月势头、宽窄 → 读数有顶有刻度的，取到刻度上（limits）。
import importlib.util,sys,numpy as np
R=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/best13/'
def _ld(n,p=None):s=importlib.util.spec_from_file_location('best13_'+n.replace('/','_'),f'{R}{n}.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
A=_ld('core');B=_ld('B8/prog');K=_ld('state');SK=_ld('stick');C1=_ld('m_once2');C2=_ld('m_clock');CK=_ld('clk');C3=_ld('oddday');NB=_ld('nb');PK=_ld('park');YR=_ld('yr');T1=_ld('m_tide_auto');T2=_ld('m_tide');SP=_ld('snapq')
K.O['n0']=500.
OPT=dict(b=(.4,.6),n=(0.,.2),tide=.3,lift=.15,odd=.4)
W=dict(Q=(1,1.25),W=(.93,.9),D=(1,.92),M=(1,1.1));W10=(1,1.15)   # 季、周、日、月；W10 是十秒左右一步的
def unit(freq):
    f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');k=f[:len(f)-len(u)];return int(k) if k else 1,u
def _try(f,y,*a):
    try:
        with np.errstate(all='ignore'):z=np.asarray(f(y.copy(),*a),float)
        return z if z.shape==y.shape and np.isfinite(z).any() else y
    except Exception:return y
def clean(y,m,freq):
    y=_try(C1.clean,y,m);x=_try(CK.align,y,m);y=_try(C2.align,y,m) if np.array_equal(np.nan_to_num(x),np.nan_to_num(y)) else x;z=_try(C3.clean,y,freq)
    if z is y or np.array_equal(np.nan_to_num(z),np.nan_to_num(y)):return y
    x=y[-4096:];g=np.isfinite(x);x=np.interp(np.arange(len(x)),np.flatnonzero(g),x[g]);return z if K.look(x,m)[0]>=OPT['odd'] else y
def stick(q,y,m):
    H=q.shape[1];p=SK.stay(y,H)
    if p is None:return q
    n=len(y);v=y[-1];e=1e-6*(np.nanstd(y)+abs(v))+1e-12;S=[]
    if m>=8:
        for d in range(1,min(n//m,28)):
            i=n-1-d*m
            if i<0 or not abs(y[i]-v)<=e:continue
            z=y[i+1:i+1+H];g=np.isfinite(z)&(abs(z-v)>e);k=np.argmax(g) if g.any() else len(z);r=np.zeros(H);r[:k]=1;S.append(r)
        if S:p=np.minimum(p,np.sum(S,0)/len(S))
    return SK.stick(q,y,p=p)
def lift(q,y,m,freq):
    x=y[np.isfinite(y)][-400:]
    if unit(freq)[1][:1]!='M' or unit(freq)[1]=='MIN' or len(x)<max(12,2*m):return q
    if 1<m<=len(x)//3:
        n=len(x);p=np.arange(n)[::-1]%m;l=np.convolve(np.pad(x,(m//2,m-1-m//2),'edge'),np.ones(m)/m,'valid')[:n];x=x-np.array([np.median((x-l)[p==j][-8:]) for j in range(m)])[p]
    d=x[-1]-np.median(x[-7:-1]);s=np.mean(abs(np.diff(x[-60:])))+1e-12;h=np.arange(1,q.shape[1]+1);return q+OPT['lift']*np.clip(d,-6*s,6*s)*h/(h+4)
def width(q,H,freq):
    k,u=unit(freq);w=W10 if u in('S','SEC') else W.get(u[:1]) if u!='MIN' else None
    if w is None:return q
    g=np.minimum(np.arange(1,H+1)/6,1) if H>12 else 1.;z=q-q[4];return q[4]+np.r_[z[:5]*(1+(w[0]-1)*g),z[5:]*(1+(w[1]-1)*g)]
def fill(y):
    x=y[-4096:];g=np.isfinite(x);return np.interp(np.arange(len(x)),np.flatnonzero(g),x[g])
def prep(y,H,m,freq):   # 收拾历史，返回（给程序看的历史，把预测换回来的函数）
    z=clean(y,m,freq);back=lambda q:q
    try:
        with np.errstate(all='ignore'):
            if T1.share(z,freq)>OPT['tide']:
                x,b=T2.remove(z,freq,H)
                if np.isfinite(x).sum()==np.isfinite(z).sum():z,back=x,b
    except Exception:pass
    return z,back
def day(freq):   # 一天有几格
    k,u=unit(freq);return dict(S=86400,SEC=86400,T=1440,MIN=1440,H=24).get(u,0)/max(k,1)
def share(y,m,H,freq=''):   # 一天切成 96 格以上、又没什么日夜规律的，多听从空白写起的那份，再掺两成近邻
    if m<96 or np.isfinite(y).sum()<50:return OPT['b'][0],0.
    x=fill(y)
    if len(x)<4*m:                # 不到四天：拿后一天跟前一天比，像就算有规律
        if len(x)<1.5*m:return OPT['b'][0],0.
        a,b=x[m:],x[:-m];r=float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else 0.
    else:r=K.look(x,m)[0]
    if day(freq)==m:              # 光伏一类：夜里贴着零，白天按点起来，算有规律
        v=y[-4096:];v=v[np.isfinite(v)];r+=(.6-min(r,.6))*float(np.clip((np.mean(v<=v.min()+1e-9*(abs(v).max()+1))-.2)/.3,0,1))
    u=float(np.clip((.6-r)/.3,0,1))*np.clip(2-np.arange(1,H+1)/m,0,1);return tuple(a+(b-a)*u for a,b in(OPT['b'],OPT['n']))
def _go(q,f,H,pos):
    try:
        with np.errstate(all='ignore'):r=np.asarray(f(q),float)
        return np.sort(np.maximum(r,0) if pos else r,0) if r.shape==(9,H) and np.isfinite(r).all() else q
    except Exception:return q
def post(q,y,H,m,freq):
    pos=np.nanmin(y)>=0
    for f in(lambda q:stick(q,y,m),lambda q:K.add(q,y,H,m),lambda q:PK.add(q,y,m,freq),lambda q:YR.add(q,y,freq),lambda q:lift(q,y,m,freq),lambda q:width(q,H,freq),lambda q:SP.snap(q,y)):q=_go(q,f,H,pos)
    return q
def parts(z,H,m,freq,n=1):   # 三家各自的预测；没有的给 None
    r=[]
    for M in(A,B,NB)[:2+bool(n)]:
        try:
            with np.errstate(all='ignore'):q=np.sort(np.asarray(M.predict(z.copy(),H,m,freq),float),0)
            r.append(q if q.shape==(9,H) and np.isfinite(q).all() else None)
        except Exception:r.append(None)
    return r+[None]*(3-len(r))
def mix(P,w):
    P=[(p,s) for p,s in zip(P,w) if p is not None and np.max(s)>0];return sum(p*s for p,s in P)/sum(s for _,s in P)
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];m=max(int(m),1);g=np.isfinite(y)
    if g.sum()<4 or np.ptp(y[g])==0:return A.predict(y,H,m,freq)
    if not g[-4096:].any():y=np.interp(np.arange(len(y)),np.flatnonzero(g),y[g]);g=np.isfinite(y)
    z,back=prep(y,H,m,freq);b,n=share(y,m,H,freq);P=parts(z,H,m,freq,np.max(n)>0)
    if P[0] is None and P[1] is None:return A.predict(y,H,m,freq)
    if P[0] is not None:b=b*float(np.clip(g.sum()/100-1,0,1))      # 历史不到 100 点不听 B8，到 200 点才听满：太短了它没法自考
    q=np.sort(back(mix(P,(1-b-n,b,n))),0);return post(np.maximum(q,0) if y[g].min()>=0 else q,y,H,m,freq)
