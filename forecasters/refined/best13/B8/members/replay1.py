import numpy as np
from scipy.special import ndtri
Q=np.arange(1,10)/10
# 每种看法的设定：pfl 历史里离目标时段远的回放打几折；pat 相似段投票的先验；psc 时段宽窄的力度；ess 有效样本打折；cl 清孤立尖刺；off 回放起点错开多少
BASE=dict(law=1.,st=1.,pfl=1.,pat=0.,psc=.5,ess=0.,cl=0,off=0.)

def periods(x,m,freq):
    n=len(x);f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');step=int(f[:len(f)-len(u)] or 1) or 1;P=[]
    def add(p):
        if 2<=p<=n//2 and p not in P:P.append(p)
    add(int(m))
    if u in('S','T','MIN','H','D','B'):
        s=dict(S=1,T=60,MIN=60,H=3600,D=86400,B=86400)[u]*step
        for d in(1,5 if u=='B' else 7):
            if d*86400%s==0:add(d*86400//s)
        if s>=86400:add(round((260 if u=='B' else 365.25)*86400/s))
    elif u[:1] in('W','M','Q'):add(round(dict(W=52,M=12,Q=4)[u[0]]/step))
    if n>=64 and len(P)<3: # 自相关里再找一个明显的峰
        d=np.diff(x);N=1<<(2*n-1).bit_length();c=np.fft.irfft(abs(np.fft.rfft(d-d.mean(),N))**2,N)[:n//4]
        if c[0]>0:
            c/=c[0];c[1:-1]*=(c[1:-1]>c[:-2])&(c[1:-1]>=c[2:]);c[:2]=c[-1]=0
            for p in P:c[p::p]=0
            j=c.argmax()
            if c[j]>max(.3,4/np.sqrt(n)) and all(p%j for p in P):add(int(j))
    return P[:3]

def paths(x,P,t,h,sparse,pat): # 候选路径：在起点 t 往前看 h 步，每种朴素办法各给一个数
    n=len(x);cs=np.r_[0.,x.cumsum()];end=cs[t];A=[];pr=[];lw=[];pos=x.min()>=0;last=x[t-1]
    def mean(w):k=np.minimum(w,t);return (end-cs[t-k])/k
    def put(a,w=1.,f=0.,c=0.,s=0.,z=3.):A.append(a);pr.append(w);lw.append((f,c,s,z))
    put(last,2.,.35)
    if sparse:put(np.zeros_like(end),1.,0,.02)
    w=1;k_=0
    while w<=n//3 and w<=260:
        a=mean(w) if w>1 else last
        if w>1:put(a,1.,0,[.03,.015,.007,.004][min(3,k_-1)],[.0,.012,.02,.012][min(3,k_-1)],25.)
        put(a+(a-mean(2*w))*(1-1/w+2*h/(w+h/3.)),.5,.1 if w==1 else 0.,[.003,.012,.005,.003,.002][min(4,k_)]);w*=4;k_+=1
    put(end/t,1.,0,.01,.05,40.)
    for p in P:
        r=t-p+(h-1)%p;put(x[r],1.,0,.01,.06);buf=np.zeros(n+(-n%p));buf[:n]=x;S=buf.reshape(-1,p).cumsum(0).ravel()
        def ph(i,k):j=i-k*p;return (S[i]-np.where(j<0,0.,S[j]))/k
        lv=mean(p);k=np.minimum(6,t//p);s=ph(r,k);put(s,1.,0,.01,.06,5.);base=mean(k*p);ad=s+(lv-base);put(ad,1.,0,.01,.05);cy=(h+p-1)//p
        put(ad+2*(lv-mean(2*p))*cy/(1+(cy-1)/3.),.22,0,.007);q=np.minimum(6,(t-1)//p);put(last+ph(r,q)-ph(t-1-p,q),.5,.13,.01)
        if n>5*p:k=np.minimum(48,t//p);s=ph(r,k);put(s,1.,0,.008,.06,25.);base=mean(k*p);put(s+(lv-base),1.,0,.008,.02,15.)
        if pat and n>=3*p+4 and p>=4:put(similar(x,p,t,h),pat,0,.13 if p==P[0] else .045)
        if pos:put(s*(lv/(base+1e-12)).clip(0,3),1.,0,.012,.03,5.)
    return np.array(A).T,np.array(pr),np.array(lw)

def similar(x,p,t,h): # 起点前一小段跟前几个周期的同一段比，越像的周期说话越响
    n=len(x);w=max(3,p//4);r=t-1+h;f=(h+p-1)//p;D=[];V=[]
    for c in range(1,min(9,(n-w)//p)+1):
        l=c*p;d=x[l:]-x[:-l];s1=np.r_[0.,d.cumsum()];s2=np.r_[0.,(d*d).cumsum()];e=(t-l).clip(0);k=(e-w).clip(0);m1=(s1[e]-s1[k])/w
        D.append(np.where((e-w>=0)&(c>=f),(s2[e]-s2[k])/w-.8*m1*m1,np.inf));V.append(x[(r-l).clip(0,n-1)]+m1)
    D=np.array(D);ok=np.isfinite(D);D=np.where(ok,D,0.);u=D.sum(0)/np.maximum(1,ok.sum(0))+1e-12;lo=np.where(ok,D,np.inf).min(0);lo=np.where(np.isfinite(lo),lo,0.)
    z=np.where(ok,np.exp(-(D-lo)/(.1*u)),0.);s=z.sum(0);miss=s<=0;return np.where(miss,x[t-1],(z*np.array(V)).sum(0)/(s+miss))

def fit(e,prior,rc,strength): # 每个距离段：留 22 条候选，加权绝对误差回归，份额和为 1
    risk=(rc[:,None,:]@abs(e))[:,0];b=np.arange(len(e))[:,None];keep=(risk/prior**.14).argsort(1)[:,:22];et=e.transpose(0,2,1)[b,keep];e=et.transpose(0,2,1);risk,prior=risk[b,keep],prior[b,keep]
    w=prior/(risk+1e-12);w/=w.sum(1,keepdims=True);j=np.arange(w.shape[1]);one=np.ones((*risk.shape,1))
    for _ in range(4):
        err=abs((e@w[:,:,None])[:,:,0]);sc=(rc*err).sum(1,keepdims=True)+1e-12;v=rc*sc/(err+.094*sc);C=(et*v[:,None])@e
        C[:,j,j]+=strength[:,None]*(C[:,j,j]+risk**2)/(2*prior)+1e-20;w=np.linalg.solve(C,one)[:,:,0];w/=w.sum(1,keepdims=True)
    return keep,w

def wq(a,m):
    o=a.argsort(-1);c=np.take_along_axis(m,o,-1).cumsum(-1);i=(c[...,None,:]<c[...,None,-1:]*Q[:,None]).sum(-1);return np.take_along_axis(np.take_along_axis(a,o,-1),i,-1)

def calib(x,t,f,err,mass,fut,eff,pt,pf): # 误差大小随近期起伏、预测高低、候选分歧变；除掉以后取分位
    n=len(x);cs=np.r_[0.,0.,abs(np.diff(x)).cumsum()];wd=min(48,n//4);ro=lambda i:(cs[i]-cs[np.maximum(1,i-wd)])/np.maximum(1,np.minimum(i-1,wd));ss=x.min()>=0 or x.max()<=0
    a=np.stack((ro(t),abs(f)*ss,pt),2);av=(mass[:,:,None]*a).sum(1,keepdims=True)+1e-12;z=(a/av-1).clip(-1,3);tg=(abs(err)/((mass*abs(err)).sum(1,keepdims=True)+1e-12)-1).clip(-1,3);M=(mass[:,:,None]*z).transpose(0,2,1)
    be=np.linalg.solve(M@z+(.04+1/eff)[:,None,None]*np.eye(3),M@tg[:,:,None]).clip(0,1);sc=(1+(z@be)[:,:,0]).clip(.3,3);q=wq((err/sc)[:,None],mass[:,None])[:,0];sm=1/np.sqrt(eff+1)
    q=q+sm[:,None]*(.6*(q-q[:,4:5])-q[:,4:5]);zn=np.stack((np.full_like(fut,ro(n)),abs(fut)*ss,pf),2);return q,(1+((zn/av-1).clip(-1,3)@be)[:,:,0]).clip(.3,3)

def inter(y,f0,mass,f): # 零很多的序列：直接借用“当时预测得差不多”的那些真值的分布
    u=(mass*abs(y-f0)).sum(1,keepdims=True)+1e-12;g=np.array([0.,.5,1.,2.,4.,8.]);d=(f0[:,None,:]/u[:,None]-g[:,None])/(.5+g[:,None]/4);kr=mass[:,None,:]/(1+d*d)**2;tr=(8*kr.sum(2)).clip(0,1);tr[:,-1]=0
    raw=wq(y[:,None,:],kr);z=(f/u).clip(0,g[-1]);j=np.searchsorted(g,z).clip(1)-1;a=(z-g[j])/(g[j+1]-g[j])
    def adj(k,pred):c=np.arange(len(k));l=j[k,c];r=a[k,c,None];w0=(1-r)*tr[k,l,None];w1=r*tr[k,l+1,None];return (1-w0-w1).clip(0)*pred+w0*raw[k,l]+w1*raw[k,l+1]
    return adj

def forecast(x,obs,h,P,sparse,O):
    n=len(x);st=max(2,n//8,max(P,default=1)+1);st=obs[min(np.searchsorted(obs,st-1),len(obs)-1)]+1
    if st>=n:return np.broadcast_to(np.quantile(x[obs],Q)[:,None],(9,len(h)))
    lim=min(h[-1],n//4,n-st);lo=np.unique(np.r_[1,(2*3.**np.arange(14)).astype(int)]);lo=lo[lo<=lim];hi=np.r_[lo[1:]-1,lim]
    ct=min(300 if h[-1]>=128 and n>=1024 else 768,3*len(obs));i=np.arange(ct);u=(i+(i*(np.sqrt(2)-1)+.5+O['off'])%1)/ct;v=(i*((np.sqrt(5)-1)/2)+.5+O['off']*1.7)%1
    ld=lo[:,None]+((hi-lo+1)[:,None]*v).astype(int);fi=np.searchsorted(obs,st+hi-1);av=len(obs)-fi;good=av>0;lo,hi,ld,fi,av=lo[good],hi[good],ld[good],fi[good],av[good]
    tg=obs[fi[:,None]+(u*av[:,None]).astype(int)];og=tg+1-ld
    if len(obs)<n:og=obs[np.searchsorted(obs,og)-1]+1;ld=tg+1-og
    A,pr,lw=paths(x,P,np.r_[og.ravel(),np.full(len(h),n)],np.r_[ld.ravel(),h],sparse,O['pat']);tr=A[:-len(h)].reshape(len(lo),ct,-1);fu=A[-len(h):];ce=(lo+hi)*.5
    rc=np.exp(2.*(tg-n)/(n-st));r0=rc/rc.sum(1,keepdims=True) # 近的回放更算数
    if O['pfl']<1: # 目标落在同一时段的回放更算数；时段规律越强，偏得越多
        for p in P[:2]:
            if p>=7:
                g=max(1,p//2 if p==P[0] else max(1,round(p/2/P[0]))*P[0]);a=abs(x[p:]-x[:-p]).mean();b=abs(x[g:]-x[:-g]).mean();fl=1-(1-O['pfl'])*min(1.,2*max(0.,1-a/(b+1e-12)))
                d=abs((tg-(n-1+ce)[:,None]+p/2)%p-p/2)-(hi-lo)[:,None]*.5;rc=rc*(fl+(1-fl)*np.exp(-(d.clip(0)/(.1*p))**2))
    if n>=256: # 当时的起伏跟现在差不多的回放更算数
        tv=np.r_[0.,0.,abs(np.diff(x)).cumsum()];k=np.minimum(og-1,32).clip(1);d=np.log(((tv[og]-tv[og-k])/k+1e-8)/((tv[n]-tv[n-32])/32+1e-8)).clip(-2,2);rc=rc*(.2+np.exp(-d*d))
    rc/=rc.sum(1,keepdims=True);eff=np.minimum(768,av)/(1+ld.mean(1)/4)*((r0**2).sum(1)/(rc**2).sum(1))**O['ess'];y=x[tg];tr=tr-y[:,:,None]
    hh=ld.mean(1)[:,None];pz=lw[:,0]*hh**-.5+lw[:,1]+lw[:,2]*(1-np.exp(-hh/lw[:,3]));pz*=pr.sum()/pz.sum(1,keepdims=True);pz=pz**O['law']*pr**(1-O['law'])
    kp,w=fit(tr,pz,rc,O['st']*(.03+2/np.sqrt(eff)));W=np.zeros((len(lo),len(pr)));W[np.arange(len(lo))[:,None],kp]=w;er=-(tr@W[:,:,None])[:,:,0];f=W@fu.T;ma=rc**.73;ma/=ma.sum(1,keepdims=True)
    aw=abs(W);tr+=er[:,:,None];tr*=tr;pt=np.sqrt((tr@aw[:,:,None])[:,:,0]);pf=np.sqrt((aw@(fu.T**2)-2*f*(aw@fu.T)+f*f*aw.sum(1,keepdims=True)).clip(0));q,sc=calib(x,og,y-er,er,ma,f,eff,pt,pf)
    if P and P[0]>=7: # 每个时段各有宽窄
        p=P[0];nb=min(p,24);bi=(tg%p)*nb//p;ab=abs(er)/((ma*abs(er)).sum(1,keepdims=True)+1e-12);num=np.bincount(bi.ravel(),(ma*ab).ravel(),nb);den=np.bincount(bi.ravel(),ma.ravel(),nb)
        sp=lambda a:np.convolve(np.r_[a[-1],a,a[0]],[.25,.5,.25],'valid');rr=(sp(num)+.02*len(lo))/(sp(den)+.02*len(lo));sc=sc*rr[((n-1+h)%p)*nb//p][None]**O['psc']
    if sparse:adj=inter(y,y-er,ma,f)
    R=np.searchsorted(ce,h).clip(0,len(ce)-1);L=np.maximum(R-1,0);mx=((h-ce[L])/np.maximum(1,ce[R]-ce[L])).clip(0,1)[:,None];tl=(h/ce[-1]).clip(1,4)[:,None]**.26;z=np.arange(len(h))
    def at(k):md=q[k,4:5];pred=f[k,z,None]+sc[k,z,None]*(md+tl*(q[k]-md));return adj(k,pred) if sparse else pred
    return ((1-mx)*at(L)+mx*at(R)).T

def clean(x,p): # 孤立尖刺换成邻近（或前后几个周期同一时刻）的中位数
    n=len(x);bad=np.zeros(n,bool)
    if n<40:return x
    def test(md):d=abs(x-md);s=np.median(d);s=s if s>0 else d.mean()*.5;b=d>8.88*s;return b if 0<b.mean()<=.02 else bad
    md=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x,3,'edge'),7),1);b=test(md)
    if p>=4 and n>=6*p:
        ix=np.arange(n);J=[x]
        for c in(-3,-2,-1,1,2,3):k=ix+c*p;J.append(x[np.where(k<0,k+7*p*(c<0),np.where(k>=n,k-7*p,k)).clip(0,n-1)])
        md=np.median(J,0);b=b|test(md)
    return np.where(b,md,x)

def one(y,H,m,freq,**o):
    O={**BASE,**o};ix=np.flatnonzero(np.isfinite(y));v=y[ix];lw,hg=v.min(),v.max()
    if lw==hg:return np.full((9,H),lw)
    gap=len(y)-1-ix[-1];ix=ix-ix[0];n=ix[-1]+1;bd=8*np.quantile(abs(v),.98,method='lower');s=max(-lw,hg);s=min(s,bd) if bd>0 else s;v=v.clip(-s,s)/s;x=v if len(v)==n else np.interp(np.arange(n),ix,v);h=np.arange(1,H+1)+gap
    if n<8 or len(v)<4:q=np.broadcast_to(np.quantile(v,Q)[:,None],(9,H))
    else:sp=lw>=0 and np.mean(v==0)>=.25;x=clean(x,int(m)) if O['cl'] and not sp else x;q=forecast(x,ix,h,periods(x,m,freq),sp,O)
    return np.maximum.accumulate(q.clip(0 if lw>=0 else -4,0 if hg<=0 else 4)*s,0)

def tmpl(z,p): # 最近 32 个整周期的平均形状，按噪声收缩
    c=min(len(z)//p,32);a=z[-c*p:].reshape(c,p);l=a.mean(1);a=a-l[:,None]-(l[-1]-l[0])/(c-1)*((np.arange(p)-(p-1)/2)/p)
    def sh(v):q=v.mean(0);return q*max(0.,1-2*((v-q)**2).sum()/(c*(c-1))/(q@q+1e-24))
    if p<24:return sh(a)
    r=p//24;u=np.concatenate((a[:,-r-1:],a,a[:,:r]),1).cumsum(1);lo=(u[:,2*r+1:]-u[:,:-2*r-1])/(2*r+1);return sh(lo)+sh(a-lo)

def deseason(y,H,m,freq,**o): # 看法：压缩后减掉季节形状和直线，剩下的再预测
    ok=np.isfinite(y);ix=np.flatnonzero(ok);y=y[ix[0]:];ok=ok[ix[0]:];n=len(y);v=y[ok]
    if len(v)<16:return one(y,H,m,freq,**o)
    pv=np.median(v[v>0]) if v.min()>=0 and v.max()>2*v.min() else 0;z=np.arcsinh(y/pv) if pv else y;w=z[ok];md=np.median(w);dv=np.quantile(abs(w-md),.995,method='lower');w=w.clip(md-8*dv,md+8*dv) if dv>0 else w
    z=np.interp(np.arange(n),np.flatnonzero(ok),w);ix=np.arange(n+H);fx=np.zeros(n+H)
    for p in sorted(periods(z,m,freq)):
        if n>=2*p:q=tmpl(z,p)[(ix-n)%p];fx+=q;z=z-q[:n]
    t=ix-(n-1)/2;a=t[:n];b=(a@z)/(a@a);b*=min(1.,b*b*(a@a)/(n*z.var()+1e-24));t[n:]=a[-1]+n*np.log1p((t[n:]-a[-1])/n);fx+=b*t;z=np.where(ok,z-b*a,np.nan)
    if not np.nanmax(abs(z))>0:return one(y,H,m,freq,**o)
    q=one(z,H,m,freq,**o)+fx[n:];return np.sinh(q.clip(-30,30))*pv if pv else q

def ranked(f,c,y,H,m,freq,**o): # 看法：按名次换成正态分数再预测，按历史分布换回来，两端用尾部坡度外推
    ok=np.isfinite(y);v=y[ok];u,iv,k=np.unique(v,return_inverse=True,return_counts=True)
    if len(u)<12:return one(y,H,m,freq,**o)
    z=ndtri((k.cumsum()-k/2)/len(v));x=np.full(len(y),np.nan);x[ok]=z[iv]+c;q=f(x,H,m,freq,**o)-c;k=max(2,len(u)//20);a=(u[k]-u[0])/(z[k]-z[0]);b=(u[-1]-u[-1-k])/(z[-1]-z[-1-k]);return np.interp(q,z,u)+a*np.minimum(q-z[0],0)+b*np.maximum(q-z[-1],0)

def pool(qs,ws): # 按概率混合：所有分位点摊在一起重新取分位
    z=np.concatenate(qs);w=np.repeat(ws,9)/9/np.sum(ws);i=z.argsort(0);z=np.take_along_axis(z,i,0);w=w[i];c=w.cumsum(0)-w/2;j=(c[None]<Q[:,None,None]).sum(1).clip(1,len(z)-1);l=np.take_along_axis(c,j-1,0);r=np.take_along_axis(c,j,0);a=((Q[:,None]-l)/(r-l+1e-300)).clip(0,1);return (1-a)*np.take_along_axis(z,j-1,0)+a*np.take_along_axis(z,j,0)

def voices(y,H,m,freq,v):
    pos=v.min()>=0;s=v.max() if pos else 1.;a=dict(pfl=.3,pat=.5,ess=.487,cl=1,off=.1);r=one(np.sqrt(y/s),H,m,freq,**a)**2*s if pos else one(y,H,m,freq,**a)
    return [r,deseason(y,H,m,freq,psc=.88,off=.718),ranked(one,10,y,H,m,freq,pfl=.1,pat=1.,off=.336),ranked(deseason,-4,y,H,m,freq,off=.954)],[1.376,1.5,1.,1.]

def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];v=y[np.isfinite(y)]
    if not len(v):return np.zeros((9,H))
    if v.min()==v.max():return np.full((9,H),v[0])
    with np.errstate(all='ignore'):qs,ws=voices(y,H,m,freq,v);q=pool([np.nan_to_num(z.clip(0) if v.min()>=0 else z) for z in qs],np.array(ws))
    if v.min()>=0 and np.all(v==np.rint(v)):q=np.rint(q)
    return np.maximum.accumulate(q,0)

def view(k,y,H,m,freq): # 四种看法之一；历史短、要预测很远时收得更紧
    y=np.asarray(y,float);v=y[np.isfinite(y)];lg=H>=100 and 4*H>len(y);a=dict(law=.5,st=4.) if lg else dict(law=0.,st=1.);a.update(O)
    o=v.min()-.05*(np.median(v)-v.min()) if v.min()<0 else 0.;y=y-o;v=v-o
    if v.min()==v.max():return np.full((9,H),v[0]+o)
    with np.errstate(all='ignore'):
        if k==0:s=v.max();q=one(np.sqrt(y/s),H,m,freq,pfl=.3,pat=.5,ess=.487,cl=1,off=.1,**a)**2*s
        if k==1:q=deseason(y,H,m,freq,psc=.88,off=.718,**a)
        if k==2:q=ranked(one,10,y,H,m,freq,pfl=.1,pat=1.,off=.336,**a)
        if k==3:q=ranked(deseason,-4,y,H,m,freq,off=.954,**a)
    return np.sort(np.nan_to_num(q),0).clip(0)+o
O={}
