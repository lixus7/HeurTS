import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtri
O=dict(law=1.,S=300,nn=9,start=5,rec=1.5,eta=1.5,its=25,lam=.05,neff=2.,al1=.5,al2=.18,al3=.05,trd=1.,phi=3.,ks=3,k1=1,k2=4,k3=16,tau=.0,dis=1.,rough=1.,lvl=1.,phs=1.,bias=1.,wid=.6,mpow=.6,tail=.25,
 raw=1.,root=1.,p0=1.,ptr=.6,pmean=.7,plast=1.5,srg=.05,spz=.3,hot=1.,pmom=.6,floor=.02,eps=.1,blend=0.,gm=1.,log=0.,pfl=1.,pwd=.1,gate=2.,att=0.,atau=.1,afrac=.25,mult=0.,wbg=0.,sgk=8.,off=0.)
Q=np.arange(1,10)/10
def periods(x,m,freq):
    n=len(x);f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');k=int(f[:len(f)-len(u)] or 1);P=[m];s=dict(S=1,T=60,MIN=60,H=3600,D=86400,B=86400).get(u)
    if s:P+=[d*86400/(s*k) for d in((1,7) if s*k<86400 else (7,365.25))]
    elif u[:1] in('W','M','Q'):P+=[dict(W=52.18,M=12,Q=4)[u[0]]/k]
    P=sorted({int(round(p)) for p in P if 2<=p<=n/2.2})
    if len(P)<2 and n>=80:
        z=x-lfilter([.05],[1,-.95],x,zi=[x[0]*.95])[0];N=1<<(2*n-1).bit_length();c=np.fft.irfft(abs(np.fft.rfft(z,N))**2,N)[:n//3];i=np.flatnonzero((c[2:-1]>c[1:-2])&(c[2:-1]>=c[3:]))+2
        if len(i):
            j=int(i[c[i].argmax()])
            if c[j]>max(.3,4/n**.5)*c[0] and all(j%p and p%j for p in P):P.append(j)
    return P[:3]
def experts(x,P,t,h): # t: 已知点数, h: 领先步数 -> (Q,E) 预测, 先验
    n=len(x);cs=np.r_[0.,x.cumsum()];F=[];pr=[];ix=np.arange(n);last=t-1
    sh=[(None,0)]+[(p,k) for p in P for k in sorted({int(O['k1']),int(O['k2']),int(O['k3'])}) if k==1 or (k-1)*p<n*.6]
    for p,k in sh:
        if p is None:d=x;s=0.;pw=O['p0']
        else:
            buf=np.zeros(n+(-n%p));buf[:n]=x;S=buf.reshape(-1,p).cumsum(0).ravel()
            def ph(i,kk):j=i-kk*p;a=np.where(i>=0,S[i.clip(0)],0.);return (a-np.where(j>=0,S[j.clip(0)],0.))/kk
            kk=np.minimum(k,np.maximum(1,ix//p));lo=(ix-kk*p).clip(0);b=np.where(ix>=p,ph(ix-p,kk)-(cs[ix]-cs[lo])/np.maximum(1,ix-lo),0.);d=x-b
            c0=(h-1)//p+1;r=t-1+h-c0*p;kq=np.minimum(k,np.maximum(1,t//p));kq=np.minimum(kq,np.maximum(1,r//p+1));s=np.where(r>=0,ph(r,kq),x[last])-(cs[t]-cs[(t-kq*p).clip(0)])/np.minimum(t,kq*p);pw=1.
        al=[O['al1'],O['al2'],O['al3']];E=[lfilter([a],[1,a-1],d,zi=[d[:max(1,min(n,int(1/a)))].mean()*(1-a)])[0][last] for a in al];cd=np.r_[0.,d.cumsum()]
        F.append(d[last]+s);pr.append(pw*O['plast'])
        for e in E:F.append(e+s);pr.append(pw)
        F.append(cd[t]/t+s);pr.append(pw*O['pmean'])
        if O['ptr']>0:
            for i,(a,b) in enumerate(((0,1),(1,2))):
                g=(E[a]-E[b])/((1-al[b])/al[b]-(1-al[a])/al[a]);T=O['phi']/al[a];F.append(E[a]+s+O['trd']*g*((1-al[a])/al[a]+h/(1+h/T)));pr.append(pw*O['ptr'])
    if O['att']>0:
        for p in P[:2]:
            if p>=4 and n>=3*p+4:
                w=max(3,int(p*O['afrac']));r=last+h;c0=(h-1)//p+1;D=[];V=[]
                for c in range(1,min(16,(n-w)//p)+1):
                    l=c*p;d=x[l:]-x[:-l];s1=np.r_[0.,d.cumsum()];s2=np.r_[0.,(d*d).cumsum()];e=(t-l).clip(0);k=(e-w).clip(0);m1=(s1[e]-s1[k])/w;D.append(np.where((e-w>=0)&(c>=c0),(s2[e]-s2[k])/w-.8*m1*m1,1e9));V.append(x[(r-l).clip(0,n-1)]+m1)
                D=np.array(D);g=D<1e9;u=(D*g).sum(0)/np.maximum(1,g.sum(0))+1e-12;z=np.exp(-((D-D.min(0))/(O['atau']*u)).clip(0,50))*g;q=z.sum(0);F.append(np.where(q>0,(z*np.array(V)).sum(0)/(q+1e-300),x[last]));pr.append(O['att']*3)
    if O['pmom']>0: # 惯性：最近一段的走势按比例延续一阵
        for w in(1,3,8):
            if n>6*w:
                d=x[last]-x[(last-w).clip(0)]
                for a in(.5,1.):F.append(x[last]+a*d*np.minimum(h/w,O['gm']));pr.append(O['pmom'])
    return np.array(F).T,np.array(pr)
def wq(v,w): # 行内加权分位 (...,N)
    i=v.argsort(-1);z=np.take_along_axis(v,i,-1);c=np.take_along_axis(w,i,-1).cumsum(-1);c=(c-np.take_along_axis(w,i,-1)/2)/c[...,-1:];return np.stack([np.interp(Q,a,b) for a,b in zip(c,z)])
def vote(F,y,rc,pr,ne): # 非负份额、和为 1，绝对误差加对先验的熵惩罚；乘性更新
    e=F-y[:,:,None];risk=(rc[:,:,None]*abs(e)).sum(1);b=risk.min(1,keepdims=True)+O['floor']*np.median(risk,1)[:,None]+1e-9;w=pr*np.exp(-O['hot']*np.sqrt(ne)[:,None]*(risk/b-1).clip(0,20));w/=w.sum(1,keepdims=True);w=.98*w+.02*pr/pr.sum(1,keepdims=True);lp=np.log(w);u=risk.mean(1)[:,None]+1e-12;lam=O['lam']*(1+8/ne)[:,None]
    for i in range(int(O['its'])):
        r=(e@w[:,:,None])[:,:,0];m=(rc*abs(r)).sum(1,keepdims=True)+1e-9;g=((rc*r/(abs(r)+O['eps']*m))[:,None,:]@e)[:,0]/m;lw=np.log(w);lr=O['eta']/(1+i/8);lw=lw-lr*(g-(w*g).sum(1,keepdims=True)+lam*(lw-lp));w=np.exp((lw-lw.max(1,keepdims=True)).clip(-40));w/=w.sum(1,keepdims=True)
    return w
def types(P,n,E): # 每条候选路径属于哪一种：0 最后一个值，1 到 3 快慢平滑，4 长期平均，5 6 带坡度，7 找像的，8 惯性
    o=[]
    for p,k in [(None,0)]+[(p,k) for p in P for k in sorted({int(O['k1']),int(O['k2']),int(O['k3'])}) if k==1 or (k-1)*p<n*.6]:
        w=O['p0'] if p is None else 1.;o+=[(0,w),(1,w),(2,w),(3,w),(4,w)]+([(5,w),(6,w)] if O['ptr']>0 else [])
    e=E-len(o)-(6 if O['pmom']>0 and n>48 else 4 if O['pmom']>0 and n>18 else 2 if O['pmom']>0 and n>6 else 0);return np.array(o+[(7,1.)]*e+[(8,1.)]*(E-len(o)-e),float)
def prior(pr,h,ty): # 提前越远，该看越长的记忆：最后一个值的份额掉得快，长期平均的份额涨上来，顺势外推只在头几步有用
    p=np.repeat(pr[None]/pr.sum(),len(h),0)
    if O['law']<=0:return p
    a=1-np.exp(-h/7);b=1-np.exp(-h/10);W=np.array([.07+.41/h,.06+.05/h,.06+.05*a,.06+.27*a,.07+.37*b,.012+.02/h,.018+0*h,.05+.05*a,.02+.15/h**.8]).T
    g=np.array([(ty[:,0]==k)*ty[:,1] for k in range(9)]);g=g/np.maximum(g.sum(1,keepdims=True),1e-9);q=W@g;q/=q.sum(1,keepdims=True);q=p**(1-O['law'])*q**O['law'];return q/q.sum(1,keepdims=True)
def core(x,ob,H,gap,P,sparse,pos):
    n=len(x);h=np.arange(1,H+1)+gap;hm=min(h[-1],max(1,n//4));no=np.unique(np.round(np.geomspace(1,hm,int(O['nn']))).astype(int));st=max(int(n/O['start']),min(max(P,default=2)+2,n//2),3);S=int(min(O['S'],max(12,2*len(ob))));i=np.arange(S);G=len(no)
    ed=np.r_[no,no[-1]+1];u=(i+(i*.41421356+.5+O['off'])%1)/S;v=(i*.61803399+.5+O['off']*1.7)%1
    lo=np.r_[1,np.ceil(np.sqrt(no[1:]*no[:-1])).astype(int)] if G>1 else np.array([1]);hi=np.r_[np.maximum(lo[1:]-1,lo[:-1]),hm] if G>1 else np.array([hm]);ld=lo[:,None]+((hi-lo+1)[:,None]*v).astype(int)
    a=np.searchsorted(ob,np.minimum(st+hi-1,n-2));tg=ob[np.minimum(a[:,None]+(u*(len(ob)-a)[:,None]).astype(int),len(ob)-1)];og=(tg+1-ld).clip(2);og=ob[(np.searchsorted(ob,og)-1).clip(0)]+1;ld=tg+1-og
    A,pr=experts(x,P,np.r_[og.ravel(),np.full(H,n)],np.r_[ld.ravel(),h]);E=len(pr);T=A[:-H].reshape(G,S,E);U=A[-H:];y=x[tg]
    rc=np.exp(O['rec']*(tg-n)/n)
    if O['pfl']<1:
        ce=ld.mean(1);hw=(hi-lo)*.5
        for p in P[:2]:
            if p>=7:g=max(1,p//2 if p==P[0] else max(1,round(p/2/P[0]))*P[0]);fl=1-(1-O['pfl'])*min(1.,O['gate']*max(0.,1-abs(x[p:]-x[:-p]).mean()/(abs(x[g:]-x[:-g]).mean()+1e-12)));d=abs((tg-(n-1+ce)[:,None]+p/2)%p-p/2)-hw[:,None];rc=rc*(fl+(1-fl)*np.exp(-(d.clip(0)/(O['pwd']*p))**2))
    rc/=rc.sum(1,keepdims=True);ne=np.minimum(S,(len(ob)-a)/(1+ld.mean(1)/O['neff']));w=vote(T,y,rc,prior(pr,ld.mean(1),types(P,n,E)),ne);Z=np.r_[w[:1],w,w[-1:]];w=(1-O['blend'])*w+O['blend']*(Z[:-2]+Z[2:])/2;f=(T@w[:,:,None])[:,:,0];er=y-f
    # 每步：相邻两个节点的份额插值
    R=np.searchsorted(no,h).clip(0,G-1);L=np.maximum(R-1,0);mx=((h-no[L])/np.maximum(1,no[R]-no[L])).clip(0,1)[:,None];wh=(1-mx)*w[L]+mx*w[R];fu=(U*wh).sum(1)
    # 宽窄：当地起伏、专家分歧、水平、时段
    cd=np.r_[0.,0.,abs(np.diff(x)).cumsum()];wd=max(2,min(48,n//5));ro=lambda i:(cd[i]-cd[(i-wd).clip(0)])/wd
    ds=lambda Z,W,m:np.sqrt((W*(Z-m[...,None])**2).sum(-1));ma=rc**O['mpow'];ma/=ma.sum(1,keepdims=True)
    X=[ro(og)*O['rough'],ds(T,w[:,None],f)*O['dis'],abs(f)*(pos*O['lvl'])];Z=[np.full(H,ro(np.array([n]))[0])*O['rough'],ds(U,wh,fu)*O['dis'],abs(fu)*(pos*O['lvl'])];ab=abs(er);mu=(ma*ab).sum(1,keepdims=True)+1e-9
    if P and P[0]>=4 and O['phs']>0:
        p=P[0];nb=min(p,24);bi=(tg%p)*nb//p;num=np.bincount(bi.ravel(),(ma*ab/mu).ravel(),nb);den=np.bincount(bi.ravel(),ma.ravel(),nb);k=np.array([.25,.5,.25]);sm=lambda a:np.convolve(np.r_[a[-1],a,a[0]],k,'valid');pf=(sm(num)+.03*G)/(sm(den)+.03*G);X.append(pf[bi]*O['phs']);Z.append(pf[((n-1+h)%p)*nb//p]*O['phs'])
    X=np.stack(X,2);av=(ma[:,:,None]*X).sum(1,keepdims=True)+1e-9;X=(X/av).clip(0,4)-1;M=(ma[:,:,None]*X).transpose(0,2,1);d=X.shape[2];be=np.linalg.solve(M@X+(O['srg']+1.5/ne)[:,None,None]*np.eye(d),M@((ab/mu).clip(0,5)-1)[:,:,None])[:,:,0].clip(0,1.2)
    sc=(1+(X@be[:,:,None])[:,:,0]).clip(.25,4);z=wq(er/sc,ma);s1=1/np.sqrt(ne+1);z=z+s1[:,None]*(O['wid']*(z-z[:,4:5])-O['bias']*z[:,4:5])
    Z=np.stack(Z,1);out=0;tl=(h/no[-1]).clip(1,4)[:,None]**O['tail']
    for g,wt in((L,1-mx),(R,mx)):
        q=(Z/av[g,0]).clip(0,4)-1;sg=(1+(q*be[g]).sum(1)).clip(.25,4)[:,None];out=out+wt*(fu[:,None]+sg*(z[g,4:5]+tl*(z[g]-z[g,4:5])))
    if sparse: # 大量零：原值按相近预测值加权的分位，先在几个格点上算好再插值
        un=(ma*ab).sum(1)+1e-9;gr=np.array([0.,.4,.9,1.8,3.5,7.]);k=ma[:,None]/(1+((f[:,None]/un[:,None,None]-gr[:,None])/(.4+gr[:,None]/4))**2)**2;tr=(O['sgk']*k.sum(2)).clip(0,1);tr[:,-1]=0
        raw=np.stack([wq(np.repeat(y[g][None],6,0),k[g]) for g in range(G)]);u=(fu/un[R]).clip(0,7);j=np.searchsorted(gr,u).clip(1,5)-1;a=((u-gr[j])/(gr[j+1]-gr[j]))[:,None];w0=(1-a)*tr[R,j][:,None];w1=a*tr[R,j+1][:,None];out=(1-w0-w1).clip(0)*out+w0*raw[R,j]+w1*raw[R,j+1]
    return out.T
def one(y,H,m,freq):
    ix=np.flatnonzero(np.isfinite(y));v=y[ix]
    if v.min()==v.max():return np.full((9,H),v[0])
    gap=len(y)-1-ix[-1];ix=ix-ix[0];n=ix[-1]+1;s=min(abs(v).max(),6*np.quantile(abs(v),.97,method='lower') or np.inf);v=v.clip(-s,s)/s;x=np.interp(np.arange(n),ix,v)
    if n<10 or len(v)<6:return np.repeat(np.quantile(v,Q)[:,None],H,1)*s
    pos=v.min()>=0;q=core(x,ix,H,gap,periods(x,m,freq),pos and (v==0).mean()>O['spz'],pos or v.max()<=0);return np.sort(q.clip(0 if pos else -3,3 if v.max()>0 else 0),0)*s
def pool(q,w):
    if len(q)==1:return q[0]
    z=np.concatenate(q);m=np.repeat(w,9)/9/np.sum(w);i=z.argsort(0);z=np.take_along_axis(z,i,0);m=m[i];c=m.cumsum(0)-m/2;j=(c[None]<Q[:,None,None]).sum(1).clip(1,len(z)-1);l=np.take_along_axis(c,j-1,0);r=np.take_along_axis(c,j,0);a=((Q[:,None]-l)/(r-l+1e-300)).clip(0,1);return (1-a)*np.take_along_axis(z,j-1,0)+a*np.take_along_axis(z,j,0)
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];v=y[np.isfinite(y)]
    if not len(v):return np.zeros((9,H))
    with np.errstate(all='ignore'):
        q=[one(y,H,m,freq)];w=[O['raw']]
        if v.min()>=0 and v.max()>v.min():
            if O['root']>0:s=v.max();q.append(one(np.sqrt(y/s),H,m,freq).clip(0)**2*s);w.append(O['root'])
            if O['log']>0:s=np.median(v[v>0]);c=0. if v.min()>0 else 1.;q.append(((np.exp(one(np.log(y/s+c),H,m,freq).clip(-50,50))-c)*s).clip(0));w.append(O['log'])
        q=pool(q,np.array(w))
    if v.min()>=0 and np.all(v==np.rint(v)):q=np.rint(q)
    return np.sort(np.nan_to_num(q),0)
def _rank(y,H,m,freq): # 按名次换成正态分数再预测，按历史分布换回来；两端用尾部坡度外推
    ok=np.isfinite(y);v=y[ok];u,iv,c=np.unique(v,return_inverse=True,return_counts=True)
    if len(u)<12:return one(y,H,m,freq)
    p=(c.cumsum()-c/2)/len(v);z=ndtri(p);x=np.full(len(y),np.nan);x[ok]=z[iv]+10;q=one(x,H,m,freq)-10
    k=max(2,len(u)//20);a=(u[k]-u[0])/(z[k]-z[0]);b=(u[-1]-u[-1-k])/(z[-1]-z[-1-k]);return np.interp(q,z,u)+a*np.minimum(q-z[0],0)+b*np.maximum(q-z[-1],0)
def _tmpl(z,p,c): # 右端对齐的若干整周期：去各周期水平和漂移，按噪声收缩的模板
    c=min(len(z)//p,int(c));a=z[-c*p:].reshape(c,p);l=a.mean(1);a=a-l[:,None]-(l[-1]-l[0])/(c-1)*((np.arange(p)-(p-1)/2)/p)
    def sh(v):q=v.mean(0);return q*max(0.,1-2.*((v-q)**2).sum()/(c*(c-1))/(q@q+1e-24))
    if p<24:return sh(a)
    r=p//24;u=np.concatenate((a[:,-r-1:],a,a[:,:r]),1).cumsum(1);lo=(u[:,2*r+1:]-u[:,:-2*r-1])/(2*r+1);return sh(lo)+sh(a-lo)
def _dsn(y,H,m,freq):
    ok=np.isfinite(y);ix=np.flatnonzero(ok);ix0_=ix[0];y=y[ix[0]:];ok=ok[ix[0]:];n=len(y);v=y[ok]
    if len(v)<16:return None
    pos=v.min()>=0;pv=np.median(v[v>0]) if pos and 1 and v.max()>2*v.min() else 0
    z=np.arcsinh(y/pv) if pv else y;w=z[ok];md=np.median(w);dv=np.quantile(abs(w-md),.995,method='lower');w=w.clip(md-8*dv,md+8*dv) if dv>0 else w;z=np.interp(np.arange(n),np.flatnonzero(ok),w);ix=np.arange(n+H);fx=np.zeros(n+H)
    for p in sorted(periods(z,m,freq)):
        if n>=2*p:q=_tmpl(z,p,32)[(ix-n)%p];fx+=q;z=z-q[:n]
    if 1:
        t=ix-(n-1)/2;a=t[:n];b=(a@z)/(a@a);b*=min(1.,b*b*(a@a)/(n*z.var()+1e-24));t[n:]=a[-1]+n*np.log1p((t[n:]-a[-1])/n);fx+=b*t;z=z-b*a
    z=np.where(ok,z,np.nan);s=np.nanmax(abs(z))
    if not s>0:return None
    q=one(z,H,m,freq)+fx[n:]
    return np.sinh(q.clip(-30,30))*pv if pv else q
def _rdsn(y,H,m,freq): # 名次正态化之后再减季节模板
    ok=np.isfinite(y);v=y[ok];u,iv,c=np.unique(v,return_inverse=True,return_counts=True)
    if len(u)<12:return one(y,H,m,freq)
    p=(c.cumsum()-c/2)/len(v);z=ndtri(p);x=np.full(len(y),np.nan);x[ok]=z[iv]-4;q=_dsn(x,H,m,freq);q=(one(x,H,m,freq) if q is None else q)+4
    k=max(2,len(u)//20);a=(u[k]-u[0])/(z[k]-z[0]);b=(u[-1]-u[-1-k])/(z[-1]-z[-1-k]);return np.interp(q,z,u)+a*np.minimum(q-z[0],0)+b*np.maximum(q-z[-1],0)
def inner(kind,y,H,m,freq):
    y=np.asarray(y,float)[-8192:];v=y[np.isfinite(y)]
    if not len(v):return np.zeros((9,H))
    pos=v.min()>=0 and v.max()>v.min()
    with np.errstate(all='ignore'):
        if kind=='root' and pos:s=v.max();q=one(np.sqrt(y/s),H,m,freq).clip(0)**2*s
        elif kind=='log' and pos:s=np.median(v[v>0]);c=0. if v.min()>0 else 1.;q=((np.exp(one(np.log(y/s+c),H,m,freq).clip(-50,50))-c)*s).clip(0)
        elif kind=='rank':q=_rank(y,H,m,freq)
        elif kind=='rdsn':q=_rdsn(y,H,m,freq)
        elif kind=='dsn':
            q=_dsn(y,H,m,freq)
            if q is None:q=one(y,H,m,freq)
        else:q=one(y,H,m,freq)
    return np.nan_to_num(q.clip(0) if v.min()>=0 else q)

SET=[('root', {'k1': 2.0, 'gm': 0.5039, 'off': 0.718}, 1.985), ('log', {'al2': 0.2656, 'k2': 8.0, 'blend': 0.831, 'floor': 0.198, 'rec': 2.4309, 'gm': 1.0816, 'start': 6.7651, 'att': 1.7288, 'al1': 0.4772, 'off': 0.3361}, 1), ('dsn', {'off': 0.9541}, 1.134), ('rdsn', {'nn': 6.0, 'att': 2.3471, 'mpow': 0.5887, 'pwd': 0.0799, 'k1': 2.0, 'off': 0.5721}, 1.0)]
BASE=dict(O)
def voices(y,H,m,freq):
    o=[]
    for k,c,w in SET:
        O.clear();O.update(BASE);O.update(c);o.append((inner(k,y,H,m,freq),w))
    O.clear();O.update(BASE);return o

def view(k,y,H,m,freq):
    y=np.asarray(y,float);v=y[np.isfinite(y)];o=v.min()-.05*(np.median(v)-v.min()) if v.min()<0 else 0.;y=y-o;c=SET[k]
    if v.min()==v.max():return np.full((9,H),v[0])
    O.clear();O.update(BASE);O.update(c[1])
    with np.errstate(all='ignore'):q=inner(c[0],y,H,m,freq)
    O.clear();O.update(BASE);return np.sort(np.nan_to_num(q),0).clip(0)+o
