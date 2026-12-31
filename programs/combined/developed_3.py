"""零训练参数的通用概率预测：把“什么样的过去可以推将来”写成七个机制。权重都由眼前这条历史当场算。"""
import numpy as np
Q=np.arange(1,10)/10
def _fill(y):
    ok=np.isfinite(y);j=np.flatnonzero(ok);return np.interp(np.arange(len(y)),j,y[j]),ok
def _tm(c,o,w,s0=0):
    a=np.maximum(s0,o-w);return (c[o]-c[a])/np.maximum(o-a,1)
def _periods(x,m,freq):
    n=len(x);f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');k=int(f[:len(f)-len(u)] or 1)
    d={'S':86400,'T':1440,'MIN':1440,'H':24}.get(u)
    c=[d/k,7*d/k] if d else {'D':[7],'B':[5],'W':[52],'M':[12],'MS':[12],'ME':[12],'Q':[4],'QS':[4],'QE':[4]}.get(u,[])
    P=sorted({int(p) for p in c+[m] if p==int(p) and 2<=p<=n//2})
    if n>=48:
        w=max(4,n//16);cs=np.r_[0.,x.cumsum()];i=np.arange(n);a,b=np.maximum(0,i-w),np.minimum(n,i+w+1);z=x-(cs[b]-cs[a])/(b-a);z=np.clip(z,*np.quantile(z,[.02,.98]))
        F=np.fft.rfft(z,1<<(2*n-1).bit_length());r=np.fft.irfft(F.real**2+F.imag**2)[:n//3];r=r/(r[0]+1e-300);j=np.arange(2,len(r)-1);pk=j[(r[j]>r[j-1])&(r[j]>=r[j+1])]
        if len(pk):
            q=int(pk[r[pk].argmax()]);have=max([r[p] for p in P if p<len(r)],default=0)
            if r[q]>max(.3,have+.15,4/np.sqrt(n)) and all(abs(q-p)>1 for p in P):P=sorted([p for p in P if p<len(r) and r[p]>.1]+[q])
    return P
def _struct(x,o,h,p,q,H,taus):
    """先认不变的：同类日子的形状，后来兑现过几成就留几成。返回 [(季节项, 去季节后的历史)]"""
    n=len(x);W=p*q if n>=3*p*q else p;c=np.r_[0.,x.cumsum()];d=x-_tm(c,np.arange(1,n+1),W);d[:W]=x[:W]-x[:W].mean()
    C=n//p;off=n-C*p;L=p//12;D=[d]
    if L:b=np.r_[0.,np.r_[np.full(L,d[:L+1].mean()),d,np.full(L,d[-L-1:].mean())].cumsum()];s=(b[2*L+1:]-b[:-2*L-1])/(2*L+1);D=[s,d-s]
    D=[a[off:].reshape(C,p) for a in D];t=d[off:].reshape(C,p)
    a=np.arange(C)%q;S=np.ones((q,q))
    if q>1:
        N=np.bincount(a,minlength=q);M=np.array([t[a==j].mean(0) for j in range(q)]);R=(t-M[a])**2;v=np.median(R.mean(1))*C/max(C-q,1)+1e-12*x.var()+1e-300;v=.3*v+.7*np.minimum(R.sum(0)/max(C-q,1),4*v)
        B=((M[:,None]-M[None])**2/v).mean(2)-1/N[:,None]-1/N[None];np.fill_diagonal(B,0);S=1/(1+16*np.maximum(B,0))
    c0=max(0,C-400);cy=np.arange(c0,C);tg=o+h-1-off;tc,ts=np.divmod(tg,p);ah=np.maximum(1,(h+p-1)//p);out=[];s0=min(max(1,W//p,c0+1),C-1);y=t[s0:].ravel();iv=np.unique((tc-ah)*65536+tc,return_inverse=True);ub,uc=np.divmod(iv[0],65536);iv=iv[1]
    vs=[(u,S,min(C,4*q if q>1 else 16)) for u in taus]+([(5.*q,np.eye(q),min(C,9*q))] if q>1 else [])
    for tau,S1,J in vs:
        jj=np.arange(q,J+1,q) if S1 is not S and q>1 else np.arange(1,J+1);sr=cy[s0-c0:][:,None]-jj;w=np.exp(-jj/tau)*S1[a[cy[s0-c0:]][:,None],sr%q]*(sr>=c0);k=w.sum(1,keepdims=True);w=np.where(k>.05*np.exp(-1/tau),w/np.maximum(k,1e-12),0)
        if len(jj)<12:A=np.array([sum(w[:,i:i+1]*z[np.maximum(sr[:,i],0)] for i in range(len(jj))) for z in D])
        else:
            A=np.zeros((len(D),C-s0,p))
            for i in range(0,C-s0,64):
                e=min(i+64,C-s0);l=max(c0,s0+i-J);V=np.zeros((e-i,s0+e-l));rr,cc=np.nonzero(w[i:e]);V[rr,sr[i:e][rr,cc]-l]=w[i:e][rr,cc]
                for z,Az in zip(D,A):Az[i:e]=V@z[l:s0+e]
        A=A.reshape(len(D),-1)
        jj=((ub-uc)%q)[:,None]+np.arange(0,J,q) if S1 is not S and q>1 else np.arange(J);src=ub[:,None]-jj;w=np.exp(-jj/tau)*S1[(uc%q)[:,None],src%q]*(src>=0);src=np.maximum(src,0);k=w.sum(1);w=w*((k>.05)/np.maximum(k,1e-12))[:,None];ix=(src*p)[iv]+ts[:,None];w=w[iv];F=np.array([np.einsum('ij,ij->i',w,z.ravel()[ix]) for z in D])
        if len(y)>=8:   # 兑现率
            v=np.exp((np.arange(len(y))-len(y))/(.75*n));B=(A*v)@A.T;B.flat[::len(B)+1]+=1e-3*np.trace(B)+1e-300;b=np.clip(np.linalg.solve(B,(A*v)@y),0,1)[:,None];A=A*b;F=F*b
        r=x-0.;k=off+s0*p;r[:k]-=d[:k];r[k:]-=A.sum(0);out.append((F.sum(0),r))
    return out
def _grid(n,o,h,cb,nb):
    ks=np.array([k for k in(1,2,4,8,16,48,144,432,1296) if k==1 or k<=n//2]);a=np.maximum(0,o-np.r_[ks,n][:,None]);r=ks[:,None]/(ks[:,None]+h);i,f=nb;e=np.minimum(1,(ks[:,None]+cb[-1])/(ks[:,None]+h))**1;return ks,a,1/np.maximum(o-a,1),(r,r**.4*e**.6,e),(ks/(ks+cb[:,None]))**1.5,(i,np.minimum(i+1,len(cb)-1),f)
def _levels(r,F,o,G,y,g,cb,p=1):
    # 偏离能撑多久。返回几种预测，已加回季节项 F
    n=len(r);c=np.r_[0.,r.cumsum()];ks,ia,cn,(rho,rh4,ex),pr,(i,i2,f)=G;M=(c[o]-c[ia])*cn
    # 平常水平看典型值
    md=np.median(r);sg=1.48*np.median(np.abs(r-md))+1e-3*r.std();c=np.r_[0.,np.clip(r,md-sg,md+sg).cumsum()];j=np.r_[ks,n]>=max(p,12);M[j]=((c[o]-c[ia[j]])*cn[j])
    D=M[:-1]-M[1:];F=M[-1]+F;out=[(ex*D).sum(0)+F]
    out+=[(rh4*D).sum(0)+F,(rho*D).sum(0)+F]   # 林迪：撑了 k 步的偏离，h 步后还剩 k/(k+h)
    # 每段提前量一个岭回归，往林迪收
    B,ns=y.shape;m=B*ns;X=D[:,:m].reshape(len(ks),B,ns).transpose(1,0,2);e=y-F[:m].reshape(B,ns)-(pr[:,None]@X)[:,0];w=g/g.sum(1,keepdims=True);s=(w*np.abs(e)).sum(1,keepdims=True)+1e-12;v=w;ne=np.minimum(ns,.7*n/cb+2);lam=4*(1+cb**.25)/ne;j=np.arange(len(ks))
    for it in range(2):
        Xv=X*v[:,None];Z=Xv@X.transpose(0,2,1);Z[:,j,j]+=lam[:,None]*(s*s+.1*Z[:,j,j])+1e-12;b=np.linalg.solve(Z,Xv@e[:,:,None])
        if it==0:R=np.abs(e-(b.transpose(0,2,1)@X)[:,0]);v=w*s/np.maximum(R,.2*s)
    b=(pr+b[:,:,0]).T;D=D*ex**.6;out.append(((b[:,i]*(1-f)+b[:,i2]*f)*D).sum(0)+F)
    return out
def _mix(P,nb):
    i,f=nb;j=np.arange(P.shape[1]);return P[i,j]*(1-f)+P[np.minimum(i+1,len(P)-1),j]*f
def _paths(x,o,h,P,q,H,nb,y,g,cb):
    n=len(x);c=np.r_[0.,x.cumsum()];C=[];W=[];G=_grid(n,o,h,cb,nb)
    def add(a,w=1.):C.append(a);W.append(w)
    if P:
        for F,r in _struct(x,o,h,P[0],q,H,(3,12) if n>=5*P[0] else (6.,)):
            for a in _levels(r,F,o,G,y,g,cb,P[0]):add(a)
    if not P:
        for a in _levels(x,0.,o,G,y,g,cb,P[0] if P else 1):add(a,1.)
    last=x[o-1]
    for p in P[:3]:
        j=o-p+(h-1)%p;v=np.where(j>=0,x[np.maximum(j,0)],last);add(C[2]+.6*(v-C[2])*np.minimum(1,(p+cb[-1])/(p+h))**2 if 2 else v)
    return np.array(C),np.array(W)
def _rmed(a,k):
    C=len(a);k=min(k,C);return np.median(a[(np.arange(C)-k//2).clip(0,C-k)[:,None]+np.arange(k)],1)
def _accident(x,P,c=4.):
    """偶性不是本质：离谱、别的周期同一位置没出现过、又不是还在持续的偏离，收回到平常范围"""
    n=len(x);p=P[0] if P else 1
    if (x==0).mean()>.3:return x
    pos=x.min()>=0;c0=.05*np.median(np.abs(x))+1e-9*np.abs(x).max();z=np.log(x+c0) if pos else x
    if p<2 or n<7*p:
        if n<12:return x
        r=z-_rmed(z,7);g=np.median(np.abs(r))*1.48+1e-3*z.std()+1e-300;b=np.abs(r)>1.8*c*g;b[-2:]=False
        if not b.any() or b.mean()>.05:return x
        y=z-r+np.where(b,np.sign(r)*c*.25*g,r);return np.where(b,np.exp(y)-c0 if pos else y,x)
    C=n//p;t=z[n-C*p:].reshape(C,p);lv=_rmed(np.median(t,1),3)[:,None];r=t-lv-_rmed(t-lv,9);q=next((b//p for b in P[1:] if b%p==0 and 2<=b//p<=7 and n>=4*b),1)
    if q>1:D=C//q;u=r[C-D*q:].reshape(D,q,p);r[C-D*q:]-=np.broadcast_to(np.median(u,0),u.shape).reshape(-1,p)
    g=np.median(np.abs(r))*1.48+1e-12;s=np.maximum(np.median(np.abs(r),0)*1.48,g);b=np.abs(r)>c*s
    if not b.any() or b.any(1).mean()>.3 or b.mean()>.05:return x   # 常来的不算偶然
    sg=np.sign(r)*b;tw=max(1,p//16);A=np.array([np.roll(sg,j,1) for j in range(-tw,tw+1)]);w,v=A.max(0),A.min(0);same=np.zeros_like(b)
    for d in {1,q}:
        if d<C:same[d:]|=((sg[d:]>0)&(w[:-d]>0))|((sg[d:]<0)&(v[:-d]<0));same[:-d]|=((sg[:-d]>0)&(w[d:]>0))|((sg[:-d]<0)&(v[d:]<0))
    b&=~same;e=(np.abs(r)>.5*c*s).ravel();j=n-(n-C*p)
    k=len(e)-1
    while k>=0 and e[k]:k-=1
    if len(e)-1-k>max(2,p//12):b.ravel()[k+1:]=False   # 还在持续的偏离留着
    if not b.any():return x
    y=t-r+np.where(b,np.sign(r)*c*.25*s,r);o=x.copy();o[n-C*p:]=np.where(b,np.exp(y)-c0 if pos else y,o[n-C*p:].reshape(C,p)).ravel();return o
def _lsq(t,w,x,it):
    n=len(t);K=len(w)
    for i in range(it+1):
        A=np.outer(t,w);C,S=np.cos(A),np.sin(A);X=np.c_[np.ones(n),t/n,C,S];G=X.T@X;G.flat[::len(G)+1]+=1e-7*n;c=np.linalg.solve(G,X.T@x);r=x-X@c
        if i<it:
            a,b=c[2:2+K],c[2+K:];J=t[:,None]*(b*C-a*S);Z=np.c_[X,J];G=Z.T@Z;G.flat[::len(G)+1]+=1e-6*np.diag(G)+1e-300;w=w+np.clip(np.linalg.solve(G,Z.T@r)[-K:],-1.5/n,1.5/n)
    return w,c,r
def _tones(x,kmax=12):
    n=len(x);t=np.arange(n)-(n-1)/2;w=np.zeros(0);r=x-x.mean();N=1<<(4*n).bit_length();hw=np.hanning(n);best=(n*np.log(r@r/n+1e-300),None,None)
    while len(w)<kmax:
        F=np.abs(np.fft.rfft(r*hw,N));F[:int(3*N/n)]=0;new=[]
        for _ in range(3):
            j=int(F.argmax())
            if F[j]<=0 or j>=len(F)-1 or (new and F[j]<.3*top):break
            top=F[j] if not new else top;f=j*2*np.pi/N;F[max(0,j-int(2.5*N/n)):j+int(2.5*N/n)]=0
            if not len(w) or np.abs(w-f).min()>3.5/n:new.append(f)
        if not new:break
        w,c,r=_lsq(t,np.r_[w,new],x,2);s=n*np.log(r@r/n+1e-300)+5*len(w)*np.log(n)
        if s>=best[0]-10:break
        best=(s,w,c)
    return best[1],best[2]
def _wave(w,c,t,n):
    A=np.outer(t,w);K=len(w);return c[0]+np.cos(A)@c[2:2+K]+np.sin(A)@c[2+K:]
def _harmony(x,H,P):
    """和弦：几根周期不必为整数的正弦，先在后三成历史上兑现才准用。返回 (n+H 长的曲线, 放宽倍数)"""
    x=x[-1536:];n=len(x)
    if n<150:return None
    z=x-x.mean();F=np.abs(np.fft.rfft(z*np.hanning(n)))**2;F[:3]=0;e=F.sum();j=np.sort(F)[::-1][:24].sum()
    if j<.8*e or e<.5*(np.abs(np.fft.rfft(z*np.hanning(n)))**2).sum():return None
    h=min(H,int(.3*n));a,b=x[:n-h],x[n-h:];w,c=_tones(a)
    if w is None:return None
    m=len(a);ev=np.abs(b-_wave(w,c,np.arange(m,n)-(m-1)/2,m)).mean();base=[np.abs(b-np.median(a)).mean()]
    for p in P:
        for k in(1,4):
            if k*p<=m:base.append(np.abs(b-a[-k*p:].reshape(k,p).mean(0)[np.arange(h)%p]).mean())
    rt=ev/min(base)
    if rt>.8:return None
    t=np.arange(n+H)-(n-1)/2;w,c,r=_lsq(t[:n],w,x,2);return _wave(w,c,t,n),float(np.clip(ev/(np.abs(r).mean()+1e-12),1,2.5)),float(np.clip((.8-rt)/.3,0,1))
def _wq(r,w,step=False):
    i=r.argsort(1);r=np.take_along_axis(r,i,1);w=np.take_along_axis(w,i,1);c=w.cumsum(1);t=c[:,-1:]
    if step:return np.array([a[np.minimum(np.searchsorted(b,Q*b[-1]),len(a)-1)] for a,b in zip(r,c)])
    return np.array([np.interp(Q,b,a) for a,b in zip(r,(c-.5*w)/t)])
def _recur(x,o,h,p,q):
    """凡发生过的都可能再来：同一时刻过去真出现过的值，直接当成一条独立的分布"""
    J=int(min(28,len(x)//p));t=o+h-1;j0=np.maximum(1,(h+p-1)//p);I=t[:,None]-(j0[:,None]+np.arange(J))*p;ok=I>=0;v=x[np.maximum(I,0)];w=np.exp(-np.arange(J)/20)*np.where(ok,1.,0)
    if q>1:w=w*np.where((I//p-(t//p)[:,None])%q==0,2.5,1.)
    return _wq(v,w+1e-12),ok.sum(1)
def _core(x0,xc,ok,H,gap,P,T,Ti,lo,hi,sparse=False,wid=1.):
    n=len(x0);h1=np.arange(1,H+1)+gap;p=P[0] if P else 1;q=next((b//p for b in P[1:] if b%p==0 and 2<=b//p<=7 and n>=2*b),1) if p>=8 else 1
    first=min(max(3,n//5,2*p if P else 3),max(n//2,3),n-2);hm=max(1,min(h1[-1],(n-first)//2));cb=[1.]
    while cb[-1]<hm:cb.append(min(float(hm),cb[-1]*3))
    if len(cb)>2 and cb[-1]<1.5*cb[-2]:cb.pop(-2)
    cb=np.array(cb);B=len(cb);ns=int(min(160,max(12,n-first)));obs=np.flatnonzero(ok);i=np.arange(ns);u=(i*.41421356)%1;lh=np.maximum(1,np.minimum(hm,np.round(cb[:,None]*3.**(u-.5)))).astype(int);lh[0]=1
    f=np.searchsorted(obs,first+lh.max(1)-1);f=np.minimum(f,len(obs)-2);t=obs[(f[:,None]+((i+(i*.61803399)%1)/ns)*(len(obs)-f[:,None])).astype(int)];o=np.maximum(t-lh+1,2);lh=t-o+1
    m=B*ns;O=np.r_[o.ravel(),np.full(H,n)];hh=np.r_[lh.ravel(),h1];y0=x0[t];g=np.exp((t-n)/(1.*n));cb=np.maximum(1,lh.mean(1));lc=np.log(cb)+1e-9*np.arange(B);z=np.interp(np.log(hh),lc,np.arange(B));nb=(z.astype(int),z-z.astype(int));A=[];W=[]
    for tr,ti in zip(T,Ti):
        z=tr(xc);C,w=_paths(z,O,hh,P,q,H,nb,tr(y0),g,cb);d=np.ptp(z)*.5+1e-12;A.append(ti(np.clip(C,z.min()-d,z.max()+d)));W.append(w)
    A=np.clip(np.concatenate(A),lo,hi);W=np.concatenate(W);E=(np.abs(A[:,:m].reshape(-1,B,ns)-y0)*g).sum(2)/g.sum(1)+1e-12*np.ptp(x0);ne=np.maximum(1.,np.minimum(ns,(n-first)/cb));k=14*np.sqrt(ne/(ne+4))+1
    w=W[:,None]*(E.min(0)/E)**k;w/=w.sum(0)
    if 5:   # 几步镜像下降，直接压合起来以后的绝对误差
        e=(A[:,:m].reshape(-1,B,ns)-y0)/E.min(0)[:,None];gn=g/g.sum(1,keepdims=True);et=0.6*ne/(ne+8)
        for _ in range(int(5)):
            sg=np.sign((w[:,:,None]*e).sum(0))*gn;gr=(e*sg).sum(2);w=w*np.exp(np.clip(-et*gr,-4,4));w/=w.sum(0)
    ce=(w[:,nb[0]]*(1-nb[1])+w[:,np.minimum(nb[0]+1,B-1)]*nb[1]);ce=(ce*A).sum(0);out=0;ct=ce[:m].reshape(B,ns);cf=ce[m:];z=np.interp(np.log(h1),lc,np.arange(B));i=z.astype(int);j=np.minimum(i+1,B-1);fr=z-i
    for tr,ti in zip(T,Ti):
        c=tr(ct);r=tr(y0)-c;q9=_wq(r,g);q9=q9-q9[:,4:5]*(5/(5+ne))[:,None]
        q9=q9*wid*(1+np.minimum(.5,1.2/ne)+min(.1,8/ns))[:,None]
        q9=(q9[i].T*(1-fr)+q9[j].T*fr);tf=tr(cf)
        if m>=200:
            ra=(np.abs(r)/np.maximum((np.abs(r)*g).sum(1)/g.sum(1),1e-300)[:,None]).ravel();od=c.ravel().argsort();G=od[:len(od)//10*10].reshape(10,-1);kc=c.ravel()[G].mean(1);kv=ra[G].mean(1);kv=np.r_[kv[:1],kv,kv[-1:]];kv=(kv[:-2]+2*kv[1:-1]+kv[2:])/4;q9=q9*np.interp(tf,kc,1+.8*(kv/kv.mean()-1))
        q9=q9*np.maximum(1,h1/cb[-1])**.2
        out=out+np.clip(ti(tf+q9),lo,hi)/len(T)
    if 0.8 and p>=2 and n>=6*p:   # 先拿过去考：掺进去真的更准才掺
        k=np.arange(0,ns,max(1,ns//54));oo=O[:m].reshape(B,ns)[:,k].ravel();ll=hh[:m].reshape(B,ns)[:,k].ravel();R,cn=_recur(x0,oo,ll,p,q);R=R.T.reshape(9,B,-1);cn=cn.reshape(B,-1)>=4;yy=y0[:,k];gg=g[:,k]*cn;c=ct[:,k];r9=_wq(y0-ct,g).T[:,:,None]+c
        lam=np.linspace(0,0.8,5);u=Q[:,None,None];LS=[]
        for l in lam:e=yy-((1-l)*r9+l*R);LS.append(((np.maximum(u*e,(u-1)*e)).mean(0)*gg).sum(1)/(gg.sum(1)+1e-12))
        LS=np.array(LS);l=lam[(LS+LS[0]*.002*np.arange(5)[:,None]).argmin(0)]*(gg.sum(1)>0);l=l*np.minimum(1,ne/8);l=l[i]*(1-fr)+l[j]*fr;R,_=_recur(x0,np.full(H,n),h1,p,q);out=out*(1-l)+R.T*l
    if sparse and ns>=48:   # 零很多：看预测差不多高时真值怎么分布
        k=min(8,ns//20);od=ct.argsort(1)[:,:ns//k*k].reshape(B*k,-1);bi=np.repeat(np.arange(B),k)[:,None];kc=ct[bi,od].mean(1).reshape(B,k);V=_wq(y0[bi,od],g[bi,od],True).reshape(B,k,9);raw=np.array([[np.interp(cf,kc[b],V[b,:,a]) for a in range(9)] for b in range(B)]);ix=np.arange(H);raw=(raw[i,:,ix]*(1-fr)[:,None]+raw[j,:,ix]*fr[:,None]).T
        nz=(np.abs(y0-ct)*g).sum(1)/((np.abs(y0-np.median(y0))*g).sum(1)+1e-12);ms=np.clip(2.5*nz-.75,0,1);ms=ms[i]*(1-fr)+ms[j]*fr;out=out+ms*(raw-out)
    return out
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];j=np.flatnonzero(np.isfinite(y))
    if not len(j):return np.zeros((9,H))
    gap=len(y)-1-j[-1];y=y[j[0]:j[-1]+1];v=y[np.isfinite(y)];a,b=v.min(),v.max()
    if a==b:return np.full((9,H),a)
    integer=np.all(v==np.rint(v))
    with np.errstate(all='ignore'):
        sc=np.quantile(np.abs(v),.95,method='lower') or np.abs(v).max();x,ok=_fill(np.clip(y/sc,-1e6,1e6));v=x[ok];q=np.quantile(v,[.01,.25,.5,.75,.99]);pad=3*(q[4]-q[0]) or b/sc-a/sc
        x=np.clip(x,q[0]-pad,q[4]+pad);R=np.ptp(x)
        if len(v)<6 or R==0:out=np.quantile(v,Q)[:,None]*.5+.5*x[-1]+np.zeros((1,H))
        else:
            P=_periods(x,int(m),freq);T=[lambda z:z];Ti=[lambda z:z]
            if a>=0:
                c=max(np.median(x[x>0]),1e-6)*.5;T.append(lambda z:np.arcsinh(z/c));Ti.append(lambda z:np.sinh(np.clip(z,-50,50))*c)
            lo=0. if a>=0 else x.min()-R;hi=0. if b<=0 else x.max()+R
            xc=_accident(x,P);hm=_harmony(xc,H+gap,P) if ok.mean()>.7 else None;sp=a>=0 and (v==0).mean()>=.25
            if hm:
                k=min(len(x),1536);s,wd,mw=hm;s,fu=s[:k],s[k+gap:];out=_core(x[-k:]-s,xc[-k:]-s,ok[-k:],H,gap,P,T[:1],Ti[:1],-9e9,9e9,wid=wd);out=None if out is None else np.clip(out+fu,lo,hi)
                if out is not None and mw<1:out=mw*out+(1-mw)*_core(x,xc,ok,H,gap,P,T,Ti,lo,hi,sp)
            else:out=_core(x,xc,ok,H,gap,P,T,Ti,lo,hi,sp)
            if out is None:out=np.quantile(v,Q)[:,None]*.5+.5*x[-1]+np.zeros((1,H))
        out=np.nan_to_num(np.sort(out,0)*sc,nan=v[-1]*sc)
    return np.rint(out) if integer else out
