import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtri
O=dict(nw=700,its=40,tm=1.,nf=4096,dec=0.,sh=8.,tr=0.,mat=1.,comb=1.,cc=1.,lk=0.,ph=.5,rec=1.,cap=4.,no=400,sdp=1.)
Q=np.arange(1,10)/10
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
    if n>=64 and len(P)<3:
        d=np.diff(x);N=1<<(2*n-1).bit_length();c=np.fft.irfft(abs(np.fft.rfft(d-d.mean(),N))**2,N)[:n//4]
        if c[0]>0:
            c/=c[0];c[1:-1]*=(c[1:-1]>c[:-2])&(c[1:-1]>=c[2:]);c[:2]=c[-1]=0
            for p in P:c[p::p]=0
            j=c.argmax()
            if c[j]>max(.3,4/np.sqrt(n)) and all(p%j for p in P):add(int(j))
    return P[:3]
def tmpl(z,p,c):
    c=min(len(z)//p,int(c));a=z[-c*p:].reshape(c,p);l=a.mean(1);a=a-l[:,None]-(l[-1]-l[0])/(c-1)*((np.arange(p)-(p-1)/2)/p)
    def sh(v):q=v.mean(0);return q*max(0.,1-2*((v-q)**2).sum()/(c*(c-1))/(q@q+1e-24))
    if p<24:return sh(a)
    r=p//24;u=np.concatenate((a[:,-r-1:],a,a[:,:r]),1).cumsum(1);lo=(u[:,2*r+1:]-u[:,:-2*r-1])/(2*r+1);return sh(lo)+sh(a-lo)
def bank(d,P,n): # 一箱颜料：每种都是一条合法的自相关曲线
    d=d.astype(float);B=[(d==0)*1.]
    for l in(1.5,4,12,36,110,330,1000,3000,1e4):
        if l<4*n:B.append(np.exp(-d/l))
    if O['mat']:
        for l in(3,10,30,100,300,1000):
            if l<n:B.append((1+1.7320508*d/l)*np.exp(-1.7320508*d/l))
    for p in P:
        c=(d%p);s=np.sin(np.pi*d/p)**2;D=[np.exp(-d/(p*k)) for k in(2,8,40)]
        S=[np.exp(-2*s/w**2) for w in((1.5,.5,.15) if p>=12 else (1.,))]
        if O['comb']:S.append((c==0)*1.)
        B+=[a*b for a in S for b in D]
    return np.array(B)
def fit(z,P): # 用整段历史的频谱（加窗，期望按窗精确算）拼非负份额
    z=z[-int(O['nf']):];n=len(z);w=np.hanning(n+2)[1:-1];w/=np.sqrt((w*w).sum());N=1<<(2*n-1).bit_length();m=(z*w).sum()/w.sum();I=abs(np.fft.rfft((z-m)*w,N)[::2])**2;I=I[1:]
    aw=np.fft.irfft(abs(np.fft.rfft(w,N))**2,N)[:n];K=bank(np.arange(n),P,n)*aw;S=2*np.fft.rfft(K,N,axis=1).real[:,::2]-K[:,:1];S=S[:,1:].clip(1e-9)
    I=I+1e-7*I.mean()
    if len(I)>700: # 高频处并桶，省时间
        e=np.unique(np.r_[np.arange(0,300),np.round(np.geomspace(300,len(I),320)).astype(int)]);wt=np.diff(e);
        for p in P: # 谐波附近不并
            pass
        I=np.add.reduceat(I,e[:-1])/wt;S=np.add.reduceat(S,e[:-1],1)/wt
    else:wt=np.ones(len(I))
    a=np.full(len(S),z.var()/len(S))+1e-300;a[0]*=2
    for _ in range(int(O['its'])):V=a@S;a*=((S@(wt*I/V**2))/(S@(wt/V)))
    return a
def gp(z,H,P,ok):
    n=len(z);N=int(min(n,O['nw']));a=fit(z,P);kd=a@bank(np.arange(N+H),P,n);v0=kd[0];lead=np.unique(np.round(np.geomspace(1,H,min(H,28))).astype(int))
    def solve(N,dg):
        i=np.arange(N);K=kd[abs(i[:,None]-i)]+O['cc']*10*v0;K[i,i]+=dg+1e-6*v0;return cho_factor(K,lower=True,overwrite_a=True,check_finite=False)
    def cross(N,h):return kd[(h[:,None]+N-1-np.arange(N))]+O['cc']*10*v0
    bad=np.where(ok[-N:],0.,1e3*v0);F=solve(N,bad);h=np.arange(1,H+1);mu=cross(N,h)@cho_solve(F,z[-N:],check_finite=False)
    def sd(F,N):C=cross(N,lead);W=cho_solve(F,C.T,check_finite=False).T;return W,np.sqrt((v0*(1+O['cc']*10)-(W*C).sum(1)).clip(1e-9*v0))
    W1,s1=sd(F,N);Nc=min(N,max(4,int(n*.6)));Fc=solve(Nc,0.) if Nc<N or bad.any() else F;Wc,sc=sd(Fc,Nc) if Fc is not F else (W1,s1)
    # 同一套权重平移到过去：回放误差
    E=[];U=[];L=[]
    for j,l in enumerate(lead):
        o=np.arange(Nc,n-l+1)
        if not len(o):break
        if len(o)>O['no']:o=o[np.linspace(0,len(o)-1,int(O['no'])).astype(int)]
        X=np.lib.stride_tricks.sliding_window_view(z,Nc)[o-Nc];t=o+l-1;g=ok[t];e=((z[t]-X@Wc[j])/sc[j])[g];E.append(e);U.append(np.exp(O['rec']*(o[g]-n)/n));L.append(l)
    G=ndtri(Q);R=np.zeros((9,len(lead)))
    for j,l in enumerate(lead):
        e=[];w=[];ne=0.
        for i in range(len(L)):
            c=np.exp(-abs(np.log(L[i]/l))/.35)
            if c>.05 and len(E[i]):e.append(E[i]);w.append(U[i]*c/U[i].sum());ne+=c*len(E[i])/(1+L[i]/4)
        if ne>0:e=np.concatenate(e);w=np.concatenate(w);i=e.argsort();c=w[i].cumsum();q=np.interp(Q*c[-1],c-w[i]/2,e[i])
        else:q=G;ne=0.
        s=np.sqrt(1+1/(ne+.5));R[:,j]=(ne*q*s+O['sh']*G*1.1)/(ne+O['sh'])
    r=np.array([np.interp(np.log(h),np.log(lead),x) for x in R]);return mu+r*np.interp(np.log(h),np.log(lead),s1)
def core(y,H,m,freq):
    ok=np.isfinite(y);i=np.flatnonzero(ok);y=y[i[0]:];ok=ok[i[0]:];n=len(y);v=y[ok];lo,hi=v.min(),v.max()
    if lo==hi:return np.full((9,H),lo)
    if len(v)<8:return np.repeat(np.quantile(v,Q)[:,None],H,1)
    pos=lo>=0;tr=O['tr'];pv=0
    if tr==2 and len(np.unique(v))>=12:
        u,iv,c=np.unique(v,return_inverse=True,return_counts=True);g=ndtri((c.cumsum()-c/2)/len(v));z=np.full(n,np.nan);z[ok]=g[iv]
        k=max(2,len(u)//20);a=(u[k]-u[0])/(g[k]-g[0]);b=(u[-1]-u[-1-k])/(g[-1]-g[-1-k]);inv=lambda q:np.interp(q,g,u)+a*np.minimum(q-g[0],0)+b*np.maximum(q-g[-1],0)
    elif pos and hi>2*lo and tr!=1:pv=np.median(v[v>0]);z=np.arcsinh(y/pv);inv=lambda q:np.sinh(q.clip(-30,30))*pv
    else:z=y/abs(v).max();inv=lambda q:q*abs(v).max()
    w=z[ok];md=np.median(w);dv=np.quantile(abs(w-md),.99);w=w.clip(md-O['cap']*dv,md+O['cap']*dv) if dv>0 else w;z=np.interp(np.arange(n),np.flatnonzero(ok),w)
    P=periods(z,m,freq);ix=np.arange(n+H);fx=np.zeros(n+H)
    if O['tm']:
        for p in sorted(P):
            if n>=2*p:q=tmpl(z,p,32)[(ix-n)%p];fx+=q;z=z-q[:n]
    if z.std()<1e-9:return inv(fx[n:]+z[-1]+np.zeros((9,1)))
    return inv(gp(z,H,P,ok)+fx[n:])
def predict(y,H,m,freq):
    y=np.asarray(y,float)[-8192:];v=y[np.isfinite(y)]
    if not len(v):return np.zeros((9,H))
    with np.errstate(all='ignore'):q=core(y,H,m,freq)
    lo,hi=v.min(),v.max();r=hi-lo;q=np.nan_to_num(q).clip(0 if lo>=0 else lo-3*r,hi+3*r)
    if lo>=0 and np.all(v==np.rint(v)):q=np.rint(q)
    return np.maximum.accumulate(q,0)
