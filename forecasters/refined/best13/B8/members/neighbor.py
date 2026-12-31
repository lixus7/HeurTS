import numpy as np
Q=np.arange(1,10)/10
def periods(n,m,freq):
    f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');k=int(f[:len(f)-len(u)] or 1);P=[m]
    sec=dict(S=1,T=60,MIN=60,H=3600,D=86400,B=86400).get(u)
    if sec:P+=[round(d*86400/(sec*k)) for d in((1,7) if sec*k<86400 else (7,365))]
    elif u[:1] in('W','M','Q'):P+=[round(dict(W=52,M=12,Q=4)[u[0]]/k)]
    return sorted({int(p) for p in P if 2<=p<=n//2})[:3]
def wq(v,w): # 每列加权分位 v (N,H) w (N,) 或 (N,H)
    i=v.argsort(0);z=np.take_along_axis(v,i,0);m=w[i] if w.ndim==1 else np.take_along_axis(w,i,0);c=m.cumsum(0);c=(c-m/2)/c[-1]
    j=(c[None]<Q[:,None,None]).sum(1).clip(1,len(v)-1);l=np.take_along_axis(c,j-1,0);r=np.take_along_axis(c,j,0);a=((Q[:,None]-l)/(r-l+1e-300)).clip(0,1)
    return (1-a)*np.take_along_axis(z,j-1,0)+a*np.take_along_axis(z,j,0)
O=dict(k=20,rho=.8,lam=1.,dec=2.,rec=.5,sel=0,sc=0,diff=0)
def core(x,H,P,ls=None):
    n=len(x);N=1<<(n+n//2).bit_length();mu=x.mean();x=x-mu;X=np.fft.rfft(x,N);X2=np.fft.rfft(x*x,N)
    Ls=ls or sorted({min(max(4,l),n//3) for l in ([min(P)//2,min(P)*2]+[2*p for p in P[1:]] if P else [6,24])});V=[];Wt=[]
    if O['sel']:Ls=[Ls[int(O['sel'])-1]] if len(Ls)>=O['sel'] else Ls[-1:]
    for L in Ls:
        u=np.exp(-O['dec']*np.arange(L)/L);u/=u.sum();q=x[::-1][:L];U=np.fft.rfft(np.stack([u,u*q]),N)
        a=np.fft.irfft(U[0]*X,N)[:n];s2=np.fft.irfft(U[0]*X2,N)[:n]
        # Σ u_j q_j x_{t-j}
        c=np.fft.irfft(U[1]*X,N)[:n];qa=u@q;q2=u@(q*q);d=s2-2*c+q2-O['rho']*(a-qa)**2;d=d.clip(0)
        t=np.arange(L-1,n-1-min(H//4,n//8));K=int(min(O['k'],max(5,len(t)//4)))
        dd=d[t]+1e-9*q2+1e-12
        pick=t[np.argpartition(dd,K-1)[:K]];z=d[pick];b=np.partition(d[t],K-1)[K-1]+1e-12
        w=np.exp(-2*z/b)*np.exp(O['rec']*(pick-n)/n)
        ix=pick[:,None]+np.arange(1,H+1);ok=ix<n;h=np.arange(1,H+1);lam=O['lam']/(1+0*h)
        f=x[ix.clip(max=n-1)]
        if O['sc']:sq=np.sqrt(max(q2-qa*qa,1e-12));st=np.sqrt((s2-a*a).clip(1e-12))[pick];r=(sq/st).clip(.5,2)[:,None]**O['sc'];f=(f-a[pick][:,None])*r+a[pick][:,None]
        V.append(f+lam*(qa-a[pick])[:,None]);Wt.append(w[:,None]*ok/(w[:,None]*ok).sum(0).clip(1e-9)+1e-12)
    return wq(np.concatenate(V),np.concatenate(Wt))+mu
def predict(y,H,m,freq):
    y=np.asarray(y,float);ix=np.flatnonzero(np.isfinite(y))
    if not len(ix):return np.zeros((9,H))
    v=y[ix]
    if v.min()==v.max():return np.full((9,H),v[0])
    y=y[ix[0]:];n=len(y);ok=np.isfinite(y);s=np.quantile(abs(v),.98)*4 or abs(v).max();x=np.interp(np.arange(n),np.flatnonzero(ok),y[ok]).clip(-s,s)/s
    if len(v)<8:return np.repeat(np.quantile(v,Q)[:,None],H,1)
    q=core(x,H,periods(n,m,freq))*s
    if v.min()>=0:q=q.clip(0)
    return np.sort(q,0)
