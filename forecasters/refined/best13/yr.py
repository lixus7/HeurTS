"""去年同一段的样子，今年画够没有。日数据看 364 天前，周数据看 52 周前，工作日数据看 260 天前。
先用历史量：去年比平日高的那部分，今年会重现几成（be），说得有多准（sk）；再量现在的预测已经画了几成（a），只补差的那几成。只用 NumPy。"""
import numpy as np
O=dict(sh=.5,sk0=.3,sk1=.3,up=1,lag=0,ridge=.5,tau=120.,sm=0)
def comp(y,q,freq):
    f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');H=q.shape[1]
    if u not in('D','W','B') or f[:len(f)-len(u)] not in('','1'):return None
    Y,w,B=dict(D=(364,7,28),W=(52,1,4),B=(260,5,20))[u];y=np.asarray(y,float);g=np.flatnonzero(np.isfinite(y));n=len(y)
    if len(g)<60 or n-g[0]<Y+2*B+max(H,B) or np.ptp(y[g])==0:return None
    y=y[g[0]:];n=len(y);ok=np.isfinite(y);g=np.flatnonzero(ok);z=np.interp(np.arange(n),g,y[g]);pos=y[g].min()>=0;S=(lambda x:np.sqrt(np.maximum(x,0))) if pos else (lambda x:x);z=S(z);H2=min(H,Y)
    fl=lambda t:z[t-B:t].reshape(B//w,w).mean(0)[np.arange(H2)%w]
    def dev(t):
        a=z[t-Y:t-Y+H2]
        if O['sm'] and u=='W':b=np.pad(z,1,'edge');b=(b[:-2]+2*b[1:-1]+b[2:])/4;a=(1-O['sm'])*a+O['sm']*b[t-Y:t-Y+H2]
        d=np.zeros(H2);d[:len(a)]=a-fl(t-Y)[:len(a)];return d
    T=np.arange(n-1,Y+B-1,-max(1,w))
    if len(T)<4:return None
    N=D=E=0.
    for t in T:
        k=min(H2,n-t);a=dev(t)[:k];o=ok[t:t+k];b=(z[t:t+k]-fl(t)[:k])*o;s=np.exp(-(n-t)/O['tau'])*k/H2;N+=s*(a*b).sum();D+=s*(a*a*o).sum();E+=s*(b*b).sum()
    be=N/(D*(1+O['ridge']/max(1,len(T)*w/max(H2,w)))+1e-30);sk=(2*be*N-be*be*D)/(E+1e-30);d=dev(n);p=S(q[4,:H2])-fl(n);a=(p*d).sum()/((d*d).sum()+1e-30);return d,be,sk,a,pos
def add(q,y,freq):
    r=comp(y,q,freq)
    if r is None:return q
    d,be,sk,a,pos=r;c=min(be,1.)-a
    if O['up']:c=max(c,0)
    c*=O['sh']*float(np.clip((sk-O['sk0'])/O['sk1'],0,1))
    if be<=0 or abs(c)<1e-6:return q
    z=np.zeros(q.shape[1]);z[:len(d)]=c*d;return np.sort(np.maximum(np.sqrt(np.maximum(q,0))+z,0)**2 if pos else q+z,0)
