"""接在任何程序后面的一步：q = state.add(q, y, H, m)。管三种“只按钟点对齐”看不见的情况。
① 定时尖峰（comb.py）：间隔带小数的定时任务，找出间隔，把尖峰画出来。
② 没有日周期的平滑曲线：听“看状态”（ana.py：历史里跟现在一样高、一样走势的时刻，后来怎么变）和近处线性（lin.py）。
③ 一上来就跳：我们画的头几步离最近几步的中位数，远超这条历史平时的走法，说明没看现在的状态，改听 ana。
周期有多强、曲线有多平滑、跳得多不合理，都由眼前这条历史当场算，份额连续变化。只用 NumPy、SciPy。"""
import os,importlib.util,numpy as np
from numpy.lib.stride_tricks import sliding_window_view as sw
_D=os.path.dirname(os.path.abspath(__file__))
def _l(n):s=importlib.util.spec_from_file_location('st_'+n,os.path.join(_D,n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
A,L,C=_l('ana'),_l('lin'),_l('comb')
O=dict(ta=.6,tl=.3,h0=24.,r0=.15,rw=.2,s0=.95,s1=.03,jt=1.,qt=.85,j0=1.2,j1=.6,jh=96.,comb=1,anyp=1,n0=1000.,fl=.1,jr=.3)
def look(x,m): # 周期有多强（1 很强，0 以下等于没有；不只看一天，任何长度的重复都算）、曲线有多平滑（接近 1 很平滑）
    n=len(x);d=np.diff(x);sm=1-np.mean(abs(d))/(1.4*np.mean(abs(x-np.median(x)))+1e-12);c=np.r_[0,np.cumsum(x)];w=m if 1<m<=n//4 else max(8,min(n//12,48));T0=np.arange(w,n);z=x[T0]-(c[T0+1]-c[T0+1-w])/w;P=[m] if 1<m<=n//4 else []
    if O['anyp']:
        N=len(z);u=z-z.mean();a=np.fft.irfft(abs(np.fft.rfft(u,2*N))**2)[:N//4+1];a=a/(a[0]+1e-12)*N/(N-np.arange(len(a)));k=np.flatnonzero(a<0);k=k[0] if len(k) else len(a)
        if k<len(a)-2:P.append(int(k+np.argmax(a[k:])))
    r=-1.
    for p in P: # 上一轮、上上轮同一位置的偏离，说不说得准这一轮
        if 3*p>=len(z):continue
        t=np.arange(2*p,len(z));e=(z[t-p]+z[t-2*p])/2;r=max(r,1-np.mean(abs(z[t]-e))/(np.mean(abs(z[t]))+1e-12))
    return max(r,-.95) if r>-1 else -.9 if m>=24 else -1.,sm
def leap(x,q,H): # 头几步离现在有多远，以历史上同样步数的走法为 1
    r=[]
    for k in(4,12):
        k=min(k,H)
        if len(x)<12*k:return 0.
        M=np.median(sw(x,k),1);r.append(abs(np.median(q[4,:k])-M[-1])/(np.quantile(abs(M[k:]-M[:-k]),O['qt'])+.0+O['fl']*np.mean(abs(x-np.median(x)))+1e-12))
    return min(r)
def add(q,y,H,m):
    y=np.asarray(y,float)[-8192:];g=np.isfinite(y);m=max(int(m),1);q=np.sort(q,0)
    if g.sum()<300:return q
    if O['comb']:q=np.sort(C.add(q,y,H,m),0)
    z=y[-4096:];b=np.isfinite(z)
    if b.sum()<50:return q
    x=np.interp(np.arange(len(z)),np.flatnonzero(b),z[b]);rho,sm=look(x,m)
    if rho==-1:return q
    g1=np.clip((O['r0']-rho)/O['rw'],0,1)*np.clip((sm-O['s0'])/O['s1'],0,1) *np.clip(len(z)/O['n0']-1,0,1);j=O['jt']*np.clip((leap(x,q,H)-O['j0'])/O['j1'],0,1)
    v=np.clip(m/12-1,0,1);g1=g1*v;j=j*v*np.clip((O['jr']-rho)/.2,0,1) # 一轮不到十几步的（周、月、季）不管
    if g1<=0 and j<=0:return q
    h=np.arange(1,H+1);a=np.sort(A.predict(y,H,m,''),0);v=g1*O['tl']*O['h0']/(O['h0']+h);u=np.maximum(g1*O['ta'],j*O['jh']/(O['jh']+h));u=np.minimum(u,1-v)
    r=(1-u-v)*q+u*a+(v*np.sort(L.predict(y,H,m,''),0) if g1>0 else 0)
    if not np.isfinite(r).all():return q
    r=np.sort(r,0);return np.maximum(r,0) if y[g].min()>=0 else r
