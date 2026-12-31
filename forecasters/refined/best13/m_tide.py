"""潮位专用：月亮和太阳引起的潮，周期是固定的天文常数。照这些周期一次拟合好，剩下的（风和气压引起的增水）再交给预测程序。
用法：y2, back = remove(y, freq, H)；q = 预测(y2)；q2 = back(q)。历史至少 15 天。只用 NumPy。"""
import numpy as np
# 每小时转多少度，教科书常数；后面是大致的相对大小，周期太近、历史太短分不开时按它分
C=dict(M2=(28.9841042,1.),S2=(30.,.46),N2=(28.4397295,.19),K2=(30.0821373,.13),K1=(15.0410686,.58),O1=(13.9430356,.41),P1=(14.9589314,.19),Q1=(13.3986609,.08),L2=(29.5284789,.03),T2=(29.9589333,.03),NU2=(28.5125831,.04),MU2=(27.9682084,.03),N22=(27.8953548,.03),
 J1=(15.5854433,.03),M1=(14.4966939,.03),OO1=(16.1391017,.02),RHO=(13.4715145,.02),S1=(15.,.02),M3=(43.4761563,.02),M4=(57.9682084,.05),MS4=(58.9841042,.03),MN4=(57.4238337,.03),S4=(60.,.01),M6=(86.9523127,.02),MK3=(44.0251729,.02),MF=(1.0980331,.03),MM=(.5443747,.03))


def remove(y,freq,H,lam=.02,back=8192):
    y=np.asarray(y,float);n=len(y);f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');k=int(f[:len(f)-len(u)] or 1);sec={'T':60,'MIN':60,'H':3600}.get(u)
    if not sec:return y,lambda q:q
    h=sec*k/3600.;g=np.flatnonzero(np.isfinite(y));g=g[g>=n-back]
    if len(g)*h<15*24:return y,lambda q:q
    w=np.array([v[0] for v in C.values()])*np.pi/180*h;a=np.array([v[1] for v in C.values()]);t=np.arange(n+H)-n;M=np.outer(t,w);X=np.c_[np.cos(M),np.sin(M)]*np.r_[a,a]          # 按常见大小缩放再加惩罚：分不开的几个就按常见比例分
    T=len(g)*h/24;s=np.clip(np.r_[t[g[0]]:0]/(n+1e-9),-1,0);Z=np.c_[X[g],np.ones(len(g)),t[g]/n,(t[g]/n)**2];x=y[g]
    # 两遍：第二遍少听大风天的
    v=np.ones(len(g));P=np.diag(np.r_[np.full(2*len(a),lam),0,0,0])
    for _ in range(3):A=(Z*v[:,None]).T@Z/v.sum();b=np.linalg.solve(A+P*np.trace(A[:2*len(a),:2*len(a)])/(2*len(a))+1e-12*np.eye(len(P)),(Z*v[:,None]).T@x/v.sum());r=np.abs(x-Z@b);v=1/np.maximum(r,1.5*np.median(r)+1e-12)
    p=X@b[:2*len(a)];return y-p[:n],lambda q:q+p[n:]
