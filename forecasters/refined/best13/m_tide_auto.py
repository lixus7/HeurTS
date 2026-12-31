"""看历史自己认潮位：月亮的几个周期（12.42、12.66、25.82 小时）跟钟点对不上，别的数据里几乎没有。
share(y, freq) 返回扣掉太阳日节律和慢变化以后，月亮周期还占剩余起伏的几成。超过门槛就当潮位"""
import numpy as np
W=np.array([28.9841042,28.4397295,13.9430356,57.9682084])*np.pi/180      # 每小时转多少弧度：M2、N2、O1、M4
SUN=np.array([15.,30.,45.,60.,75.,90.])*np.pi/180


def share(y,freq,days=60):
    y=np.asarray(y,float);f=str(freq).upper().split('-')[0];u=f.lstrip('0123456789');k=int(f[:len(f)-len(u)] or 1);sec={'T':60,'MIN':60,'H':3600}.get(u)
    if not sec or sec*k>3*3600:return 0.
    h=sec*k/3600.;y=y[-int(days*24/h):];g=np.flatnonzero(np.isfinite(y))
    if len(g)*h<15*24 or np.ptp(y[g])==0:return 0.
    s=max(1,int(1/h));g=g[::s] if s>1 else g;t=g*h;x=y[g];d=t/t[-1];c=lambda w:np.c_[np.cos(np.outer(t,w)),np.sin(np.outer(t,w))]
    B=np.c_[np.ones(len(t)),d,d*d,np.cos(np.pi*np.outer(d,np.arange(1,9))),c(SUN)];r=x-B@np.linalg.lstsq(B,x,rcond=None)[0];Z=c(W);Z=Z-B@np.linalg.lstsq(B,Z,rcond=None)[0];e=r-Z@np.linalg.lstsq(Z,r,rcond=None)[0];return float(1-(e@e)/(r@r+1e-12))
