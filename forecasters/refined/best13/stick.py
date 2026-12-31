"""卡住不动的序列：停在原值的机会不够就补足。任何程序后面接一句 q = stick(q, y)。只用 NumPy。

现在这个值已经停了 L 步。数历史上每一段停着不动的：停够 L/2 步以后，平均多久动一次，得出第 h 步还没动的机会 p。
预测的分布里，正好落在现在这个值上的份量是 f。f 不到 p 时，掺进一份“就停在这里”，把份量补到九成 p。
停了不到 8 步的不算卡住（取整的读数慢慢爬升时，也会连着几步一样），一个数都不改。
"""
import numpy as np
Q=np.arange(1,10)/10
def stay(y,H,look=2048,frac=.5,prior=1.,lmin=8):
    """已经停了 L 步。历史上每一段停着不动的，停够 frac*L 以后，平均多久动一次 → 第 h 步还没动的机会"""
    y=np.asarray(y,float)[-look:];n=len(y)
    if n<8 or not np.isfinite(y[-1]):return None
    g=np.isfinite(y);z=y[g];c=np.flatnonzero(z[1:]!=z[:-1])+1;e=np.r_[0,c,len(z)];run=np.diff(e);L=run[-1]
    if L<lmin:return None
    l0=max(2,int(np.ceil(frac*L)));k=run>=l0;exp=(run[k]-l0).sum()+k.sum();ch=k.sum()-1          # 最后一段还没动
    hz=(ch+prior)/(exp+prior*2);return (1-min(hz,1))**np.arange(1,H+1)
def stick(q,y,force=.9,p=None):
    y=np.asarray(y,float);H=q.shape[1];p=stay(y,H) if p is None else p
    if p is None:return q
    q=np.sort(q,0);v=y[-1];e=1e-6*(np.nanstd(y)+abs(v))+1e-12;r=q.copy()
    for j in range(H):
        z=q[:,j];t=np.r_[0.,Q,1.];zz=np.r_[2*z[0]-z[1] if z[0]<z[1] else z[0],z,2*z[8]-z[7] if z[8]>z[7] else z[8]]
        lo=np.interp(v-e,zz,t,left=0,right=1) if zz[-1]>zz[0] else 0.;hi=np.interp(v+e,zz,t,left=0,right=1) if zz[-1]>zz[0] else 1.
        a=(zz<v-e).sum();b=(zz<=v+e).sum()
        lo=0. if a==0 else (1. if a==11 else t[a-1]+(t[a]-t[a-1])*(v-e-zz[a-1])/max(zz[a]-zz[a-1],1e-300));hi=0. if b==0 else (1. if b==11 else t[b-1]+(t[b]-t[b-1])*(v+e-zz[b-1])/max(zz[b]-zz[b-1],1e-300))
        f=max(hi-lo,0.);w=force*(p[j]-f)/(1-f) if p[j]>f else 0.
        if w<=.02:continue
        # 混合分布的分位：低于 v 的部分概率乘 (1-w)，v 上多出 w
        u=Q;A=lo*(1-w);B=A+w+(hi-lo)*(1-w);s=np.where(u<A,u/(1-w),np.where(u>B,(u-w)/(1-w),np.nan));r[:,j]=np.where(np.isnan(s),v,np.interp(np.nan_to_num(s),t,zz))
    return r
