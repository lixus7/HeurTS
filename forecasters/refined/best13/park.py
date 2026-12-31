"""刚换到一个历史里少见的水平，而且停得很稳：已经停了 a 步，再停 h 步的机会当成 a/(a+h)，剩下的机会照原预测。两种可能混在一起取分位数。只用 NumPy。"""
import numpy as np
Q=np.arange(1,10)/10
O=dict(tol=.06,rare=.03,Lmin=6,sh=1.,lm=4096,grow=1.,big=.2,tight=.25,trim=1)
def run(y):
    y=y[-O['lm']:];g=np.isfinite(y)
    if g.sum()<100 or not np.isfinite(y[-1]):return None
    x=np.interp(np.arange(len(y)),np.flatnonzero(g),y[g]);n=len(x);r=np.subtract(*np.quantile(x,[.95,.05]))
    if r<=0:return None
    k=np.flatnonzero(abs(x[3:]-x[:-3])>=O['big']*r)                  # 三步之内跳了一大截的地方
    if not len(k):return None
    L=n-1-(k[-1]+3)+O['trim'];a=k[-1]                                # 最后一次跳完以后过了几步
    if L<O['Lmin'] or L>n//4:return None
    v=x[-L:];c=np.median(v[-max(3,L//2):]);j=abs(np.median(x[max(a-2,0):a+1])-c)
    if j<O['big']*r or np.ptp(np.quantile(v,[.05,.95]))>O['tight']*j or abs(np.median(v[:max(3,L//3)])-c)>O['tight']*j:return None
    ra=np.mean(abs(x[:-L-3]-c)<O['tight']*j/2);return L,c,v,float(np.clip(1.5-ra/O['rare'],0,1))
def add(q,y,m,freq):
    if str(freq).upper().split('-')[0].lstrip('0123456789') not in('S','SEC','T','MIN','H'):return q
    r=run(np.asarray(y,float))
    if r is None or r[3]<=0:return q
    L,c,v,u=r;H=q.shape[1];h=np.arange(1,H+1);p=u*O['sh']*L/(L+h);d=np.abs(np.diff(v)).mean()+1e-12;e=np.quantile(v-c,Q)[:,None];z=c+e*np.sqrt(1+O['grow']*h/L)
    x=np.r_[q,z];w=np.r_[np.tile((1-p)/9,(9,1)),np.tile(p/9,(9,1))];i=x.argsort(0);x=np.take_along_axis(x,i,0);w=np.take_along_axis(w,i,0);k=w.cumsum(0)-w/2;return np.stack([np.interp(Q,k[:,j],x[:,j]) for j in range(H)],1)
