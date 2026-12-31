import numpy as np
from math import log,ceil,pi
from scipy.signal import lfilter
from scipy.optimize import nnls
TAU=np.arange(1,10)/10.0
GAUSS=np.array([-1.2816,-.8416,-.5244,-.2533,0,.2533,.5244,.8416,1.2816])*1.2533
# ---------- 小工具 ----------
def smo(a,b):
 """末轴上的环形滑动平均，b 为奇数"""
 if b<=1 or a.shape[-1]<=b:
  return a
 h=b//2
 e=np.concatenate([a[...,-h:],a,a[...,:h]],-1)
 c=np.cumsum(e,-1)
 c=np.concatenate([np.zeros(a.shape[:-1]+(1,)),c],-1)
 return(c[...,b:]-c[...,:-b])/b
def nmed(X):
 """沿 0 轴求中位数，跳过 nan；全 nan 返回 nan"""
 S=np.sort(X,0)
 c=np.isfinite(X).sum(0)
 j=np.arange(X.shape[1])
 return np.where(c>0,.5*(S[np.maximum(c-1,0)//2,j]+S[np.minimum(c//2,len(S)-1),j]),np.nan)
def qt(S,c=None):
 """末轴已排好序（nan 在后），c 为有效个数；返回 (..., 9) 分位数"""
 c=np.full(S.shape[:-1],S.shape[-1])if c is None else c
 pos=TAU*np.maximum(c[...,None]-1,0)
 i=pos.astype(int)
 a=np.take_along_axis(S,i,-1)
 b=np.take_along_axis(S,np.minimum(i+1,np.maximum(c[...,None]-1,0)),-1)
 return a+(pos-i)*(b-a)
def med(X):
 """沿 0 轴的中位数，排序实现，比 np.median 快"""
 S=np.sort(X,0)
 k=len(S)
 return.5*(S[(k-1)//2]+S[k//2])
def cum(x):
 return np.concatenate([[0.0],np.cumsum(x)])
def phase(P,i,n):
 return np.minimum(((i-n)%P).astype(int),int(P)-1)
def rows(x,P):
 n=len(x)
 K=int(n/P+1e-9)
 st=np.ceil(n-P*np.arange(K,0,-1)-1e-9).astype(int)
 I=np.maximum(st,0)[:,None]+np.arange(int(P))
 return x[I],I
def periods(m,freq,n):
 """返回从短到长的可用周期，和主周期"""
 f=str(freq).upper().split('-')[0]
 d=''.join(c for c in f if c.isdigit())
 u=''.join(c for c in f if c.isalpha())
 k=max(int(d),1)if d else 1
 sec={'S':1,'T':60,'MIN':60,'H':3600}.get(u)
 L,main,hr=[],0,0
 if sec:
  s=sec*k
  L=[3600/s,86400/s,604800/s]
  hr,main=L[:2]
 elif u=='D':
  L=[7/k,365.25/k]
 elif u=='B':
  L=[5/k,261/k]
 elif u[:1]=='W':
  L=[52.1775/k]
 elif u[:1]=='M':
  L=[12/k]
 elif u[:1]in('Q',):
  L=[4/k]
 m=float(m)if m and np.isfinite(m)else 1.0
 if m>=2 and all(abs(m/q-1)>.02 for q in L):
  L.append(m)
 L=sorted(q for q in L if q>=2 and n>=2*q and(q>=6 or q!=hr))
 if not L:
  return[],1
 if main not in L:
  near=[q for q in L if abs(m/q-1)<=.02]
  main=near[0]if near else L[0]
 return L,main
def fill(x,P):
 """缺失值：同相位中位数 + 当时的水平"""
 n=len(x)
 bad=~np.isfinite(x)
 if not bad.any():
  return x
 p=int(P)if P>=2 else min(max(n//20,1),10)
 K=-(-n//p)
 X=np.concatenate([np.full(K*p-n,np.nan),x]).reshape(K,p)
 ph=np.zeros(p)
 if P>=2:
  ph=np.nan_to_num(nmed(X-nmed(X.T)[:,None]))
 lv=nmed((X-ph).T)
 g=np.isfinite(lv)
 pos=np.arange(K)*p+(p-1)/2-(K*p-n)
 est=np.interp(np.arange(n),pos[g],lv[g])+ph[(np.arange(n)-n)%p]
 return np.where(bad,est,x)
def events(x,P):
 """一次性事件收到界上；连到末尾的不动；超过一成则全不动"""
 R,I=rows(x,P)
 p=R.shape[1]
 D=R-med(R.T)[:,None]
 D=D-med(D)
 sp=smo(1.4826*med(np.abs(D)),max(3,2*(p//24)+1)if p>=12 else 1)
 if sp.mean()<=0:
  return x
 lim=4*np.maximum(sp,.4*sp.mean())
 bad=np.abs(D)>lim
 if not bad.any()or bad.mean()>.1:
  return x
 b=bad.ravel()
 run=np.nonzero(np.cumsum(b[::-1])>.5*np.arange(1,b.size+1))[0]
 if run.size:
  b[b.size-1-run[-1]:]=False
 x=x.copy()
 x[I.ravel()[b]]-=(D-np.clip(D,-lim,lim)).ravel()[b]
 return x
def tmpl(x,P):
 """逐圈因果样板：第 k 行只用前 k 圈，最后一行给未来用。大形状和细节各自收缩"""
 R,_=rows(x,P)
 K,p=R.shape
 mu=R.mean(1)
 e=np.concatenate([[2*mu[0]-mu[1]],mu,[2*mu[-1]-mu[-2]]])
 sl=np.gradient(.25*e[:-2]+.5*e[1:-1]+.25*e[2:])/P
 R=R-mu[:,None]-sl[:,None]*(np.arange(p)-(p-1)/2)
 if K>=5:
  md=med(R)
  d=np.abs(R-md)
  sp=3*(smo(1.4826*med(d),3 if p>=12 else 1)+.3*d.mean())
  R=np.clip(R,md-sp,md+sp)
 R=R-R.mean(1)[:,None]
 kk=np.arange(1,K+1)
 A,E,N=[],[],[]
 for lam in(.75,.9,.97):
  den=(1-lam**kk)/(1-lam)
  if K<64:
   a=np.tril(np.append(1,lam**kk)[np.abs(kk[:,None]-kk)])@R
  else:
   a=lfilter([1.],[1.,-lam],R,axis=0)
  a=a/den[:,None]
  A.append(a)
  E.append(np.abs(R[1:]-a[:-1]).mean()+1e-12)
  N.append(den**2*(1-lam*lam)/(1-lam**(2*kk)))
 w=(np.array(E)/min(E))**-12.0
 w/=w.sum()
 T=sum(a*b for a,b in zip(w,A))
 ne=sum(a*b for a,b in zip(w,N))
 b=2*(p//24)+1
 Ts=smo(T,b)
 er=R-T[-1]
 es=smo(er,b)
 out=np.zeros((K+1,p))
 for t,v in((Ts,es),(T-Ts,er-es)):
  v=(v**2).mean()*K/(K-1)
  en=max((t[-1]**2).mean()-2*v/ne[-1],0)
  out[1:]+=t*(en/(en+2*v/ne+1e-12))[:,None]
 return out-out.mean(1)[:,None]
# ---------- 非整数周期的振荡 ----------
def sines(z,kmax,ext,val=None):
 """逐根加正弦并联合微调；返回在 0..N+ext 上的曲线；给了 val 就逐根验收"""
 N=len(z)
 t=np.arange(N)-N/2.0
 tt=np.arange(N+ext)-N/2.0
 win=np.hanning(N)
 zb=1e-3*N
 nf=4096
 lo=4*nf//N
 fr=np.zeros(0)
 e=z
 best=(0.0,0,1.0)
 for k in range(1,kmax+1):
  A=np.abs(np.fft.rfft(e*win,nf))
  A[:lo]=0
  fr=np.append(fr,np.argmax(A)/nf)
  for it in range(k<2 and val is not None,2):
   th=2*pi*np.outer(t,fr)
   C,S=np.cos(th),np.sin(th)
   B=np.hstack([np.ones((N,1)),C,S])
   if it<1:
    G=B.T@B
    G[np.diag_indices(2*k+1)]+=zb
    co=np.linalg.solve(G,B.T@z)
    J=(S*-co[1:k+1]+C*co[k+1:])*(2*pi*t)[:,None]
    rs=z-B@co
    Q=np.hstack([B,J])
    G=Q.T@Q
    G[np.diag_indices(3*k+1)]*=1+1e-3
    G[np.diag_indices(3*k+1)]+=1e-9
    df=np.linalg.solve(G,Q.T@rs)[2*k+1:]
    fr=np.clip(fr+np.clip(df,-.5/N,.5/N),1.0/N,.5)
  G=B.T@B
  G[np.diag_indices(2*k+1)]+=zb
  co=np.linalg.solve(G,B.T@z)
  e=z-B@co
  if val is not None:
   th=2*pi*np.outer(tt[N:],fr)
   f=np.cos(th)@co[1:k+1]+np.sin(th)@co[k+1:]
   g=1-((val-f-co[0])**2).mean()/max(((val-z.mean())**2).mean(),1e-12)
   if g>best[0]+.005:
    best=(g,k,float(np.clip((f*val).sum()/max((f*f).sum(),1e-12),.4,1)))
   if k>=2 and best[0]<.03 or k-best[1]>=3:
    break
 if val is not None:
  return best
 th=2*pi*np.outer(tt,fr)
 return np.cos(th)@co[1:k+1]+np.sin(th)@co[k+1:],1-(e**2).mean()/max(z.var(),1e-12)
def osc(r,H):
 n=len(r)
 N=min(n,1024)
 if N<60:
  return None
 z=r[-N:]
 c=cum(z)
 i=np.arange(N)
 h=N//8
 a,b=np.maximum(i-h,0),np.minimum(i+h+1,N)
 z=z-(c[b]-c[a])/(b-a)
 s=z.std()
 if s<1e-9:
  return None
 z=np.clip(z/s,-4,4)
 c1=2*N//3
 g,k,sh=sines(z[:c1],10,N-c1,z[c1:])
 if k==0 or g<.15:
  return None
 f,ein=sines(z,k,H)
 f=f*s*sh
 f[N:]/=1+(np.arange(1,H+1)/N)**2
 infl=min(max(((1-g)/max(1-ein,.02))**.5,1),1.8)
 return np.concatenate([np.zeros(n-N),f]),infl,n-N
# ---------- 远处的水平：由“相邻等长两段差多少”推出每种尾部均值该留多少 ----------
def struct(r,W,H):
 n=len(r)
 c=cum(r)
 Ls=2**np.arange(0,int(np.log2(n/5))+1)
 D=[]
 for L in Ls:
  k=max(1,L//16)
  D.append((np.abs(c[2*L::k]-2*c[L:-L:k]+c[:-2*L:k]).mean()/L)**2*pi/2)
 D=np.array(D)
 D=D+1e-9*D.max()+1e-15
 tau=np.array([q for q in(2.,8.,32.,128.,512.,2048.)if q<n/2]+[20.*n])
 q=np.concatenate([[0.],np.exp(-1/tau)])
 o=1-q
 def G(k):
  return k+2*q*(k*o-1+q**k)/o**2
 L=Ls[:,None].astype(float)
 B=2*(G(L)-q*(1-q**L)**2/o**2)/L**2
 bm=B.max(0)
 w=(np.sqrt(n/Ls)/D)[:,None]
 a=nnls(B/bm*w,D*w[:,0])[0]/bm
 W=np.asarray(W,float)
 wi=np.minimum(W[:,None],W[None])[...,None]
 wj=np.maximum(W[:,None],W[None])[...,None]
 C=((G(wi)+q*(1-q**wi)*(1-q**(wj-wi))/o**2)/(wi*wj))@a
 J=len(W)
 M=np.ones((J+1,J+1))
 M[J,J]=0
 M[:J,:J]=C+np.eye(J)*1e-3*D[0]
 h=np.arange(1,H+1.0)
 dec=np.exp(-h[:,None]/np.concatenate([[1e-3],tau]))
 k=(dec*a)@((1-q**W[:,None])/(W[:,None]*o)).T
 s=np.linalg.solve(M,np.vstack([k.T,np.ones(H)]))[:J]
 return s if np.isfinite(s).all()and np.abs(s).max()<3 else None
# ---------- 短历史的经典办法：去季节 + 带阻尼趋势的指数平滑，约一百组加权 ----------
def ets(y,P,H):
 n=len(y)
 sea=np.zeros(H)
 mul=False
 z=y
 if P>=2 and n>=2*P:
  p=int(P)
  c=cum(y)
  ma=(c[p:]-c[:-p])/p
  ma=.5*(ma[1:]+ma[:-1])if p%2==0 else ma
  a0=p//2
  s=min(len(ma)-1,p)
  i=np.arange(n)-a0
  L=len(ma)-1
  lev=ma[np.clip(i,0,L)]
  if s>0:
   lev=lev+np.minimum(i,0)*(ma[s]-ma[0])/s+np.maximum(i-L,0)*(ma[-1]-ma[-1-s])/s
  mul=y.min()>0 and lev.min()>.2*ma.min()>0
  d=y/lev-1 if mul else y-lev
  R,_=rows(d,P)
  md=np.median(R,0)
  md=md-md.mean()
  v=((R-md)**2).mean()*1.5/len(R)
  en=max((md**2).mean()-2*v,0)
  md=md*en/(en+2*v+1e-15)
  md=np.maximum(md,-.95)if mul else md
  si=md[phase(P,np.arange(n),n)]
  sea=md[phase(P,np.arange(n,n+H),n)]
  z=y/(1+si)if mul else y-si
 al,be,ph=[g.ravel()for g in np.meshgrid([.1,.25,.45,.7,.95],[0,.05,.15,.35,.6],[.8,.9,.97,1.])]
 k0=min(8,max(n//3,1))
 l=np.full(al.size,np.median(z[:min(3,n)]))
 b=np.full(al.size,np.median(np.diff(z[:k0+1]))if n>3 else 0.)
 b=np.where(be==0,0.,b)
 ab=al*be
 Lv,Tr=np.empty((n,al.size)),np.empty((n,al.size))
 for i in range(n):
  pb=ph*b
  f=l+pb
  e=z[i]-f
  l=f+al*e
  b=pb+ab*e
  Lv[i],Tr[i]=l,b
 dm=np.cumsum(ph**np.arange(1,H+1)[:,None],0)
 hh=np.unique(np.linspace(1,max(1,min(H,n//3)),8).astype(int))
 err=np.zeros(al.size)
 t0=max(1,min(n//4,20))
 for h in hh:
  if n-h-t0>=1:
   err+=np.abs(z[t0+h:][:,None]-Lv[t0:n-h]-Tr[t0:n-h]*dm[h-1]).mean(0)
 err+=1e-3*err.mean()+1e-12
 w=(err/err.min())**-8.0
 f=(Lv[-1]+Tr[-1]*dm)@(w/w.sum())
 return f*(1+sea)if mul else f+sea
# ---------- 主体（在换过尺度的序列上） ----------
def main_q(x0,obs,H,L,P1,n):
 """x0 已补缺；返回 (9,H)，以及收过异常的历史"""
 x=x0
 cand=[q for q in L if n>=8*q and q>=4 and q<1500]
 if P1>=4 and n>=5*P1:
  x=events(x,max([q for q in cand if q>=P1]or[P1]))
 clean=x
 # 1 样板
 per,r=[],x
 PH={P:phase(P,np.arange(n+H),n)for P in L}
 if P1 not in PH:
  PH[P1]=np.zeros(n+H,int)
 for P in L:
  T=tmpl(r,P)
  r=r-T[-1][PH[P][:n]]
  per.append((P,T,np.concatenate([np.zeros((len(T),1)),np.cumsum(T,1)],1)))
 # 5 非整数振荡
 of=np.zeros(H)
 oinf,omin=1.0,0
 o=osc(r,H)
 if o is not None:
  oc,oinf,omin=o
  r,x,x0=r-oc[:n],x-oc[:n],x0-oc[:n]
  of=oc[n:]
 p1=int(P1)
 q=p1*ceil(8/p1)
 # 3 漂不漂、噪声多大
 def V(l):
  l=int(min(max(l,1),max(n//2,1)))
  if l>=P1>1:
   l=min(int(round(round(l/P1)*P1)),n-1)
  return np.abs(r[l:]-r[:-l]).mean()+1e-9
 l=min(H,n/8)
 s1=[log(V(2*l)/V(l/2))/log(4),log(V(l)/V(l/4))/log(4)]if l>=4 else[log(V(4*l+1)/V(1))/log(max(int(4*l+1),2))]
 g=float(np.clip((np.mean(s1)-.05)/.38,0,1))
 sh=1/(1+(n/80)**2)
 g=(1-sh)*g+sh*.9
 # 4 稳健的长窗口水平
 rr=r
 kb=n//q
 if kb>=4:
  lo=n-kb*q
  Rb=r[lo:].reshape(kb,q)
  bm=med(Rb.T)
  ce=med(bm)
  few=1+3*g+4*(50/n)**2
  d=np.abs(bm-ce)
  lim=(1.4826*med(d.ravel())+.1*d.mean())*1.5*few
  d=np.abs(Rb-bm[:,None])
  ls=max(1.4826*med(d.ravel()),.25*d.mean())*few
  bl=np.clip(bm,ce-lim,ce+lim)
  bl=np.concatenate([np.full(lo,bl[0]),np.repeat(bl,q)])
  rr=np.clip(r,bl-ls,bl+ls)
 # 9 每个相位的宽窄
 sp=np.ones(p1)
 K1=int(n/P1+1e-9)
 if p1>=4 and K1>=4:
  R=rows(r,P1)[0][-60:]
  d=np.abs(R-med(R)).mean(0)
  k=len(R)
  dm=d.mean()+1e-12
  sp=(k*smo(d,3 if p1>=12 else 1)/dm+4)/(k+4)
  if k>=8:
   nb=np.maximum(d,np.maximum(np.roll(d,1),np.roll(d,-1)))if p1>=12 else d
   sp=np.minimum(sp,3*nb/dm+.02)
 ap=np.minimum(1,2*sp)
 # 回测的 (起点, 距离)
 t0=max(2,min(n//3,int(2*P1)),min(omin,n//2),n-max(3000,6*H))
 hmax=min(H,max(n-t0-max(2,n//10),1))
 ns=max(int(ceil(log(hmax)/log(2.9))),0)+1
 ed=np.unique(np.round(np.geomspace(1,hmax+1,ns+1)).astype(int))if hmax>1 else np.array([1,2])
 S=len(ed)-1
 N=250
 i=np.arange(N)
 fr=(i*.6180339887)%1
 hs=(ed[:-1,None]+np.floor((ed[1:]-ed[:-1])[:,None]*fr)).astype(int)
 ts=(n-hs)-np.floor((n-hs-t0+1)*((i+.5)/N)**1.4).astype(int)
 t=np.concatenate([ts.ravel(),np.full(H,n)])
 h=np.concatenate([hs.ravel(),np.arange(1,H+1)])
 ix=t+h-1
 np_=S*N
 u1=np_+1
 yb=x0[ix[:np_]]
 okb=obs[ix[:np_]].reshape(S,N)
 hc=np.sqrt(ed[:-1]*np.maximum(ed[1:]-1,1.0))
 lh,lf=np.log(hc),np.log(np.arange(1,H+1.0))
 span=np.maximum(n-hc-t0,1.0)
 # 样板查表
 St,Sl=np.zeros(len(t)),np.zeros(len(t))
 ks,pt=[],[]
 for P,T,CT in per:
  k=np.clip(len(T)-1+np.floor((t-n)/P+1e-9).astype(int),0,len(T)-1)
  ph=PH[P][ix]
  St+=T[k,ph]
  if P>P1:
   Sl+=T[-1][ph]
  ks.append(k)
  k=k[:u1]*CT.shape[1]
  pt.append((PH[P],CT.ravel(),k,CT.ravel().take(k+PH[P].take(t[:u1]))))
 c,cr=cum(x),cum(rr)
 tu=t[:u1]
 ex=np.minimum(np.arange(len(t)),np_)
 def tail(w):
  lo=np.maximum(tu-w,0)
  s=c.take(tu)-c.take(lo)
  for a,C,k,b in pt:
   s+=C.take(k+a.take(lo))-b
  return s/(tu-lo)
 W=[1]
 while W[-1]*3<n/1.5:
  W.append(W[-1]*3)
 W.append(n)
 TM=np.empty((u1,len(W)))
 for j,w in enumerate(W):
  if w<=q or kb<4:
   TM[:,j]=tail(w)
  else:
   lo=np.maximum(tu-w,0)
   TM[:,j]=(cr[tu]-cr[lo])/(tu-lo)
 TM=TM[ex]
 aph=ap[PH[P1][ix]]if p1>1 else np.ones(len(t))
 base=TM[:,-1]
 F=[(TM[:,:-1]-TM[:,1:])*aph[:,None]]
 nn=[np.array(W[:-1],float)]
 v1=V(1)
 B0=np.zeros((len(t),len(W)-1))
 for j,w in enumerate(W[:-1]):
  la=min(max(4*w,12),max(n//4,2))
  s2=max(V(la)**2-v1**2,0)/max(la-1,1)
  qn=s2/max(v1**2/2-s2/2,1e-3*v1**2)
  mult=qn*w*w/(qn*w*w+.7)
  mult=(1-sh)*mult+sh*max(mult,.6)
  disc=min(1,n/(10*w))**.5
  B0[:,j]=mult*(g+(1-g)*disc*np.exp(-h/(2.5*w)))
 J=B0.shape[1]
 for P,k0 in[(P,k)for(P,_,_),k in zip(per,ks)if P>=P1][:2]:
  bi=np.minimum(np.floor(ix-P*np.ceil(h/P)+.5).astype(int),t-1)
  good=(bi>=0)&(t>=P)
  b2=np.maximum(bi,0)
  v=x[b2]-tail(int(P))[ex]
  for(P_,T,_),k in zip(per,ks):
   v=v-T[k,PH[P_][b2]]
  F.append((v*good)[:,None])
  nn.append(np.array([P/3]))
 F=np.hstack(F)
 nn=np.concatenate(nn)
 lvl=base+(F[:,:J]*B0).sum(1)
 # 带惩罚的分段回归，向先验收
 u=(yb-St[:np_]-lvl[:np_]).reshape(S,N)
 Fb=F[:np_].reshape(S,N,-1)
 good=okb.sum(1)>=8
 js=np.arange(len(nn))
 lam=6*np.maximum(nn,np.where(js<J,hc[:,None],hc[:,None]/3))/span[:,None]
 e=u
 for _ in range(2):
  a=np.abs(e)*okb
  w=okb/(a+.5*a.sum(1)[:,None]/np.maximum(okb.sum(1),1)[:,None]+1e-9)
  Xw=(Fb*w[...,None]).transpose(0,2,1)
  G=Xw@Fb
  dg=G[:,js,js]
  G[:,js,js]+=lam*dg+1e-6*dg.mean(1)[:,None]+1e-9
  dl=np.linalg.solve(G,Xw@u[...,None])
  e=u-(Fb@dl)[...,0]
 dl=dl[...,0]*good[:,None]
 dl=np.clip(dl,-1.5,1.5)
 gs=np.nonzero(good)[0]
 if gs.size==0:
  gs=np.array([0])
 DL=np.vstack([np.repeat(dl,N,0),np.stack([np.interp(lf,lh[gs],dl[gs,j])for j in range(dl.shape[1])],1)])
 lvl=lvl+(F[:,:J]*DL[:,:J]).sum(1)
 yst=(F[:,J:]*DL[:,J:]).sum(1)
 # 10 远处水平
 if n>200:
  sw=struct(r,W,H)
  if sw is not None:
   om=min((n-200)/200,1)*h/(h+n/4)
   ls=(TM*sw.T[h-1]).sum(1)
   lvl=lvl+om*(base+(ls-base)*aph-lvl)
 A=St+lvl+yst
 # 7 像目标的那几天
 wk=[(T,k,P)for(P,T,_),k in zip(per,ks)if abs(P-7*P1)<1e-6]
 if wk and p1>=4 and P1==p1 and K1>=14:
  X=rows(x,P1)[0]
  X=X-X.mean(1)[:,None]
  lags=[l for l in list(range(1,15))+[21,28]if l<K1]
  rec=.5**(np.arange(K1)[::-1]/28.0)
  co=np.empty((len(lags),p1))
  cn=np.empty((len(lags),1))
  for j,l in enumerate(lags):
   wr=rec[l:]
   co[j]=wr@np.abs(X[l:]-X[:-l])
   cn[j]=wr.sum()
  co=smo(co,2*(p1//16)+1)
  mb=co.sum(0)/cn.sum()
  co=(co+2*mb)/(cn+2)
  co=.85*co+.15*co.mean(1)[:,None]+1e-6+.02*mb.mean()
  cw=(co/co.min(0))**-4.0
  nu,de=np.zeros((K1+7,p1)),np.full((K1+7,1),1e-9)*np.ones(p1)
  SB=np.zeros((7,K1+7,p1))
  for j in range(len(lags)-1,-1,-1):
   l=lags[j]
   m_=min(K1,K1+7-l)
   nu[l:l+m_]+=cw[j]*X[:m_]
   de[l:l+m_]+=cw[j]
   if l<=7:
    SB[l-1]=nu/de
  s0=n-K1*p1
  td=(ix-s0)//p1
  a=np.maximum(td-np.maximum((t-s0)//p1,0),0)
  wkb=a//7
  sb=SB[a-7*wkb,np.clip(td-7*wkb,0,K1+6),PH[P1][ix]]
  T,k,_=wk[0]
  dmean=T.reshape(len(T),7,p1).mean(2)[k,PH[wk[0][2]][ix]//p1]
  Bf=lvl+dmean+sb
  ea,eb=[(np.abs(yb-f[:np_]).reshape(S,N)*okb).sum(1)+1e-9 for f in(A,Bf)]
  ws=np.clip(.5+2.5*np.log(ea/eb),0,.9)
  wb=np.concatenate([np.repeat(ws,N),np.interp(lf,lh[gs],ws[gs])])
  A=A+wb*(Bf-A)
 # 误差的尺度：时刻 × 近期起伏 × 预测高低
 ad=cum(np.abs(np.diff(r)))
 wv=2*q
 lo=np.maximum(t-1-wv,0)
 m0=ad[-1]/max(n-1,1)+1e-9
 k0=6+40*sh
 rv=((ad[t-1]-ad[lo])+k0*m0)/(t-1-lo+k0)/m0
 sc=np.clip(rv,.2,5)**(.5*np.exp(-h/(4.0*wv)))
 if p1>1:
  sc=sc*sp[PH[P1][ix]]
 sc=sc+1e-6
 e=(yb-A[:np_]).reshape(S,N)
 sb_=sc[:np_].reshape(S,N)
 ms=(np.abs(e/sb_)*okb).sum(1)/np.maximum(okb.sum(1),1)+1e-9
 fm,fs=A[:np_].mean(),A[:np_].std()+1e-9
 z=np.clip((A-fm)/fs,-2.5,2.5)
 ze=np.abs(e/sb_)/ms[:,None]
 b=float(((np.minimum(ze,6)-1)*z[:np_].reshape(S,N))[okb].mean())*n/(n+100)if okb.any()else 0
 sc=sc*np.clip(1+b*z,.35,2.5)
 e=e/sc[:np_].reshape(S,N)
 # 各段分位数，向合并后的形状收
 QT=np.zeros((S,9))
 if good.any():
  cn=okb.sum(1)
  ms=(np.abs(e)*okb).sum(1)/np.maximum(cn,1)+1e-9
  pool=qt(np.sort((e[gs]/ms[gs,None])[okb[gs]]))
  OW=qt(np.sort(np.where(okb,e,np.nan),1),cn)
  pool=(n*pool+10*GAUSS)/(n+10)
  for s in gs:
   ne=span[s]/(hc[s]+1)
   v=ne/(ne+4)
   qv=v*OW[s]+(1-v)*pool*ms[s]
   md=qv[4]
   QT[s]=md*v+(qv-md)*(1+min(.35,.6/ne))*oinf
 else:
  QT[0]=GAUSS*v1*.8
 QF=np.stack([np.interp(lf,lh[gs],QT[gs,j])for j in range(9)])
 ext=np.maximum(np.arange(1,H+1)/max(ed[gs[-1]+1]-1,1),1)**(.5*g)
 Q=A[np_:]+sc[np_:]*QF*ext
 # 8 同一时刻真的出现过什么
 kr=min(K1,28 if p1>=4 else 112//p1)
 if kr>=6 and(p1>1 or n>=30):
  zz=x0
  for P,T,_ in per:
   if P>P1:
    zz=zz-T[-1][PH[P][:n]]
  Z=rows(zz,P1)[0][-kr:]
  if p1>=24:
   Z=np.stack([Z,np.roll(Z,1,1),np.roll(Z,-1,1)],1)
  hf=kr//2
  flat=lambda a:qt(np.sort(a.reshape(-1,p1).T)).T
  qh,qf=flat(Z[:hf]),flat(Z)
  ph=PH[P1][ix]
  use=okb&(ix[:np_].reshape(S,N)>=n-(kr-hf)*P1)
  ties=np.mean(x0[obs]==x0[obs].min())
  cap=.8+.2*min(1,ties/.5)
  tl=TAU[:,None]
  g_=np.nonzero((use&good[:,None]).ravel())[0]
  sg=g_//N
  los=[]
  for pr in(A[g_]+sc[g_]*QT[sg].T,qh[:,ph[g_]]+Sl[g_]):
   d=yb[g_]-pr
   los.append(np.bincount(sg,np.maximum(tl*d,(tl-1)*d).sum(0),S)+1e-9)
  en=np.bincount(sg,minlength=S)>=15
  wd=np.where(en,np.clip(.4+2*np.log(los[0]/los[1]),0,cap),np.nan)
  j=np.nonzero(np.isfinite(wd))[0]
  if j.size:
   w=np.interp(lf,lh[j],wd[j])
   Q=Q+w*(qf[:,ph[np_:]]+Sl[np_:]-Q)
 return Q+of,clean
def core(y,H,m,freq):
 ok=np.isfinite(y)
 if not ok.any():
  return np.zeros((9,H))
 y=y[np.argmax(ok):]
 ok=np.isfinite(y)
 v=y[ok]
 amp=np.abs(v).max()
 if v.min()==v.max():
  return np.full((9,H),v[0])
 y,v=y/amp,v/amp
 n=len(y)
 L,P1=periods(m,freq,n)
 # 6 压缩尺度：不为负、高低差得多；历史越短越接近直线
 lo,hi=np.quantile(v,[.02,.98])
 tr=v.min()>=0 and hi>1.5*lo
 s=1.0
 if tr:
  s=np.median(v[v>0])*(1+(60/n)**4)
  x=np.arcsinh(y/s)
 else:
  x=y
 vx=x[ok]
 ce=np.median(vx)
 sd=np.abs(vx-ce).mean()
 x=(x-ce)/sd
 vx=x[ok]
 rg=1.5*(vx.max()-vx.min())
 lim=(vx.min()-rg,vx.max()+rg)
 def back(a):
  a=np.clip(a,*lim)*sd+ce
  return np.sinh(a)*s if tr else a
 if len(v)<5:
  d=np.abs(np.diff(vx)).mean()if len(vx)>1 else 1.
  Q=vx[-1]+GAUSS[:,None]*.8*d*np.sqrt(np.arange(1,H+1))
  Q=back(Q)
 else:
  x0=fill(x,P1)
  Q,clean=main_q(x0,ok,H,L,P1,n)
  Q=back(np.sort(Q,0))
  # 11 短历史掺经典办法
  share=.4*min(max((250-n)/100,0),1)
  if share>0:
   yc=back(clean)
   f=ets(yc,P1,H)
   a,b=yc.min(),yc.max()
   f=np.clip(f,a-(b-a),b+(b-a))
   if np.isfinite(f).all():
    Q=Q+share*(f-Q[4])
 # 硬边界、零和整数
 if v.min()>=0:
  Q=np.maximum(Q,0)
 if np.mean(v==v.min())>.02 and len(v)>50:
  Q=np.maximum(Q,v.min())
 if np.mean(v==v.max())>.02 and len(v)>50:
  Q=np.minimum(Q,v.max())
 if v.min()==0:
  Q=np.where(Q<.5*np.quantile(v[v>0],.02),0,Q)
 Q=Q*amp
 w=v*amp
 if amp<1e6 and np.all(np.abs(w-np.round(w))<1e-6)and np.median(np.abs(w))<=10:
  Q=np.round(Q)
 return np.sort(Q,0)
def predict(y,H,m,freq):
 y=np.array(y,dtype=float).ravel()[-8192:]
 H=int(H)
 y[~np.isfinite(y)]=np.nan
 with np.errstate(all='ignore'):
  try:
   Q=core(y,H,m,freq)
   if Q.shape==(9,H)and np.isfinite(Q).all():
    return Q
  except Exception:
   pass
  v=y[np.isfinite(y)]
  if not v.size:
   return np.zeros((9,H))
  a=np.max(np.abs(v))or 1.0
  q=np.quantile(v[-100:]/a,TAU)[:,None]
  w=np.minimum(np.sqrt(np.arange(1,H+1)/20.0),1)
  return np.sort((v[-1]/a*(1-w)+q*w)*a+np.zeros((9,H)),0)
