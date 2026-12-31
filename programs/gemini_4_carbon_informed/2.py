from math import ceil,exp as mexp,frexp,isfinite as mfin,isnan as mnan,ldexp,log as mlog,log2,pi
import numpy as np
from numpy import (arange,array,asarray,clip,column_stack as cst,
 concatenate as cat,cos,cumsum,diag,diff,empty,exp,eye,flatnonzero as fnz,full,
 hstack,interp,isfinite,isnan,linspace,log,maximum as mx,median as med,
 minimum as mn,nan,nan_to_num as n2n,ones,quantile as qt,roll,sin,sort,sqrt,
 take_along_axis as taa,tile,unique,vstack,where,zeros)
from numpy.fft import irfft,rfft
from scipy.optimize import nnls

QS=linspace(0.1,0.9,9)
Q50=array([0.5])
ZN=array([-1.2816,-0.8416,-0.5244,-0.2533,0.0,0.2533,0.5244,0.8416,1.2816])
_FB=dict(S=(3600,86400,604800,0),T=(60,1440,10080,0),H=(0,24,168,8766),
 D=(0,0,7,365),B=(0,0,5,260),W=(0,0,0,52),M=(0,0,0,12),Q=(0,0,0,4))
def _cl(x,a=0.0,b=1.0): x=float(x);return a if mnan(x) else min(max(x,a),b)
def _slv(A,b):
 try: return np.linalg.solve(A,b)
 except Exception:
  try: return np.linalg.lstsq(A,b,rcond=None)[0]
  except Exception: return zeros((A.shape[1],)+b.shape[1:])
def _ct(v,L,tl=1): t=tile(v,L//v.size+1);return t[t.size-L:] if tl else t[:L]
def _nq(a,qs):
 if a.ndim==1: return _nq(a[:,None],qs)[:,0]
 if not a.size: return full((len(qs),a.shape[1]),nan)
 if not isnan(a).any(): return qt(a,qs,axis=0)
 s=sort(a,axis=0);c=(~isnan(s)).sum(0);m=mx(c-1,0)
 p=qs[:,None]*m;l=p.astype(int);f,j=p-l,arange(a.shape[1])
 return where(c>0,s[l,j]*(1-f)+s[mn(l+1,m),j]*f,nan)
def _wq(v,w,qs):
 if v.size<=1: return full(len(qs),float(v[0]) if v.size==1 else 0.0)
 i=v.argsort();vs,ws=v[i],mx(w[i],1e-15);s=float(ws.sum())
 return interp(qs,(cumsum(ws)-0.5*ws)/s,vs) if (mfin(s) and s>0) else qt(vs,qs)
def _lrp(x,xp,fp):
 if xp.size==1: return full((x.size,)+fp.shape[1:],fp[0],float)
 i=clip(np.searchsorted(xp,x)-1,0,xp.size-2);t=clip((x-xp[i])/mx(xp[i+1]-xp[i],1e-12),0,1)
 return fp[i]+(t[:,None] if fp.ndim>1 else t)*(fp[i+1]-fp[i])
def _csm(a,r=1):
 if a.shape[-1]>=4:
  for _ in range(min(r,6)): a=0.25*(roll(a,1,-1)+roll(a,-1,-1))+0.5*a
 return a
def _cma(x,p):
 n,h=x.size,p//2
 if p<=1 or n<2 or h>=n: return full(n,float(x.mean()) if n else 0.0)
 c=cumsum(cat(([0.0],2*x[0]-x[1:h+1][::-1],x,2*x[-1]-x[n-1-h:n-1][::-1])))
 m=(c[p:]-c[:-p])/p
 return m if p%2 else 0.5*(m[:-1]+m[1:])
def _pkp(n,d,w,p):
 return w if n>=6*w>=12 else (d if n>=4*d>=8 else (p if n>=4*p>=8 else 1))
def _periods(f,m,n):
 try: mi=max(1,round(float(m)))
 except Exception: mi=1
 s=str(f or "").strip().upper().split("-")[0]
 i=next((j for j,c in enumerate(s) if c not in "0123456789."),len(s))
 u="".join(filter(str.isalpha,s[i:]))
 try: mu=float(s[:i] or 1);mu=mu if mfin(mu) and mu>0 else 1.0
 except Exception: mu=1.0
 k="T" if u[:3]=="MIN" else (u[1:2] if u[:2] in ("BM","BQ") else u[:1])
 sp,dp,wp,yp=[round(x/mu) for x in ((0,0,5,260) if k=="D" and mi==5 else _FB.get(k,(0,0,0,0)))]
 if dp<2: dp,wp=0,(0 if sp else wp)
 if wp<2: wp=0
 if not dp and mi in (24,48,72,96,144,288,1440): dp,wp=mi,7*mi
 elif not dp and mi in (168,336,672,1008,2016): wp,dp=mi,mi//7
 elif not (wp or dp) and mi in (5,7): wp,yp=mi,(260 if mi==5 else 365)
 ps=sorted({p for p in (sp if dp>n//2 else 0,dp,wp,yp,mi) if 2<=p<=n//2})
 return ps,dp,wp,next((p for p in (dp,mi,*ps) if 2<=p<=n//2),next((p for p in (mi,dp,wp,yp) if p>=2),1))
def _rsig(a,no=0):
 ep=1e-12*float(a.max()) if a.size else 0.0;s=float(1.4826*med(a))
 if s>ep: return s
 nz=a[a>ep]
 if nz.size>=3: m=med(nz);return float(m+1.4826*med(abs(nz-m)))
 return float(a.mean() if nz.size and no>=20 else 0.0)
def _fna(z,m,p):
 if m.all(): return z.copy()
 n,b=z.size,(p if p>=2 else max(1,min(16,z.size//4)));pad=(-n)%b
 Z=cat((full(pad,nan),where(m,z,nan))).reshape(-1,b);k=Z.shape[0]
 cm=_nq(Z.T,Q50)[0];v=fnz(~isnan(cm))
 L=interp(arange(k),v,cm[v]) if v.size else zeros(k)
 S=n2n(_nq(Z-L[:,None],Q50)[0],nan=0.0) if p>=2 else 0.0
 fl=(L[:,None]+S-med(S)).ravel()[pad:] if p>=2 else interp(arange(n),arange(k)*b+0.5*(b-1)-pad,L)
 o=where(m,z,fl)
 return o if isfinite(o).all() else n2n(o,nan=float(med(z[m])))
def _clean(z,m,d,w,p):
 n,no=z.size,int(m.sum())
 pi=next((q for k in (3,2) for q in ((w,d,p) if k>2 else (d,p,w)) if n>=k*q>=2*k),1)
 zi,po=_fna(z,m,pi),_pkp(n,d,w,p)
 if po<2 and (p>=2 or n<32): return zi
 bk=po if po>=2 else 8;pad=(-n)%bk
 Z=(cat((zi[bk-pad:bk],zi)) if pad else zi).reshape(-1,bk)
 cm=med(Z,1);R1=Z-cm[:,None];pm=med(R1,0) if po>=2 else zeros(bk)
 rm=R1-pm;r1=rm.ravel()[pad:];ar=abs(r1[m]);ep=1e-12*float(ar.max())
 s0=float(1.4826*med(ar));gs=s0 if s0>ep else _rsig(ar,no)
 if gs<=0: return zi
 ml,mg=(4.0,max(1,min(3,po//12))) if po>=2 else (6.0,0)
 sp=1.4826*med(abs(rm),0) if po>=2 else full(bk,gs)
 if po>=12: sp=_csm(sp,max(1,po//24))
 th=ml*tile(mx(sp,(0.15 if s0>ep else 1.0)*gs),Z.shape[0])[pad:];io=(abs(r1)>th)&m
 if not (0<int(io.sum())<=0.1*no): return zi
 g,ut=0,[]
 for i in fnz(m)[::-1]:
  if io[i]: io[i],g=False,1;ut.append(int(i))
  elif 0<g<=mg: g+=1
  else: break
 bs0=(cm[:,None]+pm).ravel()[pad:];o=where(io,bs0+clip(r1,-th,th),zi)
 if len(ut)==1 and abs(r1[ut[0]])>10*th[ut[0]]: j=ut[0];o[j]=bs0[j]+_cl(r1[j],-10*th[j],10*th[j])
 return o
def _seasons(z,ps,H):
 n,r,o=z.size,z.copy(),{}
 for p in ps:
  K=min(n//p,48)
  if K<2: continue
  rt=r[max(0,n-K*p-p):];X=(rt-_cma(rt,p))[-K*p:].reshape(K,p);X-=X.mean(1)[:,None]
  if K>=4:
   mp=med(X,0);ax=abs(X-mp);ep=1e-12*float(ax.max());s0=float(1.4826*med(ax))
   gs=s0 if s0>ep else _rsig(ax.ravel())
   if gs>0: s=mx(1.4826*med(ax,0),(0.15 if s0>ep else 1.0)*gs);X=clip(X,mp-2.5*s,mp+2.5*s);X-=X.mean(1)[:,None]
  w=exp(-arange(K-1,-1,-1)/12);w/=w.sum();ne=1/(w*w).sum()
  dn,ta=max(1-1/max(ne,1.5),0.25),w@X;va=(w@((X-ta)**2)).mean()/dn
  l=min(p//3,max(2,round(p**0.5))) if p>=6 else 0
  F=rfft(ta);G=F.copy();G[0]=G[l+1:]=0;ts=irfft(G,p);td=ta-ts
  df=rfft(X,axis=1)[:,1:l+1]-F[1:l+1];vs=2/(p*p)*(w[:,None]*(df.real**2+df.imag**2)).sum()/dn
  es,ed=(ts*ts).mean(),(td*td).mean()
  ss,sd=_cl((es-2*vs/ne)/(es+1e-15)),_cl((ed-2*max(0.0,va-vs)/ne)/(ed+1e-15))
  if ss>0 or sd>0:
   tp=ss*ts+sd*td;tp-=tp.mean();sh=_ct(tp,n);r-=sh;o[p]=(sh,_ct(tp,H,0),float(ne))
 return r,o
def _vd(y,d):
 B=np.vander(linspace(-1,1,y.size),d+1)
 return y-B@_slv(B.T@B+1e-9*y.size*eye(d+1),B.T@y)
def _rh(t,y,w,w0,w1,ni=1):
 m,k=t.size,w.size;rg,bs,dw,sp,bw=1e-7*m*eye(2*k),0.0,1.5*pi/m,0.7*pi/m,w
 J=empty((m,3*k));P,C,S,D=J[:,:2*k],J[:,:k],J[:,k:2*k],J[:,2*k:]
 for it in range(ni+1):
  a=t[:,None]*w;cos(a,out=C);sin(a,out=S)
  ab=_slv(P.T@P+rg,P.T@y);rs=y-P@ab;ss=float(rs@rs)
  if not it or ss<bs: bw,ba,br,bs=w,ab,rs,ss
  else: break
  if it==ni: break
  D[:]=t[:,None]*(-ba[:k]*S+ba[k:]*C);JJ=J.T@J
  w=sort(clip(bw+clip(_slv(JJ+diag(1e-6*diag(JJ)+1e-8*m),J.T@br)[2*k:],-dw,dw),w0,w1))
  for j in range(1,k): w[j]=min(w1,max(w[j],w[j-1]+sp))
  if abs(w-bw).max()<0.025*pi/m: break
 return bw,ba,br
def _harm(r,H):
 n=r.size;z0=lambda:(r.copy(),zeros(n),zeros(H))
 if n<45: return z0()
 L=min(n,1024);s,l=r[n-L:],2*L//3;yt,yv=_vd(s[:l],3),_vd(s[l:],1)
 st,sv,w0,w1=float(yt@yt),float(yv@yv),5*pi/l,0.98*pi
 if st<=1e-18 or sv<=1e-18 or w0>=w1: return z0()
 mb=ceil(w0*1024/pi);F0=abs(rfft(yt,2048));F0[:mb]=F0[-2:]=0
 if 2*F0.max()**2/(l*st)<0.035: return z0()
 tt,tv,fw=arange(l)-0.5*l,arange(l,L)-0.5*l,pi*arange(1025)/1024
 wc,rt,br,bg,bk,bw=empty(0),yt,0.0,0.0,0,None
 for k in range(1,10):
  F=F0 if k==1 else abs(rfft(rt,2048))
  if k>1: F[:mb]=F[-2:]=0;F[(abs(fw[:,None]-wc)<2.4*pi/l).any(1)]=0
  p=int(F.argmax())
  if F[p]<=0 or (k>=3 and br<0.02 and 2*F[p]**2/(l*st)<0.035): break
  dp=0.5*(F[p+1]-F[p-1])/max(2*F[p]-F[p-1]-F[p+1],1e-12) if (0<p<1024 and F[p-1]>0 and F[p+1]>0) else 0.0
  wn=_cl(pi*(p+_cl(dp,-0.5,0.5))/1024,w0,w1)
  wc,ab,rt=_rh(tt,yt,np.append(wc,wn),w0,w1,2 if (wc.size and abs(wc-wn).min()<6*pi/l) else 1)
  av=tv[:,None]*wc;hv=cos(av)@ab[:k]+sin(av)@ab[k:]
  r2=1-((yv-_vd(hv,1))**2).sum()/sv
  if r2>br: br,bw=r2,wc.copy()
  if r2>bg+0.005: bg,bk=r2,k
  if (k==3 and br<0.04) or (k==5 and br<0.08) or (k>=3 and k-bk>=2): break
 if br<0.15 or bw is None: return z0()
 wf,af,_=_rh(arange(L)-0.5*L,_vd(s,3),bw,5*pi/L,w1,1 if bw.size<=2 else 2)
 M,kf=n+H,wf.size;Eq=exp(1j*((64*arange((M+63)//64)-(n-0.5*L))[:,None]*wf))
 ha=((Eq*(af[:kf]-1j*af[kf:]))@exp(1j*(arange(64)[:,None]*wf)).T).real.ravel()[:M]
 hh=ha[:n].copy()
 if n>2*L: c=n-2*L;hh[:c]*=exp((arange(c)-c)/L)
 return r-hh,hh,ha[n:].copy()
def _lvl10(u,cs,W,Dc,bc,H):
 n=u.size;ls=1<<arange(int(log2(max(1,n//5)))+1)
 if n<200 or W.size<2 or ls.size<3: return None,None
 L=ls*1.0;ve=array([0.5*pi*(abs(cs[2*l:n+1]-2*cs[l:n-l+1]+cs[:n-2*l+1]).mean()/l)**2 for l in map(int,ls)])
 if ve.max()<=1e-18: return None,None
 t0=2*3**arange(7);rh=exp(-1/t0[t0<=1.5*n]);om,L1=1-rh,L[:,None]
 _s=lambda x,r,o:x+2*r*(x*o-1+r**x)/(o*o)
 A=cst((2/L,mx(0.0,(4*_s(L1,rh,om)-_s(2*L1,rh,om))/(L1*L1)),(2*L*L+1)/(3*L)))
 sc=1/mx(ve,1e-3*med(ve)+1e-15)
 try: c,_=nnls(A*sc[:,None],ve*sc)
 except Exception: return None,None
 if c.sum()<=1e-18: return None,None
 w,e,r,f=c[0],c[1:-1],c[-1],W*1.0;a,b,h=mn(f[:,None],f),mx(f[:,None],f),arange(1.0,H+1)
 ra,oa,rh0=rh[:,None,None],om[:,None,None],rh[:,None]**h
 GM=w*(1-1/b)+0.5*r*((a*a-1)/(3*b)+0.5*(b-a))+(e[:,None,None]*(1-(_s(a,ra,oa)+ra*(1-ra**a)*(1-ra**(b-a))/(oa*oa))/(a*b))).sum(0)
 Gw=w+0.5*r*(h+0.5*(f[:,None]-1))+(e[:,None,None]*(1-((1-rh[:,None]**f)/(f*om[:,None]))[:,:,None]*rh0[:,None,:])).sum(0)
 Sg=-(GM[:-1,:-1]-GM[:-1,1:]-GM[1:,:-1]+GM[1:,1:]);md=f.size-1
 bt=clip(_slv(Sg+(1e-7*max(Sg.trace(),1e-12)/md)*eye(md),Gw[1:]-Gw[:-1]+(GM[:-1,-1]-GM[1:,-1])[:,None]),0,1)
 return bt,(bc+Dc@bt,w+0.5*r*h+e@(1-rh0))
def _shp7(z,s,d,w,H,wne=0.0):
 n=z.size
 if d<2 or w!=7*d or n<14*d: return None,0.0
 nd=min(n//d,56);Sd=z[n-nd*d:].reshape(nd,d);Sd-=Sd.mean(1)[:,None]
 def _ev(l,h,st=1,fl=1):
  Sh=Sd[:l,::st].T;cs=zeros((29,Sh.shape[0]))
  for k in range(1,29):
   cs[k]=abs(Sh[:,k:]-Sh[:,:-k]).mean(1) if l-k>=2 else cs[(k-1)%7+1]*(1+0.015*(k-(k-1)%7-1))
  c0=_csm(cs[1:29],max(1,d//(24*st)));mh=c0.mean(0,keepdims=True);c0=0.85*c0+0.15*mh
  ic=vstack((zeros(Sh.shape[0]),1/mx(c0,max(1e-8,0.05*mh.mean()))**4))
  nf=(h+d-1)//d;nc=min(nf,14);bm,qv=arange(1,15),arange(nc)[:,None];m1=15+(-qv-1)%7;m2=m1+7
  M=hstack((qv*0+bm,where(m1<=l,m1,1),where(m2<=l,m2,1)))
  D=hstack((qv+bm,where(m1<=l,21,0),where(m2<=l,28,0)))
  vl,wt=Sh[:,l-M],ic.T[:,D];od=vl.argsort(2);vs,ws=taa(vl,od,2),taa(wt,od,2)
  ws/=mx(ws.sum(2,keepdims=True),1e-15);hi=cumsum(ws,2);tw=mx(0.0,mn(hi,0.75)-mx(hi-ws,0.25))
  sp=((tw*vs).sum(2)/mx(tw.sum(2),1e-15)).T;sp-=sp.mean(1)[:,None]
  if nf>nc: q=arange(nf);sp=sp[where(q<14,q,7+(q-7)%7)]
  return sp.ravel()[:h] if fl else sp
 sf=_ev(nd,H)
 if nd<21: return sf,0.5
 st=max(1,d//48);S1=s[n-nd*d:].reshape(nd,d);S1=(S1-S1.mean(1)[:,None])[:,::st];e7=e1=0.0
 cf=1+(0.5/max(wne,1.5) if wne>0 else 1/nd)
 for k in range(min(2,(nd-14)//7)):
  ds=nd-(k+1)*7;tw=Sd[ds:ds+7,::st];tw=tw-tw.mean(1)[:,None]
  e7+=abs(tw-_ev(ds,7*d,st,0)).mean();e1+=abs(tw-S1[ds:ds+7]).mean()*cf
 return sf,_cl(0.5+1.4*(e1-e7)/(0.5*(e1+e7)+1e-12),0.0,0.8)
def _emp_q(a,p):
 M=a.reshape(a.size//p,p);Q=_nq(vstack((roll(M,1,1),M,roll(M,-1,1))) if p>=16 else M,QS)
 return where(isnan(Q),n2n(_nq(M.reshape(-1,1),QS),nan=0.0),Q) if isnan(Q).any() else Q
def _ets11(y,m,p0,H):
 n=y.size
 if n>=250 or int(m.sum())<4: return None,0.0
 w11,p,mu=(0.4 if n<=150 else 0.4*(250-n)/100),(p0 if 2<=p0<=n//2 else 1),False
 if p>=2:
  K=n//p;Y=y[n-K*p:].reshape(K,p);cm=med(Y,1)
  mu=bool(y.min()>0.05*max(med(abs(y)),1e-12) and cm.min()>1e-9)
  R=Y/cm[:,None] if mu else Y-cm[:,None];sr=med(R,0)
  sr=sr/max(sr.mean(),1e-9) if mu else sr-sr.mean()
  se=((sr-mu)**2).mean();sh=_cl((se-1.5*((1.4826*med(abs(R-sr),0))**2).mean()/K)/(se+1e-15))
  s1=mx(1+sh*(sr-1),0.15) if mu else sh*sr;d=y/_ct(s1,n) if mu else y-_ct(s1,n)
 else: d=y
 pv=array([0.8,0.9,0.95,0.98,1.0])
 ag,rg,pg=np.meshgrid([0.1,0.25,0.45,0.7,0.9],[0.02,0.1,0.25,0.5],pv,indexing="ij")
 al,be,ph=ag.ravel(),(ag*rg).ravel(),pg.ravel();ki=min(n,max(3,p if p>=2 else 5))
 s0=float(med(diff(d[:ki]))) if ki>=2 else 0.0;l0=float(med(d[:ki]-s0*arange(ki)))
 lc,bc=full(100,l0),full(100,0.5*s0)
 Lh,Bh=empty((n,100)),empty((n,100));Lh[0],Bh[0]=lc,bc
 for t in range(1,n):
  lp=lc+ph*bc;e=d[t]-lp;lc,bc=lp+al*e,ph*bc+be*e;Lh[t],Bh[t]=lc,bc
 hv,bn,ea,ca=min(H,max(1,2*n//3)),min(n//4,max(1,p)),zeros(100),0
 _ds=lambda q,h,hl:where(q<0.9999,q*(1-q**h)/mx(1-q,1e-9),hl)
 for hi in unique(linspace(1,hv,min(hv,14)).round().astype(int)):
  if n-hi>bn:
   ts=fnz(m[bn+hi:n])+bn
   if ts.size: ea+=abs(d[ts+hi,None]-(Lh[ts]+Bh[ts]*_ds(ph,hi,float(hi)))).sum(0);ca+=ts.size
 wt=(max(ea.min(),1e-12*ca)/mx(ea,1e-12*max(ca,1)))**6 if ca else ones(100);wt/=wt.sum()
 hf=arange(1.0,H+1)[None,:];hfl=where(hf<=2*n,hf,2*n*(1+np.log1p((hf-2*n)/(2*n))))
 df=float(wt@Lh[-1])+((wt*Bh[-1]).reshape(20,5).sum(0)@_ds(pv[:,None],hf,hfl))
 s=_ct(s1,H,0) if p>=2 else 0.0
 return (df*s if mu else df+s),w11
def predict(y,H,m,freq):
 H0=int(H);ya=asarray(y,float).ravel()[-8192:]
 if H0<=0 or not ya.size: return zeros((9,max(H0,0)))
 fn=fnz(isfinite(ya))
 if not fn.size: return zeros((9,H0))
 i0,i1=int(fn[0]),int(fn[-1]);kt=ya.size-1-i1;ya=ya[i0:i1+1];H=H0+kt;n=ya.size;mk=isfinite(ya)
 yv=ya[mk]
 if (yv==yv[0]).all(): return full((9,H0),float(yv[0]) if mfin(yv[0]) else 0.0)
 nz=abs(yv[yv!=0])
 if not nz.size: return zeros((9,H0))
 ay=med(abs(yv)) or med(nz);ym=yv.min();ng,hz=ym>=0,ym==0
 e2=max(-1020,min(1020,frexp(ay)[1]));ea=e2//2;eb=e2-ea
 ia,ib,fa,fb=ldexp(1,-ea),ldexp(1,-eb),ldexp(1,ea),ldexp(1,eb)
 yo=clip((yv*ia)*ib,-1e12,1e12);q=qt(yo,(0.05,0.1,0.5,0.9,0.95))
 ls,sp,ua,sa=0.0,1.0,False,1.0
 if ng and yv.size>=50 and q[4]>2.5*q[0] and q[4]>0:
  p0=med(yo[yo>0]) if hz else q[2]
  if p0>1e-15: sa,ua=float(p0),True
 if not ua:
  rw=(q[3]-q[1]) or (yo.max()-yo.min())
  if 0<rw<1e-3*abs(q[2]):
   ls,sp=float(q[2]),ldexp(1,max(-45,min(45,frexp(rw)[1])))
   yo=clip((yo-ls)/sp,-1e12,1e12)
 yw=full(n,nan);yw[mk]=yo;ps,dp,wp,pp=_periods(freq,m,n)
 zr=np.arcsinh(yw/sa) if ua else yw;zc=_clean(zr,mk,dp,wp,pp)
 r1,pd0=_seasons(zc,ps,H);u,hh,hf=_harm(r1,H)
 _ps=lambda f:[sum((v[i] for p,v in pd0.items() if f(p)),zeros(L)) for i,L in ((0,n),(1,H))]
 sh,sf=_ps(lambda p:1);ne=min((v[2] for v in pd0.values()),default=max(4.0,n/16))
 B=dp if 2<=dp<=n//2 else (pp if 2<=pp<=n//2 else max(4,min(64,n//16)))
 _md=lambda k:abs(u[k:]-u[:-k]).mean();ld=max(1,min(H0,n//4))
 if 2<=B<=n//6 and ld>=B//2:
  lq=max(B,round(ld/B)*B)
  if n>2*lq+3: ld=lq
 ml=_md(ld) if n>2*ld+3 else 0.0
 dr=_cl(((_md(2*ld)/(ml+1e-15) if ml>1e-15 else 1)-1.08)/0.3) if n>2*ld+3 else 0.5
 if n<110: dr+=(1-dr)*0.65*_cl((110-n)/90)
 ln=min(15,max(2,n//6));m1=_md(1) if n>ln+2 else 0.0
 nf1=_cl(1-((_md(ln)/(m1+1e-15) if m1>1e-15 else 2)-1)/0.6,0.0,0.9) if n>ln+2 else 0.0
 if 2<=B<=n//2:
  ms=n//B;sm=med(u[n-ms*B:].reshape(ms,B),1);gm,wd=med(sm),1+3*dr
  gs=max(float(1.4826*med(abs(sm-gm))),0.5*float(abs(sm-gm).mean()))
  bs=interp(arange(n),n-ms*B+arange(ms)*B+0.5*(B-1),clip(sm,gm-1.5*wd*gs,gm+1.5*wd*gs))
  p1=max(float(1.4826*med(abs(u-bs))),0.5*float(abs(u-bs).mean()));ul=bs+clip(u-bs,-wd*p1,wd*p1)
 else: ul=u
 cr,cb=cat(([0.0],cumsum(u))),cat(([0.0],cumsum(ul)))
 ws=[3**k for k in range(10) if 3**k<0.75*n]+[n]
 if len(ws)<2: ws=[1,max(2,n)]
 wn=array(ws);mw,wc=wn.size-1,wn[:-1]*1.0
 def _rm(c,w): w=min(w,n);return c[1:]-c[:-1] if w<=1 else cat((c[1:w]/arange(1.0,w),(c[w:]-c[:-w])/w))
 Ma=cst([_rm(cr if w<=B else cb,int(w)) for w in wn]);Da,ba=Ma[:,:-1]-Ma[:,1:],Ma[:,-1]
 sl=([dp] if 2<=dp<=n//2 else [])+([wp] if wp>max(dp,1) and n>=2*wp else [])
 if not sl and 2<=pp<=n//2: sl=[pp]
 ns=len(sl);nf=mw+ns
 def _rx(ti,hi):
  if not sl: return Da[ti],ba[ti]
  cl=[Da[ti]]
  for p0 in sl:
   ix=ti-((p0-hi%p0)%p0);a,wl=mx(ix,0),(dp if dp>=2 and p0>=dp else p0)
   el=mn(ti+1,a+wl//2+1);b=mx(0,el-wl)
   cl.append(where(ix>=0,u[a]-(cr[el]-cr[b])/mx(el-b,1),0.0)[:,None])
  return hstack(cl),ba[ti]
 w1=(1-nf1)*wc;d0=(w1/(w1+nf1+1e-12))*(n/(n+2*wc))**(1-dr)
 def _pb(hv):
  ha=asarray(hv,float);bd=(dr+(1-dr)*exp(-ha[...,None]/(2.5*wc)))*d0
  return bd if not ns else cat((bd,zeros(ha.shape+(ns,))),-1)
 Xf,bf=_rx(full(H,n-1),arange(1,H+1));hv=arange(1.0,H+1)
 b10,r10=_lvl10(u,cr,wn,Da[-1],ba[-1],H);rp=_cl((n-200)/200) if b10 is not None else 0.0
 a10=rp*(hv/(hv+0.25*n)) if rp>0 else zeros(H);pv=_pkp(n,dp,wp,pp)
 if pv>=2:
  nv=n//pv;Uv=u[n-nv*pv:].reshape(nv,pv);Uc=Uv-med(Uv,1)[:,None]
  dv=_csm(abs(Uc-med(Uc,0)).mean(0),1);mv=dv.mean()
  ph=((nv*(dv/mv)+4)/(nv+4)) if mv>1e-12 else ones(pv);ud=u/_ct(ph,n)
 else: ph,ud=ones(1),u
 du=cat(([0.0],abs(ud[1:]-ud[:-1]))) if n>1 else zeros(1);cd=cat(([0.0],cumsum(du)))
 gd,Wv,zt=(du[1:].mean() if n>1 else 0.0),min(max(2*B,24),max(24,n//4)),med(abs(zc))
 if not ua and ls==0 and ng and zt>1e-9 and gd>1e-12 and n>=40:
  c0=clip(zc/zt,0.2,4)-1;gm=_cl((c0*(du/gd-1)).mean()/((c0*c0).mean()+0.25),0.0,0.35)
 else: gm=0.0
 def _vs(to,ip,hs,zp):
  to=asarray(to,int);sc=ph[asarray(ip,int)%pv].copy() if pv>=2 else ones(to.shape)
  if gd>1e-12 and n>=32:
   we=mn(Wv,mx(to,1));rr=clip(0.35+0.65*(((cd[to+1]-cd[to+1-we])/we)/gd),0.5,2)
   sc=sc*(1+(rr-1)*exp(-asarray(hs,float)/(3*Wv)))
  return sc*clip(1+gm*(mx(zp,0)/(zt+1e-12)-1),0.65,1.6) if gm>0 else sc
 eg,c=[1],1
 while c<H:
  x=min(H,max(c+1,round(c*2.4+1)));x=H if H-x<max(2,int(0.35*(x-c))) else x;eg.append(x+1);c=x+1
 if eg[-1]<=H: eg.append(H+1)
 d1=diff(ud) if n>1 else ud;sb=(1.4826*med(abs(d1-med(d1))) or 0.8*abs(d1).mean()) if n>1 else 0.0
 if sb<=1e-12: sb=max(1.4826*med(abs(ud-med(ud))),1e-9)
 su=_rsig(abs(u-med(u)),n);vu=min(float(np.var(u)),(2.5*su)**2) if su>0 else float(np.var(u));vu+=1e-12
 do=arange(n)-mx.accumulate(where(mk,arange(n),0))
 mr,of,tb=min(max(3,pp if pp<=n//4 else 3),max(1,n//3)),max(mk.mean(),0.1),max(60.0,0.35*n)
 lb,hb=zeros(nf),full(nf,1.25)
 if ns: lb[mw:],hb[mw:]=-0.3,1.0
 _gr=lambda g:1+log(mx(g,1)) if ua else g;_zf=lambda h:sb*_gr(sqrt(1+0.5*dr*(h-1)))
 bl,bd,bq,br=[],[],[],[]
 for bi in range(len(eg)-1):
  h0,h1=eg[bi],eg[bi+1]-1
  if h0>h1 or n-1-h0<mr+1: continue
  hm,h2=(h0*h1)**0.5,min(h1,n-1-mr);hg=unique(linspace(h0,h2,min(h2-h0+1,7)).round().astype(int))
  nw=max(42,min(280,ceil(260/(hg.size*of))));tl,hl=[],[]
  for hi in map(int,hg):
   tm=n-1-hi;av=tm-mr+1
   if av>0:
    wl=min(av,max(nw,160),1400);st=max(1,wl//nw);r0=max(mr,tm-24)
    ts=arange(tm,tm-wl,-1) if st==1 else cat((arange(tm,r0-1,-1),arange(r0-st,tm-wl,-st)))
    tl.append(ts);hl.append(full(ts.size,hi,int))
  if not tl: continue
  ta,ha=cat(tl),cat(hl);tr=ta+ha;vm=mk[tr]&(do[ta]<=2)
  if int(vm.sum())<8: vm=mk[tr]
  ta,ha,tr=ta[vm],ha[vm],tr[vm]
  if not tr.size: continue
  if tr.size>280: od=tr.argsort()[-280:];ta,ha,tr=ta[od],ha[od],tr[od]
  nb=tr.size;Xb,bb=_rx(ta,ha);b0=_pb(hm);wr=exp(-(n-1-tr)/tb);wr/=wr.sum()
  ni=max(0.5,max(int(ta.max()-ta.min())+1,1)*of/max(1.0,hm))
  if nb>=12:
   r0,pm=(u[tr]-bb)-Xb@b0,ones(nf)
   if ns: pm[mw:]=1.5
   db,rc=zeros(nf),r0
   for _ in 0,1:
    dl=max(0.7413*med(abs(rc-med(rc))),1e-6*vu**0.5+1e-12)
    wt=wr/mx(abs(rc),dl);wt/=wt.sum();XW=Xb.T@(Xb*wt[:,None])
    db=_slv(XW+diag((12/ni)*pm*(diag(XW)+0.05*vu)),Xb.T@(wt*r0));rc=r0-Xb@db
   bt=clip(b0+db,lb,hb)
  else: bt=b0.copy()
  u0,s0=bb+Xb[:,:mw]@bt[:mw],(Xb[:,mw:]@bt[mw:] if ns else 0.0);ab=rp*(ha/(ha+0.25*n))
  ut=((1-ab)*u0+ab*(bb+(Xb[:,:mw]*b10[:,mn(ha-1,H-1)].T).sum(1))+s0) if rp>0 else u0+s0
  zb=sh[tr]+hh[tr]+ut;sc=_vs(ta,tr-n,ha,zb);qe=_wq((zr[tr]-zb)/mx(sc,1e-12),wr,QS)
  dq=(qe-qe[4])*max(1.02,min(1.35,((1+1.2/max(ne,2))*(1+1/max(ni,1.5)))**0.5))
  if nb<25: dq=(nb/25)*dq+(1-nb/25)*ZN*_zf(hm)
  bl.append(mlog(hm));bd.append(bt-b0);bq.append(dq);br.append((hm,tr,zb,sc,dq))
 lf,bp=log(hv),_pb(hv)
 if bl:
  la=array(bl);df=_lrp(lf,la,array(bd));DQ=_lrp(lf,la,array(bq)).T;hl=mexp(la[-1]);ov=hv>hl
  if ov.any():
   df[ov]*=exp(-(hv[ov]-hl)/max(hl,10))[:,None];il=min(H-1,max(0,round(hl)-1));e0=(hv[ov]-hl)/max(hl,4)
   DQ[:,ov]*=_gr(clip(sqrt(mx(r10[1][ov],1e-15)/max(r10[1][il],1e-15)),1,sqrt(1+e0)) if r10 is not None else sqrt(1+dr*e0))
  bf1=clip(bp+df,lb,hb)
 else: bf1,DQ=bp,ZN[:,None]*_zf(hv)
 DQ[4]=0.0;u3=bf+(Xf[:,:mw]*bf1[:,:mw]).sum(1);s3=(Xf[:,mw:]*bf1[:,mw:]).sum(1) if ns else zeros(H)
 uf=((1-a10)*u3+a10*r10[0]) if rp>0 else u3
 dh,ds1=_ps(lambda p:wp>0 and p<=wp);s7,w7=_shp7(zc,dh,dp,wp,H,pd0[wp][2] if wp in pd0 else 0.0)
 cf,uf=(sf+w7*(s7-ds1),uf+(1-0.5*w7)*s3) if w7>0 else (sf,uf+s3)
 zm=cf+hf+uf;Qf=mx.accumulate(zm+_vs(full(H,n-1),arange(H),hv,zm)*DQ,axis=0)
 pe=dp if n>=5*dp>=10 else (pp if n>=5*pp>=10 else 0)
 if pe and br:
  le,fe=_ps(lambda p:p>pe);ll,fl=hh+le,hf+fe;zo=where(mk,zr-ll,nan);kv=n//pe;kx=min(kv,56)
  tv=n-(kx-kx//2)*pe;Qv=_emp_q(zo[n-kx*pe:tv],pe)
  def _p8(yt,Qp): d=yt[None,:]-Qp;return mx(QS[:,None]*d,(QS[:,None]-1)*d).mean()
  wl,wv=[],[]
  for hm,tr,zb,sc,dq in br:
   i2=tr>=tv
   if int(i2.sum())<6: continue
   t2=tr[i2];lm,l2=_p8(zr[t2],zb[i2]+sc[i2]*dq[:,None]),_p8(zr[t2],Qv[:,(t2-n)%pe]+ll[t2])
   rl=(lm-l2)/(0.5*(lm+l2)+1e-12)
   wl.append(mlog(hm));wv.append((0.4+0.4*min(rl/0.25,1)) if rl>=0 else (0.4*max(1+rl/0.2,0)))
  if wl:
   l8=array(wl);wh=_lrp(lf,l8,array(wv));wh[lf>l8[-1]]*=1-0.5*dr
   if (wh>0).any(): Qf=(1-wh)*Qf+wh*(tile(_emp_q(zo[n-min(kv,28)*pe:],pe),(1,H//pe+1))[:,:H]+fl)
 out=np.sinh(clip(Qf,-20,min(20.0,zr[mk].max()+2.2)))*sa if ua else Qf
 if n<250:
  ye,w11=_ets11(np.sinh(clip(zc,-20,20))*sa if ua else zc,mk,pp,H)
  if w11>0: out=out+w11*(ye-out[4:5])
 if ls!=0: out=out*sp+ls
 if ua or (ng and hz): out=mx(out,0.0)
 out=(out*fa)*fb;fv=float((q[2]*fa)*fb)
 if not mfin(fv): fv=0.0
 out=n2n(out,nan=fv,posinf=max(1e300,fv),neginf=min(-1e300,fv))
 return mx.accumulate(out[:,kt:],axis=0).astype(np.float64,copy=False)
