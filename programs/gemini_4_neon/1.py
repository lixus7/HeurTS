from math import copysign,pi,sqrt
import numpy as np
from scipy.signal import lfilter,lfiltic
_a,_b,_c,_e,_f,_g,_i,_k,_l,_m,_n,_o,_w,_y,_z=(
 np.arange,np.abs,np.clip,np.empty,np.full,np.maximum,np.interp,
 np.isfinite,np.minimum,np.median,np.flatnonzero,np.ones,np.where,np.array,np.zeros)
_QS=np.linspace(.1,.9,9)
_PQ=_y([-1.608,-.986,-.584,-.27,0.,.27,.584,.986,1.608])
_SES=(.05,.15,.35,.65,.9)
_HOLT=((.15,.03,.92),(.3,.06,.9),(.5,.1,.85),(.2,.04,.96),(.15,.02,.985),(.1,.02,.85))
_FU=(("MIN",(60,1440,10080)),("SEC",(60,3600,86400)),("T",(60,1440,10080)),("S",(60,3600,86400)),("H",(24,168)),("D",(7,365)),("B",(5,260)),("W",(52,)),("M",(12,)),("Q",(4,)))
def _dv(a,b,f=0.):return np.divide(a,b,out=_f(len(b),float(f)),where=b>0)
def _mad(x,fl=0.):return max(1.4826*_m(_b(x)),fl) if len(x) else max(1.,fl)
def _fper(q):
 if q is None:return []
 s=str(q).strip().upper().split("-")[0];i=0
 while i<len(s) and s[i].isdigit():i+=1
 k=max(1,int(s[:i])) if i else 1;u=s[i:]
 bs=next((v for pr,v in _FU if u.startswith(pr)),())
 return list(dict.fromkeys(int(round(b/k)) for b in bs if 2<=round(b/k)<=2016 and abs(b/k-round(b/k))<.05))
def _wq(v,w,q):
 n=len(v)
 if n<2:return _f(len(q),v[0] if n else 0.)
 o=np.argsort(v);ws=_g(w[o],0.);s=ws.sum()
 if s<=0:ws,s=_o(n),float(n)
 return _i(q,(ws.cumsum()-.5*ws)/s,v[o])
def _wbq(v,q):
 n=len(v)
 if n<2:return _f(len(q),v[0]) if n else _PQ.copy()
 vs=np.sort(v);p=_c(q*(n+1.)-1.,0.,n-1.);lo=p.astype(int);f=p-lo
 return vs[lo]*(1.-f)+vs[_l(lo+1,n-1)]*f
def _cma(x,p):
 n=len(x)
 if p<=1 or n<p:return _f(n,x.mean())
 h=p//2;xp=_e(n+2*h);xp[:h],xp[h:h+n],xp[h+n:]=x[:p].mean(),x,x[-p:].mean()
 cs=np.r_[0.,xp.cumsum()];ma=(cs[p:]-cs[:-p])/p
 return .5*(ma[:-1]+ma[1:]) if p%2==0 else ma
def _fold(x,o,p):
 n=len(x);c=(n+p-1)//p;U=_z(c*p);V=_z(c*p,bool);U[:n],V[:n]=_w(o,x,0.),o
 return U.reshape(c,p),V.reshape(c,p)
def _imp(y,o,m):
 if o.all():return y.copy()
 n=len(y);ix=_a(float(n));yo=_i(ix,ix[o],y[o])
 if m>1 and n>m:
  ti=_n((~o)&~(np.r_[False,o[:-1]]&np.r_[o[1:],False]))
  if len(ti):
   ib,jf=_g(ti-m,0),_l(ti+m,n-1);hb,hf=(ti>=m)&o[ib],(ti+m<n)&o[jf]
   vb,vf=_w(hb,y[ib],0.),_w(hf,y[jf],0.)
   yo[ti]=_w(hb&hf,.5*(vb+vf),_w(hb,vb,_w(hf,vf,yo[ti])))
 return yo
def _desp(z,m,zf):
 n=len(z)
 if n<5 or (zf>=.35 and _b(z).max()<=25.):return z.copy()
 zp=np.r_[z[0],z[0],z,z[-1],z[-1]]
 a,b,c,d,e=zp[:n],zp[1:n+1],zp[2:n+2],zp[3:n+3],zp[4:n+4]
 r1,r2=_g(_l(a,b),_l(c,d)),_l(_g(a,b),_g(c,d));ref=_c(e,_l(r1,r2),_g(r1,r2))
 pm=_m(z[-5:-1])
 if abs(z[-1]-z[-2])>.5*abs(z[-1]-pm):ref[-1]=pm
 df=z-ref;dv=_b(df);ds=_mad(dv,1.)
 if m>1 and n>m:
  ds_=_f(n,np.inf);dm=_b(z[m:]-z[:-m]);ds_[m:]=dm;ds_[:-m]=_l(ds_[:-m],dm);de=_l(dv,ds_)
 else:de=dv
 th=6.*ds;bad=de>th
 if not bad.any():return z.copy()
 zc=z.copy();zc[bad]=ref[bad]+np.sign(df[bad])*(th+2.*ds*np.tanh((dv[bad]-th)/(2.*ds)))
 return zc
def _irls(X,y,wb,lam):
 m,d=X.shape
 if not m or not d:return _z(d)
 eye,wt=lam*np.eye(d),wb
 for it in (0,1):
  Xw=X.T*wt
  try:cf=np.linalg.solve(Xw@X+eye,Xw@y)
  except np.linalg.LinAlgError:return _z(d)
  if not np.all(_k(cf)):return _z(d)
  if not it:r=_b(y-X@cf);wt=wb*_l(1.,1.5*_mad(r,1e-4)/_g(r,1e-12))
 return cf
def _detr(x,p):
 n=len(x)
 if n>=2*p:return x-_cma(x,p)
 Xl=np.c_[_o(n),(_a(float(n))-.5*(n-1))/max(n,1)]
 return x-Xl@_irls(Xl,x,_o(n),1e-4)
def _dseas(u,o,p,rho):
 n=len(u);cap=max(768,min(4096,16*p)) if p<=1024 else 4*p
 if n>cap:st=n-cap;u,o,sh=u[st:],o[st:],st%p
 else:sh=0
 U,V=_fold(u,o,p);C=U.shape[0]
 W=_w(V,(.9 if C<=3 else .86)**_a(C-1,-1,-1)[:,None],0.)
 ws=W.sum(0);pr=_dv((W*U).sum(0),ws)
 if C>=3:
  ad=_b(U-pr[None]);wt=W*_l(1.,1.8*_mad(ad[V],.15)/_g(ad,1e-12));pr=_dv((wt*U).sum(0),wt.sum(0))
 if C<=3 and p>=96:pr=.25*np.roll(pr,1)+.5*pr+.25*np.roll(pr,-1)
 ke=_dv(ws*ws,(W*W).sum(0));rc=min(max(rho,.05),.995)
 pr=pr*(ke*rc/(ke*rc+1.-rc));pr-=pr.mean()
 return np.roll(pr,sh) if sh else pr
def _fb(tf,pe,K):
 a=(2.*pi/pe)*tf;s1,c1=np.sin(a),np.cos(a);X=_e((len(tf),2*K));sk,ck=s1,c1
 for k in range(K):
  X[:,2*k],X[:,2*k+1]=sk,ck
  if k+1<K:sk,ck=sk*c1+ck*s1,ck*c1-sk*s1
 return X
def _fseas(u,o,p,pe,rho):
 n=len(u);K=min(5,max(2,int(1.5*n/p)),max(2,n//16));t=_a(float(n));X=_fb(t,pe,K)
 wr=_w(o,.88**((n-1.-t)/p),0.);sw=wr.sum()
 if sw<=0:return _z(2*K),K,X
 rc=min(max(rho,.05),.995)
 return _irls(X,u,wr,.15*sw*(1.-rc)/rc),K,X
def _lcor(u,o,p):
 n=len(u)
 if n<=p+2:return 0.,0
 h=p//2;ui,oi=(u[h:n-h],o[h:n-h]) if n>=3*p and n-2*h>p+2 else (u,o)
 s=_mad(ui,1e-6);uc=_c(ui,-4.*s,4.*s);a,b=uc[p:],uc[:-p];mp=oi[p:]&oi[:-p]
 if mp.sum()>=max(6,len(a)//2):a,b=a[mp],b[mp]
 np_=len(a)
 if np_<4:return 0.,np_
 a,b=a-a.mean(),b-b.mean();da,db=np.dot(a,a),np.dot(b,b)
 return (np.dot(a,b)/sqrt(da*db),np_) if da>1e-12 and db>1e-12 else (0.,np_)
def _dper(zc,o,m,fp):
 n=len(zc);act,wk,ti=[],zc.copy(),_a(n)
 for p in sorted(set(([m] if m>1 else [])+list(fp))):
  if (p==m and n<max(p+4,int(1.35*p))) or (p!=m and n<2*p):continue
  u=_detr(wk,p);rho,np_=_lcor(u,o,p);sq=sqrt(max(np_,1))
  th=(max(.4,2.2/sq) if n<2*p else max(.1,1.8/sq)) if p==m else max(.16,2.5/sq)
  if rho>th:
   isf=p in (52,260,365) and n<5*p
   pe=365.25 if p==365 else (52.1775 if p==52 else float(p))
   if isf:cf,_,X=_fseas(u,o,p,pe,rho);sp=X@cf
   else:sp=_dseas(u,o,p,rho)[ti%p]
   wk=wk-sp;act.append((p,rho,isf,pe))
   if len(act)==2:break
 if not act and n>=48:
  nf=min(n,2048);wf,of=wk[-nf:],o[-nf:]
  sp=_b(np.fft.rfft(wf-_cma(wf,min(max(8,nf//4),64))))**2;hi=min(len(sp)-1,nf//2)
  if hi>7:
   sub=sp[3:hi+1];ms=_m(sub);bk=int(np.argmax(sub))+3
   if ms>0 and sp[bk]>15.*ms:
    pf=int(round(nf/bk))
    if 2<=pf<=min(nf//3,256):
     rho,np_=_lcor(wf-_cma(wf,pf),of,pf)
     if rho>max(.3,3.5/sqrt(max(np_,1))):act.append((pf,rho,False,float(pf)))
 return act
def _dec(zc,o,act,tf):
 n=len(zc);us=[a for a in act if n>=(int(1.5*a[0]) if a[2] else a[0]+4)]
 if not us:return _z(n),_z(len(tf))
 th,kc,tff=_a(n),len(us),tf.astype(float)
 sh,sf=[_z(n) for _ in range(kc)],[_z(len(tf)) for _ in range(kc)]
 for _ in range(kc):
  for j,(p,rho,isf,pe) in enumerate(us):
   u=_detr(zc if kc==1 else zc-sh[1-j],p)
   if isf:cf,K,X=_fseas(u,o,p,pe,rho);sh[j],sf[j]=X@cf,_fb(tff,pe,K)@cf
   else:pr=_dseas(u,o,p,rho);sh[j],sf[j]=pr[th%p],pr[tf%p]
 return (sh[0],sf[0]) if kc==1 else (sh[0]+sh[1],sf[0]+sf[1])
def _fpd(dc,ha,Ht):
 n,H=len(dc),len(ha)
 if n<=2:return _f((4,H),dc[-1])
 dt=dc[-min(n,640):];nt=len(dt);shf=False
 if nt>=24:
  w=min(8,max(3,nt//10));rec,prv=dt[-w:],dt[-min(nt,5*w):-w];mr,mp=_m(rec),_m(prv)
  shf=abs(mr-mp)>4.5*_mad(prv-mp,.25) and _mad(rec-mr)<.45*abs(mr-mp)
 mu=mr if shf else _wq(dt,.5**(_a(nt-1,-1,-1)/min(max(20,nt//3),256)),_y([.5]))[0]
 ds=dt[-min(nt,512):];ns=len(ds);d0=_m(ds[:min(5,ns)]);x=ds-d0
 en=min(ns,384);s0=ns-en;km=min(max(2,Ht//4),16,max(1,en//4));ba,bl=np.inf,ds[-1]
 for a in ((.35,.65,.9) if shf else _SES):
  lv=lfilter([a],[1.,-(1.-a)],x)+d0
  l1=_b(ds[s0+1:]-lv[s0:-1]).mean() if en>2 else 0.
  lo=.4*l1+.6*_b(ds[s0+km:]-lv[s0:-km]).mean() if en>km+2 else l1
  if lo<ba:ba,bl=lo,lv[-1]
 ps=_f(H,bl)
 k1,k2=min(max(1,Ht//6),12,max(1,en//4)),min(max(2,Ht//2),36,max(1,en//3))
 bh_,hs=np.inf,(bl,0.,.9);p5,p95=np.percentile(dt[-min(nt,128):],[5,95]);mdr=2.8*max(1.,p95-p5)
 for a,b,ph in _HOLT:
  lp=lfilter([a,-a*(1.-b)*ph],[1.,-((1.-a)+ph*(1.-a*b)),(1.-a)*ph],x)
  lv,bv=lp+d0,lfilter([b,-b],[1.,-(1.-b)*ph],lp)
  hl=lambda k:_b(ds[s0+k:]-lv[s0:-k]-bv[s0:-k]*(ph*(1.-ph**k)/(1.-ph))).mean()
  lo=.45*hl(k1)+.55*hl(k2) if en>k2+2 else (hl(1) if en>2 else 0.)
  if lo<bh_:bh_,hs=lo,(lv[-1],bv[-1],ph)
 lh,bh,ph=hs
 if shf:bh*=.1
 ay=ph/(1.-ph)
 if abs(bh)*ay>mdr:bh=copysign(mdr/ay,bh)
 p_h=lh+bh*ph*(1.-ph**ha)/(1.-ph)
 pa=_f(H,mu);rt=dt-mu
 if nt>=10:
  po=min(6,max(1,(nt-4)//8))
  if nt>po+3:
   mr_=nt-po;Xa=_e((mr_,po))
   for j in range(po):Xa[:,j]=rt[po-1-j:nt-1-j]
   cf=_irls(Xa,rt[po:],.996**_a(mr_-1,-1,-1),.5+2./max(1.,mr_/20.))
   try:
    if po==1:rm=abs(cf[0])
    else:cm=np.eye(po,k=-1);cm[0]=cf;rm=_b(np.linalg.eigvals(cm)).max()
   except np.linalg.LinAlgError:cf,rm=_z(po),0.
   if _k(rm) and rm>.97:cf=cf*(.97/rm)**_a(1.,po+1.)
   elif not _k(rm):cf=_z(po)
   tr=int(ha[0])-1
   if tr<=2048:
    ap=np.r_[1.,-cf];rh,_=lfilter([1.],ap,_z(tr+H),zi=lfiltic([1.],ap,rt[-po:][::-1]))
    if np.all(_k(rh[tr:])):pa=mu+rh[tr:]
 return np.vstack((ps,p_h,pa,_f(H,mu)))
def _ev(Y,M,Q,wo):
 wm=_w(M,wo[:,None],0.);tot=wm.sum()
 if tot<=0:return 0.,0.
 e=Y[None]-Q;ls=_g(_QS[:,None,None]*e,(_QS[:,None,None]-1.)*e)
 return (_b(e[4])*wm).sum()/tot,2.*(ls*wm[None]).sum()/(9.*tot)
def _br(zr,o,act,H,tr,mh,zf,nn,z0,ynn=None):
 n=len(zr);ph=act[0][0] if act else mh;zi=_imp(zr,o,ph);zc=_desp(zi,ph,zf)
 hf=_a(1.,H+1.)+tr;tf=_a(n+tr,n+tr+H);shf,sff=_dec(zc,o,act,tf);df=zc-shf
 Mf=_fpd(df,hf,H)+sff[None]
 P1=act[0][0] if (act and not act[0][2]) else 1;vp,zp=_o(P1),_z(P1,bool)
 if P1>1 and n>=4*P1:
  R,V=_fold(_b(zi-_cma(zc,P1)-shf),o,P1);mp=_dv(R.sum(0),V.sum(0));mm=mp.mean()
  if mm>1e-8 and mp.std()/mm>.2:
   lp=min(.5,2./max(4.,n/P1));v=_c((mp+lp*mm)/((1.+lp)*mm),.05,3.);vp=v/max(v.mean(),1e-8)
  if nn and ynn is not None and P1>=6:
   Y0,V0=_fold(ynn,o,P1)
   if Y0.shape[0]>=6:
    rc=min(8,Y0.shape[0]);Yr,Vr=Y0[-rc:],V0[-rc:];cr,nz=Vr.sum(0),(Vr&(Yr>0.)).sum(0)
    if (nz/_g(cr,1)).max()>=.8:zp=(cr>=6)&(nz==0)
 if n<14:
  yh=_y([.45,.25,.15,.15])@Mf;d1=_b(np.diff(df))
  sf=max(_m(d1) if len(d1) else .5,.25)*(hf**.35)*vp[tf%P1]
  return yh[None]+_PQ[:,None]*sf[None],None,None
 mtr=max(10,int(.55*n))
 if P1>1 and n>=2*P1+6:mtr=min(max(mtr,P1+4),n-2)
 msp=n-mtr;Hv=min(H,max(1,min(msp,int(.35*n))))
 if msp<=Hv:org=[n-Hv]
 else:
  K=min(3 if (n>1500 or Hv>120) else (5 if Hv<=24 else 4),msp-Hv+1)
  st=max(1,(msp-Hv)//max(1,K-1));org=[n-Hv-(K-1-k)*st for k in range(K)]
 K=len(org);wo=.85**_a(K-1,-1,-1);Pv,Yv,Mv=_e((4,K,Hv)),_e((K,Hv)),_e((K,Hv),bool);hv=_a(1.,Hv+1.)
 for k,t0 in enumerate(org):
  sk,sfk=_dec(zc[:t0],o[:t0],act,_a(t0,t0+Hv))
  Pv[:,k]=_fpd(zc[:t0]-sk,hv,Hv)+sfk[None];Yv[k],Mv[k]=zi[t0:t0+Hv],o[t0:t0+Hv]
 wm=_w(Mv,wo[:,None],0.);tw=wm.sum()
 if tw<=0:Mv[:]=True;wm=np.tile(wo[:,None],(1,Hv));tw=wm.sum()
 def _mw(m_):
  ws=wm[:,m_];sw=ws.sum()
  if sw<=0:return _f(4,.25)
  Ps,Ys=Pv[:,:,m_],Yv[:,m_];ms=(_b(Ys[None]-Ps)*ws[None]).sum((1,2))/sw;lm=ms.min()
  d=_l((ms-lm)/max(lm,1e-6),50.);w=np.exp(-6.*d);w/=w.sum()
  if (_b(Ys-np.tensordot(w,Ps,([0],[0])))*ws).sum()/sw>1.005*lm:w=np.exp(-12.*d);w/=w.sum()
  return w
 if K*Hv>=36 and Hv>=9:
  cut=max(3,Hv//3);nm=_a(Hv)<cut;wn,wf=_mw(nm),_mw(~nm)
  bv,bf=_c((hv-1.)/cut,0.,1.),_c((hf-1.)/cut,0.,1.)
  Yhv=(Pv*((1.-bv)[None]*wn[:,None]+bv[None]*wf[:,None])[:,None]).sum(0)
  yhf=(Mf*((1.-bf)[None]*wn[:,None]+bf[None]*wf[:,None])).sum(0)
 else:wa=_mw(_o(Hv,bool));Yhv,yhf=np.tensordot(wa,Pv,([0],[0])),wa@Mf
 E=Yv-Yhv;aE=_b(E);gm=(aE*wm).sum()/tw
 csn,csd,csc=np.r_[0.,(aE*wm).sum(0).cumsum()],np.r_[0.,wm.sum(0).cumsum()],np.r_[0,Mv.sum(0).cumsum()]
 h1=_a(1,Hv+1);lo,hi=_g(0,(.65*h1).astype(int)-1),_l(Hv,_g(h1+1,(1.45*h1).astype(int)))
 if Hv>1:
  sm=(csc[hi]-csc[lo])<12
  if sm.any():rad=max(1,(12//max(K,1)+1)//2);lo,hi=_w(sm,_g(0,h1-1-rad),lo),_w(sm,_l(Hv,h1+rad),hi)
 sv=np.maximum.accumulate(_g(_dv(csn[hi]-csn[lo],csd[hi]-csd[lo],gm),max(gm*.05,1e-6)))
 if Hv>=4:
  si=Hv//3 if Hv>=9 else 0;lx,ly=np.log(hv[si:]),np.log(sv[si:]);dx=lx-lx.mean();den=np.dot(dx,dx)
  rg=np.dot(dx,ly-ly.mean())/den if den>1e-12 else .3;wsl=Hv/(Hv+8.);gh=min(max(wsl*rg+(1.-wsl)*.3,0.),.55)
 else:gh=.35
 es=lambda hs:_w(hs<=Hv,_i(_l(hs,Hv),hv,sv),sv[-1]*(_g(hs,Hv)/Hv)**gh)
 phv=(_y(org)[:,None]+_a(Hv)[None])%P1;vpv,zpv=vp[phv],zp[phv]
 eps=(E/_g(sv[None]*vpv,1e-8))[Mv&~zpv];me=min(len(eps),K*max(1,min(Hv,24)));we=me/(me+20.)
 if len(eps)>=4:qe=_wbq(eps,_QS);qc=qe[4];qsp,qb=we*(qe-qc)+(1.-we)*_PQ,.5*we*qc
 else:qsp,qb=_PQ.copy(),0.
 qsp=qsp*(1.+.12/sqrt(max(K,1)))
 Qv=Yhv[None]+(qb+qsp[:,None,None])*(sv[None,None]*vpv[None])
 if zpv.any():Qv[:,zpv]=z0
 phf=tf%P1;vpf=vp[phf]
 Qf=yhf[None]+qb*(es(_l(hf,Hv))*vpf)[None]+qsp[:,None]*(es(hf)*vpf)[None]
 if zp[phf].any():Qf[:,zp[phf]]=z0
 return Qf,Qv,(org,Hv,wo,Mv)
def _intm(yr,o,H,tr,P1,meta):
 org,Hv,wo,Mv=meta;n,K=len(yr),len(org)
 def _pr(t0,tf):
  st=max(0,t0-1024);iv=_n(o[st:t0])+st
  if not len(iv):return _z((9,len(tf)))
  vs=yr[iv];w=.5**((t0-1.-iv)/max(24.,min(t0/2.5,250.)));qm=_wq(vs,w,_QS)
  if 1<P1<=24 and t0>=4*P1:
   qp,pv=_e((9,P1)),iv%P1
   for p in range(P1):sel=pv==p;qp[:,p]=_wq(vs[sel],w[sel],_QS) if sel.sum()>=3 else qm
   return .5*qm[:,None]+.5*qp[:,tf%P1]
  return np.repeat(qm[:,None],len(tf),1)
 Qv,Yv=_e((9,K,Hv)),_e((K,Hv))
 for k,t0 in enumerate(org):Qv[:,k],Yv[k]=_pr(t0,_a(t0,t0+Hv)),yr[t0:t0+Hv]
 return _pr(n,_a(n+tr,n+tr+H)),*_ev(Yv,Mv,Qv,wo)
def predict(y,H,m,freq):
 H=int(H)
 if H<=0:return _e((9,0))
 arr=np.asarray(y,float).ravel();vi=_n(_k(arr))
 if not len(vi):return _z((9,H))
 yv0=arr[vi]
 if len(vi)==1:return _f((9,H),yv0[0])
 ma=_b(yv0).max()
 if ma==0.:return _z((9,H))
 ps=ma if (ma>1e50 or ma<1e-50) else 1.
 if ps!=1.:arr,yv0=arr/ps,yv0/ps
 yn,yx=yv0.min(),yv0.max()
 if yx-yn<=1e-14*max(1.,abs(yx)):return _f((9,H),yv0[0]*ps)
 fi,la=int(vi[0]),int(vi[-1]);tr=len(arr)-1-la;yt=arr[fi:la+1].copy();o=_k(yt);yt[~o]=np.nan
 nn=len(yv0)>=3 and yn>=0.
 mi=int(round(m)) if (m is not None and _k(m) and 1<m<100000) else 1
 fp=_fper(freq);n0=len(yt)
 pmax=max([1]+[p for p in ([mi] if mi>1 else [])+fp if (p==mi and n0>=max(p+4,int(1.35*p))) or (p!=mi and n0>=2*p)])
 cap=max(2048,3*H,6*pmax if pmax<=512 else 4*pmax)
 if n0>cap and o[-cap:].sum()>=16:
  yt,o=yt[-cap:],o[-cap:];s0=int(_n(o)[0])
  if s0:yt,o=yt[s0:],o[s0:]
 n=len(yt);yv=yt[o];yvn,yvx=yv.min(),yv.max()
 if yvx-yvn<=1e-14*max(1.,abs(yvx)):return _f((9,H),yv[-1]*ps)
 zf=(yv==0.).mean();p10,q25,loc,q75,p90=np.percentile(yv,[10,25,50,75,90])
 mad,iqr=_mad(yv-loc),(q75-q25)/1.349
 sc=mad if mad>1e-12 else (iqr if iqr>1e-12 else _b(yv-loc).mean())
 if sc<=1e-12:sc=max(yvx-yvn,1e-12)
 fb=loc*ps if _k(loc*ps) else 0.
 def _fin(Q):
  if nn:Q=_g(Q,0.)
  if ps>1e200:lim=1.7e308/ps;Q=_c(Q,-lim,lim)
  Q=Q*ps
  return np.sort(_w(_k(Q),Q,fb),axis=0)
 if n<8:
  yi=_imp(yt,o,1);lv=lfilter([.5],[1.,-.5],yi-yi[0])+yi[0];df=_b(np.diff(yi))
  s1=max(_m(df) if len(df) else sc,.3*sc)
  return _fin(lv[-1]+_PQ[:,None]*(s1*((_a(1.,H+1.)+tr)**.4))[None])
 zl=(yt-loc)/sc;act=_dper(_desp(_imp(zl,o,mi),mi,zf),o,mi,fp)
 P1=act[0][0] if (act and not act[0][2]) else 1
 Qlz,Qlvz,meta=_br(zl,o,act,H,tr,mi,zf,nn,-loc/sc,yt if nn else None)
 Ql=_g(Qlz*sc+loc,0.) if nn else Qlz*sc+loc
 if meta is None:return _fin(Ql)
 org,Hv,wo,Mv=meta;yti=_imp(yt,o,P1 if P1>1 else mi)
 Yvr=_y([yti[t0:t0+Hv] for t0 in org])
 Qlv=_g(Qlvz*sc+loc,0.) if nn else Qlvz*sc+loc
 br=[(Ql,*_ev(Yvr,Mv,Qlv,wo))]
 if nn and n>=16 and zf<.7 and (p90>2.5*max(p10,1e-12) or yvx>4.5*max(loc,1e-12)):
  pos=yv[yv>0.];sp=_m(pos) if len(pos) else 1.
  ur=np.log1p(_w(o,_g(yt,0.)/sp,0.));ur[~o]=np.nan;uv=ur[o];ul=_m(uv);um=_mad(uv-ul)
  us=um if um>1e-12 else max(_b(uv-ul).mean(),1e-6);ux=uv.max();uc=min(40.,ux+max(2.5,.35*ux))
  Qgz,Qgvz,_=_br((ur-ul)/us,o,act,H,tr,mi,zf,True,-ul/us,yt)
  if Qgvz is not None:
   Qg,Qgv=sp*np.expm1(_c(Qgz*us+ul,0.,uc)),sp*np.expm1(_c(Qgvz*us+ul,0.,uc))
   br.append((Qg,*_ev(Yvr,Mv,Qgv,wo)))
 if nn and n>=16 and zf>=.35:br.append(_intm(yti,o,H,tr,P1,meta))
 if len(br)==1:Qo=br[0][0]
 else:
  ms,cs=_y([b[1] for b in br]),_y([b[2] for b in br])
  sc_=.5*(ms/max(ms.min(),1e-12))+.5*(cs/max(cs.min(),1e-12))
  wb=np.exp(-8.*_l(sc_-sc_.min(),50.));wb/=wb.sum()
  Qo=sum(wb[j]*br[j][0] for j in range(len(br)))
 return _fin(Qo)
