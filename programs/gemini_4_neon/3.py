from math import copysign as _cs,exp as _e,sqrt as S
import numpy as N
from scipy.ndimage import median_filter as _mf
from scipy.optimize import nnls as _nnls
from scipy.signal import lfilter as _lf

A,W,M,V,Z,F,C,B,D,T,I,O,R,U,G,P,Q=N.arange,N.where,N.maximum,N.minimum,N.zeros,N.full,N.clip,N.abs,N.median,N.dot,N.isfinite,N.ones,N.array,N.concatenate,N.exp,N.percentile,N.sqrt
QL=R([.1,.2,.3,.4,.5,.6,.7,.8,.9])
PQ=R([-1.61,-.99,-.58,-.27,0.,.27,.58,.99,1.61])
HG=((.15,0.,0.),(.45,0.,0.),(.85,0.,0.),(.2,.05,.9),(.35,.08,.95),(.55,.15,.88))
FT=(("MIN",(60,1440,10080)),("T",(60,1440,10080)),("S",(60,3600,86400)),("H",(24,168)),("D",(7,365)),("B",(5,252)),("W",(52,)),("M",(12,)),("Q",(4,)))

def _ses(x,a):
 l0=D(x[:4]);return l0+_lf([a],[1.,a-1.],x-l0)

def _dt(x):
 t=A(len(x))-.5*(len(x)-1);xm=x.mean();xc=x-xm;s=T(t,xc)/max(T(t,t),1e-12)
 return xc-s*t,xm+s*t

def _fp(f):
 if not f:return []
 s=str(f).strip().upper().split("-")[0];i=0
 while i<len(s) and s[i].isdigit():i+=1
 k,u=(int(s[:i]) if i and int(s[:i])>0 else 1),s[i:]
 for p,ps in FT:
  if u==p or (p=="S" and u=="SEC") or (p=="M" and u in ("MS","ME")) or (p in ("MIN","H","W","Q") and u.startswith(p)):
   return sorted({q//k for q in ps if q%k==0 and q//k>=2})
 return []

def _imp(y,vm,m):
 if N.all(vm):return y.copy()
 x,n=y.copy(),len(y)
 if m>=2 and n>2*m:
  ms=N.flatnonzero(~vm);mb=ms[(ms>=m)&(ms+m<n)];b=vm[mb-m]&vm[mb+m]
  if N.any(b):x[mb[b]]=.5*(y[mb[b]-m]+y[mb[b]+m])
 f=I(x)
 if not N.all(f):ix=A(n);x[~f]=N.interp(ix[~f],ix[f],x[f])
 return x

def _win(x,p):
 n=len(x)
 if n<8:return x.copy()
 m5=_mf(x,5,mode="nearest");dl=B(x-m5);q25,q50,q75=P(dl,(25,50,75))
 sc=max(1.4826*q50,(q75-q25)/1.349)
 if sc<=1e-12:return x.copy()
 thr=6.5*sc;mk=dl>thr
 if not N.any(mk):return x.copy()
 if p>=2 and n>p:
  ds=F(n,N.inf);dp=B(x[p:]-x[:-p]);ds[p:],ds[:-p]=V(ds[p:],dp),V(ds[:-p],dp);mk&=ds>thr
 return W(mk,m5+N.sign(x-m5)*(3.*sc),x) if N.any(mk) else x.copy()

def _acf(x,ml):
 n=len(x)
 if n<4 or ml<1:return Z(max(ml+1,1))
 z,_=_dt(x);v=T(z,z)
 if v<=1e-18:return Z(ml+1)
 nf=1<<(2*n-1).bit_length();f=N.fft.rfft(z,n=nf);ac=N.fft.irfft(f*N.conj(f),n=nf)[:ml+1]
 return C(ac/(v*M(n-A(ml+1),1.)/n),-1.,1.)

def _cma(x,w):
 n=len(x)
 if w<2 or n<=w:return F(n,float(x.mean()))
 r,lin=_dt(x);h=w//2;rp=U((F(h,r[:w].mean()),r,F(h,r[-w:].mean())))
 cs=U(([0.],N.cumsum(rp)));ma=(cs[w:]-cs[:-w])/w
 return lin+(.5*(ma[:-1]+ma[1:]) if w%2==0 else ma)

def _mat(a,p,mc=16,dec=.9):
 sub=a[-mc*p:];ne=len(sub);pad=(-ne)%p;kt=(ne+pad)//p
 mat=F(kt*p,N.nan);mat[pad:]=sub;mat=mat.reshape(kt,p);vm=I(mat)
 return mat,W(vm,mat,0.),vm,vm*(dec**A(kt-1,-1,-1))[:,None],kt,ne

def _fs(x,p):
 _,sm,_,wt,_,_=_mat(x-_cma(x,p),p,12 if p>=120 else 16,1.)
 pr=(sm*wt).sum(0)/M(wt.sum(0),1e-12);return pr[A(-len(x),0)%p]

def _pprof(r,p,H,g,sec=False):
 n=len(r)
 if p<2 or n<p+2:return Z(n),Z(H)
 mc=(8 if p>=120 else 12) if sec else (12 if p>=120 else 16)
 mat,sm,vm,wt,kt,ne=_mat(r,p,mc,.88 if n>=6*p else .93)
 pr=(sm*wt).sum(0)/M(wt.sum(0),1e-12)
 if kt>=3:
  df=W(vm,mat-pr,0.);ad=B(df[vm]);mad=1.4826*D(ad[::max(1,len(ad)//512)]) if len(ad) else 0.
  if mad>1e-12:wr=wt*V(1.,1.5*mad/M(B(df),1e-12));pr=(sm*wr).sum(0)/M(wr.sum(0),1e-12)
 pr-=pr.mean();ke=ne/p
 if p>=24 and ke<6.:
  vp,sl=pr.var(),p>48 and ke<2.2
  if vp>1e-12 and (sl or T(pr,N.roll(pr,1))/(p*vp)>.5):
   for _ in range(3 if sl else 1):pr=.25*N.roll(pr,-1)+.5*pr+.25*N.roll(pr,1)
   pr-=pr.mean()
 if sec or ke<3.:
  rs=W(vm,mat-pr,0.);js=float(C(1.-((rs*rs).sum()/max(ne-p,1))/max(ke*pr.var(),1e-12),0.,1.))
  pr*=js*(ke/(ke+1.5)) if sec else js
 return pr[A(-n,0)%p],pr[(g+A(H))%p]

def _per(x,mi,freq):
 if len(x)<8:return []
 cs=([mi] if mi>=2 else [])+[p for p in _fp(freq) if p!=mi]
 xa=x[-4096:] if max([p for p in cs if p<=len(x)-3] or [0])>512 else x[-2048:];na=len(xa)
 el=[p for p in cs if p<=na-3 and (na>=2*p or (p>=48 and na>=3*p//2) or (p==mi and na>=p+4))]
 ml=min(na-3,max([min(na//2,256)]+el))
 if ml<2:return []
 ac=_acf(xa,ml);acc=[]
 for p in el:
  im,ap,hf=p==mi,ac[p],ac[p//2]
  if ap>max(.1 if im else .15,(1.8 if im else 2.2)/S(max(na-p,4))) and ap>hf+(.02 if im else .05):
   acc.append((ap-max(0.,hf)+(.05 if im else 0.),p))
 lim=min(na//3,256,ml-1)
 if not acc and na>=16 and lim>=3:
  pb=int(N.argmax(ac[2:lim+1]))+2;ap=ac[pb]
  if ap>max(.35,3.5/S(na)) and ap>ac[pb-1] and ap>ac[pb+1] and ap>ac[pb//2]+.15:acc.append((ap,pb))
 if not acc:return []
 acc.sort(reverse=True);dsc,p1=acc[0]
 dv=[p for sc,p in acc[1:] if p<p1 and p1%p==0 and sc>.45*dsc and ac[p]>.25]
 if dv:return [dv[0],p1]
 rc=[p for p in el if p>p1 and na>=8*p//5]
 if not rc:return [p1]
 ar=_acf(xa-_fs(xa,p1),max(rc))
 r2=[(ar[p]-max(0.,ar[p//2]),p) for p in rc if ar[p]>max(.14,2.4/S(max(na-p,4))) and ar[p]>ar[p//2]+.04]
 return [p1,max(r2)[1]] if r2 else [p1]

def _dec(x,ps,H,g):
 n=len(x);act=[p for p in ps if p>=2 and (n>=2*p or (p>48 and n>=7*p//5) or (len(ps)==1 and n>=p+4))]
 if not act:return x.copy(),Z(H)
 s1h,s1f=_pprof(x-_cma(x,act[0]),act[0],H,g);u=x-s1h
 if len(act)>1:s2h,s2f=_pprof(u-_cma(u,act[1]),act[1],H,g,True);return u-s2h,s1f+s2f
 return u,s1f

def _lsh(x,ps):
 n=len(x)
 if n<20:return None
 p1=ps[0] if ps else 1;L=min(n,max(120,4*p1 if p1<=256 else 2*p1))
 xt=x[-L:];ut=xt-_fs(xt,p1) if p1>=2 and L>=2*p1 else xt;ml=p1 if 6<=p1<=L//2 else 6
 if ml>=L-3:return None
 c1,c2=N.cumsum(ut),N.cumsum(ut*ut);s=A(ml,L-2);sL,sR=c1[s-1],c1[-1]-c1[s-1]
 e=M(0.,c2[s-1]-sL*sL/s)+M(0.,c2[-1]-c2[s-1]-sR*sR/(L-s))
 ib=int(N.argmin(e));sb=int(s[ib]);dl=sR[ib]/(L-sb)-sL[ib]/sb;zl,_=_dt(ut)
 if abs(dl)<=max(4.*S(e[ib]/max(L-2,1)),1e-9) or e[ib]>=.45*T(zl,zl):return None
 md=float(D(ut[sb:])-D(ut[:sb]))
 return (n-L+sb,md) if md*dl>0 and abs(md)>=.65*abs(dl) else None

def _dmp(b,ph,H,g,dt,m):
 phh=ph*(1.-ph**(A(1,H+1)+float(g)))/(1.-ph);sp=max(P(dt,95)-P(dt,5),1e-9)
 if abs(b*phh[-1])>m*sp and phh[-1]>0:b=_cs(m*sp/phh[-1],b)
 return b*phh

def _holt(d,H,g):
 if len(d)<4:return F(H,float(d[-1])),.5
 dt=d[-192:];nt=len(dt);l0=D(dt[:4]);z=dt-l0
 ks,bn=min(H,max(2,min(12,nt//5))),min(3,nt//4);bl,best=N.inf,None
 for a,be,ph in HG:
  if be==0.:ell=_lf([a],[1.,a-1.],z);b,p1,pk=None,l0+ell[:-1],l0+ell[:-ks]
  else:
   q=(1.-be)*ph;ell=_lf([a,-a*q],[1.,a-1.-ph*(1.-a*be),(1.-a)*ph],z);b=_lf([be,-be],[1.,-q],ell)
   p1,pk=l0+ell[:-1]+ph*b[:-1],l0+ell[:-ks]+(ph*(1.-ph**ks)/(1.-ph))*b[:-ks]
  m1=B(dt[1+bn:]-p1[bn:]).mean();mk=B(dt[ks+bn:]-pk[bn:]).mean() if ks+bn<nt else m1
  ls=(.35*m1+.65*mk)*(1.015 if be>0 else 1.)
  if best is None or ls<bl:bl,best=ls,(a,ph,ell,b)
 a,ph,ell,b=best;lv=l0+ell[-1]
 return (F(H,float(lv)) if b is None else lv+_dmp(float(b[-1]),ph,H,g,dt,3.)),a

def _theta(d,H,g):
 if len(d)<4:return F(H,float(d[-1]))
 dt=d[-256:];nt=len(dt);t=A(nt)*1.;rw=.994**(nt-1-t);w,sl=rw,0.
 for it in range(2):
  ws=w.sum();tc,ym=t-T(w,t)/ws,T(w,dt)/ws;dn=T(w,tc*tc)
  sl=T(w,tc*(dt-ym))/dn if dn>1e-12 else 0.
  if it==0:
   res=dt-(ym+sl*tc);mad=1.4826*D(B(res))
   if mad<=1e-12:break
   w=rw*V(1.,1.5*mad/M(B(res),1e-12))
 return float(_ses(dt[-128:],.25)[-1])+_dmp(.5*float(sl),.94,H,g,dt,2.5)

def _ar(d,H,g):
 if len(d)<6:return F(H,float(d[-1]))
 dt=d[-256:];nt=len(dt);lvl=_ses(dt,.05 if nt>=60 else .15);mu=float(lvl[-1]);p=min(6,max(1,nt//15))
 if g>200 or nt<=p+4:return F(H,mu)
 r=dt-lvl;X=N.column_stack([r[p-1-j:nt-1-j] for j in range(p)]);XtX=X.T@X
 try:w=N.linalg.solve(XtX+max(1e-6,.05*N.trace(XtX)/p)*N.eye(p),X.T@r[p:])
 except N.linalg.LinAlgError:return F(H,mu)
 if p==1:w[0]=C(w[0],-.95,.95)
 else:
  cp=Z((p,p));cp[0],cp[1:,:-1]=w,N.eye(p-1);rho=B(N.linalg.eigvals(cp)).max()
  if rho>.95:w=w*((.95/rho)**A(1,p+1))
 yp=r[nt-p:][::-1];zi=R([T(w[j:],yp[:p-j]) for j in range(p)])
 return mu+_lf([1.],U(([1.],-w)),Z(H+g),zi=zi)[0][g:]

def _base(x,ps,H,g):
 d,sf=_dec(x,ps,H,g);fh,ab=_holt(d,H,g)
 ls=float(_ses(d[-128:],.2)[-1]) if len(d)>=3 else float(d[-1])
 return N.vstack((fh+sf,_ar(d,H,g)+sf,_theta(d,H,g)+sf,F(H,ls)+sf)),d,ab

def _calq(zf,wf,ke,Hv):
 if len(zf)<3:return PQ.copy()
 o=N.argsort(zf);v,w=zf[o],wf[o];ws=w.sum();w=F(len(v),1./len(v)) if ws<=0 else w/ws
 qe=C(N.interp(QL,N.cumsum(w)-.5*w,v),-6.,6.)
 ni=ke*S(max(Hv,1));lq=ni/(ni+6.);qz=lq*qe+(1.-lq)*PQ
 return (qz-qz[4])+.5*lq*qe[4]

def _hsc(em,Hv,hi,r1,ae):
 ok=I(em)&(em>=0);nok=int(ok.sum());s0=D(em[ok]) if nok else 1e-6
 if nok<5:
  r2,wr=min(.92,max(0.,r1)**2),C((r1-.7)/.28,0.,1.)
  mu=(1.-wr)*Q((1.-r2**hi)/max(1.-r2,1e-6))+wr*Q(1.+ae*ae*M(hi-1.,0.))
  return M(s0*mu/max(mu[:max(Hv,1)].mean(),1e-9),1e-12)
 hv,yv=(A(Hv)*1.)[ok],em[ok]**2;be,bt,bc=N.inf,12.,R([max(yv.mean(),1e-18),0.,0.])
 for tau in (3.,15.):
  X=N.column_stack((O(nok),1.-G(-hv/tau),hv) if nok>=6 else (O(nok),1.-G(-hv/tau)))
  try:cs,rn=_nnls(X,yv)
  except Exception:continue
  if rn<be:be,bt,bc=rn,tau,(cs if nok>=6 else N.append(cs,0.))
 hd=M(hi-1.,0.);vh=bc[0]+bc[1]*(1.-G(-hd/bt))+bc[2]*hd;py=yv[yv>0]
 return Q(M(vh,max(.25*py.min() if len(py) else 0.,1e-24)))

def _phet(ri,yo,nnf,p1,H,g):
 n=len(ri)
 if p1<2 or n<3*p1:return O(n),O(H),Z(H,bool)
 _,sm,_,wt,kt,_=_mat(B(ri),p1,16,.9);mph=(sm*wt).sum(0)/M(wt.sum(0),1e-12);gm=mph.mean()
 sp=O(p1) if gm<=1e-12 else C(1.+min(.85,(kt-2.)/(kt+3.))*(mph/gm-1.),.2,3.)
 sp/=max(sp.mean(),1e-12);zp=Z(p1,bool)
 if nnf and kt>=4:
  ym,_,vym,_,_,_=_mat(yo,p1,10,1.);cn,mx=vym.sum(0),W(vym,ym,-1.).max(0)
  zp=(cn>=8)&(mx<=0);sp[zp]=0.;zsf=(cn>=4)&(mx<=0);sp[zsf]=V(sp[zsf],.05)
 return sp[A(-n,0)%p1],sp[(g+A(H))%p1],zp[(g+A(H))%p1]

def _cont(xw,ye,va,ps,og,Hv,H,g,nnf,nvf):
 n,p1,K=len(xw),(ps[0] if ps else 1),len(og);fp,df,ab=_base(xw,ps,H,g)
 dc=df[-512:]-df[-512:].mean() if n>=6 else Z(2);dn=T(dc,dc)
 r1=float(C(T(dc[:-1],dc[1:])/dn,0.,.99)) if n>=6 and dn>1e-12 else 0.
 ri=U(([0.],df[1:]-_ses(df,ab)[:-1])) if n>=4 else Z(n)
 sh,sf,zf=_phet(ri,ye,nnf,p1,H,g);hi=A(1,H+1)+float(g)
 im=B(ri[max(2,n-256):]).mean() if n>=4 else xw.std()
 if K==0 or Hv<=0:
  qo=R([.35,.25,.25,.15])@fp+_hsc(R([max(im,1e-9)]),1,hi,r1,ab)*sf*PQ[:,None]
  qo[:,zf]=0.;return qo,None
 vp=N.stack([_base(xw[:tk],ps,Hv,0)[0] for tk in og],1)
 yt,vm,sv=(R([a[tk:tk+Hv] for tk in og]) for a in (ye,va,sh))
 wo=.72**A(K-1,-1,-1);wb=N.broadcast_to(wo[:,None],(K,Hv));wm=vm*wo[:,None];wt=wm.sum()
 if wt<=0:wm,wt=wb,wo.sum()*Hv
 ls=(B(yt-vp)*wm).sum((1,2))/wt;lm,nv=ls.min(),int(vm.sum())
 ew=G(-C((5.+5.*min(1.,nv/200.))*(ls-lm)/max(lm,1e-9),0.,50.));ew/=ew.sum()
 fc,ev=ew@fp,N.tensordot(ew,vp,(0,0));E=yt-ev;vnz=vm&(sv>.01)
 if int(vnz.sum())<3:vnz=vm
 AE=B(E)/M(sv,.1);Wv=vnz*wo[:,None];wh,cn=Wv.sum(0),vnz.sum(0)
 As=N.sort(W(vnz,AE,N.inf),0);cs=A(Hv)
 mh=.5*(As[M((cn-1)//2,0),cs]+As[M(cn//2,0),cs]);ch=As[M(cn-1-(cn>=4),0),cs]
 mc=(W(vnz,V(AE,ch),0.)*Wv).sum(0)/M(wh,1e-12);em=W(wh>0,.6*mc+.5*mh,N.nan)
 if nv<20 and im>0:oe=I(em);em[oe]=M(em[oe],.35*im)
 sa=_hsc(em,Hv,U((A(1.,Hv+1.),hi)),r1,ab);sv_,sf_=sa[:Hv],sa[Hv:]
 zn=E/M(sv_*sv,1e-12);qz=_calq(zn[vnz],wb[vnz],K,Hv);qo=fc+(sf_*sf)*qz[:,None];qo[:,zf]=0.
 if not nvf:return qo,None
 qv=N.empty((9,K,Hv))
 for k in range(K):
  mk=A(K)!=k;qzk=_calq(zn[mk][vnz[mk]],wb[mk][vnz[mk]],K-1,Hv) if K>=2 else qz
  qv[:,k,:]=ev[k]+(sv_*sv[k])*qzk[:,None]
  if nnf:qv[:,k,sv[k]<=0]=0.
 return qo,qv

def _intm(yo,vm,p1,H,g):
 n,yv=len(yo),yo[vm];pm=vm&(yo>0);pv=yo[pm]
 if not len(pv):return Z((9,H))
 ind=(yv>0)*1.;ap=min(.15,2./max(len(ind),10))
 ew=_lf([ap],[1.,ap-1.],ind-ind[0])+ind[0] if len(ind)>=2 else ind
 pg=float(C(.6*ew[-1]+.4*ind.mean(),0.,1.));mf,pn=O(H),pv
 if p1>=2 and n>=2*p1:
  im,si,_,wt,kt,ne=_mat(W(vm,yo>0,N.nan),p1,16,.9);ws0=wt.sum(0);wp=(ne/p1)/(ne/p1+3.)
  pz=wp*W(ws0>0,(si*wt).sum(0)/M(ws0,1e-12),pg)+(1.-wp)*pg
  if kt>=4:
   rec=im[-10:];vr=I(rec);cn,sm=vr.sum(0),W(vr,rec,0.).sum(0)
   pz[(cn>=8)&(sm<=0)]=0.;pz[(cn>=4)&(sm<=0)]*=.1
  ph=pz[(g+A(H))%p1]
  if n>=3*p1 and pv.mean()>1e-12:
   gp=pv.mean();_,sy,vy,_,_,_=_mat(W(pm,yo,N.nan),p1,16,1.);cp=vy.sum(0);wm=cp/(cp+3.)
   mh=C((wm*(sy.sum(0)/M(cp,1.))+(1.-wm)*gp)/gp,.25,4.)
   pn,mf=pv/mh[(N.flatnonzero(pm)-n)%p1],mh[(g+A(H))%p1]
 else:ph=F(H,pg)
 pn=pn[-512:];o=N.argsort(pn);sp,wp=pn[o],(.97**A(len(pn)-1,-1,-1))[o];wp/=wp.sum()
 u=(QL[:,None]-(1.-ph))/M(ph,1e-9)
 return W(u<=0,0.,N.interp(C(u,0.,.999),N.cumsum(wp)-.5*wp,sp))*mf

def _psc(yt,vm,qp,wo):
 wm=vm*wo[:,None];wt=wm.sum()
 if wt<=0:return 0.
 err=yt-qp;pin=W(err>=0,QL[:,None,None]*err,(QL[:,None,None]-1.)*err)
 return float((.5*(B(err[4])*wm).sum()+(pin.mean(0)*wm).sum())/wt)

def predict(y,H,m,freq):
 H=int(H)
 if H<=0:return Z((9,0))
 arr=N.asarray(y,float).ravel();va=I(arr);nv=int(va.sum())
 if nv==0:return Z((9,H))
 ix=N.flatnonzero(va);fv,lv=int(ix[0]),int(ix[-1]);g=len(arr)-1-lv
 sub=arr[fv:lv+1];vm=I(sub);yv=sub[vm];y0,y1=float(yv.min()),float(yv.max())
 if nv==1 or y1==y0:return F((9,H),y0)
 am=max(abs(y0),abs(y1));pre=am if am>1e100 or am<1e-100 else 1.
 sp,yp=sub/pre,yv/pre;u0,u1=y0/pre,y1/pre;nnf=y0>=0.
 nn=(lambda a:M(a,0.)) if nnf else (lambda a:a);zf=float((yp==0.).mean()) if nnf else 0.
 q05,q10,q25,ym,q75,q95=P(yp,(5,10,25,50,75,95))
 sc=max(q75-q25,1.4826*float(D(B(yp-ym))),(q95-q05)/3.3)
 if sc<=0:nz=B(yp-ym);nz=nz[nz>0];sc=float(D(nz)) if len(nz) else max(u1-u0,1e-12)
 loc=0. if nnf and ym<=10.*sc else float(ym);yn=(sp-loc)/sc;n=len(yn)
 mi=int(round(m)) if m is not None and I(m) and 2<=m<=10000 else 1
 if nv<=3:
  sd=max(float(D(B(N.diff(yn[vm])))),1e-6)
  qf=(float(yn[-1])+sd*Q(A(1,H+1)+float(g))*PQ[:,None])*sc+loc
 else:
  if n>4096 and int(vm[-4096:].sum())>=4:yn,vm,sp,n=yn[-4096:],vm[-4096:],sp[-4096:],4096
  xi=_imp(yn,vm,mi);xc=_win(xi,mi);ps=_per(xc,mi,freq);p1,pmx=(ps[0],max(ps)) if ps else (1,1)
  nc=min(n,max(1024,10*pmx if pmx<=200 else (5*pmx if pmx<=400 else 3*pmx),11*H//5+128))
  if nc<n:xi,xc,vm,sp,n=xi[-nc:],xc[-nc:],vm[-nc:],sp[-nc:],nc
  if p1!=mi and p1>=2:xc=_win(xi,p1)
  sh=_lsh(xc,ps);xw=xc.copy()
  if sh:xw[:sh[0]]+=sh[1]
  if n<12:og,Hv=R([],int),0
  else:
   mtr=max(8,3*p1//2 if p1>=2 and n>=13*p1//5 else max(8,n//2))
   Hv=min(H,max(1,min(n-mtr,n//2)))
   Kt=2 if Hv>=200 and n>=800 else (4 if 120<=n<400 else (3 if n>=40 else (2 if n>=16 else 1)))
   te=n-Hv;ts=min(te,max(mtr,n-min(9*n//20,3*Hv)));og=N.unique(N.linspace(ts,te,Kt,dtype=int))
  ye=xw if sh else xi
  sk=nnf and zf<.25 and n>=20 and q95>2.5*max(q10 if zf<.1 else q25,1e-9) and (not sh or n-sh[0]>=16)
  ik=nnf and zf>=.25;nf=(sk or ik) and len(og)>0 and Hv>0
  qr,qv=_cont(xw,ye,vm,ps,og,Hv,H,g,nnf and loc==0. and not sh,nf)
  q0,v0=nn(qr*sc+loc),(None if qv is None else nn(qv*sc+loc));q1,v1=None,None
  if sk and nf:
   pv=yp[yp>0];pm=float(D(pv)) if len(pv) else 1.;cl=0. if u0>.02*pm else .05*pm
   yl,ye2=N.log(M(xc*sc+loc,0.)+max(cl,1e-12)),N.log(M(xi*sc+loc,0.)+max(cl,1e-12))
   if sh:s0=sh[0];lj=float(D(yl[s0:])-D(yl[max(0,s0-max(12,p1)):s0]));yl[:s0]+=lj;ye2[:s0]+=lj
   qlo,qlv=_cont(yl,ye2,vm,ps,og,Hv,H,g,False,True);mn,mx=float(yl.min()),float(yl.max())
   lsp=max(mx-mn,1.);lo,hi=max(-50.,mn-4.*lsp),min(50.,mx+4.*lsp)
   q1,v1=M(G(C(qlo,lo,hi))-cl,0.),M(G(C(qlv,lo,hi))-cl,0.)
  elif ik:
   xo=W(vm,sp,0.);q1=_intm(xo,vm,p1,H,g)
   v1=N.stack([_intm(xo[:tk],vm[:tk],p1,Hv,0) for tk in og],1) if nf else None
  if nf:
   ys=ye*sc+loc if sh else W(vm,sp,xi*sc+loc)
   yt,vp=(R([a[t:t+Hv] for t in og]) for a in (ys,vm))
   wo=.72**A(len(og)-1,-1,-1);s0,s1=_psc(yt,vp,v0,wo),_psc(yt,vp,v1,wo);sm=min(s0,s1)
   w0,w1=_e(-min(50.,10.*(s0-sm)/max(sm,1e-9))),_e(-min(50.,10.*(s1-sm)/max(sm,1e-9)))
   qf=(w0*q0+w1*q1)/(w0+w1)
  elif ik and zf>=.45:wi=min(1.,(zf-.35)/.35);qf=(1.-wi)*q0+wi*q1
  else:qf=q0
 spp=max(u1-u0,(am/pre)*1e-6,1e-12);qf=C(qf,0. if nnf else u0-50.*spp,u1+50.*spp)
 if pre>1e100:qf=C(qf,-1.7e308/pre,1.7e308/pre)
 qf=nn(qf*pre)
 if not N.all(I(qf)):qf=W(I(qf),qf,ym*pre)
 return N.ascontiguousarray(N.sort(qf,0),float)
