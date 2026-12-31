import math,numpy as np
from scipy.optimize import nnls
from scipy.special import ndtri

A,Z,O,E,F=np.asarray,np.zeros,np.ones,np.empty,np.full
ar,cat,clp,med,wh=np.arange,np.concatenate,np.clip,np.median,np.where
mx,mn,ab,fin,srt,Q=np.maximum,np.minimum,np.abs,np.isfinite,np.sort,np.quantile
ep,csum,ou,ip,ta,I=np.exp,np.cumsum,np.outer,np.interp,np.take_along_axis,np.int64
rft,ift,ls=np.fft.rfft,np.fft.irfft,np.linspace
PI,sq,ex,ce=math.pi,math.sqrt,math.exp,math.ceil
_QS=ls(.1,.9,9);_QZ=ndtri(_QS)

def _md(x):
 m=med(x)
 return 1.4826*med(ab(x-m)),m

_th=lambda v,n:v[(ar(n)-n)%len(v)] if n>0 else E(0)
_tf=lambda v,h:v[ar(h)%len(v)] if h>0 else E(0)
_bv=lambda c,K,p:ip(ar(K*p)*1.,(ar(K)+.5)*p,c)
_lp=lambda x,xp,fp:A([ip(x,xp,c) for c in fp.T]).T if fp.ndim>1 else ip(x,xp,fp)

def _nm(M):
 if not M.size:return Z(M.shape[1])
 V=fin(M);c,(K,_),j=V.sum(0),M.shape,ar(M.shape[1]);S=srt(wh(V,M,np.inf),0)
 return wh(c>0,.5*(S[clp((c-1)//2,0,K-1),j]+S[clp(c//2,0,K-1),j]),np.nan)

def _sc(a,k=1):
 p=a.shape[-1];k=min(int(k),p//2)
 if p<=2 or k<1:return a.copy()
 w=np.hanning(2*k+3)[1:-1];w/=w.sum();d=cat([a[...,-k:],a,a[...,:k]],-1)
 return sum(w[i]*d[...,i:i+p] for i in range(len(w)))

def _s1(v,win):
 n=len(v);k=min(int(win)//2,n-1)
 if n<=2 or k<1:return v.copy()
 c=cat([[.0],csum(cat([2*v[0]-v[k:0:-1],v,2*v[-1]-v[-2::-1][:k]]))]);w=2*k+1
 return (c[w:]-c[:-w])/w

def _sv(M,b,reg=1e-6):
 Mr=M+reg*np.eye(M.shape[0])
 try:return np.linalg.solve(Mr,b)
 except np.linalg.LinAlgError:return np.linalg.lstsq(Mr,b,rcond=1e-6)[0]

def _pp(m,freq,N):
 try:mv=max(1,int(round(float(m))))
 except Exception:mv=1
 s=str(freq or '').strip().upper().split('-')[0]
 i=next((k for k,c in enumerate(s) if not(c.isdigit() or c=='.')),len(s))
 try:ml=float(s[:i]) if i else 1.
 except Exception:ml=1.
 if not fin(ml) or ml<=0:ml=1.
 u,pd,pw,hf=s[i:],None,None,N//2;cs=[mv]*(mv>1)
 dt=ml*({'S':1,'SEC':1,'T':60,'MIN':60}.get(u[:3],0) or (3600 if u[:2] in('H','HR','HO') else 0))
 dv=lambda x,d:int(round(x/d)) if abs(round(x/d)*d-x)<1e-6 else 0
 if dt:
  pd=dv(86400,dt) or None;pw=7*pd if pd else None
  if (not pd or pd>hf) and dv(3600,dt)>3:cs+=[dv(3600,dt)]
 elif u[:1]=='D' and abs(ml-1)<1e-6:cs+=[7,365]
 elif u in('B','BD','C'):cs+=[5]
 elif u[:1]=='W' and abs(ml-1)<1e-6:cs+=[52]
 elif (u.lstrip('B') in('M','MS','ME') or u[:3]=='MON') and dv(12,ml):cs+=[dv(12,ml)]
 elif u[:2] in('Q','QS','QE','BQ') and dv(4,ml):cs+=[dv(4,ml)]
 elif not u:
  d0=(24,48,96,144,288)
  if mv in d0:pd,pw=mv,7*mv
  elif mv%7==0 and mv//7 in d0:pd,pw=mv//7,mv
 ok=lambda p:p if p and 2<=p<=hf else None
 return mv,sorted({p for p in cs+[pd,pw] if ok(p)}),ok(pd),ok(pw)

def _uf(io,oi,gl):
 o,g=io.copy(),0
 for k in oi[::-1]:
  if o[k]:o[k],g=False,0
  else:
   g+=1
   if g>=gl:break
 return o

def _ic(zr,obs,oi,ps,pd,pw):
 N=len(zr)
 if len(oi)<N:
  ix=ar(N)*1.;z0=ip(ix,ix[oi],zr[oi])
  pi=pw if (pw and N>=6*pw) else (pd if (pd and N>=2*pd) else (ps[0] if ps else 1))
  if pi>1 and N>=2*pi:
   pa=(-N)%pi;K=(N+pa)//pi;Mr=cat([F(pa,np.nan),zr]).reshape(K,pi);cm=_nm(Mr.T)
   Lp=_bv(wh(fin(cm),cm,med(cat([F(pa,z0[0]),z0]).reshape(K,pi),1)),K,pi).reshape(K,pi)
   zi=wh(obs,zr,(Lp+np.nan_to_num(_nm(Mr-Lp),nan=.0)).ravel()[pa:])
  else:zi=wh(obs,zr,_s1(z0,max(5,min(21,N//4))))
 else:zi=zr.copy()
 pc=pw if (pw and N>=8*pw) else (pd if (pd and N>=4*pd) else next((p for p in ps if N>=4*p),1))
 nz=ab(zi[zi!=0]);nzs=(_md(nz)[0]+med(nz)) if (np.mean(zi==0)>.35 and len(nz)) else .0
 zc=zi.copy()
 if pc>1 and N>=4*pc:
  pa=(-N)%pc;K=(N+pa)//pc;kr=min(K,48)
  M=cat([zi[pc-pa:pc] if pa else E(0),zi]).reshape(K,pc);Lp=_bv(med(M,1),K,pc).reshape(K,pc)
  R1=M-Lp;pm=med(R1[-kr:],0);R2=R1-pm;mp,r2=med(ab(R2[-kr:]),0),R2.ravel()[pa:]
  sg=max(1.4826*mp.mean(),nzs)
  if sg<=1e-9:sg=_md(r2)[0]
  th=_th(4*mx(1.4826*_sc(mp,max(1,min(3,pc//12))),max(.15*sg,.5*nzs)+1e-9),N)
  bs,gl,lim=(Lp+pm).ravel()[pa:],max(2,min(8,pc//4)),.1
 elif N>=6:
  bs=_s1(zi,max(3,min(17,N//5))) if N>=10 else F(N,med(zi));r2=zi-bs;sl=max(_md(r2)[0],nzs)
  th,gl,lim=6.5*(sl if sl>1e-7 else .15*max(abs(med(zi)),1.)),(2 if N<16 else 3),.08
 else:return zi,zc,nzs
 io=(ab(r2)>th)&obs
 if io.any() and io[oi].mean()<=lim:
  io=_uf(io,oi,gl)
  if io.any():zc=wh(io,bs+clp(r2,-th,th),zi)
 return zi,zc,nzs

def _tp(zc,ps,H,p8,nzf):
 N,res=len(zc),zc.copy();Sh,Sf,Slh,Slf,tp,kl=Z(N),Z(H),Z(N),Z(H),[],[]
 for P in ps:
  Ku=min(N//P,48)
  if Ku<2:continue
  M=res[N-Ku*P:].reshape(Ku,P);cm=M.mean(1)
  D=M-(cm[:,None]+np.gradient(cm)[:,None]*((ar(P)-.5*(P-1))/P))
  if Ku>=4:
   pm=med(D,0);md=med(ab(D-pm),0)
   s0=mx(1.4826*_sc(md,max(1,min(3,P//12))),max(.15*1.4826*md.mean(),.6*nzf)+1e-9)
   D=clp(D,pm-2.5*s0,pm+2.5*s0);D-=D.mean(1)[:,None]
  w=ep(-ar(Ku-1,-1,-1)/max(6.,.45*Ku));w/=w.sum();ne=1./(w@w)
  Fr=rft(D);nf=Fr.shape[1];wt=F(nf,2./(P*P));wt[0]=1./(P*P)
  if P%2==0:wt[-1]=1./(P*P)
  FT=w@Fr;FT[0]=.0;df=Fr-FT
  vk,ek=wt*(w@(df.real**2+df.imag**2))/max(ne-1,.5),wt*(FT.real**2+FT.imag**2);vk[0]=ek[0]=.0
  Hf=ep(-.5*(2*PI*ar(nf)*max(1.,P/16.)/P)**2) if P>6 else Z(nf);Hf[0]=.0
  h2,g2=Hf*Hf,(1-Hf)**2;ens,es,end,ed=ek@h2,vk@h2,ek@g2,vk@g2
  ks,kd=max(.0,(ens-2*es)/(ens+1e-12)),max(.0,(end-2*ed)/(end+1e-12))
  Tf=ift(FT*(ks*Hf+kd*(1-Hf)),n=P);Tf-=Tf.mean()
  if ab(Tf).max()>0:
   ch,cf=_th(Tf,N),_tf(Tf,H);res-=ch;Sh+=ch;Sf+=cf
   if p8 and P>p8:Slh+=ch;Slf+=cf
   tp.append(Tf);kl.append(ne)
 return res,Sh,Sf,Slh,Slf,tp,(min(kl) if kl else max(N,1))

def _gn(y,wu,wlo,whi,nit=1,reg=1e-6):
 k,Ln=len(wu),len(y);Su=.5*Ln;u=(ar(Ln)-.5*(Ln-1))/Su;wc=wu*Su;lo,hi=wlo*Su,whi*Su
 bd=lambda w:(lambda a:cat([np.cos(a),np.sin(a)],1))(ou(u,w))
 P=bd(wc);bv=_sv(P.T@P,P.T@y,reg*Ln);r=y-P@bv;se=r@r
 for _ in range(nit):
  J=cat([P,u[:,None]*(-bv[:k]*P[:,k:]+bv[k:]*P[:,:k])],1);G=J.T@J
  dw=clp(_sv(G+1e-3*np.diag(mx(np.diag(G),1e-6)),J.T@r,1e-6)[2*k:],-1.2,1.2)
  for st in(1.,.3):
   wt=clp(wc+st*dw,lo,hi);Pt=bd(wt);bt=_sv(Pt.T@Pt,Pt.T@y,reg*Ln);rt=y-Pt@bt;s2=rt@rt
   if s2<=se:wc,P,bv,r,se=wt,Pt,bt,rt,s2;break
  else:break
 return wc/Su,bv,r

def _hm(res,H):
 N=len(res)
 if N<48:return Z(N),Z(H)
 L=min(N,1024);sg,Lt=res[-L:],2*L//3;Lv,ws=L-Lt,max(15,Lt//3)
 yt,yv=sg[:Lt]-_s1(sg[:Lt],ws),sg[Lt:]-_s1(sg[Lt:],min(ws,max(7,2*Lv//3)))
 st0,sv0=yt@yt,yv@yv
 if sv0<=1e-12*Lv or st0<=1e-12*Lt:return Z(N),Z(H)
 nf=2048 if Lt>512 else 1024;blo,bhi=max(2,int(ce(2*nf/Lt))),int(.495*nf)
 if blo>=bhi:return Z(N),Z(H)
 sc=2*PI/nf;uv=ar(Lt,L)-.5*(Lt-1);wu,cr,bse,bwu,ni=E(0),yt.copy(),sv0,None,0
 for it in range(9):
  sr=ab(rft(cr,n=nf));sp=sr.copy();sp[:blo]=sp[bhi:]=.0
  for b0 in np.round(wu/sc).astype(I):sp[max(0,b0-2):min(len(sp),b0+3)]=.0
  pk=int(np.argmax(sp))
  if sp[pk]<=1e-12 or 2*sp[pk]**2/Lt<(.032 if it==0 else .015)*st0:break
  d2=(sr[pk-1]-2*sr[pk]+sr[pk+1]) if 0<pk<len(sr)-1 else .0
  wn=(pk+(clp(.5*(sr[pk-1]-sr[pk+1])/d2,-.5,.5) if abs(d2)>1e-12 else .0))*sc
  wu,bv,cr=_gn(yt,np.append(wu,wn),blo*sc,bhi*sc,2 if (len(wu) and ab(wu-wn).min()<16*PI/Lt) else 1)
  av=ou(uv,wu);sk=np.sum((yv-(np.cos(av)@bv[:len(wu)]+np.sin(av)@bv[len(wu):]))**2)
  if sk<bse-1e-9*sv0:bse,bwu,ni=sk,wu.copy(),0
  else:
   ni+=1
   if ni>=2:break
  if (it==1 and 1-bse/sv0<.015) or (it==2 and 1-bse/sv0<.04):break
 if bwu is None or 1-bse/sv0<.15:return Z(N),Z(H)
 dw,bf,_=_gn(sg-_s1(sg,ws),bwu,4*PI/L,.99*PI,1,1e-4);k=len(dw)
 za=np.real(ep(1j*ou(ar(N+H)-(N-L+.5*(L-1)),dw))@(bf[:k]-1j*bf[k:]))
 return za[:N]*ep(-mx(.0,N-1.5*L-ar(N))/max(L,1)),za[N:]

def _p4(r,bd,dr):
 N=len(r)
 if N<3*bd or bd<2:return r.copy()
 pa=(-N)%bd;K=(N+pa)//bd;bm=med(cat([F(pa,med(r[:bd])),r]).reshape(K,bd),1);sb,gb=_md(bm)
 sb,wd=max(sb,.5*ab(bm-gb).mean())+1e-9,1+3.5*dr
 bt=_bv(clp(bm,gb-1.5*wd*sb,gb+1.5*wd*sb),K,bd)[pa:];sp=max(_md(r-bt)[0],.5*ab(r-bt).mean())+1e-9
 return clp(r,bt-wd*sp,bt+wd*sp)

def _ll(r,c0,c1,bd,wl,H):
 N,cs=len(r),cat([[.0],csum(r)]);Ls,Vs,L,mL=[],[],1,max(1,N//5)
 while L<=mL:
  d=(cs[2*L:]-2*cs[L:-L]+cs[:-2*L])/L
  if len(d)<3:break
  if len(d)>1024:d=d[::len(d)//1024]
  ms,mm=_md(d);dc=clp(d,mm-3.5*ms,mm+3.5*ms) if ms>1e-12 else d
  Ls.append(L*1.);Vs.append(max(.5*np.mean(dc*dc)+.5*(1.253314*ab(dc).mean())**2,1e-15));L*=2
 if len(Ls)<3:return None
 L1,Va,rh=A(Ls)[:,None],A(Vs),ep(-1./A([2.,6.,18.,54.,162.,486.]));om=1-rh;g=(1-rh**L1)/om
 Psi=cat([2/L1,mx(.0,2*(L1+2*rh/om*(L1-g)-rh*g*g)/(L1*L1)),(2*L1*L1+1)/(3*L1)],1)
 sw=1/(Va+.02*Va.max()+1e-12)
 try:c,_=nnls(Psi*sw[:,None],Va*sw)
 except Exception:c=Z(8)
 mu=(c1[N]-c1[0])/N
 if c.sum()<=1e-15:return F(H,mu)
 Wa,J,cm=A(wl+[N],float),len(wl),c[1:7];wn,wx,wp=mn.outer(Wa,Wa),mx.outer(Wa,Wa),ou(Wa,Wa)
 gn=(1-rh**wn[...,None])/om
 Ct=c[0]/wx+(((wn[...,None]+2*rh/om*(wn[...,None]-gn)+rh*gn*(1-rh**(wx-wn)[...,None])/om)/wp[...,None])@cm)+c[7]*(wn-1)*(3*wx-wn-1)/(6*wx)
 Ks=((1-rh**Wa[:,None])/(Wa[:,None]*om)*cm)@(rh[:,None]**ar(1.,H+1.))
 Dm=cat([np.eye(J),-O((J,1))],1);SU=Dm@Ct@Dm.T
 al=_sv(SU,Dm@Ks-Dm@Ct[:,J:J+1],max(1e-8*np.trace(SU)/max(J,1),1e-12))
 return mu+A([((c0 if w<=bd else c1)[N]-(c0 if w<=bd else c1)[N-w])/w-mu for w in wl])@al

def _an(zc,pd,H,tp):
 N=len(zc);Nd=min(N//pd,84);Sm=zc[N-Nd*pd:].reshape(Nd,pd);Sm-=Sm.mean(1)[:,None]
 bl=[d for d in(*range(1,15),21,28) if d<Nd]
 ml,Kw=min(28,Nd-1),(Nd+6)//7;zp=Kw*7-Nd
 St=A([cat([Z((g,pd)),ab(Sm[g:]-Sm[:-g]),Z((zp,pd))]).reshape(Kw,7,pd).sum(0) for g in range(1,ml+1)])
 Ct=A([cat([Z(g),O(Nd-g),Z(zp)]).reshape(Kw,7).sum(0) for g in range(1,ml+1)])[...,None]
 ks=max(1,min(3,pd//12));Ss0=_sc(St,ks)
 def _cst(Ss,Cc):
  cs,vw,sh=wh(Cc>0,Ss/mx(Cc,1.),.0),(Cc>0)*1.,Cc/(Cc+2.5)
  return sh*cs+(1-sh)*((cs*vw).sum(1)[:,None]/mx(vw.sum(1)[:,None],1.))
 def _pd(hS,nh,qd,ct):
  ua=A([u for u in bl if u<=nh],I);cv=hS[nh-ua];od=np.argsort(cv,0)
  qv=ar(qd);dw,le=(nh+qv)%7,ua[:,None]+qv;ul=wh(le<=ml,le,7+le%7)
  cs=ct[ul-1,dw[None],:]*wh(le<=ml,1.,1+.01*(le-ul))[:,:,None]
  w=1/(mn(cs/(cs.min(0)[None]+1e-9),1e4)**4);w/=w.sum(0)[None]
  ws=ta(w,od[:,None],0);ce=csum(ws,0);wt=mx(.0,mn(ce,.75)-mx(ce-ws,.25))
  pr=(wt*ta(cv,od,0)[:,None]).sum(0)/mx(wt.sum(0),1e-12)
  return pr-pr.mean(1)[:,None]
 if Nd<21:a7=.5
 else:
  nw0,ga,er,lga,d7=min(3,(Nd-14)//7),A([.0,.25,.5,.75,1.]),Z(5),ar(1,ml+1)[:,None],ar(7)
  for wk in range(nw0):
   d0=Nd-(wk+1)*7;t1=d0+(d7-d0)%7;m1=t1>=lga;s2=d0+(d7-d0-lga)%7;t2=s2+lga;m2=(t2>=d0+7)&(t2<Nd)
   dS=ab(Sm[t1]-Sm[mx(t1-lga,0)])*m1[...,None]+ab(Sm[mn(t2,Nd-1)]-Sm[s2])*m2[...,None]
   p7=_pd(Sm[:d0],d0,7,_cst(mx(Ss0-_sc(dS,ks),.0),mx(Ct-(m1[...,None]*1.+m2[...,None]*1.),.0)))
   hp=Sm[:d0];td=hp[-min(d0,28):].mean(0);td-=td.mean();p1,nw=np.tile(td,(7,1)),d0//7
   if nw>1:
    wm=hp[d0-nw*7:].reshape(nw,7,pd)-td;tw=wm.mean(0);ew=(tw*tw).mean()
    p1+=max(.0,(ew-2*wm.var(0,ddof=1).mean()/nw)/(ew+1e-12))*tw;p1-=p1.mean(1)[:,None]
   er+=ab(Sm[d0:d0+7]-((1-ga[:,None,None])*p1+ga[:,None,None]*p7)).mean((1,2))
  a7=min(.85,(nw0*ga[np.argmin(er)]+1)/(nw0+2))
 qf=(H+pd-1)//pd;s1=sum((_tf(v,qf*pd) for v in tp),Z(qf*pd)).reshape(qf,pd)
 return _pd(Sm,Nd,qf,_cst(Ss0,Ct)).ravel()[:H]-(s1-s1.mean(1)[:,None]).ravel()[:H],a7

def _ht(yc,H,ps,gh):
 N,p0=len(yc),next((p for p in ps if len(yc)>=2*p),1)
 pos=gh==.0 and yc.min()>1e-5*max(med(ab(yc)),1e-9);sm,sv,yd='n',None,yc.copy()
 if p0>1 and N>=2*p0:
  K=N//p0;M=yc[N-K*p0:].reshape(K,p0);cl=med(M,1)[:,None]
  im=pos and cl.min()>1e-8;R=(M/mx(cl,1e-8)) if im else (M-cl)
  ri=med(R,0);ri=(ri/max(ri.mean(),1e-8)-1) if im else (ri-ri.mean())
  em=(1.25*1.4826*med(ab(R-(ri+(1 if im else 0))),0).mean())**2/K;sg=(ri*ri).mean()
  sh=max(.0,(sg-1.5*em)/(sg+1e-12))*ri;sv=clp(1+sh,.15,6.) if im else sh
  yd,sm=(yc/_th(sv,N),'m') if im else (yc-_th(sv,N),'a')
 av,rb,pv=[x.ravel() for x in np.meshgrid([.1,.25,.45,.65,.85],[.0,.1,.25,.5],[.8,.9,.95,.98,1.],indexing='ij')];bv=av*rb
 G,ki=len(av),min(N,max(2,min(8,N//3)));h=ki//2
 b0=((med(yd[ki-h:ki])-med(yd[:h]))/(ki-h) if ki>2 else (yd[1]-yd[0] if N>1 else .0))*(.5 if N<12 else 1)
 lc,bc,Lh,Bh=F(G,yd[0]),F(G,b0),E((N,G)),E((N,G));Lh[0],Bh[0]=lc,bc
 for t in range(1,N):
  f1=lc+pv*bc;e=yd[t]-f1;lc,bc=f1+av*e,pv*bc+bv*e;Lh[t],Bh[t]=lc,bc
 hm=min(H,max(1,min(N-1,2*N//3)));Pa=csum(pv**ar(1,max(H,hm)+1)[:,None],0)
 hv=np.unique(np.round(ls(1,hm,min(16,hm))).astype(I))
 me=sum(ab(yd[s:,None]-(Lh[:N-s]+Pa[s-1]*Bh[:N-s])).mean(0) for s in hv)/max(len(hv),1)
 lw=-6*np.log(me+.05*me.min()+1e-12);wg=ep(lw-lw.max());wg/=wg.sum()
 fd=(Lh[-1]+Pa[:H]*Bh[-1])@wg
 if pos:fd=mx(fd,.0)
 return fd*_tf(sv,H) if sm=='m' else (fd+_tf(sv,H) if sm=='a' else fd)

def predict(y,H,m,freq):
 H=int(H)
 if H<=0:return Z((9,0))
 ya=A(y,float).ravel()[-8192:];obs=fin(ya);ya=wh(obs,ya,np.nan);N,oi=len(ya),np.flatnonzero(obs);no=len(oi)
 if no<2:return F((9,H),clp(ya[oi[0]],-1e300,1e300) if no else .0)
 yv=ya[oi];s0=srt(yv);v0,v1=s0[0],s0[-1]
 if v0==v1:return F((9,H),clp(v0,-1e300,1e300))
 mnz=med(ab(yv[yv!=0]))
 psc=max(mnz if (mnz>1e60 or mnz<1e-60) else 1.,max(abs(v0),abs(v1))*1e-150,1e-290)
 ya0,ys=clp(ya/psc,-1e150,1e150),clp(s0/psc,-1e150,1e150)
 vm0,fs=ys[0],ys[-1]-ys[0];q=Q(ys,[.02,.03,.1,.5,.9,.97,.98])
 mw,s96,s80=clp(q[3]*psc,-1e300,1e300),q[6]-q[0],q[4]-q[2]
 if fs>0 and ((0<s96<1e-3*abs(q[3])) or fs<1e-3*abs(q[3])):gh,gc=q[3],(s96 if s96>0 else fs)
 else:
  gh,gc=.0,(s80 if s80>1e4*(mnz/psc) else mnz/psc)
  if not fin(gc) or gc<=0:gc=1.
 yl=wh(obs,clp((ya0-gh)/gc,-1e8,1e8),np.nan)
 mv,ps,pd,pw=_pp(m,freq,N);ua,sas=False,1.
 if gh==0 and vm0>=0 and no>=64:
  pv=yl[oi];pv=pv[pv>0]
  if len(pv)>=10:
   ma,mp=q[3]/gc,med(pv);sas=max(ma if ma>.1*mp else .5*mp,1e-9)
   ua=(q[5]/gc>1.5*max(q[1]/gc,.0)) and (q[5]/gc>1.3*mp) and ((q[5]-q[1])/gc>.5*sas)
 zr=np.arcsinh(yl/sas) if ua else yl.copy()
 zi,zc,nz0=_ic(zr,obs,oi,ps,pd,pw)
 yc=(sas*np.sinh(clp(zc,.0,18.)) if ua else zc) if N<250 else None
 p8=pd if (pd and N>=5*pd) else next((p for p in ps if N>=5*p),None)
 r1,s1,f1,lh,lf,tp,ket=_tp(zc,ps,H,p8,nz0)
 h5,f5=_hm(r1,H);r=r1-h5;lh+=h5;lf+=f5
 ld=int(clp(H,4,max(4,N//5))) if N>=20 else max(1,N//4)
 rd=clp((ab(r[2*ld:]-r[:-2*ld]).mean()/(ab(r[ld:]-r[:-ld]).mean()+1e-12)-1.05)/.36421356,.0,1.) if 2*ld<N else .5
 sw=clp((100.-N)/70.,.0,1.);dr=clp(rd*(1-.65*sw)+.75*sw,.0,1.)
 km=min(14,max(2,N//4))
 nf=clp((ab(r[1:]-r[:-1]).mean()/(ab(r[km:]-r[:-km]).mean()+1e-12)-.45)/.5,.0,1.) if km<N else .0
 bd=pd if (pd and 4<=pd<=N//3) else (mv if 4<=mv<=N//3 else (ps[0] if (ps and 4<=ps[0]<=N//3) else min(16,max(4,N//12))))
 c0,c1=cat([[.0],csum(r)]),cat([[.0],csum(_p4(r,bd,dr))])
 wl=[1]+[3**k for k in range(1,9) if 3**(k-1)<N//2 and 3**k<N];Md=len(wl)
 pl1=pd if (pd and N>=2*pd) else (ps[0] if ps else None)
 pl2=pw if (pw and pl1 and pw>pl1 and N>=2*pw) else None
 Df,wa=Md+bool(pl1)+bool(pl2),A(wl+[N],I)[:,None];ub=wa<=bd
 def _ft(ti,hi):
  i1=ti+1;ew=mn(wa,i1);i0=i1-ew;ms=wh(ub,c0[i1]-c0[i0],c1[i1]-c1[i0])/ew
  X=E((len(ti),Df));X[:,:Md]=(ms[:-1]-ms[1:]).T;c=Md
  if pl1:
   e1,ca=mn(pl1,i1),(c0 if pl1<=bd else c1)
   X[:,c]=r[mx(ti+(hi-1)%pl1+1-pl1,0)]-(ca[i1]-ca[i1-e1])/e1;c+=1
  if pl2:
   i2,pb=mx(ti+(hi-1)%pl2+1-pl2,0),(pl1 or bd);e2=mn(ti,mx(pb-1,i2+pb//2));w2=mn(pb,e2+1)
   X[:,c]=r[i2]-(c0[e2+1]-c0[e2+1-w2])/w2
  return X,ms[-1]
 eg=[e for e in(1,3,8,20,50,130,320,901) if e<=H]
 if not eg or eg[-1]!=H+1:eg.append(H+1)
 if len(eg)>=3 and eg[-1]-eg[-2]<max(2,(eg[-2]-eg[-3])//3):eg.pop(-2)
 t0=min(max(2,N//4),max(2,pl2 or 0,pl1 or 0,4));t0=max(0,N-2) if t0>=N-1 else t0
 bc,bb,bt,sh,ei,ef=[],[],[],s1+h5,E(0,I),E(0)
 for bi in range(len(eg)-1):
  a0,a1=eg[bi],eg[bi+1]-1;hm=.5*(a0+a1);bp=Z(Df)
  for j,w in enumerate(wl):
   bp[j]=(1-nf*(.85 if w==1 else .5 if w==3 else .2 if w==9 else .0))*(dr+(1-dr)*(N/(N+3.*w))*ex(-hm/(2.5*w)))
  bh,to,ho,pz,wb,nd,ao=bp,ei,ei,ef,ef,.0,min(a1,N-1-t0)
  if ao>=a0 and N>=6:
   hs=np.unique(np.round(ls(a0,ao,min(6,ao-a0+1))).astype(I))
   qt=int(ce(260./len(hs)));qr=3*qt//5;qo,tl,hl=qt-qr,[],[]
   for hc in hs:
    ts=oi[np.searchsorted(oi,t0+hc):]
    if len(ts)>qt:pl=ts[:-qr];ts=cat([pl[::max(1,len(pl)//qo)][:qo],ts[-qr:]])
    if len(ts):tl.append(ts-hc);hl.append(F(len(ts),hc))
   if tl:
    to,ho=cat(tl),cat(hl);wb=ep(-(N-1-(to+ho))/max(.45*N,4.))
    Xb,mb=_ft(to,ho);yt=r[to+ho]-mb;nd=max(1.,(to.max()-to.min()+1)/max(1.,.5*hm))
    if len(to)>=5:
     wn=wb/wb.sum();Gm=Xb.T@(wn[:,None]*Xb);yv2=wn@((yt-wn@yt)**2)+1e-9
     Lm,dy=np.diag((12./nd)*mx(np.diag(Gm),.05*yv2+1e-9)+1e-6),yt-Xb@bp
     bh=bp+_sv(Gm+Lm,Xb.T@(wn*dy),1e-8)
     for _ in range(2):
      er=yt-Xb@bh;wi=wb/mx(ab(er),.35*max(1.4826*med(ab(er)),.08*sq(yv2)+1e-9));wi/=wi.sum()
      bh=bp+_sv(Xb.T@(wi[:,None]*Xb)+Lm,Xb.T@(wi*dy),1e-8)
     bh[:Md]=clp(bh[:Md],-.2,1.35)
     if Df>Md:bh[Md:]=clp(bh[Md:],-.8,.8)
    pz=sh[to+ho]+mb+Xb@bh
  bc.append(hm);bb.append(bh);bt.append((hm,to,ho,pz,wb,nd))
 ba,hg,tf,hf=A(bc),ar(1.,H+1.),F(H,N-1),ar(1,H+1)
 bf=_lp(hg,ba,np.vstack(bb));Xf,mf0=_ft(tf,hf)
 lb=mf0+(Xf[:,:Md]*bf[:,:Md]).sum(1);rf=lb+((Xf[:,Md:]*bf[:,Md:]).sum(1) if Df>Md else .0)
 if N>=200:
  l10=_ll(r,c0,c1,bd,wl,H)
  if l10 is not None:
   p10=pd or (ps[0] if ps else 1)
   rf+=min(1.,(N-200.)/200.)*hg/(hg+.25*N)*(_s1(l10-lb,p10) if p10>1 else l10-lb)
 mf=f1+f5+rf
 if pd and pw==7*pd and pd>=4 and N>=14*pd:
  d7,a7=_an(zc,pd,H,tp)
  if a7>0:mf+=a7*d7
 ph,u0,uf=(pd if (pd and N>=4*pd) else next((p for p in ps if N>=4*p),None)),O(N),O(H)
 rv=lambda d,K,a,b:clp((K*(d/(d.mean()+1e-12))+4)/(K+4),a,b)
 if ph and N>=4*ph:
  Kp=min(N//ph,48);Mp=zc[N-Kp*ph:].reshape(Kp,ph);Mp-=med(Mp,1)[:,None]
  sv=rv(_sc(ab(Mp-med(Mp,0)).mean(0),max(1,min(3,ph//12))),Kp,.2,4.);u0*=_th(sv,N);uf*=_tf(sv,H)
  if pw and pw==7*ph and N>=4*pw:
   Kw=min(N//pw,36);Mw=zc[N-Kw*pw:].reshape(Kw,7,ph)-med(zc[N-Kw*pw:].reshape(Kw,pw),1)[:,None,None]
   sw2=np.repeat(rv(ab(Mw-med(Mw,0)).mean((0,2)),Kw,.35,2.8),ph);u0*=_th(sw2,N);uf*=_tf(sw2,H)
 wv,cv,ia=max(8,min(48,2*(ph or bd))),cat([[.0],csum(ab(np.diff(r,prepend=r[0])))]),ar(N)
 ew=mn(wv,ia+1);vl=(cv[ia+1]-cv[ia+1-ew])/ew
 vh=.5+.5*clp(vl/(med(vl[min(N-1,wv//2):])+1e-9),.35,2.8)
 sz,mz=_md(zc);q25,q75=Q(zc,[.25,.75]);iqr=q75-q25+1e-9
 lc=.15 if (vm0>=0 and not ua) else .06
 _sh=lambda t1,h1,zv,sp:clp(sp*(1+ep(-h1/(3.*wv))*(vh[t1]-1))*(1+lc*clp(ab(zv-mz)/iqr-1,-.4,1.5)),.2,5.)
 do=np.diff(zc[oi]);s1d=_md(do)[0] if len(do)>=2 else .0
 ls0=(s1d if s1d>1e-9 else .5*max(sz,np.std(zc),1e-6))/sq(max(1.,2-dr))
 lh0,lr,qb,bs=1.,_QZ.copy(),Z((9,len(bt))),[]
 for bi,(hm,to,ho,pz,wb,nd) in enumerate(bt):
  if len(to)>=4:
   s2=_sh(to,ho,pz,u0[to+ho]);bs.append(s2);en=(zi[to+ho]-pz)/s2
   ix=np.argsort(en);xs,ws=en[ix],mx(wb[ix],1e-12);cw=csum(ws)
   qc0=ip(_QS,(cw-.5*ws)/cw[-1],xs);qc0-=qc0[4]
   sb=max(.5*(qc0[7]-qc0[1])/.84162123,.5*(qc0[6]-qc0[2])/.52440051,1e-7)
   be,inf=min(1.,len(to)/30.),1+.65/max(ket,1.5)+.8/max(4.,nd)
   qc=(be*qc0+(1-be)*(_QZ*sb))*inf;qc[4]=.0;qb[:,bi],ls0,lh0=qc,sb*inf,hm
   if sb>1e-9:lr=qc/max(ls0,1e-9)
  else:
   bs.append(ef);qc=lr*(ls0*sq(1+dr*min(4.,max(.0,hm-lh0)/max(lh0,4.))));qc[4]=.0;qb[:,bi]=qc
 qf0=_lp(hg,ba,qb.T).T;qf0[4]=.0
 Qw=Qm=mf+qf0*_sh(tf,hf,mf,uf)
 if p8 and N>=5*p8:
  zs,Kt=zc-lh,min(N//p8,56);K1=Kt//2;ts0=N-(Kt-K1)*p8
  def _pq(e0,kc):
   M8=zs[e0-kc*p8:e0].reshape(kc,p8)
   if p8>=16:Mp=cat([M8[:,-1:],M8,M8[:,:1]],1);M8=cat([Mp[:,:-2],Mp[:,1:-1],Mp[:,2:]])
   return Q(M8,_QS,axis=0)
  qv,qf=_pq(ts0,min(K1,28)),_pq(N,min(N//p8,28))[:,ar(H)%p8]+lf
  wb8,lw,qc2=Z(len(bt)),.0,_QS[:,None]
  for bi,(hm,to,ho,pz,_,_) in enumerate(bt):
   tia=to+ho;m2=tia>=ts0
   if m2.sum()>=6:
    ti=tia[m2];yt2=zi[ti]
    dm,d8=yt2-(pz[m2]+qb[:,bi:bi+1]*bs[bi][m2]),yt2-(qv[:,(ti-N)%p8]+lh[ti])
    lm,l8=mx(qc2*dm,(qc2-1)*dm).mean(),mx(qc2*d8,(qc2-1)*d8).mean()
    sc=(lm-l8)/(max(lm,l8)+1e-12)
    lw=wb8[bi]=(.4*clp((sc+.2)/.2,.0,1.)) if sc<=0 else (.4+.4*clp(sc/.25,.0,1.))
   else:wb8[bi]=lw*(1-dr)
  wf=_lp(hg,ba,wb8);Qw=(1-wf)*Qm+wf*qf
 Ql=sas*np.sinh(clp(Qw,.0,min(18.,max(zc.max()+1.2,zr[oi].max()+.7)))) if ua else Qw
 if N<250 and yc is not None:
  f11=_ht(yc,H,ps,gh)
  if fin(f11).all():Ql=Ql+(.4 if N<=150 else .4*(250.-N)/100.)*(f11-Ql[4])
 out=clp(np.nan_to_num((Ql*gc+gh)*psc,nan=mw,posinf=1e300,neginf=-1e300),-1e300,1e300)
 if v0>=0 and (ua or v0<=.05*max(abs(mw),1e-12)):out=mx(out,.0)
 return A(srt(out,0),float)
