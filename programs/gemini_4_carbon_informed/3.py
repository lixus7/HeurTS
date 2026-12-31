from math import ceil,log2,sqrt,exp,log,log1p,isfinite
import numpy as N
from scipy.optimize import nnls

F64,I64,PI,Z,NA=N.float64,N.int64,N.pi,None,N.nan
X,V,K,P=N.maximum,N.minimum,N.concatenate,N.percentile
U,G,D,R,Q,L=N.isfinite,N.flatnonzero,N.median,N.arange,N.cumsum,N.linalg.solve
A,E,C,W,S,M=N.abs,N.exp,N.clip,N.where,N.sum,N.mean
O,J,B,F,Y=N.zeros,N.ones,N.empty,N.full,N.array
_rf,_ir,_rq=N.fft.rfft,N.fft.irfft,N.fft.rfftfreq
_it,_ls,_ey,_dg=N.interp,N.linspace,N.eye,N.diag
_hs,_vs,_ck,_a,_d=N.hstack,N.vstack,N.column_stack,N.any,N.diff
_so,_ao,_uq,_rn=N.sort,N.argsort,N.unique,N.round
_al,_mx,_mn,_sq,_co,_si=N.all,N.max,N.min,N.sqrt,N.cos,N.sin

MN0,ECP,QS=8192,1e5,R(1.,10.)*.1
_z=Y([.25335,.5244,.84162,1.28155]);ZQ=K([-_z[::-1],[0.],_z])
AN,AR,OC,OS,TS,OF=96,2.5,4,4.,2.5,.1
TC,TT,TM,HN,HK,HR,HE=52,16.,2.,1024,8,.15,.032
WM,DF,DL,DH=3,2.5,1.05,sqrt(2.)
NL,DS,RB,RP=(13,17),120,1.5,1.
BDS,BN,RS=(1,3,8,20,50,130,320,901),260,12.
AD,AT,AK,EC,EM,ET,EX,ES=14,.25,.15,28,5,.4,.8,1.6
PC,PP,VM,VF,VH=4,4.,200,400,.25
VT,HF,HM,HW,HP=(2.,6.,18.,54.,162.,486.),150,250,.4,8.
HA,HB,HPH=(.1,.25,.45,.7,.9),(0.,.1,.25,.5),(.75,.88,.95,.98,1.)

def _nu(v,d=1.):
 try: x=float(v);return x if x>0. and isfinite(x) else d
 except Exception: return d
def _pp(ps,n,c0,cp=6):
 p0=next((p for p in ps if n>=c0*p),0)
 return next((p for p in reversed(ps) if p<=700 and n>=cp*p and p%p0==0),p0) if p0 else 0
def _nm(a,ax,fb=0.):
 m=U(a)
 if _al(m): return D(a,ax)
 c=S(m,ax);cs=X(c,1);s=_so(W(m,a,N.inf),ax);i,j,r=(cs-1)//2,cs//2,R(a.shape[1-ax])
 return W(c>0,.5*(s[i,r]+s[j,r] if ax<1 else s[r,i]+s[r,j]),fb)
def _rs(x):
 if not x.size: return 1e-9
 for u in ((x[::x.size//1536],x) if x.size>3072 else (x,)):
  d=1.4826*D(A(u-D(u)))
  if d>1e-9: return float(d)
 q=P(x,[10.,25.,75.,90.]);return float(.7413*(q[2]-q[1]) if q[2]-q[1]>1e-9 else max(.39*(q[3]-q[0]),.5*N.std(x),1e-9))
def _ta(d):
 if not d.size: return 0.
 a=A(d[::max(1,d.size//1024)]);return float(M(V(a,5.*P(a,90.)+1e-9)))
def _cm(a,r):
 p=a.shape[-1];r=int(min(max(r,0),p//2))
 if r<1 or p<3: return a.copy()
 pd=K([a[...,-r:],a,a[...,:r]],-1);w=2*r+1;c=K([O(pd.shape[:-1]+(1,)),Q(pd,-1)],-1);return (c[...,w:]-c[...,:-w])/w
def _bm(a,w):
 w=int(max(1,w))
 if w<2 or a.size<2: return a.copy()
 c=K(([0.],Q(N.pad(a,((w-1)//2,w//2),"edge"))));return (c[w:]-c[:-w])/w
def _p0(rm,p): d=1.4826*D(A(rm),0);return X(_cm(d,max(1,p//16)),.15*max(D(d),.5*N.std(rm),1e-9)+1e-9)
def _wq(v,w):
 if v.size<=1: return F(9,v[0] if v.size else 0.)
 o=_ao(v);vo,wo=v[o],X(w[o],1e-12);return _it(QS,(Q(wo)-.5*wo)/S(wo),vo)
def _q9(a): s=_so(a,0);x=QS*(s.shape[0]-1);i=x.astype(I64);f=(x-i)[:,Z];return s[i]*(1.-f)+s[V(i+1,s.shape[0]-1)]*f
def _fq(fq,m,n):
 mi=int(round(_nu(m))) if m is not Z else 1;b=("" if fq is Z else str(fq)).strip().split("-")[0].strip()
 i=next((k for k,c in enumerate(b) if not (c.isdigit() or c==".")),len(b))
 mu,u=(_nu(b[:i]) if i else 1.),b[i:].strip().upper();c=u[:1];cs=[mi]*(mi>1)
 ip=lambda t:int(round(t/mu)) if round(t/mu)>1 and abs(t/mu-round(t/mu))<1e-4 else 0
 d={"S":86400.,"T":1440.,"MIN":1440.,"H":24.}
 pd,pw=(ip(d.get(u[:3],d.get(c,0.))) if c in ("S","H") or u=="T" or u[:3]=="MIN" else 0),0
 if c=="S": cs+=[ip(3600.)]
 elif c=="M" or u in ("BM","BME","BMS"): cs+=[ip(12.)]
 elif "Q" in u: cs+=[ip(4.)]
 elif abs(mu-1.)<1e-6: cs+=[7,365] if c=="D" else ([5,260] if c=="B" else ([52] if c=="W" else []));pw=7*(c=="D")
 elif c=="D" and abs(mu-7.)<1e-6: cs+=[52]
 t=(2,4,6,8,12,24,48,96,144,288)
 if pd>1: pw=7*pd;cs+=[pd,pw]
 elif not pw and mi>13 and mi%7<1 and mi//7 in t: pd,pw=mi//7,mi;cs+=[pd]
 elif not pw and not u and mi in t[4:]: pd,pw=mi,7*mi;cs+=[pw]
 pd*=n>=2*pd;pw*=n>=2*pw;ps=sorted({p for p in cs if 2<=p<=n//2})
 return ps,pd,pw,(mi if 2<=mi<=n//2 else (pd or (ps[0] if ps else 1)))
def _cd(a,p):
 k,r=a.size//p,a.size%p;m=a[r:].reshape(k,p);c=D(m,1);d=m-c[:,Z];pm=D(d,0)
 return K([F(r,D(a[:p]) if r else 0.),N.repeat(c,p)]),pm,d-pm[Z]
def _cl(z,ob,ps):
 n,ni,zi=z.size,G(~ob),z.copy()
 if ni.size:
  gm,pi=D(z[ob]),(_pp(ps,n,2) or 1);bl=pi if pi>1 else min(max(7,n//8),n)
  kb,r=n//bl,n%bl;mb=z[r:].reshape(kb,bl);ok,bm=G(_a(U(mb),1)),_nm(mb,1,gm)
  bm=_it(R(kb),ok,bm[ok]) if 0<ok.size<kb else (bm if ok.size else F(kb,gm))
  u=z[:bl];u=u[U(u)];lv=K([F(r,D(u) if r and u.size else bm[0]),N.repeat(bm,bl)])
  pm=_nm((z[r:]-lv[r:]).reshape(kb,pi),0) if pi>1 and kb>1 else O(pi);zi[ni]=lv[ni]+(pm-M(pm))[(ni-n)%pi]
 po,zc=_pp(ps,n,OC),zi.copy()
 if po>1 and n>=OC*po:
  lo,pm,rm=_cd(zi,po);ph=(R(n)-n)%po;rf,sf=zi-lo-pm[ph],_p0(rm,po)[ph];om=A(rf)>OS*sf
  if M(om[ob])<=OF:
   if abs(rf[-1])>2.5*sf[-1]:
    b=rf*(1. if rf[-1]>=0. else -1.)<=2.5*sf;j=int(G(b)[-1]) if _a(b) else -1
    if _a(om[j+1:]) and (n-1-j>1 or (n<80 and abs(rf[-1])<=10.*sf[-1])): om[j+1:]=False
   if _a(om):
    bd=OS*sf[om];zc[om]=lo[om]+pm[ph[om]]+C(rf[om],-bd,bd)
    if ni.size: l2,p2,_=_cd(zc,po);zc[ni]=l2[ni]+p2[ph[ni]]
 elif n>=8:
  lc=_bm(zi,min(7,max(3,n//3)));dv,sg=zi-lc,15.*_rs(_d(zi));om=A(dv)>sg
  if om[-1] and om[-2]: om[-2:]=False
  if _a(om) and M(om)<=OF: zc[om]=lc[om]+C(dv[om],-sg,sg)
 return zi,zc
def _tp(zc,ps,pd,H):
 wk,n=zc.copy(),zc.size;sh,sf,rc,df=O(n),O(H),[],0.
 for p in ps:
  k=min(n//p,TC)
  if k<2: continue
  m=wk[n-k*p:].reshape(k,p);mu=M(m,1);dm=m-mu[:,Z]-(N.gradient(mu)/p)[:,Z]*(R(0.,p)-.5*(p-1))[Z]
  if k>=4: m0=D(dm,0);rd=dm-m0[Z];sc=TS*_p0(rd,p)[Z];dm=m0[Z]+C(rd,-sc,sc)
  dm-=M(dm,1)[:,Z];w=E(-R(k-1,-1,-1,F64)/TT);w/=S(w);w2=S(w*w)
  fr=_rq(p,1.);gf=E(-.5*(2.*PI*fr*(max(1.,.08*pd) if pd>1 and p==7*pd else max(.6,.04*p+.5)))**2)
  gf[0]=0.;hf=1.-gf;hf[0]=0.;mb=F(fr.size,2.);mb[0]=0.;mb[-1]=2-(p%2==0)
  fm=_rf(dm,axis=1);ft=w@fm;fe=ft.real**2+ft.imag**2;fv=X(0.,w@(fm.real**2+fm.imag**2)-fe)*(w2/max(1.-w2,1e-6))
  ws,wd=mb*gf*gf,mb*hf*hf;th=1e-15*p*p;sk=lambda e,r:max(0.,(e-TM*r)/e) if e>th else 0.
  ms,md=sk(ws@fe,ws@fv),sk(wd@fe,wd@fv)
  if ms<=0. and md<=0.: continue
  tp=_ir((ms*gf+md*hf)*ft,n=p);tp-=M(tp);hc,fc=tp[(R(n)-n)%p],tp[R(H)%p]
  wk-=hc;sh+=hc;sf+=fc;rc.append((p,tp));df+=ms*ms*S(ws)+md*md*S(wd)
 return wk,sh,sf,rc,df
def _hp(s): x=_ls(-1.,1.,s.size);s=s-M(s);s-=((x@s)/max(x@x,1e-12))*x;return s-_bm(s,min(max(25,(s.size//5)|1),241))
def _rh(y,t,w,lo,hi,st):
 n,k=y.size,w.size;rb,mp=1e-4*n*_ey(2*k),.8*PI/n;ts=t/n
 def f(v): p=t[:,Z]*v[Z];c,s=_co(p),_si(p);x=_hs([c,s]);a=L(x.T@x+rb,x.T@y);r=y-x@a;return c,s,a,r,r@r
 c,s,a,r,sr=f(w)
 for _ in range(st):
  j=_hs([c,s,ts[:,Z]*(-a[:k][Z]*s+a[k:][Z]*c)]);jj=j.T@j
  o=C(w+C(L(jj+_dg(1e-4*X(_dg(jj),1e-3)),j.T@r)[2*k:]/n,-1.2*PI/n,1.2*PI/n),lo,hi)
  if k>1 and _mn(_d(_so(o)))<mp: break
  u=f(o)
  if u[4]<sr: w,(c,s,a,r,sr)=o,u
 return w,a,r
def _hm(wk,H):
 n,lw=wk.size,min(wk.size,HN);z0=O(n),O(H),0.
 if lw<64: return z0
 u,lt=wk[-lw:],2*lw//3;lo,hi=2.*PI*max(4./lt,2./(lw-lt)),PI-1e-4
 if lo>=hi: return z0
 ut,uv=_hp(u[:lt]),u[lt:]-M(u[lt:]);tt,vv=ut@ut,uv@uv
 nf=1<<int(ceil(log2(max(2*lt,512))));fm=2.*PI*_rq(nf,1.);bv=(fm>=lo)&(fm<=hi)
 if tt<1e-12 or vv<1e-12 or not _a(bv): return z0
 s0=A(_rf(ut,n=nf))
 if 2.*(_mx(s0[bv])**2)/lt<HE*tt: return z0
 t0=.5*(lt-1);tc,tv=R(0.,lt)-t0,R(lt+0.,lw)-t0;rs,om,b2,bm,sl=ut.copy(),[],0.,Z,0;mp=1.2*PI/lt
 for k in range(1,HK+1):
  sp=s0 if k<2 else A(_rf(rs,n=nf));mk=bv.copy()
  for po in om: mk&=A(fm-po)>=mp
  if not _a(mk): break
  pk=int(N.argmax(W(mk,sp,-1.)))
  if sp[pk]<=0.: break
  f0=float(fm[pk])
  if 0<pk<sp.size-1:
   d0=sp[pk-1]-2.*sp[pk]+sp[pk+1]
   if abs(d0)>1e-12: f0=float(C(f0+C(.5*(sp[pk-1]-sp[pk+1])/d0,-.5,.5)*fm[1],lo,hi))
  ov,ab,rs=_rh(ut,tc,Y(om+[f0]),lo,hi,1);om=ov.tolist();pv=tv[:,Z]*ov[Z]
  r2=1.-S((uv-(_co(pv)@ab[:k]+_si(pv)@ab[k:]))**2)/vv
  if r2>b2+1e-4: b2,bm,sl=r2,ov.copy(),0
  else: sl+=1
  if (k==2 and b2<.01 and 1.-rs@rs/tt<.07) or (k>2 and sl>1 and b2<.06) or sl>2: break
 if bm is Z or b2<HR: return z0
 tm=.5*(lw-1);of,af,_=_rh(_hp(u),R(0.,lw)-tm,bm,lo,hi,2);kb=of.size
 am=min(1.,b2/(b2+.05))*N.hypot(af[:kb],af[kb:]);ph,an=N.arctan2(af[kb:],af[:kb]),n-lw+tm
 w=lambda t:_co((t-an)[:,Z]*of[Z]-ph[Z])@am;return w(R(0.,n)),w(R(n+0.,n+H)),3.*kb
def _rr(r,sl,da):
 n,sl=r.size,max(2,int(sl))
 if n<3*sl: return r.copy()
 k,rm=n//sl,n%sl;bm=D(r[rm:].reshape(k,sl),1);b0,wd=D(bm),1.+3.*da*da;lm=RB*wd*_rs(bm)
 bp=K([F(rm,C(D(r[:sl]) if rm else b0,b0-lm,b0+lm)),N.repeat(C(bm,b0-lm,b0+lm),sl)])
 df=r-bp;ps=RP*wd*_rs(df);return bp+C(df,-ps,ps)
def _pr(ws,ha,n,da,ns):
 wv,hv=N.asarray(ws,F64)[Z],N.asarray(ha,F64)[:,Z];rt,en=da+(1.-da)*E(-hv/(DF*wv)),ns*(1.-.5*da)
 nd=Y([1.-(.7 if w==1 else (.35 if w==3 else (.12 if w==9 else 0.)))*en for w in ws])
 return rt*(nd*(1.-(1.-da)*.55*C((3.5*wv[0]/max(n,1.)-.35)/.85,0.,1.)))[Z]
def _vr(r,cv,w0,H):
 n=r.size;ls=[1<<k for k in range(int(log2(max(1,n//5)))+1)]
 if len(ls)<3: return Z,Z
 ve=B(len(ls))
 for i,lv in enumerate(ls):
  ii=R(0,n-2*lv+1,max(1,lv//4,(n-2*lv)//512));d2=(((cv[ii+2*lv]-cv[ii+lv])-(cv[ii+lv]-cv[ii]))/lv)**2
  ve[i]=M(V(d2,9.*P(d2,85.)+1e-12))
 r0=Y([exp(-1./t) for t in ([t for t in VT if t<=.6*n] or [2.])])
 l=Y(ls,F64);l1,o=l[:,Z],1.-r0[Z];q=r0[Z]**l1
 b=_ck([2./l,(2./(l1*l1))*(l1*(1.+r0[Z])/o-r0[Z]*(1.-q)*(3.-q)/(o*o)),(2.*l*l+1.)/(3.*l)])
 sw=1./X(ve,1e-6*_mx(ve)+1e-12)
 try: c,_=nnls(b*sw[:,Z],ve*sw)
 except Exception: c=O(b.shape[1])
 if S(c)<=1e-15: c[0]=max(N.var(r),1e-9)
 w=Y(w0,F64);m,j=w.size,w.size-1;u,v=V(w[:,Z],w[Z]),X(w[:,Z],w[Z])
 cr,rv,ov=c[1:-1],r0[:,Z,Z],(1.-r0)[:,Z,Z];ua,va=u[Z],v[Z];rw=rv**ua
 sd=ua*(1.+rv)/ov-2.*rv*(1.-rw)/(ov*ov)+W(va>ua,rv*(1.-rw)*(1.-rv**(va-ua))/(ov*ov),0.)
 g=c[0]*(1.-1./v)+S(cr[:,Z,Z]*(1.-sd/(ua*va)),0)+c[-1]*((u*u-1.)/(6.*v)+.25*(v-u))
 hg,wg=R(1.,H+1.)[Z],w[:,Z];f=c[0]+.5*c[-1]*(hg+.5*(wg-1.))+S(cr[:,Z,Z]*(1.-(rv**hg[Z])*(1.-rv**wg[Z])/(wg[Z]*ov)),0)
 d=_ey(m,j)-_ey(m,j,k=-1);h=-d.T@g@d;h=.5*(h+h.T)
 th=X.accumulate(V.accumulate(C(L(h+max(1e-8*max(float(N.trace(h)),0.)/max(j,1),1e-11)*_ey(j),d.T@(g[:,-1:]-f)),0.,1.),1),0)
 a=d@th;a[-1]+=1.;return th,_sq(X(2.*S(a*f,0)-S(a*(g@a),0),1e-12))
def _an(z,pd,H):
 n,dc=z.size,min(z.size//pd,84)
 if dc<AD: return O(H),0.,Z,n
 si=n-dc*pd;d=z[si:].reshape(dc,pd);d-=M(d,1)[:,Z];tk=N.take_along_axis
 sc,ml,rd=_rs(d.ravel()),min(28,dc-2),max(1,pd//16);df=[A(d[l:]-d[:-l]) for l in range(1,ml+1)]
 cf=_vs([F((1,pd),sc)]+[M(x,0) for x in df])
 def rc(c): s=_cm(c,rd);return (1.-AK)*s+AK*M(s[1:min(8,ml+1)],0)[Z]+max(1e-4*sc,1e-9)
 def ab(od,na,cr):
  ma=R(1,min(28,od)+1);v=d[od-ma];o=_ao(v,0);vs=tk(v,o,0);ke=min(na,14);dd=R(ke)[Z]+ma[:,Z]
  vm=(ma[:,Z]<=14)|(dd%7==0);mc,r7=cr.shape[0]-1,dd%7;al=W(r7==0,14,7+r7)
  cm=cr[W(dd<=mc,dd,W(al<=mc,al,W(r7==0,7,r7)))];cn=_mn(W(vm[:,:,Z],cm,N.inf),0)[Z]
  q=W(vm[:,:,Z],X(cn,1e-9)/X(cm,1e-9),0.);q*=q;ws=tk(q*q,o[:,Z,:],0);ws/=X(S(ws,0)[Z],1e-12)
  ch=Q(ws,0);wt=X(0.,V(ch,1.-AT)-X(ch-ws,AT));sh=S(wt*vs[:,Z,:],0)/X(S(wt,0),1e-12);sh-=M(sh,1)[:,Z]
  return sh[W(R(na)<14,R(na),7+(R(na)-7)%7)] if na>ke else sh
 s7=ab(dc,(H+pd-1)//pd,rc(cf)).ravel()[:H];bs=max(AD,dc-28);nb=dc-bs
 if nb<3: return s7,.5,Z,n
 b7,b1,st=O((nb,pd)),O((nb,pd)),max(7,(nb+1)//2)
 for dp in range(bs,dc,st):
  we=min(dc,dp+st);nd,cl=we-dp,cf.copy()
  for l in range(1,ml+1):
   i=R(dc-l);kp=((i<dp)|(i>=we))&((i+l<dp)|(i+l>=we))
   if _a(kp): cl[l]=M(df[l-1][kp],0)
  b7[dp-bs:we-bs]=ab(dp,nd,rc(cl));u1=si+dp*pd
  s1=_tp(z[max(0,u1-TC*7*pd):u1],[pd,7*pd],pd,nd*pd)[2].reshape(nd,pd);b1[dp-bs:we-bs]=s1-M(s1,1)[:,Z]
 ga=_ls(0.,1.,9);er=M(A((d[bs:]-b1)[Z]-ga[:,Z,Z]*(b7-b1)[Z]),(1,2))
 i0=int(N.argmin(er));a7=C(.5+(nb/(nb+14.))*(float(ga[i0])-.5),0.,.85)
 return s7,(0. if i0==0 and er[-1]>1.15*er[0] else float(a7)),b7.ravel(),si+bs*pd
def _pc(zc,ps,H):
 n,p=zc.size,_pp(ps,zc.size,PC,8)
 if p<2 or n<PC*p: return J(n),J(H)
 k=min(n//p,TC);ds=_cm(M(A(_cd(zc[n-k*p:],p)[2]),0),max(1,p//24));md=M(ds)
 if md<=1e-12: return J(n),J(H)
 sv=C((k*(ds/md)+PP)/(k+PP),.2,3.5);return sv[(R(n)-n)%p],sv[R(H)%p]
def _ht(y,H,mm):
 n=y.size;p=mm if mm>1 and n>=2*mm else 1;mv=_mn(y);pos=mv>0. and mv>1e-6*D(A(y))+1e-12 and p>1
 ap=lambda x,s:x*s if pos else x+s
 if p>1:
  k=n//p;m=y[n-k*p:].reshape(k,p);cl=D(m,1)[:,Z];rw=m/X(cl,1e-9) if pos else m-cl
  s0=D(rw,0);s0=s0/max(M(s0),1e-9) if pos else s0-M(s0);i0=1. if pos else 0.
  g2,e2=M((s0-i0)**2),M((1.4826*D(A(rw-s0[Z]),0))**2)*1.57/k
  sh=max(0.,(g2-1.5*e2)/g2) if g2>1e-15 else 0.;sv=C(1.+sh*(s0-1.),.2,5.) if pos else sh*s0
  if pos: sv/=M(sv)
  s1,s2=sv[(R(n)-n)%p],sv[R(H)%p]
 else: s1,s2=O(n),O(H)
 yd=y/s1 if pos else y-s1;al,bg,ph=[x.ravel() for x in N.meshgrid(HA,HB,HPH)];bt,mc=al*bg,al.size
 ki=min(max(2,p if p>1 else 3),max(2,n//2));hk=max(1,ki//2);l0,bm=D(yd[:hk]),(2.*_rs(_d(yd)) if n>2 else 0.)
 b0=C(.5*(D(yd[hk:ki])-l0)/max(1.,ki-hk),-bm,bm) if n>3 else 0.;lv,bv,lh,bh=F(mc,l0),F(mc,b0),B((n,mc)),B((n,mc))
 for t in range(n): yh=lv+ph*bv;e=yd[t]-yh;lv,bv=yh+al*e,ph*bv+bt*e;lh[t],bh[t]=lv,bv
 ps=lambda h:W(1.-ph>1e-7,ph*(1.-ph**h[:,Z])/X(1.-ph,1e-7),h[:,Z])
 ts=max(0,min(n-2,n//4));hm=max(1,min(H,n-1-ts));hv=_uq(_rn(_ls(1,hm,min(10,hm))).astype(I64))
 pv,ea,ca,be=ps(hv.astype(F64)),O(mc),0,[]
 for i,h in enumerate(hv):
  ti=R(ts,n-h);ae=A(y[ti+h,Z]-ap(lh[ti]+pv[i][Z]*bh[ti],s1[ti+h,Z]));ea+=S(ae,0);ca+=ti.size;be.append(D(ae,1))
 me=ea/ca;mn=_mn(me);w=(1./X(me/mn,1.)**HP) if mn>1e-12 else (me<=1e-12).astype(F64);w/=S(w)
 return ap((lh[-1][Z]+ps(R(1.,H+1.))*bh[-1][Z])@w,s2),max(1.4826*D(K(be)),1e-9)
def _fo(o,ps,zf,fb):
 if zf: o=X(o,0.)
 for s in ps: o=C(o,-1e154,1e154)*s if s>1. else o*s
 if not _al(U(o)): o=W(U(o),o,fb)
 return N.ascontiguousarray(X.accumulate(C(o,-1e304,1e304),0),dtype=F64)

def predict(y,H,m,freq):
 H=int(H)
 if H<=0: return O((9,0),F64)
 yr=N.asarray(y,F64).ravel()[-MN0:].copy();n,ob=yr.size,U(yr);no=int(S(ob))
 if no==0: return O((9,H),F64)
 f0=yr[ob]
 if no==1: return F((9,H),float(C(f0[0],-1e304,1e304)),F64)
 ma=float(_mx(A(f0)))
 if ma==0.: return O((9,H),F64)
 m0,p0=(float(C(D(f0),-1e304,1e304)) if ma>1e80 or ma<1e-80 else 0.),[]
 while ma>1e80: yr=W(ob,yr*1e-150,NA);p0+=[1e150];ma*=1e-150
 while 0.<ma<1e-80: yr=W(ob,yr*1e150,NA);p0+=[1e-150];ma*=1e150
 fv=yr[ob];qs=P(fv,[2.,10.,25.,50.,75.,90.,98.]);d0=qs[3]
 if not p0: m0=float(C(d0,-1e304,1e304))
 s0=next((qs[6-i]-qs[i] for i in (2,1,0) if qs[6-i]>qs[i]),0.)
 if s0<=0.:
  nz=A(fv-d0);nz=nz[nz>0.]
  if not nz.size: return _fo(F((9,H),d0),p0,False,m0)
  s0=D(nz)
 mv=_mn(fv);nn=mv>=0.;zf=bool(nn and mv==0. and S(fv==0.)>=2)
 gh,gc,ca=(d0,s0,False) if abs(d0)/s0>1e6 else (0.,s0,nn)
 mc=(d0-gh)/gc;ys=W(ob,C((yr-gh)/gc,0. if gh==0. and nn else mc-ECP,mc+ECP),NA)
 ps,pd,pw,mm=_fq(freq,m,n);pm0=pd or (mm if mm>1 else 0);sv,ua,ac=ys[ob],False,1.
 if ca and no>=AN:
  q5,ms,q9=P(sv,[5.,50.,95.]);po=sv[sv>1e-3]
  if q9>AR*max(q5,0.) and po.size>=4:
   p1,p5,p9=P(po,[10.,50.,95.])
   if p9>1.2*p1: ac,ua=max(ms if ms>1e-3 else p5,.2*M(sv),.15),True
 zi,zc=_cl(W(ob,N.arcsinh(ys/ac),NA) if ua else ys.copy(),ob,ps)
 wk,sh,sf,tr,di=_tp(zc,ps,pd,H);hh,hf,dh=_hm(wk,H);r,dft=wk-hh,di+dh
 if n<6: da,ns=.7,.25
 else:
  ld=min(max(1,int(round(.75*H))),(n-2)//2)
  da=float(C((_ta(r[2*ld:]-r[:-2*ld])/max(_ta(r[ld:]-r[:-ld]),1e-12)-DL)/(DH-DL),0.,1.))
  if n<DS: da+=min(.75,max(0.,(DS-n)/100.))*(1.-da)
  l1,l2=min(NL[0],n-2),min(NL[1],n-2)
  ns=float(C(((2.*_ta(r[1:]-r[:-1])/max(_ta(r[l1:]-r[:-l1])+_ta(r[l2:]-r[:-l2]),1e-12))**2-.08)/.92,0.,1.))
 sg=pm0 or min(7,max(2,n//8));cr,cb=K(([0.],Q(r))),K(([0.],Q(_rr(r,sg,da))));wa,wv=[1],3
 while wv<n/1.8: wa+=[wv];wv*=WM
 if n>wa[-1]: wa+=[n]
 jc,lt=len(wa)-1,R(1,n+1);ml=B((n,len(wa)))
 for i,w in enumerate(wa): we,cs=V(w,lt),(cr if w<=sg else cb);ml[:,i]=(cs[lt]-cs[lt-we])/we
 ba,dv=ml[:,-1],ml[:,:-1]-ml[:,1:]
 ok=lambda p:p if p>1 and n>=3*p else 0;p1=ok(pd) or ok(mm);p2=(ok(pw) if pw!=p1 else 0) or ok(2*p1)
 if p1>1 and p2>1 and p1>p2: p1,p2=p2,p1
 nx=(p1>1)+(p2>1);nf=jc+nx;pl=pm0 or 1
 def bx(ta,ha):
  cl,q=[dv[ta]],(p1 if p1>1 else p2)
  for pf in (p1,p2):
   if pf>1:
    g=ta>=pf-1;ts=W(g,ta,pf-1);ix=W(g,ts-(pf-ha%pf)%pf,0);e=ts+1 if pf==p1 else V(ts+1,X(q,ix+q//2+1))
    cl+=[W(g,r[ix]-(cr[e]-cr[e-q])/q,0.)[:,Z]]
  return _hs(cl) if len(cl)>1 else cl[0]
 th,ks=_vr(r,.5*(cr+cb),wa,H) if n>VM else (Z,Z);r0=float(C((n-VM)/(VF-VM),0.,1.)) if th is not Z else 0.
 s7,a7,h7,t7=_an(zc-hh,pd,H) if pd>1 and pw==7*pd and n>=AD*pd else (O(H),0.,Z,n)
 ch,cf=_pc(zc,ps,H);wv=min(max(16,2*pl),max(16,n//3));cv=K(([0.],Q(A(_d(r,prepend=r[0])))));we=V(wv,lt)
 vl=(cv[lt]-cv[lt-we])/we;vr=C(.6*(vl/max(D(vl[::max(1,n//1024)]),1e-9))+.4,.45,2.4)
 zp=P(zc,[5.,50.,95.,99.5]) if ua else Z;lp,ul=max(float(zp[1] if ua else D(X(zc[::max(1,n//1024)],0.))),1e-6),(nn and not ua)
 cc=lambda sp,vo,hv,pv:sp*(1.+(vo-1.)*E(-hv/max(2.*wv,24.)))*(C(.7+.3*X(pv,0.)/lp,.5,2.) if ul else 1.)
 s2=max(_rs(_d(r))/DH,.35*_rs(r),1e-9);idf=min(1.35,sqrt((n+4.)/max(n-dft,.5*n)))
 tm=max(2,min(n//5,16));bs=[(lo,min(H,hi-1)) for lo,hi in zip(BDS[:-1],BDS[1:]) if lo<=H] or [(1,H)]
 if bs[-1][1]<H: bs[-1]=(bs[-1][0],H)
 if len(bs)>1 and bs[-1][1]<=bs[-1][0]: bs[-2]=(bs[-2][0],bs[-1][1]);bs.pop()
 bc,bt=len(bs),Y([sqrt(lo*hi) for lo,hi in bs]);db,nt,v0=O((bc,nf)),O(bc,I64),max(N.var(r),1e-9)
 qb,vb,bc0=O((bc,9)),O(bc,bool),[]
 for bi,(lo,hi) in enumerate(bs):
  he,hc=min(hi,n-1-tm),bt[bi];qp=ZQ*s2*((1.+.35*da*log1p(hc)) if ua else _sq((1.-da)*min(hc,4.)+da*hc))
  if he<lo: qb[bi]=qp;bc0.append(Z);continue
  hv=_uq(_rn(_ls(lo,he,min(6,he-lo+1))).astype(I64));ph,tl,hl=max(45,(BN+hv.size-1)//hv.size+12),[],[]
  sp=lambda m:_uq((m-1-_rn((m-1)*(_ls(0.,1.,ph)**1.45))).astype(I64))
  for h0 in hv:
   c0=n-tm-int(h0)
   if no==n: ix=tm+(sp(c0) if c0>ph else R(c0))
   else: ct=R(tm,n-h0);ct=ct[ob[ct+h0]] if S(ob[ct+h0])>=8 else ct;ix=ct[sp(ct.size)] if ct.size>ph else ct
   tl.append(ix);hl.append(F(ix.size,int(h0),I64))
  ta,ha=K(tl),K(hl);nt[bi]=ta.size
  if ta.size<4: qb[bi]=qp;bc0.append(Z);continue
  bb,xb,pr,dt=ba[ta],bx(ta,ha),_pr(wa[:-1],ha,n,da,ns),O(nf);ni=max(1.,(n-tm)/max(hc,1.))
  if ta.size>=10:
   dy=(r[ta+ha]-bb)-S(pr*xb[:,:jc],1);wb=E(-(n-1-(ta+ha))/max(.45*n,10.));wb/=S(wb)
   for ir in range(3):
    if ir: rs0=A(dy-xb@dt);we=wb/X(rs0,max(.35*float(we@rs0),1e-6));we/=S(we)
    else: we=wb
    xw=xb*we[:,Z];gm=xw.T@xb;dt=L(gm+_dg(((RS/ni)+.08)*X(_dg(gm),.05*v0+1e-9)),xw.T@dy)
   pm=_pr(wa[:-1],[hc],n,da,ns)[0];dt[:jc]=C(pm+dt[:jc],-.15,1.3)-pm
   if nx: dt[jc:]=C(dt[jc:],-.5,.85)
   db[bi]=dt
  l0=bb+S(C(pr+dt[Z,:jc],-.15,1.3)*xb[:,:jc],1)
  if th is not Z: l0=l0+r0*(ha/(ha+VH*n))*(bb+S(th[:,ha-1].T*xb[:,:jc],1)-l0)
  tg=ta+ha;pb=sh[tg]+hh[tg]+l0+(xb[:,jc:]@dt[jc:] if nx else 0.)
  if a7>0. and h7 is not Z:
   i7=tg>=t7
   if _a(i7): pb[i7]=(1.-a7)*pb[i7]+a7*(h7[tg[i7]-t7]+hh[tg[i7]]+l0[i7])
  st=cc(ch[tg],vr[ta],ha.astype(F64),pb);en=(zi[tg]-pb)/X(st,1e-9)
  wb=E(-(n-1-tg)/max(.5*n,10.));qe=_wq(en,wb);qe=(qe-qe[4])*idf*min(1.28,1.+1.2/max(ni,1.5))
  we=(ta.size/(ta.size+10.))*min(1.,ni/2.5);qb[bi]=we*qe+(1.-we)*qp;vb[bi]=ta.size>=12 and ni>=1.8;bc0.append((tg,pb,st))
 hs=R(1.,H+1.);lh,lc=N.log(hs),N.log(bt);ib=lambda a:F(H,a[0]) if bc==1 else _it(lh,lc,a)
 df=_ck([ib(db[:,i]) for i in range(nf)]);xf=bx(F(H,n-1,I64),R(1,H+1,dtype=I64))
 lb=ba[n-1]+S(C(_pr(wa[:-1],hs,n,da,ns)+df[:,:jc],-.15,1.3)*xf[:,:jc],1);sa=S(df[:,jc:]*xf[:,jc:],1) if nx else O(H)
 if th is not Z: dl=ba[n-1]+S(th.T*xf[:,:jc],1)-lb;lf=lb+r0*(hs/(hs+VH*n))*(_bm(dl,pl) if pl>1 else dl)
 else: lf=lb
 md=(1.-a7)*(sf+hf+lf+sa)+a7*(s7+hf+lf) if a7>0. else sf+hf+lf+sa
 if _a(vb):
  lv=int(G(vb)[-1]);hv=bt[lv];ki=lambda h:ks[min(H-1,max(0,int(round(h))-1))]
  for bi in range(lv+1,bc):
   hc,tb=bt[bi],int(nt[bi]);w0=(tb/(tb+25.))*.35 if tb else 0.
   if ks is not Z: kr=ki(hc)/max(ki(hv),1e-9);rf=1.+.45*max(0.,log(max(kr,1.))) if ua else min(kr,3.5)
   else: rf=1.+.35*da*log1p((hc-hv)/max(hv,1.)) if ua else min(3.5,_sq(1.-da+da*hc/max(hv,1.)))
   qb[bi]=w0*qb[bi]+(1.-w0)*qb[lv]*max(1.,rf)
 if da>.3: qb[:,:4]=V.accumulate(qb[:,:4],0);qb[:,5:]=X.accumulate(qb[:,5:],0)
 qf=_vs([ib(qb[:,i]) for i in range(9)]);qf[4]=0.;sz=qf*cc(cf,vr[-1],hs,md)[Z]
 if ua: zs=max((zp[2]-zp[0])+.45*da,.8);sz=C(sz,-zs,zs)
 qm=md[Z]+sz
 if pm0>1 and n//pm0>=EM:
  l8,f8=hh.copy(),hf.copy()
  for pr,tp in tr:
   if pr>pm0: l8+=tp[(R(n)-n)%pr];f8+=tp[R(H)%pr]
  za,k8,nb=zi-l8,min(n//pm0,EC),pm0>=16;et=lambda mc:_q9(K([N.roll(mc,1,1),mc,N.roll(mc,-1,1)],0) if nb else mc)
  qe0=et(za[n-k8*pm0:].reshape(k8,pm0))[:,R(H)%pm0]+f8[Z];kv=min(n//pm0,max(EC,10));k1=kv//2;ts=n-(kv-k1)*pm0
  t1=et(za[ts-k1*pm0:ts].reshape(k1,pm0));w8,tc=F(bc,NA),QS[:,Z]
  for bi in range(bc):
   if bc0[bi] is Z: continue
   tg,pb,st=bc0[bi];i2=(tg>=ts)&ob[tg]
   if S(i2)<8: continue
   t2=tg[i2];yt=zi[t2][Z];dm=yt-(pb[i2][Z]+qb[bi][:,Z]*st[i2][Z]);de=yt-(t1[:,(t2-n)%pm0]+l8[t2][Z])
   lm,le=M(X(tc*dm,(tc-1.)*dm)),M(X(tc*de,(tc-1.)*de));w8[bi]=C(ET+ES*(lm-le)/max(lm,1e-12),0.,EX)
  fi=G(U(w8))
  if fi.size:
   w8[:fi[0]]=.5*w8[fi[0]]
   for i in range(fi[0]+1,bc):
    if not U(w8[i]): w8[i]=w8[i-1]*(1.-.5*da)
  else: w8[:]=.5*ET*(1.-da)
  wf=ib(w8);qz=(1.-wf[Z])*qm+wf[Z]*qe0
 else: qz=qm
 if ua: zk=max(1.8,zp[3]+.35+.4*da);qc=C(qz,-1.5 if zf else -zk,zk);qs0=ac*(N.sinh(qc)+N.cosh(zk)*X(0.,qz-zk))
 else: qs0=qz.copy()
 if n<HM:
  w1=HW*C((HM-n)/(HM-HF),0.,1.)
  if w1>0.:
   fh,s1=_ht(ac*N.sinh(C(zc,-20.,20.)) if ua else zc,H,mm);qs0+=w1*(fh[Z]-qs0[4:5])
   if n<36: ws=.35*(36.-n)/36.;qs0=qs0[4:5]+(1.-ws)*(qs0-qs0[4:5])+ws*ZQ[:,Z]*s1*_sq(1.+.25*da*(hs[Z]-1.))
 return _fo(qs0*gc+gh,p0,zf,m0)
