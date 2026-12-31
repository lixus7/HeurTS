from math import ceil,exp,floor,log,pi,sqrt as sq
import numpy as np
from scipy.optimize import nnls

F,N,E2=np.float64,None,1e-12
TAUS=np.linspace(.1,.9,9)
ZG=np.array([-1.28155,-.84162,-.5244,-.25335,0,.25335,.5244,.84162,1.28155],F)
HALF=np.array([.5])
AR,MN,MD,AB,CL,WH=np.arange,np.mean,np.median,np.abs,np.clip,np.where
MX,MI,Z,E,CC,ON=np.maximum,np.minimum,np.zeros,np.empty,np.concatenate,np.ones
SOL,LAE,AC,AS,FL,SM=np.linalg.solve,np.linalg.LinAlgError,np.ascontiguousarray,np.asarray,np.full,np.sum
IP,FN,DF,IF,CS,RL,LS,UQ,EX=np.interp,np.flatnonzero,np.diff,np.isfinite,np.column_stack,np.roll,np.linspace,np.unique,np.exp

def _cs0(x):
 c=E(x.size+1);c[0]=0;np.cumsum(x,out=c[1:]);return c

def _tm(cs,i,w):
 e=i+1;s=MX(0,e-w);return(cs[e]-cs[s])/(e-s)

def _mad(x,ax=N):return 1.4826*MD(AB(x),ax)

def _csm(a,r):
 s=a.shape[-1]
 if r<=0 or s<3:return a
 r=min(int(r),(s-1)//2);p=CC((a[...,-r:],a,a[...,:r]),-1)
 c=np.cumsum(p,-1);w=2*r+1;o=c[...,w-1:].copy();o[...,1:]-=c[...,:-w];return o/w

def _sm(a,k,d=12):
 s=a.shape[-1];return _csm(a,max(1,min(k,s//d))) if s>=6 else a

def _ma(x,w):
 n=x.size;w=min(n if n&1 else n-1,max(3,int(w)|1))
 if w<3 or n<3:return x.copy()
 h=w//2;c=_cs0(np.pad(x,(h,h),"edge"));return(c[w:]-c[:-w])/w

def _q1d(x,qs):
 s=np.sort(x);p=qs*(s.size-1);lo=np.floor(p).astype(int);hi=MI(lo+1,s.size-1);f=p-lo
 return s[lo]*(1-f)+s[hi]*f

def _mq(a,m,qs):
 if m is N:s,cnt=np.sort(a,1),FL(a.shape[0],a.shape[1],int)
 else:cnt,s=m.sum(1),np.sort(WH(m,a,np.inf),1)
 cs=MX(cnt,1);p=qs[:,N]*(cs[N,:]-1);lo=np.floor(p).astype(int);hi=MI(lo+1,cs[N,:]-1);f=p-lo;r=AR(a.shape[0])[N,:]
 return s[r,lo]*(1-f)+s[r,hi]*f,cnt>0

def _periods(n,m,f):
 s=("" if f is N else str(f)).strip().upper().split("-")[0];i=0
 while i<len(s) and s[i].isdigit():i+=1
 k=int(s[:i]) if i else 1;u="".join(c for c in s[i:] if c.isalpha());h=d=w=y=N
 if k>0:
  g=lambda a,b:a//k if a%k==0 and a//k>=b else N
  if u[:1]=="S" and u!="SM":h,d=g(3600,2),g(86400,2)
  elif u=="T" or u.startswith("MIN"):h,d=g(60,6),g(1440,2)
  elif u[:1]=="H":d=g(24,2)
  elif k==1:
   t=(5,260) if u=="B" else{"D":(7,365),"W":(N,52),"M":(N,12),"Q":(N,4)}.get(u[:1])
   if t:w,y=t
  if d and not w:w=7*d
 mi=int(m) if m and IF(m) and m>=2 else 1;cs=[]
 for p in(mi,d,w,h,y):
  if p and 2<=p<=n//2 and p not in cs:cs.append(int(p))
 cs=sorted(cs[:3]);pm=d if d in cs else(mi if mi in cs else(cs[0] if cs else 1))
 return cs,pm,(d if d in cs else N),(w if w in cs else N)

def _impute(z,obs,p):
 if obs.all():return z.copy()
 n=z.size;vi=FN(obs)
 if p>=2 and n>=2*p:
  k=n//p;rem=n-k*p;mat,om=z[rem:].reshape(k,p),obs[rem:].reshape(k,p)
  cm,ok=_mq(mat,om,HALF);cm=cm[0]
  cm=IP(AR(k),FN(ok),cm[ok]) if ok.any() else FL(k,MD(z[obs]))
  pm,okp=_mq(AC((mat-cm[:,N]).T),AC(om.T),HALF);pm=WH(okp,pm[0],0.);pm-=pm.mean();ph=(AR(n)-n)%p
  return WH(obs,z,IP(AR(n),vi,z[obs]-pm[ph[obs]])+pm[ph])
 return IP(AR(n),vi,z[obs])

def _winsor(z,p):
 n=z.size
 if p<2 or n<4*p:
  if n>=8:
   a,b,c=z[:-2],z[1:-1],z[2:];m3=MX(MI(a,b),MI(MX(a,b),c));sd=_mad(DF(z))
   if sd>E2:
    d3,bd=b-m3,12*sd;an=AB(d3)>bd
    if an.any() and MN(an)<.05:o=z.copy();o[1:-1]=WH(an,m3+CL(d3,-bd,bd),b);return o
  return z.copy()
 k=n//p;rem=n-k*p;mat=z[rem:].reshape(k,p);cm=MD(mat,1);r=mat-cm[:,N];pm=MD(r,0);e=r-pm[N,:]
 mp=_sm(_mad(e,0),3);gs=_mad(e)
 if gs<=E2:gs=e.std()
 if gs<=E2:return z.copy()
 sp=MX(mp,.25*gs);cf=E(n)
 if rem:cf[:rem]=cm[0]
 cf[rem:]=cm.repeat(p);ph=(AR(n)-n)%p;ef=z-cf-pm[ph];bd=4*sp[ph];an=AB(ef)>bd
 if MN(an)>.1:return z.copy()
 if an[-1] or(n>=3 and an[-3:].sum()>=2):
  gap=0
  for t in range(n-1,max(-1,n-1-2*p),-1):
   if an[t]:an[t],gap=False,0
   else:
    gap+=1
    if gap>2:break
 return WH(an,cf+pm[ph]+CL(ef,-bd,bd),z)

def _templates(z,ps,H):
 n=z.size;r=z.copy();st,sf=Z(n),Z(H);tp,km=[],1e9;ih,iu=AR(n),AR(H)
 for p in ps:
  ka=n//p
  if ka<2:continue
  k=min(ka,48);mat=r[n-k*p:].reshape(k,p);cm=MN(mat,1);sl=E(k)
  if k==2:sl[:]=cm[1]-cm[0]
  else:sl[0],sl[-1],sl[1:-1]=cm[1]-cm[0],cm[-1]-cm[-2],.5*(cm[2:]-cm[:-2])
  d=mat-(cm[:,N]+sl[:,N]*((AR(p)-.5*(p-1))/p)[N,:])
  if k>=4:
   pm=MD(d,0);rd=d-pm[N,:];gs=_mad(rd)
   if gs>E2:sp=_sm(MX(_mad(rd,0),.25*gs),2);d=pm[N,:]+CL(rd,-2.5*sp[N,:],2.5*sp[N,:]);d-=MN(d,1)[:,N]
  w=EX(-(k-1-AR(k))/max(6.,min(20.,.5*k)));w/=w.sum();ke=1./float(w@w);den=max(1-1/ke,1e-6)
  def _shk(dc):
   tr=w@dc;tr-=tr.mean();en=MN(tr*tr)
   if en<=E2:return Z(p)
   ev=MN((w@((dc-tr[N,:])**2))/den)/ke;return max(0.,(en-2*ev)/(en+E2))*tr
  ts=_shk(ds)+_shk(d-ds) if p>=8 and(ds:=_sm(d,6,8)) is not N else _shk(d)
  ts-=ts.mean()
  if AB(ts).max()>E2:s0=ts[(ih-n)%p];r-=s0;st+=s0;sf+=ts[iu%p];tp.append((p,ts,ke));km=min(km,ke)
 return st,sf,r,tp,(km if tp else 1e9)

def _sinusoids(r,H):
 n=r.size;z0=(Z(n),Z(H))
 if n<48:return z0
 ll=min(n,1024);rt=r[n-ll:];nt=(2*ll)//3;nv=ll-nt;ws=min(max(21,(nt//3)|1),199)
 dt=lambda v,w:(u:=v-_ma(v,w))-u.mean()
 xt,xv=dt(rt[:nt],ws),dt(rt[nt:],min(ws,max(9,(nv//2)|1)));vt,vv=MN(xt*xt),MN(xv*xv)
 if vt<=E2 or vv<=E2:return z0
 nf=1<<(max(256,2*nt)-1).bit_length();fl,fh=max(2.5/nt,1/ws),.48
 lo,hi=max(1,ceil(fl*nf)),min(nf//2-1,floor(fh*nf))
 if hi<=lo:return z0
 w2,CO,SN=2*pi,np.cos,np.sin
 ev=lambda t,f,cf:CO(w2*t[:,N]*AS(f)+np.arctan2(-cf[1::2],cf[::2]))@np.hypot(cf[::2],cf[1::2])
 def _sw(tc,fr,M,x,ps=1):
  k,ml=len(fr),tc.size
  def _sl():
   G=M.T@M;G.flat[::2*k+1]+=1e-5*ml
   try:cf=SOL(G,M.T@x)
   except LAE:cf=Z(2*k)
   return cf,M@cf
  cf,fit=_sl()
  for _ in range(ps):
   for j in range(k):
    c0,s0,aj,bj=M[:,2*j],M[:,2*j+1],cf[2*j],cf[2*j+1];yj=x-fit+aj*c0+bj*s0;e=x-fit;bs=e@e
    for _ in range(2 if j==k-1 or ps>1 else 1):
     J=CS((c0,s0,tc*(bj*c0-aj*s0)));Hm=J.T@J;Hm[2,2]*=1+1e-6;Hm.flat[::4]+=1e-6
     try:s2=float(SOL(Hm,J.T@e)[2])
     except LAE:break
     fc=max(fl,min(fh,fr[j]+max(-.4/ml,min(.4/ml,s2/w2))))
     if abs(fc-fr[j])<=E2:break
     ag=w2*fc*tc;cn,sn=CO(ag),SN(ag);cc,ss,cs=cn@cn+1e-8,sn@sn+1e-8,cn@sn;d2=cc*ss-cs*cs
     if d2<=E2:break
     yc,ys=yj@cn,yj@sn;an,bn=(ss*yc-cs*ys)/d2,(cc*ys-cs*yc)/d2;en=yj-an*cn-bn*sn;sse=en@en
     if sse<bs-E2:fr[j],c0,s0,aj,bj,e,bs=fc,cn,sn,an,bn,en,sse;M[:,2*j],M[:,2*j+1],cf[2*j],cf[2*j+1],fit=cn,sn,an,bn,x-en
     else:break
   cf,fit=_sl()
  return cf,fit
 tt=AR(nt)-.5*(nt-1);tv=AR(nt,ll)-.5*(nt-1);kx=min(10,max(2,nt//24));M=E((nt,2*kx))
 fr,rs,b2,bf,ni=[],xt.copy(),-1e9,[],0;pg=max(.03,3.5*log(nt)/nt)
 for k in range(1,kx+1):
  sp=AB(np.fft.rfft(rs,n=nf));pk=lo+int(np.argmax(sp[lo:hi+1]))
  if k==1 and 2*(sp[pk]**2)/(nt*nt*vt+E2)<pg:break
  dl=0.
  if lo<pk<hi:
   s0,s1,s2=sp[pk-1],sp[pk],sp[pk+1];dn=s0-2*s1+s2
   if abs(dn)>E2:dl=max(-.5,min(.5,.5*(s0-s2)/dn))
  f0=max(fl,min(fh,(pk+dl)/nf));fr.append(f0);ag=w2*f0*tt;M[:,2*k-2],M[:,2*k-1]=CO(ag),SN(ag)
  cf,ft=_sw(tt,fr,M[:,:2*k],xt,1);rs=xt-ft;r2=1-MN((xv-ev(tv,fr,cf))**2)/(vv+E2)
  if r2>b2+1e-4:b2,bf,ni=r2,list(fr),0
  else:ni+=1
  if(k==2 and b2<.04)or ni>=2:break
 if b2<.15 or not bf:return z0
 xf=dt(rt,ws);vf=xf.var()
 if vf<=E2:return z0
 tf=AR(ll)-.5*(ll-1);ag=w2*tf[:,N]*AS(bf);Mf=E((ll,2*len(bf)));Mf[:,::2],Mf[:,1::2]=CO(ag),SN(ag)
 cf,ff=_sw(tf,bf,Mf,xf,2)
 if ff.var()>1.25*vf+E2 or not IF(cf).all():return z0
 return ev(AR(n)-(n-ll)-.5*(ll-1),bf,cf),ev(AR(ll,ll+H)-.5*(ll-1),bf,cf)

def _robulong(r,wc,dp):
 n=r.size
 if n<20:return r.copy()
 kb,kp=1.5+2.5*dp,1+1.5*dp
 if wc>=2 and n//wc>=4:
  nb=n//wc;rem=n-nb*wc;bm=MD(r[rem:].reshape(nb,wc),1);gm=MD(bm);bs=_mad(bm-gm)
  if bs>E2:bm=CL(bm,gm-kb*bs,gm+kb*bs)
  slow=IP(AR(n),rem+(AR(nb)+.5)*wc,bm);ep=r-slow;em=MD(ep);ps=_mad(ep-em)
  return slow+CL(ep,em-kp*ps,em+kp*ps) if ps>E2 else r.copy()
 gm=MD(r);gs=_mad(r-gm);return gm+CL(r-gm,-kb*gs,kb*gs) if gs>E2 else r.copy()

def _vario(rv,ws,mul,H,n):
 if n<200:return N
 cs=_cs0(rv);ls,ve,lb=[],[],1
 while lb<=n//5 and 2*lb<=n-2:
  ix=AR(0,n-2*lb+1,max(1,(n-2*lb)//384));ls.append(lb)
  ve.append(.5*MN(((cs[ix+2*lb]-2*cs[ix+lb]+cs[ix])/lb)**2));lb*=2
 if len(ls)<3:return N
 la,va=AS(ls,F),AS(ve,F)
 if va.max()<=E2:return N
 rh=EX(-1/AS([1.5,5,18,65,240,900],F));am=E((la.size,8));am[:,0]=1/la
 S=lambda L,r:(L*(1-r*r)-2*r*(1-r**L))/(1-r)**2;L,R=la[:,N],rh[N,:]
 am[:,1:7]=(S(L,R)-R*((1-R**L)/(1-R))**2)/L**2;am[:,7]=(2*la*la+1)/(6*la)
 wr=1/(va+1e-4*MN(va)+E2);A=am*wr[:,N];b=va*wr;ep=1e-6*sq(MN(A*A)+E2)
 try:c=nnls(CC((A,ep*np.eye(8))),CC((b,Z(8))))[0]
 except Exception:return N
 if c.sum()<=E2:return N
 wa=AS(ws,F);mw=wa.size;wi,wj=MI(wa[:,N],wa[N,:]),MX(wa[:,N],wa[N,:]);hs=AR(1.,H+1);gm,gf=Z((mw,mw)),Z((mw,H))
 if c[0]>1e-15:gm+=c[0]*(1/wi-1/wj);gf+=c[0]*(1+1/wa[:,N])
 for k,r in enumerate(rh):
  ck=c[1+k]
  if ck<=1e-15:continue
  om=1-r;vw=S(wa,r)/wa**2;cij=(S(wi,r)+r*(1-r**wi)*(1-r**(wj-wi))/om**2)/(wi*wj)
  gm+=ck*(vw[:,N]+vw[N,:]-2*cij);gf+=ck*(vw[:,N]+1-2*(r**hs[N,:])*((1-r**wa)/(wa*om))[:,N])
 if c[7]>1e-15:
  cij=(wi-1)*(3*wj-wi-1)/(6*wj);cii=(wa-1)*(2*wa-1)/(6*wa)
  gm+=c[7]*(cii[:,N]+cii[N,:]-2*cij);gf+=c[7]*(cii[:,N]+hs[N,:])
 gm=.5*(gm+gm.T);np.fill_diagonal(gm,0);np.fill_diagonal(gm,-1e-6*(MN(gm)+E2))
 km=Z((mw+1,mw+1));km[:mw,:mw]=gm;km[:mw,mw],km[mw,:mw]=-1,1;rhs=E((mw+1,H));rhs[:mw],rhs[mw]=gf,1
 try:aw=SOL(km,rhs)[:mw]
 except LAE:return N
 return mul@aw if IF(aw).all() and AB(aw).max()<=25 else N

def _daysim(zc,obs,pd,pw,tp,H):
 if pd is N or pw!=7*pd or zc.size//pd<14:return N
 du=min(zc.size//pd,84);rem=zc.size-du*pd;yd,od=zc[rem:].reshape(du,pd),obs[rem:].reshape(du,pd)
 sh=yd-MN(yd,1)[:,N];df=[AB(sh[g:]-sh[:-g]) for g in range(1,8)]
 def _ct(ex=N):
  t=E((7,pd))
  for g in range(1,8):
   dm=df[g-1];st,nt=dm.sum(0),dm.shape[0]
   if ex is not N:
    lo,ii=ex*7,AR(g,du);b=((ii>=lo)&(ii<lo+7))|(((ii-g)>=lo)&((ii-g)<lo+7));cb=int(b.sum())
    if nt-cb>=2:st,nt=st-dm[b].sum(0),nt-cb
   cg=st/max(nt,1);t[g-1]=_sm(cg,2) if pd>=8 else cg
  gm=MN(t);return .85*t+.15*gm,gm
 def _pb(de,do,ct,gm):
  dt=de+do;cd=CC((de[:,N]-AR(1,15)[N,:],(dt-21)[:,N],(dt-28)[:,N]),1)
  val=cd>=0;val[:,14:]&=cd[:,14:]<(de[:,N]-14);cs=WH(val,cd,0);lg=(dt[:,N]-cs).astype(F)
  of=(dt[:,N]-cs)%7;of[of==0]=7
  iv=1/(ct[of-1].transpose(0,2,1)*(1+.005*lg[:,N,:])+1e-6*(gm+1e-6));iv2=iv*iv
  wts=WH(val[:,N,:],iv2*iv2,0.);vals=AC(sh[cs].transpose(0,2,1));o=np.argsort(vals,-1)
  ta=np.take_along_axis;vs,ws=ta(vals,o,-1),ta(wts,o,-1)
  ws/=SM(ws,-1)[...,N]+E2;hi=np.cumsum(ws,-1);wt=MX(0.,MI(hi,.75)-MX(hi-ws,.25))
  out=SM(wt*vs,-1)/(SM(wt,-1)+E2);return out-MN(out,1)[:,N]
 sw=Z((7,pd))
 for p,ts,_ in tp:
  if p==pd:sw+=ts[N,:]
  elif p==pw:sw+=ts.reshape(7,pd)
 si=sw-MN(sw,1)[:,N];bd,w7=min(du-14,14),.5
 if bd>=4:
  ds=AR(du-bd,du);wks=ds//7;p7=E((bd,pd))
  for wk in UQ(wks):mk=wks==wk;p7[mk]=_pb(ds[mk],Z(mk.sum(),int),*_ct(int(wk)))
  p1,ob=si[(ds-du)%7],od[du-bd:]
  if ob.any():
   e0,ed=(p1-sh[du-bd:])[ob],(p7-p1)[ob];wg=LS(0,1,11)
   bw=wg[int(AB(e0[:,N]+wg*ed[:,N]).mean(0).argmin())];w7=(bd*bw+3.5)/(bd+7)
 return(w7*(_pb(FL(7,du,int),AR(7),*_ct())-si)).reshape(pw)[AR(H)%pw]

def _empdist(zc,obs,oh,of,tp,pe,H,sb,sm):
 n=zc.size
 if pe<2 or n//pe<5:return N
 kw=min(n//pe,28);sh,sf=oh.copy(),of.copy();ih,iu=AR(n),AR(H)
 for p,ts,_ in tp:
  if p>pe:sh+=ts[(ih-n)%p];sf+=ts[iu%p]
 st=n-kw*pe;ma,oa=AC((zc-sh)[st:].reshape(kw,pe).T),AC(obs[st:].reshape(kw,pe).T)
 def _qm(mt,om):
  ao=bool(om.all())
  ms,os_=(CC((RL(mt,1,0),mt,RL(mt,-1,0)),1),N if ao else CC((RL(om,1,0),om,RL(om,-1,0)),1)) if pe>=8 else(mt,N if ao else om)
  if os_ is N:return _mq(ms,N,TAUS)[0]
  q,ok=_mq(ms,os_,TAUS)
  if not ok.all():q[:,~ok]=_mq(ms[~ok],N,TAUS)[0]
  return q
 k1=kw//2;sp=st+k1*pe;q1=_qm(ma[:,:k1],oa[:,:k1]);ws,lw=[],0.
 pb=lambda d:MN(MX(TAUS[:,N]*d,(TAUS[:,N]-1)*d))
 for bt in sb:
  if bt is N:ws.append(lw);continue
  tt,yt,zm,qo=bt;mk=tt>=sp
  if mk.sum()>=8:
   lm=pb(yt[mk][N,:]-(zm[mk][N,:]+qo[:,mk]));le=pb(yt[mk][N,:]-(q1[:,(tt[mk]-n)%pe]+sh[tt[mk]][N,:]))
   rel=(lm-le)/(lm+E2);lw=(.4+.4*min(1.,rel/.15)) if rel>=0 else max(0.,.4*(1+rel/.15))
  ws.append(lw)
 return N if max(ws)<=1e-6 else(_qm(ma,oa)[:,iu%pe]+sf[N,:],IP(AR(1.,H+1),AS(sm),AS(ws)))

def _ets_short(yi,obs,H,m,pm):
 n=yi.size
 if n<4:return FL(H,yi[-1])
 mi=int(m) if m and IF(m) and m>=2 else 1
 pe=mi if mi>=2 and n>=2*mi else(pm if pm>=2 and n>=2*pm else 1);um,sf,sa=False,N,N
 if pe>=2:
  ke=n//pe;mat=yi[n-ke*pe:].reshape(ke,pe);cm=MD(mat,1)[:,N];yn,ym=yi.min(),MD(yi)
  if yn>0 and yn>1e-6*max(ym,E2) and(cm>0).all():
   um=True;rm=mat/cm;sr=MX(MD(rm,0),1e-6);sr/=exp(MN(np.log(sr)))
   en,sg=MN((sr-1)**2),MN((rm-sr[N,:])**2);sf=CL(1+max(0.,(en-2*sg/ke)/(en+E2))*(sr-1),.2,5);xe=yi/sf[(AR(n)-n)%pe]
  else:
   dm=mat-cm;sr=MD(dm,0);sr-=sr.mean();en,sg=MN(sr*sr),MN((dm-sr[N,:])**2)
   sa=max(0.,(en-2*sg/ke)/(en+E2))*sr;xe=yi-sa[(AR(n)-n)%pe]
 else:xe=yi.copy()
 al,be,ph=[x.ravel() for x in np.meshgrid([.1,.3,.6,.9],[0,.05,.15,.35,.6],[0,.65,.85,.95,1.],indexing="ij")]
 km=al.size;he=min(H,max(1,min(n//2,36)));hs=AR(1.,max(H,he)+1);io=AB(ph-1)<1e-9
 ps=WH(io[:,N],hs[N,:],ph[:,N]*(1-ph[:,N]**hs[N,:])/WH(io,1.,1-ph)[:,N])
 lv=FL(km,xe[0]);ki=min(max(2,n//4),6);bv=FL(km,(MD(xe[ki//2:ki])-MD(xe[:max(1,ki//2)]))/max(1.,ki/2))
 ts=max(1,min(n-2,n//5));st=max(1,(n-1-ts)//48);es,ec=Z(km),0.
 for t in range(1,n):
  ln=al*xe[t]+(1-al)*(lv+ph*bv);bv=be*(ln-lv)+(1-be)*ph*bv;lv=ln
  if ts<=t<n-1 and(t-ts)%st==0:
   hm=min(he,n-1-t);mk=obs[t+1:t+1+hm]
   if mk.any():es+=SM(AB((lv[:,N]+bv[:,N]*ps[:,:hm])-xe[t+1:t+1+hm][N,:])*mk[N,:],1);ec+=mk.sum()
 wk=(1/MX(es/(es.min()+E2*ec),1.))**(4+4*min(1.,n/60)) if ec>0 else FL(km,1/km)
 wk/=wk.sum()+E2;xf=wk@(lv[:,N]+bv[:,N]*ps[:,:H])
 return xf*sf[AR(H)%pe] if um else(xf+sa[AR(H)%pe] if pe>=2 and sa is not N else xf)

def predict(y,H,m,freq):
 H=max(1,int(H));yr=AS(y,F).ravel();obs=IF(yr)
 if not obs.any():return Z((9,H))
 fi=int(np.argmax(obs));yr,obs=yr[fi:],obs[fi:];n=yr.size;yf=yr[obs];yn,yx=float(yf.min()),float(yf.max())
 if yf.size==1 or yn==yx:return FL((9,H),float(yf[-1]))
 sa=max(abs(yn),abs(yx));gsc=sa if sa>1e40 or 0<sa<1e-40 else 1.
 if gsc!=1.:yr,yf,yn,yx=yr/gsc,yf/gsc,yn/gsc,yx/gsc
 nn=yn>=0;ps,pm,pd,pw=_periods(n,m,freq);uas,sas,yl,ys=False,1.,0.,1.;y0=WH(obs,yr,0.)
 if nn and yf.size>=80:
  q1,q9=_q1d(yf,AS([.15,.95]));pos=yf[yf>0]
  if pos.size and q9>0 and q9>1.5*q1:
   uas=True;sas=MD(pos)
   if sas<=1e-30:sas=MN(pos)
   z=WH(obs,np.arcsinh(y0/sas),np.nan)
 if not uas:
  yl=MD(yf);ys=_mad(yf-yl)
  if ys<=E2:q10,q25,q75,q90=_q1d(yf,AS([.1,.25,.75,.9]));ys=max((q75-q25)/1.349,(q90-q10)/2.563)
  if ys<=E2:ys=max(yf.std(),(yx-yn)*.1,E2)
  z=WH(obs,(y0-yl)/ys,np.nan)
 zi=_impute(z,obs,pm)
 if uas:zi=MX(zi,0.);yi=sas*np.sinh(CL(zi,0.,35.))
 else:yi=yl+ys*zi
 po=pw if pw and n>=4*pw else(pm if pm>=2 and n>=4*pm else 1)
 zc=_winsor(zi,po);sh,sf,r,tp,km=_templates(zc,ps,H);oh,of=_sinusoids(r,H);r=r-oh
 if n>=12:ld=max(2,min(H,n//4,(n-2)//2));dr=float(CL((MN(AB(r[2*ld:]-r[:-2*ld]))/(MN(AB(r[ld:]-r[:-ld]))+E2)-1.08)/.28,0,1))
 else:dr=.7
 dp=dr+(1-dr)*.65*float(CL((100-n)/70,0,1))
 if n>=8:kn=max(4,min(16,n//4));nf=float(CL((MN(AB(r[1:]-r[:-1]))/(MN(AB(r[kn:]-r[:-kn]))+E2)-.55)/.4,0,1))
 else:nf=0.
 wc=pd or(pm if pm>=2 else 1);rb=_robulong(r,wc,dp);cr,cb=_cs0(r),_cs0(rb)
 ws,wv=[],1
 while wv<n:ws.append(wv);wv*=3
 if len(ws)>=2 and n-ws[-1]<.25*ws[-1]:ws[-1]=n
 else:ws.append(n)
 wa=AS(ws,int);nw,md=wa.size,wa.size-1;nc=int((wa<=wc).sum())
 def _mn(ix):
  e=ix[:,N]+1;o=E((ix.size,nw))
  if nc:s=MX(0,e-wa[:nc]);o[:,:nc]=(cr[e]-cr[s])/(e-s)
  if nc<nw:s=MX(0,e-wa[nc:]);o[:,nc:]=(cb[e]-cb[s])/(e-s)
  return o
 p1=pd or(pm if pm>=2 else 0);p2=pw if pw and pw!=p1 else(ps[-1] if len(ps)>=2 and ps[-1]!=p1 else 0)
 h1=p1>=2 and n>=2*p1+10;h2=p2>=2 and p2!=p1 and n>=2*p2+max(10,p2//2);ns=int(h1)+int(h2);nf_=md+ns
 def _sf(ta,ha,xm):
  c=md
  if h1:i1=MX(0,ta+ha-((ha-1)//p1+1)*p1);xm[:,c]=WH(ta>=p1,r[i1]-_tm(cr,ta,p1),0.);c+=1
  if h2:i2=MX(0,ta+ha-((ha-1)//p2+1)*p2);b2=_tm(cr,i2,p1) if h1 and p2%p1==0 else _tm(cr,ta,p2);xm[:,c]=WH(ta>=p2,r[i2]-b2,0.)
 wd=wa[:-1].astype(F);nsc=ON(md);nsc[wd<=1]=1-.65*nf;nsc[(wd>1)&(wd<=3)]=1-.35*nf
 bsc=nsc*(dp+(1-dp)/(1+(2.5*wd/n)**2))
 def _b0(ha):
  h_=AS(ha,F);b=Z((h_.size,nf_));b[:,:md]=((1-dp)*EX(-h_[:,N]/(2.5*wd[N,:]))+dp)*bsc[N,:];return b
 pp=pm if pm>=2 and n//pm>=4 else 1
 if pp>=2:
  kp=min(n//pp,48);ms=zc[n-kp*pp:].reshape(kp,pp);ep=ms-MD(ms,1)[:,N];ep-=MD(ep,0)[N,:];mp=_sm(MN(AB(ep),0),2)
  mg=MN(mp);sp=CL((kp*(mp/mg)+4)/(kp+4),.25,3.) if mg>E2 else ON(pp);ph,pf=sp[(AR(n)-n)%pp],sp[AR(H)%pp]
 else:ph,pf=ON(n),ON(H)
 ad=AB(DF(r,prepend=r[0]))/ph;wl=max(12,min(4*pp if pp>=2 else 24,max(12,n//4)));gv=MN(ad);hs=AR(1.,H+1)
 if gv>E2 and n>=16:vh=CL((.5*_tm(_cs0(ad),AR(n),wl)+.5*gv)/gv,.5,2.);vf=1+(vh[-1]-1)*EX(-hs/wl)
 else:vh,vf=ON(n),ON(H)
 sh_,sf_=ph*vh,pf*vf;ed,ev=[1],1
 while ev<=H:
  nx=min(H+1,max(ev+1,int(round(ev*2.4))))
  if H+1-nx<max(2,(nx-ev)//2) and nx<H+1:nx=H+1
  ed.append(nx);ev=nx
 ng=len(ed)-1;sm=[.5*(ed[s]+ed[s+1]-1) for s in range(ng)]
 b0s=_b0(sm);tn=max(3,min(16,n//8));itp=min(1.35,sq((km+1)/max(km-1,1.5))) if tp else 1.
 ao=bool(obs.all());oi=N if ao else FN(obs);dl,qs,sb=Z((ng,nf_)),[N]*ng,[N]*ng
 for s in range(ng):
  hl,hh,hm=ed[s],ed[s+1]-1,sm[s]
  if n<10 or n-1-hl<tn:continue
  hp=UQ(LS(hl,hh,min(hh-hl+1,6)).round().astype(int));mh=max(32,ceil(270/hp.size));tl,hl_=[],[]
  for hv in hp:
   if n-1-hv<tn:continue
   ct=AR(tn,n-hv) if ao else oi[int(np.searchsorted(oi,tn+hv)):]-hv
   if not ct.size:continue
   if ct.size>mh:ct=ct[UQ(np.round((1-LS(0,1,mh)**1.6)*(ct.size-1)).astype(int))]
   tl.append(ct);hl_.append(FL(ct.size,hv,int))
  if not tl:continue
  ta,ha=CC(tl),CC(hl_)
  if ta.size<8:continue
  tt=ta+ha;mu=_mn(ta);xm=E((ta.size,nf_));xm[:,:md]=mu[:,:-1]-mu[:,1:];_sf(ta,ha,xm);bl=mu[:,-1];yt=r[tt]-bl
  w_=EX(-2*(n-1-tt)/max(n,1));w_/=w_.sum()+E2;ni=max(1.,(tt.max()-tt.min()+1)/max(hm,1.))
  vf_=np.einsum("i,ij,ij->j",w_,xm,xm);rm=FL(nf_,12/ni)
  if ns:rm[-ns:]=20/ni
  lm=rm*(vf_+1e-6*(MN(vf_)+1e-6));b0=b0s[s];r0=yt-xm@b0;wt,bt=w_,b0.copy()
  for it in range(2):
   xw=xm*wt[:,N];am=xw.T@xm;am.flat[::nf_+1]+=lm
   try:bt=b0+SOL(am,xw.T@r0)
   except LAE:bt=b0.copy();break
   if it==0:
    er=yt-xm@bt;me=_mad(er)
    if me>E2:wt=w_*MI(1.,1.5*me/(AB(er)+E2));wt/=wt.sum()+E2
  bt[:md]=CL(bt[:md],-.1,1.15)
  if ns:bt[md:]=CL(bt[md:],-.1,.85)
  dl[s]=bt-b0;pr=bl+xm@bt;inf=min(1.5,itp*min(1.35,sq(1+1.2/max(ni,2.))))
  qu=_q1d((r[tt]-pr)/sh_[tt],TAUS);qu=(qu-qu[4])*inf
  qs[s]=qu;sb[s]=(tt,zc[tt],pr+sh[tt]+oh[tt],qu[:,N]*sh_[tt][N,:])
 gh=.5*dp+.15*(1-dp);vs=[s for s in range(ng) if qs[s] is not N]
 if vs:
  for s in range(ng):
   if qs[s] is N:rf=max((v for v in vs if v<s),default=vs[0]);qs[s]=qs[rf]*(sm[s]/sm[rf])**gh
  qm=CS(qs)
 else:
  fb0=max(_mad(DF(r)) if n>=2 else 0.,r.std()*.5,1e-6)
  qm=CS([ZG*fb0*sq(1+(hm-1)*(.25+.75*dp)) for hm in sm])
 mul=_mn(AS([n-1],int))[0];xf=E((H,nf_));xf[:,:md]=mul[:-1]-mul[1:]
 _sf(FL(H,n-1,int),AR(1,H+1),xf);bf=_b0(hs)
 for j in range(nf_):bf[:,j]+=IP(hs,sm,dl[:,j])
 bf[:,:md]=CL(bf[:,:md],-.1,1.15)
 if ns:bf[:,md:]=CL(bf[:,md:],-.1,.85)
 rp=mul[-1]+SM(xf*bf,1)
 if n>=200:
  l10=_vario(rb,ws,mul,H,n)
  if l10 is not N:w10=float(CL((n-200)/200,0,1))*(hs/(hs+.25*n));rp=rp+w10*(l10-(_ma(rp,min(pm,H)) if pm>=2 else rp))
 d7=_daysim(zc,obs,pd,pw,tp,H);zm=(sf+d7 if d7 is not N else sf)+of+rp
 qz=zm[N,:]+AS([IP(hs,sm,qm[i]) for i in range(9)])*sf_[N,:]
 er_=_empdist(zc,obs,oh,of,tp,pm,H,sb,sm)
 if er_ is not N:qe,we=er_;qz=(1-we[N,:])*qz+we[N,:]*qe
 if uas:zx=zi.max();zp=max(zx-zi.min(),1.);qy=sas*np.sinh(CL(qz,0.,min(35.,zx+min(2.5,max(.8,(.25+.35*dp)*zp)))))
 else:qy=yl+ys*qz
 if n<250 and yf.size>=6:
  we_=.4 if n<=150 else .4*(250-n)/100;ye=_ets_short(yi,obs,H,m,pm)
  if IF(ye).all():qy=qy+we_*(ye-qy[4])[N,:]
 if nn:qy=MX(qy,0.)
 fb=MD(yf)
 if gsc!=1.:qy,fb=qy*gsc,fb*gsc
 qy=WH(IF(qy),qy,fb);qy.sort(0);return AC(qy,F)
