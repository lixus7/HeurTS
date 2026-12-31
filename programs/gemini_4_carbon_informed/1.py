import math as M,numpy as np
from scipy.optimize import nnls
from scipy.special import ndtri

F64,I64,F,I=np.float64,np.int64,float,int
A,R,Z,O,E=np.asarray,np.arange,np.zeros,np.ones,np.empty
MX,MN,CAT,MED=np.maximum,np.minimum,np.concatenate,np.median
ABS,CLIP,W,S=np.abs,np.clip,np.where,np.sort
FIN,INT,CS,FL=np.isfinite,np.interp,np.cumsum,np.full
EXP,LOG,SQ,COS,SIN=np.exp,np.log,np.sqrt,np.cos,np.sin
FNZ,UQ,LS,RL=np.flatnonzero,np.unique,np.linspace,np.roll
ANY,ALL,STD,DG,DF=np.any,np.all,np.std,np.diag,np.diff
AGS,TAA,RFT,NAN=np.argsort,np.take_along_axis,np.fft.rfft,np.nan
CSK,VS,SOL,LAE=np.column_stack,np.vstack,np.linalg.solve,np.linalg.LinAlgError
TAUS=LS(.1,.9,9)
ZN=ndtri(TAUS)

def _nm(m):
 f=FIN(m);c=f.sum(0);s=S(W(f,m,np.inf),0);o,ok=Z(m.shape[1]),c>0
 if ANY(ok):k,j=c[ok],FNZ(ok);o[ok]=.5*(s[(k-1)//2,j]+s[k//2,j])
 return o,ok

def _rs(x):
 x=A(x,F64).ravel()
 if not x.size:return 0.
 if x.size>1024:x=x[::(x.size+1023)//1024]
 m=x.size;sx,sa=S(x),S(ABS(x));s=max(1.4826*F(sa[m//2]),.7413*F(sx[3*m//4]-sx[m//4]));mx=F(sa[-1])
 if s<=1e-9*(mx+1e-12) and mx>0.:
  i=I(np.searchsorted(sa,1e-9*mx,side="right"))
  if m-i>=max(2,I(.03*m)):s=F(sa[(i+m)//2])
 return s

def _cs(a,sg):
 p=a.shape[-1]
 if p<=3 or sg<=0.:return a.copy()
 return np.fft.irfft(RFT(a,axis=-1)*EXP(-.5*(2.*M.pi*np.fft.rfftfreq(p)*sg)**2),n=p,axis=-1)

def _wq(v,w,q=TAUS):
 if not v.size:return Z(q.size)
 if v.size==1:return FL(q.size,F(v[0]))
 ix=AGS(v);vs,ws=v[ix],MX(w[ix],0.);sw=F(ws.sum())
 if sw<=1e-15 or not M.isfinite(sw):return np.quantile(vs,q)
 return INT(q,(CS(ws)-.5*ws)/sw,vs)

def _wt(v,w,tr=.25):
 wn=w/MX(w.sum(0,keepdims=1),1e-12);od=AGS(v,0);vs,ws=TAA(v,od,0),TAA(wn,od,0)
 ch=CS(ws,0);wk=MX(0.,MN(ch,1.-tr)-MX(ch-ws,tr))
 return (vs*wk).sum(0)/MX(wk.sum(0),1e-12)

def _pr(fq,m,n):
 try:mf=F(m);mi=I(round(mf)) if M.isfinite(mf) and mf>=1.5 else 1
 except Exception:mi=1
 s="" if fq is None else str(fq).strip().upper().split("-")[0];i=0
 while i<len(s) and (s[i].isdigit() or s[i]=="."):i+=1
 try:mt=F(s[:i]) if i>0 else 1.
 except Exception:mt=1.
 if mt<=0.:mt=1.
 u="".join(c for c in s[i:] if c.isalpha());pd,pw,au,u1=0,0,[],abs(mt-1.)<1e-6
 sc=mt*(1. if u=="S" or u[:3]=="SEC" else 60. if u=="T" or u[:3]=="MIN" else 3600. if u=="H" or u[:2]=="HR" or u[:4]=="HOUR" else 0.)
 if 0.<sc<86400.:
  pi=I(round(86400./sc))
  if pi>=2 and abs(86400./sc-pi)<.05:pd,pw,au=pi,7*pi,[pi,7*pi]
 elif u in ("D","DAY","DAYS","DAILY"):
  if u1:pd,pw,au=1,7,[7,365]
  elif abs(mt-7.)<1e-6:au=[52]
 elif u=="B" and u1:pd,pw,au=1,5,[5,261]
 elif u1:au=[52] if u[:1]=="W" else [12] if (u[:1]=="M" and u[:3]!="MIN") or u in ("BM","BMS","BME") else [4] if "Q" in u else []
 dp=(24,48,96,144,288,720,1440)
 if not pd and mi>=14 and mi%7==0 and mi//7 in dp:pd,pw=mi//7,mi;au+=[pd,pw]
 elif not pd and not u and mi in dp[:5]:pd,pw=mi,7*mi;au+=[pd,pw]
 cs=[p for p in au if mi<2 or abs(p-mi)>=.1*max(p,mi)]+([mi] if mi>=2 else [])
 ps=[p for p in sorted(set(cs)) if 2<=p<=n//2]
 return ps,pd,pw,next((p for p in (pd,mi,*ps) if 2<=p<=n//2),1)

def _bl(x,b,fb):
 n=x.size;k=(n+b-1)//b;d=k*b-n;r,o=_nm(CAT([FL(d,NAN),x]).reshape(k,b).T)
 r=FL(k,fb) if not ANY(o) else r if ALL(o) else INT(R(k),FNZ(o),r[o])
 return INT(R(n),R(k)*b+.5*(b-1.)-d,r)

def _im(x,mk,p):
 if ALL(mk):return x.copy()
 n=x.size;bl=p if (p>=2 and n>=2*p) else max(1,min(16,max(1,n//3)))
 lv=_bl(x,bl,F(MED(x[mk])));out=x.copy()
 if p>=2 and n>=2*p:
  kp=(n+p-1)//p;d=kp*p-n;pm,ok=_nm(CAT([FL(d,NAN),x-lv]).reshape(kp,p))
  if ANY(ok):pm[ok]-=F(MED(pm[ok]))
  ms=~mk;out[ms]=lv[ms]+pm[((R(n)+d)%p)[ms]]
 else:out[~mk]=lv[~mk]
 return out

def _ca(zf,fb,bd,mk,lim,tw,gl):
 an=(ABS(zf-fb)>bd)&mk
 if not (0<I(an.sum())<=lim):return zf.copy()
 obs=FNZ(mk);ti=-1
 if obs.size and ANY(an[obs[-min(tw,obs.size):]]):
  g,ix=0,[]
  for i in obs[::-1]:
   if an[i]:ix.append(I(i));g=0
   else:
    g+=1
    if g>gl:break
  if len(ix)>=2:an[ix]=False
  elif ix:ti=ix[0];an[ti]=False
 out=W(an,CLIP(zf,fb-bd,fb+bd),zf)
 if ti>=0:
  b3=3.*(bd[ti] if np.ndim(bd) else bd);f0=fb[ti]
  if abs(out[ti]-f0)>b3:out[ti]=F(CLIP(out[ti],f0-b3,f0+b3))
 return out

def _ds(zf,mk,ps,pw):
 n,no=zf.size,I(mk.sum());fl=1e-6*(_rs(zf[mk]-F(MED(zf[mk])))+1.)
 cs=[p for p in ps if p<=672 and n>=6*p and no>=4*p] or [p for p in ps if p<=672 and n>=4*p and no>=3*p]
 p=pw if 2<=pw<=672 and n>=6*pw and no>=4*pw else (cs[-1] if cs else 0)
 if p>=2:
  k=n//p;r0=n-k*p;mt=zf[r0:].reshape(k,p);cl=MED(mt,1);rs=(mt-cl[:,None])[-min(k,56):]
  pm=MED(rs,0);es=rs-pm;r,se,sa=rs.shape[0],S(es,0),S(ABS(es),0)
  sg=MX(_cs(MX(1.4826*sa[r//2],.7413*(se[3*r//4]-se[r//4])),max(1.,p/24.)),max(.2*_rs(es),fl))
  fb,bd=(cl[:,None]+pm).ravel(),np.tile(4.*sg,k)
  if r0:fb,bd=CAT([MED(zf[:p])+pm[p-r0:],fb]),CAT([4.*sg[p-r0:],bd])
  return _ca(zf,fb,bd,mk,I(.1*no),max(2,min(p//4,8)),max(2,min(p//6,6)))
 if no<5:return zf.copy()
 bs=_bl(zf,max(2,min(12,max(2,n//3))),F(MED(zf[mk])))
 return _ca(zf,bs,max(10.*_rs((zf-bs)[mk]),2.5*fl),mk,max(1,I(.1*no)),2,0)

def _tp(zc,ext,ps):
 n=zc.size;res,sh,so,inf=zc.copy(),Z(n),Z(ext),{};eix,hix=R(ext),R(n)-n
 for p in ps:
  k=min(n//p,48)
  if k<2:continue
  mt=res[n-k*p:].reshape(k,p);mu=mt.mean(1)
  dm=mt-(mu[:,None]+(np.gradient(mu)/p)[:,None]*(R(p)-.5*(p-1.)))
  if k>=4:
   md=MED(dm,0);bd=2.5*MX(1.4826*MED(ABS(dm-md),0),.15*dm.std(0)+1e-12)
   dm=CLIP(dm,md-bd,md+bd);dm-=dm.mean(1,keepdims=1)
  w=EXP(-R(k)[::-1]/16.);w/=w.sum();sw2=F((w**2).sum());ke,dv=1./max(sw2,1e-9),max(1.-sw2,1e-6)
  if p>=6:sm=_cs(dm,max(.8,.25*M.sqrt(p)));sgs=(sm,dm-sm)
  else:sgs=(dm,)
  tpl=Z(p)
  for dc in sgs:
   tp=w@dc;ee=F(((w@((dc-tp)**2))/dv).mean())/ke;te=F((tp**2).mean())
   tpl+=max(0.,(te-2.*ee)/(te+1e-12))*tp
  tpl-=tpl.mean();ef=F((tpl**2).mean())
  if ef>0.:ph=tpl[hix%p];res-=ph;sh+=ph;so+=tpl[eix%p];inf[p]=(tpl,ef,ke)
 et=sum(v[1] for v in inf.values())
 kt=(1./max(sum(v[1]/v[2] for v in inf.values())/max(et,1e-12),1e-6)) if et>0. else 1e6
 return res,sh,so,inf,kt

def _dt(x,hw=0):
 n=x.size;tc=R(n)-.5*(n-1.);xm=x.mean();x1=x-(xm+((tc@(x-xm))/(tc@tc+1e-12))*tc)
 if hw<=0:hw=max(4,min(n//6,96))
 if hw+2>=n:return x1
 w=2*hw+1;cs=CAT([[0.],CS(CAT([x1[hw:0:-1],x1,x1[-2:-hw-2:-1]]))])
 return x1-(cs[w:]-cs[:-w])/w

def _sa(tc,w,x):
 k=w.size;wt=tc[:,None]*w;am=E((tc.size,2*k));COS(wt,out=am[:,:k]);SIN(wt,out=am[:,k:])
 ata=am.T@am;ata.flat[::2*k+1]+=1e-6*tc.size+1e-12;b=SOL(ata,am.T@x)
 return b[:k],b[k:],am[:,:k],am[:,k:],x-am@b

def _rf(x,tc,w,wl,wh,nit=2):
 n,k=x.size,w.size
 ms=.3*M.pi/n;w=S(CLIP(w,wl,wh));a,b,c,s,e=_sa(tc,w,x)
 for _ in range(nit):
  ch=False
  for i in range(1,k):
   if w[i]-w[i-1]<ms:w[i],ch=min(wh,w[i-1]+ms),True
  if ch:a,b,c,s,e=_sa(tc,w,x)
  r0=F(e@e);g=CAT([c,s,tc[:,None]*(-s*a+c*b)],1);gtg=g.T@g
  gtg.flat[::3*k+1]+=1e-3*MX(DG(gtg),1e-8)+1e-8
  try:dw=CLIP(SOL(gtg,g.T@e)[2*k:],-.8*M.pi/n,.8*M.pi/n)
  except LAE:break
  if F(ABS(dw).max())<1e-6:break
  ok=False
  for st in (1.,.3):
   wt=S(CLIP(w+st*dw,wl,wh));at,bt,ct,sm,et=_sa(tc,wt,x)
   if F(et@et)<r0:w,a,b,c,s,e=wt,at,bt,ct,sm,et;ok=True;break
  if not ok:break
 return w,a,b,e

def _os(res,hl):
 n=res.size;zr=(res,Z(n),Z(hl));mw=min(n,1024);m1=(2*mw)//3
 if mw<48 or mw-m1<16 or m1<32:return zr
 sub=res[n-mw:];hw=max(4,min((mw-m1)//3,96))
 xt,xv=_dt(sub[:m1],hw),_dt(sub[m1:],hw);vs,ts=F(xv@xv),F(xt@xt)
 if vs<=1e-12 or ts<=1e-12:return zr
 tm,nf=.5*(m1-1.),2048;tt,tv=R(m1)-tm,R(m1,mw)-tm;wl,wh=5.*M.pi/m1,M.pi-1e-3
 mb,sb=max(1,I(M.ceil(2.5*nf/m1))),max(2,I(round(.6*nf/m1)))
 s0=ABS(RFT(xt,n=nf));s0[:mb],s0[-1]=0.,0.
 if 2.*F(s0.max())**2<max(.018,2.2*M.log(m1)/m1)*m1*ts:return zr
 ws,rc,br,bw,ni=E(0),xt.copy(),0.,None,0
 for k in range(1,11):
  sp=s0.copy() if k==1 else ABS(RFT(rc,n=nf))
  if k>1:sp[:mb],sp[-1]=0.,0.
  for wo in ws:bo=I(round(wo*nf/(2.*M.pi)));sp[max(0,bo-sb):min(sp.size,bo+sb+1)]=0.
  pk=I(np.argmax(sp))
  if sp[pk]<=1e-12:break
  if 0<pk<sp.size-1:
   y0,y1,y2=M.log(sp[pk-1]+1e-15),M.log(sp[pk]+1e-15),M.log(sp[pk+1]+1e-15)
   dn=y0-2.*y1+y2;pf=pk+(CLIP(.5*(y0-y2)/dn,-.5,.5) if abs(dn)>1e-12 else 0.)
  else:pf=F(pk)
  ws=np.append(ws,CLIP(2.*M.pi*pf/nf,wl,wh));ws,at,bt,rc=_rf(xt,tt,ws,wl,wh,2 if k<=4 else 1)
  wtv=tv[:,None]*ws;r2=1.-F(((xv-(COS(wtv)@at+SIN(wtv)@bt))**2).sum())/vs
  ni=0 if r2>br+.003 else ni+1
  if r2>br:br,bw=r2,ws.copy()
  if (k>=3 and br<.02) or (k>=5 and br<.08) or ni>=3:break
 if br<.15 or bw is None:return zr
 xf,tmf=_dt(sub,hw),.5*(mw-1.);wf,af,bf,_=_rf(xf,R(mw)-tmf,bw,5.*M.pi/mw,wh,2)
 sh=max(0,n-2*mw);wth=(R(sh,n)-(n-mw)-tmf)[:,None]*wf;ohs=COS(wth)@af+SIN(wth)@bf;tp=(n-mw)-sh
 if tp>0:ohs[:tp]*=LS(0.,1.,tp+2)[1:-1]
 oh=Z(n);oh[sh:]=ohs;wtf=(R(mw,mw+hl)-tmf)[:,None]*wf
 return res-oh,oh,COS(wtf)@af+SIN(wtf)@bf

def _dr(u,hl,pd,pp):
 n=u.size
 if n>=10:
  ll=I(CLIP(hl,3,max(3,(n-4)//2)))
  dr=F(CLIP((ABS(u[2*ll:]-u[:-2*ll]).mean()/(ABS(u[ll:]-u[:-ll]).mean()+1e-12)-1.08)/.28,0.,1.)) if n>2*ll+2 else .5
  kl=min(16,max(2,n//4));nsr=F(CLIP((ABS(u[1:]-u[:-1]).mean()/(ABS(u[kl:]-u[:-kl]).mean()+1e-12)-.45)/.5,0.,.9))
 else:dr,nsr=.7,.2
 if n<120:dr+=(1.-dr)*.6*F(CLIP((120.-n)/90.,0.,1.))
 sl=min(pd if pd>=3 else max(3,pp if pp>=3 else 4),max(2,n//4))
 if n<12 or n<3*sl:return dr,nsr,u.copy()
 nb=n//sl;rm=n-nb*sl;bs=MED(u[rm:].reshape(nb,sl),1);ct=rm+R(nb)*sl+.5*(sl-1.)
 if rm>=2:bs,ct=CAT([[MED(u[:sl])],bs]),CAT([[.5*(rm-1.)],ct])
 bm=F(MED(bs));cb=1.5*(1.+3.*dr)*_rs(bs-bm)
 dv=u-INT(R(n),ct,CLIP(bs,bm-cb,bm+cb));pm=F(MED(dv));cp=(1.+2.5*dr)*_rs(dv-pm)
 return dr,nsr,u-dv+pm+CLIP(dv-pm,-cp,cp)

def _sd(z,sx,hl,pd):
 n=z.size;nd=min(n//pd,84)
 if nd<14:return sx[:hl]
 sh=z[n-nd*pd:].reshape(nd,pd);sh=sh-sh.mean(1,keepdims=1)
 dl=[d for d in (*range(1,15),21,28) if d<nd];nl=len(dl)
 if nl<4:return sx[:hl]
 la,dw,wk=A(dl),R(nd)%7,R(nd)//7;oh=(R(7)[:,None]==dw)*1.
 sg,vs=max(1.,pd/16.),max(14,nd-min(28,nd-14));vw=UQ(wk[vs:]) if vs<nd else E(0,I64);nw=vw.size
 sa,ca,ss,cs=Z((nl,7,pd)),Z((nl,7)),Z((nw,nl,7,pd)),Z((nw,nl,7))
 for i,d in enumerate(dl):
  df,od=ABS(sh[d:]-sh[:-d]),oh[:,d:];sa[i],ca[i]=od@df,od.sum(1)
  for j in range(nw):
   b=(wk[d:]==vw[j])|(wk[:-d]==vw[j]);o=od[:,b];ss[j,i],cs[j,i]=o@df[b],o.sum(1)
 def _i4(s,c):
  s,c=MX(s,0.),MX(c,0.);a=s.sum(2,keepdims=1)/MX(c.sum(2,keepdims=1)[...,None],1.)
  v=(s+2.5*a)/(c[...,None]+2.5)
  return 1./(MX(v,.15*MED(v.reshape(v.shape[0],-1),1)[:,None,None,None]+1e-8)**4)
 def _p7(g,w):
  c=g[None,:]-la[:,None];o=(c>=0)&(c<nd)
  return _wt(sh[CLIP(c,0,nd-1)],W(o[...,None],w,0.)),o.sum(0)
 sm,w7=_cs(sa,sg),.5
 if nw:
  il=_i4(sm[None]-_cs(ss,sg),ca[None]-cs).transpose(0,2,1,3);ka=R(vs,nd)
  p7,cv=_p7(ka,il[np.searchsorted(vw,wk[ka]),ka%7].transpose(1,0,2));vd=cv>=4
  if ANY(vd):
   kv=ka[vd];rf=sx[:7*pd].reshape(7,pd);rf=rf-rf.mean(1,keepdims=1)
   e7,e1=F(ABS(sh[kv]-p7[vd]).sum()),F(ABS(sh[kv]-rf[(kv-nd)%7]).sum())
   if e1>1e-12:w7=F(CLIP(.5+1.5*((e1-e7)/e1),0.,.75))
 if w7<=1e-4:return sx[:hl]
 i4,nf=_i4(sm[None],ca[None])[0],(hl+pd-1)//pd;fm=sx[:nf*pd].reshape(nf,pd);dm=fm.mean(1,keepdims=1)
 fa=R(min(nf,28));s7,cf=_p7(nd+fa,i4[:,(nd+fa)%7,:]);ac=cf>=3;om=fm.copy()
 if ANY(ac):
  fx,wf=fa[ac],(w7*CLIP((cf[ac]-2.)/4.,0.,1.))[:,None]
  om[fx]=dm[fx]+(1.-wf)*(fm[fx]-dm[fx])+wf*s7[ac]
 return om.ravel()[:hl]

def _vf(zc,u,pd,pw,pp):
 n=zc.size
 pv=pw if (2<=pw<=672 and n>=6*pw) else (pd if (pd>=2 and n>=4*pd) else (pp if (pp>=2 and n>=4*pp) else 1))
 if pv>=2:
  kv=min(n//pv,56);mc=zc[n-kv*pv:].reshape(kv,pv);mc=mc-MED(mc,1,keepdims=1)
  dj=_cs(ABS(mc-MED(mc,0,keepdims=1)).mean(0),max(.8,min(6.,pv/24.)));db=F(dj.mean())
  sph=CLIP((kv*(dj/db)+4.)/(kv+4.),.18,3.5) if db>1e-12 else O(pv)
 else:sph=O(1)
 wv=max(pp,16)
 if n>=8:
  du=ABS(DF(u,prepend=u[0]));du[0]=MED(du[1:]);cs=CAT([[0.],CS(du)])
  ix=R(n);lo=MX(0,ix+1-wv);vl=(cs[ix+1]-cs[lo])/MX(1,ix+1-lo);vb=F(du[1:].mean())
  sr=CLIP(.5+.5*(vl/vb),.55,2.2) if vb>1e-12 else O(n)
 else:sr=O(n)
 return pv,sph,sr,wv

def _pb(hv,wl,nf,nl,dr,nsr):
 ha=np.atleast_1d(A(hv,F64));out=Z((ha.size,nf));mp={1:(.85,.6),3:(.4,.2),9:(.12,0.)}
 for i,w in enumerate(wl):
  a1,a2=mp.get(w,(0.,0.));nb=nl/F(w)
  out[:,i]=dr*(1.-a2*nsr)+(1.-dr)*EXP(-ha/(2.5*w))*(1.-a1*nsr)*(nb/(nb+3.))
 return out

def _fl(u,csr,csb,wl,wt,hl):
 n=u.size;ll=[1<<k for k in range(13) if (1<<k)<=n//5]
 if len(ll)<3:return None
 vo=E(len(ll))
 for i,ls in enumerate(ll):
  ix=R(0,n-2*ls+1,max(1,ls//4));df=(csr[ix+2*ls]-2.*csr[ix+ls]+csr[ix])/ls;rs=_rs(df)
  if rs>0.:df=CLIP(df,-3.5*rs,3.5*rs)
  vo[i]=F((df**2).mean())
 if F(vo.max())<=1e-15:return None
 rh=EXP(-1./(2.*(3.**R(7))));lf,om=A(ll,F64)[:,None],1.-rh
 def _s1(x):return x*(1.+rh)/om-2.*rh*(1.-rh**x)/(om**2)
 pe=MX(0.,2.*(_s1(lf)-rh*((1.-rh**lf)/om)**2)/(lf**2))
 phi=CSK([2./lf[:,0],pe,(2.*lf[:,0]**2+1.)/(3.*lf[:,0])])
 sw=vo+.05*F(MED(vo))+1e-12;cf,_=nnls(phi/sw[:,None],vo/sw)
 if F(cf.sum())<=1e-15:return None
 cf/=cf.sum();c0,ce,crw=cf[0],cf[1:-1],cf[-1];wa=list(wl)+[n];ac=len(wa)
 tt=A([((csr if w<=wt else csb)[n]-(csr if w<=wt else csb)[n-w])/w for w in wa])
 wf=A(wa,F64);af,bf=MN(wf[:,None],wf),MX(wf[:,None],wf)
 ex=rh*(1.-rh**af[...,None])*(1.-rh**(bf-af)[...,None])/(om**2)
 gm=c0*(1.-1./bf)+.5*crw*((af**2-1.)/(3.*bf)+.5*(bf-af))+(1.-(_s1(af[...,None])+ex)/(af*bf)[...,None])@ce
 ha=R(1.,hl+1.);fc=(1.-rh**wf[:,None])/(wf[:,None]*om);rhs=O((ac+1,hl))
 rhs[:ac]=-(c0+.5*crw*(ha+.5*(wf[:,None]-1.))+F(ce.sum())-(fc*ce)@(rh[:,None]**ha))
 for rg in (1e-5,1e-3):
  kkt=O((ac+1,ac+1));kkt[:ac,:ac],kkt[ac,ac]=-gm+rg*np.eye(ac),0.
  try:
   gw=SOL(kkt,rhs)[:ac]
   if rg>1e-4 or F(ABS(gw).max())<=4.:return tt@gw
  except LAE:continue
 return None

def _cq(mt,p8):
 if p8>=24:pl=VS([RL(mt,1,1),mt,RL(mt,-1,1)])
 elif mt.shape[0]>=6:pl=mt
 else:pl=VS([mt,mt,RL(mt,1,1),RL(mt,-1,1)])
 return np.quantile(pl,TAUS,axis=0)

def _et(yi,hl,ps):
 n=yi.size;p=ps[0] if (ps and n>=2*ps[0]) else 1
 ml=(p>=2) and (F(yi.min())>1e-5*(F(MED(ABS(yi)))+1e-12))
 if p>=2:
  ks=n//p;mt=yi[n-ks*p:].reshape(ks,p);cm=MED(mt,1,keepdims=1)
  dv=(mt/MX(cm,1e-12)-1.) if ml else (mt-cm);sr=MED(dv,0);sr-=sr.mean()
  eq=F(((1.4826*MED(ABS(dv-sr),0))**2).mean())/ks;sq=F((sr**2).mean())
  sd=max(0.,(sq-1.5*eq)/(sq+1e-12))*sr;hi,fi=(R(n)-n)%p,R(hl)%p
  if ml:si=CLIP(1.+sd,.2,5.);xd,sf=yi/si[hi],si[fi]
  else:xd,sf=yi-sd[hi],sd[fi]
 else:xd,sf=yi.copy(),None
 ag,br,pg=np.meshgrid([.1,.25,.45,.65,.85],[0.,.1,.25,.5],[.8,.9,.95,.98,1.],indexing="ij")
 ag,bg,pg=ag.ravel(),(ag*br).ravel(),pg.ravel();gc=ag.size
 mi=p if (p>=2 and n>=2*p) else min(n//2,5)
 b0=((xd[mi:2*mi].mean()-xd[:mi].mean())/mi) if mi>=2 else .5*(xd[min(n-1,1)]-xd[0])
 l0=(xd[:mi].mean()-.5*(mi-1.)*b0) if mi>=2 else xd[0]
 if n<8:b0*=.5
 lv,tr=ag*xd[0]+(1.-ag)*l0,W(bg>0.,b0,0.);lh,th=E((n,gc)),E((n,gc));lh[0],th[0]=lv,tr
 for t in range(1,n):
  p1=lv+pg*tr;er=xd[t]-p1;lv,tr=p1+ag*er,pg*tr+bg*er;lh[t],th[t]=lv,tr
 ha=R(1.,hl+1.)[:,None];psm=W(ABS(1.-pg)<1e-9,ha,pg*(1.-pg**ha)/MX(1.-pg,1e-9))
 hev,tst=min(hl,max(1,(n-2)//2)),max(1,n//5);wts=FL(gc,1./gc)
 if n>=4 and tst<n-1:
  hs=UQ(LS(1,hev,min(10,hev)).round().astype(I64));ea,nc=Z(gc),0
  for hv in hs[hs<n-tst]:
   h=I(hv);t=R(tst,n-h);ea+=ABS(xd[t+h][:,None]-lh[t]-th[t]*psm[h-1]).sum(0);nc+=t.size
  if nc:
   em=F(ea.min());wts=((em/MX(ea,em))**8.) if em>1e-12 else ((ea<=1e-12)*1.);wts/=wts.sum()
 fds=F(wts@lv)+(psm@(wts*tr))
 if sf is None:return fds
 return (MX(fds,0.)*sf) if ml else (fds+sf)

def predict(y,H,m,freq):
 hl=I(H)
 if hl<=0:return Z((9,0),F64)
 a0=A(A(y).ravel()[-8192:],F64);n=a0.size;mk=FIN(a0);no=I(mk.sum())
 if no==0:return Z((9,hl),F64)
 y0=a0[mk];yl=F(CLIP(y0[-1],-1e300,1e300))
 if no==1:return FL((9,hl),yl,F64)
 ma=F(MED(ABS(y0)))
 if ma==0.:
  nz=ABS(y0[y0!=0.])
  if not nz.size:return Z((9,hl),F64)
  ma=F(MED(nz))
 m0=max(ma,1e-300);ar=a0/m0;yv=ar[mk];v0,v1=F(yv.min()),F(yv.max())
 if v1-v0<=1e-13*max(1.,abs(v0),abs(v1)):return FL((9,hl),yl,F64)
 hl0=min(1e10*max(F(S(ABS(yv))[I(.95*(no-1))]),1.),1e15)
 ar=W(mk,CLIP(ar,-hl0,hl0),NAN);yv=ar[mk]
 nn,hz=F(yv.min())>=0.,bool(ANY(yv==0.))
 ps,pd,pw,pp=_pr(freq,m,n);uas,sas,gsh,gs=False,1.,0.,1.
 if no>=64 and nn:
  sy=S(yv);p05,p95=sy[I(.05*(no-1))],sy[I(.95*(no-1))];pos=sy[sy>0.]
  if p95>0. and p95>1.55*p05 and pos.size:sas=F(pos[pos.size//2]);uas=sas>0.
 if not uas:
  g0=F(MED(yv));sp=max(_rs(yv-g0),.5*F(STD(yv-g0)))
  if 0.<sp<1e-3:gsh,gs=g0,sp;ar=(ar-gsh)/gs;yv=ar[mk]
 zin=W(mk,np.arcsinh(MX(ar,0.)/sas),NAN) if uas else ar.copy()
 zf=_im(zin,mk,pp);zr,zc=zf.copy(),_ds(zf,mk,ps,pw)
 zcp=min(max(F(zc.max())+.85,1.5),50.);usd=pd>=2 and pw==7*pd and n>=14*pd
 ext=max(hl,7*pd,((hl+pd-1)//pd)*pd) if usd else hl
 r1,sh,sx,ti,kt=_tp(zc,ext,ps);u,oh,of=_os(r1,hl)
 sf=_sd(zc-oh,sx,hl,pd) if usd else sx[:hl];dr,nsr,ur=_dr(u,hl,pd,pp)
 csr,csb=CAT([[0.],CS(u)]),CAT([[0.],CS(ur)])
 pv,sph,sr,wv=_vf(zc,u,pd,pw,pp);pzm=F(MX(zc,0.).mean())+1e-12
 def _csc(t,h,pvp):
  h=A(h);sl=CLIP(.75+.25*(MX(pvp,0.)/pzm),.6,1.8) if (nn and not uas and gsh==0.) else 1.
  return sph[(t+h-n)%pv]*(1.+(sr[t]-1.)*EXP(-h/(3.*wv)))*sl
 wl=[3**k for k in range(10) if 3**k<min(n,max(2,I(.55*n)))] or [1]
 wt,kd,ta=max(pd,pp,1),len(wl),R(n)
 def _cm(w):c,l=(csr if w<=wt else csb),MX(0,ta+1-w);return (c[ta+1]-c[l])/(ta+1-l)
 mva=[_cm(w) for w in wl]+[(csb if n>wt else csr)[1:]/(ta+1)]
 mia,xla=mva[-1],CSK([mva[i]-mva[i+1] for i in range(kd)])
 p1=pd if (2<=pd<=n//3) else pp;us1=p1>=2 and n>=3*p1
 p2=pw if (pd>=2 and p1==pd and pw>pd and n>=2*pw) else (2*p1 if (us1 and n>=4*p1) else 0)
 def _sc(t,h):
  def _ld(ix,ok):
   j=MX(0,ix);hi=MN(t+1,j+p1//2+1);lo=MX(0,hi-p1)
   return W((ix>=0)&ok&(hi-lo>=max(2,p1//2)),u[j]-(csr[hi]-csr[lo])/MX(1,hi-lo),0.)
  i1=t-((-h)%p1);c1=_ld(i1,t>=p1)
  return c1[:,None] if p2<=0 else CSK([c1,_ld((t-((-h)%p2)) if p2!=2*p1 else (i1-p1),True)])
 nf=kd+(2 if p2>0 else (1 if us1 else 0))
 lob,hib=A([-.2]*kd+[-.6]*(nf-kd)),A([1.25]*kd+[.8]*(nf-kd))
 edg=[1,2,4,8,16,33,65,129,257,513]
 bks=[(lo,min(hl,edg[i+1]-1) if i+1<10 else hl) for i,lo in enumerate(edg) if lo<=hl]
 tmb,vu,afn=min(max(3,n//10),max(1,n//3)),max(F(np.var(u)),1e-12),(no==n)
 it=min(1.35,M.sqrt((kt+1.2)/max(kt-1.2,1.))) if kt<500 else 1.
 bct,bdb,bbi,bqn,brc=[],[],[],[],[]
 for lo,hi in bks:
  tm=min(tmb,max(1,n-lo-4));hs=UQ(LS(lo,hi,min(6,hi-lo+1)).round().astype(I64))
  tl,hll,ph=[],[],I(M.ceil(270./max(1,hs.size)))
  for hv in hs:
   hc=I(hv)
   if tm>=n-hc:continue
   to=None if afn else (FNZ(mk[tm+hc:n])+tm);cnt=(n-hc-tm) if afn else to.size
   if not cnt:continue
   if cnt>ph:ix=((1.-(1.-LS(0.,1.,ph))**1.8)*(cnt-ph)).astype(I64)+R(ph);to=(tm+ix) if afn else to[ix]
   elif afn:to=R(tm,n-hc)
   tl.append(to);hll.append(FL(to.size,hc,I64))
  if not tl:brc.append(None);continue
  tb,hb=CAT(tl),CAT(hll)
  if tb.size<6:brc.append(None);continue
  hm=F(hb.mean());xb=np.hstack([xla[tb],_sc(tb,hb)]) if us1 else xla[tb]
  mb=mia[tb];yb=u[tb+hb]-mb;bp=_pb(hm,wl,nf,n,dr,nsr)[0]
  wr=EXP(-(n-1-(tb+hb))/max(8.,.4*n));wr*=tb.size/max(F(wr.sum()),1e-12);nsp=max(1.,n-hm-tm)
  scf=[max(F(w),hm) for w in wl]+[max(F(s),hm) for s in (max(p1,2),max(p2,2*p1,4))[:nf-kd]]
  lam=A([6.]*kd+[12.]*(nf-kd))*(tb.size/MX(A([nsp/s for s in scf]),.25))*MX((xb**2).mean(0),.08*vu)+1e-9
  bt,dof,wc=bp.copy(),0.,wr
  for ir in range(3):
   wx=xb*wc[:,None];xtw=xb.T@wx;lhs=xtw+DG(lam)
   try:bt=CLIP(SOL(lhs,wx.T@yb+lam*bp),lob,hib)
   except LAE:bt=bp.copy();break
   if ir<2:rt=ABS(yb-xb@bt);wc=wr/MX(rt,max(.25*F(MED(rt)),1e-7));wc*=tb.size/max(F(wc.sum()),1e-12)
   else:
    try:dof=F(np.trace(SOL(lhs,xtw)))
    except LAE:dof=1.
  tau=tb+hb;zp,zt=sh[tau]+oh[tau]+mb+(xb@bt),zr[tau];err=zt-zp
  me=F(_wq(err,wr,A([.5]))[0]);nib=nsp/max(1.,hm);bib=(nib/(nib+5.))*me
  sb=_csc(tb,hb,zp+bib);en=(err-me)/MX(sb,1e-9);qr=_wq(en,wr,TAUS)
  qr[4],qr[:4],qr[5:]=0.,MN(qr[:4],0.),MX(qr[5:],0.)
  ibt=min(1.5,M.sqrt(1.+(dof+1.)/max(nib,2.))*(1.+.8/M.sqrt(max(no,4))));qb=qr*(it*ibt)
  if qb[8]-qb[0]<=1e-12:
   sde=F(STD(en))
   if sde>0.:qb=sde*ZN
  bct.append(hm);bdb.append(bt-bp);bbi.append(bib);bqn.append(qb)
  brc.append((hm,tau,zt,(zp+bib)[None,:]+qb[:,None]*sb[None,:]))
 ha=R(1,hl+1);hf=ha.astype(F64);bpf=_pb(hf,wl,nf,n,dr,nsr)
 if bct:
  lx,lh=LOG(A(bct)),LOG(hf);dba,qna,hma=A(bdb),A(bqn),bct[-1]
  dtl=W(hf>hma,EXP(-(hf-hma)/max(hma,4.)),1.)
  bf=CLIP(bpf+CSK([INT(lh,lx,dba[:,j]) for j in range(nf)])*dtl[:,None],lob,hib)
  bif=INT(lh,lx,A(bbi))*dtl;gex=SQ(1.+dr*MX(0.,hf-hma)/max(hma,1.))
  qnf=VS([INT(lh,lx,qna[:,q]) for q in range(9)])*gex[None,:]
 else:
  bf,bif=bpf,Z(hl);du=ABS(DF(u))
  s1=max(F(MED(du))*1.048 if du.size else F(STD(u)),.5*F(STD(u)),1e-9)
  qnf=(s1*1.25*ZN[:,None])*SQ(1.+.5*dr*(hf[None,:]-1.))
 lbt=mia[n-1]+(bf[:,:kd]@xla[n-1])
 sd=(_sc(FL(hl,n-1),ha)*bf[:,kd:]).sum(1) if us1 else 0.
 if n>=200:
  l10=_fl(u,csr,csb,wl,wt,hl)
  if l10 is not None and ALL(FIN(l10)):
   w10=min(1.,(n-200.)/200.)*(hf/(hf+.25*n));lbt=(1.-w10)*lbt+w10*l10;bif*=1.-w10
 mz=sf+of+lbt+sd+bif;qz=mz[None,:]+qnf*_csc(n-1,ha,mz)[None,:]
 p8=pd if (pd>=2 and n>=5*pd) else (pp if (pp>=2 and n>=5*pp) else 0)
 if p8>=2 and n//p8>=5:
  h8,f8=oh.copy(),of.copy()
  for pk,(tp,_,_) in ti.items():
   if pk>p8:h8+=tp[(R(n)-n)%pk];f8+=tp[R(hl)%pk]
  y8,k8=zr-h8,min(n//p8,28);m8=y8[n-k8*p8:].reshape(k8,p8);k1=k8//2
  tsp,q1=n-(k8-k1)*p8,_cq(m8[:k1],p8);c8,v8=[],[]
  for rc in brc:
   if rc is None:continue
   hmr,tb,ztr,qbr=rc;ms=tb>=tsp
   if I(ms.sum())<8:continue
   tss=tb[ms];dm=ztr[ms][None,:]-qbr[:,ms]
   d8=ztr[ms][None,:]-(q1[:,(tss-n)%p8]+h8[tss][None,:])
   lm=F(MX(TAUS[:,None]*dm,(TAUS[:,None]-1.)*dm).mean())
   l8=F(MX(TAUS[:,None]*d8,(TAUS[:,None]-1.)*d8).mean())
   c8.append(hmr);v8.append(F(CLIP(.4+2.*((lm-l8)/(lm+1e-12)),0.,.8)))
  if c8:
   w8=INT(LOG(hf),LOG(A(c8)),A(v8))
   if F(w8.max())>1e-4:qz=(1.-w8[None,:])*qz+w8[None,:]*(_cq(m8,p8)[:,R(hl)%p8]+f8[None,:])
 if uas:
  qz=MX(qz,0.);qo=sas*np.sinh(MN(qz,zcp));ov=qz>zcp
  if ANY(ov):qo=W(ov,qo+sas*M.cosh(zcp)*(qz-zcp),qo)
 else:qo=qz
 if 3<=n<250:
  w11=.4 if n<=150 else .4*(250.-n)/100.
  yi=(sas*np.sinh(MN(MX(zc,0.),zcp))) if uas else zc.copy();ye=_et(yi,hl,ps)
  if ALL(FIN(ye)):qo=qo+w11*(ye-qo[4])[None,:]
 qo1=CLIP(qo,-1e150,1e150)*gs+gsh;lq=(1e300/m0) if m0>1. else 1e300
 out=CLIP(qo1,-lq,lq)*m0
 if nn and (hz or uas):out=MX(out,0.)
 fb=F(CLIP(MED(y0),-1e300,1e300))
 if not M.isfinite(fb):fb=0.
 out=W(FIN(out),CLIP(out,-1e300,1e300),fb)
 return A(S(out,axis=0),F64)
