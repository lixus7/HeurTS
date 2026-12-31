import math
import numpy as N
from scipy.signal import lfilter,lfiltic

ar,ab,mx,mn,wh,cl=N.arange,N.abs,N.maximum,N.minimum,N.where,N.clip
zf,fl,fi,pt,fnz,slv,sq,lg=N.zeros,N.full,N.isfinite,N.partition,N.flatnonzero,N.linalg.solve,math.sqrt,math.log
_QS=ar(1,10)*.1
_T5=N.array([-2.0309,-1.2654,-.7698,-.3677,0.,.3677,.7698,1.2654,2.0309])
_FM={"S":((60,3600,86400,604800),0),"T":((60,1440,10080),0),"H":((24,168),0),"D":((7,),365.25),"B":((5,),260.89),"W":((52,),52.1775),"M":((12,),0),"Q":((4,),0)}

def _md(x):
 n=x.size
 if n<3:return x.mean() if n else 0.
 h=n//2;p=pt(x,h)
 return p[h] if n&1 else .5*(p[:h].max()+p[h])

def _m0(x):
 h=x.shape[0]//2;p=pt(x,h,axis=0)
 return p[h] if x.shape[0]&1 else .5*(p[:h].max(0)+p[h])

def _pc(x,q):
 if x.size<2:return x[0] if x.size else 0.
 k=int(q*.01*(x.size-1)+.5);return pt(x,k)[k]

def _q9(x):
 s=N.sort(x);p=_QS*(s.size-1);i=p.astype(int);f=p-i
 return s[i]*(1.-f)+s[mn(i+1,s.size-1)]*f

def _mad(x):return _md(ab(x-_md(x))) if x.size else 0.
def _cs(x):c=N.empty(x.size+1);c[0]=0.;N.cumsum(x,out=c[1:]);return c
def _ew(k,hl):w=(.5**(1./hl))**ar(k-1,-1,-1);return w/w.sum()
def _hw(r,md=0):return mx(1.,ab(r)/(1.345*((_mad(r) if md else ab(r).mean()*1.253)+1e-6)))

def _fin(q,fb,nn):
 fb=(max(0.,fb) if nn else fb) if fi(fb) else 0.
 return N.maximum.accumulate(wh(fi(q),cl(mx(q,0.) if nn else q,-8e307,8e307),fb),axis=0)

def _ses(x,a,l0):
 if not x.size:return N.empty(0)
 a=min(1.,max(1e-4,a));return lfilter([a],[1.,a-1.],x,zi=[(1.-a)*l0])[0]

def _cma(x,w):
 n=x.size
 if w<=1 or n<=1:return x.copy()
 if w>=n:return fl(n,_md(x))
 c=_cs(x);ma=(c[w:]-c[:-w])/w;h=w//2
 mid=.5*(ma[:-1]+ma[1:]) if w%2==0 else ma
 return N.concatenate((fl(h,ma[0]),mid,fl(h,ma[-1])))

def _imp(y,v,m):
 if v.all():return y.copy()
 n,o,c=y.size,y.copy(),v.copy()
 if 1<m<n:
  mk=(~c[m:])&c[:-m];o[m:]=wh(mk,o[:-m],o[m:]);c[m:]|=mk
  mk=(~c[:-m])&c[m:];o[:-m]=wh(mk,o[m:],o[:-m]);c[:-m]|=mk
 if not c.all():ok=fnz(c);o=N.interp(ar(n),ok,o[ok])
 return o

def _ds(z,m,sp):
 n,zc=z.size,z.copy();zs=z[::max(1,n//2048)]
 rs=max(1.,.5*(_pc(zs,90)-_pc(zs,10)),_pc(zs[zs>0],90) if sp and (zs>0).sum()>=5 else 0.)
 thr=(20. if sp else 8.)*rs;dz=ab(N.diff(z))
 ix=fnz(mx(N.r_[dz[0],dz],N.r_[dz,dz[-1]])>.5*thr)
 if ix.size:
  pad=N.pad(z,2,"reflect");m5=pt([pad[ix+k] for k in range(5)],2,axis=0)[2];hit=ab(z[ix]-m5)>thr
  if hit.any():
   hi,rep=ix[hit],m5[hit]
   if 1<m<=n//2:
    lo,h2=mx(hi-m,0),mn(hi+m,n-1);sr=wh(hi<m,z[h2],wh(hi>=n-m,z[lo],.5*(z[lo]+z[h2])))
    ok=ab(z[hi]-sr)>thr;hi,rep=hi[ok],sr[ok]
   zc[hi]=rep
 return zc

def _cp(z,m):
 n=z.size
 if n<24:return -1,0.
 w=m if 1<m<n/2 else max(3,min(7,n//8));sm=_cma(z,w);df=ab(sm[w:]-sm[:-w])[::max(1,(n-w)//2048)]
 lo,hi=max(6,n//4),n-max(5,min(w,n//6))
 if hi<=lo:return -1,0.
 cs,ix=_cs(sm),ar(lo,hi+1);ps=mx(0,ix-mx(n-ix,2*w))
 cp=int(ix[N.argmax(ab((cs[n]-cs[ix])/(n-ix)-(cs[ix]-cs[ps])/mx(1,ix-ps)))])
 po,pr=sm[cp:],sm[max(0,cp-max(n-cp,2*w)):cp];a,b=po[:512],pr[-512:]
 dl=_md(a)-_md(b);si=max(_mad(a),_mad(b),.25);lv=min(w,pr.size,po.size)
 return (cp,dl) if abs(dl)>max(2.5,4.5*si) and abs(_md(sm[cp:cp+lv])-_md(sm[cp-lv:cp]))>5*max(df.mean()*1.25,_pc(df,75),1e-6) else (-1,0.)

def _ac(x,p):
 n=x.size
 if p<2 or n-p<4:return 0.
 x=x[-min(n,4096,max(1024,8*p)):];d=x-_cma(x,p);s=ab(d).mean()
 if s>1e-12:d=cl(d,-5.*s,5.*s)
 a,b=d[p:],d[:-p];return (a@b)/(sq((a@a)*(b@b))+1e-12)

def _cp0(d,p,hl=7.):
 n=d.size;k,r=divmod(n,p)
 if not k:return zf(p)
 if k==1:
  pr=d[r:].copy()
  if r:pr[p-r:]=.35*d[:r]+.65*pr[p-r:]
  return .75*(pr-pr.mean())
 ku=min(k,12);mat=d[-ku*p:].reshape(ku,p);wt=_ew(ku,hl)[:,None]
 pr=_m0(mat) if ku>=3 else (wt*mat).sum(0);wtot=wt/_hw(mat-pr)
 pr=(wtot*mat).sum(0)/(wtot.sum(0)+1e-12);pr-=pr.mean()
 vs,ve=pr.var(),(ab(mat-pr).mean()*1.253)**2
 return (vs/(vs+ve/max(1.,1./(wt*wt).sum())+1e-12))*pr

def _sp1(z,p,two=0):
 s=z[-min(z.size,max(4*p,min(12*p,2400))):];r=_cp0(s-_cma(s,p),p)
 if two and p<=168:m=s.size;r=_cp0(s-_cma(s-r[(ar(m)-m)%p],p),p)
 return r

def _fr(r,per,h):
 n=r.size;ip=int(per+.5);r=r-_cma(r,ip) if n>=2.2*per else r;kf=4 if n>=3.*per else 3
 ks=ar(1,kf+1)*(2.*math.pi/per);ts=ar(n);tn=(ts-.5*(n-1))/max(1.,n);a0=ts[:,None]*ks
 x=N.column_stack((N.ones(n),tn,N.sin(a0),N.cos(a0)))
 cf=slv(x.T@x+N.diag([1e-6,1e-6]+[.01*max(1.,n/100.)]*(2*kf)),x.T@r)
 if not h:
  rf=r-x@cf;rd=r-r.mean();rd-=((tn@rd)/(tn@tn+1e-12))*tn;sst=rd@rd
  return 0. if sst<=1e-10 else 1.-(1.-max(0.,1.-(rf@rf)/sst))*(n-1)/max(1,n-2-2*kf)
 af=(n+ar(h))[:,None]*ks;return x[:,2:]@cf[2:],N.hstack((N.sin(af),N.cos(af)))@cf[2:]

def _pr(z,m,freq):
 n=z.size
 if n<8:return 1,0.,0
 dc,fr=([m] if m>1 else []),[]
 if isinstance(freq,str):
  s=freq.strip().upper().split("-")[0];k=0
  while k<len(s) and s[k].isdigit():k+=1
  mu=max(1,int(s[:k])) if k else 1;u=s[k:];bs,fb=_FM.get("T" if u=="MIN" else u[:1],((),0))
  dc+=[b//mu for b in bs if b%mu==0]
  if fb:fr.append(fb/mu)
 disc=sorted({p for p in dc if 2<=p<=min(2500,int(n/1.5))});four=[p for p in fr if p>=14 and n>=1.8*p]
 sc={p:r for p in disc if (r:=_ac(z,p))>max(.35 if n<2*p else (.15 if p==m else .18),(3. if n<2*p else 2.5)/sq(max(1,n-p)))}
 if not sc and m<=1 and n>=48:
  zs=z[-2048:];ns=zs.size;ts=ar(ns)-.5*(ns-1);sp=ab(N.fft.rfft(zs-zs.mean()-((ts@zs)/(ts@ts+1e-12))*ts))
  lk,hk=max(2,ns//min(200,ns//3)),min(sp.size-1,ns//3)
  pf=int(ns/(lk+int(N.argmax(sp[lk:hk+1])))+.5) if hk>lk else 0
  if 3<=pf<=ns//3 and (r:=_ac(z,pf))>max(.45,3.5/sq(max(1,n-pf))):sc[pf]=r
 p1=1
 if sc:rb,ps=max(sc.values()),sorted(sc);p1=m if m in sc and sc[m]>=.7*rb and m<=2*ps[0] else next((p for p in ps if sc[p]>=.75*rb),ps[0])
 d2=[p for p in disc if p>p1 and n>=2*p];f2=[pf for pf in four if abs(pf-p1)>=2]
 if not d2 and not f2:return p1,0.,0
 m2=min(n,max(1536,4*max(d2+[int(pf+.5) for pf in f2])));z1=z[-m2:].copy()
 if p1>1:z1-=_sp1(z,p1)[(ar(m2)-m2)%p1]
 p2,p2f,bp2=0.,0,0.
 for p in d2:
  if z1.size>=2*p and (r:=_ac(z1,p))>max(.15,2.5/sq(max(1,z1.size-p))) and r>bp2:bp2,p2,p2f=r,float(p),0
 for pf in f2:
  if (r:=_fr(z1,pf,0))>max(.08,.5*bp2):bp2,p2,p2f=r,float(pf),1
 return p1,p2,p2f

def _dec(z,h,p1,p2,p2f,nt,two=1):
 n=z.size;na,sf,ip2=min(n,nt),zf(h),int(p2+.5)
 m2=min(n,max(na,1024,int(3.8*p2)) if p2f else max(na,12*ip2)) if p2>1.5 else na;z1=z[-m2:].copy()
 if 1<p1<=n:pr1=_sp1(z,p1,two);z1-=pr1[(ar(m2)-m2)%p1];sf+=pr1[ar(h)%p1]
 if p2>1.5:
  if p2f:
   if m2>=int(1.4*p2):s2h,s2f=_fr(z1,p2,h);z1-=s2h;sf+=s2f
  elif m2>=ip2:pr2=_cp0(z1-_cma(z1,ip2),ip2,6.);z1-=pr2[(ar(m2)-m2)%ip2];sf+=pr2[ar(h)%ip2]
 return sf,z1[-na:]

def _fs(a,h,p1,grid=(.05,.18,.45,.92)):
 n=a.size;ns=min(n,max(192,min(640,h+160)));sub=a[-ns:];l0=_md(sub[:max(3,p1)])
 if ns<5:return _ses(sub,.3,l0)[-1],.3
 st=max(min(max(3,p1//2),max(1,ns//5)),ns-max(128,2*h));sp=ns-st
 hl=[hh for hh in sorted({1,min(max(1,h//4),max(1,sp//3)),min(h,max(1,sp//2))}) if st+hh<ns] or [1]
 ba,be,bl=.25,1e308,l0
 for al in grid:
  lv=_ses(sub,al,l0)
  if (err:=sum(ab(sub[st+hh:]-lv[st:-hh]).mean() for hh in hl))<be:be,ba,bl=err,al,lv[-1]
 return bl,ba

def _dm(a,h,p1,le,mp=.957):
 n=a.size
 if n<6:return fl(h,le)
 wl=min(n,384,max(192,4*p1));aw,t,wt=a[-wl:],ar(wl),_ew(wl,max(8.,.5*wl));wc=wt.copy()
 for _ in range(2):
  tb,yb=wc@t,wc@aw;dt=t-tb;b=((wc*dt)@(aw-yb))/((wc*dt*dt).sum()+1e-12)
  c=yb-b*tb;wc=wt/_hw(aw-(c+b*t),1);wc/=wc.sum()+1e-30
 res=aw-(c+b*t);sig=max(1.4826*_mad(res),res.std()*.5,1e-6);rc=res-res.mean()
 rho=min(.92,max(0.,(rc[:-1]@rc[1:])/(rc@rc+1e-12)));dt=t-wc@t
 ts=abs(b)/(sig*sq(((wc*dt)**2).sum())/((wc*dt*dt).sum()+1e-12)*sq((1.+rho)/(1.-rho))+1e-12)
 bs=b*ts*ts/(ts*ts+4.);phi=min(mp,.5**(1./min(max(6.,.25*h),16.)))
 return (.6*le+.4*(c+bs*(wl-1)) if ts>2. else le)+bs*phi*(1.-phi**(ar(h)+1.))/(1.-phi)

def _ar(a,h,p1):
 n=a.size
 if n<16:return None
 na=min(n,512);sub=a[-na:];base=_ses(sub,min(.08,2./max(12,p1)),_md(sub[:max(4,p1)]))
 u=sub-base;ps=min(6,max(2,na//12));lags=list(range(1,ps+1))+([p1] if ps<p1<=48 and na>=2*p1+8 else []);ml=lags[-1]
 if na<=ml+8:return None
 st=max(ml,na-384);x=N.column_stack([u[st-d:na-d] for d in lags]);y=u[st:]
 eye=N.eye(len(lags))*(max(1.,.05*y.size)*((x*x).mean()+1e-8))
 phi=slv(x.T@x+eye,x.T@y);xw=x/_hw(y-x@phi)[:,None];phi=slv(xw.T@x+eye,xw.T@y)
 if (l1:=ab(phi).sum())>.96:phi*=.96/l1
 ap=zf(ml+1);ap[0]=1.
 for j,d in enumerate(lags):ap[d]=-phi[j]
 return base[-1]+lfilter([1.],ap,zf(h),zi=lfiltic([1.],ap,u[-ml:][::-1]))[0]

def _im(yw,v,h,p1,sh,sc,full=1):
 n=yw.size;pi=fnz(v&(yw>0))
 if not pi.size:return fl((9,h) if full else h,-sh/sc)
 pv0=yw[pi[-1024:]];wp0=_ew(pv0.size,max(20.,pv0.size/3.));o=N.argsort(pv0);pv,pw=pv0[o],wp0[o];pcdf=N.cumsum(pw)-.5*pw
 nz=(yw>0).astype(float);nzs=nz[-1024:];pnz=min(1.,max(0.,_ses(nzs,.08,nzs[:20].mean())[-1]))
 ku=min(n//p1,12) if 1<p1<=384 else 0;us=0
 if ku>=2:
  st=n-ku*p1;wt=_ew(ku,8.)[:,None];pph=(wt*nz[st:].reshape(ku,p1)).sum(0)
  if pph.std()>.12 or ku>=4:ke=1./(wt*wt).sum();pph=(ke*pph+2.*pnz)/(ke+2.);us=1
 pp=pph if us else N.array([pnz]);qs=_QS if full else N.array([.5])
 phq=wh(qs[:,None]>1.-pp+1e-12,N.interp(cl((qs[:,None]-1.+pp)/mx(pp,1e-9),0.,1.),pcdf,pv),0.)
 if us and ku>=4:
  mat=yw[st:].reshape(ku,p1);wb=ku/(ku+5.)
  if full:ys=N.sort(mat,0);pos=_QS*(ku-1);lo=pos.astype(int);fr=(pos-lo)[:,None];emp=ys[lo]*(1.-fr)+ys[mn(lo+1,ku-1)]*fr
  else:emp=_m0(mat)[None,:]
  phq=wb*emp+(1.-wb)*phq
 out=(phq[:,ar(h)%p1 if us else zf(h,int)]-sh)/sc
 return out if full else out[0]

def _fit(zc,wc,yr,v,h,cfg,nt,full=0):
 p1,p2,p2f,ul,cg,ui,ps0,sh,sc=cfg;sf,a=_dec(zc,h,p1,p2,p2f,nt,1);le,al=_fs(a,h,p1)
 pr={"s":fl(h,le)+sf,"d":_dm(a,h,p1,le)+sf}
 if (a1:=_ar(a,h,p1)) is not None:pr["a"]=a1+sf
 if ul:
  sfl,wa=_dec(wc,h,p1,p2,p2f,min(nt,512),0);lel,_=_fs(wa,h,p1,(.08,.3,.75));ws=wc[-max(wa.size,2*p1,256):]
  pr["l"]=(mx(0.,N.exp(cl(_dm(wa,h,p1,lel,.9)+sfl,ws.min()-3.,ws.max()+3.))-cg)-sh)/sc
 if 1<ps0<=zc.size:pr["n"]=zc[-ps0:][ar(h)%ps0]
 qi=_im(yr,v,h,p1,sh,sc,full) if ui else None
 if qi is not None:pr["i"]=qi[4].copy() if full else qi
 fb=zc[-1]
 for k,val in pr.items():
  if not fi(val).all():pr[k]=fl(h,fb)
 return pr,(al,a,qi)

def _gm(em,hv,ht,al):
 hr=max(hv,min(ht,64));g0=min(.5,max(0.,lg(max(1.,sq(1.+al*al*max(1,hr-1))))/lg(max(2,hr))))
 nt=fi(em).sum()
 if hv<6 or nt<16:return g0
 ed=N.unique(N.round(N.geomspace(1,hv+1,min(8,max(3,hv//3))+1)).astype(int));hb,sb=[],[]
 for a,b in zip(ed[:-1],ed[1:]):
  s=ab(em[:,a-1:b-1]);s=s[fi(s)]
  if s.size<3:continue
  ms=_md(s);ms=ms if ms>1e-9 else s.mean()*.8453
  if ms>1e-9:hb.append(sq(a*(b-1)));sb.append(ms)
 if len(hb)<3:return g0
 lx=N.log(hb);lxc=lx-lx.mean();den=lxc@lxc
 if den<=1e-12:return g0
 we=min(.8,nt/(nt+40.)) if hv>=8 else .3
 return min(.5,max(0.,we*min(.5,max(0.,(lxc@N.log(sb))/den))+(1.-we)*g0))

def predict(y,H,m,freq):
 H=int(H)
 if H<=0:return N.empty((9,0))
 a0=N.asarray(y,float).ravel();ok=fi(a0);a0=wh(ok,a0,N.nan);fn=fnz(ok)
 if not fn.size:return zf((9,H))
 lv=a0[fn[-1]];arr=a0[fn[0]:][-8192:];m0=min(int(m),100000) if m and fi(m) and m>=1 else 1
 fv=arr[fi(arr)]
 if not fv.size:return fl((9,H),lv)
 lo,hi=fv.min(),fv.max();ma=max(abs(lo),abs(hi))
 if not fi(ma) or ma==0:return zf((9,H))
 asub=ab(fv[::max(1,fv.size//512)]);ref=_md(asub) or _pc(asub,90) or ma
 ps=ref if ref>1e60 or ref<1e-60 else 1.
 yw=wh(fi(arr),cl(arr/ps,-1e150,1e150),N.nan) if ps!=1 else arr.copy()
 fv=yw[fi(yw)];lo,hi=fv.min(),fv.max()
 if fv.size==1 or hi==lo:return fl((9,H),lo*ps)
 nn=lo>=0;v=fi(yw);yi=_imp(yw,v,m0);n=yi.size;sh=_md(fv);ad=ab(fv-sh);sc=_md(ad);eps=1e-12*max(1.,abs(sh))
 if sc<=eps:sc=_pc(ad,90)
 if sc<=eps:sc=max(abs(hi-sh),abs(lo-sh),1e-12)
 yi=cl(yi,sh-1e8*sc,sh+1e8*sc)
 if nn:yi=mx(yi,0.)
 zr=(yi-sh)/sc
 if n<8:
  pt0=_ses(zr,.4,_md(zr))[-1] if n>=4 else .5*(_md(zr)+zr[-1])
  sg=max(_mad(N.diff(zr)),.5*_mad(zr),.1*(zr.max()-zr.min()),1e-6)
  return _fin((sh+sc*(pt0+(1.15*sg*N.sqrt(1.+.16*ar(H)))[None,:]*_T5[:,None]))*ps,sh*ps,nn)
 zc=_ds(zr,m0,nn and (fv<=0).mean()>=.25);rsh=0;cp,dl=_cp(zc,m0)
 if cp>0 and v[cp:].sum()>=5:
  mp=max(24,2*m0) if m0>1 else 20
  if n-cp>=mp and v[cp:].sum()>=min(mp,12):zc,zr,yi,v=[x[cp:] for x in(zc,zr,yi,v)];n=zc.size
  elif n-cp>=4:zc[:cp]+=dl;zr[:cp]+=dl;rsh=1
 p1,p2,p2f=_pr(zc,m0,freq);vf=yi[v]
 zf0=(vf<=0).mean() if nn and vf.size else 0.;pfv=vf[vf>0] if nn else vf
 ui=nn and zf0>=.25 and pfv.size>0;sp=lo>0 and not rsh and vf.size>0 and vf.min()>0
 ul=cg=0.
 if sp and vf.max()/max(vf.min(),1e-12)>2:ul=1
 elif nn and not rsh and zf0<.25 and pfv.size>=10 and (p50:=_md(pfv))>0 and _pc(pfv,90)/p50>2.5:ul,cg=1,.5*p50
 wc=N.log(mx((mx(sh+sc*zc,0.) if nn else sh+sc*zc)+cg,1e-12*max(1.,sc))) if ul else None
 ip2=int(p2+.5);d2=p2>1.5 and not p2f;ps0=ip2 if d2 and n>=ip2 else (p1 if 1<p1<=n else (m0 if 1<m0<=n else 0))
 cfg=(p1,p2,p2f,ul,cg,ui,ps0,sh,sc);mt=max(16,2*p1) if p1>1 else 12
 if d2 and n>=2*ip2+16:mt=max(mt,ip2+p1)
 if n<mt+4:mt=max(8,p1+2) if p1>1 else 8
 av,og,hv=n-mt,[],0
 if av>=4:
  hv=min(H,max(4,av//2))
  if av<=hv:og=[n-hv]
  else:
   mr=2 if hv>=96 or (n>1536 and hv>=48) else (3 if n>400 or hv>=24 else 4)
   og=sorted({int(x+.5) for x in N.linspace(max(mt,n-mr*hv),n-hv,min(mr,max(2,int(av/max(1.,.75*hv)))))})
 nc=640 if hv>=256 else 512;fls,ols=[],[]
 for o in og:
  if v[o:o+hv].any():fls.append(_fit(zc[:o],wc[:o] if ul else None,yi[:o],v[:o],hv,cfg,nc,0)[0]);ols.append(o)
 nf=max(640 if H>=256 else 512,min(n,10*p1,2048) if p1>1 and n>=4*p1 else 0)
 fp0,(as_,af,qi)=_fit(zc,wc,yi,v,H,cfg,nf,1);mns=list(fp0)
 if fls:
  com=[k for k in mns if all(k in fp for fp in fls)] or mns
  nv=sum(v[o:o+hv].sum() for o in ols);fw=[.85**(len(fls)-1-i) for i in range(len(fls))];sfw=sum(fw)
  los={k:sum(w*(mn(e,_pc(e,98)) if e.size>=50 else e).mean() for w,fp,o in zip(fw,fls,ols) for e in(ab(zc[o:o+hv][v[o:o+hv]]-fp[k][v[o:o+hv]]),))/sfw for k in com}
  lm=min(los.values());tau=min(12.,max(3.,2.+.6*sq(max(1,nv))))
  rw={k:(1. if los[k]<=1e-12 else 0.) if lm<=1e-12 else math.exp(-tau*min(50.,(los[k]-lm)/lm)) for k in com}
  sw=sum(rw.values())+1e-12;wts={k:rw[k]/sw for k in com}
 else:p0=dict(s=4,d=2.5,a=2,l=1.5,i=3.5,n=1);sw=sum(p0.get(k,1) for k in mns);wts={k:p0.get(k,1)/sw for k in mns}
 wi=wts.get("i",0) if ui else 0;cn=[k for k in wts if k!="i"];wcs=sum(wts[k] for k in cn)
 cw={"s":1.} if wcs<=1e-9 else {k:wts[k]/wcs for k in cn};zm=sum(wk*fp0[k] for k,wk in cw.items())
 lvf=_ses(af,as_,_md(af[:max(3,p1)]));vp=az=None
 if p1>1 and af.size>=4*p1:
  kc=min(af.size//p1,10);e1=N.r_[0.,ab(af[1:]-lvf[:-1])]
  v0=_m0(e1[-kc*p1:].reshape(kc,p1));vm0=v0.mean()
  if vm0>1e-9 and (v0/vm0).std()>.22:vp=cl((kc*(v0/vm0)+4)/(kc+4),.05,3)
 if nn and p1>1 and n>=3*p1:
  kz=min(n//p1,12);vb=v[-kz*p1:].reshape(kz,p1);vcp=vb.sum(0)
  az=(vcp>=3)&((((yi[-kz*p1:].reshape(kz,p1)<=0)&vb).sum(0)/mx(vcp,1))>=.95)
  if vp is not None and az.any():vp=wh(az,0.,vp)
 uq=sp and cg==0 and cw.get("l",0)>=.5;ae=min(as_,.85)*(.8 if cw.get("a",0)>.45 else 1.);ey=1e-12*max(1.,lo);er=[]
 for fp,o in zip(fls,ols):
  vm=v[o:o+hv];zp=sum(wk*fp[k] for k,wk in cw.items())
  if uq:r=wh(vm,N.log(wh(vm,mx(yi[o:o+hv],ey),1.))-N.log(mx(sh+sc*zp,ey)),N.nan)
  else:
   r=wh(vm,zr[o:o+hv]-zp,N.nan)
   if vp is not None:vpf=vp[(o-n+ar(hv))%p1];r=wh(vpf>0,r/mx(vpf,.05),N.nan)
  er.append(r)
 ha=ar(H)+1.
 if er:
  em=N.vstack(er);gam=_gm(em,hv,H,ae)
  ua=(em/((ar(hv)+1.)**gam)[None,:]).ravel();ua=ua[fi(ua)];gf=ha**gam
 else:ua,gf=N.empty(0),N.sqrt(1.+ae*ae*(ha-1.))
 ie1=af[1:]-lvf[:-1] if af.size>1 else zf(1);ig=max(_mad(ie1),.5*ab(ie1).mean());nu=ua.size
 if nu>=4:
  qe=_q9(ua);su=_mad(ua)
  if su<=1e-12:su=_pc(ab(ua-qe[4]),80)*.53
  if su<=1e-12 and not uq:su=max(.5*ig,1e-6)
  wq=nu/(nu+20.);dq=(wq*(qe-qe[4])+(1.-wq)*(su*_T5))*(1.03*sq(1.+2./max(4,nu)))
 else:dq=(max(_mad(N.diff(wc)),1e-6) if uq else max(ig,.25*_mad(N.diff(zr)),1e-6))*_T5*1.12
 if rsh:dq=dq*1.15
 if uq:qc=(mx(sh+sc*zm,ey)[None,:]*N.exp(cl(gf[None,:]*dq[:,None],-4.5,4.5))-sh)/sc
 else:qc=zm[None,:]+((vp[ar(H)%p1] if vp is not None else N.ones(H))*gf)[None,:]*dq[:,None]
 qz=(1.-wi)*qc+wi*qi if ui and qi is not None and wi>1e-6 else qc
 qo=(sh+sc*qz)*ps
 if nn and az is not None:qo[:,az[ar(H)%p1]]=0.
 return _fin(qo,sh*ps,nn)
