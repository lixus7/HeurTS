# Robust seasonal + persistence probabilistic forecaster. See report.md for the reasoning.
import math
import numpy as np
from scipy.optimize import nnls
QS = np.arange(1,10)/10.0
NZ = np.array([-1.2816,-.8416,-.5244,-.2533,0,.2533,.5244,.8416,1.2816])
def periods(m,freq,n):
 f = str(freq or '').split('-')[0].strip()
 k = 0
 while k<len(f) and (f[k].isdigit() or f[k]=='.'):
  k += 1
 mult = float(f[:k]) if f[:k].strip('.') else 1.0
 mult = mult if mult>0 else 1.0
 u = f[k:]
 sec = {'S': 1,'s': 1,'T': 60,'min': 60,'H': 3600,'h': 3600}.get(u,0)
 c,day = [],0
 if sec:
  sec *= mult
  d = 86400/sec
  if d>=4 and abs(d-round(d))<1e-6:
   day = int(round(d))
   c += [day,7*day]
  hr = 3600/sec
  if hr>=6 and abs(hr-round(hr))<1e-6:
   c.append(int(round(hr)))
 else:
  c += [round(v/mult) for v in {'D': (7,365.25),'B': (5,261),'W': (52.18,),'M': (12,),'Q': (4,)}.get(u[:1],())]
 m = int(m) if m and m>1 else 1
 if m>1:
  c.append(m)
 ps = []
 for p in sorted(set(int(v) for v in c)):
  if p>=2 and n>=2*p and not (ps and p<1.1*ps[-1]):
   ps.append(p)
 if day and n>=3*day:
  p0 = day
 elif u[:1]=='D' and mult==1 and 7 in ps:
  p0 = 7
 elif m in ps:
  p0 = m
 else:
  p0 = ps[0] if ps else 1
 return ps,p0,(day if p0==day else 0)
def csum(x):
 return np.concatenate(([0.0],np.cumsum(x)))
def smooth_c(X,w):
 p = X.shape[-1]
 w = min(w,(p-1)//2)
 if w<1:
  return X
 Z = np.concatenate((X[...,-w:],X,X[...,:w]),-1)
 C = np.cumsum(Z,-1)
 out = C[...,2*w:].copy()
 out[...,1:] -= C[...,:p-1]
 return out/(2*w+1)
def wquant(v,w,q):
 o = np.argsort(v,kind='stable')
 v,w = v[o],w[o]
 c = np.cumsum(w)-0.5*w
 return np.interp(q,c/w.sum(),v)
def fill(x,ok,p):
 n = len(x)
 if ok.all():
  return x
 b = max(p,5)
 pos,lev = [],[]
 idx = np.flatnonzero(ok)
 blk = (n-1-idx)//b
 cut = np.flatnonzero(np.diff(blk))+1
 for g in np.split(idx,cut):
  if len(g)>=0.3*b or len(idx)<3*b:
   pos.append(g.mean())
   lev.append(np.median(x[g]))
 if not pos:
  pos,lev = [0.0],[np.median(x[idx])]
 L = np.interp(np.arange(n),pos,lev)
 out = x.copy()
 bad = np.flatnonzero(~ok)
 out[bad] = L[bad]
 if p>1 and n>=2*p:
  K = min(n//p,30)
  R = (x-L)[n-K*p:].reshape(K,p)
  S = np.sort(R,0)
  c = np.isfinite(R).sum(0)
  i = np.arange(p)
  md = 0.5*(S[np.maximum((c-1)//2,0),i]+S[np.minimum(c//2,K-1),i])
  md = np.where(c>=2,md,0.0)
  md = np.where(np.isfinite(md),md,0.0)
  out[bad] += md[(bad-(n-K*p))%p]
 return out
def tame(x,p):
 n = len(x)
 K = min(n//p,60)
 if p<2 or K<4:
  return x
 X = x[n-K*p:].reshape(K,p)
 c = np.median(X,1,keepdims=True)
 R = X-c
 ph = np.median(R,0)
 R = R-ph
 s = 1.4826*smooth_c(np.median(np.abs(R),0),max(1,p//24))
 s = np.maximum(s,0.3*np.mean(s))+0.02*np.mean(np.abs(R))+1e-9
 bad = (np.abs(R)>4*s).ravel()
 if bad[-1]:
  g = np.flatnonzero(~bad)
  bad[(g[-1]+1 if len(g) else 0):] = False
 if not bad.any() or bad.mean()>0.1:
  return x
 Y = np.clip(R,-4*s,4*s)+ph+c
 out = x.copy()
 seg = out[n-K*p:]
 seg[bad] = Y.ravel()[bad]
 return out
def template(x,p,H):
 n = len(x)
 K = min(n//p,45)
 X = x[n-K*p:].reshape(K,p)
 mu = X.mean(1)
 pos = (np.arange(K)+0.5)*p-0.5
 a = np.concatenate(([mu[0]-0.5*(mu[1]-mu[0])],mu,[mu[-1]+0.5*(mu[-1]-mu[-2])]))
 L = np.interp(np.arange(K*p),np.concatenate(([pos[0]-p],pos,[pos[-1]+p])),a).reshape(K,p)
 X = X-L
 X = X-X.mean(1,keepdims=True)
 if K>=4:
  md = np.median(X,0)
  s = 1.4826*smooth_c(np.median(np.abs(X-md),0),max(1,p//24))
  s = s+0.1*np.mean(np.abs(X-md))
  X = np.clip(X,md-2.5*s,md+2.5*s)
 age = np.arange(K)[::-1]
 hls = [4.0,12.0,40.0]
 W = [0.5**(age/v) for v in hls]
 if K>=5:
  k0 = max(2,K//3)
  err = []
  lag = np.arange(K)[:,None]-np.arange(K)[None]
  for v in hls:
   A = np.where(lag>0,0.5**(np.maximum(lag,0)/v),0.0)[k0:]
   A /= A.sum(1,keepdims=True)
   err.append(np.abs(X[k0:]-A@X).mean()+1e-12)
  e = np.array(err)
  g = (e/e.min())**-20.0
 else:
  g = np.array([0.0,1.0,0.0])
 g = g/g.sum()
 w = sum(gi*wi/wi.sum() for gi,wi in zip(g,W))
 s2 = float((w*w).sum())
 sw = max(1,p//16) if p>=12 else 0
 Xs = smooth_c(X,sw) if sw else X*0
 T,kk,tot = np.zeros(p),0.0,1e-12
 for Z in ((Xs,X-Xs) if sw else (X,)):
  t = w@Z
  E = float((t*t).mean())
  N = float((w@(Z-t)**2).mean())/max(1-s2,0.1)*s2
  k = max(0.0,1-2*N/E) if E>1e-14 else 0.0
  T += k*t
  kk += k*E
  tot += E
 st = (n-K*p)%p
 return T[(np.arange(n+H)-st)%p],kk/tot,1/s2
def lsq(B,y):
 G = B.T@B
 G[np.diag_indices_from(G)] += 1e-6*len(y)
 return np.linalg.solve(G,B.T@y)
def trig(F,t):
 Z = np.empty((len(t),len(F)),complex)
 Z[0] = np.exp(2j*np.pi*F*t[0])
 Z[1:] = np.exp(2j*np.pi*F)
 Z = np.cumprod(Z,0)
 return np.hstack((Z.real,Z.imag))
def sines(y,fr,kmax,passes,trace=None):
 N = len(y)
 t = np.arange(N)-0.5*(N-1)
 win = np.hanning(N)
 nf = 4096 if N>700 else 2048
 res,fr,co,last = y,list(fr),None,np.inf
 lo,hi = int(nf*3.0/N),int(nf*0.42)
 grow = kmax>len(fr)
 while True:
  if grow:
   S = np.abs(np.fft.rfft(res*win,nf))[lo:hi]
   fr.append((lo+int(np.argmax(S)))/nf)
  F = np.array(fr)
  for _ in range(passes):
   B = trig(F,t)
   k = len(F)
   co = lsq(B,y)
   res = y-B@co
   J = (B[:,:k]*co[k:]-B[:,k:]*co[:k])*(2*np.pi*t[:,None])
   sc = np.sqrt((J*J).mean(0))+1e-12
   q = lsq(np.hstack((B,J/sc)),res)
   F = np.clip(F+np.clip(q[2*k:]/sc,-0.3/N,0.3/N),1.0/N,0.49)
  B = trig(F,t)
  co = lsq(B,y)
  res = y-B@co
  fr = list(F)
  if trace is not None:
   trace.append((F,co))
  E = res@res
  if not grow or len(fr)>=kmax or E>0.975*last:
   return F,co
  last = E
def oscill(r,H):
 n = len(r)
 N = min(n,1024)
 if N<90:
  return None
 y = r[-N:]
 w = N//6
 c = csum(y)
 i = np.arange(N)
 a,b = np.maximum(i-w,0),np.minimum(i+w+1,N)
 y = y-(c[b]-c[a])/(b-a)
 sd = np.sqrt((y*y).mean())
 if sd<1e-9:
  return None
 y = np.clip(y,-4*sd,4*sd)
 M = 2*N//3
 S = np.abs(np.fft.rfft(y[:M]*np.hanning(M)))**2
 if np.sort(S)[-6:].sum()<0.2*S.sum():
  return None
 tr = []
 sines(y[:M],[],min(8,M//25),1,tr)
 te = np.arange(M,N)-0.5*(M-1)
 v = y[M:]
 sst = (v*v).sum()+1e-12
 best,bg = None,0.15
 for F,co in tr:
  g = 1-((v-trig(F,te)@co)**2).sum()/sst
  if g>bg:
   best,bg = (F,co),g
 if best is None:
  return None
 f = trig(best[0],te)@best[1]
 amp = min(1.0,max(0.0,float(f@v/(f@f+1e-12))))
 F,co = sines(y,best[0],len(best[0]),2)
 out = np.zeros(n+H)
 out[n-N:] = amp*trig(F,np.arange(N+H)-0.5*(N-1))@co
 return out
def gsum(tau,k):
 q = -math.expm1(-1/tau)
 return k*(2-q)/q+2*(1-q)*np.expm1(-k/tau)/q**2
def struct_level(r,ws,H):
 n = len(r)
 c = csum(r)
 Ls,L = [],1
 while L<=n//5:
  Ls.append(L)
  L *= 2
 Ls = np.array(Ls,float)
 B = []
 for L in Ls.astype(int):
  d = (c[2*L:]-2*c[L:-L]+c[:-2*L])/L
  B.append((np.abs(d).mean())**2*math.pi/2)
 B = np.array(B)+1e-10
 taus = [1.5]
 while taus[-1]*4<n:
  taus.append(taus[-1]*4)
 taus.append(4.0*n)
 A = np.array([(4*gsum(q,Ls)-gsum(q,2*Ls))/Ls**2 for q in taus]).T
 A = np.hstack((2/Ls[:,None],A))
 wt = np.sqrt(np.minimum(n/Ls,100.0))/B
 nr = np.sqrt(((A*wt[:,None])**2).sum(0))
 a = nnls(A*wt[:,None]/nr,B*wt)[0]/nr
 w = np.array(ws,float)
 J = len(w)
 mn,mx = np.minimum.outer(w,w),np.maximum.outer(w,w)
 C = a[0]/mx
 h = np.arange(1,H+1)[:,None]
 R = np.zeros((H,J))
 for ak,q in zip(a[1:],taus):
  if ak>0:
   C = C+ak*(gsum(q,mn)+gsum(q,mx)-gsum(q,mx-mn))/2/(mn*mx)
   R += ak*np.exp(-h/q)*np.expm1(-w/q)/(w*math.expm1(-1/q))
 s = np.trace(C)/J+1e-12
 G = np.ones((J+1,J+1))
 G[:J,:J] = C/s+1e-9*np.eye(J)
 G[J,J] = 0
 return np.linalg.solve(G,np.vstack((R.T/s,np.ones(H))))[:J].T
def ets(y,p,H):
 n = len(y)
 pos = y.min()>0
 S = np.ones(p) if pos else np.zeros(p)
 if p>1 and n>=2*p:
  c = csum(y)
  i = np.arange(n)
  a = np.clip(i-p//2,0,n-p)
  L = (c[a+p]-c[a])/p
  L2 = (c[np.clip(a+1-p%2,0,n-p)+p]-c[np.clip(a+1-p%2,0,n-p)])/p
  L = 0.5*(L+L2)
  q = p//2
  sl = (L[n-q-1]-L[q])/max(n-2*q-1,1)
  L = L+sl*(np.minimum(i-q,0)+np.maximum(i-(n-q-1),0))
  L = np.maximum(L,0.1*y.min()) if pos else L
  D = np.log(y/L) if pos else y-L
  K = n//p
  D = D[n-K*p:].reshape(K,p)
  md = np.median(D,0)
  md = md-md.mean()
  E = (md*md).mean()
  N = ((D-md)**2).mean()/max(K-1,1)*1.3
  md = md*(max(0.0,1-1.5*N/E) if E>1e-14 else 0.0)
  S = np.exp(md) if pos else md
 ph = (np.arange(n+H)-n)%p
 z = y/S[ph[:n]] if pos else y-S[ph[:n]]
 al,be,fi = [v.ravel() for v in np.meshgrid([.1,.2,.35,.55,.8,1.0],
             [0,.05,.15,.35],[.8,.9,.97,1.0],indexing='ij')]
 k0 = min(n,max(4,min(n//4,10)))
 b0 = float(np.median(np.diff(z[:k0]))) if k0>2 else 0.0
 l = np.full(len(al),float(np.median(z[:k0]))-b0*(k0-1)/2-b0)
 b = np.full(len(al),b0)
 Ls,Bs = np.empty((n,len(al))),np.empty((n,len(al)))
 for t in range(n):
  f = l+fi*b
  e = z[t]-f
  l = f+al*e
  b = fi*b+al*be*e
  Ls[t],Bs[t] = l,b
 G = np.cumsum(fi[None]**np.arange(1,H+1)[:,None],0)
 hs = np.unique(np.linspace(1,min(H,max(1,n//2)),8).astype(int))
 s0 = max(2,n//4)
 er,cnt = 0.0,0
 for h in hs:
  t = np.arange(s0,n-h)
  if len(t)<2:
   continue
  er = er+np.abs(z[t+h][:,None]-Ls[t]-Bs[t]*G[h-1]).mean(0)
  cnt += 1
 g = np.ones(len(al)) if not cnt else (er+1e-9*np.abs(z).mean()+1e-300)
 g = (g/g.min())**-8.0
 g /= g.sum()
 f = (Ls[-1]+Bs[-1]*G)@g
 return f*S[ph[n:]] if pos else f+S[ph[n:]]
def predict(y,H,m,freq):
 H = int(H)
 y = np.asarray(y,float).ravel()[-8192:].copy()
 y[~np.isfinite(y)] = np.nan
 g = np.flatnonzero(np.isfinite(y))
 if len(g)==0:
  return np.zeros((9,H))
 y = y[g[0]:]
 ref = float(np.nanmax(np.abs(y)))
 if len(g)==1 or np.nanmax(y)==np.nanmin(y) or ref==0:
  return np.full((9,H),y[g[-1]-g[0]])
 try:
  with np.errstate(all='ignore'):
   Q = core(y/ref,H,m,freq)
  if not np.isfinite(Q).all():
   raise ValueError
 except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError):
  v = y[np.isfinite(y)]/ref
  d = np.median(np.abs(np.diff(v))) if len(v)>1 else 0.0
  Q = v[-1]+np.outer(NZ,d*np.sqrt(np.arange(1,H+1)))
  Q = np.clip(Q,v.min() if v.min()>=0 else -2,2)
 return np.sort(Q,0)*ref
def core(y,H,m,freq):
 n = len(y)
 ps,p0,day = periods(m,freq,n)
 ok = np.isfinite(y)
 v = y[ok]
 nonneg = v.min()>=0
 lo,hi = np.quantile(v,[.05,.98])
 tf = nonneg and len(v)>=40 and hi>1.5*lo
 if tf:
  s0 = float(np.median(v[v>0]))
  x = np.arcsinh(y/s0)
  off = 0.0
 else:
  s0,x,off = 1.0,y,float(np.median(v))
 vx = x[ok]-off
 sc = float(np.mean(np.abs(vx-np.median(vx))))+1e-12
 x = (x-off)/sc
 x = fill(x,ok,p0)
 pa = 7*day if day and n>=28*day else p0
 xc = tame(x,pa)
 r,comps,infl,kday = xc,[],1.0,0.0
 for p in ps:
  T,k,Ke = template(r,p,H)
  if k>0:
   r = r-T[:n]
   comps.append((p,T))
   f = min(k/Ke,0.4)
   infl *= math.sqrt((1+f)/(1-f))
  if p==p0:
   kday = k
 osc = oscill(r,H)
 if osc is not None:
  r = r-osc[:n]
  comps.append((10**9,osc))
 TT = sum((c[1] for c in comps),np.zeros(n+H))
 rr = x-TT[:n]
 c1 = csum(r)
 def gap(z,l):
  return float(np.abs(z[l:]-z[:-l]).mean())+1e-9 if len(z)>l else 1e-9
 l = max(1,min(H,n//5))
 b = max(1,min(p0,l//3))
 sm = (c1[b:]-c1[:-b])/b
 rat = math.log2(gap(sm,2*l)/gap(sm,l)) if len(sm)>2*l+2 else 0.4
 D = min(1.0,max(0.0,(rat-0.12)/0.3))
 tr = min(1.0,max(0.0,(n-20)/150))
 D = tr*D+(1-tr)*0.9
 lg = min(13,max(2,n//4))
 a1,a2 = gap(r,1)**2,gap(r,lg)**2
 q = max((a2-a1)/(lg-1),1e-4*a1)
 rho = q/max((a1-q)/2,1e-6*a1)
 kg = (-rho+math.sqrt(rho*rho+4*rho))/2 if rho<1e4 else 1.0
 Wn = max(1.0,2/max(kg,0.01)-1)
 bl = max(p0,8)
 Kb = n//bl
 rc = r
 if Kb>=4:
  md = np.median(r[n-Kb*bl:].reshape(Kb,bl),1)
  mm = np.median(md)
  widen = 1+4*D/max(1.02-D,0.02)
  sb = 1.4826*np.median(np.abs(md-mm))+0.1*np.mean(np.abs(md-mm))
  base = np.clip(md,mm-1.5*widen*sb,mm+1.5*widen*sb)
  bi = np.maximum(Kb-1-(n-1-np.arange(n))//bl,0)
  base,md = base[bi],md[bi]
  dv = np.abs(r-md)
  sp = 1.4826*np.median(dv)+0.1*dv.mean()
  rc = np.clip(r,base-widen*sp,base+widen*sp)
 c2 = csum(rc)
 ws = [1]
 while ws[-1]*3<n:
  ws.append(ws[-1]*3)
 if ws[-1]>0.6*n and len(ws)>1:
  ws.pop()
 ws.append(n)
 wv = np.array(ws[:-1],float)
 keep = wv/(wv+(Wn-1)/3)
 rare = D+(1-D)*n/(n+3*wv)
 def tails(t):
  M = np.empty((len(t),len(ws)))
  for j,w in enumerate(ws):
   a = np.maximum(t-w,0)
   c = c1 if w<=max(p0,3) else c2
   M[:,j] = (c[t]-c[a])/(t-a)
  return M
 week = bool(day) and n>=14*day
 if week:
  nd = min(n//day,56)
  Y = xc[n-nd*day:].reshape(nd,day)
  Y = Y-Y.mean(1,keepdims=True)
  nt = min(nd-1,42)
  Dd = np.full((nt,14,day),np.nan)
  for gg in range(1,15):
   k = min(nt,nd-gg)
   Dd[:k,gg-1] = np.abs(Y[nd-k:]-Y[nd-k-gg:nd-gg])[::-1]
  Dd = smooth_c(Dd,max(1,day//12))
  fin = np.isfinite(Dd[:,:,0])
  Dd[~fin] = 0.0
  cs_,cn_ = np.zeros((7,14,day)),np.zeros((7,14))
  for k in range(7):
   cs_[k] = Dd[k::7].sum(0)
   cn_[k] = fin[k::7].sum(0)
  tab = (0.7*cs_+0.3*cs_.mean(2)[...,None]+1.5*cs_.sum(0)/np.maximum(cn_.sum(0),1)[:,None]).ravel()
  Dr,fin,cn_ = Dd.ravel(),fin.ravel(),cn_.ravel()
 def shapes(t,h):
  F = np.zeros((len(t),3))
  if p0<2:
   return F
  a = (h-1)//p0+1
  in_ = (h-1)%p0
  def dev(c,z,k):
   v = k.ndim>1
   s = (t[:,None] if v else t)+((a[:,None] if v else a)-1-k)*p0
   good = s>=0
   s = np.maximum(s,0)
   return (z.take(s+(in_[:,None] if v else in_))-(c.take(s+p0)-c.take(s))/p0)*good,good
  F[:,0] = dev(c1,r,a)[0]
  F[:,1] = dev(c1,r,7*((a-1)//7+1) if day else a+1)[0]
  if week:
   a_ = a[:,None]
   G = np.empty((len(t),16),int)
   G[:,:14] = a_+np.arange(14)
   G[:,14:] = 7*((a_+13)//7)+[7,14]
   V,good = dev(cx,xc,G)
   gi = np.where(G<=14,G-1,(G-1)%7+7)
   e = n-t-h
   dd = e//day
   ph = (day-1-e%day)[:,None]
   k = (dd%7)[:,None]*14+gi
   S,C = tab.take(k*day+ph),cn_.take(k)
   own = np.flatnonzero((dd>=0) & (dd<nt))
   k = dd[own][:,None]*14+gi[own]
   S[own] -= 0.7*Dr.take(k*day+ph[own])
   C[own] -= fin.take(k)
   W = ((np.maximum(C,0)+1.5)/(S+0.03))**2
   W *= W*good
   o = np.argsort(V.astype(np.float32),1)+16*np.arange(len(t))[:,None]
   V,W = V.take(o),W.take(o)
   W /= W.sum(1,keepdims=True)+1e-30
   cw = np.cumsum(W,1)
   W = np.maximum(np.minimum(cw,.75)-np.maximum(cw-W,.25),0)
   f = (W*V).sum(1)/np.maximum(W.sum(1),1e-12)
   s = t+(a-1)*p0
   sh = TT[np.minimum(s+in_,n+H-1)]
   e2 = np.minimum(s+p0,n+H)
   s2 = e2-p0
   F[:,2] = np.where(good.sum(1)>=7,f-(sh-(cT[e2]-cT[s2])/p0),0.0)
  return F
 cx,cT = csum(xc),csum(TT)
 sp = np.ones(n+H)
 for p in ps:
  K = min(n//p,40)
  if K<4 or p<p0:
   continue
  R = (rr/sp[:n])[n-K*p:].reshape(K,p)
  R = R-np.median(R,1,keepdims=True)
  d = np.abs(R-np.median(R,0))
  d = np.minimum(d,6*d.mean()).mean(0)
  if p>=12:
   d = smooth_c(d,max(1,p//24))
  d = (K*d/(d.mean()+1e-12)+4)/(K+4)
  sp = sp*d[(np.arange(n+H)-(n-K*p))%p]
 Wv = max(p0,20)
 dv = np.abs(np.diff(r,prepend=r[0]))/sp[:n]
 dv = np.minimum(dv,8*dv.mean()+1e-12)
 cv = csum(dv)
 vm = dv.mean()+1e-9
 def width(t,h):
  a = np.maximum(t-Wv,0)
  g_ = ((cv[t]-cv[a])+5*vm)/(t-a+5)/vm
  return sp[t+h-1]*np.clip(g_,.25,4)**(0.6*np.exp(-h/(3.0*Wv)))
 edges = [1]
 while edges[-1]*2<=H:
  edges.append(edges[-1]*2)
 if len(edges)>2 and H-edges[-1]+1<0.4*edges[-1]:
  edges.pop()
 edges.append(H+1)
 tmin = max(3,n//6,min(2*p0,n//3))
 tmin = min(tmin,n-1)
 ts,hh,bk,spans,cen = [],[],[],[],[]
 for i in range(len(edges)-1):
  lo_,hi_ = edges[i],edges[i+1]-1
  hs = np.unique(np.linspace(lo_,hi_,min(6,hi_-lo_+1)).round().astype(int))
  cen.append(math.sqrt(lo_*hi_))
  spans.append(max(0,n-int(hs[0])-tmin +1))
  for j,h in enumerate(hs):
   av = n-h-tmin +1
   if av<1:
    continue
   k = min(av,int(math.ceil(204/len(hs))))
   st = av/k
   t = n-h-((np.arange(k)+j/len(hs))*st).astype(int)
   t = t[ok[t+h-1]]
   ts.append(t)
   hh.append(np.full(len(t),h))
   bk.append(np.full(len(t),i))
 nb = len(cen)
 J = len(ws)-1
 def prior(h):
  dec = np.exp(-h[:,None]/(2.5*wv))
  return (D+(1-D)*dec)*keep*rare
 ap = np.array([0.0,0.0,0.5*kday])
 hf = np.arange(1,H+1)
 tf_ = np.full(H,n)
 Mf = tails(np.array([n]))[0]
 dF = Mf[:-1]-Mf[1:]
 Sf = shapes(tf_,hf)
 coef = np.zeros((nb,J+4))
 EQ = np.zeros((nb,9))
 have = np.zeros(nb,bool)
 rows = [None]*nb
 if ts:
  t,h,bk = np.concatenate(ts),np.concatenate(hh),np.concatenate(bk)
  M = tails(t)
  dM = M[:,:-1]-M[:,1:]
  Fs = shapes(t,h)
  tgt = rr[t+h-1]
  b0 = M[:,-1]+(prior(h)*dM).sum(1)+Fs@ap
  U = width(t,h)
  RW = 0.5**((n-t-h)/(0.4*n))
  cut = np.searchsorted(bk,np.arange(nb+1))
  psd = 0
  for i in range(nb):
   sl = slice(cut[i],cut[i+1])
   e0 = tgt[sl]-b0[sl]
   N = len(e0)
   if N<3:
    continue
   rw,u = RW[sl],U[sl]
   ne = min(N,max(1.0,spans[i]/(1+(cen[i]-1)*(0.3+0.7*D))))
   s = float(np.partition(np.abs(e0),N//2)[N//2])+0.05*float(np.abs(e0).mean())+1e-6
   X = np.empty((N,J+4))
   X[:,:J],X[:,J:J+3],X[:,J+3] = dM[sl],Fs[sl],s
   tau = np.array([.25]*J+[.35,.35,.25,.6])
   pen = np.diag(1/tau**2)
   de,er = np.zeros(J+4),e0
   if N>=8:
    for _ in range(2):
     w = rw/np.maximum(np.abs(er),0.5*s)
     w = w*(ne/N)/(1.2*s)/rw.mean()
     A = X.T*w
     de = np.linalg.solve(A@X+pen,A@e0)
     er = e0-X@de
   coef[i] = de
   coef[i,J+3] *= s
   z = er/u
   qe = wquant(z,rw,QS)
   md = qe[4]
   sd = 1.25*float((rw*np.abs(z-md)).sum()/rw.sum())
   k = ne/(ne+6.0)
   if psd:
    sd = k*sd+(1-k)*psd*(cen[i]/cen[i-1])**(0.5*D)
   psd = sd
   qe = k*(qe-md)+(1-k)*NZ*sd
   qe *= infl*(1+0.5/max(ne,2.0))
   EQ[i] = qe+md*ne/(ne+4.0)
   have[i] = True
   rows[i] = (tgt[sl]+TT[t[sl]+h[sl]-1],b0[sl]+X@de+TT[t[sl]+h[sl]-1],u,t[sl]+h[sl]-1,rw)
 if not have.any():
  sd = 1.25*gap(rr,1)
  EQ[0],have[0] = NZ*sd,True
 last = -1
 for i in range(nb):
  if have[i]:
   if last>=0:
    a,b = EQ[i][8]-EQ[i][0],EQ[last][8]-EQ[last][0]
    if a<0.95*b:
     c = EQ[i][4]
     EQ[i] = c+(EQ[i]-c)*(0.95*b/a) if a>1e-9 else c+EQ[last]-EQ[last][4]
   last = i
  elif last>=0:
   c = EQ[last][4]
   EQ[i] = c+(EQ[last]-c)*(cen[i]/cen[last])**(0.5*D)
   coef[i] = coef[last]
   have[i] = True
   last = i
 lh,lc = np.log(hf),np.log(np.array(cen))
 CO = np.array([np.interp(lh,lc,coef[:,j]) for j in range(J+4)]).T
 lev = Mf[-1]+(prior(hf)+CO[:,:J])@dF
 if n>200:
  lev2 = struct_level(r,ws,H)@Mf
  s = hf/(hf+n/4.0)*min(1.0,(n-200)/200.0)
  lev = (1-s)*lev+s*lev2
 med = lev+CO[:,J+3]+(Sf*(ap+CO[:,J:J+3])).sum(1)+TT[n:]
 uf = width(tf_,hf)
 QE = np.array([np.interp(lh,lc,EQ[:,j]) for j in range(9)])
 Q = med+QE*uf
 Kc = min(n//p0,max(28,90//p0+1))
 same = None
 if Kc>=5 and n>=12:
  lng = sum((c[1] for c in comps if c[0]>p0),np.zeros(n+H))
  st = n-Kc*p0
  z = (x-lng[:n])[st:]
  def clim(a,b):
   Z = z[a*p0:b*p0]
   P = [Z.reshape(-1,p0)]
   if p0>=20:
    P += [np.append(Z[1:],Z[-1]).reshape(-1,p0),np.append(Z[0],Z[:-1]).reshape(-1,p0)]
   Z = np.sort(np.vstack(P),0)
   N = len(Z)
   f = np.clip(QS*(N+1)-1,0,N-1)
   i = np.minimum(f.astype(int),N-2)
   f = (f-i)[:,None]
   return Z[i]*(1-f)+Z[i+1]*f,Z[0],Z[-1]
  k2 = Kc//2
  Qh = clim(0,Kc-k2)[0]
  Qa,mn,mx = clim(0,Kc)
  w8 = np.zeros(nb)
  for i in range(nb):
   if rows[i] is None:
    w8[i] = w8[i-1] if i else 0.0
    continue
   yy,mm,u,ix,rw = rows[i]
   s = ix>=n-k2*p0
   if s.sum()<5:
    w8[i] = 0.2*(1-D)
    continue
   yy,mm,u,ix,rw = yy[s],mm[s],u[s],ix[s],rw[s]
   q8 = Qh[:,(ix-st)%p0]+lng[ix]
   q1 = mm+EQ[i][:,None]*u
   pl = [((yy-v)*(QS[:,None]-(yy<v))@rw).sum() for v in (q8,q1)]
   w8[i] = min(.8,max(0.0,0.4+4*(1-pl[0]/(pl[1]+1e-12))))
  w = np.interp(lh,lc,w8)*min(1.0,(Kc-3)/8.0)
  ph = (hf-1)%p0
  Q = (1-w)*Q+w*(Qa[:,ph]+lng[n:])
  if p0>1 and Kc>=8:
   zr = x[st:].reshape(Kc,p0)
   one = zr.max(0)-zr.min(0)<1e-9
   if one.any():
    same = one[ph]
    Q[:,same] = zr[-1][ph[same]]
 a,b = x.min(),x.max()
 R = b-a
 Q = np.clip(Q,a-0.7*R,b+(0.4 if tf else 0.7)*R)
 Q = Q*sc+off
 if tf:
  Q = np.sinh(Q)*s0
 Q = np.sort(Q,0)
 a = 0.4*min(1.0,max(0.0,(250-n)/100.0))
 if a>0 and n>=5:
  yy = x*sc+off
  yy = np.sinh(yy)*s0 if tf else yy
  f = ets(np.maximum(yy,0) if nonneg else yy,p0,H)
  v0,v1 = v.min(),v.max()
  f = np.clip(f,v0-1.5*(v1-v0),v1+1.5*(v1-v0))
  if v0>0:
   k = np.clip(np.maximum(f,0.1*v0)/np.maximum(Q[4],0.1*v0),.2,5)
   sh = Q*(1+a*(k-1))
  else:
   sh = Q+a*(f-Q[4])
  Q = np.where(same,Q,sh) if same is not None else sh
 if nonneg:
  Q = np.maximum(Q,0)
  if (v==0).mean()>0.1:
   Q[Q<0.5*v[v>0].min()] = 0.0
 return Q
