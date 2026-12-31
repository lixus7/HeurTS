import math
import numpy as np
from numpy import maximum as mx, minimum as mn, arange, concatenate as cat, cumsum, abs as nab, zeros, clip, sqrt, exp, where, interp, median, stack, sort, array, round as rnd, argsort, outer, isfinite, linspace, ones, unique, diag_indices
from scipy.optimize import nnls
TAU = arange(1, 10)/10
# normal quantiles in units of the mean absolute deviation
G = array([-1.606, -1.055, -.657, -.3175, 0, .3175, .657, 1.055, 1.606])
def c01(x):
 return min(1., max(0., x))
def periods(m, freq, n):
 s = str(freq).split('-')[0].strip()
 i = 0
 while i < len(s) and s[i].isdigit():
  i += 1
 k, u = int(s[:i] or 1) or 1, s[i:]
 U = u.upper()
 if u[:2] in ('MS', 'ME') or u in ('M', 'BM', 'BMS', 'BME'):
  c = [12]
 elif U[:1] in ('Q', 'A', 'Y'):
  c = [4] if U[0] == 'Q' else []
 elif U[:1] == 'W':
  c = [52.18]
 elif U[:1] == 'B' and U != 'BH':
  c = [5, 261]
 elif U[:1] == 'D':
  c = [7, 365.25]
 else:
  d = {'H': 24, 'T': 1440, 'M': 1440, 'S': 86400}.get(U[:1], 0)
  c = [d, 7*d]
 c = [int(round(x/k)) for x in c]
 out = [m] if 1 < m <= n else []
 for p in c:
  if p > 1 and 2*p <= n and all(abs(p - q) > .03*q for q in out):
   out.append(p)
 return sorted(out)
def csm(A, w):
 if w <= 1:
  return A
 h = w//2
 P = cat([A[..., -h:], A, A[..., :h]], -1)
 c = cumsum(cat([zeros(A.shape[:-1] + (1,)), P], -1), -1)
 return (c[..., w:] - c[..., :-w])/w
def cma(x, p):
 n = len(x)
 c = cat([[0.], cumsum(x)])
 a = (c[p:] - c[:-p])/p
 if p % 2 == 0 and len(a) > 1:
  a = (a[1:] + a[:-1])/2
 L = p//2
 R = n - L - len(a)
 q = min(p, len(a) - 1)
 s0 = .5*(a[q] - a[0])/q if q > 0 else 0.
 s1 = .5*(a[-1] - a[-1 - q])/q if q > 0 else 0.
 return cat([a[0] - s0*arange(L, 0, -1), a, a[-1] + s1*arange(1, R + 1)])
def nmed(A):
 S = sort(A, 0)
 c = isfinite(S).sum(0)
 j = arange(A.shape[1])
 return where(c > 0, .5*(S[mx(c - 1, 0)//2, j] + S[mn(c//2, len(S) - 1), j]), np.nan)
def rsd(x):
 x = nab(x)
 return max(1.483*median(x), .6*x.mean())
def fill(z, ok, p):
 if ok.all():
  return z.copy()
 n = len(z)
 t = arange(n)
 med = zeros(p)
 if p > 1 and n >= 2*p:
  K = -(-n//p)
  A = np.full(K*p, np.nan)
  A[-n:] = z
  A = A.reshape(K, p)
  A = A[-40:]
  med = nmed(A)
  med = where(isfinite(med), med, np.nanmedian(z))
 s = med[(t - n) % p]
 i = np.flatnonzero(ok)
 d = (z - s)[i]
 w = min(len(d), max(5, min(p, 48)))
 c = cat([[0.], cumsum(d)])
 a = clip(arange(len(d)) - w//2, 0, len(d) - w)
 lev = (c[a + w] - c[a])/w
 out = z.copy()
 b = np.flatnonzero(~ok)
 out[b] = s[b] + interp(b, i, lev)
 return out
def wins(z, p):
 """pull one-off events back to the band of their phase"""
 n = len(z)
 K = n//p
 if p < 2 or K < 4:
  return z.copy()
 X = z[n - K*p:].reshape(K, p)
 rm = median(X, 1)[:, None]
 R = X - rm
 cm = median(R, 0)
 R = R - cm
 mad = median(nab(R), 0)
 sd = 1.483*csm(mad, max(1, p//12) | 1 if p >= 12 else 1)
 sd = mx(sd, .4*nab(R).mean())
 bad = (nab(R) > 4*sd).ravel()
 if not bad.any() or bad.mean() > .1:
  return z.copy()
 last = np.flatnonzero(~bad)[-1]
 v = (rm + cm + clip(R, -4*sd, 4*sd)).ravel()
 out = z.copy()
 j = np.flatnonzero(bad[:last])
 out[n - K*p + j] = v[j]
 return out
def tmpl(x, p):
 """periodic template; T[k] uses only the first k cycles"""
 n = len(x)
 K = n//p
 if K < 1:
  return None
 sw = (max(3, p//8) | 1) if p >= 12 else 1
 if K < 2:          # one cycle: cannot be verified
  d = x[-p:] - x[-p:].mean()
  T = np.tile(.35*csm(d, sw), (2, 1))
  k = .35
 else:
  d = (x - cma(x, p))[n - K*p:].reshape(K, p)
  if K >= 4:
   md = median(d, 0)
   e = d - md
   sd = nab(e).mean(0)
   sd = 1.25*mx(csm(sd, 3 if p >= 12 else 1), .3*sd.mean())
   d = md + clip(e, -2.5*sd, 2.5*sd)
  Ts, er, ne = [], [], []
  k0 = min(K - 1, max(1, K//4))
  for a in (.7, .88, .96):
   a = max(a, math.exp(-600/K))
   g = a**-arange(1., K + 1)
   w = (1 - 1/g)/(1 - a)
   N = cumsum(d*g[:, None], 0)/(g*w)[:, None]
   Ts.append(N)
   er.append(nab(d[k0:] - N[k0 - 1:-1]).mean() + 1e-12)
   ne.append(w[-1]**2*(1 - a*a)/(1 - a**(2*K)))
  er = array(er)
  w = (er.min()/er)**min(60, 2*K)
  w /= w.sum()
  T = zeros((K + 1, p))
  for a, N in zip(w, Ts):
   T[1:] += a*N
  neff = max(float(w@array(ne)), 1.3)
  D = d[-40:]
  S = csm(T, sw)
  Ds = csm(D, sw)
  def keep(t, X):
   E = (t*t).mean()
   return 0. if E <= 1e-18 else max(0., 1 - 2*((X - t)**2).mean()/(neff - 1)/E)
  if sw > 1:
   k = keep(S[-1], Ds)
   T = k*S + keep(T[-1] - S[-1], D - Ds)*(T - S)
  else:
   k = keep(T[-1], D)
   T = k*T
 T = T - T.mean(1)[:, None]
 C = cat([zeros((len(T), 1)), cumsum(T, 1)[:, :-1]], 1)
 K = len(T) - 1
 return dict(p=p, K=K, s0=n - K*p, T=T, C=C, k=k, on=bool(nab(T[-1]).max() > 1e-9), km=min(K, 3))
def sinus(r, Hx, p):
 """free-frequency sinusoids, kept only if they predict the last third"""
 n = len(r)
 nw = min(n, 1024)
 if nw < 80:
  return None
 x = r[-nw:]
 L = max(2*p, 25) if p > 1 else nw//4
 L = min(L, nw//3) | 1
 c = cat([[0.], cumsum(x)])
 i = arange(nw)
 a, b = mx(i - L//2, 0), mn(i + L//2 + 1, nw)
 x = x - (c[b] - c[a])/(b - a)
 s = nab(x).mean()
 if s < 1e-9:
  return None
 x = clip(x/s, -6, 6)
 n1 = 2*nw//3
 tt = i/nw
 def design(f, t):
  A = 2*np.pi*outer(t, f)
  return np.cos(A), np.sin(A)
 def solve(M, y, lam=1e-4):
  Q = M.T@M
  Q[diag_indices(len(Q))] += lam*len(y)
  return np.linalg.solve(Q, M.T@y)
 def refine(f, t, y, it):
  k = len(f)
  for _ in range(it):
   C, S = design(f, t)
   ab = solve(np.hstack([C, S]), y)
   dv = 2*np.pi*t[:, None]*(ab[k:]*C - ab[:k]*S)
   d = solve(np.hstack([C, S, dv]), y)[2*k:]
   f = f + clip(d, -.5, .5)
  C, S = design(f, t)
  return f, solve(np.hstack([C, S]), y)
 y1, y2 = x[:n1], x[n1:]
 t1, t2 = tt[:n1], tt[n1:]
 e0 = (y2*y2).mean()
 nf = 4096
 win = np.hanning(n1)
 fr = arange(nf//2 + 1)*nw/nf
 lo, hi = max(4., nw/L*.7), .49*nw
 good = (fr > lo) & (fr < hi)
 f = zeros(0)
 res = y1
 best, bf, slope, bad = e0, None, 0, 0
 for k in range(1, 11):
  P = nab(np.fft.rfft(res*win, nf))*good
  if k == 1 and 2*(P.max()/win.sum())**2 < .05*y1.var():
   return None
  f, ab = refine(np.append(f, fr[P.argmax()]), t1, y1, 1)
  C, S = design(f, tt)
  ft = np.hstack([C, S])@ab
  res = y1 - ft[:n1]
  h = ft[n1:]
  e = ((y2 - h)**2).mean()
  if e < .995*best:
   best, bf, bad = e, f, 0
   slope = c01(float(h@y2)/(float(h@h) + 1e-9))
  else:
   bad += 1
  if bad >= 2 or (k >= 2 and best > .97*e0):
   break
 if bf is None or best > .85*e0:
  return None
 f, ab = refine(bf, tt, x, 3)
 C, S = design(f, arange(nw - n, nw + Hx)/nw)
 return (np.hstack([C, S])@ab)*s*slope
def ets(y, p, H):
 n = len(y)
 hist, fut, mul = zeros(n), zeros(H), False
 if p > 1 and n >= 2*p:
  c = cma(y, p)
  mul = y.min() > 0 and c.min() > 0
  d = y/c - 1 if mul else y - c
  K = n//p
  X = d[n - K*p:].reshape(K, p)
  T = median(X, 0)
  T = T - T.mean()
  E = (T*T).mean()
  T = T*max(0., 1 - 1.5*((X - T)**2).mean()/max(K - 1, 1)/(E + 1e-18))
  if mul:
   T = mx(T, -.95)
  hist, fut = T[(arange(n) - n) % p], T[arange(H) % p]
 x = y/(1 + hist) if mul else y - hist
 A, B, F = [g.ravel() for g in np.meshgrid([.1, .2, .35, .5, .7, .95], [.03, .1, .2, .4],
   [0., .85, .95, 1.], indexing='ij')]
 AB = A*B
 k = max(2, min(n//2, max(3, n//6)))
 b = np.full(len(A), (x[k:2*k].mean() - x[:k].mean())/k)
 l = np.full(len(A), x[:k].mean()) - b*(k + 1)/2
 L, D = np.empty((n, len(A))), np.empty((n, len(A)))
 for t in range(n):
  b = F*b
  l = l + b
  e = x[t] - l
  l = l + A*e
  b = b + AB*e
  L[t], D[t] = l, b
 cum = cumsum(F[None, :]**arange(1, H + 1)[:, None], 0)
 hs = unique(linspace(1, max(1, min(H, n//3)), 6).astype(int))
 o0 = max(1, n//6)
 er = 0
 for h in hs:
  E = nab(x[o0 + h:, None] - L[o0:n - h] - cum[h - 1]*D[o0:n - h]).mean(0)
  er = er + E
 er = er + 1e-12
 w = (er.min()/er)**10
 w /= w.sum()
 f = (L[-1] + cum*D[-1])@w
 return f*(1 + fut) if mul else f + fut
def struct(r, W, h):
 """level persistence from differences of adjacent block means"""
 n = len(r)
 c = cat([[0.], cumsum(r)])
 ls = [1]
 while ls[-1]*2 <= n/5:
  ls.append(ls[-1]*2)
 D = []
 for l in ls:
  k = max(1, l//4)
  a = (c[l::k] - c[:-l:k])/l
  d = nab(a[l//k:] - a[:-(l//k)])
  D.append((mn(d, 4*d.mean())**2).mean() + 1e-12)
 D, l = array(D), array(ls, float)
 rho = exp(-1/array([x for x in (1.5, 5, 15, 45, 135, 400, 1200) if x <= n/3]))
 def S(x):      # double sum of each covariance over a block of length x
  x = np.asarray(x, float)[..., None]
  ex = x*(1 + rho)/(1 - rho) - 2*rho*(1 - rho**x)/(1 - rho)**2
  return cat([x, ex, -(x**3 - x)/6], -1)
 M = (4*S(l) - S(2*l))/(l*l)[:, None]
 w = sqrt(mn(n/l, 200))/D
 sc = M.max(0)
 q = nnls(M/sc*w[:, None], D*w)[0]/sc
 q[0] += 1e-3*D[0]
 a = array(W + [n], float)
 Gm = (S(a)[:, None] + S(a)[None] - S(nab(a[:, None] - a[None])))@q/(2*outer(a, a))
 aa = a[:, None]
 h = np.asarray(h, float)[:, None]
 g = exp(h*np.log(rho))*q[1:-1]@((1 - rho**aa)/(1 - rho)/aa).T - .5*q[-1]*(h + (a - 1)/2)
 J = len(W)
 C = np.eye(J, J + 1) - np.eye(J, J + 1, 1)
 V = C@Gm@C.T
 V[diag_indices(J)] *= 1 + 1e-4
 V[diag_indices(J)] += 1e-9*np.trace(V) + 1e-15
 return clip(np.linalg.solve(V, C@(g - Gm[-1]).T).T, -.3, 1.3)
def analog(z, p, Kd):
 """shape of each weekday from the days most like it"""
 Kd = min(Kd, 84)
 Z = z[-Kd*p:].reshape(Kd, p)
 Z = Z - Z.mean(1)[:, None]
 sw = max(1, p//12) | 1
 val, cost = [], []
 for L in list(range(1, 15)) + [21, 28]:
  W = (Kd - L)//7
  if W < 1:
   break
  A = nab(Z[Kd - 7*W:] - Z[Kd - 7*W - L:Kd - L]).reshape(W, 7, p).mean(0)
  A = csm(A, sw)
  A = (W*A + 2*A.mean(0))/(W + 2)
  j = Kd + arange(7) - L
  av = j < Kd
  cost.append(where(av[:, None], A, np.inf))
  val.append(Z[mn(j, Kd - 1)])
 v, c = array(val), array(cost)
 c = c + .02*nab(Z).mean() + 1e-12
 w = (c.min(0)/c)**4
 w /= w.sum(0)
 i = argsort(v, 0)
 v, w = np.take_along_axis(v, i, 0), np.take_along_axis(w, i, 0)
 cw = cumsum(w, 0)
 w = mx(mn(cw, .75) - mx(cw - w, .25), 0)
 s = (v*w).sum(0)/w.sum(0)
 return s - s.mean(1)[:, None]
def pin(e):
 return mx(TAU*e, (TAU - 1)*e)
def naive(y, H):
 v = y[isfinite(y)]
 s = nab(np.diff(v)).mean() if len(v) > 1 else .1*abs(v[-1])
 return median(v[-3:]) + outer(G*s, sqrt(arange(1, H + 1)))
def core(y, ok, H, m, freq):
 n = len(y)
 yo = y[ok]
 lo, hi = yo.min(), yo.max()
 if lo == hi:
  return np.full((9, H), lo)
 if len(yo) < 6:
  return naive(y, H)
 v = sort(yo)
 a, b = v[int(.05*len(v))], v[int(.98*(len(v) - 1))]
 tr = lo >= 0 and len(yo) >= 100 and b > 1.5*a
 z = np.arcsinh(y) if tr else y
 per = periods(m, freq, n)
 m1 = m if m in per else (per[0] if per else 1)
 raw = fill(z, ok, m1)
 filled = raw
 longer = [p for p in per if p > m1 and n >= 5*p and p <= 7*m1]
 zc = wins(raw, longer[0] if longer else m1)
 def decompose(x):
  out = []
  for p in per:
   d = tmpl(x, p)
   if d is not None and d['on']:
    out.append(d)
    x = x - d['T'][-1][(arange(n) - n) % p]
  return out, x
 nest = m1 > 1 and 7*m1 in per
 Hx = -(-H//m1)*m1 if nest else H
 tps, r = decompose(zc)
 sf = sinus(r, Hx, m1)
 if sf is not None:
  # keep only the part where fitted phases can be trusted
  c = max(0, n - max(1024, 2*H, 8*m1))
  y, ok, filled, zc, raw, sf = [v[c:] for v in (y, ok, filled, zc, raw, sf)]
  n -= c
  T0 = arange(n)
  per = [p for p in per if 2*p <= n]
  zc, raw = zc - sf[:n], raw - sf[:n]
  tps, r = decompose(zc)
 ps = [d['p'] for d in tps]
 pm = m1 if m1 in ps else (ps[0] if ps else 1)
 kday = max([d['k'] for d in tps if d['p'] == m1] + [0.])
 T0, h1 = arange(n), arange(1, Hx + 1)
 # ---- is the rest drifting, and how much of one step is pure noise
 def V(l):
  return nab(r[l:] - r[:-l]).mean() + 1e-12
 L = int(min(max(H, 4), max(2, n//5)))
 g = math.log2(V(min(2*L, n - 1))/V(L))
 if L >= 4:
  g = .5*g + .5*math.log2(V(L)/V(L//2))
 nb = n/(2*L)
 lam = (nb*c01((g - .12)/.28) + 3*(.25 + .65*math.exp(-(n/150)**2)))/(nb + 3)
 l2 = min(12, n//3)
 g1, g2, g3 = V(1)**2, V(2)**2, V(max(l2, 2))**2
 s2 = max(0., min(2*g1 - g2, g1 - (g3 - g1)/max(l2 - 1, 1)))
 qs = max(g1 - s2, 1e-3*g1)
 # ---- long-window means use a series whose surges are pulled in
 seg = min(m1, n//4) if m1 > 1 else 10
 K = n//seg
 if n >= 40 and K >= 4:
  md = median(r[n - K*seg:].reshape(K, seg), 1)
  ct = n - K*seg + seg*arange(K) + (seg - 1)/2
  gm = median(md)
  bd = (1.5 + 8*lam)*rsd(md - gm)
  base = interp(T0, ct, md)
  dev = r - base
  sd = (1 + 3*lam)*rsd(dev)
  rc = interp(T0, ct, gm + clip(md - gm, -bd, bd)) + clip(dev, -sd, sd)
 else:
  rc, dev = r, r - median(r)
 cz, cr = [cat([[0.], cumsum(x)]) for x in (zc, rc)]
 W = [1]
 while W[-1]*3 < n/1.5:
  W.append(W[-1]*3)
 J = len(W)
 Wa = array(W, float)
 kap = .5*qs*Wa/(.5*qs*Wa + .67*s2/Wa)
 kap = 1 - (1 - kap)*n/(n + 50)
 disc = 1/(1 + 4*Wa/n)
 ramp = c01((n - 200)/200)
 def season(ks, t):
  return sum((d['T'][k, (t - n) % d['p']] for d, k in zip(tps, ks)), 0.)
 def csum(ks, a):
  return cz[a + 1] - sum((d['C'][k, (a + 1 - n) % d['p']] for d, k in zip(tps, ks)), 0.)
 pf = [p for p in per if p >= m1 and n >= 2*p + 4][:2]
 def feat(o, t, h):
  ks = [clip((o + 1 - d['s0'])//d['p'], d['km'], d['K']) for d in tps]
  co = csum(ks, o)
  M = []
  for w in W:
   a = mx(o - w, -1)
   M.append((co - csum(ks, a) if w <= seg else cr[o + 1] - cr[a + 1])/(o - a))
  M.append(cr[o + 1]/(o + 1))
  X = [M[i] - M[i + 1] for i in range(J)]
  for p in pf:  # same phase one cycle ago vs its cycle mean
   s = t - (-(-h//p))*p
   j = (o - s)//pf[0]
   b = o - j*pf[0]
   a = b - pf[0]
   v = (a >= -1) & (s >= 0)
   s, a, b = mx(s, 0), mx(a, -1), mx(b, 0)
   X.append(where(v, zc[s] - season(ks, s) - (csum(ks, b) - csum(ks, a))/pf[0], 0.))
  return stack(X + [ones(np.shape(t))], -1), M[-1] + season(ks, t)
 bs = struct(r, W, h1) if ramp > 0 else None
 P0 = kap*(lam + (1 - lam)*disc*exp(-h1[:, None]/(2.5*Wa)))
 if bs is not None:
  P0 = (1 - .5*ramp)*P0 + .5*ramp*bs
 # ---- multi-origin backtest, one regression per block of horizons
 ed = unique(rnd(np.geomspace(1, H + 1, min(10, int(math.log2(H)) + 2))).astype(int))
 lo_h, hi_h = ed[:-1], ed[1:] - 1
 B, N = len(lo_h), 256
 i = arange(N)
 hq = rnd(lo_h[:, None] + (hi_h - lo_h)[:, None]*array([0, .67, .33, 1.])).astype(int)
 h = hq[:, i % 4]
 omin = max(2, n//4)
 span = n - h - omin
 age = np.floor(mx(span, 1)*((i + .5)/N)**1.3).astype(int)
 o = mx(n - 1 - h - age, 0)
 t = mn(o + h, n - 1)
 prev = np.maximum.accumulate(where(ok, T0, 0))
 t = prev[t]
 h = t - o
 wt = ((span > 0) & (h > 0))*exp(-age/n)
 h = mx(h, 1)
 t = mn(o + h, n - 1)
 hm = hq.mean(1)
 ne = where(wt.sum(1) > 0, clip((n - hm - omin)/(1 + .5*hm), .5, N), 0.)
 X, base = feat(o, t, h)
 F = X.shape[-1]
 e0 = raw[t] - base - np.einsum('bij,bij->bi', P0[h - 1], X[..., :J])
 s_all = (nab(e0)*wt).sum()/max(wt.sum(), 1e-9) + 1e-9
 X[..., -1] = s_all
 tau = cat([.3*disc, [.4]*(F - J - 1), [.25]])
 dl = zeros((B, F))
 e = e0
 for it in range(2):
  s = (nab(e)*wt).sum(1)/(wt.sum(1) + 1e-12) + 1e-9
  w = wt/mx(nab(e)/s[:, None], .3)
  sw = w.sum(1) + 1e-12
  s2e = (w*e*e).sum(1)/sw + 1e-12
  XW = X*(w*(ne/sw)[:, None])[..., None]
  A = XW.transpose(0, 2, 1)@X
  A[:, arange(F), arange(F)] += s2e[:, None]/tau**2
  dl = np.linalg.solve(A, (XW*e0[..., None]).sum(1)[..., None])[..., 0]
  e = e0 - (X@dl[..., None])[..., 0]
 for b in range(1, B):
  if ne[b] == 0:
   dl[b] = .7*dl[b - 1]
 # ---- width: phase of the cycle, recent turbulence, then backtest quantiles
 vf = ones(n + Hx)
 tt = arange(n + Hx)
 for p in sorted({pm, m1} | set(pf)):
  K = min(n//p, 28)
  if p > 1 and K >= 4:
   R = (r/vf[:n])[n - K*p:].reshape(K, p)
   q = nab(R - median(R, 0)).mean(0)
   q = csm(q, max(3, p//12) | 1 if p >= 12 else 1)
   q = (K*q/(q.mean() + 1e-12) + 4)/(K + 4)
   vf *= q[(tt - n) % p]
 u = nab(dev)/vf[:n]
 cu = cat([[0.], cumsum(u)])
 Wv = min(max(m1, 20), max(4, n//4))
 ub = u.mean() + 1e-12
 def turb(o, h):
  a = mx(o - Wv, -1)
  q = ((cu[o + 1] - cu[a + 1]) + 8*ub)/((o - a) + 8)/ub
  return clip(q, .25, 4)**(.6*exp(-h/(2. * Wv)))
 sci = vf[t]*turb(o, h)
 es = e/sci
 Qb = zeros((B, 9))
 idx = argsort(es, 1)
 sp = s_all
 for b in range(B):
  gr = (hm[b]/hm[b - 1])**(.5*lam) if b else 1.
  if ne[b] > 0:
   v, w = es[b, idx[b]], wt[b, idx[b]]
   c = cumsum(w)
   q = interp(TAU, (c - w/2)/c[-1], v)
   s = (nab(v)*w).sum()/c[-1]
   k = ne[b]
   sm = math.sqrt((k*s*s + 3*(sp*gr)**2)/(k + 3)) if b else s
   q = q*sm/(s + 1e-12)
   c0 = Qb[b - 1, 4] if b else 0.
   c = (k*q[4] + 8*c0)/(k + 8)
   q = (k*(q - q[4]) + 6*G*sm)/(k + 6)
   Qb[b] = c + q*(1.02 + .9/(k + 1))*(1. if sf is None else 1.1)
  else:
   sm = sp*gr
   Qb[b] = Qb[b - 1, 4] + (Qb[b - 1] - Qb[b - 1, 4])*gr if b else G*sm
  sp = sm
 # ---- main path
 on = np.full(Hx, n - 1)
 tf = n - 1 + h1
 lh, lb = np.log(h1), np.log(hm)
 def ip(A):
  return stack([interp(lh, lb, A[:, j]) for j in range(A.shape[1])], -1)
 Xf, bf = feat(on, tf, h1)
 Xf[:, -1] = s_all
 co = ip(dl)
 co[:, :J] += P0
 if bs is not None:
  far = (ramp*h1/(h1 + n/4))[:, None]
  co[:, :J] = (1 - far)*co[:, :J] + far*bs
  co[:, -1:] *= 1 - far
 mid = bf + (co*Xf).sum(1)
 if nest and kday > 0 and n >= 14*m1:
  sh = analog(zc, m1, n//m1)
  A = mid.reshape(-1, m1)
  A = A - A.mean(1)[:, None]
  mid = mid + .5*min(1., 2*kday)*(sh[arange(len(A)) % 7] - A).ravel()
 Q = mid[:, None] + ip(Qb)*(vf[n:]*turb(on, h1))[:, None]
 # ---- second path: what really happened at this phase in recent cycles
 Kc = min(n//pm, 28 if pm > 1 else 84)
 p0 = None
 if Kc >= (5 if pm > 1 else 12):
  lg, lgf = zeros(n), zeros(Hx)
  for d in tps:
   if d['p'] != pm:
    lg += d['T'][-1][(T0 - n) % d['p']]
    lgf += d['T'][-1][(tf - n) % d['p']]
  ix = arange(n - Kc*pm, n)
  ix = stack([clip(ix + j, 0, n - 1) for j in ((0, -1, 1) if pm >= 24 else (0,))])
  ix = ix.reshape(len(ix), Kc, pm)
  f = raw - lg
  def dist(ix):
   S = sort(f[ix].reshape(-1, pm), 0)
   c = clip(TAU*len(S) - .5, 0, len(S) - 1)
   j = mn(c.astype(int), len(S) - 2)
   w = (c - j)[:, None]
   return ((1 - w)*S[j] + w*S[j + 1]).T
  Kh = Kc//2
  q1 = dist(ix[:, :Kc - Kh])
  te = wt*(t >= n - Kh*pm)
  te, t2 = te[:, ::2], t[:, ::2]
  la = (pin(es[:, ::2, None] - Qb[:, None]).mean(-1)*sci[:, ::2]*te).sum(1)
  lc = (pin(f[t2][..., None] - q1[(t2 - n) % pm]).mean(-1)*te).sum(1)
  wc, pv = zeros(B), .4
  for b in range(B):
   if (te[b] > 0).sum() >= 20:
    pv = min(.8, max(0., .4 + 2*(1 - lc[b]/(la[b] + 1e-12))))
   wc[b] = pv
  wc = interp(lh, lb, wc)[:, None]
  ph = (tf - n) % pm
  Q = (1 - wc)*Q + wc*(dist(ix)[ph] + lgf[:, None])
  z0 = (y == lo) & ok
  if z0.mean() > .05:
   p0 = z0[ix].reshape(-1, pm).mean(0)[ph]
 if sf is not None:
  Q = Q + sf[n:, None]
 Q = Q[:H].T
 # ---- short histories lean on damped-trend smoothing
 we = .4*c01((250 - n)/100) + .1*c01((40 - n)/25)
 if we > 0:
  x = np.sinh(filled) if tr else filled
  s = ets(x, m1, H)
  if lo >= 0:
   s = mx(s, 0)
  s = np.arcsinh(s) if tr else s
  Q = Q + we*(s - Q[4])
 zl, zh = filled.min(), filled.max()
 Q = clip(Q, 2*zl - zh, 2*zh - zl)
 if tr:
  Q = np.sinh(Q)
 if p0 is not None:
  Q = where(p0[None, :H] > TAU[:, None] + .04, lo, Q)
  if n >= 50 or lo == 0:
   Q = mx(Q, lo)
 if n >= 50 and (yo == hi).mean() > .03:
  Q = mn(Q, hi)
 return Q
def predict(y, H, m, freq):
 H = max(1, int(H))
 m = max(1, int(m or 1))
 y = array(y, dtype=float).ravel()[-8192:]
 y[~isfinite(y)] = np.nan
 ok = isfinite(y)
 if not ok.any():
  return zeros((9, H))
 y = y[ok.argmax():]
 ok = isfinite(y)
 big = nab(y[ok]).max()
 if big == 0:
  return zeros((9, H))
 v = y[ok]
 cnt = big < 1e9 and bool((v == rnd(v)).all())
 y = y/big
 a = nab(y[ok])
 a = a[a > 0]
 sc = float(median(a))
 if sc < 1e-9:
  sc = float(a.mean())
 y = y/sc
 with np.errstate(all='ignore'):
  try:
   q = core(y, ok, H, m, freq)
  except Exception:
   q = naive(y, H)
  if not isfinite(q).all():
   q = naive(y, H)
  if y[ok].min() >= 0:
   q = mx(q, 0)
  q = clip(q*sc*big, -1.7e308, 1.7e308)
 if cnt:
  q = where(nab(q) < 10, rnd(q), q)
 return sort(q, 0)
