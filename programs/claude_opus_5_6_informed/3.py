import math
import numpy as np
from scipy.optimize import nnls

solve, rint, uniq, mag = np.linalg.solve, np.rint, np.unique, np.abs
cat, mx, mn, med, ar, zs, clip = np.concatenate, np.maximum, np.minimum, np.median, np.arange, np.zeros, np.clip
Q9 = ar(1, 10) / 10
Z9 = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])

def periods(m, freq, n):
 f = str(freq or '').upper().split('-')[0]
 d = ''.join(c for c in f if c.isdigit())
 u = ''.join(c for c in f if c.isalpha())
 k = max(int(d), 1) if d else 1
 sec = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600, 'BH': 3600}.get(u)
 if sec:
  s = sec * k
  P = [3600 / s if s < 1500 else 0, 86400 / s, 604800 / s]
 elif u == 'D':
  P = [7 / k, 365.25 / k]
 elif u == 'B':
  P = [5 / k, 261 / k]
 elif u == 'W':
  P = [52.18 / k]
 elif u in ('M', 'MS', 'ME'):
  P = [12 / k]
 elif u in ('Q', 'QS', 'QE'):
  P = [4 / k]
 else:
  P = []
 m = int(m) if m and m > 1 else 1
 P = [float(p) for p in P if p >= 2 and abs(p / m - 1) > .02]
 if m > 1:
  P.append(float(m))
 return sorted(p for p in P if n >= 2 * p)

def phase(t, n, P):
 L = int(math.ceil(P - 1e-9))
 c = np.floor((t - n) / P)
 return clip(t - n - rint(c * P), 0, L - 1).astype(int)

def rows(n, P, Kmax):
 """index matrix, one cycle per row, most recent first"""
 L = int(math.ceil(P - 1e-9))
 K = min(int(n // P), Kmax)
 st = n - rint(ar(1, K + 1) * P).astype(int)
 return clip(st[:, None] + ar(L), 0, n - 1)

def circ(A, b):
 if b < 2:
  return A
 h = b // 2
 B = cat([A[..., -h:], A, A[..., :h]], -1)
 C = np.cumsum(B, -1)
 C = cat([zs(C.shape[:-1] + (1,)), C], -1)
 return (C[..., b:] - C[..., :-b]) / b

def movavg(x, b):
 n = len(x)
 C = cat([[0.], np.cumsum(x)])
 i = ar(n)
 lo, hi = mx(i - b // 2, 0), mn(i + b // 2 + 1, n)
 return (C[hi] - C[lo]) / (hi - lo)

def template(r, P):
 """shrunken cycle shape, own-cycle-out correction"""
 n = len(r)
 ix = rows(n, P, 40)
 K, L = ix.shape
 M = r[ix]
 a = M.mean(1)
 M = M - a[:, None]
 if L > 2:
  M = M + np.gradient(a)[:, None] * ((ar(L) - (L - 1) / 2) / P)
 b = max(3, 2 * (L // 16) + 1) if L >= 6 else 1
 if K >= 4:
  md = med(M, 0)
  dv = mag(M - md)
  sc = mx(1.48 * circ(med(dv, 0), 3 if L >= 12 else 1), .4 * dv.mean())
  M = clip(M, md - 2.5 * sc, md + 2.5 * sc)
 w = .5 ** (ar(K) / 10)
 W = w.sum()
 ne = W * W / (w @ w)
 s = w @ M / W
 s = s - s.mean()
 D = M - s
 Ss, Ds = circ(s, b), circ(D, b)
 T = zs(L)
 A = np.zeros_like(D)
 for S, E in (((Ss, Ds), (s - Ss, D - Ds)) if b > 1 else ((s, D),)):
  en = (S * S).mean()
  if en > 1e-20:
   q = max(0., 1 - 2 * (w @ (E * E) / W).mean() / (ne - 1) / en)
   T = T + q * S
   A = A + q * E
 add = zs(n)
 add[ix] = A * (w / (W - w))[:, None]
 return T, add

def fill(x, ok, P):
 """same-phase median plus the level around the gap"""
 n = len(x)
 t = ar(n)
 ph = zs(n)
 if P > 1 and n >= 2 * P:
  M = np.where(ok, x, np.nan)[rows(n, P, 60)]
  good = np.isfinite(M)
  r_ = good.sum(1) >= .3 * M.shape[1]
  if r_.sum() >= 2:
   M = M[r_]
   M = M - np.nanmedian(M, 1)[:, None]
   c = np.isfinite(M).sum(0)
   M[:, c == 0] = 0
   ph = (np.nanmedian(M, 0) * c / (c + 1))[phase(t, n, P)]
 u = (x - ph)[ok]
 x = x.copy()
 x[~ok] = np.interp(t[~ok], t[ok], movavg(u, 5)) + ph[~ok]
 return x

def clean(x, P):
 """pull back one-off events, judged against the same phase of other cycles"""
 n = len(x)
 ix = rows(n, P, 400)
 if len(ix) < 4:
  return x
 M = x[ix]
 M = M - med(M, 1)[:, None]
 M = M - med(M, 0)
 dv = mag(M)
 g = med(dv)
 if g <= 0:
  return x
 sc = 1.48 * mx(circ(med(dv, 0), 3 if M.shape[1] >= 12 else 1), .5 * g)
 cut = M - clip(M, -4 * sc, 4 * sc)
 e = zs(n)
 e[ix] = cut
 bad = e != 0
 if bad.mean() > .1:
  return x
 if bad[-3:].any():                      # event still running: maybe a new normal
  c = np.convolve(bad, np.ones(4), 'valid')
  q = np.flatnonzero(c == 0)
  q = q[-1] + 4 if len(q) else 0
  if n - q > 2:
   e[q:] = 0
 return x - e

def sines(r):
 """up to 8 free-period sinusoids, accepted only if they predict the last third"""
 n = len(r)
 N = min(n, 1000)
 if N < 60:
  return None
 z = r[-N:]
 z = z - movavg(z, N // 5)
 n1 = 2 * N // 3
 if (z * z).mean() < 1e-20:
  return None
 t = ar(N) - n1 / 2
 pi2 = 2 * math.pi

 def basis(f, tt):
  a = pi2 * np.outer(tt, f)
  return np.hstack([np.cos(a), np.sin(a)])

 def ls(B, v):
  G = B.T @ B
  G[np.diag_indices(len(G))] += 1e-6 * len(v)
  return solve(G, B.T @ v)

 def refine(f, tt, v, it):
  lim = .4 / len(v)
  k = len(f)
  for _ in range(it):
   B = basis(f, tt)
   c = ls(B, v)
   J = pi2 * tt[:, None] / len(v) * (B[:, :k] * c[k:] - B[:, k:] * c[:k])
   d = ls(np.hstack([B, J]), v)[2 * k:] / len(v)
   f = clip(f + clip(d, -lim, lim), 1e-4, .499)
  B = basis(f, tt)
  return f, ls(B, v), B

 nf = 2048
 han = np.hanning(n1)
 lo, hi = int(math.ceil(4 * nf / n1)), int(.48 * nf)
 z1, z2 = z[:n1], z[n1:]
 e0 = (z2 * z2).sum() + 1e-30
 res, f, best = z1, zs(0), (0., None, None)
 for k in range(1, 9):
  A = mag(np.fft.rfft(res * han, nf))
  f = np.append(f, (lo + np.argmax(A[lo:hi])) / nf)
  f, c, B = refine(f, t[:n1], z1, 2)
  res = z1 - B @ c
  p = basis(f, t[n1:]) @ c
  sk = 1 - ((z2 - p) ** 2).sum() / e0
  if sk > best[0] + .005:
   best = (sk, f, p, k)
  if (k >= 2 and best[0] < .05) or (best[1] is not None and k >= best[3] + 2):
   break
 if best[0] < .15:
  return None
 sk, f, p = best[:3]
 amp = min(1., max(0., (z2 @ p) / (p @ p)))
 f, c, B = refine(f, t, z, 3)
 s = B @ c
 grow = math.sqrt(((z2 - p) ** 2).mean() / (((z - s) ** 2).mean() + 1e-3 * (z * z).mean()))
 c = c * amp
 comp = zs(n)
 comp[-N:] = s * amp
 fut = lambda H: basis(f, N - n1 / 2 + ar(H)) @ c * np.exp(-mx(ar(H) - N / 3, 0) / N)
 return comp, fut, N, min(max(grow, 1.), 1.5)

def kriging(C, n, ws, H):
 """best weights on tail-mean deviations, from measured block differences"""
 ls = 2 ** ar(0, int(math.log2(n / 5)) + 1)
 V = []
 for l in ls:
  d = C[2 * l:] - 2 * C[l:-l] + C[:-2 * l]
  V.append((mag(d).mean() / l) ** 2 * math.pi / 2)
 V = np.array(V)
 if V.min() <= 0:
  return None
 taus = 3. ** ar(1, max(2, int(math.log(n / 3, 3)) + 1))
 rho = np.exp(-1 / taus)
 l = ls[:, None].astype(float)
 g = (1 - rho ** l) / (1 - rho)
 vb = lambda l, g: (l * (1 + rho) / (1 - rho) - 2 * rho * g / (1 - rho)) / l ** 2
 X = np.hstack([2 / l, 2 * (vb(l, g) - rho * g * g / l ** 2), (2 * l * l + 1) / (3 * l)])
 w = (n / ls) ** .25 / V
 co = nnls(X * w[:, None], V * w)[0]
 if co.sum() <= 0:
  return None
 hi = np.array(ws, float)                # ages: block j covers [lo, hi)
 lo = np.append(0., hi[:-1])
 B = hi - lo
 J = len(ws)
 hg = uniq(rint(np.geomspace(1, H, 10)))
 g = (1 - rho ** B[:, None]) / (1 - rho) / B[:, None]
 gap = mx(lo[:, None] - hi[None] + 1, lo[None] - hi[:, None] + 1)
 pos = n - (lo + hi - 1) / 2
 K = co[-1] * mn(pos[:, None], pos[None])
 k = co[-1] * np.repeat(pos[:, None], len(hg), 1)
 for i, r in enumerate(rho):
  a = co[1 + i]
  if a > 0:
   K = K + a * r ** mx(gap, 0) * np.outer(g[:, i], g[:, i])
   k = k + a * r ** (lo[:, None] + hg) * g[:, i:i + 1]
 dg = co[0] / B + co[-1] * (n - hi + (B + 1) * (2 * B + 1) / (6 * B))
 dg = dg + vb(B[:, None], g * B[:, None]) @ co[1:-1]
 K[np.diag_indices(J)] = dg * (1 + 1e-8)
 s = dg.mean()
 F = np.ones((J + 1, J + 1))
 F[:J, :J] = K / s
 F[J, J] = 0
 w = solve(F, np.vstack([k / s, np.ones(len(hg))]))[:J]
 a = w * (hi / B)[:, None]
 a[:-1] -= w[1:] * (hi[:-1] / B[1:])[:, None]
 c = np.cumsum(a, 0)[:-1]
 lh = np.log(ar(1, H + 1))
 return np.stack([np.interp(lh, np.log(hg), v) for v in c], 1)

def smoothing(y, H, D):
 """damped-trend smoothing, averaged over 96 settings"""
 n = len(y)
 pos = y.min() > 0
 s = sf = 0.
 if D > 1 and n >= 2 * D:
  T, _ = template(np.log(y) if pos else y, D)
  s, sf = T[phase(ar(n), n, D)], T[phase(ar(n, n + H), n, D)]
 z = y / np.exp(s) if pos else y - s
 A, B, F = [v.ravel() for v in np.meshgrid([.1, .25, .4, .6, .8, .98], [.03, .1, .25, .5], [.8, .9, .97, 1.])]
 q = max(3, n // 4)
 l = np.full(len(A), z[:min(3, n)].mean())
 b = np.full(len(A), .5 * (z[q] - z[0]) / q if n > q else 0.)
 LL, BB = np.empty((n, len(A))), np.empty((n, len(A)))
 AB = A * B
 for t in range(n):
  p = l + F * b
  e = z[t] - p
  l = p + A * e
  b = F * b + AB * e
  LL[t], BB[t] = l, b
 dam = np.cumsum(F[None] ** ar(1, H + 1)[:, None], 0)
 err, st = 0., max(3, n // 5)
 for h in uniq(rint(np.linspace(1, max(1, min(H, (n - st) // 2)), 6)).astype(int)):
  e = mag(LL[st:n - h] + BB[st:n - h] * dam[h - 1] - z[st + h:, None]).mean(0)
  err = err + e / (e.mean() + 1e-12)
 w = (err / err.min() if np.min(err) > 0 else err + 1e-3) ** -6.
 f = (l + b * dam) @ w / w.sum()
 return f * np.exp(sf) if pos else f + sf

def lookalike(x, D, H, T):
 n = len(x)
 ix = rows(n, D, 42)
 K, L = ix.shape
 M = x[ix]
 M = M - M.mean(1)[:, None]
 lags = np.array([a for a in list(range(1, 15)) + [21, 28] if a < K])
 co = np.empty((7, len(lags), L))
 for i, a in enumerate(lags):
  d = mag(M[:-a] - M[a:])
  k = -len(d) % 7
  v = cat([d, zs((k, L))]).reshape(-1, 7, L)
  c = len(v) - (ar(7) >= 7 - k)
  co[:, i] = (v.sum(0) + 3 * d.mean(0)) / (c + 3)[:, None]
 co = circ(co, max(3, 2 * (L // 24) + 1))
 co = .75 * co + .25 * co.mean(2, keepdims=1)
 co = co + 1e-3 * co.mean() + 1e-12
 nd = int(math.ceil(H / D))
 out = np.empty((nd, L))
 for f in range(nd):
  if f >= 7:
   out[f] = out[f - 7]
   continue
  u = np.flatnonzero(lags > f)
  V = M[lags[u] - f - 1]
  c = co[6 - f][u]
  w = (c.min(0) / c) ** 4
  o = np.argsort(V, 0)
  V, w = np.take_along_axis(V, o, 0), np.take_along_axis(w, o, 0)
  c = np.cumsum(w, 0) / w.sum(0)
  w = np.diff(clip(c, .25, .75), axis=0, prepend=.25)
  out[f] = (V * w).sum(0) / w.sum(0)
 j = ar(nd * L)
 S = T[j].reshape(nd, L)
 return (S.mean(1)[:, None] + out - out.mean(1)[:, None]).ravel()[:H]

def simple(x, H):
 d = mag(np.diff(x))
 s = d.mean() * 1.25 if len(d) else .1 * abs(x[-1])
 return x[-1] + Z9[:, None] * s * np.sqrt(ar(1, H + 1))[None]

def core(x, ok, H, Ps, D):
 n = len(x)
 W = [p for p in Ps if p > D * 1.5]
 W = W[0] if W else 0
 cal = [p for p in Ps if p >= D and p <= 7.1 * D and n >= 4 * p]
 x0 = x
 if cal:
  x = clean(x, cal[-1])
 tt, tf = ar(n), ar(n, n + H)
 # 1. cycle shapes, short to long
 r, add = x, zs(n)
 S, Sl, Sh = zs(H + 8 * int(D + 1)), zs(len(tt)), 0.
 te = ar(n, n + len(S))
 longf = zs(H)
 for P in Ps:
  T, a = template(r, P)
  v = T[phase(tt, n, P)]
  r, add = r - v, add + a
  S = S + T[phase(te, n, P)]
  if P > D * 1.5:
   Sl, longf = Sl + v, longf + T[phase(tf, n, P)]
 omin = max(3, min(n // 4, int(2 * D) + 8))
 widen, sf = 1., zs(H)
 si = sines(r)
 if si:
  r, sf, omin, wd = r - si[0], si[1](H), max(omin, n - si[2]), si[3]
  widen = 1 + (wd - 1) * mn(1, ar(1, H + 1) / (si[2] / 3))
 S0 = S[:H]
 S1 = S0
 if D >= 4 and abs(W / D - 7) < .01 and D == int(D) and n >= 14 * D:
  S1 = .5 * S0 + .5 * lookalike(x, D, H, S)
 rT = r + add
 # is the level wandering, and how much of a step is noise
 ab = lambda s, l: mag(s[l:] - s[:-l]).mean() + 1e-12
 l = max(1, min(H, n // 4))
 sm = movavg(r, max(1, l // 4))
 l2 = max(1, l // 2)
 ra = .5 * (ab(sm, min(2 * l, n - 2)) / ab(sm, l) + ab(sm, 2 * l2) / ab(sm, l2))
 g = min(1., max(0., (ra - 1.08) / .27))
 lam = 1 - math.exp(-n / 100)
 g = lam * g + 1 - lam
 nug = min(1., (ab(r, 1) / ab(r, min(13, n // 2))) ** 2) * lam
 # 4. robust slow level for long windows
 Dl = int(D) if D > 1 else max(5, int(n ** .5 / 2))
 rr = r
 if n // Dl >= 8:
  ix = rows(n, Dl, 9999)
  M = r[ix]
  b = med(M, 1)
  B, wide = med(b), 1 + 4 * g
  lim = 1.5 * 1.48 * med(mag(b - B)) * wide
  u = M - b[:, None]
  su = 1.48 * med(mag(u)) * wide
  rr = clip(r, B - lim - su, B + lim + su)
  rr[ix] = clip(b, B - lim, B + lim)[:, None] + clip(u, -su, su)
 ws = [3 ** i for i in range(9) if 3 ** i < .6 * n] + [n]
 wa = np.array(ws)
 C = cat([[0.], np.cumsum(r)])
 CC = np.stack([C, cat([[0.], np.cumsum(rr)])])
 pick = (wa > Dl).astype(int)[None]
 q = len(ws) - 1
 hh = ar(1, H + 1)
 wd = wa[:-1]
 pri = (g + (1 - g) * np.exp(-hh[:, None] / (2.5 * wd)) * n / (n + 2 * wd)) * (1 - nug + 1e-9) / (1 - nug + 1e-9 + nug / wd)
 Di, Wi = int(round(D)), int(round(W))
 lagsD = [p for p in (Di, Wi) if 1 < p <= n / 3 and p <= 7.1 * D]
 ne = len(lagsD)

 def feats(o, h):
  lo = mx(o[..., None] - wa, 0)
  t = (CC[pick, o[..., None]] - CC[pick, lo]) / (o[..., None] - lo)
  E = zs(h.shape + (ne,))
  for k, p in enumerate(lagsD):
   i = mx(o + h - 1 - p * ((h - 1) // p + 1), 0)
   l0 = mx(o - p, 0)
   E[..., k] = r[i] - (C[o] - C[l0]) / (o - l0)
  return t[..., -1], t[..., :-1] - t[..., 1:], E

 def ahead(o, h):
  b, d, E = feats(np.array([o]), h)
  return b + A[h - 1] @ d[0] + (E * Gh[h - 1, q:]).sum(1)

 # phase and recent-volatility width
 phi, phf = np.ones(n), np.ones(H)
 if D > 1 and n >= 4 * D:
  ix = rows(n, D, 60)
  M = r[ix]
  M = M - med(M, 1)[:, None] * .5
  v = mag(M - med(M, 0)).mean(0)
  v = circ(v, 3 if len(v) >= 12 else 1)
  if v.mean() > 0:
   K = len(ix)
   v = (K * v / v.mean() + 4) / (K + 4)
   phi, phf = v[phase(tt, n, D)], v[phase(tf, n, D)]
 a = mag(np.diff(r, prepend=r[0]))
 Ca = cat([[0.], np.cumsum(a + .05 * a.mean() + 1e-12)])
 wv = max(4, min(max(int(D), 24), n // 4))

 def vol(o, h):
  lo = mx(o - wv, 0)
  v = (Ca[o] - Ca[lo]) / (o - lo) / (Ca[o] / o)
  return clip(v, .25, 4) ** (.5 * np.exp(-h / (3 * wv)))

 # 3. multi-origin backtest, one regression per band of horizons
 e = [1]
 while e[-1] <= H:
  e.append(max(e[-1] + 1, int(math.ceil(e[-1] * 1.9))))
 e[-1] = H + 1
 if len(e) > 3 and e[-1] - e[-2] < .3 * e[-2]:
  e.pop(-2)
 bands = [(p, min(q_ - 1, n - omin - 4)) for p, q_ in zip(e[:-1], e[1:]) if p <= n - omin - 5]
 if not bands:
  return simple(x, H) + (S0 - S0[0])
 N = 256
 j = ar(1, N + 1)
 u1, u2 = (j * .6180339887) % 1, (j * .7548776662) % 1
 ha, hb = np.array(bands).T
 h = (ha[:, None] + np.floor((hb - ha + 1)[:, None] * u2)).astype(int)
 t = n - 1 - np.floor((n - omin - h) * u1 ** 1.4).astype(int)
 seen = np.maximum.accumulate(np.where(ok, tt, 0))
 t = mx(seen[t], omin + h - 1)
 o = t - h + 1
 base, F, E = feats(o, h)
 F = cat([F, E], -1)
 hm = np.sqrt(ha * hb.astype(float))
 span = mx(n - omin - hm, 1)
 P0 = pri[h - 1]
 e0 = rT[t] - base - (F[..., :q] * P0).sum(-1)
 scale = cat([mx(hm[:, None], wd), np.repeat(mx(hm, D / 2)[:, None], ne, 1)], 1)
 pen = 10 * scale / span[:, None]
 gam = zs((len(bands), q + ne))
 dg = ar(q + ne)
 ob = ok[t] + 1e-3
 for _ in range(2):
  ee = mag(e0 - (F @ gam[..., None])[..., 0])
  v = ob / (ee + .3 * ee.mean(1, keepdims=1) + 1e-9)
  FV = F * (v / v.sum(1, keepdims=1))[..., None]
  G = np.swapaxes(FV, 1, 2) @ F
  rhs = (FV * e0[..., None]).sum(1)
  d_ = G[:, dg, dg]
  G[:, dg, dg] = d_ * (1 + pen) + 1e-9 * d_.max(1, keepdims=1) + 1e-15
  gam = solve(G, rhs[..., None])[..., 0]
 lh, lm = np.log(hh), np.log(hm)
 itp = lambda V: np.stack([np.interp(lh, lm, c) for c in V.T], 1)
 Gh = itp(gam)
 A = pri + Gh[:, :q]
 # 10. far levels from the measured memory
 if n > 200:
  kr = kriging(C, n, ws, H)
  if kr is not None:
   w = (hh / (hh + n / 4) * min(1., (n - 200) / 200))[:, None]
   A = (1 - w) * A + w * kr
 raw = rT + x0 - x
 res = (raw[t] - base - (F * cat([A, Gh[:, q:]], 1)[h - 1]).sum(-1)) / (phi[t] * vol(o, h))
 ind = span / hm
 q9 = np.quantile(res, Q9, axis=1).T
 md = q9[:, 4:5]
 q9 = (q9 - md) * (1 + .7 / (ind + 2))[:, None] + md * (ind / (ind + 5))[:, None]
 q9 = itp(q9) * (mx(hh / hb[-1], 1) ** (.5 * g))[:, None]
 q9 = q9 * np.reshape(widen, (-1, 1))
 Qm = (S1 + sf + ahead(n, hh))[:, None] + q9 * (phf * vol(np.array([n]), hh))[:, None]
 # 8. what really happened at this time of the cycle
 Pe = D if D > 1 else 1.
 kr_ = 28 if D > 1 else 100
 ix = rows(n, Pe, 2 * kr_)
 K, L = ix.shape
 if K < 5:
  return Qm.T
 raw0 = x0 - Sl
 U = raw0[ix]
 if L >= 24:
  U = np.stack([U, raw0[mx(ix - 1, 0)], raw0[mn(ix + 1, n - 1)]])
 else:
  U = U[None]

 def emp(s):
  V = np.sort(U[:, s:s + kr_].reshape(-1, L).T, 1)
  p = Q9 * (V.shape[1] - 1)
  i = p.astype(int)
  return V[:, i] + (V[:, mn(i + 1, V.shape[1] - 1)] - V[:, i]) * (p - i)

 smax = max(1, min(K // 2, max(4, int(math.ceil(H / Pe)))))
 sp = uniq(rint(np.linspace(1, smax, 4)).astype(int))
 LE, LM = zs(H), zs(H)
 sub = uniq(np.append(ar(min(24, H)), (H * (ar(1, 180) * .6180339887 % 1)).astype(int)))
 for s in sp:
  o1 = n - int(round(s * Pe))
  k = min(H, n - o1)
  if o1 < omin:
   continue
  i1 = sub[sub < k]
  h1, t1 = hh[i1], o1 + i1
  qm = ahead(o1, h1)[:, None] + q9[i1] * (phi[t1] * vol(np.array([o1]), h1))[:, None]
  for q_, y_, acc in ((emp(s)[phase(t1, n, Pe)], raw0[t1], LE), (qm, raw[t1], LM)):
   d = y_[:, None] - q_
   acc[i1] += mx(Q9 * d, (Q9 - 1) * d).sum(1) * ok[t1]
 cs = np.stack([np.append(0., np.cumsum(v)) for v in (LE, LM)])
 ed = uniq(mn(rint(np.geomspace(1, H, 10)), H)).astype(int)
 lo, hi = mx((ed / 1.8).astype(int) - 1, 0), mn((ed * 1.8).astype(int) + 1, H)
 a, b = cs[:, hi] - cs[:, lo]
 have = b + a > 0
 if have.any():
  sh = clip(.4 + 2 * (1 - a[have] / (b[have] + 1e-12)), 0, .8)
  sh = np.interp(lh, np.log(ed[have]), sh)[:, None]
  Qe = emp(0)[phase(tf, n, Pe)] + longf[:, None]
  Qm = (1 - sh) * Qm + sh * Qe
 return Qm.T

def forecast(y, H, m, freq):
 ok = np.isfinite(y)
 n = len(y)
 v = y[ok]
 if len(v) < 8 or n < 10:
  return simple(v, H) if np.ptp(v) > 0 or len(v) == 1 else np.full((9, H), v[0])
 Ps = periods(m, freq, n)
 D = float(m) if m and float(m) in Ps else 1.
 if D == 1 and Ps:
  # no usable m: the day if there is one, not the hour
  D = Ps[len(Ps) > 1 and abs(Ps[1] / Ps[0] - 24) < .01]
 lo, hi = v.min(), v.max()
 z0 = (v == 0).mean()
 # 6. working scale
 typ = 0.
 if lo >= 0 and n >= 80:
  a, b = np.quantile(v, [.05, .95])
  if b > 1.5 * a:
   typ = med(v)
   if typ <= 1e-6 * hi:
    typ = v[v > 0].mean()
 x = np.where(ok, y, 0.)
 if typ > 0:
  x = np.arcsinh(x / typ)
 if not ok.all():
  c = [p for p in Ps if p >= D and p <= 7.1 * D and n >= 4 * p]
  x = fill(x, ok, c[-1] if c else D)
 s = mag(x - med(x)).mean()
 c0 = med(x)
 if s <= 0:
  s = 1.
 x = (x - c0) / s
 a, b = x[ok].min(), x[ok].max()
 Q = core(x, ok, H, Ps, D)
 Q = clip(np.nan_to_num(Q, nan=0.), a - .7 * (b - a), b + .7 * (b - a)) * s + c0
 xb = x * s + c0
 if typ > 0:
  Q, xb = typ * np.sinh(Q), typ * np.sinh(xb)
 # 11. short histories lean on a classical method
 if n < 250 and z0 < .3:
  f = clip(smoothing(xb, H, D), lo - (hi - lo), hi + (hi - lo))
  Q = Q + .4 * min(1., (250 - n) / 100) * (f - Q[4])
 if z0 > .02 and lo >= 0:
  # share of exact zeros at this time of the cycle
  Z = np.where(ok, y == 0, np.nan)
  Pe = D if D > 1 else 1.
  ix = rows(n, Pe, 28 if D > 1 else 100)
  M = Z[ix]
  g = np.isfinite(M)
  M = np.where(g, M, 0.)
  k = max(1, len(ix) // 4)
  p = circ(M.sum(0) + z0, 3 if M.shape[1] >= 24 else 1) / circ(g.sum(0) + 1., 3 if M.shape[1] >= 24 else 1)
  rec = M[:k].sum() / max(g[:k].sum(), 1)
  p = mn(p, (1.5 * rec + .05) * p / max(p.mean(), 1e-9))
  p = p[phase(ar(n, n + H), n, Pe)]
  Q = Q * clip((Q9[:, None] - p) / .1 + .5, 0, 1)
 if lo >= 0:
  Q = mx(Q, 0)
 if (v == hi).mean() > .02:              # a ceiling or floor that is really reached
  Q = mn(Q, hi)
 if (v == lo).mean() > .02:
  Q = mx(Q, lo)
 return Q

def predict(y, H, m, freq):
 H = int(H)
 y = np.array(y, dtype=float).ravel()[-8192:]
 y[~np.isfinite(y)] = np.nan
 i = np.flatnonzero(np.isfinite(y))
 if len(i) == 0:
  return zs((9, H))
 y = y[i[0]:]
 v = y[np.isfinite(y)]
 sc = mag(v).max()
 if sc == 0 or v.min() == v.max():
  return np.full((9, H), v[-1])
 whole = sc < 1e6 and np.all(v == rint(v)) and med(mag(v)) < 10
 with np.errstate(all='ignore'):
  try:
   Q = forecast(y / sc, H, m, freq)
   if not np.isfinite(Q).all():
    raise ValueError
  except (ValueError, np.linalg.LinAlgError, IndexError, ZeroDivisionError, RuntimeError):
   Q = simple(v / sc, H)
   if v.min() >= 0:
    Q = mx(Q, 0)
  Q = Q * sc
 if whole:                               # small counts: lean towards whole numbers
  Q = .5 * Q + .5 * rint(Q)
 Q = clip(np.nan_to_num(Q, nan=float(v[-1])), -1.7e308, 1.7e308)
 return np.sort(Q, 0)
