"""Repeat what repeats; let each deviation fade by its own age; average with different routes."""
import math
import numpy as np
from scipy.optimize import nnls

LV = np.arange(1, 10) / 10.0
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])


def steps(freq):
 """(steps per day, sub-daily?, steps per year or 0)"""
 f = str(freq).strip()
 i = 0
 while i < len(f) and (f[i].isdigit() or f[i] == '.'):
  i += 1
 k = float(f[:i]) if i else 1.0
 u = f[i:].split('-')[0]
 k = k if k > 0 else 1.0
 sec = {'S': 1, 's': 1, 'SEC': 1, 'T': 60, 'MIN': 60, 'H': 3600, 'BH': 3600}.get(u if u == 's' else u.upper())
 if sec:
  return 86400.0 / (sec * k), True, 0
 c = u.upper()[:1]
 if c == 'D':
  return 1.0 / k, False, 365.25 / k
 if c == 'B':
  return 0, False, 261.0 / k
 return 0, False, {'W': 52.18, 'M': 12.0, 'Q': 4.0}.get(c, 0) / k


def cyc(n, P):
 # one row of indices per cycle, last row ends at n-1
 p = int(math.floor(P + 1e-9))
 K = int((n + 1e-6) // P)
 s = n + np.ceil(-np.arange(K, 0, -1) * P - 1e-9).astype(int)
 return np.maximum(s, 0)[:, None] + np.arange(p)[None], p


def phase(t, n, P):
 p = int(P + 1e-9)
 if abs(P - p) < 1e-6:
  return (np.asarray(t) - n).astype(int) % p
 return np.minimum(np.mod(t - n + 1e-9, P).astype(int), p - 1)


def csm(A, w):
 # circular moving average
 w = min(int(w) | 1, (A.shape[-1] - 1) | 1)
 if w <= 1 or A.shape[-1] < 3:
  return A
 h = w // 2
 if 2 * h >= A.shape[-1]:
  return A
 B = np.concatenate([A[..., -h:], A, A[..., :h]], -1)
 C = np.cumsum(np.concatenate([np.zeros(B.shape[:-1] + (1,)), B], -1), -1)
 return (C[..., w:] - C[..., :-w]) / w


def ma(x, w):
 w = int(w)
 n = len(x)
 C = np.r_[0.0, np.cumsum(x)]
 i = np.arange(n)
 a = np.maximum(i - w // 2, 0)
 b = np.minimum(i + w // 2 + 1, n)
 return (C[b] - C[a]) / (b - a)


def fill(x, ob, P):
 n = len(x)
 i = np.arange(n)
 if ob.all():
  return x
 x = x.copy()
 base = np.interp(i, i[ob], x[ob])
 if P < 2 or n < 2 * P:
  x[~ob] = base[~ob]
  return x
 ix, p = cyc(n, P)
 X = np.where(ob, x, np.nan)[ix]
 good = np.isfinite(X).sum(1) >= max(2, p // 3)
 if good.sum() < 2:
  x[~ob] = base[~ob]
  return x
 lv = np.nanmedian(X[good], 1)
 sh = X[good] - lv[:, None]
 has = np.isfinite(sh).any(0)
 pm = np.zeros(p)
 pm[has] = np.nanmedian(sh[:, has], 0)
 lev = np.interp(i, ix[good].mean(1), lv)
 x[~ob] = (lev + pm[phase(i, n, P)])[~ob]
 return x


def tame(x, P):
 # pull one-off events back to the bound set by other cycles
 n = len(x)
 if P < 2 or n < 4 * P:
  return x
 ix, p = cyc(n, P)
 X = x[ix]
 R = X - np.median(X, 1)[:, None]
 pm = np.median(R, 0)
 R = R - pm
 s = 1.4826 * csm(np.median(np.abs(R), 0), max(1, p // 12))
 s = np.maximum(s, 0.3 * s.mean()) + 1e-12
 if s.mean() < 1e-9:
  return x
 bad = np.abs(R) > 4 * s
 if bad.mean() > 0.1 or not bad.any():
  return x
 f = bad.ravel()
 k = f.size - 1
 while k >= 0 and f[max(0, k - 2):k + 1].any():
  f[k] = False
  k -= 1
 bad = f.reshape(bad.shape)
 x = x.copy()
 x[ix[bad]] -= (R - np.clip(R, -4 * s, 4 * s))[bad]
 return x


def template(r, P):
 # shrunk cycle shape and its in-sample optimism
 n = len(r)
 ix, p = cyc(n, P)
 ix = ix[-60:]
 K = len(ix)
 X = r[ix]
 mu = X.mean(1)
 sl = np.gradient(mu) if K > 1 else np.zeros(1)
 sl[0] *= .5
 sl[-1] *= .5
 R = X - mu[:, None] - sl[:, None] * ((np.arange(p) - (p - 1) / 2) / p)[None]
 w = 0.5 ** (np.arange(K - 1, -1, -1) / 10.0)
 w /= w.sum()
 ke = 1 / (w ** 2).sum()
 if K >= 4:
  T = np.median(R, 0)
  E = R - T
  s = csm(np.abs(E).mean(0), max(1, p // 12)) * 1.25
  R = T + np.clip(E, -2.5 * s, 2.5 * s)
 wd = p // 12 if p >= 20 else 1
 S = csm(csm(R, wd), wd)
 out = np.zeros(p)
 g0 = 0.0
 pen = 2 * (1 + 2 / (K - 1.0))
 for part in ((S, R - S) if wd > 1 else (R,)):
  T = w @ part
  err = (w @ (part - T) ** 2).mean() / (1 - 1 / ke) / ke
  en = (T ** 2).mean()
  g = max(0.0, 1 - pen * err / en) if en > 1e-20 else 0.0
  out += g * T
  g0 = max(g0, g)
 return out - out.mean(), g0 / ke


def waves(r):
 # free-frequency sinusoids, kept only if the first 2/3 forecasts the rest
 L = len(r)
 z = r - ma(r, L // 6)
 c = L * 2 // 3
 t = np.arange(L) - L / 2.0
 nf = 1 << (int(math.log2(L)) + 2)
 fmin = 6.0 / L

 def gn(par, a, b, it):
  tt = t[a:b]
  for _ in range(it):
   th = np.outer(tt, par[:, 2])
   co, si = np.cos(th), np.sin(th)
   A = np.concatenate([co, si, tt[:, None] * (par[:, 1] * co - par[:, 0] * si)], 1)
   G = A.T @ A
   G[np.diag_indices_from(G)] *= 1 + 1e-6
   G[np.diag_indices_from(G)] += 1e-12
   q = np.linalg.solve(G, A.T @ z[a:b]).reshape(3, -1)
   par = np.stack([q[0], q[1], par[:, 2] + np.clip(q[2], -1.5 / (b - a), 1.5 / (b - a))], 1)
  th = np.outer(tt, par[:, 2])
  A = np.concatenate([np.cos(th), np.sin(th)], 1)
  G = A.T @ A
  G[np.diag_indices_from(G)] += 1e-6 * (b - a)
  par[:, :2] = np.linalg.solve(G, A.T @ z[a:b]).reshape(2, -1).T
  return par

 def ev(par, tt):
  th = np.outer(tt, par[:, 2])
  return np.cos(th) @ par[:, 0] + np.sin(th) @ par[:, 1]

 v0 = (z[c:] ** 2).mean()
 if not v0 > 1e-18:
  return None
 par = np.zeros((0, 3))
 res = z[:c].copy()
 han = np.hanning(c)
 best = (0.0, None, 0)
 for k in range(1, 11):
  F = np.abs(np.fft.rfft(res * han, nf))
  F[:int(fmin * nf) + 1] = 0
  om = 2 * math.pi * F.argmax() / nf
  par = gn(np.r_[par, [[1e-9, 1e-9, om]]], 0, c, 1)
  res = z[:c] - ev(par, t[:c])
  f = ev(par, t[c:])
  e = 1 - ((z[c:] - f) ** 2).mean() / v0
  if e > best[0]:
   best = (e, par.copy(), k)
   b = float(np.clip(f @ z[c:] / (f @ f + 1e-18), 0, 1))
   wide = math.sqrt(max((z[c:] - f) @ (z[c:] - f) / (L - c), 0) / ((res @ res) / c + 1e-18))
  if (k >= 2 and best[0] < .04) or k - best[2] >= 3:
   break
 if best[0] < .15:
  return None
 par = gn(best[1], 0, L, 3)
 if not np.isfinite(par).all():
  return None
 return lambda i: b * ev(par, i - L / 2.0), min(max(wide, 1), 1.5)


def farlevel(r, wins, H):
 # tail-mean weights derived from how block means differ
 n = len(r)
 C = np.r_[0.0, np.cumsum(r)]
 ss, D, W = [], [], []
 s = 1
 while s <= n // 5:
  M = (C[s:] - C[:-s]) / s
  ss.append(s)
  D.append(((M[s:] - M[:-s]) ** 2).mean())
  W.append(math.sqrt(min(n / (2.0 * s), 60)))
  s *= 2
 ss, D, W = np.array(ss, float), np.array(D), np.array(W)
 if not D.min() > 1e-18:
  return None
 taus = [2.0]
 while taus[-1] * 4 < n:
  taus.append(taus[-1] * 4)
 taus.append(5.0 * n)

 def S(w, tau):
  q = -math.expm1(-1 / tau)
  ro = 1 - q
  return w * (1 + ro) / q + 2 * ro * np.expm1(-w / tau) / q ** 2
 A = [2 / ss] + [(4 * S(ss, a) - S(2 * ss, a)) / ss ** 2 for a in taus]
 A = np.array(A).T
 A = A * (W / D)[:, None]
 nm = np.sqrt((A ** 2).sum(0))
 try:
  co = nnls(A / nm, W)[0] / nm
 except Exception:
  return None
 w = np.array(wins, float)
 m1, m2 = np.minimum.outer(w, w), np.maximum.outer(w, w)
 h = np.arange(1, H + 1.0)
 G = co[0] / m2
 c = np.zeros((len(w), H))
 for a, k in zip(taus, co[1:]):
  if k > 0:
   G = G + k * (S(m1, a) + S(m2, a) - S(m2 - m1, a)) / 2 / (m1 * m2)
   q = -math.expm1(-1 / a)
   c += k * np.outer(-np.expm1(-w / a) / (w * q), np.exp(-h / a))
 big = 1e4 * (co.sum() + 1e-12)
 G = G + big + np.eye(len(w)) * 1e-6 * co.sum()
 B = np.linalg.solve(G, c + big)
 return B / B.sum(0)


def holt(y, H, m):
 # 100 damped-trend smoothers averaged by their own errors
 n = len(y)
 sf = np.zeros(H)
 pos = y.min() > 0
 mul = False
 if m >= 2 and n >= 2 * m:
  lv = ma(y, m)
  mul = pos and lv.min() > 0
  d = y / lv - 1 if mul else y - lv
  ix, p = cyc(n, m)
  R = d[ix]
  K = len(R)
  s = np.median(R, 0)
  s = s - s.mean()
  err = ((R - s) ** 2).sum() / max(K - 1, 1) / p / K
  s = s * max(0.0, 1 - 2 * err / ((s ** 2).mean() + 1e-300))
  ph = phase(np.arange(n), n, m)
  z = y / np.maximum(1 + s[ph], .05) if mul else y - s[ph]
  sf = s[np.arange(H) % p]
 else:
  z = y
 a, b, f = [g.ravel() for g in np.meshgrid([.1, .3, .5, .75, .97], [.03, .1, .25, .5], [0, .8, .9, .97, 1.])]
 l = np.full(a.size, z[:3].mean())
 v = np.full(a.size, np.median(np.diff(z[:8])))
 Ls, Bs = np.empty((n, a.size)), np.empty((n, a.size))
 for t in range(n):
  u = l + f * v
  l1 = u + a * (z[t] - u)
  v = f * v + b * (l1 - l - f * v)
  l = l1
  Ls[t], Bs[t] = l, v
 hs = np.unique(np.geomspace(1, max(1, min(H, n // 2)), 7).astype(int))
 pw = np.cumsum(f[None] ** np.arange(1, H + 1)[:, None], 0)
 st = min(4, n // 3)
 E = 0
 for h in hs:
  E = E + np.abs(Ls[st:n - h] + Bs[st:n - h] * pw[h - 1] - z[st + h:, None]).mean(0)
 w = (E / max(E.min(), 1e-300) + 1e-9) ** -10.0 if E.min() > 0 else (E <= 0) * 1.0
 w /= w.sum()
 out = (l + v * pw) @ w
 return out * (1 + sf) if mul else out + sf


def core(y, H, m, freq):
 ob = np.isfinite(y)
 y = y[np.argmax(ob):][-8192:]
 ob = np.isfinite(y)
 n = len(y)
 yo = y[ob]
 nonneg = yo.min() >= 0
 # periods
 day, sub, year = steps(freq)
 P = [float(m)] if m > 1 else []
 if sub:
  P += [day, 7 * day]
 elif day:
  P += [7 * day]
 if year > 3:
  P += [year]
 P = sorted(p for p in P if p >= 2 and n >= 2 * p)
 P = [p for p in P if not any(p < q < 1.05 * p for q in P)]
 P = sorted(set(P))
 wk = 7 * day if sub and any(abs(p - 7 * day) < 1e-6 for p in P) else 0
 short = [p for p in P if (p <= day * 1.001 if sub else p < 60 or p == P[0])]
 if not short:
  short = P[:1]
 P0 = short[0] if short else 1.0
 for p in short:
  if n >= 5 * p and p > P0:
   P0 = p
 p0 = int(math.floor(P0 + 1e-9))
 # scale
 lo, med, hi = np.quantile(yo, [.05, .5, .98])
 tr = nonneg and n >= 40 and hi > 1.5 * lo
 if tr:
  sc = float(np.median(yo[yo > 0])) * max(1.0, (120.0 / n) ** 3)
  ce = 0.0
  x = np.arcsinh(y / sc)
 else:
  ce = float(med)
  sc = float(np.abs(yo - med).mean()) or 1.0
  x = (y - ce) / sc
 xo = fill(x, ob, P0)
 x = tame(xo, wk if wk and n >= 5 * wk else P0)
 # what repeats
 i = np.arange(n)
 fut = np.arange(n, n + H + p0)
 seas, sfut = np.zeros(n), np.zeros(H + p0)
 lseas, lfut = np.zeros(n), np.zeros(H + p0)
 wide = 1.0
 for p in P:
  T, op = template(x - seas, p)
  a, b = T[phase(i, n, p)], T[phase(fut, n, p)]
  seas, sfut = seas + a, sfut + b
  if p > P0:
   lseas, lfut = lseas + a, lfut + b
  wide += op
 wav = None
 if n >= 48:
  L = min(n, 1500)
  wav = waves((x - seas)[-L:])
 if wav:
  f, wd = wav
  wide *= wd
  x, xo, ob, seas, lseas = x[-L:], xo[-L:], ob[-L:], seas[-L:], lseas[-L:]
  n = L
  i = np.arange(n)
  a, b = f(i), f(np.arange(n, n + H + p0))
  seas, sfut, lseas, lfut = seas + a, sfut + b, lseas + a, lfut + b
 r = x - seas
 ro = xo - seas
 # is it still drifting, and how noisy is one step
 raw = []
 for l in (min(H, n // 5), min(H, n // 5) // 2):
  l = max(l, 1)
  a, b = np.abs(r[l:] - r[:-l]).mean(), np.abs(r[2 * l:] - r[:-2 * l]).mean()
  raw.append(min(max((b / a - 1.1) / .27, 0), 1) if a > 1e-12 else 0.0)
 g = n / (n + 60.0)
 drift = g * (raw[0] + raw[1]) / 2 + (1 - g) * .8
 k = max(2, min(13, n // 4))
 a, b = np.abs(np.diff(r)).mean() ** 2, np.abs(r[k:] - r[:-k]).mean() ** 2
 q = max((b - a) / (k - 1), 1e-4 * a + 1e-18)
 e = max((a - q) / 2, 0)
 s = q / (e + 1e-18)
 gain = 1 / (.5 + math.sqrt(.25 + 1 / s))
 we = 2 / gain - 1
 # calm version for long windows
 bl = max(p0, 16) if P0 < 200 or n > 8 * P0 else 16
 rc = r
 nb = n // bl
 if nb >= 4:
  bm = np.median(r[n - nb * bl:].reshape(nb, bl), 1)
  bc = np.median(bm)
  s = 1.4826 * np.median(np.abs(bm - bc))
  bd = 1.5 / (1.03 - drift)
  bm = np.clip(bm, bc - bd * s, bc + bd * s)
  j = np.maximum((i - (n - nb * bl)) // bl, 0)
  base = np.interp(i, n - nb * bl + (np.arange(nb) + .5) * bl - .5, bm)
  d = r - base
  s = 1.4826 * np.median(np.abs(d))
  bd = 1.0 / (1.03 - drift)
  if s > 0:
   rc = base + np.clip(d, -bd * s, bd * s)
 wins = [1]
 while wins[-1] * 3 < n * .7:
  wins.append(wins[-1] * 3)
 wins.append(n)
 wa = np.array(wins)
 C1, C2 = np.r_[0.0, np.cumsum(r)], np.r_[0.0, np.cumsum(rc)]

 def tails(t):
  out = np.empty((len(t), len(wa)))
  for j, w in enumerate(wins):
   C = C1 if w <= max(bl, 9) else C2
   a = np.maximum(t + 1 - w, 0)
   out[:, j] = (C[t + 1] - C[a]) / (t + 1 - a)
  return out
 keep = wa[:-1] ** 2 / (wa[:-1] ** 2 + (we ** 2 - 1) / 3)
 far = 1 / (1 + 4.0 * wa[:-1] / n)

 def prior(h):
  return keep * (drift + (1 - drift) * far * np.exp(-h[:, None] / (2.5 * wa[:-1])))
 P1 = P0
 two = P1 >= 2 and n >= 3 * P1

 def shape(t, h, M):
  # yesterday and last week at the target hour
  if not two:
   return np.zeros((len(t), 0))
  k = np.ceil(h / P1 - 1e-9)
  s1 = np.clip(np.round(t + h - k * P1).astype(int), 0, t)
  a = np.maximum(t + 1 - p0, 0)
  F1 = r[s1] - (C1[t + 1] - C1[a]) / (t + 1 - a)
  L2 = wk or P1
  k = np.ceil(h / L2 - 1e-9) + (0 if wk else 1)
  s2 = np.clip(np.round(t + h - k * L2).astype(int), 0, t)
  a = np.maximum(s2 - p0 // 2, 0)
  b = np.minimum(np.maximum(a + p0, 1), t + 1)
  a = np.maximum(np.minimum(a, b - p0), 0)
  F2 = r[s2] - (C1[b] - C1[a]) / (b - a)
  return np.stack([F1, F2], 1)
 # width by phase and by recent activity
 ps = np.ones(p0)
 if P0 >= 2 and n >= 4 * P0:
  ix, _ = cyc(n, P0)
  X = r[ix[-60:]]
  X = X - np.median(X, 1)[:, None]
  X = csm(np.abs(X - np.median(X, 0)).mean(0), p0 // 12 if p0 >= 20 else 1)
  K = min(len(ix), 60)
  if X.mean() > 1e-12:
   ps = (K * X / X.mean() + 4) / (K + 4)
 ad = np.abs(np.diff(r, prepend=r[0]))
 CA = np.r_[0.0, np.cumsum(ad)]
 wv = max(27, p0)
 am = CA[-1] / n + 1e-12

 def width(t, h):
  a = np.maximum(t + 1 - wv, 0)
  v = ((CA[t + 1] - CA[a]) / (t + 1 - a) + .25 * am) / (1.25 * am)
  v = np.clip(v, .3, 3) ** (.5 * np.exp(-h / (4.0 * wv)))
  return v * ps[phase(t + h, n, P0)]
 # pool route: values really seen at this phase
 K = int(min(28 if P0 >= 2 else 100, n // P0))
 pool = K >= (5 if P0 >= 2 else 12)
 if pool:
  ix, _ = cyc(n, P0)
  ix = ix[-K:]
  V = xo - lseas
  nbr = (-1, 0, 1) if p0 >= 20 else (0,)

  def pq(rows):
   A = np.concatenate([V[np.clip(rows + d, 0, n - 1)] for d in nbr])
   return np.quantile(A, LV, axis=0)
  qa, qh = pq(ix), pq(ix[:K // 2])
  half = ix[K // 2, 0]
 # backtests, one regression per distance band
 ed = [1, 2, 3]
 while ed[-1] <= H:
  ed.append(ed[-1] * 2 - 1)
 ed = [e for e in ed if e <= H] + [H + 1]
 t0 = max(3, n // 5)
 oi = i[ob]
 nw = len(wins) - 1
 nd = nw + (2 if two else 0)
 N = 256
 bs = []
 for h0, h1 in zip(ed[:-1], ed[1:]):
  h1 = min(h1, n - t0 - 2)
  if h1 <= h0 or len(oi) - np.searchsorted(oi, t0 + h1 - 1) < 3:
   break
  bs.append((h0, h1))
 hc = np.array([math.sqrt(a * (b - .5)) for a, b in bs])
 if bs:
  B = len(bs)
  bs = np.array(bs)
  hh = (bs[:, :1] + (np.arange(N) * 0.6180339887 % 1 * (bs[:, 1:] - bs[:, :1])).astype(int)).ravel()
  fr = np.tile(((np.arange(N) + .5) / N) ** 1.4, B)
  cnt = len(oi) - np.searchsorted(oi, t0 + hh)
  u = oi[len(oi) - 1 - (fr * cnt).astype(int)]
  t = u - hh
  M = tails(t)
  X = np.concatenate([M[:, :-1] - M[:, 1:], shape(t, hh, M)], 1)
  er = (ro[u] - M[:, -1] - (X[:, :nw] * prior(hh * 1.0)).sum(1)).reshape(B, N)
  X = X.reshape(B, N, nd)
  ni = np.minimum((n - t0) / hc, min(N, len(oi) - 1.0))[:, None]
  dg = (X ** 2).mean(1)
  dg = 10 * (dg + 1e-6 * dg.max(1)[:, None] + 1e-12)[:, :, None] * np.eye(nd)
  w = np.ones((B, N))
  for _ in range(3):
   w *= ni / w.sum(1)[:, None]
   Y = (X * w[:, :, None]).transpose(0, 2, 1)
   dl = np.linalg.solve(Y @ X + dg, Y @ er[:, :, None])
   e = er - (X @ dl)[:, :, 0]
   a = np.abs(e)
   w = 1 / np.maximum(a, .3 * a.mean(1)[:, None] + 1e-12)
  dl = dl[:, :, 0]
  sw = width(t, hh * 1.0).reshape(B, N)
  w = (1.5 - fr).reshape(B, N)
  o = np.argsort(e / sw, 1)
  c = np.cumsum(np.take_along_axis(w, o, 1), 1)
  k = (c[:, None] < LV[:, None] * c[:, None, -1:]).sum(2)
  qs = np.take_along_axis(np.take_along_axis(e / sw, o, 1), k, 1)
  g = ni / (ni + 10)
  qs = g * qs + (1 - g) * (qs - qs[:, ::-1]) / 2
  c = qs[:, 4:5]
  qs = c * g + (qs - c) * wide * (1 + 1 / (1 + ni))
  wp = np.zeros(B)
  if pool:
   k = (u >= half).reshape(B, N)
   z = LV[:, None, None]
   A = (V[u] - qh[:, phase(u, n, P0)]).reshape(9, B, N)
   Y = e - qs.T[:, :, None] * sw
   la, lb = [(np.maximum(z * a, (z - 1) * a).sum(0) * k).sum(1) for a in (A, Y)]
   wp = np.where(k.sum(1) < 15, .4, np.clip(.4 + 2 * (1 - la / (lb + 1e-12)), 0, .8))
   zs = float((yo[-K * p0:] <= 0).mean()) if nonneg else 0.0
   wp = np.where(wp > .15, wp + (1 - wp) * min(max((zs - .3) / .4, 0), 1), wp)
 h = np.arange(1, H + 1.0)
 if not len(hc):
  s = np.abs(np.diff(r)).mean() * 1.25
  hc, dl, qs, wp = [1.0], [np.zeros(nd)], [Z * s], [0.0]
 lh, lc = np.log(h), np.log(hc)
 ip = lambda A: np.stack([np.interp(lh, lc, c) for c in np.array(A).T])
 De, Qe = ip(dl).T, ip(qs)
 wp = np.interp(lh, lc, wp)
 over = np.maximum(h / hc[-1], 1)
 if hc[-1] * 2 < H:
  De = De / over[:, None]
  Qe = Qe * over ** (.5 * drift)
 t = np.full(H, n - 1)
 M = tails(t[:1])
 d = (M[:, :-1] - M[:, 1:])[0]
 level = M[0, -1] + (prior(h) + De[:, :nw]) @ d
 if n > 200:
  B = farlevel(rc if drift < .5 else r, wins, H)
  if B is not None and np.isfinite(B).all():
   g = min((n - 200) / 200.0, 1) * h / (h + n / 4.0)
   level = (1 - g) * level + g * (M[0] @ B)
 mu = level + sfut[:H]
 if two:
  mu = mu + (shape(t, h, M) * De[:, nw:]).sum(1)
 # neighbouring days most like the target day
 if wk and not wav and n >= 14 * p0 and abs(P0 - day) < 1e-6 and p0 >= 4:
  X = x[n - (n // p0) * p0:].reshape(-1, p0)[-84:]
  Kd = len(X)
  A = X - X.mean(1)[:, None]
  lags = [l for l in list(range(1, 15)) + [21, 28] if l <= Kd]
  co = np.full((len(lags), 7, p0), np.nan)
  for a, l in enumerate(lags):
   if Kd - l >= 7:
    Df = np.abs(A[l:] - A[:-l])
    q = len(Df) // 7
    co[a] = (Df[len(Df) - 7 * q:].reshape(q, 7, p0).sum(0) + 2 * Df.mean(0)) / (q + 2)
  co = csm(co, max(3, p0 // 8))
  co = np.where(np.isfinite(co), co, np.nanmax(co) if np.isfinite(co).any() else 1.0)
  co = co + .02 * co.mean() + 1e-9
  nD = (H - 1) // p0 + 1
  Q = np.empty((7, p0))
  for j in range(min(7, nD)):
   ok = [a for a, l in enumerate(lags) if l > j]
   val = A[[Kd + j - lags[a] for a in ok]]
   w = (co[ok, j].min(0) / co[ok, j]) ** 4
   o = np.argsort(val, 0)
   val, w = np.take_along_axis(val, o, 0), np.take_along_axis(w, o, 0)
   w = w / w.sum(0)
   c = np.cumsum(w, 0)
   w = np.clip(np.minimum(c, .75) - np.maximum(c - w, .25), 0, None)
   Q[j] = (w * val).sum(0) / w.sum(0)
  S = sfut[:nD * p0].reshape(nD, p0)
  s = (S.mean(1)[:, None] + Q[np.arange(nD) % 7]).ravel()[:H]
  mu = .5 * mu + .5 * (level + s)
 F = mu + Qe * width(t, h)
 if pool:
  E = qa[:, phase(n - 1 + h, n, P0)] + lfut[:H]
  F = (1 - wp) * F + wp * E
 a, b = xo.min(), xo.max()
 c = (b - a) * (.3 + min(H / n, 1.0) * drift)
 F = np.clip(F, a - c, b + c)
 F = np.sinh(F) * sc if tr else F * sc + ce
 if len(y) < 250 and len(yo) >= 8:
  yf = fill(y, np.isfinite(y), P0)
  th = holt(yf, H, P[0] if P and P[0] < 300 else 1)
  a, b = yf.min(), yf.max()
  th = np.clip(th, a - (b - a) * 2, b + (b - a) * 2)
  F = F + .4 * min(1, (250 - len(y)) / 100.0) * (th - F[4])
 F = np.sort(F, 0)
 # hard walls the history itself shows
 a, b = yo.min(), yo.max()
 if nonneg:
  F = np.maximum(F, 0)
 if (yo == a).mean() > .02 and len(yo) > 50:
  F = np.maximum(F, a)
 if (yo == b).mean() > .02 and len(yo) > 50:
  F = np.minimum(F, b)
 return F


def predict(y, H, m, freq):
 H = max(int(H), 1)
 y = np.array(y, dtype=float).ravel()
 y[~np.isfinite(y)] = np.nan
 o = y[np.isfinite(y)]
 if len(o) == 0:
  return np.zeros((9, H))
 big = float(np.abs(o).max())
 if o.min() == o.max():
  return np.full((9, H), o[-1])
 out = None
 with np.errstate(all='ignore'):
  if len(o) >= 8:
   try:
    out = core(y / big, H, int(m or 1), freq) * big
   except Exception:
    out = None
  if out is None or not np.isfinite(out).all():
   z = o[-200:] / big
   s = 1.25 * np.abs(np.diff(z)).mean() * np.sqrt(np.minimum(np.arange(1, H + 1), len(z)))
   c = np.full(H, z[-1])
   if 1 < int(m or 1) <= len(z):
    c = z[len(z) - int(m) + np.arange(H) % int(m)]
   out = np.clip(c + Z[:, None] * s, -1e3, 1e3)
   if o.min() >= 0:
    out = np.maximum(out, 0)
   out = np.clip(out * big, -1.7e308, 1.7e308)
  if (o == np.round(o)).all() and np.median(np.abs(o[o != 0])) < 10:
   out = np.round(out)
 return np.sort(np.nan_to_num(out), 0)
