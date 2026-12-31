import math
import numpy as np
from scipy.optimize import nnls

TAU = 2.0 * math.pi
QS = np.linspace(0.1, 0.9, 9)
ZQ = np.array([-1.28155, -0.84162, -0.5244, -0.25335, 0.0, 0.25335, 0.5244, 0.84162, 1.28155])

def _cs(x):
  c = np.empty(len(x) + 1)
  c[0] = 0.0
  np.cumsum(x, out=c[1:])
  return c

def _fold(x, p, fill=np.nan):
  n = len(x)
  pad = (-n) % p
  if pad == 0:
    return x.reshape(n // p, p).copy(), 0
  M = np.empty(n + pad, dtype=x.dtype)
  M[:pad] = fill
  M[pad:] = x
  return M.reshape((n + pad) // p, p), pad

def _fnear(a, fb=0.0):
  ok = np.isfinite(a)
  if ok.all():
    return a.copy()
  if not ok.any():
    return np.full(len(a), fb)
  vi = np.flatnonzero(ok)
  ix = np.arange(len(a))
  p = np.searchsorted(vi, ix)
  l, r = np.clip(p - 1, 0, len(vi) - 1), np.clip(p, 0, len(vi) - 1)
  return a[np.where(ix - vi[l] > vi[r] - ix, vi[r], vi[l])].copy()

def _nmed_r(A, fb=0.0):
  R, C = A.shape
  if C == 0:
    return np.full(R, fb)
  fin = np.isfinite(A)
  if fin.all():
    return np.median(A, axis=1)
  cnt = fin.sum(1)
  S = np.sort(np.where(fin, A, np.inf), axis=1)
  z0 = cnt == 0
  if z0.any():
    S[z0, 0] = 0.0
  r = np.arange(R)
  out = 0.5 * (S[r, np.maximum((cnt - 1) // 2, 0)] + S[r, np.maximum(cnt // 2, 0)])
  return np.where(z0, fb, out)

def _med0(M, pad, ok, fb=0.0):
  if ok and (not pad or M.shape[0] > 4):
    return np.median(np.ascontiguousarray((M[1:] if pad else M).T), axis=1)
  return _nmed_r(np.ascontiguousarray(M.T), fb)

def _med1(M, pad, ok, fb=0.0):
  if not ok:
    return _fnear(_nmed_r(M, np.nan), fb)
  if not pad:
    return np.median(M, axis=1)
  return np.concatenate(([float(np.median(M[0, pad:]))], np.median(M[1:], axis=1)))

def _nq(M, qs, ok=False):
  A = np.ascontiguousarray(M.T)
  C, R = A.shape
  if ok or np.isfinite(A).all():
    S = np.sort(A, axis=1)
    pos = qs * (R - 1)
    lo = pos.astype(np.intp)
    hi = np.minimum(lo + 1, R - 1)
    return (S[:, lo] + (pos - lo)[None, :] * (S[:, hi] - S[:, lo])).T
  fin = np.isfinite(A)
  cnt = fin.sum(1)
  S = np.sort(np.where(fin, A, np.inf), axis=1)
  z0 = cnt == 0
  if z0.any():
    S[z0, 0] = 0.0
  cm1 = np.maximum(cnt - 1, 0)
  pos = cm1[:, None] * qs[None, :]
  lo = pos.astype(np.intp)
  hi = np.minimum(lo + 1, cm1[:, None])
  r = np.arange(C)[:, None]
  v0 = S[r, lo]
  out = (v0 + (pos - lo) * (S[r, hi] - v0)).T
  if z0.any():
    gv = A[fin]
    gq = np.quantile(gv, qs) if len(gv) else np.zeros(len(qs))
    out = np.where(z0[None, :], gq[:, None], out)
  return out

def _csmooth(a, r):
  n = a.shape[-1]
  if r <= 0 or n <= 2:
    return a.copy()
  r = min(r, n - 1)
  w = 2 * r + 1
  p = np.concatenate([a[..., -r:], a, a[..., :r]], axis=-1)
  c = np.empty(p.shape[:-1] + (p.shape[-1] + 1,))
  c[..., 0] = 0.0
  np.cumsum(p, axis=-1, out=c[..., 1:])
  return (c[..., w:] - c[..., :-w]) / w

def _wq(v, w, qs):
  n = len(v)
  if n == 0:
    return np.zeros(len(qs))
  if n == 1:
    return np.full(len(qs), float(v[0]))
  ix = np.argsort(v)
  ws = np.maximum(w[ix], 0.0)
  s = float(ws.sum())
  if s <= 0.0:
    ws, s = np.ones(n), float(n)
  return np.interp(qs, (np.cumsum(ws) - 0.5 * ws) / s, v[ix])

def _wiqm(v, w):
  ix = np.argsort(v, axis=0)
  vs = np.take_along_axis(v, ix, axis=0)
  ws = np.maximum(np.take_along_axis(w, ix, axis=0), 0.0)
  wn = ws / np.maximum(ws.sum(0, keepdims=True), 1e-18)
  cw = np.cumsum(wn, axis=0)
  wt = np.maximum(0.0, np.minimum(cw, 0.75) - np.maximum(cw - wn, 0.25))
  return (wt * vs).sum(0) / np.maximum(wt.sum(0), 1e-18)

def _pinball(yt, qp):
  d = yt[None, :] - qp
  return float(np.mean(np.maximum(QS[:, None] * d, (QS[:, None] - 1.0) * d)))

def _parse_periods(freq, m, N):
  s = str(freq).strip().split('-')[0].upper() if freq is not None else ''
  i = 0
  while i < len(s) and s[i].isdigit():
    i += 1
  k, u = (max(1, int(s[:i])) if i > 0 else 1), s[i:]
  cand, pd, pw, spd, sph, mi = [], 0, 0, 0.0, 0.0, 0
  sub = {'S': (86400., 3600.), 'SEC': (86400., 3600.), 'T': (1440., 60.), 'MIN': (1440., 60.), 'H': (24., 0.), 'HR': (24., 0.)}
  cal = {'D': (7, 365), 'B': (5, 260), 'W': (52,), 'M': (12,), 'MS': (12,), 'ME': (12,), 'Q': (4,), 'QS': (4,), 'QE': (4,)}
  if u in sub:
    spd, sph = sub[u][0] / k, sub[u][1] / k
  elif k == 1 and u in cal:
    cand.extend(cal[u])
  if spd > 1.0 and abs(spd - round(spd)) < 1e-6:
    pd = int(round(spd))
    pw = 7 * pd
    cand.extend([pd, pw])
    if sph >= 2.0 and abs(sph - round(sph)) < 1e-6 and pd > 288:
      cand.append(int(round(sph)))
  try:
    mi = int(m) if m is not None else 0
  except (ValueError, TypeError):
    mi = 0
  if mi >= 2:
    cand.append(mi)
    if not s and mi in (24, 48, 96, 144, 288):
      pd, pw = mi, 7 * mi
      cand.append(pw)
  ps = sorted({int(p) for p in cand if 2 <= p <= N // 2 and p <= 2048})
  if len(ps) > 3:
    ps = sorted({ps[0], ps[-1], mi if mi in ps and mi not in (ps[0], ps[-1]) else ps[1]})
  return ps, pd, pw, mi

def _impute(z, p):
  if np.isfinite(z).all():
    return z.copy()
  gm = float(np.nanmedian(z))
  if p < 2 or len(z) < 2 * p:
    return _fnear(z, gm)
  M, pad = _fold(z, p, np.nan)
  cm = _med1(M, pad, False, gm)
  pm = _med0(M - cm[:, None], pad, False, 0.0)
  return np.where(np.isfinite(M), M, cm[:, None] + pm[None, :]).ravel()[pad:].copy()

def _winsorize(z, obs, periods, ok):
  N = len(z)
  cands = [p for p in periods if N // p >= 4 and p <= 1024]
  if not cands:
    return z.copy()
  p = cands[-1]
  M, pad = _fold(z if ok else np.where(obs, z, np.nan), p, np.nan)
  K = M.shape[0]
  cm = _med1(M, pad, ok, float(np.median(z[obs])))
  C = M - cm[:, None]
  pm = _med0(C, pad, ok, 0.0)
  R = C - pm[None, :]
  aR = np.abs(R)
  if ok:
    fin = np.ones(K * p, dtype=bool)
    fin[:pad] = False
    fin = fin.reshape(K, p)
  else:
    fin = np.isfinite(R)
    if not fin.any():
      return z.copy()
  pmad = _med0(aR, pad, ok, 0.0)
  gmad = float(np.median(pmad))
  if gmad <= 1e-12:
    gmad = float(pmad.mean())
  if gmad <= 1e-12:
    return z.copy()
  rad = max(1, min(3, p // 12)) if p >= 6 else 0
  smad = _csmooth(pmad, rad) if rad else pmad
  bnd = 5.9304 * np.maximum(0.75 * smad + 0.25 * gmad, 0.25 * gmad)[None, :]
  out = fin & (np.where(fin, aR, 0.0) > bnd)
  if int(out.sum()) > 0.10 * int(obs.sum()):
    return z.copy()
  o1 = out.ravel()[pad:].copy()
  i = N - 1
  while i >= 0 and (o1[i] or not obs[i]):
    o1[i] = False
    i -= 1
  if not o1.any():
    return z.copy()
  of = np.zeros(K * p, dtype=bool)
  of[pad:] = o1
  return np.where(of.reshape(K, p), cm[:, None] + pm[None, :] + np.clip(R, -bnd, bnd), M).ravel()[pad:].copy()

def _seas_tpl(r, obs, p, ok):
  N = len(r)
  st = max(0, N - 52 * p)
  M, pad = _fold(r[st:], p, 0.0)
  Mo, _ = _fold(obs[st:], p, False)
  K = M.shape[0]
  if K < 2:
    return np.zeros(p), 1.0, False
  vp = np.ones(K * p, dtype=bool)
  vp[:pad] = False
  vp = vp.reshape(K, p)
  co, cp = Mo.sum(1), vp.sum(1)
  L = np.where(co > 0, np.where(Mo, M, 0.0).sum(1) / np.maximum(co, 1), np.where(vp, M, 0.0).sum(1) / np.maximum(cp, 1))
  if pad > 0 and co[0] < 0.5 * p and K >= 3:
    L[0] = L[1]
  X = M - np.interp(np.arange(0., K * p), (np.arange(0., K) + 0.5) * p - 0.5, L).reshape(K, p)
  if K >= 4 and Mo.any():
    okm = ok and (pad == 0 or K > 4)
    pm = _med0(X if okm else np.where(Mo, X, np.nan), pad, okm, 0.0)
    dx = X - pm[None, :]
    adx = np.abs(dx)
    pmad = _med0(adx if okm else np.where(Mo, adx, np.nan), pad, okm, 0.0)
    gmad = float(np.median(pmad))
    if gmad <= 1e-12:
      gmad = float(pmad.mean())
    if gmad > 1e-12:
      bnd = 3.7065 * np.maximum(0.75 * pmad + 0.25 * gmad, 0.25 * gmad)[None, :]
      fl = Mo & (np.where(Mo, adx, 0.0) > bnd)
      if int(fl.sum()) < 0.20 * max(int(Mo.sum()), 1):
        X = np.where(fl, pm[None, :] + np.clip(dx, -bnd, bnd), X)
  W = (0.94 ** np.arange(K - 1, -1, -1, dtype=float))[:, None] * Mo
  ws = W.sum(0)
  Wn = np.where(ws[None, :] > 0.0, W / np.maximum(ws[None, :], 1e-12), 0.0)
  sw2 = (Wn * Wn).sum(0)
  neff = np.where(sw2 > 0.0, 1.0 / np.maximum(sw2, 1e-12), 1.0)
  Xf = np.where(Mo, X, (Wn * X).sum(0)[None, :])
  Xf -= Xf.mean(1, keepdims=True)
  mn = float(neff.mean())

  def _sh(U):
    Tu = (Wn * U).sum(0)
    Tu -= Tu.mean()
    vj = (Wn * ((U - Tu[None, :]) ** 2)).sum(0) / np.maximum(1.0 - sw2, 1e-6)
    es, ee = float((Tu * Tu).mean()), float((vj / np.maximum(neff, 1.0)).mean())
    if mn < 1.5 or es <= 1e-18:
      return np.zeros(p), 0.0
    a = max(0.0, (es - 2.0 * ee) / es)
    return a * Tu, a

  if p <= 4:
    T, a_s = _sh(Xf)
    act = a_s > 0.0
  else:
    kc = min(6, max(1, p // 6))
    ang = (TAU / p) * np.arange(0., p)[:, None] * np.arange(1., kc + 1)[None, :]
    sc = math.sqrt(2.0 / p)
    B = np.hstack([sc * np.cos(ang), sc * np.sin(ang)])
    Xs = (Xf @ B) @ B.T
    Ts, a_s = _sh(Xs)
    Td, a_d = _sh(Xf - Xs)
    T = Ts + Td
    T -= T.mean()
    act = (a_s > 0.0) or (a_d > 0.0)
  return T, float(np.median(neff)), act

def _detr(x):
  t = np.arange(0., len(x)) - 0.5 * (len(x) - 1)
  return x - (float(x.mean()) + (float(np.dot(t, x)) / max(float(np.dot(t, t)), 1.0)) * t)

def _en1(f, ce, se, n):
  w = 2.0 * TAU * f
  sw = math.sin(0.5 * w)
  if abs(sw) < 1e-9:
    ur, ui = float(n), 0.0
  else:
    amp = math.sin(0.5 * w * n) / sw
    ang = 0.5 * w * (n - 1)
    ur, ui = amp * math.cos(ang), amp * math.sin(ang)
  cc, ss, cs = 0.5 * (n + ur), 0.5 * (n - ur), 0.5 * ui
  return ((ss * ce - cs * se) * ce + (cc * se - cs * ce) * se) / max(cc * ss - cs * cs, 1e-12)

def _ref_f(e, f0, flo, fhi, step, cs_s, sn_s, c0, s0):
  n = len(e)
  ec, es = e * cs_s, e * sn_s
  a0, b0 = float(np.dot(c0, e)), float(np.dot(s0, e))
  ac, as_ = float(np.dot(c0, ec)), float(np.dot(c0, es))
  bc, bs = float(np.dot(s0, ec)), float(np.dot(s0, es))
  fm, fp = f0 - step, f0 + step
  e0 = _en1(f0, a0, b0, n)
  em = _en1(fm, ac + bs, bc - as_, n) if fm >= flo else -1.0
  ep = _en1(fp, ac - bs, bc + as_, n) if fp <= fhi else -1.0
  if em > e0 and em >= ep:
    return fm
  if ep > e0:
    return fp
  if em >= 0.0 and ep >= 0.0:
    d = em - 2.0 * e0 + ep
    if d < -1e-12:
      return float(np.clip(f0 + np.clip(0.5 * (em - ep) / d, -0.5, 0.5) * step, flo, fhi))
  return f0

def _harmonics(r, H):
  N = len(r)
  if N < 64:
    return None, None, False
  L = min(N, 1024)
  seg = r[-L:]
  Ltr = (2 * L) // 3
  if Ltr < 40 or L - Ltr < 20:
    return None, None, False
  ytr = _detr(seg[:Ltr])
  etr0 = float(np.dot(ytr, ytr))
  if etr0 <= 1e-18:
    return None, None, False
  nf = 1 << (2 * Ltr - 1).bit_length()
  ff = np.fft.rfftfreq(nf)
  flo, fhi, msep = 2.5 / Ltr, 0.49, 0.35 / Ltr
  sp = np.abs(np.fft.rfft(ytr, n=nf)) ** 2
  sp[(ff < flo) | (ff > fhi)] = 0.0
  idx = int(np.argmax(sp))
  if sp[idx] <= 1e-24 or 2.0 * float(sp[idx]) / (Ltr * etr0) < 0.03:
    return None, None, False
  yva = _detr(seg[Ltr:])
  eva0 = float(np.dot(yva, yva))
  if eva0 <= 1e-18:
    return None, None, False
  ttr, tva = np.arange(0., Ltr), np.arange(float(Ltr), float(L))
  s1, s2 = 0.18 / Ltr, 0.10 / Ltr
  c1, n1 = np.cos((TAU * s1) * ttr), np.sin((TAU * s1) * ttr)
  c2, n2 = np.cos((TAU * s2) * ttr), np.sin((TAU * s2) * ttr)
  A = np.empty((Ltr, 20))
  fs, res, br2, bfs, eprev = [], ytr.copy(), -1e9, [], etr0

  def _sc(M, t, j, f):
    a = (TAU * f) * t
    M[:, 2 * j], M[:, 2 * j + 1] = np.cos(a), np.sin(a)

  def _fit(M, y, k):
    Ak = M[:, :2 * k]
    G = Ak.T @ Ak
    G.flat[::2 * k + 1] += 1e-4 * len(y)
    try:
      cf = np.linalg.solve(G, Ak.T @ y)
    except np.linalg.LinAlgError:
      cf = np.zeros(2 * k)
    return cf, y - Ak @ cf

  for k in range(1, 11):
    if k > 1:
      sp = np.abs(np.fft.rfft(res, n=nf)) ** 2
      sp[(ff < flo) | (ff > fhi)] = 0.0
      for fo in fs:
        sp[np.abs(ff - fo) < msep] = 0.0
      idx = int(np.argmax(sp))
      if sp[idx] <= 1e-24:
        break
    f0 = float(ff[idx])
    a0 = (TAU * f0) * ttr
    fn = _ref_f(res, f0, flo, fhi, s1, c1, n1, np.cos(a0), np.sin(a0))
    if any(abs(fn - fo) < 0.25 / Ltr for fo in fs):
      break
    fs.append(fn)
    _sc(A, ttr, k - 1, fn)
    cf, res = _fit(A, ytr, k)
    if k >= 2:
      mv = False
      for j in range(k):
        ej = res + A[:, 2 * j] * cf[2 * j] + A[:, 2 * j + 1] * cf[2 * j + 1]
        fj = _ref_f(ej, fs[j], flo, fhi, s2, c2, n2, A[:, 2 * j], A[:, 2 * j + 1])
        if abs(fj - fs[j]) > 1e-5 / Ltr and all(abs(fj - fs[o]) >= 0.25 / Ltr for o in range(k) if o != j):
          fs[j] = fj
          _sc(A, ttr, j, fj)
          mv = True
      if mv:
        cf, res = _fit(A, ytr, k)
    ang = TAU * tva[:, None] * np.asarray(fs)[None, :]
    pva = np.cos(ang) @ cf[0::2] + np.sin(ang) @ cf[1::2]
    pva -= pva.mean()
    r2 = 1.0 - float(((yva - pva) ** 2).sum()) / eva0
    if r2 > br2:
      br2, bfs = r2, list(fs)
    ecur = float(np.dot(res, res))
    if eprev - ecur < 0.01 * etr0 or (k >= 2 and br2 < 0.02) or (k >= 4 and r2 < br2 - 0.08):
      break
    eprev = ecur
  if br2 < 0.15 or not bfs:
    return None, None, False
  ya, ta, floa, sa = _detr(seg), np.arange(0., L), 2.0 / L, 0.10 / L
  ca, na = np.cos((TAU * sa) * ta), np.sin((TAU * sa) * ta)
  fr, kf = list(bfs), len(bfs)
  Aa = np.empty((L, 2 * kf))
  for j, fj in enumerate(fr):
    _sc(Aa, ta, j, fj)
  cf, res = _fit(Aa, ya, kf)
  for _ in range(2):
    mv = False
    for j in range(kf):
      ej = res + Aa[:, 2 * j] * cf[2 * j] + Aa[:, 2 * j + 1] * cf[2 * j + 1]
      fj = _ref_f(ej, fr[j], floa, fhi, sa, ca, na, Aa[:, 2 * j], Aa[:, 2 * j + 1])
      if abs(fj - fr[j]) > 1e-5 / L and all(abs(fj - fr[o]) >= 0.25 / L for o in range(kf) if o != j):
        fr[j] = fj
        _sc(Aa, ta, j, fj)
        mv = True
    if mv:
      cf, res = _fit(Aa, ya, kf)
    else:
      break
  fa = np.asarray(fr)[None, :]
  ah = TAU * (np.arange(0., N) - (N - L))[:, None] * fa
  af = TAU * np.arange(float(L), float(L + H))[:, None] * fa
  hh = np.cos(ah) @ cf[0::2] + np.sin(ah) @ cf[1::2]
  hf = np.cos(af) @ cf[0::2] + np.sin(af) @ cf[1::2]
  if float(hf.std()) > 2.5 * max(float(ya.std()), 1e-12):
    return None, None, False
  return hh, hf, True

def _rob_base(res, pb, drift):
  N = len(res)
  if pb < 1 or N < 3 * pb:
    return res.copy()
  M, pad = _fold(res, pb, np.nan)
  K = M.shape[0]
  bm = _med1(M, pad, True, float(np.median(res)))
  gm = float(np.median(bm))
  sb = 1.4826 * float(np.median(np.abs(bm - gm)))
  if sb > 1e-12:
    kb = 1.5 + 3.5 * drift
    bm = np.clip(bm, gm - kb * sb, gm + kb * sb)
  base = np.interp(np.arange(float(pad), float(K * pb)), (np.arange(0., K) + 0.5) * pb - 0.5, bm)
  d = res - base
  sp = 1.4826 * float(np.median(np.abs(d)))
  if sp <= 1e-12:
    sp = 2.0 * float(np.abs(d).mean())
  if sp > 1e-12:
    kp = 1.0 + 2.5 * drift
    d = np.clip(d, -kp * sp, kp * sp)
  return base + d

def _allan(N, pb, H, csr, csb):
  Ls, lv = [], 1
  while lv <= N // 5:
    Ls.append(lv)
    lv *= 2
  if len(Ls) < 3:
    return None
  vo = np.empty(len(Ls))
  for i, l in enumerate(Ls):
    st = max(1, l // 4, (N - 2 * l) // 512)
    ix = np.arange(0, N - 2 * l + 1, st)
    df = (csr[ix + 2 * l] - 2.0 * csr[ix + l] + csr[ix]) / l
    sd = 1.4826 * float(np.median(np.abs(df)))
    if sd > 1e-12:
      df = np.clip(df, -4.0 * sd, 4.0 * sd)
    vo[i] = 0.5 * float((df * df).mean())
  vs = float(vo.mean())
  if vs <= 1e-18:
    return np.full(H, float(csb[N] / N))
  phis = np.array([math.exp(-1.0 / t) for t in (2., 6., 18., 54., 162., 486., 1458.) if t <= 2.0 * N])
  Lv = np.asarray(Ls, dtype=float)[:, None]
  om1 = 1.0 - phis
  B = np.empty((len(Ls), 2 + len(phis)))
  B[:, 0] = 1.0 / Lv[:, 0]
  pL = phis[None, :] ** Lv
  B[:, 1:-1] = (Lv * (1.0 - phis * phis)[None, :] - phis[None, :] * (1.0 - pL) * (3.0 - pL)) / (Lv * Lv * (om1 * om1)[None, :])
  B[:, -1] = (2.0 * Lv[:, 0] * Lv[:, 0] + 1.0) / (6.0 * Lv[:, 0])
  wr = 1.0 / np.maximum(vo, 0.05 * vs)
  Bn = B * wr[:, None]
  cn = np.maximum(np.linalg.norm(Bn, axis=0), 1e-12)
  a, _ = nnls(Bn / cn[None, :], vo * wr)
  a /= cn
  asum = float(a.sum())
  if asum <= 1e-18:
    return np.full(H, float(csb[N] / N))
  a /= asum
  ws, w = [], 1
  while w < N:
    ws.append(w)
    w *= 3
  ws.append(N)
  wv = np.asarray(ws, dtype=float)
  K = len(ws) - 1
  A, Bw = np.minimum(wv[:, None], wv[None, :]), np.maximum(wv[:, None], wv[None, :])
  pA = phis[None, None, :] ** A[:, :, None]
  ssq = A[:, :, None] * (1.0 + phis) / om1 - 2.0 * phis * (1.0 - pA) / (om1 * om1)
  src = phis * ((1.0 - phis[None, None, :] ** (Bw - A)[:, :, None]) / om1) * ((1.0 - pA) / om1)
  G = a[0] * (1.0 - 1.0 / Bw) + a[-1] * 0.5 * ((A * A - 1.0) / (3.0 * Bw) + 0.5 * (Bw - A))
  G += np.tensordot(1.0 - (ssq + src) / (A * Bw)[:, :, None], a[1:-1], axes=1)
  hs = np.arange(1., H + 1)
  cA = (1.0 - phis[None, :] ** wv[:, None]) / (wv[:, None] * om1[None, :])
  F = a[0] + float(a[1:-1].sum()) + a[-1] * 0.5 * (hs[None, :] + 0.5 * (wv[:, None] - 1.0)) - (cA * a[1:-1][None, :]) @ (phis[:, None] ** hs[None, :])
  Sig = -G[:K, :K] + G[:K, K:K + 1] + G[K:K + 1, :K] - G[K, K]
  Cf = -F[:K, :] + F[K:K + 1, :] + G[:K, K:K + 1] - G[K, K]
  Sig.flat[::K + 1] += 1e-6
  try:
    W = np.linalg.solve(Sig, Cf)
  except np.linalg.LinAlgError:
    return None
  mv = np.array([(csr[N] - csr[N - u]) / u if u <= pb else (csb[N] - csb[N - u]) / u for u in ws])
  return mv[K] + (mv[:K] - mv[K]) @ W

def _day_sim(zc, S1h, S1_7, pd, H):
  N = len(zc)
  nd = min(N // pd, 84)
  if nd < 14:
    return None
  D = zc[N - nd * pd:].reshape(nd, pd)
  DS = D - D.mean(1, keepdims=True)
  S1d = S1h[N - nd * pd:].reshape(nd, pd)
  S1ds = S1d - S1d.mean(1, keepdims=True)
  lags = np.array([d for d in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 28) if d < nd], dtype=np.int64)
  Ln = len(lags)
  if Ln < 4:
    return None
  rad = min(2, pd // 8) if pd >= 6 else 0
  sd0, cd0 = np.zeros((7, Ln, pd)), np.zeros((7, Ln))
  for li, lg in enumerate(lags):
    ad = np.abs(DS[lg:] - DS[:-lg])
    for dow in range(7):
      sl = ad[(dow - lg) % 7::7]
      if len(sl):
        sd0[dow, li], cd0[dow, li] = sl.sum(0), float(len(sl))
  if rad:
    sd0 = _csmooth(sd0, rad)
  eps = 1e-4 * max(float(DS.std()), 1e-8)

  def _ct(wk=-1):
    sd, cd = sd0.copy(), cd0.copy()
    if wk >= 0:
      d0, d1 = wk * 7, min(nd, wk * 7 + 7)
      for li, lg in enumerate(lags):
        a = max(d0, lg)
        if a < d1:
          ds = np.arange(a, d1)
          df = np.abs(DS[ds] - DS[ds - lg])
          if rad:
            df = _csmooth(df, rad)
          sd[ds % 7, li] = np.maximum(0.0, sd[ds % 7, li] - df)
          cd[ds % 7, li] = np.maximum(0.0, cd[ds % 7, li] - 1.0)
    ca = sd.sum(0) / np.maximum(cd.sum(0), 1.0)[:, None]
    return np.maximum((sd + 2.0 * ca[None]) / (cd[:, :, None] + 2.0), eps)

  ts = max(7, nd - 21)
  nt = nd - ts
  da = np.arange(ts, nd)
  sp = np.linspace(0, pd - 1, 48, dtype=np.int64) if pd > 48 else slice(None)
  np_ = 48 if pd > 48 else pd
  ctm = {int(w): _ct(int(w))[:, :, sp] for w in np.unique(da // 7)}
  ixd = da[None, :] - lags[:, None]
  vals = DS[np.maximum(ixd, 0)][:, :, sp]
  ws = np.empty((Ln, nt, np_))
  for i, d in enumerate(da):
    ws[:, i] = ctm[int(d // 7)][int(d % 7)] ** (-4.0)
  ws = np.where((ixd >= 0)[:, :, None], ws, 0.0)
  p7 = _wiqm(vals.reshape(Ln, nt * np_), ws.reshape(Ln, nt * np_)).reshape(nt, np_)
  p7 -= p7.mean(1, keepdims=True)
  tgt, p1 = DS[ts:, sp], S1ds[ts:, sp]
  bw, be = 0.5, 1e30
  for w in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8):
    er = float(np.abs(tgt - ((1.0 - w) * p1 + w * p7)).mean())
    if er < be:
      be, bw = er, w
  w7 = (nt * bw + 3.5) / (nt + 7.0)
  if w7 <= 0.02:
    return None
  ctf = _ct(-1)
  DSe = np.vstack([DS, np.zeros((7, pd))])
  for k in range(7):
    d = nd + k
    pk = _wiqm(DSe[d - lags], ctf[d % 7] ** (-4.0))
    DSe[d] = pk - pk.mean()
  s1m = S1_7.mean(1, keepdims=True)
  bf = (s1m + (1.0 - w7) * (S1_7 - s1m) + w7 * DSe[nd:]).ravel()
  return bf[np.arange(H) % len(bf)]

def _phase_vol(res, pv):
  N = len(res)
  nc = N // pv
  if pv < 2 or nc < 4:
    return None
  K = min(nc, 56)
  M = np.ascontiguousarray(res[N - K * pv:].reshape(K, pv).T)
  d = np.abs(M - np.median(M, axis=1, keepdims=True)).mean(1)
  if pv >= 4:
    d = 0.25 * np.roll(d, 1) + 0.5 * d + 0.25 * np.roll(d, -1)
  gd = float(d.mean())
  return np.clip((K * (d / gd) + 4.0) / (K + 4.0), 0.15, 4.0) if gd > 1e-12 else None

def _emp_dist(z, obs, ok, Slh, Slf, pe, H):
  N = len(z)
  nc = N // pe
  if pe < 2 or nc < 5:
    return None, None, 0
  K = min(nc, 28)
  M = (z - Slh if ok else np.where(obs, z - Slh, np.nan))[N - K * pe:].reshape(K, pe)

  def _qm(mat):
    A = np.vstack([np.roll(mat, 1, 1), mat, np.roll(mat, -1, 1)]) if pe >= 12 else mat
    return _nq(A, QS, ok)

  K1 = K // 2
  return _qm(M)[:, np.arange(H) % pe] + Slf[None, :], _qm(M[:K1]), K - K1

def _short_ets(yi, obs, pe, H):
  N = len(yi)
  if N < 4 or not np.isfinite(yi).all():
    return None
  spos = bool(yi.min() > 1e-9)
  s_idx = None
  if pe >= 2 and N >= 2 * pe:
    M, pad = _fold(yi, pe, np.nan)
    K = M.shape[0]
    cm = _med1(M, pad, True, float(np.median(yi)))
    tr = np.interp(np.arange(float(pad), float(K * pe)), (np.arange(0., K) + 0.5) * pe - 0.5, cm)
    raw = np.log(np.maximum(yi / np.maximum(tr, 1e-6), 1e-6)) if spos else yi - tr
    R, _ = _fold(raw, pe, np.nan)
    sr = _med0(R, 0, False, 0.0)
    sr -= sr.mean()
    if spos:
      sr = np.clip(sr, -5.0, 5.0)
    es = float((sr * sr).mean())
    ee = float((_med0((R - sr[None, :]) ** 2, 0, False, 0.0) * 2.198).mean()) / max(K, 1)
    sh = max(0.0, (es - 2.0 * ee) / max(es, 1e-18))
    s_idx = np.exp(sh * sr) if spos else sh * sr
    ix = (np.arange(N) - N) % pe
    x = yi / s_idx[ix] if spos else yi - s_idx[ix]
  else:
    x = yi.copy()
  A, B, P = np.meshgrid([0.08, 0.2, 0.4, 0.65, 0.9], [0.0, 0.05, 0.15, 0.35], [0.0, 0.7, 0.85, 0.94, 1.0], indexing='ij')
  al, be, ph = A.ravel(), B.ravel(), P.ravel()
  kp = (ph > 0.0) | (be == 0.0)
  al, be, ph = al[kp], be[kp], ph[kp]
  Mg = len(al)
  nin = min(max(3, pe if pe >= 2 else 4), N)
  ti = np.arange(0., nin)
  tm = 0.5 * (nin - 1)
  b0 = float(np.dot(ti - tm, x[:nin])) / max(float(np.dot(ti - tm, ti - tm)), 1.0)
  l0 = float(x[:nin].mean()) - b0 * tm
  Lst, Bst = np.where(ph > 0.0, l0 - ph * b0, x[0]), np.where(ph > 0.0, b0, 0.0)
  Lh, Bh = np.empty((N, Mg)), np.empty((N, Mg))
  ab = al * be
  for t in range(N):
    pr = Lst + ph * Bst
    er = x[t] - pr
    Lst, Bst = pr + al * er, ph * Bst + ab * er
    Lh[t], Bh[t] = Lst, Bst
  He = min(H, max(1, N - 3))
  hev = np.arange(1, He + 1) if He <= 16 else np.unique(np.round(np.linspace(1, He, 12)).astype(int))
  hs = np.arange(1., H + 1)[:, None]
  prw = ph[None, :]
  psum = np.where(prw >= 0.999999, hs, np.where(prw <= 1e-9, 0.0, prw * (1.0 - prw ** hs) / np.maximum(1.0 - prw, 1e-9)))
  tw = min(max(1, pe if pe >= 2 else 2), max(1, N // 3))
  ma, ca = np.zeros(Mg), 0.0
  for h in hev:
    t0 = min(tw, N - 1 - h)
    if t0 < 0 or N - h <= t0:
      continue
    ae = np.abs(x[t0 + h:N, None] - (Lh[t0:N - h] + psum[h - 1][None, :] * Bh[t0:N - h]))
    om = obs[t0 + h:N]
    if om.any():
      ma += ae[om].sum(0)
      ca += float(om.sum())
    else:
      ma += ae.sum(0)
      ca += float(len(ae))
  mae = ma / max(ca, 1.0)
  wm = np.maximum(mae / max(float(mae.min()), 1e-12), 1.0) ** (-6.0)
  wm /= wm.sum()
  xf = np.clip((Lst[None, :] + psum * Bst[None, :]) @ wm, -1e6, 1e6)
  if s_idx is not None:
    sf = s_idx[np.arange(H) % pe]
    return xf * sf if spos else xf + sf
  return xf

def predict(y, H, m, freq):
  H = int(H)
  if H <= 0:
    return np.zeros((9, 0))
  yr = np.asarray(y, dtype=np.float64).ravel()
  if len(yr) > 8192:
    yr = yr[-8192:]
  N = len(yr)
  if N == 0:
    return np.zeros((9, H))
  yf = np.where(np.isfinite(yr), yr, np.nan)
  obs = np.isfinite(yf)
  n_obs = int(obs.sum())
  if n_obs == 0:
    return np.zeros((9, H))
  yv0 = yf[obs]
  ymin, ymax = float(yv0.min()), float(yv0.max())
  if n_obs == 1 or ymin == ymax:
    return np.full((9, H), float(yv0[0]))

  sp = max(abs(ymin), abs(ymax))
  ys = yf / sp
  yv = ys[obs]
  nonneg = ymin >= 0.0
  all_obs = n_obs == N
  obs_i = np.arange(N, dtype=np.int64) if all_obs else np.flatnonzero(obs)
  periods, pd, pw, mi = _parse_periods(freq, m, N)
  p0 = periods[0] if periods else 1
  q10, med0, q95 = [float(v) for v in np.percentile(yv, [10.0, 50.0, 95.0])]
  use_asinh, t_sc, g_r = False, 1.0, 1.0
  if nonneg and n_obs >= 80 and q95 > 0.0 and q95 > 1.5 * q10 and q95 > q10:
    t_sc = med0 if med0 > 0.0 else float(np.median(yv[yv > 0.0]))
    if t_sc > 1e-150:
      use_asinh = True
  if use_asinh:
    zr = np.where(obs, np.arcsinh(np.minimum(np.maximum(ys, 0.0) / t_sc, 1e150)), np.nan)
  else:
    dy = yv - med0
    mad0 = 1.4826 * float(np.median(np.abs(dy)))
    std0 = float(dy.std())
    g_r = mad0 if mad0 > 0.0 else (std0 if std0 > 0.0 else 1.0)
    zr = np.where(obs, (ys - med0) / g_r, np.nan)
  zv = zr[obs]

  zc = _impute(_winsorize(zr, obs, periods, all_obs), p0)
  yio = ys.copy() if all_obs else _impute(ys, p0)
  if nonneg:
    yio = np.maximum(yio, 0.0)

  res = zc.copy()
  S1h, S1f, tpls = np.zeros(N), np.zeros(H), []
  ih, ifut = np.arange(N, dtype=np.int64) - N, np.arange(H, dtype=np.int64)
  mneff = 1e9
  for p in periods:
    Tp, np_, act = _seas_tpl(res, obs, p, all_obs)
    if act:
      sh, sf = Tp[ih % p], Tp[ifut % p]
      res -= sh
      S1h += sh
      S1f += sf
      tpls.append((p, Tp, np_))
      if np_ < mneff:
        mneff = np_

  Hh, Hf, has_h = _harmonics(res, H)
  Sf = S1f.copy()
  if has_h:
    res = res - Hh
    Sf += Hf

  if N >= 8:
    ld_ = max(1, min(H, N // 4))
    d1 = float(np.abs(res[ld_:] - res[:-ld_]).mean())
    d2 = float(np.abs(res[2 * ld_:] - res[:-2 * ld_]).mean())
    drift = float(np.clip((d2 / max(d1, 1e-12) - 1.08) / 0.30, 0.0, 1.0))
    lm = min(16, max(4, N // 6))
    g1 = float(np.abs(res[1:] - res[:-1]).mean())
    gm = float(np.abs(res[lm:] - res[:-lm]).mean())
    noise = float(np.clip((g1 / max(gm, 1e-12) - 0.45) / 0.47, 0.0, 1.0))
  else:
    drift, noise = 0.7, 0.0
  if N < 120:
    drift += (1.0 - drift) * float(np.clip((120.0 - N) / 100.0, 0.0, 0.7))

  pb = pd if (pd >= 2 and N >= 3 * pd) else (p0 if (p0 >= 2 and N >= 3 * p0) else max(1, min(7, N // 6)))
  rob = _rob_base(res, pb, drift)

  vp = _phase_vol(res, p0) if periods else None
  vt = vp[ih % p0] if vp is not None else np.ones(N)
  vf = vp[ifut % p0] if vp is not None else np.ones(H)
  if N >= 16:
    rd = np.abs(np.diff(res))
    av = float(np.median(rd))
    rv = float(np.median(rd[-min(N // 3, max(2 * p0, 32)):]))
    rvr = float(np.clip((0.5 * rv + 0.5 * av) / max(av, 1e-12), 0.65, 1.65)) if av > 1e-12 else 1.0
  else:
    rvr = 1.0
  h_g = np.arange(1., H + 1)
  rvf = 1.0 + (rvr - 1.0) * np.exp(-h_g / max(2.0 * p0, 48.0))

  ws, w = [], 1
  while w < N:
    ws.append(w)
    w *= 3
  ws.append(N)
  Mw = len(ws) - 1
  p1s = pd if (pd >= 2 and N >= 2 * pd) else (p0 if (p0 >= 2 and N >= 2 * p0) else 0)
  p2s = pw if (pw >= 2 and pw != p1s and N >= 2 * pw) else (periods[1] if (len(periods) >= 2 and periods[1] != p1s and N >= 2 * periods[1]) else 0)
  shps = [p for p in (p1s, p2s) if p >= 2]
  Pf = Mw + len(shps)
  csr, csb = _cs(res), _cs(rob)

  def _bX(ta, ha):
    ns = len(ta)
    mus = np.empty((Mw + 1, ns))
    hi = ta + 1
    for k, wv in enumerate(ws):
      cs = csr if wv <= pb else csb
      lo = np.maximum(0, hi - wv)
      mus[k] = (cs[hi] - cs[lo]) / (hi - lo)
    X = np.empty((ns, Pf))
    for k in range(Mw):
      X[:, k] = mus[k] - mus[k + 1]
    for si, ps in enumerate(shps):
      ix = ta + ha - ((ha - 1) // ps + 1) * ps
      pa = p1s if p1s >= 2 else ps
      hm = np.minimum(hi, np.maximum(ix, 0) + 1 + pa // 2)
      lm_ = np.maximum(0, hm - pa)
      ad = (csr[hm] - csr[lm_]) / np.maximum(hm - lm_, 1)
      X[:, Mw + si] = np.where(ix >= 0, res[np.maximum(ix, 0)] - ad, 0.0)
    return X, mus[Mw]

  def _pb(hv):
    b0 = np.zeros(Pf)
    for k in range(Mw):
      wk = float(ws[k])
      b = ((1.0 - drift) * math.exp(-hv / (2.5 * wk)) + drift) * (1.0 - 0.85 * noise * math.exp(-(wk - 1.0) / 4.0))
      b0[k] = b / (1.0 + (1.0 - drift) * (wk / max(0.25 * N, 1.0)))
    return b0

  nb = min(6, max(1, int(round(math.log(max(H, 2)) / math.log(2.6)))))
  ed = np.unique(np.round(np.geomspace(1, H + 1, nb + 1)).astype(int))
  ed[0], ed[-1] = 1, H + 1
  nb = len(ed) - 1
  hr, betas = np.empty(nb), np.empty((nb, Pf))
  dqs, bti = [None] * nb, [None] * nb
  mh = max(3, min(p0 if p0 >= 2 else 4, N // 4))
  inf_s = min(1.5, math.sqrt(mneff / max(mneff - 1.2, 0.6))) if tpls else 1.0

  for b in range(nb):
    h0, h1 = int(ed[b]), int(ed[b + 1])
    hrep = math.sqrt(h0 * max(h1 - 1, h0))
    hr[b] = hrep
    b0 = _pb(hrep)
    hsb = np.unique(np.round(np.linspace(h0, h1 - 1, min(h1 - h0, 5))).astype(int))
    tl, hl_ = [], []
    ph_ = max(55, 260 // max(len(hsb), 1))
    for hv in hsb:
      if hv >= N - mh:
        continue
      taus = obs_i[int(np.searchsorted(obs_i, hv + mh)):]
      if not len(taus):
        continue
      if len(taus) > ph_:
        st = taus[-min(len(taus), max(ph_ * 2, int(8 * h1))):]
        taus = st[np.unique(np.round(np.linspace(0, len(st) - 1, ph_)).astype(int))]
      tl.append(taus - hv)
      hl_.append(np.full(len(taus), hv, dtype=np.int64))
    if not tl:
      betas[b] = b0
      continue
    ta, ha = np.concatenate(tl), np.concatenate(hl_)
    taua, ns = ta + ha, len(ta)
    if ns < 10:
      betas[b] = b0
      continue
    Xb, baseb = _bX(ta, ha)
    yb = res[taua] - baseb
    spn = float(max(int(ta.max()) - int(ta.min()), 1))
    nind = max(1.0, spn / max(hrep, 1.0))
    wrec = np.exp(-(float(N - 1) - taua) / max(200.0, 0.5 * spn))
    vy = max(float(yb.var()), 1e-12)
    s2x = (Xb * Xb).mean(0) + 0.05 * vy
    sw = float(wrec.sum())
    ld = np.empty(Pf)
    ld[:Mw] = (sw / nind) * 6.0 * s2x[:Mw]
    if Pf > Mw:
      ld[Mw:] = (sw / max(1.0, spn / max(hrep, float(p1s if p1s >= 2 else 1)))) * 8.0 * s2x[Mw:]
    ld += 1e-4 * sw * vy
    beta, wc, dfb = b0.copy(), wrec, 0.0
    for it in range(2):
      Xw = Xb * wc[:, None]
      G = Xw.T @ Xb
      Gr = G + np.diag(ld)
      try:
        beta = b0 + np.linalg.solve(Gr, Xw.T @ (yb - Xb @ b0))
      except np.linalg.LinAlgError:
        beta = b0.copy()
        break
      beta[:Mw] = np.clip(beta[:Mw], -0.25, 1.25)
      if Pf > Mw:
        beta[Mw:] = np.clip(beta[Mw:], -0.2, 0.85)
      err = yb - Xb @ beta
      if it == 0:
        se = 1.4826 * float(np.median(np.abs(err))) + 1e-9
        wc = wrec * np.minimum(1.0, 1.35 * se / np.maximum(np.abs(err), 1e-12))
      else:
        try:
          dfb = float(np.trace(np.linalg.solve(Gr, G)))
        except np.linalg.LinAlgError:
          dfb = 1.0
    betas[b] = beta
    err = yb - Xb @ beta
    qr = _wq(err / vt[taua], wrec, QS)
    dq = qr - qr[4]
    infr = math.sqrt(max(nind, 2.0) / max(nind - 0.5 * dfb, 0.5 * max(nind, 2.0)))
    dq *= min(1.8, inf_s * min(1.4, infr) * min(1.5, math.sqrt((ns + 3.0) / ns)))
    dqs[b], bti[b] = dq, (taua, err, dq)

  lhg, lhr = np.log(h_g), np.log(hr)
  bh = np.column_stack([np.interp(lhg, lhr, betas[:, j]) for j in range(Pf)])
  Xf, basef = _bX(np.full(H, N - 1, dtype=np.int64), np.arange(1, H + 1, dtype=np.int64))
  rhat = basef + (Xf * bh).sum(1)

  pop = [b for b in range(nb) if dqs[b] is not None]
  dqh = np.empty((9, H))
  if pop:
    lhp = lhr[pop]
    dqp = np.stack([dqs[b] for b in pop], axis=1)
    hlast = float(hr[pop[-1]])
    for qi in range(9):
      dqh[qi] = np.interp(lhg, lhp, dqp[qi])
    if hlast < H:
      far = h_g > hlast
      dqh[:, far] = dqp[:, -1:] * ((h_g[far] / hlast) ** (0.08 + 0.42 * drift))[None, :]
  else:
    sfb = 1.4826 * float(np.median(np.abs(np.diff(res)))) if N >= 2 else float(zv.std())
    sfb = sfb if sfb > 1e-12 else max(float(zv.std()), 1e-3)
    dqh = ZQ[:, None] * (sfb * (h_g ** (0.25 + 0.25 * drift)))[None, :]
  dqf = dqh * (vf * rvf)[None, :]

  if N >= 200:
    lth = _allan(N, pb, H, csr, csb)
    if lth is not None:
      wth = min(1.0, (N - 200.0) / 200.0) * (h_g / (h_g + 0.25 * N))
      pc = pd if pd >= 2 else (p0 if p0 >= 2 else 1)
      if pc >= 2 and H >= 2:
        wm = min(pc, H)
        lp = wm // 2
        cp = _cs(np.pad(rhat, (lp, wm - 1 - lp), mode='edge'))
        rbar = (cp[wm:] - cp[:-wm]) / wm
      else:
        rbar = rhat
      rhat = rhat + wth * (lth - rbar)

  if pd >= 2 and pw == 7 * pd and N >= 14 * pd:
    S1_7, S_ex_f, S1h_dw = np.zeros(7 * pd), np.zeros(H), np.zeros(N)
    ix7 = np.arange(7 * pd, dtype=np.int64)
    for pt, Tp, _ in tpls:
      if (7 * pd) % pt == 0:
        S1_7 += Tp[ix7 % pt]
        S1h_dw += Tp[ih % pt]
      else:
        S_ex_f += Tp[ifut % pt]
    s7 = _day_sim(zc, S1h_dw, S1_7.reshape(7, pd), pd, H)
    if s7 is not None:
      Sf = s7 + S_ex_f + (Hf if has_h else 0.0)

  Qm = np.sort((rhat + Sf)[None, :] + dqf, axis=0)
  Qz = Qm
  if periods and N // p0 >= 5:
    Slh, Slf = np.zeros(N), np.zeros(H)
    for pt, Tp, _ in tpls:
      if pt > p0:
        Slh += Tp[ih % pt]
        Slf += Tp[ifut % pt]
    Qef, Qeh, K2 = _emp_dist(zr, obs, all_obs, Slh, Slf, p0, H)
    if Qef is not None:
      ts = N - K2 * p0
      web = np.zeros(nb)
      to = obs_i[int(np.searchsorted(obs_i, ts)):]
      let = _pinball(zr[to], Qeh[:, (to - N) % p0] + Slh[to][None, :]) if len(to) else 1e30
      for b in range(nb):
        if bti[b] is None:
          web[b] = web[b - 1] if b > 0 else 0.0
          continue
        tb, eb, dqb = bti[b]
        m2 = tb >= ts
        if int(m2.sum()) >= 10:
          tm = tb[m2]
          lm_ = _pinball(eb[m2] + (zr[tm] - zc[tm]), dqb[:, None] * vt[tm][None, :])
          le = _pinball(zr[tm], Qeh[:, (tm - N) % p0] + Slh[tm][None, :])
        else:
          lm_, le = _pinball(eb + (zr[tb] - zc[tb]), dqb[:, None] * vt[tb][None, :]), let
        web[b] = float(np.clip(0.40 + 1.60 * (1.0 - le / max(lm_, 1e-12)), 0.0, 0.80))
      weh = np.interp(lhg, lhr, web)
      Qz = (1.0 - weh[None, :]) * Qm + weh[None, :] * Qef

  if use_asinh:
    Qz = np.clip(Qz, max(-30.0, float(zv.min()) - 3.0), min(30.0, float(zv.max()) + 3.0))
    Qo = t_sc * np.sinh(Qz)
  else:
    Qo = Qz * g_r + med0

  if 4 <= N < 250:
    w11 = 0.40 if N <= 150 else 0.40 * (250.0 - N) / 100.0
    pe = mi if (mi >= 2 and N >= 2 * mi) else (p0 if (p0 >= 2 and N >= 2 * p0) else 1)
    ye = _short_ets(yio, obs, pe, H)
    if ye is not None and np.isfinite(ye).all():
      Qo = Qo + w11 * (ye[None, :] - Qo[4:5, :])

  if nonneg:
    Qo = np.maximum(Qo, 0.0)
  if sp > 1e150:
    lim = 1e300 / sp
    Qo = np.clip(Qo, -lim, lim)
  Qo = Qo * sp
  if not np.isfinite(Qo).all():
    Qo = np.where(np.isfinite(Qo), Qo, med0 * sp)
  return np.sort(Qo, axis=0).astype(np.float64, copy=False)
