import math
import numpy as np
from scipy.optimize import nnls

_Q = np.linspace(0.1, 0.9, 9)
_Z = np.array([-1.28155, -0.84162, -0.5244, -0.25335, 0., 0.25335, 0.5244, 0.84162, 1.28155])
_SEC = {"S": 1., "SEC": 1., "SECS": 1., "T": 60., "MIN": 60., "MINS": 60., "H": 3600., "HR": 3600., "HRS": 3600.}
_YR = {"W": 52., "WK": 52., "WEEKS": 52., "M": 12., "ME": 12., "MS": 12., "MO": 12., "MONTH": 12., "Q": 4., "QE": 4., "QS": 4., "QTR": 4.}

def _cs(a):
  o = np.empty(len(a) + 1)
  o[0] = 0.
  np.cumsum(a, out=o[1:])
  return o

def _rsig(x, m=0.):
  d = x - m if m != 0. else x
  return max(1.4826 * np.median(np.abs(d)), 0.25 * np.std(d), 1e-9)

def _solve(A, b):
  try:
    return np.linalg.solve(A, b)
  except np.linalg.LinAlgError:
    return None

def _csmooth(a, w):
  p = a.shape[-1]
  r = min(w, p) // 2
  if w <= 1 or p <= 2 or r <= 0:
    return a.copy()
  ww = 2 * r + 1
  pad = np.concatenate((a[..., -r:], a, a[..., :r]), axis=-1)
  c = np.empty(pad.shape[:-1] + (pad.shape[-1] + 1,))
  c[..., 0] = 0.
  np.cumsum(pad, axis=-1, out=c[..., 1:])
  return (c[..., ww:] - c[..., :-ww]) / ww

def _rq(mat, qs, fill=0., fin=False):
  s = np.sort(mat, axis=1)
  if fin:
    m1 = mat.shape[1] - 1
    pos = m1 * qs
    lo = pos.astype(int)
    hi = np.minimum(lo + 1, m1)
    fr = pos - lo
    return s[:, lo] * (1. - fr) + s[:, hi] * fr
  cnt = np.isfinite(s).sum(axis=1)
  ri = np.arange(mat.shape[0])[:, None]
  m1 = np.maximum(cnt - 1, 0)[:, None]
  pos = m1 * qs[None, :]
  lo = pos.astype(int)
  hi = np.minimum(lo + 1, m1)
  fr = pos - lo
  v = s[ri, lo] * (1. - fr) + s[ri, hi] * fr
  return np.where(cnt[:, None] > 0, v, fill)

def _wq(vals, w, qs):
  o = np.argsort(vals)
  v, ws = vals[o], w[o]
  cw = np.cumsum(ws)
  return np.percentile(v, qs * 100.) if cw[-1] <= 0. else np.interp(qs, (cw - 0.5 * ws) / cw[-1], v)

def _crps(yt, qp):
  e = yt[None, :] - qp
  return np.mean(np.where(e >= 0., _Q[:, None] * e, (_Q[:, None] - 1.) * e))

def _periods(m, freq, n):
  mv = int(m) if (m is not None and np.isfinite(m) and m >= 2) else 1
  s = ("" if freq is None else str(freq)).strip().upper()
  i = 0
  while i < len(s) and (s[i].isdigit() or s[i] == "."):
    i += 1
  try:
    mu = float(s[:i]) if i > 0 else 1.
  except ValueError:
    mu = 1.
  if not np.isfinite(mu) or mu <= 0.:
    mu = 1.
  u = s[i:].split("-")[0]
  cs, pd, pw = [], 0, 0
  if u in _SEC:
    sec = mu * _SEC[u]
    if 86400. / sec >= 1.5:
      pd = int(round(86400. / sec))
      pw = 7 * pd
      cs += [pd, pw]
    if sec <= 60. and 3600. / sec >= 1.5:
      cs.append(int(round(3600. / sec)))
  elif u in ("D", "DAY", "DAYS", "B", "BD"):
    wd, yr = (5., 260.) if u[0] == "B" else (7., 365.)
    if wd / mu >= 1.5:
      pw = int(round(wd / mu))
      cs.append(pw)
    if yr / mu >= 1.5:
      cs.append(int(round(yr / mu)))
  elif u in _YR and _YR[u] / mu >= 1.5:
    cs.append(int(round(_YR[u] / mu)))
  if mv >= 2:
    cs.append(mv)
    if pd == 0 and pw == 0:
      if mv >= 28 and mv % 7 == 0:
        pd, pw = mv // 7, mv
        cs.append(pd)
      elif mv in (24, 48, 96, 144, 288):
        pd, pw = mv, 7 * mv
        cs.append(pw)
  mx = min(n // 2, 2500)
  ps = sorted(set(p for p in cs if 2 <= p <= mx))
  return ps, (pd if pd in ps else 0), (pw if pw in ps else 0)

def _impute(z, obs, pi):
  if obs.all():
    return z.copy()
  n = len(z)
  idx = np.flatnonzero(obs)
  ar = np.arange(n, dtype=float)
  zl = np.interp(ar, idx.astype(float), z[idx])
  if pi < 2:
    return zl
  cs = _cs(zl)
  ia = np.arange(n)
  lo = np.maximum(0, ia - pi // 2)
  hi = np.minimum(n, lo + pi)
  det = np.where(obs, z - (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1), np.nan)
  kf = (n + pi - 1) // pi
  mat = np.concatenate((np.full(kf * pi - n, np.nan), det)).reshape(kf, pi)
  ph = _rq(np.ascontiguousarray(mat.T), np.array([0.5]), 0.)[:, 0]
  ph -= ph.mean()
  phh = ph[(ia - n) % pi]
  lv2 = np.interp(ar, idx.astype(float), z[idx] - phh[idx])
  return np.where(obs, z, lv2 + phh)

def _clamp_anom(z, pa):
  n = len(z)
  if pa >= 2 and n >= 4 * pa:
    k = n // pa
    off = n - k * pa
    mat = z[off:].reshape(k, pa)
    cm = np.median(mat, axis=1, keepdims=True)
    r = mat - cm
    pm = np.median(r, axis=0)
    em = r - pm
    mj = np.median(np.abs(em), axis=0)
    sj = 1.4826 * _csmooth(mj, max(3, min(pa // 8, 9)) if pa >= 6 else 1)
    gs = max(1.4826 * np.median(mj), 0.25 * np.std(em), 1e-9)
    bd = 4. * np.maximum(sj, 0.25 * gs)
    a1 = (np.abs(em) > bd).ravel()
    if a1.mean() > 0.10:
      return z.copy()
    if a1[-1]:
      j, gap = len(a1) - 1, 0
      while j >= 0:
        if a1[j]:
          a1[j], gap = False, 0
        else:
          gap += 1
          if gap > 1:
            break
        j -= 1
    tw = min(pa, 12)
    if a1[-tw:].mean() > 0.5:
      a1[-tw:] = False
    ec = np.where(a1.reshape(k, pa), np.clip(em, -bd, bd), em)
    out = z.copy()
    out[off:] = (cm + pm + ec).ravel()
    if off > 0:
      ip = (np.arange(off) - n) % pa
      out[:off] = cm[0, 0] + pm[ip] + np.clip(z[:off] - cm[0, 0] - pm[ip], -bd[ip], bd[ip])
    return out
  if n >= 16:
    med = np.median(z)
    if np.median(np.abs(z - med)) > 1e-12:
      bd = 6. * _rsig(z, med)
      an = np.abs(z - med) > bd
      if 0. < an.mean() <= 0.05:
        j = n - 1
        while j >= 0 and an[j]:
          an[j] = False
          j -= 1
        return np.where(an, np.clip(z, med - bd, med + bd), z)
  return z.copy()

def _templates(zc, ps, H):
  n = len(zc)
  res = zc.copy()
  sh, sf = np.zeros(n), np.zeros(H)
  info = {}
  ih, iff = np.arange(n) - n, np.arange(H)
  for p in ps:
    k = min(n // p, 40)
    if k < 2:
      continue
    mat = res[n - k * p:].reshape(k, p)
    cm = mat.mean(axis=1)
    sl = np.gradient(cm)
    u = (np.arange(p, dtype=float) - 0.5 * (p - 1)) / p
    md = mat - cm[:, None] - sl[:, None] * u
    if k >= 4:
      pm = np.median(md, axis=0)
      st = 1.4826 * np.median(np.abs(md - pm), axis=0)
      st = np.maximum(st, 0.25 * max(np.median(st), 0.25 * np.std(md), 1e-12))
      md = np.clip(md, pm - 2.5 * st, pm + 2.5 * st)
    w = 0.93 ** np.arange(k - 1, -1, -1, dtype=float)
    w /= w.sum()
    s2 = float(np.dot(w, w))
    fac = s2 / max(1. - s2, 1e-9)

    def _sh(m):
      mu = w @ m
      mu -= mu.mean()
      e = np.mean(mu * mu)
      r = np.mean(w @ ((m - mu) ** 2)) * fac
      return mu, e, (max(0., (e - 2. * r) / e) if e > 1e-24 else 0.)

    if p >= 6:
      ws = max(3, (p // 8) | 1)
      ms = _csmooth(_csmooth(md, ws), ws)
      us, es, ss = _sh(ms)
      ud, ed, sd = _sh(md - ms)
      sr = (es * ss + ed * sd) / max(es + ed, 1e-24)
      tpl = ss * us + sd * ud
    else:
      mu, _, sr = _sh(md)
      tpl = sr * mu
    if sr > 1e-6:
      tpl -= tpl.mean()
      th, tf = tpl[ih % p], tpl[iff % p]
      res -= th
      sh += th
      sf += tf
      info[p] = (tpl, float(sr), 1. / s2)
  return sh, sf, res, info

def _harmonics(res, H):
  n = len(res)
  z0 = (np.zeros(n), np.zeros(H), res)
  if n < 48:
    return z0

  def _rm(v):
    lv = len(v)
    tc = np.arange(lv, dtype=float) - 0.5 * (lv - 1)
    d = v - (v.mean() + (np.dot(tc, v) / max(np.dot(tc, tc), 1e-12)) * tc)
    if lv >= 45:
      r = max(15, min(lv // 2, 160)) // 2
      ww = 2 * r + 1
      cs = _cs(np.pad(d, (r, r), mode="reflect"))
      d = d - (cs[ww:] - cs[:-ww]) / ww
    return d

  def _fit(t, om, y):
    wt = np.outer(t, om)
    c, s = np.cos(wt), np.sin(wt)
    phi = np.hstack((c, s))
    g = phi.T @ phi
    g[np.diag_indices(phi.shape[1])] += 1e-8 * len(t)
    cf = _solve(g, phi.T @ y)
    if cf is None:
      cf = np.zeros(phi.shape[1])
    k = len(om)
    a, b = cf[:k], cf[k:]
    return a, b, c @ a + s @ b, c, s

  def _ref(t, om, y, wlo, whi, nit=1):
    a, b, pr, c, s = _fit(t, om, y)
    err = y - pr
    rss = np.dot(err, err)
    k, st, mdw = len(om), max(0.5 * len(t), 1.), math.pi / max(len(t), 1)
    ts = t[:, None] / st
    for _ in range(nit):
      J = np.hstack((c, s, ts * (c * b - s * a)))
      hm = J.T @ J
      hm[np.diag_indices(3 * k)] += 1e-4 * np.maximum(np.diag(hm), 1e-8)
      sp = _solve(hm, J.T @ err)
      if sp is None:
        break
      dom = np.clip(sp[2 * k:] / st, -mdw, mdw)
      if np.max(np.abs(dom)) < 1e-5 / st:
        break
      om2 = np.clip(om + dom, wlo, whi)
      a2, b2, p2, c2, s2 = _fit(t, om2, y)
      e2 = y - p2
      r2 = np.dot(e2, e2)
      if r2 < rss:
        om, a, b, pr, c, s, err, rss = om2, a2, b2, p2, c2, s2, e2, r2
      else:
        break
    return om, a, b, pr, rss

  L = min(n, 1024)
  x = res[-L:]
  lt = (2 * L) // 3
  dt, dv = _rm(x[:lt]), _rm(x[lt:])
  vt, vv = np.var(dt), np.var(dv)
  if vt <= 1e-20 or vv <= 1e-20:
    return z0
  nf = 1 << (max(256, 2 * lt) - 1).bit_length()
  wlo, whi = 5. * math.pi / lt, math.pi * 0.96
  blo = max(1, int(math.ceil(wlo * nf / (2. * math.pi))))
  bhi = min(nf // 2 - 1, int(math.floor(whi * nf / (2. * math.pi))))
  if bhi <= blo:
    return z0
  f0 = np.fft.rfft(dt, n=nf)
  p0 = f0.real * f0.real + f0.imag * f0.imag
  if 2. * p0[blo:bhi + 1].max() / (lt * lt * vt) < 0.06:
    return z0
  tt = np.arange(lt, dtype=float) - 0.5 * lt
  tv = np.arange(lt, L, dtype=float) - 0.5 * lt
  om, rt = np.empty(0), dt
  br2, bom, ni = 0., None, 0
  for si in range(8):
    if si == 0:
      pw = p0
    else:
      fr_ = np.fft.rfft(rt, n=nf)
      pw = fr_.real * fr_.real + fr_.imag * fr_.imag
    ix = blo + int(np.argmax(pw[blo:bhi + 1]))
    pl, pc, pr_ = pw[ix - 1], pw[ix], pw[ix + 1]
    den = pl - 2. * pc + pr_
    dl = max(-0.5, min(0.5, 0.5 * (pl - pr_) / den)) if abs(den) > 1e-30 else 0.
    wn = min(whi, max(wlo, 2. * math.pi * (ix + dl) / nf))
    if len(om) and np.min(np.abs(om - wn)) < 0.25 * math.pi / lt:
      break
    omc, a, b, pt, rss = _ref(tt, np.append(om, wn), dt, wlo, whi, 1)
    r2v = 1. - np.mean((dv - np.cos(np.outer(tv, omc) - np.arctan2(b, a)) @ np.hypot(a, b)) ** 2) / vv
    r2t = 1. - rss / (lt * vt)
    om, rt = omc, dt - pt
    if r2v > br2 + 0.005:
      br2, bom, ni = r2v, om.copy(), 0
    else:
      ni += 1
      if ni >= 2:
        break
    if (si == 0 and r2v < 0.03 and r2t < 0.12) or (si == 1 and br2 < 0.05 and r2t < 0.18):
      break
  if bom is None or br2 < 0.15:
    return z0
  da = _rm(x)
  ta = np.arange(L, dtype=float) - 0.5 * L
  omf, af, bf, pa, _ = _ref(ta, bom, da, wlo, whi, 2)
  if np.var(pa) > 1.25 * max(np.var(da), 1e-20):
    return z0
  amp, ph = np.hypot(af, bf), np.arctan2(bf, af)
  th = np.arange(n, dtype=float) - (n - 0.5 * L)
  tf = np.arange(n, n + H, dtype=float) - (n - 0.5 * L)
  hh = np.cos(np.outer(th, omf) - ph) @ amp
  hf = np.cos(np.outer(tf, omf) - ph) @ amp
  return hh, hf, res - hh

def _long_res(res, pcut, drift):
  n = len(res)
  b = pcut if pcut >= 2 else max(1, min(24, n // 8))
  if n < 3 * b:
    b = max(1, n // 6)
  if n < 12 or b < 1:
    return res.copy()
  k = n // b
  off = n - k * b
  bm = np.median(res[off:].reshape(k, b), axis=1)
  if off > 0:
    b0 = np.median(res[:off])
    sb = np.concatenate((np.full(off, b0), np.repeat(bm, b)))
    am = np.concatenate(([b0], bm))
  else:
    sb, am = np.repeat(bm, b), bm
  bmed = np.median(am)
  bs = 1.4826 * np.median(np.abs(am - bmed))
  if bs <= 1e-12:
    bs = 0.5 * np.std(am)
  kb, kp = 1.5 + 3.5 * drift, 1. + 2. * drift
  sc = np.clip(sb, bmed - kb * bs, bmed + kb * bs) if bs > 1e-12 else sb
  pd = res - sb
  ps = 1.4826 * np.median(np.abs(pd))
  if ps <= 1e-12:
    ps = 0.5 * np.std(pd)
  pc = np.clip(pd, -kp * ps, kp * ps) if ps > 1e-12 else pd
  return sc + pc

def _vario_level(res, ws, mt, mb, H):
  n = len(res)
  cs = _cs(res)
  bs, b = [], 1
  while b <= n // 5:
    bs.append(b)
    b *= 2
  if len(bs) < 3:
    return None
  ve = np.empty(len(bs))
  for i, bv in enumerate(bs):
    ml = n - 2 * bv + 1
    ix = np.arange(0, ml, max(1, (ml + 255) // 256))
    d2 = (((cs[ix + 2 * bv] - cs[ix + bv]) - (cs[ix + bv] - cs[ix])) / bv) ** 2
    k98 = int(0.98 * (len(d2) - 1))
    ve[i] = np.mean(np.minimum(d2, np.partition(d2, k98)[k98]))
  vmax = ve.max()
  if vmax <= 1e-24:
    return np.full(H, mb)
  taus = [t for t in (1., 3., 10., 30., 100., 300., 1000.) if t <= n]
  bf = np.array(bs, float)
  A = np.empty((len(bs), len(taus) + 2))
  A[:, 0] = 2. / bf
  for j, tau in enumerate(taus):
    a, om = math.exp(-1. / tau), -math.expm1(-1. / tau)
    omb = -np.expm1(-bf / tau)
    A[:, 1 + j] = np.maximum(0., 2. / bf + (4. * a / (bf * bf * om * om)) * (bf * om - omb - 0.5 * omb * omb))
  A[:, -1] = (2. * bf * bf + 1.) / (3. * bf)
  wt = 1. / np.maximum(ve, 1e-6 * vmax)
  try:
    cf, _ = nnls(A * wt[:, None], ve * wt)
  except Exception:
    return None
  if cf.sum() <= 1e-24:
    return np.full(H, mb)
  we = np.array(ws + [n], float)
  J, M = len(ws), len(ws) + 1
  wa, wb = np.minimum(we[:, None], we[None, :]), np.maximum(we[:, None], we[None, :])
  C = cf[0] / wb
  R = np.zeros((M, H))
  hs = np.arange(1., H + 1.)
  if cf[-1] > 0.:
    grw = (n - wb) + ((wb - wa) / wb) * 0.5 * (wb - wa - 1.) + (wa / wb) * ((wb - wa) + (wa - 1.) * (2. * wa - 1.) / (6. * wa))
    C = C + cf[-1] * grw
    R = R + cf[-1] * (n - 0.5 * (we[:, None] + 1.))
  for ti, tau in enumerate(taus):
    ct = cf[1 + ti]
    if ct <= 1e-20:
      continue
    a, om = math.exp(-1. / tau), -math.expm1(-1. / tau)
    om2 = om * om
    omw = -np.expm1(-we / tau)
    R = R + ct * np.outer(omw / (we * om), np.exp(-hs / tau))
    oma = np.where(we[:, None] <= we[None, :], omw[:, None], omw[None, :])
    omd = -np.expm1(-(wb - wa) / tau)
    C = C + ct * (wa + 2. * a * (wa * om - oma) / om2 + a * oma * omd / om2) / (wa * wb)
  sig = C[:J, :J] - C[:J, J:J + 1] - C[J:J + 1, :J] + C[J, J]
  rhs = R[:J, :] - C[:J, J:J + 1] - R[J:J + 1, :] + C[J, J]
  sig[np.diag_indices(J)] += 1e-7 * max(np.trace(sig) / J, 1e-12)
  sol = _solve(sig, rhs)
  if sol is None:
    return None
  lvl = mb + (mt - mb) @ sol
  return lvl if np.all(np.isfinite(lvl)) else None

def _similar_days(zc, pd, dw, H):
  n = len(zc)
  D = min(n // pd, 42)
  sd = zc[n - D * pd:].reshape(D, pd)
  sd = sd - sd.mean(axis=1, keepdims=True)
  lags = np.array([d for d in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 28) if d < D])
  nl = len(lags)
  if nl < 4:
    return np.zeros(H)
  W = (D + 6) // 7
  wsm = max(3, min(pd // 8, 7))
  nv = min(D - 14, 14)
  st = max(1, pd // 24)
  tv = np.arange(D - nv, D) if nv >= 4 else np.empty(0, int)
  ps = (pd + st - 1) // st
  sa, ca = np.zeros((nl, pd)), np.zeros(nl)
  sg, cg = np.zeros((7, nl, pd)), np.zeros((7, nl))
  sw, cw = np.zeros((W, nl, pd)), np.zeros((W, nl))
  sdfv = np.zeros((len(tv), nl, ps))
  e7, eW = np.eye(7), np.eye(W)
  for li, d in enumerate(lags):
    df = _csmooth(np.abs(sd[d:] - sd[:-d]), wsm)
    ix = np.arange(d, D)
    sa[li], ca[li] = df.sum(axis=0), float(len(ix))
    g1, w1 = e7[ix % 7], eW[ix // 7]
    sg[:, li], cg[:, li] = g1.T @ df, g1.sum(axis=0)
    sw[:, li], cw[:, li] = w1.T @ df, w1.sum(axis=0)
    if len(tv):
      m = tv >= d
      if m.any():
        sdfv[m, li] = df[tv[m] - d, ::st]

  def _bat(ta, mobs, vm=False):
    cd = ta[:, None] - lags[None, :]
    g = ta % 7
    if vm:
      ewk = ta // 7
      s_a = sa[None, :, ::st] - sw[ewk][:, :, ::st]
      c_a = ca[None] - cw[ewk]
      hs = (ta[:, None] >= lags[None, :]) & (ta[:, None] < D)
      s_d, c_d = sg[g][:, :, ::st] - sdfv, cg[g] - hs.astype(float)
      vs = sd[np.clip(cd, 0, D - 1)][:, :, ::st]
    else:
      s_a, c_a = np.broadcast_to(sa[None], (len(ta), nl, pd)), np.broadcast_to(ca[None], (len(ta), nl))
      s_d, c_d = sg[g], cg[g]
      vs = sd[np.clip(cd, 0, D - 1)]
    val = (cd >= 0) & (cd <= mobs[:, None]) & (c_a > 0.)
    ma = s_a / np.maximum(c_a[:, :, None], 1.)
    md = np.where(c_d[:, :, None] > 0., s_d / np.maximum(c_d[:, :, None], 1.), ma)
    shw = (c_d / (c_d + 2.))[:, :, None]
    cost = shw * md + (1. - shw) * ma
    mc = np.sum(cost * val[:, :, None], axis=(1, 2), keepdims=True) / np.maximum(val.sum(axis=1)[:, None, None] * cost.shape[2], 1.)
    iv = 1. / np.maximum(cost, 0.1 * mc + 1e-9)
    iv *= iv
    wt = np.where(val[:, :, None], iv * iv, 0.)
    wss = wt.sum(axis=1, keepdims=True)
    ok = wss[:, 0, 0] > 1e-30
    wt /= np.maximum(wss, 1e-30)
    vt = np.ascontiguousarray(vs.transpose(0, 2, 1))
    wt2 = np.ascontiguousarray(wt.transpose(0, 2, 1))
    oi = np.argsort(vt, axis=-1)
    v2, w2 = np.take_along_axis(vt, oi, axis=-1), np.take_along_axis(wt2, oi, axis=-1)
    cu = np.cumsum(w2, axis=-1)
    wm = np.maximum(0., np.minimum(cu, 0.75) - np.maximum(cu - w2, 0.25))
    out = np.sum(wm * v2, axis=-1) / np.maximum(wm.sum(axis=-1), 1e-12)
    return out - out.mean(axis=1, keepdims=True), ok

  alpha = 0.5
  if len(tv) >= 4:
    vp7, okv = _bat(tv, tv - 1, True)
    if int(okv.sum()) >= 4:
      ts = tv[okv]
      vt, vp1, vp7 = sd[ts, ::st], dw[(ts - D) % 7][:, ::st], vp7[okv]
      if st > 1:
        vt = vt - vt.mean(axis=1, keepdims=True)
        vp1 = vp1 - vp1.mean(axis=1, keepdims=True)
      ba = min((0., 0.25, 0.5, 0.75, 1.), key=lambda a: np.mean(np.abs(vt - ((1. - a) * vp1 + a * vp7))))
      wsh = len(vt) / (len(vt) + 7.)
      alpha = wsh * ba + (1. - wsh) * 0.5
  if alpha <= 1e-6:
    return np.zeros(H)
  wks, okf = _bat(np.arange(D, D + 7), np.full(7, D - 1))
  for f in range(7):
    if not okf[f]:
      wks[f] = dw[f]
  return alpha * (wks - dw).ravel()[np.arange(H) % (7 * pd)]

def _ets_short(yi, obs, m, ps, H, nn):
  n = len(yi)
  p11 = m if (m >= 2 and n >= 2 * m) else (ps[0] if (ps and n >= 2 * ps[0]) else 1)
  sh = sf = None
  mm = False
  if p11 >= 2:
    r = p11 // 2
    cs = _cs(np.pad(yi, (r, r), mode="edge"))
    cma = (cs[p11:] - cs[:-p11]) / p11 if p11 & 1 else 0.5 * (cs[p11:p11 + n] - cs[:n] + cs[p11 + 1:p11 + 1 + n] - cs[1:1 + n]) / p11
    kf = (n + p11 - 1) // p11
    mm = bool(yi.min() > 0. and cma.min() > 1e-12)
    raw = (yi / np.maximum(cma, 1e-12)) if mm else (yi - cma)
    mat = np.concatenate((np.full(kf * p11 - n, np.nan), raw)).reshape(kf, p11)
    mT = np.ascontiguousarray(mat.T)
    fin = np.isfinite(mT)
    cnt = np.maximum(fin.sum(axis=1), 1)
    sr = _rq(mT, np.array([0.5]), 1. if mm else 0.)[:, 0]
    mu = np.where(fin, mT, 0.).sum(axis=1) / cnt
    vr = np.where(fin, (mT - mu[:, None]) ** 2, 0.).sum(axis=1) / cnt
    if mm:
      sr = np.where(sr > 0., sr, 1.)
      sr /= max(sr.mean(), 1e-12)
      d0 = sr - 1.
    else:
      sr -= sr.mean()
      d0 = sr
    en = np.mean(d0 * d0)
    shr = max(0., (en - 1.5 * np.mean(vr) / kf) / en) if en > 1e-24 else 0.
    st = np.clip(1. + shr * d0, 0.1, 10.) if mm else shr * d0
    if mm:
      st /= st.mean()
    sh, sf = st[(np.arange(n) - n) % p11], st[np.arange(H) % p11]
    x = yi / sh if mm else yi - sh
  else:
    x = yi
  al = np.array([0.1, 0.25, 0.45, 0.7, 0.9])
  ag, bg, pg = np.meshgrid(al, [0.04, 0.12, 0.25, 0.45], [0.65, 0.8, 0.9, 0.96, 1.], indexing="ij")
  av = np.concatenate((al, ag.ravel()))
  bv = np.concatenate((np.zeros(5), bg.ravel()))
  pv = np.concatenate((np.ones(5), pg.ravel()))
  oma, omap, ombp = 1. - av, (1. - av) * pv, (1. - bv) * pv
  G = len(av)
  k0 = min(3, n - 1)
  b0 = (x[k0] - x[0]) / max(k0, 1) if n >= 4 else 0.
  lv, b_ = np.full(G, x[0]), np.where(bv > 0., b0, 0.)
  Lh, Bh = np.empty((n, G)), np.empty((n, G))
  for t in range(n):
    ln = av * x[t] + oma * lv + omap * b_
    b_ = bv * (ln - lv) + ombp * b_
    lv = ln
    Lh[t], Bh[t] = lv, b_
  hs1 = np.arange(1., H + 1.)[:, None]
  p1 = pv[None, :]
  ps_ = np.where(p1 >= 0.999999, hs1, p1 * (1. - p1 ** hs1) / np.maximum(1. - p1, 1e-12))
  hm = min(H, max(1, n // 2))
  he = range(1, hm + 1) if hm <= 12 else sorted(set(int(round(v)) for v in np.linspace(1, hm, 12)))
  t0 = max(2, n // 4)
  es, ct = np.zeros(G), 0
  for h in he:
    if t0 > n - 1 - h:
      continue
    ts = np.arange(t0, n - h)
    tg = ts + h
    mo = obs[tg]
    if not mo.any():
      continue
    ts, tg = ts[mo], tg[mo]
    xh = Lh[ts] + ps_[h - 1] * Bh[ts]
    yh = (xh * sh[tg, None] if mm else xh + sh[tg, None]) if sh is not None else xh
    es += np.abs(yh - yi[tg, None]).sum(axis=0)
    ct += len(ts)
  if ct > 0:
    mae = es / ct
    me = mae.min()
    if me > 1e-12:
      iv = me / np.maximum(mae, me)
      iv *= iv
      iv *= iv
      wg = iv * iv
    else:
      wg = np.where(mae <= 1e-12, 1., 0.)
    wg /= max(wg.sum(), 1e-30)
  else:
    wg = np.full(G, 1. / G)
  xf = (lv + ps_ * b_) @ wg
  yf = (xf * sf if mm else xf + sf) if sf is not None else xf
  return np.maximum(0., yf) if nn else yf

def predict(y, H, m, freq):
  H = int(H)
  if H <= 0:
    return np.zeros((9, 0))
  ya = np.asarray(y, dtype=np.float64).ravel()
  n = len(ya)
  obs = np.isfinite(ya)
  no = int(obs.sum())
  if n == 0 or no == 0:
    return np.zeros((9, H))
  yv = ya[obs]
  ma = float(np.max(np.abs(yv)))
  if ma == 0.:
    return np.zeros((9, H))
  pre_s = ma if (ma > 1e30 or ma < 1e-30) else 1.
  yp = ya / pre_s if pre_s != 1. else ya
  ypv = yp[obs]
  ymin, ymax = float(ypv.min()), float(ypv.max())
  if no == 1 or (ymax - ymin) <= 1e-15 * max(1., abs(ymin), abs(ymax)):
    return np.full((9, H), float(yv[-1]))

  nn = ymin >= 0.
  gloc = 0.
  p10, p90, p95 = np.percentile(ypv, (10., 90., 95.))
  if not nn or (ymin > 0. and (ymax - ymin) <= 0.05 * ymax):
    gloc = float(np.median(ypv))
    gsc = max(float(np.percentile(np.abs(ypv - gloc), 90.)), 0.1 * (ymax - ymin), 1e-300)
  else:
    pv = ypv[ypv > 0.]
    gsc = max(float(np.median(pv)) if len(pv) else 1., 0.1 * p90, 1e-300)
  ysc = np.where(obs, (yp - gloc) / gsc, np.nan)
  ps, pd, pw = _periods(m, freq, n)
  ua = bool(nn and gloc == 0. and no >= 80 and p95 > 0. and p95 > 1.5 * p10)
  zr = np.where(obs, np.arcsinh(np.maximum(0., ysc)), np.nan) if ua else ysc.copy()

  pa = pw if (pw >= 2 and n >= 4 * pw) else (pd if (pd >= 2 and n >= 4 * pd) else next((p for p in reversed(ps) if n >= 4 * p), 0))
  pi = pa if pa >= 2 else (ps[0] if (ps and n >= 2 * ps[0]) else 1)
  zi = _impute(zr, obs, pi)
  zc = _clamp_anom(zi, pa)
  sh, sf, res, ti = _templates(zc, ps, H)
  hh, hf, res = _harmonics(res, H) if no >= 48 else (np.zeros(n), np.zeros(H), res)

  if pd >= 2 and pw == 7 * pd and n >= 14 * pd and any(p <= pw and pw % p == 0 for p in ti):
    dw = np.zeros(pw)
    iw = np.arange(pw)
    for p, (tp, _, _) in ti.items():
      if p <= pw and pw % p == 0:
        dw += tp[iw % p]
    dw = dw.reshape(7, pd)
    dw -= dw.mean(axis=1, keepdims=True)
    sf = sf + _similar_days(zc, pd, dw, H)

  l1 = max(2, min(H, n // 4))
  drift = 0.
  if 2 * l1 < n:
    rho = np.mean(np.abs(res[2 * l1:] - res[:-2 * l1])) / max(np.mean(np.abs(res[l1:] - res[:-l1])), 1e-12)
    if l1 >= 4:
      l2 = l1 // 2
      rho = 0.5 * (rho + np.mean(np.abs(res[2 * l2:] - res[:-2 * l2])) / max(np.mean(np.abs(res[l2:] - res[:-l2])), 1e-12))
    drift = float(np.clip((rho - 1.12) / 0.26, 0., 1.))
  if no < 100:
    drift += (1. - drift) * 0.5 * float(np.clip((100. - no) / 80., 0., 1.))
  kl = max(2, min(16, n // 4))
  noise = float(np.clip((np.mean(np.abs(res[1:] - res[:-1])) / max(np.mean(np.abs(res[kl:] - res[:-kl])), 1e-12) - 0.55) / 0.40, 0., 1.)) if kl < n else 0.

  pcut = pd if pd >= 2 else (ps[0] if ps else 1)
  rl = _long_res(res, pcut, drift)
  csr, csl = _cs(res), _cs(rl)
  ws, w = [], 1
  while w < n:
    ws.append(w)
    w *= 3
  if not ws:
    ws = [1]
  J = len(ws)
  ur = [wv <= pcut for wv in ws]
  ps1 = pd if pd >= 2 else (ps[0] if ps else 0)
  pl1 = pw if (pw >= 2 and pw != ps1) else (ps[1] if len(ps) >= 2 else 0)
  hl1, hl2 = ps1 >= 2 and n >= 2 * ps1 + 10, pl1 >= 2 and n >= 2 * pl1 + 10
  nf = J + int(hl1) + int(hl2)

  def _feats(ta, ha):
    ml = len(ta)
    ms = np.empty((ml, J))
    tp1 = ta + 1
    for k, wv in enumerate(ws):
      ww = np.minimum(wv, tp1)
      cs = csr if ur[k] else csl
      ms[:, k] = (cs[tp1] - cs[tp1 - ww]) / ww
    mb = csl[tp1] / tp1
    X = np.empty((ml, nf))
    for k in range(J - 1):
      X[:, k] = ms[:, k] - ms[:, k + 1]
    X[:, J - 1] = ms[:, J - 1] - mb
    col = J
    for fl, pp, pb in ((hl1, ps1, ps1), (hl2, pl1, ps1 if ps1 >= 2 else pl1)):
      if fl:
        kb = (ha - 1) // pp + 1
        tp = ta + ha - kb * pp
        be = ta - ((ta - tp) // pb) * pb
        ok = (tp >= 0) & (be >= pb - 1)
        b1 = np.where(ok, be, pb - 1) + 1
        dm = (csr[b1] - csr[b1 - pb]) / pb
        X[:, col] = np.where(ok, res[np.where(ok, tp, 0)] - dm, 0.)
        col += 1
    return X, mb

  def _prior(hv):
    c0 = np.zeros(nf)
    for k, wv in enumerate(ws):
      ps_ = math.exp(-hv / (2.5 * wv)) * (1. - 0.75 * noise / (1. + 0.4 * (wv - 1.)))
      if wv > 0.25 * n:
        ps_ *= math.sqrt(n / (4. * wv))
      pd_ = 1. - 0.5 * noise / (1. + 0.5 * (wv - 1.))
      c0[k] = (1. - drift) * ps_ + drift * pd_
    return c0

  psp = pd if (pd >= 2 and n >= 4 * pd) else (ps[0] if (ps and n >= 4 * ps[0]) else 1)
  if psp >= 2:
    ksp = min(n // psp, 40)
    msp = zc[n - ksp * psp:].reshape(ksp, psp)
    msp = msp - np.median(msp, axis=1, keepdims=True)
    msp = msp - np.median(msp, axis=0)
    msm = _csmooth(np.mean(np.abs(msp), axis=0), max(3, min(psp // 12, 7)) if psp >= 4 else 1)
    gm = msm.mean()
    sph = np.clip((ksp * (msm / gm) + 4.) / (ksp + 4.), 0.15, 3.) if gm > 1e-12 else np.ones(psp)
    sphh, sphf = sph[(np.arange(n) - n) % psp], sph[np.arange(H) % psp]
  else:
    sphh, sphf = np.ones(n), np.ones(H)

  ad = np.abs(np.diff(res, prepend=res[0]))
  csad = _cs(ad)
  wv = max(8, min(64, n // 4))
  vg = max(ad[1:].mean() if n > 1 else 1., 1e-12)
  tp1a = np.arange(1, n + 1)
  wwv = np.minimum(wv, tp1a)
  svh = np.clip(0.5 + 0.5 * ((csad[tp1a] - csad[tp1a - wwv]) / wwv) / vg, 0.4, 2.5)
  hsa = np.arange(1., H + 1.)
  svf = 1. + (svh[-1] - 1.) * np.exp(-hsa / max(2. * wv, 24.))

  ulsp = (not ua) and nn and gloc == 0.
  pz = zc[zc > 0.]
  mpz = float(np.median(pz)) if (ulsp and len(pz)) else 1.
  _slvl = (lambda v: np.clip(0.6 + 0.4 * np.maximum(v, 0.) / max(mpz, 1e-9), 0.5, 2.)) if ulsp else (lambda v: 1.)

  tdof = sum(sr / max(ke, 2.) for (_, sr, ke) in ti.values())
  inflt = min(1.35, 1. / math.sqrt(max(0.5, 1. - min(tdof, 0.49))))

  edges, e = [1], 2
  while e <= H:
    edges.append(e)
    e *= 3
  bks = [(edges[i], min(H, edges[i + 1] - 1) if i + 1 < len(edges) else H) for i in range(len(edges))]
  nb = len(bks)
  bm = np.array([math.sqrt(lo * hi) for lo, hi in bks])
  bc, bmd, bq, bst = np.empty((nb, nf)), np.zeros(nb), np.zeros((nb, 9)), []
  ssig = max(1.4826 * np.median(np.abs(np.diff(res))) if n > 1 else 0., 0.25 * np.std(res), 1e-9)
  oi = np.flatnonzero(obs)
  tmin = max(4, min(n // 4, 32))

  for bi, (hlo, hhi) in enumerate(bks):
    hm = bm[bi]
    c0 = _prior(hm)
    ct = oi[oi >= tmin + hlo]
    if len(ct) == 0:
      bc[bi] = c0
      bq[bi] = _Z * ssig * (hm ** (0.25 + 0.25 * drift))
      bst.append(None)
      continue
    tm, nc = 256, len(ct)
    if nc >= tm:
      nr = tm // 2
      rem = ct[:-nr]
      tt = np.concatenate((rem[np.linspace(0, len(rem) - 1, tm - nr).astype(int)], ct[-nr:]))
      hu = np.full(len(tt), hlo) if hlo == hhi else hlo + (np.arange(len(tt)) * 7) % np.maximum(np.minimum(hhi, tt - tmin) - hlo + 1, 1)
    else:
      reps = min(max(1, (tm + nc - 1) // nc), hhi - hlo + 1)
      sth = max(1, (hhi - hlo + 1) // max(reps, 1))
      sph_ = np.maximum(np.minimum(hhi, ct - tmin) - hlo + 1, 1)
      tt = np.tile(ct, reps)[:tm]
      hu = np.full(len(tt), hlo) if hlo == hhi else np.concatenate([hlo + ((np.arange(nc) + ri * sth) % sph_) for ri in range(reps)])[:tm]
    to = tt - hu
    X, mb = _feats(to, hu)
    yreg = res[tt] - mb
    wbt = np.exp(-2. * (n - 1 - tt) / max(float(n), 1.))
    wbt /= wbt.sum()
    nind = min(float(len(tt)), max(0.5, float(tt.max() - tt.min() + 1) / max(hm, 1.)))
    Xw = X * wbt[:, None]
    xtx = Xw.T @ X
    vd = np.diag(xtx)
    lam = (8. / nind) * np.maximum(vd, 0.1 * max(vd.mean(), 1e-12))
    if nf > J:
      lam[J:] *= 1.5
    Am = xtx.copy()
    Am[np.diag_indices(nf)] += lam
    rp = yreg - X @ c0
    rm = np.median(rp)
    rs = _rsig(rp, rm)
    rhs = Xw.T @ np.clip(rp, rm - 3.5 * rs, rm + 3.5 * rs)
    sol = _solve(Am, np.column_stack((rhs, xtx)))
    dl, dfr = (sol[:, 0], float(np.trace(sol[:, 1:]))) if sol is not None else (np.zeros(nf), 0.)
    ch = c0 + dl
    ch[:J] = np.clip(ch[:J], 0., 1.15)
    if nf > J:
      ch[J:] = np.clip(ch[J:], -0.2, 0.8)
    bc[bi] = ch

    pzb = sh[tt] + hh[tt] + mb + X @ ch
    eb = zr[tt] - pzb
    medb = float(_wq(eb, wbt, np.array([0.5]))[0]) * (nind / (nind + 8.))
    bmd[bi] = medb
    scb = sphh[tt] * svh[to] * _slvl(pzb)
    qe = _wq((eb - medb) / np.maximum(scb, 0.1), wbt, _Q)
    qe = (qe - qe[4]) * min(1.5, min(1.35, 1. / max(0.5, 1. - dfr / max(2. * nind, 4.))) * inflt)
    qp = _Z * ssig * (hm ** (0.25 + 0.25 * drift))
    ae = len(tt) / (len(tt) + 12.)
    qf = ae * qe + (1. - ae) * qp
    bq[bi] = qf
    bst.append((tt, (pzb + medb)[None, :] + scb[None, :] * qf[:, None]))

  lm, lh = np.log(bm), np.log(hsa)
  ix = np.clip(np.searchsorted(lm, lh) - 1, 0, max(nb - 2, 0))
  ix1 = np.minimum(ix + 1, nb - 1)
  fr = np.clip((lh - lm[ix]) / np.maximum(lm[ix1] - lm[ix], 1e-12), 0., 1.)
  cfut = bc[ix] + fr[:, None] * (bc[ix1] - bc[ix])
  medf = bmd[ix] + fr * (bmd[ix1] - bmd[ix])
  qnf = (bq[ix] + fr[:, None] * (bq[ix1] - bq[ix])).T

  Xf, mbe = _feats(np.full(H, n - 1), np.arange(1, H + 1))
  plvl = mbe + np.sum(Xf[:, :J] * cfut[:, :J], axis=1)
  plag = np.sum(Xf[:, J:] * cfut[:, J:], axis=1) if nf > J else np.zeros(H)

  d10 = np.zeros(H)
  if no >= 200:
    mte = np.array([((csr[n] - csr[n - wv]) if ur[k] else (csl[n] - csl[n - wv])) / wv for k, wv in enumerate(ws)])
    la = _vario_level(res, ws, mte, float(mbe[0]), H)
    if la is not None:
      d10 = min(1., (no - 200.) / 200.) * (hsa / (hsa + 0.25 * n)) * (la - plvl)

  pt = sf + hf + plvl + plag + medf + d10
  Qz = pt[None, :] + (sphf * svf * _slvl(pt))[None, :] * qnf

  pemp = pd if (pd >= 2 and n >= 5 * pd) else (ps[0] if (ps and n >= 5 * ps[0]) else 0)
  if pemp >= 2:
    ke = min(n // pemp, 28)
    if ke >= 5:
      lhe, lfe = np.zeros(n), np.zeros(H)
      ih, iff = np.arange(n) - n, np.arange(H)
      for pl, (tpl, shl, _) in ti.items():
        if pl > pemp and shl > 0.10:
          lhe += tpl[ih % pl]
          lfe += tpl[iff % pl]
      offe = n - ke * pemp
      aok = bool(obs[offe:].all())
      meT = np.ascontiguousarray(np.where(obs, zr - lhe, np.nan)[offe:].reshape(ke, pemp).T)
      fg = 0. if aok else float(np.median(zr[obs] - lhe[obs]))
      k1 = ke // 2
      m1 = np.hstack((np.roll(meT[:, :k1], 1, 0), meT[:, :k1], np.roll(meT[:, :k1], -1, 0))) if pemp >= 12 else meT[:, :k1]
      qh = _rq(m1, _Q, fg, aok).T
      spi = offe + k1 * pemp
      w8b = np.zeros(nb)
      for bi in range(nb):
        if bst[bi] is None:
          continue
        tt, qmb = bst[bi]
        m2 = tt >= spi
        if int(m2.sum()) < 8:
          continue
        t2 = tt[m2]
        lmc = _crps(zr[t2], qmb[:, m2])
        lec = _crps(zr[t2], qh[:, (t2 - n) % pemp] + lhe[t2])
        rat = lec / max(lmc, 1e-12)
        w8b[bi] = (0.40 + 0.40 * min(1., (1. - rat) / 0.15)) if rat <= 1. else 0.40 * max(0., (1.15 - rat) / 0.15)
      w8f = w8b[ix] + fr * (w8b[ix1] - w8b[ix])
      if w8f.max() > 1e-4:
        mf = np.hstack((np.roll(meT, 1, 0), meT, np.roll(meT, -1, 0))) if pemp >= 12 else meT
        qf = _rq(mf, _Q, fg, aok).T
        Qz = (1. - w8f) * Qz + w8f * (qf[:, iff % pemp] + lfe)

  Qsc = np.sinh(np.clip(Qz, 0., min(25., float(np.max(zr[obs])) + 2.5))) if ua else Qz
  if 4 <= no < 250 and n <= 300:
    w11 = 0.40 if no <= 150 else 0.40 * (250. - no) / 100.
    mi = int(m) if (m is not None and np.isfinite(m) and m >= 2) else 1
    y11 = _ets_short(_impute(ysc, obs, pi), obs, mi, ps, H, nn and gloc == 0.)
    if np.all(np.isfinite(y11)):
      Qsc = Qsc + w11 * (y11 - Qsc[4])

  Qo = (Qsc * gsc + gloc) * pre_s
  if nn:
    Qo = np.maximum(0., Qo)
  Qo = np.where(np.isfinite(Qo), Qo, float(yv[-1]))
  return np.maximum.accumulate(Qo, axis=0).astype(np.float64, copy=False)
