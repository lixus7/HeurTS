import math
import numpy as np

_QS = np.arange(1, 10, dtype=float) / 10.0
_H5 = np.array([0.5])
_ZQ = np.array([-1.28155, -0.84162, -0.5244, -0.25335, 0.0, 0.25335, 0.5244, 0.84162, 1.28155])
_SEC = {"S": 1, "SEC": 1, "T": 60, "MIN": 60, "H": 3600, "HR": 3600, "D": 86400}
_PER = {"W": 52, "M": 12, "MS": 12, "ME": 12, "BM": 12, "Q": 4, "QS": 4, "QE": 4, "BQ": 4}

def _cs(x):
  c = np.empty(len(x) + 1)
  c[0] = 0.0
  np.cumsum(x, out=c[1:])
  return c

def _med(a, axis=-1):
  m = a.shape[axis]
  if m == 0:
    return 0.0
  h = m // 2
  if m & 1:
    return np.take(np.partition(a, h, axis=axis), h, axis=axis)
  p = np.partition(a, (h - 1, h), axis=axis)
  return 0.5 * (np.take(p, h - 1, axis=axis) + np.take(p, h, axis=axis))

def _mad(a, axis=-1):
  return 1.4826 * _med(np.abs(a), axis=axis)

def _solve(a, b):
  try:
    return np.linalg.solve(a, b)
  except np.linalg.LinAlgError:
    return np.linalg.lstsq(a, b, rcond=None)[0]

def _nnls(a, b):
  m = a.shape[1]
  g, c = a.T @ a, a.T @ b
  tr = float(np.trace(g)) / max(1, m)
  if tr <= 1e-30:
    return np.zeros(m)
  g.flat[::m + 1] += 1e-12 * tr
  x = np.zeros(m)
  p = np.zeros(m, dtype=bool)
  tol = 1e-12 * max(1.0, float(np.max(np.abs(c))))
  for _ in range(3 * m):
    gr = c - g @ x
    gr[p] = -np.inf
    j = int(np.argmax(gr))
    if gr[j] <= tol:
      break
    p[j] = True
    for _ in range(m):
      ix = np.flatnonzero(p)
      if not len(ix):
        break
      s = _solve(g[np.ix_(ix, ix)], c[ix])
      if np.all(s > 0.0):
        x[:] = 0.0
        x[ix] = s
        break
      ng = s <= 0.0
      xi = x[ix]
      al = float(np.min(xi[ng] / np.maximum(xi[ng] - s[ng], 1e-30)))
      x[ix] = np.maximum(0.0, xi + al * (s - xi))
      p[ix[x[ix] <= 1e-15]] = False
  return np.maximum(x, 0.0)

def _nanq(a, qs):
  s = np.sort(np.ascontiguousarray(a), axis=-1)
  cnt = np.isfinite(s).sum(axis=-1)
  c1 = np.maximum(cnt - 1, 0)
  pos = c1[:, None] * qs[None, :]
  lo = pos.astype(np.int64)
  hi = np.minimum(lo + 1, c1[:, None])
  fr = pos - lo
  out = np.take_along_axis(s, lo, -1) * (1.0 - fr) + np.take_along_axis(s, hi, -1) * fr
  if (cnt == 0).any():
    out[cnt == 0] = np.nan
  return out

def _ma(x, w):
  n = len(x)
  w = min(int(w), n)
  w -= 1 - (w & 1)
  if w <= 1 or n <= 1:
    return x.copy()
  h = w // 2
  cs = _cs(np.pad(x, (h, h), mode="edge"))
  return (cs[w:] - cs[:-w]) / w

def _csm(a, sig):
  p = a.shape[-1]
  if p <= 2 or sig <= 0.0:
    return a.copy()
  f = np.fft.rfftfreq(p)
  return np.fft.irfft(np.fft.rfft(a, axis=-1) * np.exp(-2.0 * (np.pi * sig * f) ** 2), n=p, axis=-1)

def _wq(x, w, qs):
  if not len(x):
    return np.zeros(len(qs))
  if len(x) == 1:
    return np.full(len(qs), x[0])
  ix = np.argsort(x)
  xs, ws = x[ix], w[ix]
  cw = np.cumsum(ws)
  return np.interp(qs, (cw - 0.5 * ws) / cw[-1], xs) if cw[-1] > 0.0 else np.percentile(xs, qs * 100.0)

def _sub(nv, k):
  if nv <= k:
    return np.arange(nv, dtype=np.int64)
  r0 = np.floor((np.linspace(0.0, 1.0, k) ** 1.5) * (nv - k)).astype(np.int64) + np.arange(k, dtype=np.int64)
  return nv - 1 - r0[::-1]

def _periods(freq, m, n):
  cands, p_day, p_wk = set(), None, None
  fs = str(freq).strip().upper().split("-")[0] if freq else ""
  i = 0
  while i < len(fs) and fs[i].isdigit():
    i += 1
  mult = max(1, int(fs[:i])) if i > 0 else 1
  u = fs[i:]
  sec = mult * _SEC[u] if u in _SEC else None
  if u == "B" and mult == 1:
    cands.update((5, 260))
  elif u in _PER:
    p = int(round(_PER[u] / mult))
    if p >= 2:
      cands.add(p)
  if sec:
    if sec < 86400:
      rd = 86400.0 / sec
      if abs(rd - round(rd)) < 1e-3 and round(rd) >= 2:
        p_day = int(round(rd))
        p_wk = 7 * p_day
        cands.update((p_day, p_wk))
      if sec <= 60:
        rh = 3600.0 / sec
        if abs(rh - round(rh)) < 1e-3 and round(rh) >= 4:
          cands.add(int(round(rh)))
    elif sec == 86400:
      cands.update((7, 365))
    else:
      py = int(round(31536000.0 / sec))
      if py >= 2:
        cands.add(py)
  if m is not None:
    try:
      mf = float(m)
      if math.isfinite(mf) and round(mf) >= 2:
        cands.add(int(round(mf)))
    except (TypeError, ValueError, OverflowError):
      pass
  ps = sorted(p for p in cands if 2 <= p <= n // 2)
  if len(ps) > 3:
    mid = p_day if (p_day in ps and p_day not in (ps[0], ps[-1])) else ps[len(ps) // 2]
    ps = sorted({ps[0], mid, ps[-1]})
  if p_day is not None and p_day > n // 2:
    p_day = p_wk = None
  return ps, p_day, p_wk

def _impute_clean(z, mask, ps):
  n, no = len(z), int(mask.sum())
  zi = z.copy()
  if no < n:
    pi = max((p for p in ps if n >= 3 * p), default=(ps[0] if ps else 1))
    if pi >= 2:
      k = (n + pi - 1) // pi
      pad = k * pi - n
      mat = np.full(k * pi, np.nan)
      mat[pad:] = z
      mat = mat.reshape(k, pi)
      cm = _nanq(mat, _H5)[:, 0]
      vr = np.isfinite(cm)
      if not vr.all():
        vi = np.flatnonzero(vr)
        cm = np.interp(np.arange(k), vi, cm[vi])
      pm = _nanq((mat - cm[:, None]).T, _H5)[:, 0]
      pm = np.where(np.isfinite(pm), pm, 0.0)
      zi[~mask] = (cm[:, None] + pm[None, :]).ravel()[pad:][~mask]
    else:
      vi = np.flatnonzero(mask)
      ar = np.arange(n)
      pos = np.searchsorted(vi, ar)
      lo, hi = np.clip(pos - 1, 0, len(vi) - 1), np.clip(pos, 0, len(vi) - 1)
      near = np.where(np.abs(ar - vi[lo]) <= np.abs(vi[hi] - ar), vi[lo], vi[hi])
      zi[~mask] = z[near[~mask]]

  zc = zi.copy()
  zo = z[mask]
  if float(np.mean(np.abs(zo - zo.min()) <= 1e-12)) > 0.5:
    return zc
  po = max((p for p in ps if n >= 4 * p), default=1)
  li = int(np.flatnonzero(mask)[-1])
  if po >= 2:
    kf = n // po
    rem = n - kf * po
    mf = zi[rem:].reshape(kf, po)
    cmf = _med(mf, 1)
    cft = np.ascontiguousarray((mf - cmf[:, None]).T)
    pm = _med(cft, 1)
    mp = _mad(cft - pm[:, None], 1)
    gm = float(_med(mp))
    if gm <= 1e-12:
      gm = float(1.2533 * np.mean(np.abs(cft - pm[:, None])))
    if gm <= 1e-12:
      return zc
    if po >= 5:
      mp = _csm(mp, max(0.8, min(po / 24.0, 2.0)))
    mp = np.maximum(mp, 0.05 * gm)
    phi = (np.arange(n) - n) % po
    cma = np.empty(n)
    cma[rem:] = np.repeat(cmf, po)
    if rem > 0:
      cma[:rem] = float(_med(zi[:rem] - pm[phi[:rem]]))
    base, bnd, mxf = cma + pm[phi], 4.0 * mp[phi], 0.10
  elif no >= 12:
    base = float(_med(zo))
    gm = float(_mad(zo - base))
    if gm <= 1e-12:
      return zc
    bnd, mxf = 12.0 * gm, 0.05
  else:
    return zc
  ea = zi - base
  iso = (np.abs(ea) > bnd) & mask
  if iso[li]:
    j = li
    while j >= 0 and (iso[j] or not mask[j]):
      iso[j] = False
      j -= 1
  if 0 < int(iso.sum()) <= int(mxf * no):
    b = bnd[iso] if np.ndim(bnd) else bnd
    bs = base[iso] if np.ndim(base) else base
    zc[iso] = bs + np.clip(ea[iso], -b, b)
  return zc

def _int_tpls(zc, ps):
  n = len(zc)
  r = zc.copy()
  tpls = []
  idx = np.arange(n)
  for p in ps:
    k = min(n // p, 48)
    if k < 2:
      continue
    m = r[n - k * p:].reshape(k, p)
    mu = m.mean(axis=1)
    ct = np.arange(k, dtype=float) * p + 0.5 * (p - 1)
    ti = np.arange(k * p, dtype=float)
    dr = np.interp(ti, ct, mu)
    lm, rm = ti < ct[0], ti > ct[-1]
    if lm.any():
      dr[lm] = mu[0] + ((mu[1] - mu[0]) / p) * (ti[lm] - ct[0])
    if rm.any():
      dr[rm] = mu[-1] + ((mu[-1] - mu[-2]) / p) * (ti[rm] - ct[-1])
    d = m - dr.reshape(k, p)
    d -= d.mean(axis=1, keepdims=True)
    if k >= 4:
      dt = np.ascontiguousarray(d.T)
      mp = _med(dt, 1)
      dv = dt - mp[:, None]
      md = _mad(dv, 1)
      gm = float(_med(md))
      if gm <= 1e-12:
        gm = float(1.2533 * np.mean(np.abs(dv)))
      if gm > 1e-12:
        bp = 2.5 * np.maximum(md, 0.05 * gm)
        if float(np.mean(np.abs(dv) > bp[:, None])) <= 0.15:
          d = (mp[:, None] + np.clip(dv, -bp[:, None], bp[:, None])).T
          d -= d.mean(axis=1, keepdims=True)
    w = 0.94 ** np.arange(k - 1, -1, -1, dtype=float)
    w /= w.sum()
    ne = float(1.0 / np.sum(w * w))
    bes = ne / max(ne - 1.0, 0.5)
    tp = w @ d
    tp -= tp.mean()
    er_m = d - tp
    if p >= 5:
      sig = max(1.0, min(p / 12.0, 12.0))
      for pp, _, _ in tpls:
        if p % pp == 0:
          sig = min(sig, max(1.0, pp / 8.0))
      f = np.fft.rfftfreq(p)
      g = np.exp(-2.0 * (np.pi * sig * f) ** 2)
      ef = np.fft.rfft(er_m, axis=-1)
      pf = w @ (ef.real * ef.real + ef.imag * ef.imag)
      ml = np.full(len(pf), 2.0)
      ml[0] = 1.0
      if p % 2 == 0:
        ml[-1] = 1.0
      pf *= (bes / (ne * p * p)) * ml
      ts = np.fft.irfft(np.fft.rfft(tp) * g, n=p)
      ts -= ts.mean()
      td = tp - ts
      es, ed = float(np.mean(ts * ts)), float(np.mean(td * td))
      ss = max(0.0, (es - 2.0 * float(np.dot(pf, g * g))) / (es + 1e-30))
      sd = max(0.0, (ed - 2.0 * float(np.dot(pf, (1.0 - g) ** 2))) / (ed + 1e-30))
      tf = ss * ts + sd * td
    else:
      en = float(np.mean(tp * tp))
      er = bes * float(np.mean(w @ (er_m * er_m))) / ne
      tf = max(0.0, (en - 2.0 * er) / (en + 1e-30)) * tp
    tf -= tf.mean()
    if float(np.max(np.abs(tf))) > 1e-12:
      r -= tf[(idx - n) % p]
      tpls.append((p, tf, ne))
  return r, tpls

def _sin_fit(r, h):
  n = len(r)
  zh, zf = np.zeros(n), np.zeros(h)
  if n < 60:
    return zh, zf
  m = min(n, 1024)
  x = r[n - m:]
  mtr = (2 * m) // 3
  mva = m - mtr
  if mtr < 40 or mva < 20:
    return zh, zf
  wtr = max(15, mtr // 3)
  ytr = x[:mtr] - _ma(x[:mtr], wtr)
  yva = x[mtr:] - _ma(x[mtr:], min(wtr, max(15, mva // 2)))
  vva, vtr = float(np.mean(yva * yva)), float(np.mean(ytr * ytr))
  if vva <= 1e-24 or vtr <= 1e-24:
    return zh, zf
  f0, f1 = 4.0 / mtr, 0.48
  nf = 1 << int(math.ceil(math.log2(max(mtr, 64))))
  b0 = max(1, int(math.ceil(f0 * nf)))
  b1 = min(nf // 2 - 1, int(math.floor(f1 * nf)))
  if b1 <= b0 + 2:
    return zh, zf

  sp = np.abs(np.fft.rfft(ytr, n=nf))
  sp[:b0] = sp[b1 + 1:] = -1.0
  b = int(np.argmax(sp))
  if sp[b] <= 0.0 or 2.0 * (sp[b] / mtr) ** 2 / vtr < 0.022:
    return zh, zf

  def _sol(cm, sm, yv):
    am = np.concatenate((cm, sm), axis=1)
    ata = am.T @ am
    ata.flat[::ata.shape[0] + 1] += 1e-9 * len(yv)
    c = _solve(ata, am.T @ yv)
    rs = yv - am @ c
    return c, rs, float(np.dot(rs, rs))

  def _ev(fr, tv, yv):
    ang = (2.0 * np.pi) * tv[:, None] * fr[None, :]
    cm, sm = np.cos(ang), np.sin(ang)
    return (cm, sm) + _sol(cm, sm, yv)

  def _lm(fr, tv, yv, nit, st0=None):
    ll = float(len(tv))
    ts = tv / ll
    cm, sm, c, rs, ssr = _ev(fr, tv, yv) if st0 is None else st0
    k = len(fr)
    for _ in range(nit):
      ju = (-sm * c[:k] + cm * c[k:]) * ts[:, None]
      jm = np.concatenate((cm, sm, ju), axis=1)
      jtj = jm.T @ jm
      jtj.flat[::3 * k + 1] += 1e-3 * (np.diag(jtj) + 1e-6 * ll)
      st = _solve(jtj, jm.T @ rs)
      df = np.clip(st[2 * k:] / (2.0 * np.pi * ll), -0.5 / ll, 0.5 / ll)
      ft = np.clip(fr + df, f0, f1)
      cm2, sm2, c2, r2, s2 = _ev(ft, tv, yv)
      if s2 < ssr:
        fr, cm, sm, c, rs, ssr = ft, cm2, sm2, c2, r2, s2
      else:
        break
    return fr, cm, sm, c, rs, ssr

  ttr = np.arange(mtr, dtype=float) - 0.5 * mtr
  tva = np.arange(mtr, m, dtype=float) - 0.5 * mtr
  rtr = ytr
  fr, cm, sm = np.empty(0), np.empty((mtr, 0)), np.empty((mtr, 0))
  bv, bf, ni = vva, None, 0
  gd = max(1, int(0.5 * nf / mtr))

  for it in range(9):
    if it > 0:
      sp = np.abs(np.fft.rfft(rtr, n=nf))
      sp[:b0] = sp[b1 + 1:] = -1.0
      for fk in fr:
        bk = int(round(fk * nf))
        sp[max(0, bk - gd):min(len(sp), bk + gd + 1)] = -1.0
      b = int(np.argmax(sp))
      if sp[b] <= 0.0:
        break
    dl = 0.0
    if b0 < b < b1 and sp[b - 1] > 0.0 and sp[b + 1] > 0.0:
      dn = sp[b - 1] - 2.0 * sp[b] + sp[b + 1]
      if dn < -1e-12:
        dl = float(np.clip(0.5 * (sp[b - 1] - sp[b + 1]) / dn, -0.5, 0.5))
    fn = float(np.clip((b + dl) / nf, f0, f1))
    ang = (2.0 * np.pi * fn) * ttr
    cm, sm = np.column_stack((cm, np.cos(ang))), np.column_stack((sm, np.sin(ang)))
    fr = np.append(fr, fn)
    fr, cm, sm, cf, rtr, _ = _lm(fr, ttr, ytr, 1, (cm, sm) + _sol(cm, sm, ytr))
    k = len(fr)
    av = (2.0 * np.pi) * tva[:, None] * fr[None, :]
    vm = float(np.mean((yva - (np.cos(av) @ cf[:k] + np.sin(av) @ cf[k:])) ** 2))
    if vm < bv:
      imp = (bv - vm) / vva
      bv, bf = vm, fr.copy()
      ni = 0 if (it == 0 or imp >= 0.005) else ni + 1
    else:
      ni += 1
    r2v = 1.0 - bv / vva
    if ni >= 2 or (it == 1 and r2v < 0.03) or (it == 2 and r2v < 0.06) or (it == 4 and r2v < 0.10):
      break

  if bf is None or 1.0 - bv / (vva + 1e-30) < 0.15:
    return zh, zf
  ya = x - _ma(x, wtr)
  tc = n - 0.5 * m
  ff, _, _, cf, _, _ = _lm(bf, np.arange(n - m, n, dtype=float) - tc, ya, 2)
  kf = len(ff)
  ta = np.arange(n + h, dtype=float) - tc
  sf = np.zeros(n + h)
  for j in range(kf):
    ang = (2.0 * np.pi * ff[j]) * ta
    sf += cf[j] * np.cos(ang) + cf[kf + j] * np.sin(ang)
  if float(np.mean((ya - sf[n - m:n]) ** 2)) >= float(np.mean(ya * ya)):
    return zh, zf
  return sf[:n], sf[n:]

def _rob_long(r, ps, dr):
  n = len(r)
  kb, kd = 1.5 + 3.5 * dr, 1.0 + 2.0 * dr
  st = max(1, n // 512)
  if ps >= 2 and n >= 4 * ps:
    ns = (n + ps - 1) // ps
    rem = n - (ns - 1) * ps
    sm, ct = np.empty(ns), np.empty(ns)
    sm[0], ct[0] = float(_med(r[:rem])), 0.5 * (rem - 1)
    if ns > 1:
      sm[1:] = _med(r[rem:].reshape(ns - 1, ps), 1)
      ct[1:] = rem + np.arange(ns - 1, dtype=float) * ps + 0.5 * (ps - 1)
    gm = float(_med(sm))
    sb = float(_mad(sm - gm))
    if sb > 1e-12:
      sm = gm + np.clip(sm - gm, -kb * sb, kb * sb)
    base = np.interp(np.arange(n, dtype=float), ct, sm)
    dv = r - base
    sd = float(_mad(dv[::st]))
    return base + np.clip(dv, -kd * sd, kd * sd) if sd > 1e-12 else r.copy()
  gm = float(_med(r[::st]))
  sr = float(_mad(r[::st] - gm))
  return gm + np.clip(r - gm, -kb * sr, kb * sr) if sr > 1e-12 else r.copy()

def _long_lvl(r, css, csl, wins, p_seg, h):
  n = len(r)
  lags, lv = [], 1
  while lv <= n // 5:
    lags.append(lv)
    lv *= 2
  if len(lags) < 3:
    return None
  ve = np.empty(len(lags))
  for i, lv in enumerate(lags):
    st = max(1, (n - 2 * lv) // 256)
    ix = np.arange(0, n - 2 * lv + 1, st)
    df = (css[ix + 2 * lv] - 2.0 * css[ix + lv] + css[ix]) / lv
    md = float(_mad(df))
    if md > 1e-12:
      df = np.clip(df, -5.0 * md, 5.0 * md)
    ve[i] = float(np.mean(df * df))
  if float(ve.max()) <= 1e-24:
    return None

  taus = [t for t in (2.0, 6.0, 18.0, 54.0, 162.0, 486.0, 1458.0) if t <= n]
  la = np.array(lags, dtype=float)
  am = np.empty((len(lags), 2 + len(taus)))
  am[:, 0] = 2.0 / la
  for j, tau in enumerate(taus):
    ph, op = math.exp(-1.0 / tau), -math.expm1(-1.0 / tau)
    sl = -np.expm1(-la / tau) / op
    gl = (1.0 / la) + (2.0 / (la * la)) * (ph / op) * (la - sl)
    cl = (ph / (la * la)) * (sl * sl)
    am[:, 1 + j] = np.maximum(0.0, 2.0 * (gl - cl))
  am[:, -1] = (2.0 * la * la + 1.0) / (3.0 * la)

  wr = np.minimum(1.0, np.sqrt((n / la) / 10.0)) / (ve + 1e-12 * max(ve[0], 1e-12))
  cf = _nnls(am * wr[:, None], ve * wr)
  if float(cf.sum()) <= 1e-24:
    return None

  kw = len(wins)
  wa = np.array(wins, dtype=float)
  ag, bg = np.minimum(wa[:, None], wa[None, :]), np.maximum(wa[:, None], wa[None, :])
  cm = cf[0] / bg + cf[-1] * (ag - 1.0) * (3.0 * bg - ag - 1.0) / (6.0 * bg)
  ha = np.arange(1, h + 1, dtype=float)
  ch = np.zeros((h, kw))
  for j, tau in enumerate(taus):
    cj = float(cf[1 + j])
    if cj <= 1e-24:
      continue
    ph, op = math.exp(-1.0 / tau), -math.expm1(-1.0 / tau)
    sa = -np.expm1(-ag / tau) / op
    sba = -np.expm1(-(bg - ag) / tau) / op
    cm += cj * (ag + 2.0 * (ph / op) * (ag - sa) + ph * sa * sba) / (ag * bg)
    sw = -np.expm1(-wa / tau) / op
    ch += cj * np.exp(-ha[:, None] / tau) * (sw / wa)[None, :]

  dm = np.eye(kw - 1, kw) - np.eye(kw - 1, kw, k=1)
  sdd = dm @ cm @ dm.T
  sdh = dm @ (ch.T - cm[:, -1:])
  tr = float(np.trace(sdd)) / max(1, kw - 1)
  if tr <= 1e-24:
    return None
  sdd.flat[::kw] += 1e-8 * tr
  al = _solve(sdd, sdh)
  mn = np.array([(css[n] - css[max(0, n - wi)]) / min(n, wi) if wi <= p_seg else (csl[n] - csl[max(0, n - wi)]) / min(n, wi) for wi in wins])
  lvl = mn[-1] + (mn[:-1] - mn[1:]) @ al
  return lvl if np.all(np.isfinite(lvl)) else None

def _day_lag(zc, tpls, sih, p_day, h):
  n = len(zc)
  if p_day is None or p_day < 2 or n < 14 * p_day:
    return 0.0, np.zeros(h)
  nd = min(n // p_day, 56)
  tail = nd * p_day
  dm = zc[n - tail:].reshape(nd, p_day)
  sm = dm - dm.mean(axis=1, keepdims=True)
  si = sih[n - tail:].reshape(nd, p_day)
  si = si - si.mean(axis=1, keepdims=True)

  ads = [np.abs(sm[k:] - sm[:-k]) for k in range(1, 8)]
  sd, cd = np.zeros((7, 7, p_day)), np.zeros((7, 7))
  for k in range(1, 8):
    ad = ads[k - 1]
    for dw in range(7):
      sl = ad[(dw - k) % 7::7]
      cd[dw, k - 1] = len(sl)
      if len(sl):
        sd[dw, k - 1] = sl.sum(axis=0)

  sig = max(0.8, min(p_day / 16.0, 3.0))

  def _cost(s_in, c_in):
    v = c_in > 0
    c = np.zeros_like(s_in)
    c[v] = s_in[v] / c_in[v, None]
    if not v.all():
      c[~v] = float(np.mean(c[v])) if v.any() else 1.0
    if p_day >= 5:
      c = _csm(c, sig)
    c = 0.7 * c + 0.3 * c.mean(axis=-1, keepdims=True)
    return np.maximum(c, max(1e-6, 0.02 * float(np.mean(c))))

  s7, b14 = np.arange(7, dtype=np.int64), np.arange(-14, 0, dtype=np.int64)

  def _pw(ed, cost):
    dws = (ed + s7) % 7
    d21 = ed - 1 - ((ed - 1 - dws) % 7) - 14
    cm = np.empty((7, 16), dtype=np.int64)
    cm[:, :14] = ed + b14[None, :]
    cm[:, 14], cm[:, 15] = d21, d21 - 7
    ok = cm >= 0
    vals = np.ascontiguousarray(sm[np.maximum(cm, 0)].transpose(0, 2, 1))
    ki = (dws[:, None] - cm - 1) % 7
    cmat = cost[dws[:, None], ki]
    st = 1.0 + 0.01 * np.maximum(0.0, (ed - 1 - cm) - 7.0)
    wm = np.ascontiguousarray(np.where(ok[:, :, None], (1.0 / (cmat * st[:, :, None])) ** 4, 0.0).transpose(0, 2, 1))
    oi = np.argsort(vals, axis=-1)
    vs = np.take_along_axis(vals, oi, -1)
    ws = np.take_along_axis(wm, oi, -1)
    ws /= np.maximum(ws.sum(axis=-1, keepdims=True), 1e-30)
    hi = np.cumsum(ws, axis=-1)
    wt = np.maximum(0.0, np.minimum(hi, 0.75) - np.maximum(hi - ws, 0.25))
    return np.sum(vs * wt, axis=-1) / np.maximum(np.sum(wt, axis=-1), 1e-30)

  nv = min(2, (nd - 14) // 7)
  if nv >= 1:
    e1 = e7 = 0.0
    for wi in range(nv):
      ws = nd - 7 * (wi + 1)
      sl, cl = sd.copy(), cd.copy()
      for k in range(1, 8):
        d0 = max(k, ws)
        if d0 < ws + 7:
          ds = np.arange(d0, ws + 7)
          sl[ds % 7, k - 1] -= ads[k - 1][ds - k]
          cl[ds % 7, k - 1] -= 1.0
      pw = _pw(ws, _cost(np.maximum(sl, 0.0), np.maximum(cl, 0.0)))
      tg = sm[ws:ws + 7]
      e1 += float(np.mean(np.abs(tg - si[ws:ws + 7])))
      e7 += float(np.mean(np.abs(tg - pw)))
    w7 = float(np.clip(0.5 + 1.5 * (e1 / (e7 + 1e-30) - 1.0), 0.0, 0.8))
  else:
    w7 = 0.5

  fw = _pw(nd, _cost(sd, cd))
  pwk = 7 * p_day
  iw = np.arange(pwk)
  sf = np.zeros(pwk)
  for p, tf, _ in tpls:
    if pwk % p == 0:
      sf += tf[iw % p]
  sf = sf.reshape(7, p_day)
  sf -= sf.mean(axis=1, keepdims=True)
  return w7, w7 * (fw - sf).ravel()[np.arange(h) % pwk]

def _ph_scale(zc, ps):
  n = len(zc)
  if ps < 2 or n < 4 * ps:
    return np.ones(max(1, ps))
  k = min(n // ps, 40)
  m = zc[n - k * ps:].reshape(k, ps)
  ct = np.ascontiguousarray((m - _med(m, 1)[:, None]).T)
  md = np.mean(np.abs(ct - _med(ct, 1)[:, None]), axis=1)
  if ps >= 5:
    md = _csm(md, max(0.8, min(ps / 24.0, 2.0)))
  mm = float(np.mean(md))
  return np.clip((k * (md / mm) + 4.0) / (k + 4.0), 0.10, 4.0) if mm > 1e-12 else np.ones(ps)

def _holt(y, ps, h):
  n = len(y)
  sc = float(_med(np.abs(y))) or float(np.std(y))
  if sc <= 0.0:
    return np.full(h, float(y[-1]))
  ys = y / sc
  p_s = ps[0] if (ps and 2 <= ps[0] <= n // 2) else 1
  ms, s_ix = False, None
  if p_s >= 2:
    if p_s & 1:
      cma = _ma(ys, p_s)
    else:
      cs = _cs(ys)
      m1 = (cs[p_s:] - cs[:-p_s]) / p_s
      cma = np.pad(0.5 * (m1[:-1] + m1[1:]), (p_s // 2, p_s // 2), mode="edge")
    k = n // p_s
    ms = bool(ys.min() > 0.0 and cma.min() > 1e-9)
    rmt = np.ascontiguousarray((ys / cma if ms else ys - cma)[n - k * p_s:].reshape(k, p_s).T)
    sr = _med(rmt, 1)
    if ms:
      sm = float(sr.mean())
      sr = sr / sm if sm > 1e-9 else np.ones(p_s)
      d0 = sr - 1.0
    else:
      sr -= sr.mean()
      d0 = sr
    vp = np.mean((rmt - sr[:, None]) ** 2, axis=1) * (k / max(k - 1.0, 0.5))
    en = float(np.mean(d0 * d0))
    sh = max(0.0, (en - 1.5 * float(np.mean(vp)) / k) / (en + 1e-30))
    if ms:
      s_ix = np.clip(1.0 + sh * d0, 0.1, 10.0)
      s_ix /= float(s_ix.mean())
      x = ys / s_ix[(np.arange(n) - n) % p_s]
    else:
      s_ix = sh * d0
      s_ix -= s_ix.mean()
      x = ys - s_ix[(np.arange(n) - n) % p_s]
  else:
    x = ys.copy()

  al = np.array([0.10, 0.25, 0.45, 0.70, 0.90])
  ga, gb, gp = np.meshgrid(al, [0.01, 0.06, 0.18, 0.40], [0.75, 0.88, 0.95, 0.98, 1.00], indexing="ij")
  av = np.concatenate((al, ga.ravel()))
  bv = np.concatenate((np.zeros(5), gb.ravel()))
  pv = np.concatenate((np.zeros(5), gp.ravel()))
  g = len(av)
  lv = np.full(g, float(x[0]))
  ki = min(3, n - 1)
  tv = np.where(bv > 0.0, float((x[ki] - x[0]) / max(1, ki)), 0.0)
  lh, bh = np.empty((n, g)), np.empty((n, g))
  oma, omb = 1.0 - av, 1.0 - bv
  for t in range(n):
    pt = pv * tv
    ln = av * x[t] + oma * (lv + pt)
    tv = bv * (ln - lv) + omb * pt
    lv = ln
    lh[t], bh[t] = lv, tv
  he = min(h, max(1, n // 2))
  hs = np.unique(np.linspace(1, he, min(he, 10)).astype(np.int64))
  t0 = max(1, min(n // 5, n - int(hs[-1]) - 1))
  eg, ch = np.zeros(g), 0
  for hv in hs:
    if t0 + hv >= n:
      continue
    ph = np.where(pv >= 0.999999, float(hv), pv * (1.0 - pv ** hv) / np.maximum(1.0 - pv, 1e-9))
    eg += np.mean(np.abs(lh[t0:n - hv] + bh[t0:n - hv] * ph - x[t0 + hv:, None]), axis=0)
    ch += 1
  if ch > 0:
    eg /= ch
    em = float(eg.min()) + 1e-9 * max(1.0, float(np.std(x)))
    wg = (em / (eg + 1e-12)) ** 6
    wg /= float(wg.sum())
  else:
    wg = np.full(g, 1.0 / g)
  ha = np.arange(1, h + 1, dtype=float)
  pm = np.where(pv[:, None] >= 0.999999, ha[None, :], pv[:, None] * (1.0 - pv[:, None] ** ha[None, :]) / np.maximum(1.0 - pv[:, None], 1e-9))
  xf = wg @ (lv[:, None] + tv[:, None] * pm)
  if s_ix is not None:
    sf = s_ix[np.arange(h) % p_s]
    yf = xf * sf if ms else xf + sf
  else:
    yf = xf
  return yf * sc

def predict(y, H, m, freq):
  h = int(H)
  if h <= 0:
    return np.empty((9, 0), dtype=np.float64)
  yi = np.asarray(y, dtype=float).ravel()
  yi = np.where(np.isfinite(yi), yi, np.nan)
  n = len(yi)
  mask = np.isfinite(yi)
  no = int(mask.sum())
  if no == 0:
    return np.zeros((9, h), dtype=np.float64)
  yo = yi[mask]
  amax = float(np.max(np.abs(yo)))
  gsc = amax if (amax > 1e100 or (0.0 < amax < 1e-100)) else 1.0
  if gsc != 1.0:
    yi = yi / gsc
    yo = yi[mask]
  sp_y = float(np.max(np.abs(yo - yo[0])))
  q10, q25, ym, q75, q95 = (float(v) for v in np.percentile(yo, (10.0, 25.0, 50.0, 75.0, 95.0)))
  if no == 1 or sp_y == 0.0 or (abs(ym) > 0.0 and sp_y <= 1e-12 * abs(ym)):
    return np.full((9, h), ym * gsc, dtype=np.float64)

  nn = bool(yo.min() >= 0.0)
  if n < 8 or no < 6:
    vi = np.flatnonzero(mask)
    lvl = 0.65 * float(yi[vi[-1]]) + 0.35 * ym
    df = np.abs(np.diff(yo))
    sg = max(float(_mad(df)) if len(df) else 0.0, float(_mad(yo - ym)), float(np.std(yo)), 1e-12 * abs(ym), 1e-300)
    out = lvl + _ZQ[:, None] * (sg * np.sqrt(np.arange(1, h + 1, dtype=float)))[None, :]
    if nn:
      out = np.maximum(out, 0.0)
    if gsc != 1.0:
      if gsc > 1e100:
        out = np.clip(out, -1.7e308 / gsc, 1.7e308 / gsc)
      out = out * gsc
    return np.ascontiguousarray(np.sort(out, axis=0), dtype=np.float64)

  use_as = bool(nn and no >= 96 and q95 > 2.5 * q10 and q95 > 0.0)
  if use_as:
    pos = yo[yo > 0.0]
    asc = float(_med(pos)) if pos.size else 1.0
    z = np.arcsinh(np.clip(yi / asc, -1e150, 1e150))
    zo = z[mask]
    zlo = min(0.0, float(zo.min()) - 4.0)
    zhi = max(zlo, min(float(zo.max()) + 4.5, 690.0 - math.log(max(asc, 1e-300))))
    _inv = lambda a: asc * np.sinh(np.clip(a, zlo, zhi))
  else:
    ys = float(_mad(yo - ym))
    if ys <= 0.0 or (abs(ym) > 0.0 and ys <= 1e-12 * abs(ym)):
      ys = float(np.std(yo)) or sp_y
    z = np.clip((yi - ym) / ys, -1e12, 1e12)
    _inv = lambda a: ym + ys * a

  ps, p_day, p_wk = _periods(freq, m, n)
  zc = _impute_clean(z, mask, ps)
  r, tpls = _int_tpls(zc, ps)
  idx_n, idx_h = np.arange(n), np.arange(h)
  sih, sif = np.zeros(n), np.zeros(h)
  for p, tf, _ in tpls:
    sih += tf[(idx_n - n) % p]
    sif += tf[idx_h % p]

  ssh, ssf = _sin_fit(r, h)
  r = r - ssh

  def _mdiff(a, lag):
    m_ = len(a) - lag
    st = max(1, m_ // 512)
    d = np.abs(a[lag::st] - a[:m_:st])
    md = float(_med(d))
    return float(np.mean(np.minimum(d, 10.0 * md) if md > 1e-12 else d))

  ldr = max(1, min(h, n // 6))
  d1 = _mdiff(r, ldr)
  d2 = _mdiff(r, 2 * ldr) if 2 * ldr < n else d1
  dr_r = float(np.clip(((d2 / (d1 + 1e-30) if d1 > 1e-12 else 1.0) - 1.05) / 0.33, 0.0, 1.0))
  sb = float(np.clip((120.0 - n) / 80.0, 0.0, 1.0))
  dr = max(dr_r, 0.65 * sb + (1.0 - 0.65 * sb) * dr_r)

  lk = min(16, max(4, n // 10))
  g1, gk = _mdiff(r, 1), (_mdiff(r, lk) if lk < n else _mdiff(r, 1))
  nsc = float(np.clip((g1 / (gk + 1e-30) - 0.55) / 0.40, 0.0, 1.0)) if gk > 1e-12 else 0.0

  if p_day is not None and 2 <= p_day <= n // 3:
    p_seg = p_day
  elif ps and ps[0] <= n // 3:
    p_seg = ps[0]
  else:
    p_seg = max(1, min(7, n // 6))
  rl = _rob_long(r, p_seg, dr)
  css, csl = _cs(r), _cs(rl)

  wins, wc = [], 1
  while wc < n:
    wins.append(wc)
    wc *= 3
  wins.append(n)
  kw = len(wins)
  ndv = kw - 1
  wdv = np.array(wins[:-1], dtype=float)

  p1 = p_day if (p_day and n >= 2 * p_day) else (ps[0] if (ps and n >= 2 * ps[0]) else 0)
  p2 = p_wk if (p_wk and n >= 2 * p_wk) else (ps[1] if (len(ps) >= 2 and n >= 2 * ps[1]) else 0)
  if p2 == p1:
    p2 = 0
  nf = ndv + (p1 >= 2) + (p2 >= 2)

  def _pr(hv):
    pv = (1.0 - dr) * np.exp(-np.asarray(hv, dtype=float)[:, None] / (2.5 * wdv[None, :])) + dr
    if ndv >= 1 and wins[0] == 1:
      pv[:, 0] *= 1.0 - 0.70 * nsc
    if ndv >= 2 and wins[1] == 3:
      pv[:, 1] *= 1.0 - 0.35 * nsc
    lm = wdv > 0.10 * n
    if lm.any():
      pv[:, lm] *= 1.0 / (1.0 + 3.0 * (wdv[lm] / n) * (1.0 - dr))
    return np.concatenate((pv, np.zeros((len(hv), nf - ndv))), axis=1) if nf > ndv else pv

  def _feat(ta, ha):
    ms, t1 = len(ta), ta + 1
    mns = np.empty((ms, kw))
    for i, wi in enumerate(wins):
      cu = css if wi <= p_seg else csl
      lo = np.maximum(0, t1 - wi)
      mns[:, i] = (cu[t1] - cu[lo]) / np.maximum(1, t1 - lo)
    xf = np.empty((ms, nf))
    xf[:, :ndv] = mns[:, :-1] - mns[:, 1:]
    c = ndv
    if p1 >= 2:
      i1 = ta + ha - ((ha - 1) // p1 + 1) * p1
      a1 = np.maximum(0, t1 - p1)
      mu1 = (css[t1] - css[a1]) / np.maximum(1, t1 - a1)
      xf[:, c] = np.where(i1 >= 0, r[np.maximum(i1, 0)] - mu1, 0.0)
      c += 1
    if p2 >= 2:
      i2 = ta + ha - ((ha - 1) // p2 + 1) * p2
      pw = p1 if p1 >= 2 else min(p2, max(1, p2 // 7))
      b2 = np.minimum(t1, np.maximum(i2, 0) + pw - pw // 2)
      a2 = np.maximum(0, b2 - pw)
      mu2 = (css[b2] - css[a2]) / np.maximum(1, b2 - a2)
      xf[:, c] = np.where(i2 >= 0, r[np.maximum(i2, 0)] - mu2, 0.0)
    return mns[:, -1], xf

  p_sc = max((p for p in ps if n >= 4 * p), default=1)
  sphi = _ph_scale(zc, p_sc)

  adr = np.empty(n)
  adr[1:] = np.abs(np.diff(r))
  adr[0] = adr[1] if n > 1 else 0.0
  mad_a = float(_med(adr[::max(1, n // 512)]))
  if mad_a > 1e-12:
    adr = np.minimum(adr, 4.0 * mad_a)
  cad = _cs(adr)
  wv = max(6, min(48, n // 8))
  vt = (cad[idx_n + 1] - cad[np.maximum(0, idx_n + 1 - wv)]) / np.minimum(idx_n + 1, wv)
  vref = float(_med(vt[wv::max(1, (n - wv) // 512)])) if n > wv else float(np.mean(adr))
  vloc = np.clip((wv * (vt / vref) + 8.0) / (wv + 8.0), 0.55, 2.2) if vref > 1e-12 else np.ones(n)
  vtau = max(12.0, float(wv))

  bks, lb = [], 1
  while lb <= h:
    hb = 1 if lb == 1 else min(h, int(lb * 2.7))
    if h > hb and h - hb < max(2, (hb - lb + 1) // 2):
      hb = h
    bks.append((lb, hb))
    lb = hb + 1
  nb = len(bks)
  hm = np.array([math.sqrt(a * b) for a, b in bks])
  tmin = max(3, min(16, n // 10))
  oi = np.flatnonzero(mask)
  rro = z - sih - ssh

  bts, bhs, offs = [], [], [0]
  for h0, h1 in bks:
    hsb = np.unique(np.linspace(h0, h1, min(h1 - h0 + 1, 6)).astype(np.int64))
    uc = oi[int(np.searchsorted(oi, tmin + h0)):]
    nu = len(uc)
    if nu == 0:
      offs.append(offs[-1])
      continue
    if nu >= 256:
      uc1 = oi[int(np.searchsorted(oi, tmin + h1)):]
      if len(uc1) >= 256:
        uc, nu = uc1, len(uc1)
      us = uc[_sub(nu, 256)]
      hs = np.minimum(hsb[np.arange(len(us)) % len(hsb)], us - tmin)
    else:
      ug = np.broadcast_to(uc[:, None], (nu, len(hsb))).ravel()
      hg = np.broadcast_to(hsb[None, :], (nu, len(hsb))).ravel()
      ok = ug >= tmin + hg
      us, hs = ug[ok], hg[ok]
      if len(us) > 256:
        ix = _sub(len(us), 256)
        us, hs = us[ix], hs[ix]
    bts.append(us - hs)
    bhs.append(hs)
    offs.append(offs[-1] + len(us))

  if offs[-1] > 0:
    tsa, hsa = np.concatenate(bts), np.concatenate(bhs)
    usa = tsa + hsa
    bsa, xsa = _feat(tsa, hsa)
    ypa = bsa + np.sum(xsa * _pr(hsa), axis=1)
    vesa = 1.0 + (vloc[tsa] - 1.0) * np.exp(-hsa / vtau)
    sfsa = sphi[(usa - n) % p_sc] * vesa if p_sc >= 2 else vesa

  db = np.zeros((nb, nf))
  qsb = np.zeros((9, nb))
  bcnt = np.zeros(nb, dtype=np.int64)
  bt_rec = []
  kef = min((ne for _, _, ne in tpls), default=float(n))
  dtpl = min(1.25, math.sqrt(kef / max(kef - 1.0, 1.0))) if tpls else 1.0

  for bi in range(nb):
    a, b = offs[bi], offs[bi + 1]
    if a == b:
      bt_rec.append(None)
      continue
    us, xs, ypr, sfs = usa[a:b], xsa[a:b], ypa[a:b], sfsa[a:b]
    bcnt[bi] = b - a
    sw = np.exp(-1.5 * (n - 1 - us) / max(float(n), 1.0))
    sw /= float(sw.sum())
    nind = max(0.5, float(int(us.max()) - int(us.min()) + 1) / max(1.0, hm[bi]))

    if b - a >= 8:
      rp = r[us] - ypr
      vr = float(np.sum(sw * rp * rp)) + 1e-12
      pen = (12.0 / nind) * (np.sum(sw[:, None] * xs * xs, axis=0) + 1e-6 * vr)
      if nf > ndv:
        pen[ndv:] *= 1.5
      wc_i, dh = sw, np.zeros(nf)
      for it in range(2):
        xw = xs * wc_i[:, None]
        lhs = xw.T @ xs
        lhs.flat[::nf + 1] += pen
        dh = _solve(lhs, xw.T @ rp)
        if it == 1:
          break
        cr = rp - xs @ dh
        mr = float(_mad(cr))
        if mr <= 1e-12:
          break
        wc_i = sw / np.maximum(np.abs(cr), 0.25 * mr)
        wc_i /= float(wc_i.sum())
      bm = _pr(np.array([hm[bi]]))[0]
      bt = bm + dh
      bt[:ndv] = np.clip(bt[:ndv], -0.2, 1.2)
      if nf > ndv:
        bt[ndv:] = np.clip(bt[ndv:], -0.1, 0.8)
      db[bi] = bt - bm

    rps = ypr + xs @ db[bi]
    qs_v = _wq((rro[us] - rps) / np.maximum(sfs, 1e-6), sw, _QS)
    qsb[:, bi] = (qs_v - qs_v[4]) * min(1.45, dtpl * (1.0 + 1.0 / (nind + 4.0)))
    bt_rec.append((us, sih[us] + ssh[us] + rps, sfs))

  hv = np.arange(1, h + 1, dtype=np.int64)
  bf, xf = _feat(np.full(h, n - 1, dtype=np.int64), hv)
  hf = hv.astype(float)
  df = np.column_stack([np.interp(hf, hm, db[:, j]) for j in range(nf)])
  btf = _pr(hv) + df
  btf[:, :ndv] = np.clip(btf[:, :ndv], -0.2, 1.2)
  if nf > ndv:
    btf[:, ndv:] = np.clip(btf[:, ndv:], -0.1, 0.8)
  lvl = bf + np.sum(xf[:, :ndv] * btf[:, :ndv], axis=1)
  shp = np.sum(xf[:, ndv:] * btf[:, ndv:], axis=1) if nf > ndv else np.zeros(h)

  if n > 200:
    l10 = _long_lvl(r, css, csl, wins, p_seg, h)
    if l10 is not None:
      w10 = float(np.clip((n - 200.0) / 200.0, 0.0, 1.0)) * (hf / (hf + 0.25 * n))
      lvl = (1.0 - w10) * lvl + w10 * l10

  w7, ds7 = _day_lag(zc, tpls, sih, p_day, h)
  zmf = sif + ds7 + ssf + lvl + (1.0 - 0.5 * w7) * shp

  vb = np.flatnonzero(bcnt >= 15)
  if not len(vb):
    vb = np.flatnonzero(bcnt >= 3)
  if len(vb):
    hmv = hm[vb]
    qsh = np.vstack([np.interp(hf, hmv, qsb[qi, vb]) for qi in range(9)])
    if h > hmv[-1]:
      ext = hf > hmv[-1]
      qsh[:, ext] *= (hf[ext] / hmv[-1])[None, :] ** (0.15 + 0.35 * dr)
  else:
    sr = max(float(_mad(np.diff(r))), float(np.std(r)), 1e-6)
    qsh = _ZQ[:, None] * (sr * (hf ** (0.15 + 0.35 * dr)))[None, :]

  vef = 1.0 + (vloc[-1] - 1.0) * np.exp(-hf / vtau)
  sff = sphi[idx_h % p_sc] * vef if p_sc >= 2 else vef
  q_raw = _inv(zmf[None, :] + qsh * sff[None, :])

  pe = ps[0] if ps else 1
  if pe >= 2 and n // pe >= 5:
    ku = min(n // pe, 28)
    slh, slf = ssh.copy(), ssf.copy()
    for p, tf, _ in tpls:
      if p > pe:
        slh += tf[(idx_n - n) % p]
        slf += tf[idx_h % p]
    me = (z - slh)[n - ku * pe:].reshape(ku, pe)

    def _eq(ms):
      pa = np.concatenate((np.roll(ms, 1, 1), ms, np.roll(ms, -1, 1)), 0) if pe >= 12 else ms
      oq = _nanq(pa.T, _QS).T
      if np.isnan(oq).any():
        v = pa[np.isfinite(pa)]
        gq = np.percentile(v, _QS * 100.0) if v.size else np.zeros(9)
        oq = np.where(np.isfinite(oq), oq, gq[:, None])
      return oq

    k1 = ku // 2
    tmid = n - (ku - k1) * pe
    qh1 = _eq(me[:k1])
    qsc = _QS[:, None]

    def _pb(yt, qp):
      e = yt[None, :] - qp
      return float(np.mean(np.maximum(qsc * e, (qsc - 1.0) * e)))

    def _pbe(u, qz):
      return _pb(yi[u], _inv(qz)) if use_as else _pb(z[u], qz)

    pbe2, pbe2_done = None, False
    web, has_e = np.zeros(nb), np.zeros(nb, dtype=bool)
    for bi in range(nb):
      rec = bt_rec[bi]
      if rec is None:
        continue
      ub, zpf, sfs = rec
      m2 = ub >= tmid
      if int(m2.sum()) >= 15:
        ue, zp2, sf2 = ub[m2], zpf[m2], sfs[m2]
        if len(ue) > 64:
          ix = np.linspace(0, len(ue) - 1, 64).astype(np.int64)
          ue, zp2, sf2 = ue[ix], zp2[ix], sf2[ix]
        pbm = _pbe(ue, zp2[None, :] + qsb[:, bi:bi + 1] * sf2[None, :])
        pbe = _pbe(ue, qh1[:, (ue - n) % pe] + slh[ue][None, :])
      else:
        if not pbe2_done:
          uh2 = oi[oi >= tmid]
          if len(uh2):
            if len(uh2) > 192:
              uh2 = uh2[np.linspace(0, len(uh2) - 1, 192).astype(np.int64)]
            pbe2 = _pbe(uh2, qh1[:, (uh2 - n) % pe] + slh[uh2][None, :])
          pbe2_done = True
        if pbe2 is None:
          continue
        u0, zp0, sf0 = ub, zpf, sfs
        if len(u0) > 64:
          ix = np.linspace(0, len(u0) - 1, 64).astype(np.int64)
          u0, zp0, sf0 = u0[ix], zp0[ix], sf0[ix]
        pbm = _pbe(u0, zp0[None, :] + qsb[:, bi:bi + 1] * sf0[None, :])
        pbe = pbe2
      web[bi] = float(np.clip(0.40 + (0.40 / 0.15) * ((pbm - pbe) / (pbm + 1e-30)), 0.0, 0.80))
      has_e[bi] = True
    ve = np.flatnonzero(has_e)
    if len(ve):
      weh = np.interp(hf, hm[ve], web[ve])
      qfe = _inv(_eq(me)[:, idx_h % pe] + slf[None, :])
      q_raw = (1.0 - weh[None, :]) * q_raw + weh[None, :] * qfe

  if n < 250:
    w11 = 0.40 if n <= 150 else 0.40 * (250.0 - n) / 100.0
    y11 = _holt(_inv(zc), ps, h)
    if np.all(np.isfinite(y11)):
      q_raw = q_raw + (w11 * (y11 - q_raw[4]))[None, :]

  if nn and (use_as or yo.min() == 0.0 or yo.min() < 0.25 * (q75 - q25)):
    q_raw = np.maximum(q_raw, 0.0)
  if gsc != 1.0:
    if gsc > 1e100:
      q_raw = np.clip(q_raw, -1.7e308 / gsc, 1.7e308 / gsc)
    q_raw = q_raw * gsc
  q_raw = np.where(np.isfinite(q_raw), q_raw, ym * gsc)
  return np.ascontiguousarray(np.sort(q_raw, axis=0), dtype=np.float64)
