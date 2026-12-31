import math
import numpy as np
from scipy import signal

_QS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
_QP = np.array([-1.6078, -0.9856, -0.5840, -0.2703, 0.0, 0.2703, 0.5840, 0.9856, 1.6078])
_FM = {"S": (60, 600, 3600, 86400), "T": (60, 1440, 10080), "H": (24, 168, 8760), "D": (7, 365), "B": (5, 252), "W": (52,), "M": (12,), "Q": (4,)}


def _med(a, sub=False):
  n = len(a)
  if n == 0:
    return 0.0
  if sub and n > 512:
    a = a[:: n // 256]
    n = len(a)
  k = n >> 1
  if n & 1:
    return float(np.partition(a, k)[k])
  p = np.partition(a, (k - 1, k))
  return 0.5 * float(p[k - 1]) + 0.5 * float(p[k])


def _cma(x, w):
  n = len(x)
  if w <= 1 or n <= 1:
    return x.copy()
  w = min(w, n)
  cs = np.concatenate(([0.0], np.cumsum(np.pad(x, w // 2, mode="edge"))))
  r = (cs[w:] - cs[:-w]) / w
  return 0.5 * (r[:-1] + r[1:]) if w % 2 == 0 else r


def _detr(z):
  t = np.arange(len(z)) - 0.5 * (len(z) - 1)
  y = z - np.mean(z)
  return y - (np.dot(t, y) / (np.dot(t, t) + 1e-12)) * t


def _win(d, k=4.0):
  ds = d[:: len(d) // 256] if len(d) > 512 else d
  m = _med(ds)
  s = 1.4826 * _med(np.abs(ds - m))
  return np.clip(d, m - k * s, m + k * s) if s > 1e-6 else d


def _corr(d, lag):
  a, b = d[lag:] - np.mean(d[lag:]), d[:-lag] - np.mean(d[:-lag])
  den = float(np.dot(a, a) * np.dot(b, b))
  return float(np.dot(a, b)) / math.sqrt(den) if den > 1e-24 else 0.0


def _smw(vals, f):
  v = np.asarray(vals, float)
  vm = float(np.min(v))
  if not math.isfinite(vm):
    return np.full(len(v), 1.0 / len(v))
  w = (v <= 1e-12).astype(float) if vm <= 1e-12 else np.exp(-np.clip((v - vm) / max(f * vm, 1e-9), 0.0, 50.0))
  return w / np.sum(w)


def _bses(u, H, alphas=(0.06, 0.25, 0.75)):
  n = len(u)
  if n <= 2:
    return float(u[-1]), 0.0
  w = min(n - 1, max(36, min(H, 128)))
  s = u[-min(n, w + 48) :]
  l0 = _med(s[: min(5, len(s))])
  t, bm, bl = s[-w:], float("inf"), float(u[-1])
  for a in alphas:
    lv = signal.lfilter([a], [1.0, a - 1.0], s, zi=np.array([(1.0 - a) * l0]))[0]
    e = float(np.mean(np.abs(t - lv[-w - 1 : -1])))
    if e < bm:
      bm, bl = e, float(lv[-1])
  return bl, bm


def _periods(z, freq, m):
  n = len(z)
  if n < 6:
    return ()
  cands, mv = [], None
  try:
    mf = float(m)
    if math.isfinite(mf) and round(mf) >= 2:
      mv = int(round(mf))
      cands.append(mv)
  except (TypeError, ValueError):
    pass
  if isinstance(freq, str) and freq.strip():
    s = freq.strip().upper().split("-")[0]
    i = 0
    while i < len(s) and s[i].isdigit():
      i += 1
    k, u = (max(1, int(s[:i])) if i else 1), s[i:]
    cands.extend(b // k for b in _FM.get("T" if u.startswith("MI") else u[:1], ()) if b % k == 0 and b // k >= 2)
  acc, cache = [], {}
  for p in dict.fromkeys(p for p in cands if 2 <= p <= 2048):
    if n >= 2 * p:
      nl = min(n, max(384, 3 * p))
      d = _win(z[-nl:] - _cma(z[-nl:], p))
      r, se = _corr(d, p), 1.0 / math.sqrt(nl - p)
      if r > (max(0.12, 1.2 * se) if p == mv else max(0.15, 1.65 * se)):
        acc.append((p, r))
        cache[p] = (d, r, float(np.dot(d, d)) / nl)
    elif p == mv and n - p >= 4:
      r = _corr(_win(_detr(z)), p)
      if r > max(0.45, 2.0 / math.sqrt(n - p)):
        acc.append((p, r))
  if not acc and n >= 16:
    nf = min(n, 512)
    zf = z[-nf:]
    sp = np.abs(np.fft.rfft(_win(_detr(zf)))) ** 2
    k0, k1 = max(2, int(math.ceil(nf / float(min(nf // 3, 256))))), min(len(sp) - 1, nf // 2)
    if k0 <= k1:
      pf = int(round(nf / float(k0 + int(np.argmax(sp[k0 : k1 + 1])))))
      if 2 <= pf <= min(nf // 2, 256):
        r = _corr(_win(zf - _cma(zf, pf)), pf)
        if r > max(0.35, 2.5 / math.sqrt(nf - pf)):
          acc.append((pf, r))
  if not acc:
    return ()
  acc.sort(key=lambda kv: kv[1], reverse=True)
  bp = acc[0][0]
  if len(acc) == 1:
    return (bp,)
  for ps in sorted(p for p, _ in acc):
    if ps < bp and bp % ps == 0 and bp in cache and ps in cache:
      db, rb, vb = cache[bp]
      if cache[ps][2] > 0.20 * vb:
        return (ps, bp) if rb > _corr(db, ps) + 0.03 else (ps,)
  for pb, _ in acc[1:]:
    if pb > bp and pb % bp == 0 and pb in cache and bp in cache:
      db, rb, vb = cache[pb]
      if cache[bp][2] > 0.20 * vb:
        if rb > _corr(db, bp) + 0.03:
          return (bp, pb)
      else:
        return (pb,)
  for po, _ in acc[1:]:
    if po % bp and bp % po:
      p1, p2 = (bp, po) if bp < po else (po, bp)
      if n >= 2 * p2 and p2 >= 24:
        return (p1, p2)
  return (bp,)


def _rprof(u, p, dec, mc):
  n = len(u)
  c = min(n // p, mc)
  ut = u[-min(n, (c + 1) * p) :]
  M = (ut - _cma(ut, p))[-c * p :].reshape(c, p)
  wc = dec ** np.arange(c - 1.0, -1.0, -1.0)
  k = c >> 1
  if c & 1:
    pr = np.partition(M, k, axis=0)[k]
  else:
    P = np.partition(M, (k - 1, k), axis=0)
    pr = 0.5 * P[k - 1] + 0.5 * P[k]
  ad = np.abs(M - pr[None, :])
  iw = wc[:, None] / np.maximum(ad, max(0.05 * float(np.mean(ad)), 1e-6))
  pr = np.sum(iw * M, axis=0) / np.sum(iw, axis=0)
  return pr - np.mean(pr), M, wc, c


def _decomp(u, per, H, vol=False, out_n=None):
  n = len(u)
  on = n if out_n is None else min(n, out_n)
  sh, sf, pv = np.zeros(on), np.zeros(H), None
  if not per or n < per[0]:
    return sh, sf, pv
  p1 = per[0]
  ih, if1 = (np.arange(on) - on) % p1, np.arange(H) % p1
  if n < 2 * p1:
    pr = u[-p1:] - _med(u[-p1:])
    return pr[ih], pr[if1], None
  pr1, M1, wc, c1 = _rprof(u, p1, 0.90, min(16, max(6, 1024 // p1)))
  sh, sf = pr1[ih], pr1[if1]
  if vol:
    ad = np.abs(M1 - pr1[None, :])
    am = _med(ad.ravel(), True)
    if am > 1e-12:
      ad = np.minimum(ad, 5.0 * am)
    pm = (wc @ ad) / np.sum(wc)
    mm = float(np.mean(pm))
    if mm > 1e-12:
      pv = (c1 * np.clip(pm / mm, 0.2, 2.5) + 4.0) / (c1 + 4.0)
      if c1 >= 3:
        rm = u[-c1 * p1 :].reshape(c1, p1)
        pv[np.max(np.abs(rm - rm[-1:, :]), axis=0) <= 1e-12] = 0.02
      pv /= max(float(np.mean(pv)), 0.1)
  if len(per) >= 2 and n >= 2 * per[1]:
    p2 = per[1]
    mc2 = min(10, max(4, 1280 // p2))
    m2 = min(n, (min(n // p2, mc2) + 1) * p2)
    pr2, _, _, c2 = _rprof(u[-m2:] - pr1[(np.arange(m2) - m2) % p1], p2, 0.88, mc2)
    if p2 % p1 == 0:
      pr2 *= c2 / (c2 + 2.0)
    else:
      kh = min(5, max(2, c2), max(1, p2 // 4))
      F = np.fft.rfft(pr2)
      F[0], F[kh + 1 :] = 0.0, 0.0
      F[1 : kh + 1] *= c2 / (c2 + 2.0)
      pr2 = np.fft.irfft(F, n=p2)
    sh = sh + pr2[(np.arange(on) - on) % p2]
    sf = sf + pr2[np.arange(H) % p2]
  return sh, sf, pv


def _theta(u, H):
  n = len(u)
  lvl, si = _bses(u, H)
  if n < 6:
    return np.full(H, lvl), si, False, lvl
  W = min(n, max(32, min(2 * H, 144)))
  uw, t = u[-W:], np.arange(float(W))
  w0 = np.exp(np.linspace(-1.0, 0.0, W))
  w, b, res, dt = w0.copy(), 0.0, uw - lvl, t - 0.5 * (W - 1)
  for _ in range(2):
    sw = max(float(np.sum(w)), 1e-12)
    tm, ym = float(np.dot(w, t)) / sw, float(np.dot(w, uw)) / sw
    dt = t - tm
    b = float(np.dot(w, dt * (uw - ym))) / (float(np.dot(w, dt * dt)) + 1e-12)
    res = uw - (ym + b * dt)
    dlt = max(1.345 * 1.4826 * _med(np.abs(res)), 1e-6)
    w = w0 * np.minimum(1.0, dlt / np.maximum(np.abs(res), 1e-12))
  r0 = res - np.mean(res)
  rd = float(np.dot(r0[:-1], r0[:-1]) * np.dot(r0[1:], r0[1:]))
  rho = max(0.0, min(0.95, float(np.dot(r0[:-1], r0[1:])) / math.sqrt(rd) if rd > 1e-24 else 0.0))
  vif = min((1.0 + rho) / max(1.0 - rho, 0.05), max(1.0, W / 3.0))
  sr = max(1.4826 * _med(np.abs(res)), 1.2533 * float(np.mean(np.abs(res))), 1e-8)
  wn = w / (float(np.sum(w)) + 1e-12)
  tst = abs(b) / (sr * math.sqrt(vif * float(np.dot(wn, wn)) / (float(np.dot(wn, dt * dt)) + 1e-12)) + 1e-12)
  t2 = tst * tst
  phi = 0.90 + 0.07 * t2 / (t2 + 9.0)
  dr = (b * t2 / (t2 + 4.0)) * phi * (1.0 - phi ** np.arange(1.0, H + 1.0)) / (1.0 - phi)
  md = max(1.5 * float(np.max(uw) - np.min(uw)), 3.0 * sr)
  if abs(dr[-1]) > md and abs(dr[-1]) > 1e-12:
    dr *= md / abs(dr[-1])
  return lvl + dr, si, (tst > 2.5), lvl


def _ar(u, per, H):
  na = len(u)
  if na < 12:
    return None
  p1, ua = (per[0] if per else 1), u
  for W in ((32, 128) if p1 <= 32 else ((p1,) if p1 <= 168 else ())):
    if 2 * W <= na:
      nb, ob = u[-W:], u[-2 * W : -W]
      mn, mo = _med(nb), _med(ob)
      dn, do = np.abs(nb - mn), np.abs(ob - mo)
      if abs(mn - mo) > 4.5 * max(1.4826 * (_med(dn) + _med(do)), 1e-6) and 0.5 * (np.mean(dn) + np.mean(do)) < 0.7 * np.mean(np.abs(_detr(u[-2 * W :]))):
        ua = nb
        break
  ua = ua[-min(512, max(256, 3 * p1)) :]
  n = len(ua)
  mu = _med(ua[-min(n, max(48, 2 * p1)) :])
  v = ua - mu
  vv = float(np.mean(v * v))
  if vv <= 1e-12:
    return np.full(H, mu)
  mlg = min(n // 2, max(1, n - 12))
  raw = [1, 2, 3, 4, 6, 8, 12] + ([p1] + ([p1 - 1, p1 + 1] if p1 <= 48 else []) + ([2 * p1] if 2 * p1 <= 168 else []) + ([per[1]] if len(per) >= 2 and per[1] <= 168 else []) if per else [])
  lags = list(dict.fromkeys(g for g in raw if 1 <= g <= mlg))[: min(8, max(1, n // 8))]
  if not lags:
    return None
  L, K = max(lags), len(lags)
  mr = n - L
  if mr < K + 4:
    return None
  X, yt = np.column_stack([v[L - g : n - g] for g in lags]), v[L:]
  w0 = np.exp(np.linspace(-0.7, 0.0, mr))
  eye = max(0.05 * float(np.sum(w0)) * vv, 1e-8) * np.eye(K)
  w, c = w0, np.zeros(K)
  for st in range(2):
    Xw = X * w[:, None]
    A, rhs = Xw.T @ X + eye, Xw.T @ yt
    try:
      c = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
      c = np.linalg.lstsq(A, rhs, rcond=None)[0]
    if st == 0:
      r = yt - X @ c
      dlt = max(1.345 * 1.4826 * _med(np.abs(r)), 1e-6)
      w = w0 * np.minimum(1.0, dlt / np.maximum(np.abs(r), 1e-12))
  if not np.all(np.isfinite(c)):
    return None
  sa = float(np.sum(np.abs(c)))
  if sa > 0.97:
    c *= 0.97 / sa
  a, zi = np.zeros(L + 1), np.zeros(L)
  a[0] = 1.0
  for lg, phi in zip(lags, c):
    a[lg] = -phi
    zi[:lg] += phi * v[n - lg : n]
  return mu + signal.lfilter([1.0], a, np.zeros(H), zi=zi)[0]


def _add(zc, per, H, pre=None):
  n, pr = len(zc), {}
  if per and n >= per[0]:
    p1 = per[0]
    on = min(n, max(512, 3 * p1))
    sh, sf = (pre[0][-on:], pre[1]) if pre is not None else _decomp(zc, per, H, False, on)[:2]
    u = zc[-len(sh) :] - sh
    pr["rw"] = _med(u[-min(len(u), max(p1, 8)) :]) + sf
    pt, si, tr, _ = _theta(u, H)
    pr["th"] = pt + sf
    pa = _ar(u, per, H)
    if pa is not None:
      pr["ar"] = pa + sf
    pr["ns"] = _theta(zc[-min(n, 256) :], H)[0]
  else:
    sub = zc[-min(n, 512) :]
    pt, si, tr, lvl = _theta(sub, H)
    pr["th"], pr["se"] = pt, np.full(H, lvl)
    pa = _ar(sub, (), H)
    if pa is not None:
      pr["ar"] = pa
  return pr, si, tr


def _h_curves(H):
  h = np.arange(1.0, H + 1.0)
  G = np.vstack(
      [np.sqrt(1.0 + c * (h - 1.0)) for c in (0.0, 0.008, 0.04, 0.18, 1.0)]
      + [h**0.62]
      + [np.sqrt((1.0 - r ** (2.0 * h)) / (1.0 - r * r)) for r in (0.75, 0.94)]
  )
  return G, 1.0 / G, np.log(G)


def _calib(rl, ml, wl, He, si, is_s, sup, pvf, Gt):
  G, iG, lG = Gt
  bi, tw = (2 if is_s else 3), 0.0
  if rl:
    hv = len(rl[0])
    E, M = np.vstack(rl), np.vstack(ml)
    Wo = np.array(wl)[:, None] * M
    tw = float(np.sum(Wo))
  if tw <= 0.0:
    sc = max(si, 1e-6) * G[bi, :He]
    return _QP[:, None] * (sc * pvf if pvf is not None else sc)[None, :]
  nr = int(np.sum(M))
  all_v = nr == E.size
  me = _med(np.abs(E.ravel() if all_v else E[M]), True)
  aE = np.minimum(np.abs(E), max(12.0, 5.0 * me) if me > 1e-6 else 25.0)
  ci = [0, 1, 2, 3, 4, 6, 7] + ([5] if sup and hv >= 8 else [])
  if hv <= 2:
    sc = (float(np.sum(Wo * aE)) / tw) * G[bi, :He]
  else:
    sa = (iG[ci, :hv] @ np.sum(Wo * aE, axis=0)) / tw
    mlg = (lG[ci, :hv] @ np.sum(Wo, axis=0)) / tw
    nll = np.where(sa > 1e-12, np.log(np.maximum(sa, 1e-12)) + mlg, -1e9)
    cw = np.exp(-min(25.0, len(rl) * math.sqrt(hv)) * np.clip(nll - float(np.min(nll)), 0.0, 50.0))
    sc = ((cw / np.sum(cw)) * sa) @ G[ci, :He]
  if si > 0.0 and sc[0] < 0.5 * si:
    sc = sc * (0.5 * si / sc[0]) if sc[0] > 1e-12 else 0.5 * si * G[bi, :He]
  ne = min(float(nr), len(rl) * math.sqrt(max(1, hv)) * 2.0)
  sc = sc * (1.0 + 1.5 / (ne + 6.0))
  sv = sc[:hv]
  if sv[0] > 1e-12 and nr >= 4:
    rv_f = np.clip(E / np.maximum(sv[None, :], 1e-12), -15.0, 15.0)
    rv, wv = (rv_f.ravel(), Wo.ravel()) if all_v else (rv_f[M], Wo[M])
    if len(rv) > 384:
      st = len(rv) // 256
      rv, wv = rv[::st], wv[::st]
    o = np.argsort(rv)
    vs, ws = rv[o], wv[o]
    sw = float(np.sum(ws))
    qe = np.interp(_QS, (np.cumsum(ws) - 0.5 * ws) / sw, vs) if sw > 0.0 else _QP
    lam = ne / (ne + 20.0)
    qs = lam * (qe - qe[4]) + (1.0 - lam) * _QP
  else:
    qs = _QP
  return qs[:, None] * (sc * pvf if pvf is not None else sc)[None, :]


def _zi(yi, yo, om, per, H):
  n = len(yi)
  nz = (yi > 0.0).astype(float)
  pl = float(np.mean(nz))
  if n >= 4:
    w = min(n - 1, max(36, min(H, 128)))
    s = nz[-min(n, w + 48) :]
    l0 = _med(s[: min(5, len(s))])
    t, bb = s[-w:], float("inf")
    for a in (0.04, 0.15, 0.35):
      pf = signal.lfilter([a], [1.0, a - 1.0], s, zi=np.array([(1.0 - a) * l0]))[0]
      br = float(np.mean((t - pf[-w - 1 : -1]) ** 2))
      if br < bb:
        bb, pl = br, float(np.clip(pf[-1], 0.0, 1.0))
  p1, My = (per[0] if per else 0), None
  if p1 >= 2 and n >= 2 * p1:
    c1 = min(n // p1, min(20, max(6, 1280 // p1)))
    My = yi[-c1 * p1 :].reshape(c1, p1)
    Mn = (My > 0.0).astype(float)
    wc = 0.90 ** np.arange(c1 - 1.0, -1.0, -1.0)
    pp = (wc @ Mn) / np.sum(wc)
    pb = float(np.mean(pp))
    psh = (c1 * pp + 2.0 * pb) / (c1 + 2.0)
    if c1 >= 3:
      psh[np.all(Mn == 0.0, axis=0)] = 0.0
    phc = (np.clip(pl * (psh / pb), 0.0, 1.0) if pb > 1e-6 else np.zeros(p1))[:H]
  else:
    phc = np.array([pl])
  vo = yo[om]
  pv = vo[vo > 0.0][-256:]
  if len(pv) == 0:
    return np.zeros((9, H))
  wp = np.exp(np.linspace(-1.5, 0.0, len(pv)))
  o = np.argsort(pv)
  pvs, wps = pv[o], wp[o]
  cdf = (np.cumsum(wps) - 0.5 * wps) / np.sum(wps)
  qc = (_QS[:, None] - (1.0 - phc[None, :])) / np.maximum(phc[None, :], 1e-12)
  Qc = np.where(qc <= 0.0, 0.0, np.interp(np.clip(qc, 0.0, 1.0), cdf, pvs))
  if My is not None and len(My) >= 3:
    p95 = float(np.interp(0.95, cdf, pvs))
    pm = My > 0.0
    cnt, pma = np.sum(pm, axis=0), float(np.mean(np.minimum(pv, p95)))
    if pma > 1e-12:
      r = np.clip((np.sum(np.minimum(My, p95) * pm, axis=0) / np.maximum(cnt, 1)) / pma, 0.25, 4.0)
      Qc = Qc * np.where(cnt >= 2, (cnt * r + 3.0) / (cnt + 3.0), 1.0)[: len(phc)][None, :]
  return np.repeat(Qc, H, axis=1) if len(phc) == 1 else (Qc if len(phc) == H else Qc[:, np.arange(H) % len(phc)])


def _score_q(Q, yt, mask, cap):
  if not np.any(mask):
    return 0.0, 0
  y, Qm = yt[mask], Q[:, mask]
  d = np.clip(y[None, :] - Qm, -cap, cap)
  return float(np.mean(np.minimum(np.abs(y - Qm[4]), cap)) + 2.0 * np.mean(np.maximum(_QS[:, None] * d, (_QS[:, None] - 1.0) * d))), len(y)


def _eval_loo(vos, vow, pval, rl, ml, si, is_s, pv, p1, N, yo, om, cap, Gt, mfn):
  hv, nvo, sc, cnt = len(pval[0]), len(vos), 0.0, 0
  for oi, (t0, pr) in enumerate(zip(vos, pval)):
    pvo = pv[(np.arange(t0, t0 + hv) - N) % p1] if pv is not None else None
    ix = [j for j in range(nvo) if j != oi] if nvo >= 2 else []
    off = _calib([rl[j] for j in ix], [ml[j] for j in ix], [vow[j] for j in ix], hv, si, is_s, False, pvo, Gt)
    so, co = _score_q(mfn(pr[None, :] + off), yo[t0 : t0 + hv], om[t0 : t0 + hv], cap)
    sc += vow[oi] * so
    cnt += co
  return sc / max(sum(vow), 1e-12) if cnt > 0 else float("inf")


def predict(y, H, m, freq):
  H = int(H)
  if H <= 0:
    return np.empty((9, 0), float)
  arr = np.asarray(y, float).ravel()
  arr = np.where(np.isfinite(arr), arr, np.nan)
  val = np.flatnonzero(np.isfinite(arr))
  if len(val) <= 1:
    return np.full((9, H), float(arr[val[0]]) if len(val) == 1 else 0.0)
  f0, l0 = int(val[0]), int(val[-1])
  gap, yo = len(arr) - 1 - l0, arr[f0 : l0 + 1]
  om = np.isfinite(yo)
  v = yo[om]
  ymin, ymax = float(np.min(v)), float(np.max(v))
  hsp = 0.5 * ymax - 0.5 * ymin
  vs = v[:: len(v) // 1024] if len(v) > 1536 else v
  sv = np.sort(vs)
  nv = len(sv)
  q25, loc, q75 = float(sv[nv // 4]), float(sv[nv // 2]), float(sv[(3 * nv) // 4])
  if hsp > 1e150:
    sr = max((0.5 * q75 - 0.5 * q25) / 0.6745, 2.9652 * _med(np.abs(0.5 * sv - 0.5 * loc)))
  else:
    sr = max((q75 - q25) / 1.349, 1.4826 * _med(np.abs(sv - loc)))
  if ymax == ymin or (loc != 0.0 and hsp <= 5e-14 * abs(loc)):
    return np.full((9, H), loc)

  zf, is_nn = float(np.mean(v == 0.0)), ymin >= 0.0
  is_int = (hsp >= 0.5 - 1e-6) and bool(np.all(np.abs(v - np.round(v)) <= 1e-6 * np.maximum(1.0, np.abs(v))))
  cl_z = is_nn and (zf > 0.0 or (ymax > 0.0 and ymin <= 0.05 * ymax) or (is_int and ymin <= 2.0))
  mh = int(np.sum(v >= ymax - 1e-12 * abs(ymax)))
  cl_u = len(v) >= 20 and mh >= 5 and mh >= 0.05 * len(v) and (ymax in (1.0, 100.0) or not is_int)

  sc = max(sr, 1e-300) if sr > 1e-12 * abs(loc) else max(float(np.mean(np.abs(vs - loc))) if hsp <= 1e150 else 0.0, 0.2 * hsp, 1e-300)
  if not math.isfinite(sc) or sc <= 0.0:
    sc = max(hsp, 1.0)
  lx = (-1.6e308 / sc - loc / sc) if sc > 1e150 else -1e150
  hx = (1.6e308 / sc - loc / sc) if sc > 1e150 else 1e150
  unsc = lambda X: loc + sc * np.clip(X, lx, hx)

  def _fin(Q):
    Q = Q[:, -H:]
    if cl_z:
      Q = np.maximum(Q, 0.0)
    if cl_u:
      Q = np.minimum(Q, ymax)
    return np.ascontiguousarray(np.sort(np.where(np.isfinite(Q), Q, loc), axis=0), float)

  df = (yo / sc - loc / sc) if sc > 1e150 else (yo - loc) / sc
  zr = np.where(om, np.where(np.isnan(df), 0.0, np.clip(df, -1e6, 1e6)), np.nan)
  N = len(zr)
  z = zr.copy() if np.all(om) else np.interp(np.arange(float(N)), np.flatnonzero(om).astype(float), zr[om])
  per = _periods(z, freq, m)
  p1, p2 = (per[0] if per else 0), (per[-1] if per else 0)
  if gap > 256:
    gap = 256 + ((gap - 256) % p1) if p1 >= 2 else 256
  He = H + gap
  Lk = max(1536, 2 * He + max(768, 4 * p2))
  if N > Lk and int(np.sum(om[-Lk:])) >= 16:
    z, zr, yo, om, N = z[-Lk:], zr[-Lk:], yo[-Lk:], om[-Lk:], Lk
  if (not np.all(om)) and per and N >= 2 * p1:
    sh0 = _decomp(z, per, 1, False)[0]
    z = np.interp(np.arange(float(N)), np.flatnonzero(om).astype(float), (zr - sh0)[om]) + sh0
    z[om] = zr[om]
  Gt = _h_curves(He)

  if N < 10 or len(v) < 8:
    mz, si, _, _ = _theta(z, He)
    if si <= 1e-6 or len(v) < 8:
      si = max(0.5 * float(np.mean(np.abs(np.diff(zr[om])))), 0.35)
    return _fin(unsc(mz[None, :] + _QP[:, None] * (si * (1.0 + 1.5 / (min(N, len(v)) + 6.0)) * Gt[0][3, :He])[None, :]))

  sh_f, sf_f, pv_f = _decomp(z, per, He, True)
  zc = z
  if zf < 0.30:
    us = z - sh_f
    pp = np.pad(us, 2, mode="edge")
    a, b, c, d, e = pp[:-4], pp[1:-3], pp[2:-2], pp[3:-1], pp[4:]
    m1, m2 = np.maximum(np.minimum(a, b), np.minimum(c, d)), np.minimum(np.maximum(a, b), np.maximum(c, d))
    um = np.clip(e, np.minimum(m1, m2), np.maximum(m1, m2))
    su = 1.4826 * _med(np.abs(us - um), True)
    if su > 0.05:
      uc = np.clip(us, um - 5.0 * su, um + 5.0 * su)
      if np.any(uc != us):
        zc = uc + sh_f

  pvf = pv_f[np.arange(He) % p1] if pv_f is not None else None
  mtr = max(6, min(N // 2, 2 * p1 if p1 >= 2 else 8))
  av = N - mtr
  if av >= 2 * He:
    hv, step, no = He, He, (3 if av >= 3 * He and N <= 1024 and He <= 128 else 2)
  elif av >= He:
    hv, no = He, (2 if av - He >= max(4, He // 3) else 1)
    step = max(1, av - He) if no == 2 else He
  else:
    hv = max(1, int(round(0.65 * av)))
    no, step = (2 if av - hv >= max(2, hv // 2) else 1), max(1, av - hv)
  origs = [N - hv - i * step for i in range(no) if N - hv - i * step >= mtr] or [max(mtr, N - hv)]

  ow_b, vp, vos, vow, la, wa = (1.0, 0.75, 0.55), [], [], [], {}, {}
  for oi, t0 in enumerate(origs):
    mo = om[t0 : t0 + hv]
    if not np.any(mo):
      continue
    pd = _add(zc[:t0], per, hv)[0]
    yr, ow = z[t0 : t0 + hv], ow_b[oi] if oi < 3 else 0.45
    for k, pr in pd.items():
      la[k] = la.get(k, 0.0) + ow * float(np.mean(np.minimum(np.abs(yr[mo] - pr[mo]), 25.0)))
      wa[k] = wa.get(k, 0.0) + ow
    vp.append(pd)
    vos.append(t0)
    vow.append(ow)

  fp, si_a, tr_a = _add(zc, per, He, (sh_f, sf_f) if (per and N >= p1) else None)
  act = [k for k in fp if wa.get(k, 0.0) > 0.0]
  wm = dict(zip(act, _smw([la[k] / wa[k] for k in act], 0.08).tolist())) if act else {k: 1.0 / len(fp) for k in fp}
  med_a = sum(wk * fp[k] for k, wk in wm.items())
  res_a, msk_a, pav = [], [], []
  for pd, t0 in zip(vp, vos):
    ws = sum(wk for k, wk in wm.items() if k in pd)
    eo = sum(wk * pd[k] for k, wk in wm.items() if k in pd) / ws if ws > 0.0 else sum(pd.values()) / len(pd)
    pav.append(eo)
    ro = z[t0 : t0 + hv] - eo
    if pv_f is not None:
      ro = ro / np.maximum(pv_f[(np.arange(t0, t0 + hv) - N) % p1], 0.05)
    res_a.append(ro)
    msk_a.append(om[t0 : t0 + hv])

  Q_add = unsc(med_a[None, :] + _calib(res_a, msk_a, vow, He, si_a, bool(per), tr_a, pvf, Gt))
  pos_a = v[v > 0.0]
  sp = float(_med(pos_a, True)) if len(pos_a) >= 3 else 0.0
  use_log = is_nn and zf < 0.70 and len(v) >= 12 and 1e-250 < sp < 1e250 and len(vos) >= 1 and (ymin <= 0.0 or hsp >= 0.125 * ymin)
  use_zi = cl_z and zf >= 0.20 and len(pos_a) >= 3 and len(vos) >= 1
  if not use_log and not use_zi:
    return _fin(Q_add)

  y_nn, y_nnc = np.maximum(unsc(z), 0.0), np.maximum(unsc(zc), 0.0)
  cap_o, cf = min(25.0 * sc, 1e290), [Q_add]
  ma = (lambda X: np.maximum(unsc(X), 0.0)) if cl_z else unsc
  cs = [_eval_loo(vos, vow, pav, res_a, msk_a, si_a, bool(per), pv_f, p1, N, yo, om, cap_o, Gt, ma)]
  if use_log:
    ga = np.log1p(np.clip(y_nn / sp, 0.0, 1e200))
    gac = np.log1p(np.clip(y_nnc / sp, 0.0, 1e200))
    gc = min(20.0, float(np.max(ga)) + 5.0, 690.0 - math.log(sp))
    if gc > 0.0:
      sh_g, sf_g, pv_g = _decomp(gac, per, He, True, 256)
      pu_g, si_g, tr_g, _ = _theta(gac[-len(sh_g) :] - sh_g, He)
      pvg = pv_g[np.arange(He) % p1] if pv_g is not None else None
      rg_l, pgv = [], []
      for t0 in vos:
        gs = gac[:t0]
        shs, sfs, _ = _decomp(gs, per, hv, False, 256)
        prg = _theta(gs[-len(shs) :] - shs, hv)[0] + sfs
        pgv.append(prg)
        rg = ga[t0 : t0 + hv] - prg
        if pv_g is not None:
          rg = rg / np.maximum(pv_g[(np.arange(t0, t0 + hv) - N) % p1], 0.05)
        rg_l.append(rg)
      mlog = lambda X: sp * np.expm1(np.clip(X, 0.0, gc))
      cf.append(mlog((pu_g + sf_g)[None, :] + _calib(rg_l, msk_a, vow, He, si_g, bool(per), tr_g, pvg, Gt)))
      cs.append(_eval_loo(vos, vow, pgv, rg_l, msk_a, si_g, bool(per), pv_g, p1, N, yo, om, cap_o, Gt, mlog))
  if use_zi:
    cf.append(_zi(y_nnc, yo, om, per, He))
    scz, ctz = 0.0, 0
    for ow, t0 in zip(vow, vos):
      so, co = _score_q(_zi(y_nnc[:t0], yo[:t0], om[:t0], per, hv), yo[t0 : t0 + hv], om[t0 : t0 + hv], cap_o)
      scz += ow * so
      ctz += co
    cs.append(scz / max(sum(vow), 1e-12) if ctz > 0 else float("inf"))
  return _fin(sum(wi * qi for wi, qi in zip(_smw(cs, 0.06), cf)) if math.isfinite(float(np.min(cs))) else Q_add)
