import math
import numpy as np
from scipy.signal import lfilter

MAX_HIST = 8192
FIT_CAP = 2048
AR_CAP = 1024
SCALE_GUARD = 1e100
CONST_TOL = 1e-12
OUT_LIMIT = 1e308
QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
MAD_NORM = 1.4826
MAE_NORM = 1.2533
Z_PRIOR = np.array([-1.35, -0.84, -0.52, -0.25, 0.0, 0.25, 0.52, 0.84, 1.35], dtype=np.float64)
SPIKE_Z = 5.5
JUMP_AGREE = 0.40
ACF_THRESH = 0.42
RECENT_CYCLES = 8
RECENT_SEAS_W = 0.65
FOURIER_K = 3
HUBER_DELTA = 1.345
SES_GRID = (0.08, 0.25, 0.55, 0.85)
HOLT_GRID = ((0.25, 0.05, 0.90), (0.35, 0.08, 0.95), (0.50, 0.12, 0.85))
THETA_ALPHA = 0.25
THETA_WEIGHT = 0.50
THETA_DAMP_TAU = 180.0
AR_BASE_ALPHA = 0.15
AR_MAX_LAG = 8
AR_RIDGE = 4.0
AR_RADIUS_CAP = 0.96
INTERMITTENT_ZERO_FRAC = 0.30
ZERO_SES_ALPHA = 0.15
DEAD_PHASE_ZERO_FRAC = 0.92
CV_FOLDS = 2
CV_MAX_H = 240
CV_PRIOR_WEIGHT = 6.0
CV_SHARPNESS = 4.0
EMP_PRIOR_N = 15.0
VOL_ALPHA = 0.12
VOL_DECAY = 0.92
VOL_CLIP = (0.55, 2.20)
CAL_CLIP = (0.85, 2.10)
MODEL_DISP_W = 0.25


def _fmed(x):
  m = x.size
  if m <= 1: return float(x[0]) if m else 0.0
  k = m >> 1
  p = np.partition(x, k)
  return float(p[k]) if (m & 1) else 0.5 * (float(np.max(p[:k])) + float(p[k]))


def _rscale(x):
  if x.size <= 1: return 0.0
  ad = np.abs(x - _fmed(x))
  mad = _fmed(ad) * MAD_NORM
  if mad > 0.0: return 0.5 * (mad + np.mean(np.minimum(ad, 4.0 * mad)) * MAE_NORM)
  mae = float(np.mean(ad)) * MAE_NORM
  return mae if mae > 0.0 else float(np.std(x))


def _emp_q_scale(e, mfl):
  s = np.sort(e)
  p = QUANTILES * (s.size - 1)
  i = p.astype(np.intp)
  q = s[i] + (p - i) * (s[np.minimum(i + 1, s.size - 1)] - s[i])
  q -= q[4]
  q[4] = 0.0
  return q, max(_rscale(s), mfl)


def _cma(y, p):
  n = y.size
  if p <= 1 or n == 0: return y.copy()
  hw, we = p // 2, min(n, p)
  yp = np.r_[np.full(hw, np.mean(y[:we])), y, np.full(hw, np.mean(y[-we:]))]
  cs = np.r_[0.0, np.cumsum(yp)]
  if p & 1: return (cs[p : p + n] - cs[:n]) / p
  return 0.5 * ((cs[p : p + n] - cs[:n]) + (cs[p + 1 : p + 1 + n] - cs[1 : n + 1])) / p


def _parse_periods(m, freq, n):
  s = "" if freq is None else str(freq).strip().upper().split("-", 1)[0]
  i = 0
  while i < len(s) and (s[i].isdigit() or s[i] == "."): i += 1
  try: k = float(s[:i]) if i else 1.0
  except ValueError: k = 1.0
  k = k if (np.isfinite(k) and k > 0.0) else 1.0
  u, cs, pa = s[i:], ([m] if m >= 2 else []), 0.0
  ad = lambda tot: int(round(tot / k)) if abs(round(tot / k) * k - tot) < 1e-4 else 0
  if u == "S" or u.startswith("SEC"):
    cs.extend(v for sc in (86400.0, 3600.0, 60.0) for v in (ad(sc),) if v >= 2 and (sc >= 3600.0 or n < int(7200.0 / k)))
  elif u == "T" or u.startswith("MIN"):
    dv, hv = ad(1440.0), ad(60.0)
    if dv >= 2: cs.extend([dv, 7 * dv])
    if hv >= 2 and n < 2 * max(dv, 2): cs.append(hv)
  elif u.startswith("H"):
    dv = ad(24.0)
    if dv >= 2: cs.extend([dv, 7 * dv])
    pa = 8766.0 / k
  elif abs(k - 1.0) < 1e-6:
    for pfx, p0, a0 in (("D", 7, 365.25), ("B", 5, 260.89), ("W", 52, 52.1786), ("Q", 4, 0.0)):
      if u.startswith(pfx): cs.append(p0); pa = a0
    if u in ("M", "MS", "ME") or u.startswith("MON"): cs.append(12)
  if m in (24, 48, 72, 96, 144, 288): cs.append(7 * m)
  elif m in (168, 336, 504, 672, 1008, 2016): cs.append(m // 7)
  elif m in (365, 366): cs.append(7); pa = pa or 365.25
  uq = list(dict.fromkeys(p for p in cs if 2 <= p <= min(n - 2, 2500) and not (p in (365, 366) and pa > 0.0)))
  tc = sorted(p for p in uq if 2 * p <= n)
  return (tc[0], (tc[-1] if len(tc) > 1 else 1), pa) if tc else ((uq[0] if uq else 1), 1, pa)


def _detect_fft_period(y):
  ys = y[-min(y.size, FIT_CAP) :]
  n = ys.size
  if n < 24: return 1
  t = np.linspace(-1.0, 1.0, n)
  r = ys - np.mean(ys)
  r = r - (np.dot(t, r) / max(float(np.dot(t, t)), 1e-12)) * t
  if np.dot(r, r) <= 1e-20: return 1
  pmx = min(n // 3, 512)
  f = np.fft.rfft(r, n=1 << (2 * n - 1).bit_length())
  ac = np.fft.irfft(f * np.conj(f))[: pmx + 1]
  ac = ac / max(float(ac[0]), 1e-20) * (n / np.maximum(n - np.arange(ac.size), 1.0))
  pks = sorted((p for p in range(2, pmx) if ac[p] >= 0.25 and ac[p] > ac[p - 1] and ac[p] >= ac[p + 1]), key=lambda p: float(ac[p]), reverse=True)
  for p in pks[:4]:
    if 2 * p <= pmx and ac[2 * p] < 0.60 * ACF_THRESH: continue
    d = ys - _cma(ys, p)
    d -= np.mean(d)
    den = float(np.dot(d, d))
    if den > 1e-20 and np.dot(d[:-p], d[p:]) / den * (n / (n - p)) >= ACF_THRESH: return p
  return 1


def _cycle_profile(y, p):
  n, c = y.size, y.size // p
  d = y - _cma(y, p)
  tail = d[n - c * p :]
  mat = tail.reshape(c, p)
  sa = np.median(mat, axis=0)
  sa -= np.mean(sa)
  if c >= RECENT_CYCLES:
    sr = np.median(mat[-max(4, min(RECENT_CYCLES, c // 2)) :], axis=0)
    prof = RECENT_SEAS_W * (sr - np.mean(sr)) + (1.0 - RECENT_SEAS_W) * sa
  else:
    prof = sa
  eb = float(np.mean(np.abs(tail)))
  if eb <= 1e-12: return np.zeros(p), 0.0
  ea = float(np.mean(np.abs(tail - np.tile(prof, c))))
  rn = math.sqrt(max(0.10, 1.0 - 1.15 / c))
  eta = float(np.clip((rn - ea / eb) / (0.35 * rn), 0.0, 1.0))
  return prof * eta, eta


def _impute_nans(yw, mask, ph, nonneg):
  if np.all(mask): return yw.copy()
  n = yw.size
  ia = np.arange(n, dtype=float)
  io, vo = ia[mask], yw[mask]
  yi = np.interp(ia, io, vo)
  if ph >= 2 and n >= 2 * ph and vo.size >= int(1.4 * ph):
    sh = _cycle_profile(yi, ph)[0][(np.arange(n) - n) % ph]
    do = vo - sh[mask]
    da = np.interp(ia, io, do)
    if not mask[-1]: da[int(io[-1]) + 1 :] = _fmed(do[-min(5, do.size) :])
    yi[~mask] = da[~mask] + sh[~mask]
  return np.maximum(yi, 0.0) if nonneg else yi


def _clean_spikes(y, ph, zf):
  n = y.size
  if n < 7: return y.copy()
  if zf > 0.25:
    pos = y[y > 0.0]
    if pos.size >= 10:
      cap = 50.0 * float(np.percentile(pos, 98))
      if cap > 0.0: return np.minimum(y, cap)
    return y.copy()
  sh = _cycle_profile(y, ph)[0][(np.arange(n) - n) % ph] if (ph >= 2 and n >= 3 * ph) else None
  ya = y - sh if sh is not None else y
  loc = np.empty(n)
  loc[2 : n - 2] = np.partition(np.vstack([ya[:-4], ya[1:-3], ya[2:-2], ya[3:-1], ya[4:]]), 2, axis=0)[2]
  loc[0], loc[1], loc[n - 2], loc[n - 1] = _fmed(ya[:3]), _fmed(ya[:4]), _fmed(ya[-4:]), _fmed(ya[-3:])
  res = ya - loc
  sc = _rscale(res)
  if sc <= 1e-12 * max(1.0, _rscale(ya)): return y.copy()
  th, ar = SPIKE_Z * sc, np.abs(res)
  cand = ar > th
  if not np.any(cand): return y.copy()
  ad = np.abs(np.diff(ya))
  sp = cand & (np.minimum(np.r_[np.inf, ad], np.r_[ad, np.inf]) >= JUMP_AGREE * ar)
  if not np.any(sp): return y.copy()
  yo = y.copy()
  cl = loc[sp] + np.sign(res[sp]) * th
  yo[sp] = cl + sh[sp] if sh is not None else cl
  return yo


def _huber_ridge(X, y, ridge_n, n_iter=3):
  n, d = X.shape
  bw = np.linspace(0.6, 1.0, n)
  w, beta = bw, np.zeros(d)
  for it in range(n_iter):
    wx = X * w[:, None]
    xtwx = X.T @ wx
    dg = np.diag(xtwx)
    md = float(np.mean(dg)) if d else 1.0
    A = xtwx + np.diag((ridge_n / max(n, 1)) * np.maximum(dg, 0.1 * max(md, 1e-12)) + 1e-10)
    b = wx.T @ y
    try: beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError: beta = np.linalg.lstsq(A, b, rcond=None)[0]
    if it + 1 == n_iter: break
    res = y - X @ beta
    s = _rscale(res)
    if s <= 1e-12: break
    c = (0.85 if it == n_iter - 2 else HUBER_DELTA) * s
    ar = np.abs(res)
    w = bw * np.where(ar <= c, 1.0, c / np.maximum(ar, c))
  return beta


def _extract_seasonality(y, H, pb, pm, pa, F_h, F_f):
  n = y.size
  sh, sf, pact = np.zeros(n), np.zeros(H), 1
  hi, fi = np.arange(n), np.arange(H)
  if pb >= 2 and n >= 2 * pb:
    pr, eb = _cycle_profile(y, pb)
    if eb > 0.0:
      sh += pr[(hi - n) % pb]; sf += pr[fi % pb]; pact = pb
    if pm > pb and n >= 2 * pm:
      prm, em = _cycle_profile(y - sh, pm)
      if em > 0.0:
        sh += prm[(hi - n) % pm]; sf += prm[fi % pm]; pact = pm
  if F_h is not None and pa >= 10.0 and n >= int(1.30 * pa):
    yr = y - sh
    da = yr - _cma(yr, min(n // 2, max(7, int(round(pa)))))
    cf = _huber_ridge(F_h, da, 6.0, 3)
    fh = F_h @ cf
    eb, ea = float(np.mean(np.abs(da))), float(np.mean(np.abs(da - fh)))
    if eb > 1e-12 and ea < 0.94 * eb:
      eta = float(np.clip((0.96 - ea / eb) / 0.25, 0.0, 1.0))
      sh += eta * fh; sf += eta * (F_f @ cf)
  return sh, sf, pact


def _ets_filter(x, a, b, phi, l0):
  u = x - l0
  if u.size < 2 or b <= 0.0:
    return l0 + lfilter(np.array([a]), np.array([1.0, a - 1.0]), u), np.zeros_like(u)
  oa, ob = 1.0 - a, 1.0 - b
  es = lfilter(np.array([a, -a * ob * phi]), np.array([1.0, -(oa + phi * (1.0 - a * b)), oa * phi]), u)
  sl = np.empty_like(es)
  sl[:-1] = ((es[1:] - a * u[1:]) / oa - es[:-1]) / phi
  sl[-1] = b * (es[-1] - es[-2]) + ob * phi * sl[-2]
  return l0 + es, sl


def _eval_ets(yd, H, cfgs):
  n = yd.size
  l0, t0 = _fmed(yd[: min(n, 8)]), min(n // 5, 16)
  lags = [L for L in dict.fromkeys((1, min(4, H), min(16, H), min(64, H))) if L >= 1 and n - L - t0 >= 4] or ([1] if n >= 3 else [])
  st_h = np.arange(1, H + 1, dtype=float)
  prs, scs = [], []
  for a, b, phi in cfgs:
    el, sl = _ets_filter(yd, a, b, phi, l0)
    es = []
    for L in lags:
      end = n - L
      st = max(min(t0, max(0, end - 2)), end - 768)
      if end > st:
        dL = float(L) if phi >= 0.9999 else phi * (1.0 - phi ** L) / (1.0 - phi)
        es.append(np.mean(np.abs(yd[st + L : n] - (el[st:end] + sl[st:end] * dL))))
    scs.append(float(np.mean(es)) if es else 1.0)
    dh = st_h if phi >= 0.9999 else phi * (1.0 - np.power(phi, st_h)) / (1.0 - phi)
    prs.append(el[-1] + sl[-1] * dh)
  sa = np.asarray(scs)
  w = np.exp(-4.0 * np.minimum(sa / max(float(np.min(sa)), 1e-12) - 1.0, 10.0))
  w /= np.sum(w)
  pm = w @ np.vstack(prs)
  ae, be, pe = [float(v) for v in (w @ np.asarray(cfgs))]
  el_m, sl_m = _ets_filter(yd, ae, be, pe, l0)
  if n > t0 + 6:
    stm = max(t0, n - 513)
    r1 = yd[stm + 1 : n] - (el_m[stm : n - 1] + sl_m[stm : n - 1] * pe)
    pm = pm + _fmed(r1) * (0.70 * r1.size / (r1.size + 16.0))
  return pm, el_m, (ae, be, pe)


def _fit_ar(yd, H, pb, pm):
  n = yd.size
  bh, _ = _ets_filter(yd, AR_BASE_ALPHA, 0.0, 1.0, _fmed(yd[: min(n, 8)]))
  u, bl = yd - bh, float(bh[-1])
  ms = min(AR_MAX_LAG, n // 4)
  if ms < 1 or n < 16: return np.full(H, bl), u, 0.0
  lags = sorted(set(range(1, ms + 1)) | {ps for ps in (pb, 2 * pb, pm) if 2 <= ps <= n // 3})
  ml = lags[-1]
  if n - ml < max(14, 2 * len(lags)):
    lags, ml = list(range(1, ms + 1)), ms
    if n - ml < 10: return np.full(H, bl), u, 0.0
  st = max(ml, n - AR_CAP)
  cf = _huber_ridge(np.column_stack([u[st - L : n - L] for L in lags]), u[st:n], AR_RIDGE, 3)
  l1 = float(np.sum(np.abs(cf)))
  if l1 > AR_RADIUS_CAP: cf *= AR_RADIUS_CAP / l1
  buf = u[n - ml :].tolist()
  prs = [(float(c), -int(L)) for c, L in zip(cf, lags) if abs(float(c)) > 1e-9]
  for _ in range(H):
    acc = 0.0
    for cv, nl in prs: acc += cv * buf[nl]
    buf.append(acc)
  den = float(np.dot(u[:-1], u[:-1]))
  rho1 = float(np.clip(np.dot(u[:-1], u[1:]) / den, 0.0, 0.92)) if den > 1e-16 else 0.0
  return bl + np.asarray(buf[ml:]), u, rho1


def _hurdle_q(yr, om, yc, H, pact):
  n, ov = yc.size, (yr[om] if np.any(om) else yc)
  ov_p = ov[ov > 0.0]
  ps = np.sort(ov_p)
  iz = (np.where(om, yr, yc) <= 1e-9 * max(1.0, _fmed(ps) if ps.size else 1.0)).astype(float)
  pr = float(np.clip(_ets_filter(iz, ZERO_SES_ALPHA, 0.0, 1.0, float(np.mean(iz[:12])))[0][-1], 0.0, 1.0))
  if pact >= 2 and n >= 2 * pact:
    cz = n // pact
    zp = np.mean(iz[n - cz * pact :].reshape(cz, pact), axis=0)
    zm, sh = float(np.mean(zp)), cz / (cz + 2.0)
    p0 = np.clip((sh * zp + (1.0 - sh) * zm + pr - zm)[np.arange(H) % pact], 0.0, 1.0)
  else:
    p0 = np.full(H, pr)
  qh = np.zeros((9, H))
  if ps.size:
    prat = float(np.clip(_ets_filter(ov_p, ZERO_SES_ALPHA, 0.0, 1.0, _fmed(ov_p[:6]))[0][-1] / max(float(np.mean(ps)), 1e-12), 0.45, 2.20))
    um = np.clip((QUANTILES[:, None] - p0[None, :]) / np.maximum(1.0 - p0[None, :], 1e-6), 0.0, 1.0)
    qh = np.where(QUANTILES[:, None] > p0[None, :], np.interp(um * (ps.size - 1), np.arange(ps.size, dtype=float), ps) * prat, 0.0)
    qh[5:] = qh[4:5] + (qh[5:] - qh[4:5]) * (1.0 + 0.12 * np.log1p(np.arange(H, dtype=float) / 8.0))[None, :]
  return p0, qh


def _fit_candidates(yc, yr, om, H, pb, pm, pa, psn, has_sn, u_log, u_hur, nonneg, F_h, F_f, need_aux=False):
  n = yc.size
  sh, sf, pact = _extract_seasonality(yc, H, pb, pm, pa, F_h, F_f)
  yd = yc - sh
  p_ses, _, ep_s = _eval_ets(yd, H, tuple((a, 0.0, 1.0) for a in SES_GRID))
  p_holt, _, ep_h = _eval_ets(yd, H, HOLT_GRID)

  wt = min(n, max(24, 4 * max(pact, 1), 2 * min(H, 180)))
  yt = yd[-wt:]
  ym = _fmed(yt)
  bt = _huber_ridge(np.column_stack([np.ones(wt), np.linspace(-1.0, 0.0, wt)]), yt - ym, 0.02, 3)
  ae, sl_t = ym + float(bt[0]), float(bt[1]) / max(wt - 1, 1)
  rl = yt - (ae + sl_t * np.arange(-(wt - 1), 1, dtype=float))
  rs, _ = _ets_filter(rl, THETA_ALPHA, 0.0, 1.0, _fmed(rl[: min(wt, 6)]))
  p_th = math.exp(-1.0 / THETA_DAMP_TAU)
  eff_s = p_th * (1.0 - np.power(p_th, np.arange(1, H + 1, dtype=float))) / (1.0 - p_th)
  pred_th = (ae + float(rs[-1]) + THETA_WEIGHT * sl_t * eff_s) + sf

  p_ar, u_ar, rho1 = _fit_ar(yd, H, pb, pm)
  p_cyc = pm if (pm >= 2 and n >= 3 * pm) else (pb if (pb >= 2 and n >= 2 * pb) else 1)
  if p_cyc >= 2:
    kc = min(7, n // p_cyc)
    cm = yc[n - kc * p_cyc :].reshape(kc, p_cyc)
    cmed = np.median(cm, axis=1, keepdims=True)
    ss = np.median(cm - cmed, axis=0)
    ss -= np.mean(ss)
    wl = min(n, max(6, pb if pb >= 2 else 8))
    lvl = 0.5 * float(cmed[-1, 0]) + 0.5 * _fmed(yc[-wl:] - ss[(np.arange(n - wl, n) - n) % p_cyc])
    pred_sm = lvl + ss[np.arange(H) % p_cyc]
  else:
    pred_sm = np.full(H, _fmed(yc[-min(n, 8) :]))

  rows = [p_ses + sf, p_holt + sf, pred_th, p_ar + sf, pred_sm]
  priors = [1.0, 0.85, 1.0, 0.95, 0.90]
  if has_sn:
    ps = psn if (psn >= 2 and n >= psn) else (p_cyc if (p_cyc >= 2 and n >= p_cyc) else 1)
    rows.append(yc[n - ps :][np.arange(H) % ps] if ps >= 2 else np.full(H, _fmed(yc[-min(n, 4) :])))
    priors.append(0.80)

  log_info = None
  if u_log:
    pos = yc[yc > 0.0]
    cs = max(0.10 * (_fmed(pos) if pos.size else 1.0), 1e-6)
    z = np.log(np.maximum(yc, 0.0) + cs)
    zsh, zsf, _ = _extract_seasonality(z, H, pb, pm, pa, F_h, F_f)
    pzs, z_ell, _ = _eval_ets(z - zsh, H, ((0.15, 0.0, 1.0), (0.45, 0.0, 1.0), (0.30, 0.06, 0.90)))
    zcap = min(650.0, float(np.max(z)) + 0.80)
    rows.append(np.maximum(0.0, np.exp(np.minimum(pzs + zsf, zcap)) - cs))
    priors.append(0.85)
    if need_aux: log_info = (z, zsh, z_ell, cs, zcap)

  hur_info = None
  if u_hur:
    p0f, qh = _hurdle_q(yr, om, yc, H, pact)
    rows.append(qh[4])
    priors.append(1.05)
    if need_aux: hur_info = (p0f, qh)

  cands = np.maximum(np.vstack(rows), 0.0) if nonneg else np.vstack(rows)
  pw = np.asarray(priors)
  if not need_aux: return cands, pw, None
  return cands, pw, (sh, yd, ep_s, ep_h, u_ar, rho1, pact, hur_info, log_info)


def _combine(cands, w):
  o = np.argsort(cands, axis=0)
  sm = np.take_along_axis(cands, o, axis=0)
  idx = np.argmax(np.cumsum(w[o], axis=0) >= 0.50, axis=0)
  return 0.45 * (w @ cands) + 0.55 * sm[idx, np.arange(cands.shape[1])]


def _multi_horizon_offsets(yr, om, etr, str_, sh, u_ar, arg, rho1, ae, be, pe, H, mfl):
  n = yr.size
  if H == 1:
    ve = np.ones(1)
  else:
    j = np.arange(1, H, dtype=float)
    dj = j if pe >= 0.9999 else pe * (1.0 - np.power(pe, j)) / (1.0 - pe)
    ve = np.r_[1.0, 1.0 + np.cumsum((ae * (1.0 + be * dj)) ** 2)]
  t0 = min(n // 5, 24)
  gL, offs, scs = [], [], []
  for L in (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 900):
    if L > H or (n - t0 - L) < 8: break
    st = max(t0, n - L - AR_CAP)
    if np.sum(om[st + L : n]) < 6: st = t0
    ms = om[st + L : n]
    if np.sum(ms) < 6: continue
    dL = float(L) if pe >= 0.9999 else pe * (1.0 - pe ** L) / (1.0 - pe)
    art = (arg * (rho1 ** (L - 1))) * u_ar[st : n - L] if arg > 0.0 else 0.0
    eL = yr[st + L : n][ms] - (etr[st : n - L] + str_[st : n - L] * dL + art + sh[st + L : n])[ms]
    eq, sL = _emp_q_scale(eL, mfl)
    ne = eL.size / max(1.0, 0.5 * L)
    we = ne / (ne + EMP_PRIOR_N)
    qL = we * eq + (1.0 - we) * (sL * Z_PRIOR)
    qL[4] = 0.0
    gL.append(L); offs.append(qL); scs.append(sL)
  if not gL:
    dy = np.diff(yr[om]) if np.sum(om) >= 2 else yr[om]
    s1 = max(_rscale(dy) / 1.2 if dy.size >= 3 else 0.0, (0.55 * float(np.mean(np.abs(dy))) * MAE_NORM if dy.size else 0.0), mfl)
    return Z_PRIOR[:, None] * (s1 * np.sqrt(1.0 + 0.45 * (ve - 1.0)))[None, :], s1
  s1, Lm, oa = scs[0], gL[-1], np.asarray(offs)
  gx, hx = np.asarray(gL, dtype=float), np.arange(1, H + 1, dtype=float)
  bo = np.vstack([np.interp(hx, gx, oa[:, k]) for k in range(9)])
  if Lm < H:
    sm, vm = max(scs[-1], s1), ve[Lm - 1]
    gr = float(np.clip(((sm / max(s1, 1e-12)) ** 2 - 1.0) / (vm - 1.0), 0.03, 1.0)) if (Lm >= 4 and vm > 1.15) else 0.35
    gam = (Lm / (Lm + 12.0)) * gr + (12.0 / (Lm + 12.0)) * 0.35
    gf = np.sqrt(np.maximum(1.0, (1.0 + gam * (ve[Lm:] - 1.0)) / max(1.0 + gam * (vm - 1.0), 1e-12)))
    fd = Lm / (Lm + 0.5 * (hx[Lm:] - Lm))
    bo[:, Lm:] = gf[None, :] * (fd[None, :] * bo[:, Lm - 1 : Lm] + (1.0 - fd)[None, :] * (sm * Z_PRIOR)[:, None])
  bo[5:] = np.maximum.accumulate(np.maximum(bo[5:], 0.0), axis=1)
  bo[:4] = -np.maximum.accumulate(np.maximum(-bo[:4], 0.0), axis=1)
  bo[4] = 0.0
  return np.sort(bo, axis=0), s1


def predict(y, H, m, freq):
  H = int(H)
  if H <= 0: return np.zeros((9, 0), dtype=np.float64)
  ya = np.asarray(y, dtype=np.float64).ravel()
  if ya.size > MAX_HIST:
    tl = ya[-MAX_HIST:]
    ya = tl if np.any(np.isfinite(tl)) else ya[np.isfinite(ya)][-MAX_HIST:]
  try:
    mf = float(m) if m is not None else 1.0
    mi = int(round(mf)) if (np.isfinite(mf) and mf >= 1.0) else 1
  except (TypeError, ValueError):
    mi = 1

  fm = np.isfinite(ya)
  nf = int(np.sum(fm))
  if nf == 0: return np.zeros((9, H), dtype=np.float64)
  if nf == 1:
    v = float(np.clip(ya[fm][0], -OUT_LIMIT, OUT_LIMIT))
    if v == 0.0: return np.zeros((9, H), dtype=np.float64)
    sp = 0.02 * abs(v) * np.sqrt(1.0 + 0.1 * np.arange(H, dtype=float))
    q1 = v + Z_PRIOR[:, None] * sp[None, :]
    return np.asarray(np.clip(np.maximum(q1, 0.0) if v > 0.0 else q1, -OUT_LIMIT, OUT_LIMIT), dtype=np.float64)

  yw = ya[int(np.argmax(fm)) :].copy()
  om = np.isfinite(yw)
  ov = yw[om]
  nz = np.abs(ov[ov != 0.0])
  if nz.size == 0: return np.zeros((9, H), dtype=np.float64)
  ref_m = float(np.percentile(nz, 85)) if nz.size >= 4 else float(np.max(nz))
  psc = ref_m if (ref_m > SCALE_GUARD or ref_m < (1.0 / SCALE_GUARD)) else 1.0
  if nz.size >= 5 and np.max(nz) > 1e9 * ref_m:
    cp_raw = min(1e9 * ref_m, OUT_LIMIT)
    yw[om] = np.clip(ov, -cp_raw, cp_raw)
  if psc != 1.0: yw /= psc
  ov = yw[om]

  mno, mxo = float(np.min(ov)), float(np.max(ov))
  span = mxo - mno
  lim = OUT_LIMIT / psc if psc > 1.0 else OUT_LIMIT
  if span <= CONST_TOL * max(1.0, float(np.max(np.abs(ov)))):
    return np.full((9, H), float(np.clip(_fmed(ov), -lim, lim)) * psc, dtype=np.float64)

  p10, p50, p90 = [float(v) for v in np.percentile(ov, [10, 50, 90])]
  fb = float(np.clip(p50, -lim, lim)) * psc
  zf = float(np.mean(ov <= 1e-11 * max(1.0, p90))) if mno >= 0.0 else 0.0
  is_cnt = psc == 1.0 and 0.0 <= mno <= 5.0 and mxo < 1e8 and bool(np.all(ov == np.floor(ov)))
  nonneg = (mno >= 0.0) and (zf > 0.005 or is_cnt or (p90 - p50) > 1.80 * max(p50 - mno, 1e-12) or mno > 0.25 * max(p90, 1e-12))
  at_mx = int(np.sum(np.abs(ov - mxo) <= 1e-11 * max(1.0, abs(mxo))))
  ucap = mxo if (ov.size >= 25 and at_mx >= max(3, int(0.025 * ov.size)) and (mxo - p50) < 0.55 * max(p50 - p10, 1e-12)) else None

  n = yw.size
  pb, pm, pa = _parse_periods(mi, freq, n)
  yi = _impute_nans(yw, om, pm if pm >= 2 else pb, nonneg)
  if pb == 1 and n >= 24:
    pf = _detect_fft_period(yi)
    if pf >= 2: pb = pf
  yc = _clean_spikes(yi, pb, zf)
  if nonneg: yc = np.maximum(yc, 0.0)

  psn = mi if (mi >= 2 and n >= mi) else (pm if pm >= 2 else pb)
  has_sn = psn >= 2
  u_log = nonneg and zf < INTERMITTENT_ZERO_FRAC and n >= max(24, 2 * max(pb, 1)) and ((p90 - p50) > 1.35 * max(p50 - p10, 1e-12) or (p10 > 0.0 and p90 > 2.6 * p10))
  u_hur = nonneg and zf >= INTERMITTENT_ZERO_FRAC
  if pa >= 10.0 and n >= int(1.30 * pa):
    ang = (2.0 * math.pi / pa) * np.outer(np.arange(n + H, dtype=float), np.arange(1, FOURIER_K + 1, dtype=float))
    F_all = np.hstack([np.sin(ang), np.cos(ang)])
  else:
    F_all = None

  cands, pw, aux = _fit_candidates(yc, yw, om, H, pb, pm, pa, psn, has_sn, u_log, u_hur, nonneg, (F_all[:n] if F_all is not None else None), (F_all[n : n + H] if F_all is not None else None), True)
  w = pw / np.sum(pw)
  oos_e, oos_l = [], []
  if n >= 14:
    he = min(H, CV_MAX_H, max(3, n // 6), max(1, n - 8))
    cmx, cmn = n - he, max(8, int(0.58 * n))
    cuts = [int(v) for v in np.unique(np.linspace(cmn, cmx, CV_FOLDS, dtype=int))] if cmx - cmn >= 4 else ([cmx] if cmx >= 8 else [])
    esum, cnt, recs = np.zeros(cands.shape[0]), 0, []
    for c in cuts:
      si = max(0, c - max(AR_CAP, 2 * max(pb, pm)))
      sc = yc[si:c]
      pbf, pmf, paf = _parse_periods(mi, freq, sc.size)
      if pbf == 1 and pb >= 2 and 2 * pb <= sc.size: pbf = pb
      fhs = F_all[si:c] if (F_all is not None and sc.size >= int(1.30 * pa)) else None
      cf, _, _ = _fit_candidates(sc, yw[si:c], om[si:c], he, pbf, pmf, paf, psn, has_sn, u_log, u_hur, nonneg, fhs, (F_all[c : c + he] if fhs is not None else None))
      tm = om[c : c + he]
      uo = bool(np.any(tm))
      tg = yw[c : c + he][tm] if uo else yc[c : c + he]
      esum += np.sum(np.abs((cf[:, tm] if uo else cf) - tg[None, :]), axis=1)
      cnt += tg.size
      if uo: recs.append((cf, tg, tm))
    if cnt > 0:
      mr = float(np.mean(esum)) / cnt
      rm = (esum + CV_PRIOR_WEIGHT * mr) / (cnt + CV_PRIOR_WEIGHT)
      w = pw * np.exp(-CV_SHARPNESS * np.minimum(rm / max(float(np.min(rm)), 1e-12) - 1.0, 10.0))
      w /= np.sum(w)
      for cf, tg, tm in recs:
        oos_e.append(np.abs(tg - _combine(cf, w)[tm]))
        oos_l.append(np.arange(1, he + 1, dtype=np.intp)[tm])

  sh, yd, ep_s, ep_h, u_ar, rho1, pact, hur_info, log_info = aux
  med = _combine(cands, w)
  if nonneg: med = np.maximum(med, 0.0)
  if u_hur and hur_info is not None: med = med * np.clip((0.68 - hur_info[0]) / 0.12, 0.0, 1.0)

  wh_e = float(w[1]) + 0.5 * float(w[2])
  ws_e = max(1e-6, 1.0 - wh_e)
  ws, wh = ws_e / (ws_e + wh_e), wh_e / (ws_e + wh_e)
  ae, be, pe = ws * ep_s[0] + wh * ep_h[0], wh * ep_h[1], ws + wh * ep_h[2]
  etr, str_ = _ets_filter(yd, ae, be, pe, _fmed(yd[: min(n, 8)]))
  mfl = 1e-6 * span
  bo, s1 = _multi_horizon_offsets(yw, om, etr, str_, sh, u_ar, float(w[3]) * rho1, rho1, ae, be, pe, H, mfl)

  rcal = 1.0
  if oos_e:
    ae_a, al_a = np.concatenate(oos_e), np.concatenate(oos_l)
    if ae_a.size >= 6:
      em = float(np.mean(0.5 * (bo[7, al_a - 1] - bo[1, al_a - 1]))) * 0.98
      if em > 1e-12:
        rr = float(np.clip(np.mean(ae_a) / em, CAL_CLIP[0], CAL_CLIP[1]))
        rcal = (ae_a.size * rr + 12.0) / (ae_a.size + 12.0)

  rvol = np.ones(H)
  if n >= 10:
    e1 = np.abs(yc[1:] - (etr[:-1] + str_[:-1] * pe + sh[1:]))
    em1 = float(np.mean(e1))
    if em1 > 1e-12:
      vew, _ = _ets_filter(e1, VOL_ALPHA, 0.0, 1.0, _fmed(e1[: min(e1.size, 8)]))
      vr = float(np.clip(vew[-1] / em1, VOL_CLIP[0], VOL_CLIP[1]))
      rvol = 1.0 + (vr - 1.0) * np.power(VOL_DECAY, np.arange(H, dtype=float))

  psc_h = np.ones(H)
  if pact >= 2 and n >= 3 * pact:
    cp = n // pact
    pmad = np.median(np.abs((yc - etr - sh)[n - cp * pact :]).reshape(cp, pact), axis=0)
    mm = float(np.mean(pmad))
    if mm > 1e-12: psc_h = np.clip((cp * (pmad / mm) + 4.0) / (cp + 4.0), 0.20, 2.40)[np.arange(H) % pact]

  so = bo * (rcal * rvol * psc_h)[None, :]
  mdisp = np.sum(w[:, None] * np.abs(cands - med[None, :]), axis=0)
  fo = np.sign(so) * np.hypot(so, (MODEL_DISP_W * mdisp)[None, :] * np.abs(Z_PRIOR)[:, None])
  fo[4] = 0.0
  qo = med[None, :] + fo

  if u_log and log_info is not None:
    wl = float(w[5 + (1 if has_sn else 0)])
    if wl > 0.05:
      z, zsh, z_ell, cs, zcap = log_info
      stz = max(1, n - AR_CAP)
      mz = om[stz:n]
      ez = z[stz:n][mz] - (z_ell[stz - 1 : n - 1][mz] + zsh[stz:n][mz])
      if ez.size >= 6:
        dz = (bo / max(s1, mfl)) * (max(_rscale(ez), 1e-6) * rcal * rvol)[None, :]
        ql = np.maximum(0.0, np.exp(np.minimum(np.log(np.maximum(med, 0.0) + cs)[None, :] + dz, zcap)) - cs)
        qo = (1.0 - wl) * qo + wl * ql
        qo[4] = med

  if u_hur and hur_info is not None:
    p0f, qh = hur_info
    whu = float(w[-1])
    if np.max(qh) > 0.0 and (whu > 0.10 or _fmed(p0f) >= 0.45):
      wb = float(np.clip(max(whu, float(np.mean(p0f)) - 0.15), 0.0, 1.0))
      qo = (1.0 - wb) * qo + wb * qh
    qo = qo * np.clip((QUANTILES[:, None] + 0.22 - p0f[None, :]) / 0.10, 0.0, 1.0)
    qo[4] = med

  qo[5:] = np.maximum(qo[5:], med[None, :])
  qo[:4] = np.minimum(qo[:4], med[None, :])

  if nonneg and pact >= 2 and n >= 3 * pact:
    cd = n // pact
    ym = yi[n - cd * pact :].reshape(cd, pact)
    dead = (np.mean(ym <= 1e-9 * max(1.0, p90), axis=0) >= DEAD_PHASE_ZERO_FRAC) & (np.percentile(ym, 95, axis=0) <= 0.02 * max(p90, 1e-12))
    if np.any(dead): qo[:, dead[np.arange(H) % pact]] = 0.0

  if ucap is not None: qo = np.minimum(qo, ucap)
  if nonneg: qo = np.maximum(qo, 0.0)
  out = np.clip(qo, -lim, lim) * psc
  bad = ~np.isfinite(out)
  if np.any(bad): out[bad] = fb
  out = np.clip(out, -OUT_LIMIT, OUT_LIMIT)
  if nonneg: out = np.maximum(out, 0.0)
  return np.asarray(np.sort(out, axis=0), dtype=np.float64)
