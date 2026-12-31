import math
import numpy as np
from scipy.signal import lfilter

med, qtl, clip, arange = np.median, np.quantile, np.clip, np.arange
zeros, full, abs_, max_, min_, where = np.zeros, np.full, np.abs, np.maximum, np.minimum, np.where
cat, fnz, rsz, interp = np.concatenate, np.flatnonzero, np.resize, np.interp
QUANTS = np.linspace(0.1, 0.9, 9)
T_PRIOR = np.array([-1.37, -0.854, -0.519, -0.248, 0.0, 0.248, 0.519, 0.854, 1.37])
MAD_K, IDR_K, MEAN_K = 1.4826, 2.5631, 1.2533
MAX_N, TAIL_N, AR_FIT = 8192, 640, 640
SPIKE_Z = 6.0
ACF_M, ACF_EX = 0.04, 0.18
SEAS_PR, SEAS_GAM = 1.2, 0.22
FK, FLAM = 4, 5.0
SES_G = (0.03, 0.08, 0.18, 0.35, 0.6, 0.92)
HOLT_G = ((0.15, 0.02, 0.86), (0.28, 0.04, 0.92), (0.42, 0.08, 0.95), (0.62, 0.12, 0.9), (0.8, 0.15, 0.96))
TH_PHI, DAMP_S, DAMP_H = 0.985, 35.0, 300.0
AR_LAM, AR_CAP = 0.12, 0.98
PRIOR_W = np.array([0.24, 0.22, 0.20, 0.22, 0.12])
SOFT_ETA, HOLD_N = 2.5, 12.0
VOL_A, VOL_REV, PH_PR = 0.05, 0.97, 6.0
Q_N, EP_W = 15.0, 0.30
KAPPA_G = (0.74, 0.88, 0.96, 1.04, 1.16, 1.30)
HURD_Z, HURD_A = 0.20, 0.08
FREQ_MAP = {"s": ((3600, 86400), 0), "t": ((1440, 10080), 0), "h": ((24, 168), 8766),
 "d": ((7,), 365.25), "b": ((5, 21), 252), "w": ((52,), 52.1775), "m": ((12,), 0), "q": ((4,), 0)}

def _cf(v, H): return full((9, H), float(clip(v, -1e300, 1e300)), dtype=np.float64)
def _ewma(x, a, x0): return x0 + lfilter([a], [1.0, a - 1.0], x - x0)
def _mad(x): return med(abs_(x)) * MAD_K
def _gsum(p, k): return p * (1.0 - p ** k) / max(1.0 - p, 1e-6)
def _pcap(H): return float(clip(1.0 - (1.0 + H / DAMP_H) / DAMP_S, 0.80, 0.97))
def _pin(d): q = QUANTS[:, None]; return float(max_(q * d, (q - 1.0) * d).mean())
def _gl(d): return math.sqrt(max(float(abs_(d[4]).mean()), 1e-9) * max(_pin(d), 1e-9))
def _sh1(a, v0): r = np.empty(len(a)); r[0], r[1:] = v0, a[:-1]; return r
def _rsc(x, fl=1e-6):
 q1, m, q9 = qtl(x, (0.1, 0.5, 0.9)); ad = abs_(x - m); s = max(med(ad) * MAD_K, (q9 - q1) / IDR_K)
 return float(max(s, 0.35 * med(ad[ad > fl]) if (s <= fl and (ad > fl).any()) else fl, fl))
def _corr(a, b):
 a, b = a - a.mean(), b - b.mean(); d = float((a @ a) * (b @ b)) ** 0.5
 return float(a @ b) / d if d > 1e-15 else 0.0
def _cma(x, p):
 if p < 2 or len(x) < p + 2: return full(len(x), med(x))
 c = cat(([0.0], np.cumsum(np.pad(x, p // 2, mode="edge"))))
 return (c[p:] - c[:-p]) / p if p & 1 else 0.5 * (c[p:-1] - c[:-p - 1] + c[p + 1:] - c[1:-p]) / p
def _acfu(u, p):
 v = u[p // 2:len(u) - p // 2] if len(u) >= 3 * p else u
 return _corr(v[:-p], v[p:]) if len(v) > p + 2 else 0.0
def _rseas(x, p):
 n, K = len(x), len(x) // max(p, 1)
 if p < 2 or K < 2: return zeros(n)
 s = med((x - _cma(x, p))[n - K * p:].reshape(K, p), 0); return (s - s.mean())[(arange(n) - n) % p]
def _imp(y, obs, m):
 if obs.all(): return y.copy()
 ix = arange(len(y), dtype=float); vi, vv = ix[obs], y[obs]; yl = interp(ix, vi, vv)
 if m >= 2 and len(vv) >= 2 * m: sa = _rseas(yl, m); yl = interp(ix, vi, vv - sa[obs]) + sa
 return yl
def _per(z, m, freq, H):
 n, cs = len(z), ([m] if m > 1 else [])
 s = (freq if isinstance(freq, str) else "").split("-")[0].strip().lower()
 i = 0
 while i < len(s) and (s[i].isdigit() or s[i] == "."): i += 1
 try: ml = float(s[:i]); ml = ml if ml > 0 and math.isfinite(ml) else 1.0
 except Exception: ml = 1.0
 u = s[i:].strip()
 raw, fp0 = FREQ_MAP.get("t" if (u == "t" or u.startswith("min")) else u[:1], ((), 0))
 fp = fp0 / ml
 for rp in raw:
  pi = int(round(rp / ml))
  if pi >= 2 and abs(rp / ml - pi) <= 0.05 * pi and pi not in cs: cs.append(pi)
 sc = [(p, r) for p in cs if 2 <= p <= n // 2 for r in (_acfu(z - _cma(z, p), p),) if r >= (ACF_M if p == m else ACF_EX)]
 sc = [(p, r) for p, r in sc if p == m or not any(q > p and q % p == 0 and n >= 8 * q for q, _ in sc)]
 sc.sort(key=lambda x: (x[0] != m, -x[1])); ps = sorted(p for p, _ in sc[:2])
 pm, pfi, fb = (m if m in ps else (ps[0] if ps else 0)), int(round(fp)), None
 if pfi >= 20 and n >= int(1.4 * pfi) and all(abs(p - fp) > 0.05 * fp for p in ps) and _acfu(z - _cma(z, pfi), pfi) >= ACF_EX:
  ag = (2 * math.pi / fp) * arange(n + H)[:, None] * arange(1, (FK if n >= 2 * pfi else 2) + 1)
  fb = np.hstack((np.sin(ag), np.cos(ag)))
 return ps, pm, m, fp, fb
def _dsp(z, ph):
 r = z - _rseas(z, ph); rp = np.pad(r, 2, mode="edge")
 d = r - np.partition(np.vstack([rp[k:len(r) + k] for k in range(5)]), 2, axis=0)[2]
 sc, ad, sg = _rsc(d, 1e-4), abs_(d), np.sign(d)
 f = lambda k: z - d + where(ad > k * sc, sg * (k * sc + sc * np.log1p(max_(ad / sc - k, 0.0))), d)
 return f(SPIKE_Z), f(3 * SPIKE_Z)
def _rdg(A, b, l):
 M = A + l * np.eye(len(A))
 try: return np.linalg.solve(M, b)
 except Exception: return np.linalg.lstsq(M, b, rcond=1e-6)[0]
def _seas(z, H, ctx, zo):
 ps, _, _, fp, fb = ctx
 n, rem, sh, sf, pfi = len(z), z.copy(), zeros(len(z)), zeros(H), int(round(fp))
 if fb is not None and n >= pfi + 4:
  B = fb[:n]; cf = _rdg(B.T @ B, B.T @ (rem - _cma(rem, pfi)), FLAM * (1 if n >= 2 * pfi else 3))
  fh = B @ cf; sh += fh; sf += fb[n:n + H] @ cf; rem -= fh
 for ip, p in enumerate(ps):
  if p < 2 or n < 2 * p: continue
  cm = _cma(rem, p); u, K = rem - cm, n // p; rp = _acfu(u, p); re = clip(rp - 0.02, 0.0, 0.98)
  ws = max(0.2 if (ip == 0 and rp >= ACF_M) else 0.0, K * re / (K * re + SEAS_PR * (1 - re)))
  if ws <= 1e-4: continue
  st, lv, U = n - K * p, 1.0, u[n - K * p:].reshape(K, p)
  if zo and ip == 0 and K >= 3 and cm.min() > 0.25:
   lv0 = max_(cm, 0.25 * med(cm)); U1 = (u / lv0)[st:].reshape(K, p) * lv0[-1]
   if abs_(U1 - med(U1, 0)).mean() < 0.92 * abs_(U - med(U, 0)).mean(): U, lv = U1, lv0 / lv0[-1]
  pg = med(U, 0) if K >= 3 else U.mean(0); pg -= pg.mean(); mu = _mad(U - pg)
  D = (clip(U, pg - 3 * mu, pg + 3 * mu) if mu > 1e-12 else U) - pg
  if K <= 64:
   Sm, s = np.empty_like(D), zeros(p)
   for k in range(K): s += SEAS_GAM * (D[k] - s); Sm[k] = pg + s
  else: Sm = pg + lfilter([SEAS_GAM], [1.0, SEAS_GAM - 1.0], D, axis=0)
  Sm = ws * (Sm - Sm.mean(1, keepdims=True)); pfg = ws * pg
  ah = cat((pfg[(arange(st) - n) % p], pfg, Sm[:-1].ravel())) * lv
  sh += ah; sf += rsz(Sm[-1], H); rem -= ah
 return sh, sf
def _ses(d, H):
 dt, s0 = d[-min(len(d), TAIL_N):], med(d[:min(len(d), 8)])
 nt, b = len(dt), max(1, min(len(dt) // 4, 12))
 st, rw = med(dt[:min(nt, 8)]), np.linspace(0.5, 1.5, max(1, nt - b))
 ba = min(SES_G, key=lambda a: (rw * abs_(dt[b:] - _ewma(dt, a, st)[b - 1:-1])).mean()) if nt >= 3 else 0.35
 la = _ewma(d, ba, s0); return full(H, la[-1]), _sh1(la, s0), la, ba
def _herr(x, a, bp, phi, h0):
 ks = arange(1.0, len(x) + 1.0)
 return lfilter([1.0, -(1 + phi), phi], [1.0, -(1 + phi - a - phi * bp), phi * (1 - a)], x - (h0[0] + h0[1] * _gsum(phi, ks))), phi ** ks
def _holt(d, H):
 n, pc = len(d), _pcap(H)
 def hi(x):
  h = min(len(x), 12) // 2; b = clip((med(x[h:2 * h]) - med(x[:h])) / h, -0.5, 0.5) if h >= 3 else 0.0
  return med(x[:max(2, h)]) - 0.5 * h * b, b
 dt = d[-min(n, TAIL_N):]; nt, bn = len(dt), max(1, min(len(dt) // 4, 16))
 h0, rw = hi(dt), np.linspace(0.5, 1.5, nt - bn)
 a, bp, phi = min([(a, bp, min(pr, pc)) for a, bp, pr in HOLT_G], key=lambda p: (rw * abs_(_herr(dt, *p, h0)[0][bn:])).mean())
 hd = hi(d); e, pp = _herr(d, a, bp, phi, hd)
 la, ba = d - e + a * e, hd[1] * pp + lfilter([bp], [1.0, -phi], e)
 return la[-1] + ba[-1] * _gsum(phi, arange(1.0, H + 1.0)), d - e, la, ba, (a, bp, phi)
def _th(d, lv, a, H):
 pth, wl = min(TH_PHI, _pcap(H) + 0.015), min(len(d), max(48, 3 * H)); m1 = wl // 3
 b = (med(d[-m1:]) - med(d[-wl:-wl + m1])) / max(wl - m1, 1) if m1 >= 2 else 0.0
 return lv + 0.5 * b * ((1 - (1 - a) ** wl) / max(a, 1e-6) - 1 + np.cumsum(pth ** arange(float(H))))
def _ar(d, H, ps):
 n = len(d); a0, b0 = min(0.05, 2.0 / max(ps[-1] if ps else 24, 24)), med(d[:min(n, 24)])
 bt = _ewma(d, a0, b0); r, yh = d - bt, _sh1(bt, b0)
 cs = [1, 2, 3, 4, 6, 12] + [p + j for p in ps for j in (-1, 0, 1)] + [2 * p for p in ps]
 lags = sorted({L for L in cs if 1 <= L <= min(n // 3, 750)})
 if not lags or min(n - lags[-1], AR_FIT) < len(lags) + 6: return full(H, bt[-1]), yh
 lm, mf = lags[-1], min(n - lags[-1], AR_FIT)
 X, yt = np.column_stack([r[n - mf - L:n - L] for L in lags]), r[n - mf:]; vy = max((yt * yt).mean(), 1e-10)
 w = _rdg(X.T @ X, X.T @ yt, AR_LAM * mf * vy + 1e-6); e = yt - X @ w
 wt = 1.0 / max_(abs_(e), 0.3 * max(_mad(e), 1e-6)); Xw = X * wt[:, None]
 w = _rdg(Xw.T @ X, Xw.T @ yt, AR_LAM * wt.sum() * vy + 1e-6); l1 = abs_(w).sum()
 if l1 > AR_CAP: w *= AR_CAP / l1
 rhs, M = zeros(H), min(lm, H - 1); ap = zeros(M + 1); ap[0] = 1.0
 for L, v in zip(lags, w):
  if abs(v) <= 1e-9: continue
  yh[L:] += v * r[:-L]; k = min(L, H); rhs[:k] += v * r[n - L:n - L + k]
  if L <= M: ap[L] = -v
 return bt[-1] + lfilter([1.0], ap, rhs), yh
def _anc(z, sf, ls, ctx, H):
 ps, _, mi, _, _ = ctx; pb = ps[-1] if ps else (mi if 2 <= mi <= len(z) else 0)
 if pb < 2 or len(z) < pb: return full(H, med(z[-min(len(z), max(3, min(16, H))):]))
 rl, sr = z[-pb:] - ls[-pb:], rsz(sf, pb); mr = _mad(rl - sr)
 if mr > 1e-12: rl = clip(rl, sr - 2.5 * mr, sr + 2.5 * mr)
 w = 0.72 if ps else 0.35; return ls[-1] + rsz(w * (rl - rl.mean()) + (1 - w) * (sr - sr.mean()), H)
def _fit5(z, H, ctx, zo):
 sh, sf = _seas(z, H, ctx, zo); d = z - sh
 fsa, yhs, ls, as_ = _ses(d, H); fho, yhh, lh, bh, hp = _holt(d, H); far, yha = _ar(d, H, ctx[0])
 pr = np.vstack((fsa + sf, fho + sf, _th(d, ls[-1], as_, H) + sf, far + sf, _anc(z, sf, ls, ctx, H)))
 return pr, (sh, yhs, yhh, yha, d, ls, lh, bh, as_, hp)
def _ofs(zev, obs, pr, st, wm, pm, H):
 n, (sh, yhs, yhh, yha, dg, ls, lh, bh, as_, (ah, bhp, ph)) = len(zev), st
 kg, yh = min(n - 1 - int(fnz(obs)[-1]), H), (wm[0] + wm[2] + wm[4]) * yhs + wm[1] * yhh + wm[3] * yha + sh
 ypt, e1, bn = wm @ pr, zev - yh, min(n // 5, max(2, pm), 64)
 rm = obs & (arange(n) >= bn)
 if rm.sum() < 4: rm = obs
 ae1 = abs_(e1); gm = _mad(e1[rm])
 if gm <= 1e-12: gm = max(ae1[rm].mean() * MEAN_K, 1e-6)
 vf = _ewma(where(obs, min_(ae1, 8 * gm) * MEAN_K, gm), VOL_A, gm)
 sl, hs = clip(_sh1(vf, gm), 0.25 * gm, 4 * gm), arange(kg, kg + H, dtype=float)
 vd = VOL_REV ** hs; sv = vd * clip(vf[-1], 0.25 * gm, 4 * gm) + (1 - vd) * gm
 phh = phf = 1.0
 if pm >= 2 and n >= 2 * pm:
  K0 = n // pm; pv = min_(ae1 / sl, 6.0)[n - K0 * pm:].reshape(K0, pm).mean(0); g0 = max(pv.mean(), 1e-9)
  pmu = clip((K0 * pv + PH_PR * g0) / ((K0 + PH_PR) * g0), 0.04, 3.0)
  phh, phf = pmu[(arange(n) - n) % pm], rsz(pmu, H)
 zr = (e1 / (sl * phh))[rm]; nr = len(zr); zm = med(zr) * (nr / (nr + 10.0))
 ypt, zc = ypt + zm * sv * phf * (0.5 + 0.5 * (0.95 ** hs)), zr - zm
 eq = qtl(zc, QUANTS); zsc = max(_mad(zc), (eq[8] - eq[0]) / IDR_K, 0.15)
 we = max(0.0, nr - 3.0) / (nr + Q_N); q1 = we * eq + (1 - we) * (zsc * T_PRIOR)
 q1[4], q1[:4], q1[5:] = 0.0, min_(q1[:4], -0.02 * zsc), max_(q1[5:], 0.02 * zsc)
 wt, He = wm[1] + 0.5 * wm[2], H + kg
 cj = clip((1 - wt) * as_ + wt * ah, 0.02, 0.98) + wt * bhp * _gsum(ph, arange(1.0, float(He)))
 gt = np.sqrt(cat(([1.0], 1.0 + np.cumsum(cj * cj)))); gr, mh = gt, min(He, (n - bn) // 2)
 if n >= 28 and mh >= 2:
  hgs, sps = sorted({1, mh} | {3 ** k for k in range(1, 8) if 3 ** k < mh}), []
  for g in hgs:
   k = max(1, (n - bn - g) // 512); s0 = slice(bn, n - g, k)
   u0 = (1 - wt) * ls[s0] + wt * (lh[s0] + _gsum(ph, g) * bh[s0])
   q10, q90 = qtl((dg[bn + g:n:k] - u0) / sl[s0], (0.1, 0.9)); sps.append(max(q90 - q10, 1e-6))
  rt = max_.accumulate(max_(np.asarray(sps) / sps[0], 1.0))
  ge = interp(np.log(arange(1.0, He + 1.0)), np.log(hgs), rt)
  if He > mh: ge[mh:] = rt[-1] * gt[mh:] / max(gt[mh - 1], 1.0)
  wg = min(0.9, (n - bn) / (n - bn + 45.0)); gr = (ge ** wg) * (gt ** (1 - wg))
 ms = np.sqrt(max_((wm[:, None] * (pr - ypt[None, :]) ** 2).sum(0), 0.0))
 return ypt, q1[:, None] * (sv * phf * gr[kg:kg + H])[None, :] + EP_W * T_PRIOR[:, None] * ms[None, :]
def _hq(z, obs, H, pm):
 n, act = len(z), (z > 1e-11).astype(float); pg = clip(act[obs].mean(), 1e-4, 1 - 1e-4)
 ao = where(obs, act, pg); pc, dec = _ewma(ao, HURD_A, pg)[-1], 0.985 ** arange(1.0, H + 1.0)
 ph, az = clip(pc * dec + pg * (1 - dec), 0.0, 1.0), 1 - pg
 if pm >= 2 and n >= 2 * pm:
  K = n // pm; cp = ao[n - K * pm:].reshape(K, pm).sum(0)
  pr = where((cp == 0) & (K >= 5), 0.35, 1.5); pp = (cp + pr * pg) / (K + pr)
  if (pp > 0.15).any(): az = 1 - pp[pp > 0.15].mean()
  ph = clip(ph * rsz(pp / max(pg, 1e-6), H), 0.0, 1.0)
 p0, pk = 1 - ph, (z > 1e-11) & obs
 if not pk.any(): return zeros((9, H)), az, p0
 pi = fnz(pk); od = np.argsort(z[pi]); vs, ws = z[pi][od], np.exp(-2.0 * (n - 1 - pi[od]) / n)
 qm, p0m = QUANTS[:, None], p0[None, :]; qp = clip((qm - p0m) / max_(ph[None, :], 1e-9), 0.0, 1.0)
 vl = interp(qp.ravel(), (np.cumsum(ws) - 0.5 * ws) / ws.sum(), vs).reshape(9, H)
 return where(qm <= p0m, 0.0, vl * (1 + 0.02 * min_(5.0, np.log1p(arange(1.0, H + 1.0)))[None, :] * max_(0.0, qp - 0.5))), az, p0
def _hb(qc, qh, p0, wh):
 wv = max_(wh, clip((p0 - 0.78) / 0.18, 0.0, 0.96))[None, :]
 return where((wv >= 0.5) & (p0[None, :] >= QUANTS[:, None] + 0.08) & (qh == 0), 0.0, (1 - wv) * qc + wv * qh)
def predict(y, H, m, freq):
 with np.errstate(all="ignore"):
  H = int(H)
  if H <= 0: return zeros((9, 0), dtype=np.float64)
  y = np.asarray(y, dtype=np.float64).ravel()
  try: mi = max(1, int(round(float(m))))
  except Exception: mi = 1
  fin = np.isfinite(y)
  if not fin.any(): return _cf(0.0, H)
  if y.size > MAX_N:
   if not fin[-MAX_N:].any(): return _cf(y[fin][-1], H)
   y, fin = y[-MAX_N:], fin[-MAX_N:]
  i0 = int(fnz(fin)[0]); y, obs = y[i0:], fin[i0:]; yo = y[obs]
  if yo.size < 2 or abs_(yo).max() == 0: return _cf(yo[0] if yo.size else 0.0, H)
  yc = clip(yo, -1e300, 1e300); mrw, amx = float(med(yc)), float(abs_(yc).max())
  ref = abs(mrw) or float(med(abs_(yc[yc != 0])))
  psc = ref if ref > 1e12 else (amx if amx < 1e-6 else 1.0)
  y1o = clip(yo / psc, -1e120, 1e120); m1 = float(med(y1o))
  if y1o.max() - y1o.min() <= 1e-12 * max(abs(m1), abs_(y1o).max(), 1e-300): return _cf(mrw, H)
  sc = _rsc(y1o, 1e-12)
  y1 = where(obs, clip(y / psc, max(-1e120, m1 - 1e5 * sc), min(1e120, m1 + 1e5 * sc)), np.nan)
  y1o = y1[obs]; ymn, ymx = y1o.min(), y1o.max(); zf = (y1o == 0).mean() if ymn >= 0 else 0.0
  zfl = ymn == 0 or (0 < ymn <= 0.05 * max(m1, 1e-12) and ymx - m1 > 2.5 * max(m1 - ymn, 1e-12) and len(y1o) >= 16)
  zo = ymn >= 0 and m1 <= 1e3 * sc; off = 0.0 if zo else m1
  zr = (_imp(y1, obs, mi) - off) / sc
  n, ctx = len(zr), _per(zr, mi, freq, H); ps, pm = ctx[0], ctx[1]
  zcl, zev = _dsp(zr, pm if pm >= 2 else mi) if (zf < HURD_Z and n >= 8) else (zr.copy(), zr.copy())
  pr = max(ps) if ps else (mi if mi <= n // 2 else 1)
  mtr = max(14, 2 * pr if 2 * pr <= 3 * n // 4 else pr + 4)
  hv = min(H, n - mtr, n // 4, 240) if n >= max(20, mtr + 4) else 0
  qh, az, p0 = _hq(zev, obs, H, pm) if (zo and zf >= HURD_Z) else (None, 0.0, None)
  wm, bk, wh = PRIOR_W.copy(), 1.04, float(clip((az - 0.2) / 0.45, 0.0, 1.0))
  if hv >= 4:
   n1 = n - hv; pa, sa = _fit5(zcl[:n1], hv, ctx, zo); va = obs[n1:]; nv = int(va.sum())
   if nv > 0:
    ma = abs_(pa[:, va] - zev[n1:][va][None, :]).mean(1); ne = min(nv, 48.0)
    lg = np.log(PRIOR_W) - SOFT_ETA * (ne / (ne + HOLD_N)) * clip((ma - ma.min()) / max(med(ma), 1e-9), 0.0, 20.0)
    wm = np.exp(lg - lg.max()); wm /= wm.sum()
   ypa, ofa = _ofs(zev[:n1], obs[:n1], pa, sa, wm, pm, hv)
   if nv >= 6:
    yt, ypv, ofv, hr = zev[n1:][va][None, :], ypa[va][None, :], ofa[:, va], HOLD_N / (nv + HOLD_N)
    bk = min(KAPPA_G, key=lambda k: _pin(yt - (ypv + k * ofv)) * (1 + 0.15 * hr * (k - 1.04) ** 2))
    if qh is not None:
     qva, (qhv, _, p0v) = ypa[None, :] + bk * ofa, _hq(zev[:n1], obs[:n1], hv, pm)
     wh = min((0.0, 0.25, 0.5, 0.75, 0.9, 1.0), key=lambda w: _gl(yt - _hb(qva, qhv, p0v, w)[:, va]) * (1 + 0.2 * hr * (w - wh) ** 2))
  pf, sf = _fit5(zcl, H, ctx, zo)
  yp, of = _ofs(zev, obs, pf, sf, wm, pm, H); qo = yp[None, :] + bk * of
  if qh is not None: qo = _hb(qo, qh, p0, wh)
  if zfl and zo: qo = max_(qo, 0.0)
  out = np.nan_to_num((qo * sc + off) * psc, nan=mrw, posinf=1e300, neginf=-1e300)
  return np.asarray(np.sort(clip(out, -1e300, 1e300), axis=0), dtype=np.float64)
