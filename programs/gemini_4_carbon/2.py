import math
import numpy as np
from scipy.ndimage import median_filter as mf
from scipy.signal import lfilter as lf

cat, ar, clp, ab, zs = np.concatenate, np.arange, np.clip, np.abs, np.zeros
QS = np.linspace(0.1, 0.9, 9)
ZT = np.array([-1.36, -0.86, -0.53, -0.255, 0.0, 0.255, 0.53, 0.86, 1.36])
NMAX, EXT, CLP, SMAX = 8192, 1e30, 1e80, 1e308
KMAD, KMAE, ZREL = 1.4826, 1.2533, 0.05
ITL, ITHR, IMIN, SWIN, SK = 256, 0.30, 12, 7, 6.0
ASEG, ALAG, APK, ADIP = 2048, 680, 0.30, 0.25
SMIN, SFLR, SFL, MCYC, CDEC, CCL = 0.08, 0.03, 0.23, 12, 0.82, 2.0
HCYC, HORD, HREG, HWIN = 1.25, 3, 0.02, 1536
MWIN, MDEC, SGR, STL, SDEC = 24, 0.88, (0.05, 0.18, 0.45, 0.90), 384, 0.992
TMIN, TWIN, THW, TDMP, SNRL, SNRS = 8, 96, 0.50, 0.96, 1.0, 2.0
HTL, HAM, HBT, HDMP, HCL = 192, 0.20, 0.15, 0.88, 3.0
AROW, AML, ADEC, ARDG, AIT, AEPS = 384, 512, 0.996, 0.08, 3, 0.05
ADMP, ACAP, ASUM, ASTB = 0.996, 2.5, 1.35, 0.97
LREL, LMR, LSP, LCAP = 0.05, 1.35, 1e4, 0.35
PR5 = np.array([0.18, 0.20, 0.26, 0.14, 0.22])
PR6 = np.array([0.15, 0.17, 0.22, 0.12, 0.18, 0.16])
ENSW, CVN, CVH, CVR = 0.75, 16, 128, 0.60
CVT0, CVTG, CVRF, CVTR = 2.0, 6.0, 24.0, 0.06
RTL, RDEC, ESHR, VTL, SALP = 768, 0.996, 25.0, 1280, 0.03
VLG, TEXP, GCAP = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 900), 0.52, 35.0
PSHR, PLO, PHI, CSHR, CLO, CHI = 4.0, 0.03, 2.50, 16.0, 0.65, 1.65
FM = {"S":(3600,86400,60),"T":(1440,10080,60,-10080.),"H":(24,168,-8766.),"D":(7,-365.25),"B":(5,-260.89),"W":(52,-52.1775),"M":(12,),"Q":(4,)}

def _ew(n, r): return r ** ar(n - 1.0, -1.0, -1.0)

def _med(x):
 x = x.ravel(); n = x.size
 if not n: return 0.0
 m = n >> 1; p = np.partition(x, m if n & 1 else (m - 1, m))
 return float(p[m] if n & 1 else 0.5 * p[m - 1] + 0.5 * p[m])

def _cmed(m):
 k, s = m.shape[0], np.sort(m, axis=0)
 return 0.5 * s[(k - 1) >> 1] + 0.5 * s[k >> 1]

def _tile(pr, n):
 s = (-n) % pr.size
 return np.resize(np.roll(pr, -s) if s else pr, n)

def _wq(v, w, q):
 if v.size <= 1: return np.full_like(q, v[0] if v.size else 0.0, dtype=float)[()]
 i = np.argsort(v); sv, sw = v[i], w[i]; cs = np.cumsum(sw)
 return np.interp(q, (cs - 0.5 * sw) / max(cs[-1], 1e-12), sv)

def _comb(p, w, ii):
 o = np.argsort(p, axis=0); s = np.take_along_axis(p, o, axis=0)
 c = np.cumsum(w[o], axis=0)
 m = s[np.argmax(c >= 0.5 * c[-1:], axis=0), ar(p.shape[1])]
 return m if ii else ENSW * (w @ p) + (1.0 - ENSW) * m

def _pf(freq, m):
 ic, hc = ([m] if 2 <= m <= NMAX // 2 else []), ([m * 1.0] if m >= 12 else [])
 s = freq.strip().upper().split("-")[0] if isinstance(freq, str) else ""
 u = s.lstrip("0123456789.")
 ns, u = s[:len(s) - len(u)], u.strip()
 k = float(ns) if ns and ns.replace(".", "", 1).isdigit() else 1.0
 k = k if k > 0 else 1.0
 if u.startswith("MIN"): u = "T"
 elif len(u) > 1 and u[0] == "B" and u[1] in "MQA": u = u[1:]
 for b in FM.get(u[:1], ()):
  r = int(round(b / k))
  if b < 0: hc.append(-b / k)
  elif abs(b / k - r) < 1e-6 and 2 <= r <= NMAX // 2 and r not in ic: ic.append(r)
 return ic, hc

def _hb(n, hp):
 a = (2.0 * math.pi / hp) * ar(1, HORD + 1)[:, None] * ar(n * 1.0)
 return np.vstack([np.sin(a), np.cos(a)]).T

def _cma(x, p):
 n = x.size
 if p < 2 or n < p: return x.copy()
 c = cat([[0.0], np.cumsum(np.pad(x, p >> 1, constant_values=(_med(x[:p]), _med(x[n - p:]))))]) / p
 d = c[p:p + n] - c[:n]
 return d if p & 1 else 0.5 * (d + c[p + 1:p + n + 1] - c[1:n + 1])

def _pmed(x, p):
 nc = min(x.size // p, MCYC)
 s = _cmed(x[x.size - nc * p:].reshape(nc, p))
 return _tile(s - _med(s), x.size)

def _cln(zr, ph):
 n, om = zr.size, np.isfinite(zr)
 if om.all(): zi = zr.copy()
 else:
  ix = ar(n * 1.0); zi = np.interp(ix, ix[om], zr[om])
  if 2 <= ph <= n // 2:
   sf = _pmed(zi - _cma(zi, ph), ph); zi = np.where(om, zr, np.interp(ix, ix[om], zr[om] - sf[om]) + sf)
 if n < 4: return zi, zi.copy(), om
 lm = mf(zi, SWIN, mode="reflect") if n >= SWIN else np.full(n, _med(zi))
 sr = _pmed(zi - lm, ph) if 2 <= ph <= n // 2 else 0.0
 an = zi - lm - sr; mad = _med(ab(an - _med(an)))
 if mad > 1e-9: thr = SK * KMAD * mad
 else:
  nz = ab(an)[ab(an) > 1e-9]
  thr = 1e-9 if not nz.size else (0.0 if nz.size == 1 and n >= 10 else SK * _med(nz))
 return zi, lm + sr + clp(an, -thr, thr), om

def _sp(x, p):
 nc = x.size // p if p >= 2 else 0
 if nc < 2: return zs(max(1, p)), 0.0
 uc = min(nc, MCYC); xs = x[x.size - min(x.size, (uc + 1) * p):]
 r = xs - _cma(xs, p); t = r[r.size - uc * p:].reshape(uc, p)
 if uc >= 3:
  m0 = _cmed(t); d0 = _cmed(ab(t - m0)) + 1e-6
  ct = clp(t, m0 - CCL * d0, m0 + CCL * d0)
 else: ct = t
 w = _ew(uc, CDEC); pr = (w / w.sum()) @ ct; pr -= _med(pr)
 bm = ab(t - _med(t)).mean()
 if bm <= 1e-12: return zs(p), 0.0
 st = max(0.0, 1.0 - ab(t - pr).mean() / (bm * math.sqrt(max(0.15, 1.0 - 1.1 / uc))))
 return pr * clp((st - SFLR) / (SFL - SFLR), 0.0, 1.0), st

def _dsc(zw, m, freq):
 n, (ic, hc) = zw.size, _pf(freq, m)
 if n >= 24 and len(ic) <= 1:
  s = zw[-ASEG:]
  s = s - _cma(s, min(max(7, m * 2 if 2 <= m <= 64 else 25), max(3, s.size // 3)))
  s -= s.mean(); v, ml = s @ s, min(s.size // 3, ALAG)
  if v > 1e-12 and ml >= 5:
   f = np.fft.rfft(s, n=1 << (2 * s.size - 1).bit_length())
   ac = np.fft.irfft(f * f.conj())[:ml] / v; a = ac[2:ml]
   pk = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > APK)) + 3
   for c in (int(pk[0]), int(pk[ac[pk].argmax()])) if pk.size else ():
    if ac[c] - ac[1:c].min() > ADIP and c not in ic: ic.append(c)
 sc = sorted(((st, p) for p in ic if 2 <= p <= n // 2 for _, st in (_sp(zw, p),) if st >= (SFLR if p == m else SMIN)), reverse=True)
 c0, c1 = (sorted(p for _, p in sc[:2]) + [1, 1])[:2]
 hp = next((c for c in hc if c >= 12 and n >= int(HCYC * c) and min(abs(c - c0), abs(c - c1)) > 1.5), 0.0)
 return c0, c1, hp

def _dec(zw, H, p1, p2, hp, hm):
 n, sh, sf = zw.size, zs(zw.size), zs(H)
 for p, gm in ((p1, 0.0), (p2, 0.5 * SMIN)):
  if 2 <= p <= n // 2:
   pr, st = _sp(zw - sh, p)
   if st >= gm: sh += _tile(pr, n); sf += np.resize(pr, H)
 if hm is not None and n >= int(HCYC * hp):
  sn = min(n, max(int(3 * hp), 512), HWIN)
  ys, B = (zw - sh)[n - sn:], np.column_stack([np.ones(sn), np.linspace(-0.5, 0.5, sn), hm[n - sn:n]])
  try:
   c = np.linalg.solve(B.T @ B + np.diag([1e-6, 1e-6] + [HREG * sn] * (2 * HORD)), B.T @ ys)
   bm = ab(ys - B[:, :2] @ c[:2]).mean()
   hs = clp((max(0.0, 1.0 - ab(ys - B @ c).mean() / bm) - SFLR) / (SFL - SFLR), 0.0, 1.0) if bm > 1e-12 else 0.0
   if hs > 0: ch = c[2:] * hs; sh += hm[:n] @ ch; sf += hm[n:n + H] @ ch
  except np.linalg.LinAlgError: pass
 return zw - sh, sh, sf

def _ses(d, a):
 if not d.size: return zs(0), 0.0
 lv0 = _med(d[:5]); p = lv0 + lf([a], [1.0, a - 1.0], d - lv0)
 return cat([[lv0], p[:-1]]), p[-1]

def _bses(d):
 s = d[-STL:]
 if s.size <= 1: return (s[0] if s.size else 0.0), 0.35
 wm = min(3, s.size - 1); wb = _ew(s.size - wm, SDEC)
 _, ba, lv, p = min(((wb @ ab(s[wm:] - p[wm:]), a, lv, p) for a in SGR for p, lv in (_ses(s, a),)), key=lambda t: t[0])
 k = min(s.size - wm, 2 * MWIN)
 return lv + (1.0 - ba) * _wq(s[-k:] - p[-k:], _ew(k, SDEC), 0.5), ba

def _ts(dw, p):
 n = dw.size
 if n < TMIN: return 0.0
 nb = min(n // p, max(2, TWIN // p)) if 2 <= p <= n // 2 else 0
 wt = nb * p if nb else min(n, TWIN)
 sp = max(1, nb // 2) * p if nb else max(1, wt - wt // 2)
 if wt <= sp: return 0.0
 df = (dw[n - wt + sp:] - dw[n - wt:n - sp]) / sp; b = _med(df)
 mb = KMAD * _med(ab(df - b)) / math.sqrt(max(1.0, (wt - sp) / max(1, p)))
 return THW * b * ((abs(b) > 1e-12) * 1.0 if mb <= 1e-12 else clp((abs(b) / mb - SNRL) / SNRS, 0.0, 1.0))

def _hlt(dw, a_s, H):
 s = dw[-HTL:]
 if s.size < TMIN: return np.full(H, s[-1] if s.size else 0.0)
 lim, a, lv, tr = HCL * max(KMAD * _med(ab(np.diff(s))), 1e-6), max(HAM, a_s), _med(s[:5]), 0.0
 for x in s.tolist():
  p = lv + HDMP * tr; e = min(lim, max(-lim, x - p))
  lv, tr = p + a * e, HDMP * tr + a * HBT * e
 return lv + tr * np.cumsum(HDMP ** ar(1.0, H + 1.0))

def _ar(dw, lv, H, p1, p2):
 n = dw.size
 if n < 20: return zs(H)
 u = dw - lv
 lg = [g for g, r in ((1,0),(2,0),(3,0),(4,40),(6,40),(12,80)) if n >= r]
 for pl in ((p1, 2 * p1) if p1 >= 4 else ()) + ((p2,) if p2 >= 8 else ()):
  if pl <= AML and n >= pl + 24 and pl not in lg: lg.append(pl)
 ms = [w for w, r in ((4, 24), (16, 64), (64, 192)) if n >= r]
 mb = max(max(lg), ms[-1] if ms else 1)
 if n - mb < 16: return zs(H)
 mr = min(n - mb, AROW); t0, cs = n - mr, cat([[0.0], np.cumsum(u)])
 X = np.column_stack([u[t0 - g:n - g] for g in lg] + [(cs[t0:n] - cs[t0 - w:n - w]) / w for w in ms])
 yt, dd, wr = u[t0:n], X.shape[1], _ew(mr, ADEC)
 w, I, cf = wr.copy(), np.eye(dd), zs(dd)
 yd = KMAD * _med(ab(yt))
 eps = max(1e-6, AEPS * (yd if yd > 1e-6 else ab(yt).mean() + 1e-6))
 for _ in range(AIT):
  Xw = X * w[:, None]; G = X.T @ Xw
  try: cf = np.linalg.solve(G + max(1e-6, ARDG * np.trace(G) / dd) * I, Xw.T @ yt)
  except np.linalg.LinAlgError: break
  w = wr / np.maximum(ab(yt - X @ cf), eps)
 cp, tu, ak = ACAP * max(ab(u[-512:]).max(), 1e-6), u[n - mb:], zs(mb)
 for g, c in zip(lg, cf[:len(lg)]): ak[g - 1] += c
 for mw, c in zip(ms, cf[len(lg):]): ak[:mw] += c / mw
 sa = ab(ak).sum()
 if sa < 1e-9: return zs(H)
 f, m0, x = ADMP * min(1.0, ASUM / sa, ASTB / max(abs(ak.sum()), 1e-9)), min(H, mb), zs(H)
 for k in range(2):
  a = f * ak; x[:m0] = lf(tu[::-1], [1.0], a[::-1])[::-1][:m0]
  out = lf([1.0], cat([[1.0], -a]), x)
  if k or np.all(ab(out) <= cp): break
  f = min(f, ASTB / sa)
 return clp(out, -cp, cp)

def _cnd(zi, zw, H, m, p1, p2, hp, hm, z0, ilog):
 n = zw.size
 dw, sh, sf = _dec(zw, H, p1, p2, hp, hm)
 sn = np.resize(zw[-m:], H) if 2 <= m <= n else (np.resize(zw[-p1:], H) if 2 <= p1 <= n else np.full(H, zw[-1]))
 km = min(n, max(MWIN, min(p1, 48)))
 lm, (ls, a_s) = _wq(zi[-km:] - sh[-km:], _ew(km, MDEC), 0.5), _bses(dw)
 tr = np.cumsum(TDMP ** ar(1.0, H + 1.0)); tc = _ts(dw, p1) * tr
 cs = [sn, lm + sf, ls + tc + sf, _hlt(dw, a_s, H) + sf, ls + _ar(dw, ls, H, p1, p2) + 0.5 * tc + sf]
 if ilog:
  d = np.maximum(zw - z0, 1e-12); md = _med(d); ly = np.log(d / md)
  ldw, _, lsf = _dec(ly, H, p1, p2, hp, hm); llv, _ = _bses(ldw)
  lp = clp(llv + clp(_ts(ldw, p1) * tr, -LCAP, LCAP) + lsf, ly.min() - 1.0, ly.max() + 1.0)
  cs.append(z0 + md * np.exp(lp))
 return np.vstack(cs), (dw, sh, a_s, lm)

def _hg(dw, s1, a_s, H):
 if H <= 1: return np.ones(H)
 sub = dw[-VTL:]; n, hg = sub.size, ar(1.0, H + 1.0)
 rw = np.minimum(GCAP, np.sqrt(1.0 + a_s * a_s * (hg - 1.0)))
 if n < 8: return rw
 ls, _ = _ses(sub, SALP); km = min(H, max(1, n // 3))
 lg = sorted({1, km, *(k for k in VLG if k <= km)})
 if len(lg) < 2: return rw
 df, ts = s1[-n:] - ls, []
 for k in lg:
  tg, ft = sub[k:] - ls[:-k], df[:-k]; dn = ft @ ft
  dk = tg - (clp((ft @ tg) / dn, 0.0, 1.0) if dn > 1e-12 else 0.0) * ft
  ts.append(ab(dk - dk.mean()).mean())
 gl = np.maximum.accumulate(np.maximum(1.0, np.asarray(ts) / max(ts[0], 1e-12)))
 g = np.interp(np.minimum(hg, km), lg, gl)
 if H > km:
  im = int(np.argmin(ab(np.array(lg[:-1]) - km / 3.0)))
  bt = min(TEXP, math.log(gl[-1] / gl[im]) / math.log(lg[-1] / lg[im]))
  g[hg > km] = gl[-1] * (hg[hg > km] / km) ** bt
 return clp(g, 1.0, GCAP)

def predict(y, H, m, freq):
 H = max(0, int(H or 0))
 if not H: return zs((9, 0))
 flat = lambda v=0.0: np.full((9, H), float(clp(v, -SMAX, SMAX)))
 try: mi = max(1, int(m or 1))
 except (TypeError, ValueError): mi = 1
 a = zs(0) if y is None else np.asarray(y, dtype=np.float64).ravel()[-NMAX:]
 fin = np.isfinite(a)
 if not fin.any(): return flat()
 i0 = int(np.argmax(fin)); a, fin = a[i0:], fin[i0:]; obs = a[fin]
 nz = ab(obs[obs != 0.0])
 if obs.size < 2 or not nz.size: return flat(obs[0] if obs.size == 1 else 0.0)
 mnz = _med(nz); pre = mnz if (mnz > EXT or mnz < 1.0 / EXT) else 1.0
 lw = CLP * max(1.0, mnz / pre)
 wo = clp(obs, -lw * pre, lw * pre) / pre if pre < 1 else clp(obs / pre, -lw, lw)
 lo, hi = wo.min(), wo.max()
 if hi <= lo: return flat(wo[0] * pre)
 q25, ctr, q75, q95 = np.quantile(wo, [0.25, 0.5, 0.75, 0.95])
 hz = lo >= 0 and (lo == 0 or (q95 > 0 and lo <= ZREL * q95))
 nd = ab(wo - ctr)
 sc = (q75 - q25) if q75 > q25 else (_med(nd[nd > 0]) or nd.max())
 if sc <= 0: return flat(ctr * pre)
 zr = np.full(a.size, np.nan); zr[fin] = (wo - ctr) / sc; z0 = -ctr / sc
 ii = hz and (ab(wo[-ITL:]) <= 1e-9 * max(q95, hi, 1e-300)).mean() >= ITHR
 ph = next((p for p in _pf(freq, mi)[0] if 2 <= p <= zr.size // 2), 1)
 zi, zw, om = _cln(zr, ph); n = zw.size
 p1, p2, hp = _dsc(zw, mi, freq)
 hm = _hb(n + H, hp) if (hp >= 12 and n >= int(HCYC * hp)) else None
 dz = zw - z0; d0, dm, d1 = dz.min(), _med(dz), dz.max()
 ilog = n >= max(CVN, 2 * p1) and dm > 0 and d0 > LREL * dm and LMR * d0 < d1 < LSP * d0
 pw = (PR6 if ilog else PR5).copy()
 fp, (dw, sh, a_s, lmed) = _cnd(zi, zw, H, mi, p1, p2, hp, hm, z0, ilog)
 cr, wt = [], pw.copy()
 mt = max(12, 2 * p1) if p1 > 1 and n >= 2.5 * p1 else max(10, p1 if p1 > 1 and n >= 1.4 * p1 else int(0.65 * n))
 av = n - mt
 if n >= CVN and av >= 3:
  hv = min(H, CVH, av, max(2, int(CVR * av))); sl = av - hv
  ogs = [n - hv - min(sl, max(hv, sl // 2)), n - hv] if (sl >= max(3, hv // 2) and n >= 24) else [n - hv]
  ls, vp0, zcv = zs(pw.size), 0, 0.5 * (zi + zw)
  for to in ogs:
   vm = om[to:to + hv]; nv = int(vm.sum())
   if not nv or om[:to].sum() < 2: continue
   ui, uw = zi[:to], zw[:to]
   if not om[to - 1]:
    l0 = int(np.flatnonzero(om[:to])[-1]); ds = sh[l0 + 1:to] - sh[l0]
    ui, uw = ui.copy(), uw.copy(); ui[l0 + 1:], uw[l0 + 1:] = ui[l0] + ds, uw[l0] + ds
   ck, _ = _cnd(ui, uw, hv, mi, p1, p2, hp, hm, z0, ilog)
   yt = zcv[to:to + hv]
   ls += ab(ck[:, vm] - yt[None, vm]).sum(1)
   vp0 += nv; cr.append((to, hv, vm, ck, yt))
  if vp0 >= 3:
   mv = ls / vp0; lm = mv.min()
   rw = pw * np.exp(-(CVT0 + CVTG * min(1.0, vp0 / CVRF)) * np.minimum((mv - lm) / (lm + 1e-9), 20.0))
   if rw.sum() > 1e-12:
    rw /= rw.sum()
    if np.any(rw >= CVTR): rw = np.where(rw >= CVTR, rw, 0.0)
    wt = rw / rw.sum()
 mfu = _comb(fp, wt, ii)
 s1, _ = _ses(dw, a_s); p1m, zv = s1 + sh, 0.25 * zi + 0.75 * zw
 uim = ii and (wt[0] + wt[1]) >= 0.30
 tl = min(n, ITL if uim else RTL); wm = 0 if uim else min(3, tl - 1)
 es, ms = (zv[-tl:] - ((lmed + sh[-tl:]) if uim else p1m[-tl:]))[wm:], om[-tl:][wm:]
 ev = es[ms] if ms.sum() >= 3 else es
 if not ev.size: ev = zs(1)
 ne = ev.size; we = _ew(ne, RDEC); rq = _wq(ev, we, QS)
 ec, eq = ev - rq[4], rq - rq[4]
 mde, mee = _wq(ab(ec), we, 0.5), (we @ ab(ec)) / max(we.sum(), 1e-12)
 sig1 = KMAD * mde if mde > 1e-9 else KMAE * mee
 if sig1 <= 1e-9 and n >= 2: sig1 = 0.5 * zw.std()
 ub = eq if (ii and ne >= IMIN) else (ne * eq + ESHR * sig1 * ZT) / (ne + ESHR)
 ub[4], g = 0.0, _hg(dw, s1, a_s, H)
 if p1 >= 2 and n >= 3 * p1:
  nc = min(n // p1, MCYC)
  vp = ab(zv[n - nc * p1:] - p1m[n - nc * p1:]).reshape(nc, p1).mean(0)
  vm0 = vp.mean()
  psi = clp((nc * (vp / vm0) + PSHR) / (nc + PSHR), PLO, PHI) if vm0 > 1e-12 else np.ones(p1)
  psi /= max(psi.mean(), 1e-12); psf = np.resize(psi, H)
 else: psi, psf = None, np.ones(H)
 cal = 1.0
 if cr and mee > 1e-9:
  oe = cat([ab(yt[vm] - _comb(ck, wt, ii)[vm]) for _, _, vm, ck, yt in cr])
  ee = cat([(mee * g[:hv] * (1.0 if psi is None else psi[(to + ar(hv) - n) % p1]))[vm] for to, hv, vm, _, _ in cr])
  if oe.size >= 4 and ee.mean() > 1e-9:
   cal = clp((oe.size * (oe.mean() / ee.mean()) + CSHR) / (oe.size + CSHR), CLO, CHI)
 sfu = cal * g * psf
 if ilog and wt[5] > 0.15 and dm > 1e-9:
  wl, rl = wt[5], max(_med(zw[-max(p1, 16):]) - z0, 1e-6)
  sfu = sfu * (1.0 - wl + wl * clp((mfu - z0) / rl, 0.5, 2.0))
 ow = (mfu[None, :] + ub[:, None] * sfu[None, :]) * sc + ctr
 lim = (SMAX / pre) if pre > 1 else SMAX
 out = clp(ow, -lim, lim) * pre
 if hz: out = np.maximum(out, 0.0)
 return np.maximum.accumulate(clp(np.nan_to_num(out, nan=0.0, posinf=SMAX, neginf=-SMAX), -SMAX, SMAX), axis=0)
