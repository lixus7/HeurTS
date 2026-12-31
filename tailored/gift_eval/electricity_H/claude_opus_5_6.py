"""葡萄牙用电客户，逐时。先调 base，再改三件事：
1 季节：年历给所有客户同一条季节线；这里换成每个客户自己的冷热敏感度 × 里斯本气候平均气温。
2 停工：周末明显偏低的客户（工厂、办公室、学校）八月中旬起有三周停工，圣诞到元旦也停；停工的日子像周末。
3 停工刚过或正在停工时，先把历史里的停工日换成平常日再交给 base，免得把停工当成新的水平。"""
import datetime as dt
import numpy as np
import base

TEMP = [11.6, 12.7, 14.9, 15.9, 18, 21.2, 23.1, 23.5, 22.1, 18.8, 15, 12.4]   # 里斯本各月平均气温（气候常识）
MILD, COOL, HEAT, TRUST = 15., .015, .008, 2000.                               # 不冷不热的温度；每度多用电的先验；先验有多硬
DAYTIME = .5                                                                    # 制冷效应下午四点最强、清晨最弱
BIZ, AUG, XMAS, SPREAD = .75, .9, .8, .15                                                   # 周末/平日低于它算“上班的”；没有证据时停工日大约是平日的几成
SEASON = CLOSE = True


def _card(name, start, i):
    c = base.CARD.get(name)
    if not c or not np.any(c['months']): return np.zeros(len(i))
    return base._A._season(c['months'], base._A._doy(start, 3600, i))


def _climate(start, i):
    t = base._A._season(np.array(TEMP), base._A._doy(start, 3600, i))
    return np.maximum(t-MILD, 0), np.maximum(MILD-t, 0)


def sens(y, start):
    """每个客户自己的冷、热敏感度：每周水平相隔四周的变化，对气候气温的变化，稳健岭回归，往先验收"""
    n = min(48, len(y)//168); p = np.array([COOL, HEAT])
    if n < 12: return p
    i = np.arange(-168*n, 0); C, F = (z.reshape(n, 168).mean(1) for z in _climate(start, i))
    d = y[-168*n:].reshape(n*7, 24); c = np.isfinite(d).sum(1); d = np.where(c > 12, np.nansum(d, 1)/np.maximum(c, 1), np.nan)
    x = np.log(np.maximum(np.median(d.reshape(n, 7), 1), 1e-9)); D = lambda z: z[4:]-z[:-4]
    v = D(x); Z = np.c_[D(C), D(F)]; g = np.isfinite(v) & (np.abs(v) < .7); v = v[g]; Z = Z[g]; k = p
    if len(v) < 8: return p
    for _ in range(4):
        r = v-Z@k; s = 1.48*np.median(np.abs(r))+.02; w = 1/np.maximum(1, np.abs(r)/(1.5*s))/s**2
        k = np.linalg.solve((Z.T*w)@Z+TRUST*np.eye(2), (Z.T*w)@v+TRUST*p)
    return np.clip(k, -.02, .06)


def windows(year):
    """两段停工：八月第二个周一前后起三周，九月初复工；圣诞前夜到元旦"""
    a = dt.date(year, 8, 8); a += dt.timedelta(-a.weekday() % 7)
    return [(a, a+dt.timedelta(20), AUG), (dt.date(year, 12, 24), dt.date(year+1, 1, 1), XMAS)]


def closures(y, start, name, H):
    """填平停工日以后的历史；每个预测日的停工折扣 {第几天: (低, 中, 高)}"""
    n = len(y); a = start.hour; N = (n-a)//24; d0 = start.date(); y2 = y; F = {}; D = dt.timedelta
    if N < 60: return y, F
    o0 = n-a-24*N; T = y[o0:o0+24*N].reshape(N, 24); day = [d0+D(i-N) for i in range(N)]; wd = np.array([d.weekday() for d in day])
    m = np.where(np.isfinite(T).sum(1) > 12, np.nansum(T, 1)/np.maximum(np.isfinite(T).sum(1), 1), np.nan)
    sp = (base.CARD.get(name) or {}).get('days') or {}; ok = np.isfinite(m) & np.array([d not in sp for d in day]); work = ok & (wd < 5); b = np.arange(N) >= N-182
    r = np.median(m[ok & b & (wd > 4)])/np.median(m[work & b])                                   # 周末是平日的几成
    if not r < BIZ: return y, F
    med = lambda c, k: np.median(m[c]) if c.sum() >= k else np.nan
    at = lambda p, q: np.array([p <= d <= q for d in day])
    for yr in (start.year, start.year-1):
        for j, (p, q, prior) in enumerate(windows(yr)):
            if q < d0-D(45) or p > d0+D(H//24+1): continue
            P, U, _ = windows(yr-1)[j]; o = at(P, U) & np.isfinite(m) & (wd < 5); ref = med(work & ~o & at(P-D(35), U+D(35)), 8)
            e = med(o, 3)/ref; week = [med(o & at(P+D(7*k), P+D(7*k+6)), 3)/ref for k in range(3)]      # 去年同一段，逐周
            c = m[at(p, q) & work][-3:]; c = np.median(c)/med(work & at(p-D(35), p-D(1)), 8) if len(c) else np.nan   # 今年已经停了没有
            if c < .8:                                                                             # 停工日换成停工前三周的同一星期几
                y2 = y2.copy()
                for i in np.flatnonzero(at(p, q)):
                    w = [i-7*k for k in range(1, 9) if i-7*k >= 0 and day[i-7*k] < p and ok[i-7*k]][:3]
                    if w: y2[o0+24*i:o0+24*i+24] = np.nanmean(T[w], 0)
            for i in range(H//24+2):
                d = d0+D(i)
                if not p <= d <= q or d.weekday() > 4 or d in sp and sp[d][0].sum() > .4: continue
                f = week[(d-p).days//7] if j == 0 else e; f = f if np.isfinite(f) else e
                if c < .8: f = c; lo, hi = .95*f, min(1., f+.15)
                elif np.isfinite(f): f = float(np.clip(f, r*(r > .1), 1)); lo, hi = max(min(r, f), f-SPREAD), min(1., f+SPREAD)
                else: f = prior; lo, hi = r, 1.
                F[i] = (lo, f, hi)
    return y2, F


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); y2, F = y, {}
    with np.errstate(all='ignore'):
        if CLOSE:
            try: y2, F = closures(y, start, name, H)
            except Exception: y2, F = y, {}
        q0 = base.base(y2, H, m, freq, start, name)
        try:
            q = np.array(q0, float); i = np.arange(H); h = (start.hour+i) % 24
            if SEASON and np.nanmin(y) >= 0:
                k = sens(y2, start); C, W = _climate(start, i); j = np.arange(-336, 0); C0, W0 = _climate(start, j[-24:])
                c = _card(name, start, i); c0 = _card(name, start, i[:1])
                g = k[0]*(C-C0.mean())*(1+DAYTIME*np.cos(2*np.pi*(h-16)/24))+k[1]*(W-W0.mean())
                q = q*np.exp(np.clip(g-(c-c0), -.5, .5))
            for e, (lo, f, hi) in F.items():
                s = (start.hour+i)//24 == e; q[:, s] *= np.interp(np.arange(9), [0, 4, 8], [lo, f, hi])[:, None]
            q = np.sort(q, 0)
            if q.shape == (9, H) and np.isfinite(q).all(): return q
        except Exception: pass
    return q0
