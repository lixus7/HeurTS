"""Edmonton 各区每日工单。先调 base，再做三件事（都在对数上）：
1. 水平：用本序列历史现算一个稳健水平（离群日压住、假日剔除、半衰期 7 天），把 base 整周的水平往它挪四成，封顶 ±15%；星期形状听 base 的。
2. 普通法定假日：往“本序列以往假日相对当时水平”的中位数挪一半。圣诞前后不是普通假日，那一周听 base 的年历，水平也不动。
3. 分位数略放宽。
出错退回 base。"""
import datetime as dt
import numpy as np
import base as B

OPT = dict(w=.4, hl=7., wk=4., clip=1.5, cap=.15, hol=.5, dn=1.1, up=1.1)


def _nth(y, mth, wd, k):
    d = dt.date(y, mth, 1); return d+dt.timedelta(days=(wd-d.weekday()) % 7+7*(k-1))


def holidays(y):
    """市政府放假的普通假日"""
    return {dt.date(y, 7, 1), _nth(y, 8, 0, 1), _nth(y, 9, 0, 1), dt.date(y, 9, 30), _nth(y, 10, 0, 2), dt.date(y, 11, 11)}


def xmas(d):
    return (d.month == 12 and d.day >= 23) or (d.month == 1 and d.day == 1)


def level(y, D, hol, o):
    """D、hol 覆盖历史加预测段。返回 (水平, 星期效应, 假日相对水平的对数差)"""
    n = len(y); x = np.log(np.maximum(y, 0)+1.); wd = np.array([d.weekday() for d in D[:n]]); out = hol[:n] | np.array([xmas(d) for d in D[:n]])
    ok = np.isfinite(x) & ~out; x = np.where(np.isfinite(x), x, 0.); t = np.arange(n); age = n-1-t
    G = np.exp(-.5*((t[:, None]-t[None])/7.)**2)*ok[None]; G /= G.sum(1, keepdims=True)
    f = np.zeros(7); r = np.zeros(n); s = .2; h = .5**(age/60.); cl = lambda v: np.clip(v, -o['clip']*s, o['clip']*s)
    for _ in range(12):                                                       # 平滑水平与星期效应轮流估，离群日压回来
        lv = G@(x-f[wd]-r+cl(r)); r = np.where(ok, x-f[wd]-lv, 0.); s = max(1.2*np.median(np.abs(r[ok])), .05); u = cl(r)+f[wd]
        c = np.array([h[ok & (wd == k)].sum() for k in range(7)]); a = np.array([(h*u)[ok & (wd == k)].sum() for k in range(7)])/np.maximum(c, 1e-9)
        a[:5] = a[:5].mean()+(a[:5]-a[:5].mean())*c[:5]/(c[:5]+o['wk']); f = a-a.mean()
    c = (x-f[wd])[ok]; a = .5**(age[ok]/o['hl']); a /= a.sum(); L = a@c
    for _ in range(8): L += a@cl(c-L)
    return L, f, [x[i]-lv[i] for i in np.flatnonzero(hol[:n]) if np.isfinite(y[i])]


def predict(y, H, m, freq, start, name, **k):
    o = {**OPT, **k}; q = np.asarray(B.base(y, H, m, freq, start, name), float)
    try:
        y = np.asarray(y, float); n = len(y)
        if np.isfinite(y).sum() < 35: return q
        D = [start.date()+dt.timedelta(days=i) for i in range(-n, H)]; hs = set().union(*[holidays(v) for v in {d.year for d in D}])
        hol = np.array([d in hs for d in D]); L, f, ph = level(y, D, hol, o); F = D[n:]; hf = hol[n:]
        l = np.log(np.maximum(q, 0)+1.); c = l[4]; dev = l-c; dev = np.where(dev < 0, dev*o['dn'], dev*o['up'])
        g = ~hf; xm = any(xmas(d) for d in F); med = L+f[[d.weekday() for d in F]]
        c = c+(o['w']*np.clip(np.mean((med-c)[g]), -o['cap']/o['w'], o['cap']/o['w']) if g.any() and not xm else 0.)      # 圣诞那周 base 已按年历压低，不再动水平
        if len(ph) >= 2: c = np.where(hf, c+o['hol']*(L+np.median(ph)-c), c)
        p = np.sort(np.maximum(np.exp(c+dev)-1., 0), 0)
        return p if p.shape == q.shape and np.isfinite(p).all() else q
    except Exception:
        return q
