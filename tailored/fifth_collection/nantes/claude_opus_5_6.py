"""南特自行车计数。base.base 之上三处小改：
1. 公休日（像周日/周六的日子）：不用从学校假期学来的反应强度去放大，按强度 1 重算年历倍数；
2. 一天之内的形状：向这条序列自己的（工作日/同名周末日）份额轻靠四分之一，全天总量不动；
3. 计数是整数：分位数取整，不小于 0。"""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import base

PARIS, UTC = ZoneInfo('Europe/Paris'), dt.timezone.utc
W, HL, OTHER, SAME = .25, 60., .3, 2.      # 形状掺多少；旧日子的半衰期（天）；假期与非假期互相借用时的权重；同一个星期几的权重


def school_holiday(d):                       # B 区：万圣节假、圣诞假
    return dt.date(2026, 10, 17) <= d <= dt.date(2026, 11, 1) or dt.date(2026, 12, 19) <= d <= dt.date(2027, 1, 3)


def local(start, n, H):
    s = start.replace(tzinfo=UTC); L = [(s+dt.timedelta(hours=i)).astimezone(PARIS) for i in range(-n, H)]
    return np.array([x.hour for x in L]), np.array([x.toordinal() for x in L])


def like_days(name):                         # 年历里写明“像另一个星期几”的日子
    c = base.CARD.get(name) or {}
    return {d.toordinal() for d, (p, _) in (c.get('days') or {}).items() if np.sum(p) > .4}


def fix_like(q, y, H, m, freq, start, name, od):
    hit = np.isin(od, list(like_days(name)))
    if not hit.any(): return q
    flat = float(max(np.nanmean(y[-672:]), 1.)); one = lambda z, h, m, f: np.full((9, h), flat)
    a, b = (np.maximum(base._A.forecast(one, y.copy(), H, m, freq, start, base.INDEX_TZ, base.CARD[name], **o)[4], 1e-6) for o in ({}, dict(gain=0)))
    r = np.clip(b/a, .2, 5.); return np.where(hit, q*r, q)


def shape(q, y, hr, od, name):
    n = len(y); h, o = hr[:n], od[:n]; skip = like_days(name); date = dt.date.fromordinal; out = q.copy(); D = []
    for d in np.unique(o):
        i = np.flatnonzero(o == d); g = np.isfinite(y[i])
        if d in skip or g.sum() < 22 or np.nansum(y[i]) <= 0: continue
        v = np.zeros(24); np.add.at(v, h[i], np.nan_to_num(y[i])); D.append((d, date(int(d)).weekday(), school_holiday(date(int(d))), v))
    for d in np.unique(od[n:]):
        s = np.flatnonzero(od[n:] == d); wd = date(int(d)).weekday(); hol = school_holiday(date(int(d)))
        E = [x for x in D if (x[1] < 5 if wd < 5 else x[1] == wd)]
        if d in skip or len(E) < (3 if wd < 5 else 1) or len(s) < 12: continue
        w = np.array([.5**((d-x[0])/HL)*(1 if x[2] == hol else OTHER)*(SAME if x[1] == wd else 1) for x in E])
        p = (w[:, None]*np.array([x[3] for x in E])).sum(0)[hr[n+s]]; med = q[4, s]
        if p.sum() <= 0 or med.sum() <= 0: continue
        e = .3+.02*med.max(); out[:, s] = q[:, s]*(1-W+W*(p*med.sum()/p.sum()+e)/(med+e))
    return out


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); q0 = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        hr, od = local(start, len(y), H); q = np.maximum(q0, 0)
        q = fix_like(q, y, H, m, freq, start, name, od[len(y):])
        q = np.sort(np.round(shape(q, y, hr, od, name)), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return q0
