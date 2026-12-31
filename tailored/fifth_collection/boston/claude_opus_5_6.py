"""波士顿 311 每日工单数（按市议会选区）。底子是 base.base，外面加四层：
1 历史里的节假日先补成平日，节日效应全部由这里自己加回去；2 周一到周五往它们的均值收缩；
3 整体和周末略往下调（秋冬走低，周末降得更多）；4 节假日按"像星期天"的程度折算。"""
import datetime as dt
import numpy as np
import base

SHRINK, LEVEL, SUN, SAT, HOL = .5, .97, .95, .97, .7
D = dt.date
MINOR = {D(2026, 9, 7), D(2026, 10, 12), D(2026, 11, 11)}            # 市府放假、但不是全家团聚的节
MAJOR = {D(2026, 11, 26): .68, D(2026, 12, 25): .60}                 # 比星期天还少：乘在星期天上
PART = {D(2026, 11, 25): .87, D(2026, 11, 27): .70, D(2026, 11, 28): .90, D(2026, 11, 30): 1.04, D(2026, 12, 21): .96, D(2026, 12, 22): .94,
        D(2026, 12, 23): .86, D(2026, 12, 24): .62, D(2026, 12, 26): .82}   # 乘在同一个星期几的平常值上
FILL = MINOR | set(MAJOR) | {D(2026, 11, 27)}                        # 前后几天影响轻，不补


def fill(y, start):
    """历史里的节日换成平常日子：那一周其余日子的水平，乘上这个星期几平时相对同样那几天的比例"""
    x = y.copy(); n = len(y); d0 = start.date(); off = {(d-d0).days+n for d in FILL}
    for i in sorted(off):
        if not 0 <= i < n: continue
        o = [k for k in range(-3, 4) if k and 0 <= i+k < n and i+k not in off and np.isfinite(y[i+k])]; r = []
        if not o: continue
        for j in sorted(range(i % 7, n, 7), key=lambda j: abs(j-i)):
            p = [j]+[j+k for k in o]
            if j not in off and min(p) >= 0 and max(p) < n and not off & set(p) and np.isfinite(y[p]).all() and len(r) < 5: r.append((y[j], y[p[1:]].mean()))
        if r: r = np.array(r); x[i] = y[[i+k for k in o]].mean()*r[:, 0].sum()/max(r[:, 1].sum(), 1e-9)
    return x


def shape(q, start, shrink=SHRINK, level=LEVEL, sun=SUN, sat=SAT, hol=HOL):
    q = np.maximum(np.asarray(q, float), 0).copy(); H = q.shape[1]
    days = [start.date()+dt.timedelta(i) for i in range(H)]; wd = np.array([d.weekday() for d in days])
    f = np.ones(H); work = wd < 5; med = np.maximum(q[4], 1e-6)
    if work.sum() > 2: f[work] = (med[work].mean()/med[work])**shrink
    f = f*level*np.where(wd == 6, sun, np.where(wd == 5, sat, 1.))
    new = med*f; W = new[work].mean() if work.any() else new.mean(); S = min(new[wd == 6].mean(), W) if (wd == 6).any() else .6*W
    wide = np.ones(H)
    for i, d in enumerate(days):
        if d in MINOR: f[i] *= (S/W)**hol
        elif d in MAJOR: f[i] = S*MAJOR[d]/med[i]; wide[i] = 1.25
        elif d in PART: f[i] *= PART[d]; wide[i] = 1.1
    q = q*f; q = q[4]+(q-q[4])*wide
    return np.sort(np.maximum(q, 0), 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = shape(base.base(fill(y, start), H, m, freq, start, name), start)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
