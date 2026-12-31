"""kcmo：平常日子交给 base；市政府放假、接线中心关门的日子改用"这条序列自己的周日 × 放假系数"。"""
import datetime as dt
import numpy as np
import base

# 市政府放假日 -> 相对"普通关门日"的倍数（感恩节、圣诞当天连手机报修的人也少）
CLOSED = {dt.date(2026, 7, 3): 1., dt.date(2026, 9, 7): 1., dt.date(2026, 11, 11): 1.1,
          dt.date(2026, 11, 26): .65, dt.date(2026, 11, 27): 1., dt.date(2026, 12, 25): .55}
SKIP = {dt.date(2026, 7, 5), dt.date(2026, 9, 6)}          # 长周末里的周日，不拿来当普通周日
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0., .2533, .5244, .8416, 1.2816])
PRIOR, NPRIOR, W, SD = np.log(1.3), 2., .5, .33            # 放假日比周日多约三成；先验算两次观察；规则占的权重；对数离散度


def holiday(y, q, start):
    d0 = start.date(); n = len(y); day = lambda i: d0+dt.timedelta(i-n)
    hit = [h for h in range(q.shape[1]) if d0+dt.timedelta(h) in CLOSED]
    if not hit: return q
    sun = [i for i in range(n) if day(i).weekday() == 6 and day(i) not in SKIP and np.isfinite(y[i])]
    if len(sun) < 4: return q
    near = lambda i, k: max(np.mean([y[j] for j in sorted(sun, key=lambda j: abs(j-i))[:k]]), 1.)
    past = [np.log(max(y[i], 1.)/near(i, 6)/CLOSED[day(i)]) for i in range(n) if day(i) in CLOSED and np.isfinite(y[i])]
    r = (np.sum(past)+NPRIOR*PRIOR)/(len(past)+NPRIOR); s = near(n, 6); q = q.copy()
    for h in hit:
        rule = s*np.exp(r)*CLOSED[d0+dt.timedelta(h)]*np.exp(SD*Z)
        q[:, h] = np.exp(W*np.log(rule)+(1-W)*np.log(np.maximum(q[:, h], .5)))
    return q


def clean(y, start, clip=True):
    """喂给 base 的历史：关门日抹成 nan（它不是普通工作日），一次性的尖峰和坑压回同星期几邻近八周的正常范围"""
    n = len(y); d0 = start.date(); x = y.copy(); shut = np.array([d0+dt.timedelta(i-n) in CLOSED for i in range(n)])
    x[shut] = np.nan
    if not clip: return x
    med = np.full(n, np.nan)
    for i in range(n):
        v = np.array([x[j] for j in range(i % 7, n, 7) if abs(j-i) <= 28]); v = v[np.isfinite(v)]
        if len(v) >= 3: med[i] = np.median(v)
    r = (x-med)/np.sqrt(med+1); g = np.isfinite(r); lim = 2*1.4826*np.median(np.abs(r[g]))
    if lim > 0: x[g] = (med+np.clip(r, -lim, lim)*np.sqrt(med+1))[g]
    return x


CLIP = True


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = base.base(clean(y, start, CLIP), H, m, freq, start, name)
        shut = [h for h in range(H) if start.date()+dt.timedelta(h) in CLOSED]
        if shut:                                           # 关门日那一格：base 要看过往假日的真实反应，所以用原始历史
            q = q.copy(); q[:, shut] = base.base(y, H, m, freq, start, name)[:, shut]
            q = holiday(y, q, start)
        q = np.sort(np.maximum(q, 0), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
