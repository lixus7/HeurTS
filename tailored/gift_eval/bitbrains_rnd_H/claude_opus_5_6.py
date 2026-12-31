"""研发虚拟机的负载：先用 base，再做三件事（按当地钟点）：
1. 目标时刻在周末的，中位数往下挪、上翼收窄；2. 每个周日都重演的事，往前几个周日的水平靠；3. 不许超过历史最高值。"""
import numpy as np, datetime as dt, base

TZ = 2                            # 时间戳当 UTC，机房在中欧，夏天快两小时
DOWN, UP = .5, .8                 # 周末：中位数往 0.4 分位挪一半；上翼收到八成
NEED, K, RT, A = 3, 1.5, .6, .7   # 周日的事：至少见过几次；要比平常的起伏大几倍；几次里最小的不低于最大的几成；靠过去几成


def weekend(q, L):
    r = q.copy(); w = np.array([l.weekday() > 4 for l in L])
    r[5:] = np.where(w, q[4]+UP*(q[5:]-q[4]), q[5:])
    r[4] = np.where(w, q[4]+DOWN*(q[3]-q[4]), q[4])
    return r


def sunday(q, y, L):
    n = len(y); q = q.copy(); D = np.arange(1, 36)
    for h, l in enumerate(L):
        if l.weekday() != 6: continue
        i = n+h-24*D; g = (i >= 0) & (i < n); d = D[g]; v = y[i[g]]; g = np.isfinite(v); d, v = d[g], v[g]
        s, o = v[d % 7 == 0][:4], v[d % 7 > 0]
        if len(s) < NEED or len(o) < 6: continue
        c = np.median(o); e = s-c
        if not ((e > 0).all() or (e < 0).all()): continue
        e = np.abs(e)
        if e.min() > K*np.quantile(np.abs(o-c), .8) and e.min() >= RT*e.max(): q[:, h] += A*(np.median(s)-q[4, h])
    return q


def predict(y, H, m, freq, start, name):
    q = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        y = np.asarray(y, float)
        if np.isfinite(y).sum() >= 48:
            L = [start+dt.timedelta(hours=TZ+h) for h in range(H)]
            r = np.sort(sunday(weekend(q, L), y, L), 0)
            r = np.clip(r, min(0., np.nanmin(y)), np.nanmax(y))
            if r.shape == (9, H) and np.isfinite(r).all(): return r
    except Exception:
        pass
    return np.nan_to_num(q)
