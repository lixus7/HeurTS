"""西雅图高速日均车速：平常日子用 base，只重写节假日。大假日没有通勤，车速等于周日甚至略高；水平都从这条序列的历史现算。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10)/10
# 全天停工的大假日：像周日
BIG = {(1, 1), (5, 25), (7, 4), (9, 7), (11, 26), (12, 25)}
# 工作日里通勤少掉的部分：占“周六比这个工作日快多少”的比例
PART = {(7, 3): .9, (11, 27): .9, (12, 24): .9}
# 节前最后一个工作日和圣诞前几天：在 base 上再加这么多份周六差
PLUS = {(5, 22): .2, (7, 2): .2, (9, 4): .2, (11, 25): .12, (12, 21): .12, (12, 22): .12, (12, 23): .15}
ODD = BIG | set(PART) | set(PLUS) | {(1, 2), (1, 19), (2, 16), (11, 11), (12, 28), (12, 29), (12, 30), (12, 31)}


def _fix(b, y, H, start):
    q = b.copy(); n = len(y); D = [start+dt.timedelta(i) for i in range(-n, H)]
    md = [(d.month, d.day) for d in D]; w = np.array([d.weekday() for d in D])
    ok = np.isfinite(y) & np.array([x not in ODD for x in md[:n]])
    def past(r, k=12):                                   # 最近 k 个普通的星期 r
        v = y[ok & (w[:n] == r)][-k:]
        if len(v) < 6: raise ValueError
        return v
    sun = past(6); s0 = np.median(sun)
    # 这条序列以前的大假日比当时的周日快多少，往 0.5 收缩
    e = []
    for i in range(n):
        if md[i] in BIG and np.isfinite(y[i]):
            j = [k for k in range(max(0, i-35), min(n, i+36)) if ok[k] and w[k] == 6]
            if len(j) > 3: e.append(np.clip(y[i]-np.median(y[j]), -3, 3))
    up = (sum(e)+.5*3)/(len(e)+3)
    for i in range(H):
        x = md[n+i]; r = w[n+i]
        if x in BIG: q[:, i] = s0+up+1.1*(np.quantile(sun, Q)-s0)
        elif x in PART and r < 5:
            a, c = np.median(past(r)), np.median(past(5)); q[:, i] = b[:, i]-b[4, i]+a+PART[x]*(c-a)
        elif x in PLUS and r < 5: q[:, i] = b[:, i]+PLUS[x]*(np.median(past(5))-np.median(past(r)))
    q = np.sort(q, 0)
    if q.shape != (9, H) or not np.isfinite(q).all(): raise ValueError
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try: return _fix(b, np.asarray(y, float), H, start)
    except Exception: return b
