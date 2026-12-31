"""calgary：各选区每日市民报事数。先调 base，再做三处小改：下行漂移、假日水平、略放宽。"""
import datetime as dt
import numpy as np
import base

SCALE = .97    # 秋冬报事持续减少，base 的水平总是慢半拍
WIDE = 1.08    # 冬天有雪，散布比秋天略大
# 假日 -> 相对普通周日的倍数（法定假日市政停工，像周日；圣诞当天更低）
HOL = {(9, 7): 1.0, (10, 12): 1.0, (11, 11): 1.05, (12, 25): .55}
ODD = {(7, 1), (8, 2), (9, 6), (10, 11)}   # 长周末里的周日，不当普通周日用


def _sunday(y, d0, k=5):
    """最近 k 个普通周日的典型水平"""
    n = len(y); v = []
    for i in range(1, n+1):
        d = d0-dt.timedelta(days=i)
        if d.weekday() == 6 and (d.month, d.day) not in ODD and np.isfinite(y[n-i]): v.append(np.log(max(y[n-i], 0)+1))
        if len(v) == k: break
    return float(np.exp(np.mean(v))-1) if len(v) >= 3 else None


def _adjust(q, y, H, start):
    q = q.copy(); d0 = start.date()
    for h in range(H):
        d = d0+dt.timedelta(days=h); f = HOL.get((d.month, d.day))
        if f is None: continue
        s = _sunday(y, d0)
        if s and q[4, h] > 0: q[:, h] *= float(np.clip(np.sqrt(f*s/q[4, h]), .5, 2))   # 与 base 各取一半（几何平均）
    q = q*SCALE
    return np.sort(np.maximum(q[4]+(q-q[4])*WIDE, 0), 0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = _adjust(np.asarray(b, float), np.asarray(y, float), H, start)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return b
