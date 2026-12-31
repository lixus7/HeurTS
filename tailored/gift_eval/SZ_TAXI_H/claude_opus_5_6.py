"""深圳罗湖出租车车速（小时）。2015-01-11 零点起所有路段的水平和波动一起掉了一截，此后一直稳定。
所以只用这之后的历史：一份交给 refined，一份交给下面的小模型（一天的形状收缩到平 + 会衰减的残差），两份取平均。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10) / 10
SHIFT = dt.datetime(2015, 1, 11)
MIN_DAYS = 7


def simple(y, H, start):
    n = len(y)
    hr = (start.hour - n + np.arange(n)) % 24
    hf = (start.hour + np.arange(H)) % 24
    w = 0.97 ** ((n - 1 - np.arange(n)) / 24)                # 近的日子略重
    f = np.sqrt(np.maximum(y, 0) + 0.1)                      # 慢的路偏斜很大，开方后再算
    mu = np.sum(w * f) / w.sum()
    r = f - mu
    md = np.median(r)
    sc = 2.5 * 1.48 * np.median(np.abs(r - md))
    rr = np.clip(r, md - sc, md + sc)                        # 算形状时压住离群点
    p = np.bincount(hr, w * rr, 24)
    c = np.bincount(hr, w, 24)
    near = lambda a: a + 0.35 * (np.roll(a, 1) + np.roll(a, -1))
    s = near(p) / (near(c) + 3)                              # 每个钟点借一点邻居，再往平均收
    s -= s.mean()
    e = r - s[hr]
    a = np.clip(np.sum(e[1:] * e[:-1]) / max(np.sum(e * e), 1e-9) + 0.05, 0, 0.98)
    d = a ** (1 + np.arange(H))                              # 眼下的偏离按小时衰减
    o = np.argsort(e)
    cw = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    q = np.interp(Q, cw, e[o])
    out = mu + s[hf] + e[-1] * d + q[4] * (1 - d) + (q - q[4])[:, None] * np.sqrt(np.maximum(1 - d * d, 0.05))
    return np.maximum(out, 0) ** 2 - 0.1


def weekend(y, H, start):
    """周末每个钟点比平日高多少（开方以后），只有两三个周末，所以重重往零收。返回历史段和未来段各要加的量。"""
    n = len(y)
    t = [start + dt.timedelta(hours=i) for i in range(-n, H)]
    we = np.array([a.weekday() >= 5 for a in t])
    hr = np.array([a.hour for a in t])
    h, on = hr[:n], we[:n]
    f = np.sqrt(np.maximum(y, 0) + 0.1)
    r = f - (np.bincount(h, f, 24) / np.bincount(h, minlength=24))[h]
    near = lambda a: a + 0.35 * (np.roll(a, 1) + np.roll(a, -1))
    part = lambda g: (near(np.bincount(h[g], r[g], 24)), near(np.bincount(h[g], minlength=24) * 1.0))
    (A, a), (B, b) = part(on), part(~on)
    if min(a.min(), b.min()) < 1:
        return np.zeros(n), np.zeros(H)
    v = ((A / a - B / b) * a / (a + 12))[hr] * we
    return v[:n], v[n:]


def shift(x, v):
    return np.maximum(np.sqrt(np.maximum(x, 0) + 0.1) + v, 0) ** 2 - 0.1


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        k = int((start - SHIFT).total_seconds() // 3600)
        z = y[-k:] if k < len(y) else y
        if k < MIN_DAYS * 24 or len(z) < MIN_DAYS * 24:
            raise ValueError
        i = np.arange(len(z))
        g = np.isfinite(z)
        z = np.interp(i, i[g], z[g])
        past, future = weekend(z, H, start)
        x = shift(z, -past)                                  # 先把周末的不同拿掉，预测完再加回
        r = shift(base.refined(x, H, m, freq, name), future)
        q = 0.5 * r + 0.5 * shift(simple(x, H, start), future)
        q = np.sort(np.maximum(q, 0), 0)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
