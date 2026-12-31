"""法国各站日最高气温。用本站的季节曲线和短期天气偏差预测。"""
import numpy as np
from scipy.special import ndtri

import base


_NORMAL = ndtri(np.arange(1, 10) / 10)[:, None]
_GAIN_PRIOR = 1.35
_RIDGE = 3200.0
_RHO = 0.65
_MOMENTUM = 0.10


def _forecast(y, H, start, name):
    # 沿用年历的三阶谐波平滑，缺测日仍占一个日历位置。
    n = len(y)
    day = start.timetuple().tm_yday - 1
    curve = base._A._season(base.CARD[name]["months"], day + np.arange(-n, H))
    valid = np.isfinite(y)
    idx = np.flatnonzero(valid)
    if len(idx) < 28 or np.ptp(y[idx]) == 0:
        raise ValueError("insufficient temperature variation or history")

    # 加权岭回归，季节振幅向各站共用的先验收缩。
    # 只有几个月历史时，单次冷暖过程不足以确定全年的温差。
    age = n - 1 - idx
    w = np.exp(-age / 90.)
    w /= w.mean()
    c = curve - np.average(curve[idx], weights=w)
    x = c[idx]
    level = np.average(y[idx], weights=w)
    gain = (w @ (x * (y[idx] - level)) + _RIDGE * _GAIN_PRIOR) / (w @ (x * x) + _RIDGE)
    normal = level + gain * c
    z = y - normal[:n]

    # 末日的偏差和最近一天的变化随预报距离衰减。
    last = idx[-1]
    h = np.arange(1, H + 1) + age[-1]
    change = z[last] - z[last - 1] if valid[last - 1] else 0.
    decay = _RHO ** (h - 1)
    center = normal[n:] + decay * (_RHO * z[last] + _MOMENTUM * change)

    # 从一步预报误差的方差过渡到本站天气偏差的方差。
    t = np.flatnonzero(valid[2:] & valid[1:-1] & valid[:-2]) + 2
    if len(t) < 12:
        raise ValueError("too few consecutive observations")
    errors = z[t] - _RHO * z[t - 1] - _MOMENTUM * (z[t - 1] - z[t - 2])
    short = np.average(errors ** 2, weights=np.exp((t - n + 1) / 60.))
    long = np.average(z[idx] ** 2, weights=np.exp(-age / 60.))
    fraction = decay ** 2
    sigma = 1.10 * np.sqrt(fraction * short + (1 - fraction) * long)
    return center + _NORMAL * sigma


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, dtype=float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
