"""FuelWatch 每周日预测，价格和差价均用澳分/升。"""

import numpy as np
import base


_Q = np.arange(1, 10) / 10
_H = np.arange(1, 8)
_REGIONAL = {"6220", "6239", "6330", "6450"}


def _quantiles(x, w):
    """按累积权重的中点插值，保留大量同价观测形成的平台。"""
    order = np.argsort(x)
    weights = w[order]
    p = (weights.cumsum() - weights / 2) / weights.sum()
    return np.interp(_Q, p, x[order])


def _metro(y, b, changes, age):
    # 每行从上个周六算起，列依次为周日到周六。周三涨幅反映周周期强弱。
    jump = changes[:, 3] - changes[:, 2]
    typical = 0.7 * np.median(jump[:6]) + 0.3 * jump[:2].mean()
    cycle = np.clip((typical - 5) / 8, 0, 1)

    # 强周期站同时参考上周同日价格和从本周六出发的近期典型轨迹。
    w = 2.0 ** (-age / 2)
    path = np.array([_quantiles(col, w) for col in changes.T]).T + y[-1]
    strong = b.copy()
    strong[:, 2] = (b[:, 2] + path[:, 2]) / 2
    center = (y[-4:] + path[4, 3:]) / 2
    strong[:, 3:] += 0.8 * (center - b[4, 3:])

    # 弱周期站先去掉每周首尾之间的线性涨跌，再单独估计短期走势。
    shape = changes - changes[:, -1:] * (_H / 7)
    profile = np.average(shape, axis=0, weights=2.0 ** (-age / 4))
    speed = y[-1] - y[-4:-1].mean()
    # 周三后回落可能只是例行降价，向下外推时减半。
    drift = np.clip(min(speed, 0) / 2 + max(speed, 0), -5, 6)
    shift = drift * np.minimum((_H - 1) / 3, 1.2)
    weak = b + 0.5 * (y[-1] + profile - b[4]) + shift
    return cycle * strong + (1 - cycle) * weak


def _regional(y, b):
    # 单次调价后仍以持价为中心。近四、五日反复同向调价才延续部分趋势。
    d = np.diff(y[-6:])
    direction = np.sign(d) * (np.abs(d) > 0.5)
    drift = 0.0
    for n in (4, 5):
        count = abs(direction[-n:].sum())
        strength = np.clip(0.8 * (count - 1), 0, 1)
        drift += 0.5 * strength * np.clip(d[-n:].sum(), -8, 8)
    if not direction[-2:].any():
        drift *= 0.25
    center = y[-1] + 0.75 * drift * np.minimum(_H / 6, 1)

    # 用各步历史价差及其相反数估计波动，避免把旧涨势再加到中心上。
    spread = np.empty_like(b)
    for j, h in enumerate(_H):
        delta = y[h:] - y[:-h]
        valid = np.isfinite(delta)
        w = 2.0 ** (-np.arange(len(delta))[::-1][valid] / 21)
        delta = delta[valid]
        spread[:, j] = _quantiles(np.r_[delta, -delta], np.r_[w, w])
    return center + 0.55 * spread + 0.25 * (b - b[4])


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, dtype=float)
        if H != 7 or start.weekday() != 6 or len(y) < 22 or not np.isfinite(y[-7:]).all():
            return b

        # 只取完整的周六到周六窗口，缺报不改变星期对齐。
        weeks = np.lib.stride_tricks.sliding_window_view(y, 8)[::-7]
        age = np.flatnonzero(np.isfinite(weeks).all(axis=1))
        if len(age) < 3:
            return b
        changes = weeks[age, 1:] - weeks[age, :1]
        if name.split()[0] in _REGIONAL:
            q = _regional(y, b)
        else:
            q = _metro(y, b, changes, age)

        # 周日、周一经常沿用周六报价，增加一个持价样本稳定小样本分位数。
        w = np.r_[2.0 ** (-age / 5), 1.0]
        for j in (0, 1):
            q[:, j] = y[-1] + _quantiles(np.r_[changes[:, j], 0.0], w)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        return b
    return b
