"""SEPA 15 分钟水位。给基线加入按站估计的退水过程。"""
import numpy as np
import base


_DAY = 96
_PROBS = np.arange(1, 10) / 10


def _response(x, name):
    """x 为相对低水位的无量纲高度，时间单位为天。"""
    # 用 6 小时差分估计退水率。取偏高的分位以减少涨水段的影响，
    # 高水位段单独占一半权重，避免旱期大量小变化支配估计。
    fall = 4 * (x[:-24] - x[24:])
    v = (.55 * 24 * (x[-1] - x[-5]) + .35 * 8 * (x[-1] - x[-13])
         - .10 * fall[-1])
    cap = None
    if name == '234315':
        # Spey Dam 高水位时以近似恒定速度下降，低位逐渐放慢。
        k, tau = .62, .36
        cap = max(.5, np.quantile(fall, .99), .4 * x[-1])
    elif name == '14945':
        # Mill Bank 的涨落能持续多天，削弱小时尺度的抖动。
        k, tau, v = .05, 1.5, -fall[-1]
    elif name == '133157':
        # Glenlochar 的高位平台退得慢。
        k, tau = .17, .26
    else:
        level = (x[:-24] + x[24:]) / 2
        rate = fall / np.maximum(.2, level) ** 1.5
        regular, high = rate[level > .25], rate[level > 1]
        if min(regular.size, high.size) < 24:
            raise ValueError("退水记录不足")
        k = .5 * (np.quantile(regular, .68) + np.quantile(high, .70))
        k = np.clip(k, .15, 1.1)
        tau = np.clip(.10 / k, .08, .35)
        if v > 0:
            tau *= np.clip(np.sqrt(1.5 / x[-1]), .6, 1.35)

    def dry(a, days):
        a = np.maximum(a, 0.)
        if cap is None:
            # dx/dt = -k x^(3/2) 的解析解
            return a / (1 + .5 * k * days * np.sqrt(a)) ** 2
        linear = np.minimum(days, np.maximum(0., (a - cap / k) / cap))
        return (a - cap * linear) * np.exp(-k * (days - linear))

    r = x[-1]
    v = np.clip(v, -min(2 * k * r ** 1.5, .65 * r / tau),
                1.5 * max(.5, r) / tau)
    return dry, v, tau


def _ensemble(x, name, H):
    dry, v, tau = _response(x, name)
    r = x[-1]
    grid = np.unique(np.r_[1, 4, 8, 12, np.arange(16, H, 8), H])
    grid = grid[grid <= H]
    days = grid / _DAY

    # 各步长均匀抽取历史片段。实际终值减去从片段起点自然退水的
    # 终值，保留降水等未观测因素的综合影响。初期给来水留出滞后。
    lag = .45 * np.clip(1.5 - .5 * r, .5, 1.5)
    span = np.rint(_DAY * (days + lag * np.expm1(-days / lag))).astype(int)
    i = np.arange(240)[:, None]
    first = ((len(x) - span) * ((i + .5) / len(i))).astype(int)
    residual = x[first + span] - dry(x[first], span / _DAY)

    # 两个低差异序列确定性地扰动惯性时长和退水率。
    duration = tau * np.exp(.72 * (2 * ((i * .61803399 + .5) % 1) - 1))
    speed = np.exp(.72 * (2 * ((i * .41421356 + .5) % 1) - 1))
    momentum = -duration * np.expm1(-days / duration)
    paths = dry(r + v * momentum, speed * (days - momentum)) + residual
    q = np.quantile(paths, _PROBS, axis=0)
    steps = np.arange(1, H + 1)
    return np.array([np.interp(steps, grid, row) for row in q])


def _adjust(y, b, name):
    H = b.shape[1]
    y = np.asarray(y, float)
    good = np.flatnonzero(np.isfinite(y))
    if (name == '14876' or H < 1 or len(y) < max(H, 7 * _DAY)
            or good.size < .9 * len(y) or good[-1] != len(y) - 1
            or not np.isfinite(y[-25:]).all()):
        return b
    y = np.interp(np.arange(len(y)), good, y[good])
    low, q20, high = np.quantile(y, [.02, .20, .80])
    # Glenlochar 进入低位时常突然跳回高位，不按普通河段外推。
    if high <= low or (name == '133157' and y[-1] < q20):
        return b
    unit = max(high - low, .005)
    floor = min(low - .15 * unit, y[-1] - .03 * unit)
    x = (y - floor) / unit
    q = floor + unit * _ensemble(x, name, H)

    # 前几小时保留部分基线的分位宽度。历史短、预报远时降低
    # 退水模型权重，显著高于本站常态时则延长其作用时间。
    days = np.arange(1, H + 1) / _DAY
    q += .5 * np.exp(-4 * days) * ((b - b[4]) - (q - q[4]))
    flood = np.clip((y[-1] - high) / (1.5 * unit), 0., 1.)
    horizon = min(5., .2 * len(y) / _DAY) * (1 + flood)
    weight = .9 / (1 + (days / horizon) ** 3)
    return np.maximum(0., weight * q + (1 - weight) * b)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = _adjust(y, b, str(name))
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
