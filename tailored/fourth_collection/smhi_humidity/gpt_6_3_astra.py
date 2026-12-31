"""SMHI 逐小时相对湿度，时间轴为 UTC。"""

import numpy as np
import base


# 粗略纬度只用于估算季节变化。一天内低谷出现的时刻由本站观测决定。
_LAT = {
    '9013': 57, '25080': 68, '62040': 56, '66110': 56, '83420': 59,
    '96560': 60, '99450': 60, '106570': 61, '114140': 61, '123060': 62,
    '139260': 64, '147090': 64, '161710': 65, '167710': 66,
    '173900': 66, '182810': 67, '192840': 68,
}
_LEVELS = np.arange(1, 10) / 10


def _light(day, latitude):
    """日出到正午，对太阳高度角的正弦按时角积分，极夜为零。"""
    phi = np.radians(latitude)
    dec = -np.radians(23.44) * np.cos(2 * np.pi * (day + 10) / 365.25)
    a = np.sin(phi) * np.sin(dec)
    b = np.cos(phi) * np.cos(dec)
    angle = np.arccos(np.clip(-a / b, -1, 1))
    return np.maximum(0, a * angle + b * np.sin(angle))


def _quantiles(sorted_y, weights):
    total = weights.sum()
    if total <= 0:
        raise ValueError('no observations')
    p = (np.cumsum(weights) - 0.5 * weights) / total
    return np.interp(_LEVELS, p, sorted_y)


def _profile(x, t, start, latitude, H):
    # t 保留缺测留下的时间间隔，-1 是紧邻起点的上一小时。
    order = np.argsort(x)
    x, t = x[order], t[order]
    day = start.timetuple().tm_yday
    past = t + start.hour
    future = np.arange(H) + start.hour
    sun = _light(day + past // 24, latitude)
    target = _light(day + future // 24, latitude)
    recent = np.exp2(t / (7 * 24))
    typical = np.average(sun, weights=recent)

    # 当日照减弱时，旧的偏干读数受白天升温的影响可能更大。
    mean = np.average(x, weights=recent)
    scale = max(5., np.sqrt(np.average((x - mean) ** 2, weights=recent)))
    dry = np.clip((mean - x) / scale, 0, 1.5)  # 保留极干天气的样本权重
    weights = recent * np.exp(-4 * dry * np.maximum(0, sun - target.mean()))

    pooled = _quantiles(x, weights)[:, None]
    dark = (past + 5) % 24 < 12  # UTC 19 时至次日 06 时
    night = _quantiles(x[dark], weights[dark])[:, None]
    by_hour = []
    for hour in range(24):
        distance = (past - hour + 12) % 24 - 12
        kernel = np.exp(-0.5 * (distance / 1.5) ** 2)
        by_hour.append(_quantiles(x, weights * kernel))
    hourly = np.column_stack(by_hour)

    # 日照减少的部分用夜间分位数替代。接近极夜时合并全天样本。
    light = np.minimum(typical, target)
    pool = 0.02
    profile = (light * hourly[:, future % 24] + (typical - light) * night
               + pool * pooled) / (typical + pool)
    last_hour = past.max() % 24
    reference = (typical * hourly[4, last_hour] + pool * pooled[4, 0]) / (typical + pool)
    return profile, reference


def predict(y, H, m, freq, start, name):
    try:
        values = np.asarray(y, dtype=float)
        valid = np.flatnonzero(np.isfinite(values))
        if len(valid) < 3 * 24:
            raise ValueError('short history')
        t = valid - len(values)
        profile, ref = _profile(values[valid], t, start, _LAT[str(name)], H)

        # 当前湿度逐渐回归本站分布。短期只跟随部分日变化，
        # 既保留最新读数的影响，也让预测区间随时间展开。
        h = np.arange(H) - t[-1]
        rho = np.exp(-h / 18)
        center = profile[4] + rho * (values[valid[-1]] - (ref + profile[4]) / 2)
        q = center + (profile - profile[4]) * np.sqrt(1 - rho ** 2)
        if not np.isfinite(q).all():
            raise ValueError('invalid quantiles')
        return np.rint(np.clip(q, 0, 100))
    except Exception:
        return np.clip(base.base(y, H, m, freq, start, name), 0, 100)
