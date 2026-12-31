"""法国各省柴油日报。每次输入截至周六，预测周日至下周六。"""
from datetime import timedelta

import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10.0)[:, None]


def _offset(samples):
    # 从新到旧的四个周末。中位数抗异常，最近两周用于跟上报送结构的变化。
    return (0.4 * np.median(samples) + 0.25 * samples.mean()
            + 0.35 * samples[:2].mean())


def _week(y, start):
    # 用周五和下周一夹住完整周末，消除当周价格水平及大部分趋势。
    i = len(y) - 7 * np.arange(1, 5)
    reference = (y[i - 2] + y[i + 1]) / 2
    sundays = y[i] - reference
    saturdays = y[i - 1] - reference
    sun, sat = _offset(sundays), _offset(saturdays)

    weekdays = y[-28:].reshape(4, 7)[:, 1:6]
    mon, tue, wed, thu, fri = weekdays[-1]
    price = np.median(weekdays[-1])
    # 工作日二阶差分去掉局部线性趋势。独立正态噪声下 MAD 的换算
    # 因子约为 0.6745 * sqrt(6)。噪声大的省更依赖多日均值。
    noise = np.median(np.abs(np.diff(weekdays, n=2, axis=1))) / 1.65
    noise = max(noise, 0.0015 * price)
    trust = 1 / (1 + (noise / (0.005 * price)) ** 2)

    # 周六先扣报送偏差，再限制单日异常对整周的影响。
    anchor = 0.7 * fri + 0.3 * thu
    gap = y[-1] - sat - anchor
    limit = 0.01 * price + noise
    last = anchor + np.clip(gap, -limit, limit)
    recent = 0.50 * last + 0.30 * fri + 0.15 * thu + 0.05 * wed
    level = recent + 0.4 * (1 - trust) * (weekdays[-1].mean() - recent)

    # 两种时间尺度上的动量。历史中急跌后反弹较多，向下外推更保守。
    move = trust * (0.45 * (recent - (mon + tue) / 2) + 0.6 * (last - fri))
    move = np.clip(move if move > 0 else 0.6 * move, -0.015 * price, 0.015 * price)
    center = level + move * np.array([0.15, 0.5, 0.75, 1., 1., 1., 1.])
    center[0] += sun
    center[-1] += sat

    # 周变动决定远端区间，报送噪声形成短期误差底限。
    weekly = np.mean(np.abs(y[7:] - y[:-7]))
    within = np.mean(np.abs(weekdays[:, -1] - weekdays[:, 0]))
    scale = 0.75 * weekly + 0.25 * within
    horizon = np.arange(1, 8) / 7
    sd = np.hypot(1.2 * noise, scale * horizon)
    sun_noise = np.mean(np.abs(sundays - sun))
    sat_noise = np.mean(np.abs(saturdays - sat))
    sd[0] = np.hypot(np.hypot(0.75 * noise, 0.25 * scale), sun_noise)
    sd[-1] = np.hypot(sd[-1], sat_noise)
    # 如果周六跳出通常范围，价格变化和报送构成变化难以区分。
    sd = np.hypot(sd, 0.4 * max(0., abs(gap) - limit))

    # 工作日遇全国假日，按平日和周日各半估计报送构成。
    for j in range(1, 6):
        day = start + timedelta(days=j)
        if (day.month, day.day) in ((7, 14), (8, 15), (11, 1), (11, 11), (12, 25)):
            center[j] += 0.5 * sun
            sd[j] = np.hypot(sd[j], 0.5 * sun)
    return np.maximum(0., center + _Z * sd)


def predict(y, H, m, freq, start, name):
    try:
        history = np.asarray(y, dtype=float)[-35:]
        if (H == 7 and m == 7 and freq == 'D' and start.weekday() == 6
                and history.size >= 30 and np.isfinite(history).all()
                and history.min() > 0 and np.ptp(history) > 0):
            q = _week(history, start)
            if q.shape == (9, H) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all():
                return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
