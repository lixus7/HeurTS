"""Kansas City 每日新开工单，按区拟合星期效应和入冬趋势。"""
from datetime import timedelta

import numpy as np
from scipy.special import ndtri
import base


_Z = ndtri(np.arange(1, 10) / 10.0)[:, None]


def _profile(y, start, card, weekend):
    # 这里的日期是工单所属日，不能把 UTC 零点再转成芝加哥的前一天。
    y = np.asarray(y, float)[-16 * 7:]
    index = np.arange(-len(y), 0)
    keep = np.isfinite(y) & (y >= 0)
    for day in card['days']:
        i = (day - start).days
        if -len(y) <= i < 0:
            keep[i] = False
    x = y[keep]
    slot = index[keep] % 7
    age = (slot - index[keep]) / 7.0  # 与要预测的同一星期几相隔几周
    if np.min(np.bincount(slot, minlength=7)) < 3:
        return None

    # 各星期几有独立水平，共用本区的周变化率。短历史的斜率向
    # 来源年历中九月到十二月的平均对数周变化率收缩。
    months = card['months']
    prior = (months[11] - months[8]) / 13.0
    slope = prior
    level = np.array([np.median(x[slot == j]) for j in range(7)])
    if np.min(level) <= 0:
        return None
    weight = 0.5 ** (age / 12.0)
    by_day = np.eye(7)[slot].T
    # 方差约为 1.5² 倍计数，趋势先验标准差为每周 0.5 个百分点。
    penalty = (1.5 / 0.005) ** 2
    for _ in range(6):
        factor = np.exp(-age * slope)
        mu = level[slot] * factor
        # 以计数的平方根为尺度，降低突发工单和短暂停摆的影响。
        w = weight / np.maximum(1.0, np.abs(x - mu) / (2 * np.sqrt(mu)))
        level = (by_day @ (w * x)) / (by_day @ (w * factor))
        mu = level[slot] * factor
        info = w * mu
        t = age - ((by_day @ (info * age)) / (by_day @ info))[slot]
        step = (np.dot(t * w, x - mu) + penalty * (slope - prior))
        slope -= step / (np.dot(info, t * t) + penalty)
        slope = np.clip(slope, -0.04, 0.015)

    # 周六日的业务量接近，工作日的峰谷则因区而异。
    counts = by_day @ weight
    for group, strength in ((weekend, 10.0), (~weekend, 1.0)):
        share = strength / (counts[group] + strength)
        level[group] += share * (level[group].mean() - level[group])
    return level


def _combine(b, level, start, days, weekend):
    center = level.copy()
    noise = np.where(weekend, 1.35, 1.6)
    share = np.full(7, 0.6)
    rest = level[weekend].mean()
    for j in range(7):
        event = days.get(start + timedelta(days=j))
        if event is None:
            continue
        like, effect = event
        off = like[5:].sum()
        # 年历给出向周末靠拢的程度和额外的节前、节后倍率。
        # 这里用普通周末作参照，以免少数历史假日决定全部调整幅度。
        if off > 0:
            share[j] = 0.5
            if off < 0.5:
                off *= 0.5
        center[j] *= (rest / level[j]) ** off * np.exp(effect)
        noise[j] += min(0.6, 0.2 + 0.25 * off + abs(effect))
        if off > 0.5 or abs(effect) > 0.3:
            # 若基线几乎忽略了休假或把流量压到近零，限制其影响。
            gap = abs(b[4, j] - center[j]) / np.sqrt(center[j])
            share[j] = max(share[j], 1 - 1.5 / max(gap, 1.0))

    local = center + noise * np.sqrt(center) * (_Z + 0.04 * _Z**2)
    return np.maximum(0.0, share * local + (1 - share) * b)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if H != 7 or m != 7 or freq != 'D':
            return b
        card = base.CARD[name]
        day = start.date()
        weekend = (day.weekday() + np.arange(7)) % 7 >= 5
        level = _profile(y, day, card, weekend)
        if level is not None:
            q = _combine(b, level, day, card['days'], weekend)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        return b
    return b
